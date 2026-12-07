# Spike guardrail for v0.2 option A: buffered streaming at L2/L3 in LiteLLM's iterator hook.
# Masking is faked (one fixed name); only the stream handling is under test.
import asyncio, re

from litellm.integrations.custom_guardrail import CustomGuardrail

PING_EVERY = 1.0  # seconds; client timeout tolerance is to verify per client
DEADLINE = 30.0   # gateway-side cap on one buffered answer
PLACEHOLDER = re.compile(r"\[[A-Z]+_\d+\]")
FAKE_PII = {"Léa Dubois": "[PERSONNE_1]"}
MAPS: dict[str, dict[str, str]] = {}  # call id -> placeholder -> value; ponytail: no TTL, spike only


class PG(CustomGuardrail):
    async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
        mapping = {}
        for m in data.get("messages", []):
            if isinstance(m.get("content"), str):
                for real, ph in FAKE_PII.items():
                    if real in m["content"]:
                        m["content"] = m["content"].replace(real, ph); mapping[ph] = real
        data["_pg_probe"] = "must-not-reach-provider"  # does an extra key leak upstream?
        if mapping or "RESIDU" in str(data.get("messages")):
            MAPS[data["litellm_call_id"]] = mapping  # L2: masked route
        return data

    async def async_post_call_streaming_iterator_hook(self, user_api_key_dict, response, request_data):
        mapping = MAPS.pop(request_data.get("litellm_call_id"), None)
        if mapping is None:  # OPEN: pass through untouched
            async for c in response:
                yield c
            return

        async def drain():
            return [c async for c in response]

        task = asyncio.create_task(drain())
        loop = asyncio.get_running_loop(); end = loop.time() + DEADLINE
        while not task.done():
            if loop.time() > end:
                task.cancel(); raise Exception("gateway: upstream deadline")
            await asyncio.wait({task}, timeout=PING_EVERY)
            if not task.done():
                yield b": ping\n\n"
        try:
            chunks = task.result()
        except Exception:
            raise Exception("gateway: upstream error") from None  # fixed text, no request content

        text = "".join(c.choices[0].delta.content or "" for c in chunks if c.choices)
        for ph, real in mapping.items():
            text = text.replace(ph, real)
        if PLACEHOLDER.search(text):
            raise Exception("gateway: unrestored placeholder")

        placed = False
        for c in chunks:
            d = c.choices[0].delta if c.choices else None
            if d is not None and d.content:
                if placed:
                    continue  # content already emitted in one piece
                d.content, placed = text, True
            yield c
