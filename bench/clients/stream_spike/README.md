# Streaming spike: buffered streaming at L2 in LiteLLM's iterator hook (v0.2, option A)

A fake provider streams slowly and splits a placeholder across two chunks (`[PERS` + `ONNE_1]`).
`guard.py` is a `CustomGuardrail` that fakes the masking (one fixed name) and, on masked routes,
buffers the whole provider stream in `async_post_call_streaming_iterator_hook`, sends `: ping`
every second while waiting, restores, checks for leftover placeholders, then re-emits.
Synthetic data only; nothing leaves the machine.

## Run (from this folder)

```sh
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python "litellm[proxy]==1.89.1"
.venv/bin/python run.py
```

## Result (LiteLLM 1.89.1, 03/11/2026)

All four checks pass:

| Case | What the client saw |
|---|---|
| L2, `stream=true`, `include_usage` (`id`, order and `usage` position asserted) | 3 `: ping` lines, then at 4.35 s role chunk, one content chunk `Bonjour Léa Dubois, votre dossier est prêt.`, `finish_reason` chunk, usage chunk, `data: [DONE]`. Same `id` (`fake-1`) on every chunk. |
| Unknown placeholder `[PERSONNE_9]` | pings, then `data: {"error": {"message": "gateway: unrestored placeholder", ..., "code": "500"}}`, no content, no `[DONE]`. HTTP status stays 200 (headers already sent). |
| OPEN | chunks arrive as the provider sends them (first at 0.01 s), unchanged. |
| Provider log | the real name never reached the provider. |

Findings:

- Registering the guardrail with `mode: [pre_call, post_call]` is enough for the iterator hook to run.
- **Any key added to `data` in `async_pre_call_hook` is forwarded upstream in the request body**
  (`_pg_probe` reached the fake provider). The placeholder table must stay in gateway memory
  (here a dict keyed by `litellm_call_id`), never in `data`.
- The exception text is sent to the client and logged with its traceback by the proxy: keep it a fixed string.

Not tested: a provider failure mid-stream, the deadline, a Presidio failure in the pre-call hook, a real client
(OpenCode, Open WebUI) and its timeout tolerance, real Presidio masking. `guard.py` picks the buffered route when
something was masked; the gateway must key it on the level, so an L2 request with nothing detected is still buffered.
