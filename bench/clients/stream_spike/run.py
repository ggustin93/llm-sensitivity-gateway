# Starts the fake provider and the LiteLLM proxy, then checks the v0.2 acceptance criteria.
# Run from this folder: .venv/bin/python run.py
import json, os, subprocess, sys, time

import httpx

HERE = os.path.dirname(os.path.abspath(__file__))
LOG = os.path.join(HERE, "provider.jsonl")
URL = "http://127.0.0.1:4011/v1/chat/completions"


def stream(prompt, **extra):
    """Returns [(seconds since start, raw SSE line)] for non-empty lines."""
    t0, out = time.monotonic(), []
    body = {"model": "test", "stream": True, "messages": [{"role": "user", "content": prompt}], **extra}
    with httpx.stream("POST", URL, json=body, headers={"Authorization": "Bearer sk-x"}, timeout=60) as r:
        assert r.status_code == 200, r.status_code
        for line in r.iter_lines():
            if line:
                out.append((round(time.monotonic() - t0, 2), line))
    return out


def content(lines):
    s = ""
    for _, l in lines:
        if l.startswith("data: {") and '"choices"' in l:
            for ch in json.loads(l[6:])["choices"]:
                s += (ch.get("delta") or {}).get("content") or ""
    return s


def first_data(lines):
    return next(t for t, l in lines if l.startswith("data: {"))


open(LOG, "w").close()
procs = [subprocess.Popen([sys.executable, "-I", "fake_provider.py", LOG], cwd=HERE),
         subprocess.Popen([os.path.join(HERE, ".venv/bin/litellm"), "--config", "config.yaml", "--port", "4011"],
                          cwd=HERE, stdout=subprocess.DEVNULL, stderr=open(os.path.join(HERE, "proxy.log"), "w"))]
try:
    for _ in range(120):
        try:
            httpx.get("http://127.0.0.1:4011/health/liveliness", timeout=1); break
        except httpx.HTTPError:
            time.sleep(0.5)
    else:
        sys.exit("proxy did not start, see proxy.log")

    # 1. L2: nothing before the check, split placeholder restored, pings while waiting, usage kept.
    l2 = stream("Résume le dossier de Léa Dubois.", stream_options={"include_usage": True})
    for t, l in l2: print("L2  ", t, l[:110])
    assert content(l2) == "Bonjour Léa Dubois, votre dossier est prêt.", content(l2)
    assert first_data(l2) > 3.0, "content left before the provider finished"
    assert any(l.startswith(": ping") for _, l in l2), "no keep-alive"
    assert any('"usage"' in l and '"total_tokens":12' in l.replace(" ", "") for _, l in l2), "usage lost"
    assert l2[-1][1] == "data: [DONE]"
    data = [json.loads(l[6:]) for _, l in l2 if l.startswith("data: {")]
    assert {c["id"] for c in data} == {"fake-1"}, "chunk ids changed"
    assert data[0]["choices"][0]["delta"].get("role") == "assistant", "role chunk not first"
    assert data[-2]["choices"][0]["finish_reason"] == "stop" and data[-1].get("usage"), "order: finish, then usage"

    # 2. Residual placeholder: fixed error, no content, no [DONE].
    res = stream("RESIDU test")
    for t, l in res: print("RES ", t, l[:160])
    assert content(res) == "" and any("unrestored placeholder" in l for _, l in res)
    assert not any(l == "data: [DONE]" for _, l in res), "[DONE] after an error"

    # 3. OPEN: true streaming, untouched.
    op = stream("Quelle heure est-il ?")
    for t, l in op: print("OPEN", t, l[:110])
    assert content(op) == "Bonjour, rien de sensible." and first_data(op) < 1.0

    # 4. What reached the provider.
    sent = open(LOG).read()
    assert "Léa" not in sent, "real name reached the provider"
    print("extra key forwarded upstream:", "_pg_probe" in sent)
    print("ALL CHECKS PASSED")
finally:
    for p in procs: p.terminate()
