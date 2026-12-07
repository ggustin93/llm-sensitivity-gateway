# Fake OpenAI-compatible provider: streams slowly and splits a placeholder across two chunks.
# Logs every request body it receives (to check what the gateway lets out). Synthetic data only.
import json, sys, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

LOG, PORT, DELAY = sys.argv[1], 18090, 1.2


class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        with open(LOG, "a") as f: f.write(json.dumps(req, ensure_ascii=False) + "\n")
        last = req["messages"][-1]["content"]
        if "RESIDU" in last:  # the model invents a placeholder the gateway never issued
            parts = ["Voir [PERSONNE_9].", ""]
        elif "[PERSONNE_1]" in last:
            parts = ["Bonjour [PERS", "ONNE_1], votre dossier", " est prêt."]
        else:
            parts = ["Bonjour", ", rien", " de sensible."]
        self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.end_headers()

        def send(delta, fin=None, usage=None):
            c = {"id": "fake-1", "object": "chat.completion.chunk", "created": int(time.time()), "model": "test",
                 "choices": [{"index": 0, "delta": delta, "finish_reason": fin}]}
            if usage: c["choices"], c["usage"] = [], usage
            self.wfile.write(f"data: {json.dumps(c, ensure_ascii=False)}\n\n".encode()); self.wfile.flush()

        send({"role": "assistant", "content": ""})
        for p in parts:
            time.sleep(DELAY); send({"content": p})
        send({}, "stop")
        if (req.get("stream_options") or {}).get("include_usage"):
            send({}, usage={"prompt_tokens": 5, "completion_tokens": 7, "total_tokens": 12})
        self.wfile.write(b"data: [DONE]\n\n")


ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
