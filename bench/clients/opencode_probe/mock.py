# Minimal OpenAI-compatible mock: logs the request shape (never forwards anything), answers "ok".
import json, sys, time
from http.server import BaseHTTPRequestHandler, HTTPServer
LOG = sys.argv[1]
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        body = json.dumps({"object": "list", "data": [{"id": "test", "object": "model"}]}).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers(); self.wfile.write(body)
    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        msgs = req.get("messages", [])
        summary = {
            "path": self.path, "stream": req.get("stream"),
            "tools": len(req.get("tools") or []), "tool_names": [t.get("function", {}).get("name") for t in (req.get("tools") or [])][:12],
            "roles": [m.get("role") for m in msgs],
            "content_types": sorted({type(m.get("content")).__name__ for m in msgs}),
        }
        with open(LOG, "a") as f: f.write(json.dumps(summary) + "\n")
        if req.get("stream"):
            self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.end_headers()
            for delta, fin in (({"role": "assistant", "content": "ok"}, None), ({}, "stop")):
                chunk = {"id": "x", "object": "chat.completion.chunk", "created": int(time.time()), "model": "test",
                         "choices": [{"index": 0, "delta": delta, "finish_reason": fin}]}
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
            self.wfile.write(b"data: [DONE]\n\n")
        else:
            body = json.dumps({"id": "x", "object": "chat.completion", "created": int(time.time()), "model": "test",
                               "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                               "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}).encode()
            self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers(); self.wfile.write(body)
HTTPServer(("127.0.0.1", 18089), H).serve_forever()
