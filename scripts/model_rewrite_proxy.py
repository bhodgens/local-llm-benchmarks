#!/usr/bin/env python3
"""Model-id-rewriting proxy for strict engines (vLLM) reached over the borg tunnel.
Listens :PROXY_PORT, forwards to :BACKEND_PORT, rewrites body['model'] -> REAL_MODEL
on /v1/chat/completions and /v1/completions. usage: env PROXY_PORT BACKEND_PORT REAL_MODEL."""
import json, os, http.server, urllib.request, urllib.error

BACKEND = f"http://127.0.0.1:{os.environ.get('BACKEND_PORT', '18098')}"
REAL_MODEL = os.environ.get("REAL_MODEL", "x")
PORT = int(os.environ.get("PROXY_PORT", "18099"))

class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def _proxy(self):
        length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(length) if length else b"{}"
        if self.command == "POST" and "/chat/completions" in self.path or self.command == "POST" and "/completions" in self.path:
            try:
                body = json.loads(raw)
                body["model"] = REAL_MODEL
                _fk = os.environ.get("FORCE_ENABLE_THINKING")
                if _fk is not None and "messages" in body:
                    ctk = body.setdefault("chat_template_kwargs", {})
                    ctk.setdefault("enable_thinking", _fk.lower() in ("1", "true"))
                raw = json.dumps(body).encode()
            except Exception:
                pass
        req = urllib.request.Request(BACKEND + self.path, data=raw if self.command == "POST" else None,
                                     headers={"Content-Type": "application/json"}, method=self.command)
        try:
            with urllib.request.urlopen(req, timeout=1800) as r:
                data, code = r.read(), r.status
        except urllib.error.HTTPError as e:
            data, code = e.read(), e.code
        except Exception as e:
            data, code = json.dumps({"error": str(e)}).encode(), 502
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(data)
    do_POST = _proxy
    def do_GET(self):
        path = self.path.split("?")[0]
        try:
            with urllib.request.urlopen(BACKEND + path, timeout=30) as r:
                data, code = r.read(), r.status
            data = data.replace(REAL_MODEL.encode(), b"local/proxied") if b'"id"' in data else data
        except Exception as e:
            data, code = json.dumps({"error": str(e)}).encode(), 502
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(data)

if __name__ == "__main__":
    http.server.ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
