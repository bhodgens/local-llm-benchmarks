#!/usr/bin/env python3
"""Adapter: standard-OpenAI-JSON frontend for ZINC (borg:8090 via :18098 tunnel).
ZINC rejects unknown model ids and streams SSE unless stream:false. This proxy
rewrites model -> inkling-2-mini-q4-0, forces stream:false, returns plain JSON."""
import json, http.server, urllib.request

BACKEND = "http://127.0.0.1:18098"
REAL_MODEL = "inkling-2-mini-q4-0"

class H(http.server.BaseHTTPRequestHandler):
    def _proxy(self):
        length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(length) if length else b"{}"
        path = self.path
        if self.command == "POST" and path.startswith("/v1/chat/completions"):
            body = json.loads(raw)
            body["model"] = REAL_MODEL
            body["stream"] = False
            raw = json.dumps(body).encode()
        req = urllib.request.Request(BACKEND + path, data=raw if self.command == "POST" else None,
                                     headers={"Content-Type": "application/json"}, method=self.command)
        try:
            with urllib.request.urlopen(req, timeout=1800) as r:
                data = r.read(); code = r.status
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
        except Exception as e:
            data, code = json.dumps({"error": str(e)}).encode(), 502
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(data)
    def log_message(self, *a): pass

if __name__ == "__main__":
    http.server.ThreadingHTTPServer(("127.0.0.1", 18092), H).serve_forever()
