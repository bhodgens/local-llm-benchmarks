#!/usr/bin/env python3
"""WS6 passive recorder: transparent OpenAI-compatible proxy in front of llama-server.

Forwards every request to WS6_BACKEND (host:port) and, on each non-streaming
chat completion, appends ONE jsonl record with the prompt hash, usage, finish
reason, and reasoning/content text plus their exact token counts (via the
backend's own /tokenize). The LCB harness is untouched: it just talks to this
port instead of 18079.

env: WS6_BACKEND=127.0.0.1:18079  WS6_PROXY_LOG=/path/file.jsonl
"""
import hashlib
import json
import os
import threading
import urllib.request
import urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

BACKEND = os.environ.get("WS6_BACKEND", "127.0.0.1:18079")
LOG = os.environ["WS6_PROXY_LOG"]
LISTEN_PORT = int(os.environ.get("WS6_PROXY_PORT", "18080"))
LOCK = threading.Lock()
SEQ = [0]


def _http_json(url, payload=None, timeout=3600):
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload).encode()
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def count_tokens(text):
    if not text:
        return 0
    try:
        raw = _http_json(f"http://{BACKEND}/tokenize",
                         {"content": text, "add_special": False}, timeout=120)
        return len(json.loads(raw).get("tokens") or [])
    except Exception:
        return None


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _forward(self, body):
        url = f"http://{BACKEND}{self.path}"
        try:
            raw = _http_json(url, json.loads(body) if body else None, timeout=3600)
            return 200, raw
        except urllib.error.HTTPError as e:
            return e.code, e.read()
        except Exception as e:
            return 502, json.dumps({"error": str(e)}).encode()

    def _reply(self, code, raw):
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        code, raw = self._forward(None)
        self._reply(code, raw)

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(n)
        code, raw = self._forward(body)
        if self.path.rstrip("/").endswith("/chat/completions") and code == 200:
            try:
                self._record(body, raw)
            except Exception as exc:  # never break the run on a logging bug
                print(f"[proxy] record failed: {exc!r}", flush=True)
        self._reply(code, raw)

    def _record(self, body, raw):
        req = json.loads(body)
        resp = json.loads(raw)
        msgs = req.get("messages") or []
        h = hashlib.sha1(json.dumps(msgs, sort_keys=True).encode()).hexdigest()[:16]
        ch = (resp.get("choices") or [{}])[0]
        msg = ch.get("message") or {}
        reasoning = msg.get("reasoning_content") or ""
        content = msg.get("content") or ""
        usage = resp.get("usage") or {}
        rec = {
            "seq": None,
            "prompt_hash": h,
            "prompt_chars": sum(len(m.get("content") or "") for m in msgs),
            "prompt_tokens_reported": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "finish_reason": ch.get("finish_reason"),
            "max_tokens_req": req.get("max_tokens"),
            "reasoning_tokens": count_tokens(reasoning),
            "content_tokens": count_tokens(content),
            "reasoning_chars": len(reasoning),
            "content_chars": len(content),
            "reasoning_text": reasoning,
            "content": content,
        }
        with LOCK:
            SEQ[0] += 1
            rec["seq"] = SEQ[0]
            with open(LOG, "a") as fh:
                fh.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    print(f"[proxy] 127.0.0.1:{LISTEN_PORT} -> {BACKEND}  log={LOG}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", LISTEN_PORT), H).serve_forever()
