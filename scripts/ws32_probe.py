#!/usr/bin/env python3
"""WS32 rung-3 divergence driver: run fixed wall prompts against a llama-server
at 127.0.0.1:PORT, greedy, record generated text + per-token prefix so CUDA vs
Metal can be diffed. Stdlib only. Usage: ws32_probe.py <port> <tag> [ntok] [fa_on|fa_off label]"""
import json, sys, time, urllib.request, re, hashlib

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 18099
TAG  = sys.argv[2] if len(sys.argv) > 2 else "probe"
NTOK = int(sys.argv[3]) if len(sys.argv) > 3 else 1024
PROMPTS = "/home/caimlas/ws28-prompts"
OUT = "/home/caimlas/llm-benchmarks/results/ws32-%s.jsonl" % TAG
BASE = "http://127.0.0.1:%d" % PORT

def http(path, data=None, timeout=3600):
    req = urllib.request.Request(BASE + path)
    if data is not None:
        body = json.dumps(data).encode()
        req.add_header("Content-Type", "application/json")
    else:
        body = None
    with urllib.request.urlopen(req, body, timeout=timeout) as r:
        return r.read().decode()

def main():
    rec = open(OUT, "a")
    for pf in ["long_1", "long_2", "short_1", "short_2"]:
        try:
            prompt = open("%s/%s.txt" % (PROMPTS, pf)).read()
        except FileNotFoundError:
            continue
        t0 = time.time()
        body = {"messages": [{"role": "user", "content": prompt}],
                "max_tokens": NTOK, "temperature": 0, "cache_prompt": False,
                "stream": False}
        try:
            r = json.loads(http("/v1/chat/completions", body))
            ch = r["choices"][0]
            msg = ch["message"]
            txt = (msg.get("reasoning_content") or "") + "||" + (msg.get("content") or "")
            wall = re.search(r"(.)\1{40,}", txt)
            out = {"prompt": pf, "tag": TAG, "sec": round(time.time()-t0, 1),
                   "finish": ch.get("finish_reason"),
                   "tok": r.get("usage", {}),
                   "wall": wall.group(1) if wall else "",
                   "sha16": hashlib.sha256(txt.encode()).hexdigest()[:16],
                   "chars": len(txt), "text": txt[:12000]}
        except Exception as e:
            out = {"prompt": pf, "tag": TAG, "error": repr(e)[:200]}
        print(json.dumps(out), flush=True)
        rec.write(json.dumps(out) + "\n"); rec.flush()

if __name__ == "__main__":
    main()
