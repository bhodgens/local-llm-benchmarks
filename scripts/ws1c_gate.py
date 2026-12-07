#!/usr/bin/env python3
"""T=1 byte-identity gate: stock arch vs qwen35_looped at LLAMA_LOOPED_PASSES=1.

Greedy /completion on both models with identical flags; compares the generated
token ids (return_tokens) and the decoded text. Usage:
  ws1c_gate.py <stock.gguf> <looped.gguf>
"""
import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.request

BIN = "/home/caimlas/git/bhodgens-llama.cpp/build-cuda/bin/llama-server"
OUT = "/home/caimlas/llm-benchmarks/results/ws1c"
PROMPT = "def add(a: int, b: int) -> int:"
N = 64


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def run(model, tag, passes=None):
    port = free_port()
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = "0"
    if passes is not None:
        env["LLAMA_LOOPED_PASSES"] = str(passes)
    args = [BIN, "-m", model, "-ngl", "999", "-fa", "on", "-c", "4096",
            "--parallel", "1", "--no-warmup", "--port", str(port)]
    log = open(f"{OUT}/{tag}.log", "w")
    proc = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT,
                            env=env, preexec_fn=os.setsid)
    try:
        t0 = time.time()
        while time.time() - t0 < 420:
            if proc.poll() is not None:
                raise SystemExit(f"{tag}: server died")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health",
                                            timeout=2) as r:
                    if r.status == 200:
                        break
            except Exception:
                pass
            time.sleep(1.5)
        body = json.dumps({
            "prompt": PROMPT, "n_predict": N, "temperature": 0.0, "top_k": 1,
            "top_p": 1.0, "min_p": 0.0, "repeat_penalty": 1.0,
            "cache_prompt": False, "return_tokens": True, "stream": False,
        }).encode()
        req = urllib.request.Request(f"http://127.0.0.1:{port}/completion",
                                     data=body,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=1800) as r:
            resp = json.loads(r.read())
        return {"tokens": resp.get("tokens") or [],
                "content": resp.get("content") or "",
                "stop": resp.get("stop")}
    finally:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            proc.wait(timeout=60)
        except Exception:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except Exception:
                pass
        log.close()


def main():
    os.makedirs(OUT, exist_ok=True)
    a = run(sys.argv[1], "gate-stock")
    b = run(sys.argv[2], "gate-looped-t1", passes=1)
    ta, tb = a["tokens"], b["tokens"]
    n = min(len(ta), len(tb))
    same = sum(1 for i in range(n) if ta[i] == tb[i])
    first_diff = next((i for i in range(n) if ta[i] != tb[i]), None)
    print(json.dumps({
        "stock_tokens": len(ta), "looped_t1_tokens": len(tb),
        "identical": same, "of": n, "first_diff": first_diff,
        "text_equal": a["content"] == b["content"],
        "gate": "PASS" if (same == n and n > 0 and a["content"] == b["content"])
                else "FAIL",
        "stock_text": a["content"], "looped_text": b["content"],
    }))


if __name__ == "__main__":
    main()
