#!/usr/bin/env python3
"""WS1c MTP acceptance probe.

Starts llama-server on a GGUF, runs one greedy chat completion with draft-mtp,
and reports the authoritative per-request counters (timings.draft_n /
draft_n_accepted) plus the slot print_timing lines from the log.

Usage: ws1c_accept.py <gguf> <tag> [n_predict] [passes]
Prints one JSON line on stdout.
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
MODELS = "/home/caimlas/models"
PROMPT = 'def add(a: int, b: int) -> int:\n    """Return the sum of two integers."""'
OUTDIR = "/home/caimlas/llm-benchmarks/results/ws1c"


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def wait_health(port, proc, timeout=420):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(1.5)
    return False


def main():
    gguf, tag = sys.argv[1], sys.argv[2]
    n_predict = int(sys.argv[3]) if len(sys.argv) > 3 else 64
    passes = sys.argv[4] if len(sys.argv) > 4 else None
    path = gguf if (gguf.startswith("/") or os.path.exists(gguf)) \
        else os.path.join(MODELS, gguf)

    os.makedirs(OUTDIR, exist_ok=True)
    port = free_port()
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = "0"
    if passes is not None:
        env["LLAMA_LOOPED_PASSES"] = passes
    args = [BIN, "-m", path, "-ngl", "999", "-fa", "on", "-c", "4096",
            "--parallel", "1", "--no-warmup", "--port", str(port),
            "--spec-type", "draft-mtp", "--spec-draft-n-min", "0",
            "--spec-draft-n-max", "3", "--spec-draft-p-min", "0.1"]
    logp = os.path.join(OUTDIR, f"{tag}.log")
    log = open(logp, "w")
    proc = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT,
                            env=env, preexec_fn=os.setsid)
    res = {"tag": tag, "gguf": os.path.basename(path), "passes": passes,
           "ok": False}
    try:
        if not wait_health(port, proc):
            res["error"] = "server did not become healthy"
            return
        body = json.dumps({
            "model": "x",
            "messages": [{"role": "user", "content": PROMPT}],
            "temperature": 0.0, "top_k": 1, "max_tokens": n_predict,
            "stream": False,
            "chat_template_kwargs": {"enable_thinking": True},
        }).encode()
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions", data=body,
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=1800) as r:
            resp = json.loads(r.read())
        tm = resp.get("timings") or {}
        res.update({
            "ok": True,
            "draft_n": tm.get("draft_n"),
            "draft_n_accepted": tm.get("draft_n_accepted"),
            "predicted_n": tm.get("predicted_n"),
            "prompt_n": tm.get("prompt_n"),
            "acc_per_draft": (round(tm["draft_n_accepted"] / tm["draft_n"], 4)
                              if tm.get("draft_n") else None),
            "text": (resp["choices"][0]["message"].get("reasoning_content") or "")
                    + (resp["choices"][0]["message"].get("content") or ""),
        })
    except Exception as e:  # noqa: BLE001
        res["error"] = repr(e)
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
        # pull the authoritative slot print_timing lines for cross-check
        lines = [ln.strip() for ln in open(logp, errors="replace")
                 if "draft acceptance =" in ln or "accepted" in ln and "draft" in ln]
        res["timing_lines"] = lines[-4:]
        print(json.dumps(res))


if __name__ == "__main__":
    main()
