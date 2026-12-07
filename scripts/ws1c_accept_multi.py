#!/usr/bin/env python3
"""WS1c multi-prompt MTP acceptance probe.

One server start, N greedy chat completions; aggregates timings.draft_n and
timings.draft_n_accepted (the authoritative per-request counters) plus the
slot print_timing line for cross-check.

Usage: ws1c_accept_multi.py <gguf> <tag> [passes] [max_tokens] [n_prompts]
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
OUTDIR = "/home/caimlas/llm-benchmarks/results/ws1c"

PROMPTS = [
    ('code_add', 'def add(a: int, b: int) -> int:\n    """Return the sum of two integers."""'),
    ('chat', 'Name three French rivers and one sentence about each.'),
    ('json', 'Write a JSON object describing a book with fields title, author, year, tags.'),
    ('math', 'What is 17 * 24 + 91? Show the arithmetic step by step.'),
    ('rewrite', 'Rewrite this sentence to be clearer: The thing that was done by the team '
                'was the fixing of the bug before the release happened.'),
]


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
    passes = sys.argv[3] if len(sys.argv) > 3 and sys.argv[3] != "-" else None
    max_tok = int(sys.argv[4]) if len(sys.argv) > 4 else 96
    nprompt = int(sys.argv[5]) if len(sys.argv) > 5 else len(PROMPTS)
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
           "ok": False, "runs": []}
    try:
        if not wait_health(port, proc):
            res["error"] = "server did not become healthy"
            return
        tot_d = tot_a = 0
        for name, prompt in PROMPTS[:nprompt]:
            body = json.dumps({
                "model": "x",
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.0, "top_k": 1, "max_tokens": max_tok,
                "stream": False,
                "chat_template_kwargs": {"enable_thinking": True},
            }).encode()
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions", data=body,
                headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=1800) as r:
                resp = json.loads(r.read())
            tm = resp.get("timings") or {}
            d = tm.get("draft_n") or 0
            a = tm.get("draft_n_accepted") or 0
            tot_d += d
            tot_a += a
            res["runs"].append({"prompt": name, "draft_n": d,
                                "accepted": a, "predicted_n": tm.get("predicted_n")})
        res.update({
            "ok": True, "draft_n": tot_d, "accepted": tot_a,
            "rate": round(tot_a / tot_d, 4) if tot_d else None,
            "pct": round(100.0 * tot_a / tot_d, 1) if tot_d else None,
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
        res["timing_lines"] = [ln.strip()
                               for ln in open(logp, errors="replace")
                               if "draft acceptance =" in ln][-2:]
        print(json.dumps(res))


if __name__ == "__main__":
    main()
