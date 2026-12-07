#!/usr/bin/env python3
"""WS4: full probe matrix on socrates. Starts one server per T, runs greedy probes
with per-token logprobs, saves raw JSON to ~/llm-benchmarks/results/."""
import json, os, signal, subprocess, sys, time, urllib.request

REPO = "/home/caimlas/git/bhodgens-llama.cpp"
BIN = REPO + "/build-cuda/bin/llama-server"
MODEL = "/home/caimlas/models/bonsai-looped-f32.gguf"
RES = "/home/caimlas/llm-benchmarks/results"
PREFIX = sys.argv[1] if len(sys.argv) > 1 else ""
PORT = 8199

PROMPT_B = 'def add(a: int, b: int) -> int:\n    """Return the sum of a and b."""'
PROMPT_A = "Name three French rivers."

def lcb_prompt():
    cwd = os.getcwd()
    os.chdir("/home/caimlas/git/LiveCodeBench")
    sys.path.insert(0, "/home/caimlas/git/LiveCodeBench")
    from lcb_runner.lm_styles import LMStyle
    from lcb_runner.prompts.code_generation import format_prompt_generation
    from lcb_runner.benchmarks.code_generation import load_code_generation_dataset
    probs = load_code_generation_dataset(release_version="release_latest")
    out = format_prompt_generation(probs[0], LMStyle.OpenAIChat)
    os.chdir(cwd)
    return out

def start(T):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="0", LLAMA_LOOPED_PASSES=str(T))
    log = open(f"{RES}/ws4{PREFIX}-server-T{T}.log", "w")
    p = subprocess.Popen([BIN, "-m", MODEL, "-ngl", "999", "-fa", "on", "-c", "4096",
                          "--port", str(PORT), "--parallel", "1", "--no-warmup"],
                         cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT)
    for _ in range(180):
        time.sleep(2)
        if p.poll() is not None:
            raise RuntimeError(f"server T={T} died rc={p.returncode}")
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=3).read()
            return p
        except Exception:
            pass
    raise RuntimeError(f"server T={T} never became healthy")

def probe(tag, T, nmax, pclass, msgs):
    body = json.dumps({
        "model": "x", "messages": msgs, "temperature": 0.0, "top_k": 1,
        "max_tokens": nmax, "stream": False, "logprobs": True, "top_logprobs": 1,
        "chat_template_kwargs": {"enable_thinking": True},
    }).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions",
                                 data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        resp = json.loads(r.read())
    ch = resp["choices"][0]
    msg = ch["message"]
    lp = ch.get("logprobs") or {}
    out = {
        "tag": tag, "T": T, "prompt_class": pclass, "nmax": nmax,
        "finish_reason": ch.get("finish_reason"), "usage": resp.get("usage"),
        "content": msg.get("content") or "", "reasoning": msg.get("reasoning_content") or "",
        "reasoning_tokens": lp.get("reasoning_content") or [],
        "content_tokens": lp.get("content") or [],
    }
    out["content_len"] = len(out["content"])
    out["reasoning_len"] = len(out["reasoning"])
    with open(f"{RES}/ws4{PREFIX}-{tag}.json", "w") as f:
        json.dump(out, f, indent=1)
    print(f"{tag:22s} T={T} n={nmax:3d} finish={str(ch.get('finish_reason')):8s} "
          f"content_len={out['content_len']:5d} reason_len={out['reasoning_len']:5d} "
          f"reason_toks={len(out['reasoning_tokens']):3d} content_toks={len(out['content_tokens']):3d} "
          f"prompt_toks={resp.get('usage',{}).get('prompt_tokens')}", flush=True)

MSGS = {"a": [{"role": "user", "content": PROMPT_A}],
        "b": [{"role": "user", "content": PROMPT_B}],
        "c": lcb_prompt()}
print("prompt_c first user msg chars:", len(MSGS["c"][0]["content"]), flush=True)

plan = []
# grouped by T so each server loads once (cheap on V100 time, expensive on load)
for T in (1, 2, 3):
    # Experiment 1: length sweep, fixed code-completion prompt
    for n in (16, 32, 64):
        plan.append((f"len-T{T}-n{n}", T, n, "b"))
    # Experiment 2: prompt-class sweep (T=3 class sweep is cheap extra evidence)
    for pc in ("a", "b", "c"):
        plan.append((f"cls-{pc}-T{T}-n64", T, 64, pc))

cur_T, cur_proc = None, None
try:
    for tag, T, n, pc in plan:
        if T != cur_T:
            if cur_proc:
                cur_proc.send_signal(signal.SIGINT)
                try: cur_proc.wait(timeout=30)
                except Exception: cur_proc.kill()
                time.sleep(3)
            print(f"--- starting server T={T} ---", flush=True)
            cur_proc = start(T); cur_T = T
        probe(tag, T, n, pc, MSGS[pc])
finally:
    if cur_proc:
        cur_proc.send_signal(signal.SIGINT)
        try: cur_proc.wait(timeout=30)
        except Exception: cur_proc.kill()
print("WS4 DONE", flush=True)
