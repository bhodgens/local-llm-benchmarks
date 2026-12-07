#!/usr/bin/env python3
"""Single long LCB generation at a given T to see whether the model now closes a code fence."""
import json, os, signal, subprocess, sys, time, urllib.request

REPO = "/home/caimlas/git/bhodgens-llama.cpp"
RES = "/home/caimlas/llm-benchmarks/results"
T = int(sys.argv[1]); NMAX = int(sys.argv[2]); PORT = 8197

def lcb_msgs(idx):
    cwd = os.getcwd(); os.chdir("/home/caimlas/git/LiveCodeBench")
    sys.path.insert(0, "/home/caimlas/git/LiveCodeBench")
    from lcb_runner.lm_styles import LMStyle
    from lcb_runner.prompts.code_generation import format_prompt_generation
    from lcb_runner.benchmarks.code_generation import load_code_generation_dataset
    probs = load_code_generation_dataset(release_version="release_latest")
    out = format_prompt_generation(probs[idx], LMStyle.OpenAIChat), probs[idx].question_id
    os.chdir(cwd)
    return out

msgs, qid = lcb_msgs(0)
env = dict(os.environ, CUDA_VISIBLE_DEVICES="0", LLAMA_LOOPED_PASSES=str(T))
log = open(f"{RES}/ws4lcb-server-T{T}.log", "w")
p = subprocess.Popen([REPO + "/build-cuda/bin/llama-server", "-m", "/home/caimlas/models/bonsai-looped-f32.gguf",
                      "-ngl", "999", "-fa", "on", "-c", "4096", "--port", str(PORT), "--parallel", "1"],
                     cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT)
try:
    for _ in range(180):
        time.sleep(2)
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=3).read(); break
        except Exception:
            if p.poll() is not None: raise SystemExit("server died")
    body = json.dumps({"model": "x", "messages": msgs, "temperature": 0.0, "top_k": 1,
                       "max_tokens": NMAX, "stream": False,
                       "chat_template_kwargs": {"enable_thinking": True}}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        resp = json.loads(r.read())
    ch = resp["choices"][0]; msg = ch["message"]
    content = msg.get("content") or ""; reason = msg.get("reasoning_content") or ""
    out = {"T": T, "qid": qid, "nmax": NMAX, "finish_reason": ch.get("finish_reason"),
           "usage": resp.get("usage"), "content_len": len(content),
           "content_fences": content.count("```"), "reasoning_len": len(reason),
           "content": content, "reasoning": reason}
    with open(f"{RES}/ws4-lcb-T{T}-n{NMAX}.json", "w") as f:
        json.dump(out, f, indent=1)
    print(f"T={T} qid={qid} finish={ch.get('finish_reason')} content_len={len(content)} "
          f"fences={content.count('```')} reason_len={len(reason)} toks={resp.get('usage',{}).get('completion_tokens')}", flush=True)
finally:
    p.send_signal(signal.SIGINT)
    try: p.wait(timeout=30)
    except Exception: p.kill()
