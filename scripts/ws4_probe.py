#!/usr/bin/env python3
"""WS4 probe harness: greedy, per-token logprobs, chat template applied by server.
Usage: ws4_probe.py <port> <tag> <nmax> <prompt_class> <outjson>
prompt_class: a=open-chat b=code-completion c=lcb-reasoning
"""
import json, sys, urllib.request

port, tag, nmax, pclass, outp = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5]

PROMPTS = {
    # (a) open-ended chat, no reasoning expectation
    "a": [{"role": "user", "content": "Name three French rivers."}],
    # (b) plain code completion, no reasoning expectation
    "b": [{"role": "user", "content": 'def add(a: int, b: int) -> int:\n    """Return the sum of a and b."""'}],
    # (c) the exact LCB generic-template prompt the 5-problem set uses (qid 1873_A)
    "c": None,
}

msgs = PROMPTS[pclass]
if msgs is None:
    sys.path.insert(0, "/home/caimlas/git/LiveCodeBench")
    from lcb_runner.lm_styles import LMStyle
    from lcb_runner.prompts.code_generation import format_prompt_generation
    from lcb_runner.benchmarks.code_generation import load_code_generation_dataset
    probs = load_code_generation_dataset(release_version="release_latest")
    msgs = format_prompt_generation(probs[0], LMStyle.OpenAIChat)

body = json.dumps({
    "model": "x", "messages": msgs, "temperature": 0.0, "top_k": 1,
    "max_tokens": nmax, "stream": False, "logprobs": True, "top_logprobs": 1,
    "chat_template_kwargs": {"enable_thinking": True},
}).encode()
req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                             data=body, headers={"Content-Type": "application/json"})
with urllib.request.urlopen(req, timeout=1800) as r:
    resp = json.loads(r.read())

ch = resp["choices"][0]
msg = ch["message"]
content = msg.get("content") or ""
reason = msg.get("reasoning_content") or ""
lp = ch.get("logprobs") or {}
lp_content = lp.get("content") or []
lp_reason = lp.get("reasoning_content") or []

out = {
    "tag": tag, "prompt_class": pclass, "nmax": nmax,
    "finish_reason": ch.get("finish_reason"),
    "usage": resp.get("usage"),
    "content_len": len(content), "reasoning_len": len(reason),
    "content": content, "reasoning": reason,
    "reasoning_tokens": lp_reason, "content_tokens": lp_content,
    "prompt_tokens": resp.get("usage", {}).get("prompt_tokens"),
}
with open(outp, "w") as f:
    json.dump(out, f, indent=1)
print(f"{tag}: finish={ch.get('finish_reason')} content_len={len(content)} "
      f"reason_len={len(reason)} reason_tokens={len(lp_reason)} content_tokens={len(lp_content)} "
      f"prompt_tokens={out['prompt_tokens']}")
