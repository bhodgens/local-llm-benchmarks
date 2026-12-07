#!/usr/bin/env python3
"""Send the exact LCB generic-template prompt for 1873_A to the local server, greedy,
max_tokens 2048, and record the raw response shape (content vs reasoning_content)."""
import json, sys, urllib.request, os
sys.path.insert(0, "/home/caimlas/git/LiveCodeBench")
from lcb_runner.lm_styles import LMStyle
from lcb_runner.prompts.code_generation import format_prompt_generation

TAG, PORT = sys.argv[1], sys.argv[2]

# same selection the runner uses: release_latest, first 5 by qid sort -> qid 1873_A
from lcb_runner.benchmarks.code_generation import load_code_generation_dataset
probs = load_code_generation_dataset(release_version="release_latest")
prob = probs[0]   # runner does benchmark[:num_problems] with no sort
msgs = format_prompt_generation(prob, LMStyle.OpenAIChat)

body = json.dumps({"model": "x", "messages": msgs, "temperature": 0.0,
                   "max_tokens": 2048, "stream": False}).encode()
req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions",
                             data=body, headers={"Content-Type": "application/json"})
with urllib.request.urlopen(req, timeout=900) as r:
    resp = json.loads(r.read())

ch = resp["choices"][0]
msg = ch["message"]
content = msg.get("content") or ""
reason = msg.get("reasoning_content") or ""
out = {
    "tag": TAG,
    "qid": prob.question_id,
    "title": prob.question_title,
    "finish_reason": ch.get("finish_reason"),
    "usage": resp.get("usage"),
    "content_len": len(content),
    "content_fences": content.count("```"),
    "content_head": content[:300],
    "reasoning_len": len(reason),
    "reasoning_head": reason[:200],
    "reasoning_tail": reason[-200:],
}
print(json.dumps(out, indent=1))
