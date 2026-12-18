#!/usr/bin/env python3
"""Job-641 v5 probe: validate reasoning_effort=low @4096 (exact LCB harness shape,
spec ON default server). argv[1]=tag argv[2]=port. cwd must be LiveCodeBench root."""
import json, os, sys, urllib.request as ur
assert os.path.exists("lcb_runner/prompts/few_shot_examples/generation/func.json"), "cwd must be LiveCodeBench root"
sys.path.insert(0, os.getcwd())
from lcb_runner.prompts.code_generation import PromptConstants, get_generic_question_template_answer

TAG = sys.argv[1] if len(sys.argv) > 1 else "v5"
PORT = int(sys.argv[2]) if len(sys.argv) > 2 else 18150
BASE = f"http://127.0.0.1:{PORT}/v1/chat/completions"
MODEL = "local/ninfer-inkling-v100"

OUT = "/home/caimlas/git/LiveCodeBench/output/Inkling-2-Mini Q8 NInfer 0.19 DSpark (V100)/Scenario.codegeneration_1_0.0.json"
QUESTIONS = ["2784", "2785", "2882", "2884", "2730", "2850", "1883_B", "2810"]
data = {x["question_id"]: x for x in json.load(open(OUT))}

class Q:
    def __init__(self, d):
        self.question_content = d["question_content"]
        self.starter_code = d["starter_code"]

ok = 0
for qid in QUESTIONS:
    d = data[qid]
    msgs = [{"role": "system", "content": PromptConstants.SYSTEM_MESSAGE_GENERIC},
            {"role": "user", "content": get_generic_question_template_answer(Q(d))}]
    body = {"model": MODEL, "messages": msgs, "temperature": 0.0, "max_tokens": 4096,
            "top_p": 1.0, "reasoning_effort": "low", "n": 1, "stream": False}
    req = ur.Request(BASE, json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        resp = json.load(ur.urlopen(req, timeout=900))
        ch = resp["choices"][0]
        msg = ch["message"]
        content = msg.get("content") or ""
        rc = msg.get("reasoning_content") or ""
        if content.strip():
            ok += 1
        print(f"[{TAG}] {qid} effort=low max=4096: finish={ch.get('finish_reason')} "
              f"content_len={len(content)} reasoning_len={len(rc)} head={content[:60]!r}", flush=True)
    except Exception as e:
        print(f"[{TAG}] {qid} effort=low: ERROR {e!r}", flush=True)
print(f"[{TAG}] non-empty content: {ok}/{len(QUESTIONS)}", flush=True)
