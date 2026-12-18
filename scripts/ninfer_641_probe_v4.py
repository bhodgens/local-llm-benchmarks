#!/usr/bin/env python3
"""Job-641 v4 probe: does effort=none + bigger budget resolve the LCB empties?
Run with cwd=/home/caimlas/git/LiveCodeBench. argv[1]=tag argv[2]=port."""
import json, os, sys, urllib.request as ur
assert os.path.exists("lcb_runner/prompts/few_shot_examples/generation/func.json"), "cwd must be LiveCodeBench root"
sys.path.insert(0, os.getcwd())
from lcb_runner.prompts.code_generation import PromptConstants, get_generic_question_template_answer

TAG = sys.argv[1] if len(sys.argv) > 1 else "v4"
PORT = int(sys.argv[2]) if len(sys.argv) > 2 else 18150
BASE = f"http://127.0.0.1:{PORT}/v1/chat/completions"
MODEL = "local/ninfer-inkling-v100"

OUT = "/home/caimlas/git/LiveCodeBench/output/Inkling-2-Mini Q8 NInfer 0.19 DSpark (V100)/Scenario.codegeneration_1_0.0.json"
QUESTIONS = ["2784", "2785", "2884", "2730", "2850"]  # 4 loop-empties + 1 control (clean at 4096)
data = {x["question_id"]: x for x in json.load(open(OUT))}

class Q:
    def __init__(self, d):
        self.question_content = d["question_content"]
        self.starter_code = d["starter_code"]

def call(msgs, effort, maxtok):
    body = {"model": MODEL, "messages": msgs, "temperature": 0.0, "max_tokens": maxtok,
            "top_p": 1.0, "frequency_penalty": 0, "presence_penalty": 0, "n": 1, "stream": False}
    if effort:
        body["reasoning_effort"] = effort
    req = ur.Request(BASE, json.dumps(body).encode(), {"Content-Type": "application/json"})
    resp = json.load(ur.urlopen(req, timeout=900))
    ch = resp["choices"][0]
    msg = ch["message"]
    return ch.get("finish_reason"), (msg.get("content") or ""), (msg.get("reasoning_content") or "")

for qid in QUESTIONS:
    d = data[qid]
    msgs = [{"role": "system", "content": PromptConstants.SYSTEM_MESSAGE_GENERIC},
            {"role": "user", "content": get_generic_question_template_answer(Q(d))}]
    for effort, maxtok in (("none", 16384), (None, 16384)):
        lbl = effort or "server-default"
        try:
            fr, content, rc = call(msgs, effort, maxtok)
            print(f"[{TAG}] {qid} effort={lbl} max={maxtok}: finish={fr} content_len={len(content)} "
                  f"reasoning_len={len(rc)} content_head={content[:60]!r} reasoning_tail={rc[-140:]!r}",
                  flush=True)
        except Exception as e:
            print(f"[{TAG}] {qid} effort={lbl} max={maxtok}: ERROR {e!r}", flush=True)
print(f"[{TAG}] done", flush=True)
