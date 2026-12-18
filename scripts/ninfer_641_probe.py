#!/usr/bin/env python3
"""Job-641 forensics probe: replay the divergent LCB questions against a live
ninfer-serve (port arg) with the exact LCB call shape
(reasoning_effort=none, temp 0, max_tokens 4096, non-stream) and print raw
finish_reason/content/reasoning lengths. argv[1] = tag, argv[2] = port."""
import json, sys, urllib.request as ur

sys.path.insert(0, "/home/caimlas/git/LiveCodeBench")
from lcb_runner.prompts.code_generation import PromptConstants, get_generic_question_template_answer

TAG = sys.argv[1] if len(sys.argv) > 1 else "on"
PORT = int(sys.argv[2]) if len(sys.argv) > 2 else 18150
BASE = f"http://127.0.0.1:{PORT}/v1/chat/completions"

OUT = "/home/caimlas/git/LiveCodeBench/output/Inkling-2-Mini Q8 NInfer 0.19 DSpark (V100)/Scenario.codegeneration_1_0.0.json"
QUESTIONS = ["2784", "2785", "2882", "2884", "2730", "2850"]  # 4 ninfer-only empties, 1 shared empty, 1 ninfer-passed control
data = {x["question_id"]: x for x in json.load(open(OUT))}

class Q:
    def __init__(self, d):
        self.question_content = d["question_content"]
        self.starter_code = d["starter_code"]

for qid in QUESTIONS:
    d = data[qid]
    msgs = [
        {"role": "system", "content": PromptConstants.SYSTEM_MESSAGE_GENERIC},
        {"role": "user", "content": get_generic_question_template_answer(Q(d))},
    ]
    for effort in ("none", "default"):
        body = {"model": "local/ninfer-inkling-v100", "messages": msgs,
                "temperature": 0.0, "max_tokens": 4096, "top_p": 1.0,
                "frequency_penalty": 0, "presence_penalty": 0, "n": 1, "stream": False}
        if effort != "default":
            body["reasoning_effort"] = effort
        req = ur.Request(BASE, json.dumps(body).encode(), {"Content-Type": "application/json"})
        try:
            resp = json.load(ur.urlopen(req, timeout=600))
            ch = resp["choices"][0]
            msg = ch["message"]
            content = msg.get("content") or ""
            rc = msg.get("reasoning_content") or ""
            print(f"[{TAG}] {qid} effort={effort}: finish={ch.get('finish_reason')} "
                  f"content_len={len(content)} reasoning_len={len(rc)} "
                  f"usage={resp.get('usage', {}).get('completion_tokens')} "
                  f"content_head={content[:80]!r}", flush=True)
        except Exception as e:
            print(f"[{TAG}] {qid} effort={effort}: ERROR {e!r}", flush=True)
    # determinism check: second identical none-request
    body = {"model": "local/ninfer-inkling-v100", "messages": msgs, "temperature": 0.0,
            "max_tokens": 4096, "top_p": 1.0, "reasoning_effort": "none", "n": 1, "stream": False}
    req = ur.Request(BASE, json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        resp = json.load(ur.urlopen(req, timeout=600))
        ch = resp["choices"][0]
        content = ch["message"].get("content") or ""
        print(f"[{TAG}] {qid} effort=none REPEAT: finish={ch.get('finish_reason')} "
              f"content_len={len(content)} head={content[:80]!r}", flush=True)
    except Exception as e:
        print(f"[{TAG}] {qid} effort=none REPEAT: ERROR {e!r}", flush=True)
