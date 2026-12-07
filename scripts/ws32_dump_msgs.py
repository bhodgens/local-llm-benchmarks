#!/usr/bin/env python3
"""WS32: dump exact LCB chat messages for given qids (same path as ws25_run.py uses)."""
import json, sys, os
sys.path.insert(0, os.path.expanduser("~/git/LiveCodeBench"))
from lcb_runner.benchmarks import load_code_generation_dataset
from lcb_runner.runner.scenario_router import format_prompt_generation
from lcb_runner.lm_styles import LMStyle
QIDS = sys.argv[1:]
bm = load_code_generation_dataset(os.environ.get("LCB_REL", "release_latest"))
by = {p.question_id: p for p in bm}
out = {}
for q in QIDS:
    msgs = format_prompt_generation(by[q], LMStyle.OpenAIChat)
    out[q] = msgs
json.dump(out, open("/home/caimlas/ws32-prompts/lcb_msgs.json", "w"))
print("wrote", list(out), {q: sum(len(m["content"]) for m in out[q]) for q in out})
