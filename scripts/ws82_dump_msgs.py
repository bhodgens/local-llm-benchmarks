#!/usr/bin/env python3
"""WS82: dump exact LCB chat messages for the hard40 qids (ws63_dump_msgs.py
pattern, hard tier)."""
import json, sys, os
sys.path.insert(0, os.path.expanduser("~/git/LiveCodeBench"))
from lcb_runner.benchmarks import load_code_generation_dataset
from lcb_runner.runner.scenario_router import format_prompt_generation
from lcb_runner.lm_styles import LMStyle
d = json.load(open("/home/caimlas/llm-benchmarks/scripts/lcb-harness/hard40.json"))
qids = d["picked"]
bm = load_code_generation_dataset(os.environ.get("LCB_REL", "release_latest"))
by = {p.question_id: p for p in bm}
out = {}
for q in qids:
    out[q] = format_prompt_generation(by[q], LMStyle.OpenAIChat)
json.dump(out, open("/home/caimlas/ws82-prompts/lcb_msgs_hard40.json", "w"))
print("wrote", len(out), "msgs")
