#!/usr/bin/env python3
"""WS59: dump exact LCB chat messages for the easy75 qids (same composition
path as ws32_dump_msgs.py / ws58 cells)."""
import json, sys, os
sys.path.insert(0, os.path.expanduser("~/git/LiveCodeBench"))
from lcb_runner.benchmarks import load_code_generation_dataset
from lcb_runner.runner.scenario_router import format_prompt_generation
from lcb_runner.lm_styles import LMStyle
d = json.load(open("/home/caimlas/llm-benchmarks/scripts/lcb-harness/easy75.json"))
qids = d["picked"]
bm = load_code_generation_dataset(os.environ.get("LCB_REL", "release_latest"))
by = {p.question_id: p for p in bm}
out = {}
for q in qids:
    out[q] = format_prompt_generation(by[q], LMStyle.OpenAIChat)
json.dump(out, open("/home/caimlas/ws59-prompts/lcb_msgs_easy75.json", "w"))
# cross-check the 5 overlap qids against the old ws32 file (composition parity)
old = json.load(open("/home/caimlas/ws32-prompts/lcb_msgs.json"))
ov = [q for q in qids if q in old]
same = [q for q in ov if out[q] == old[q]]
print("wrote", len(out), "msgs; overlap", len(ov), "identical", len(same))
