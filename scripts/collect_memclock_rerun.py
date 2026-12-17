#!/usr/bin/env python
"""Collect the 2026-12-17 memory-clock-fix re-probe legs (pp512/tg128) into
bench_results.json + progress.json, tagging old rows 'pre-fix' and new 'post-fix'.

Job map is embedded: (key) -> (bench_results entry, card, pre-fix old pp512/tg128).
Idempotent: re-running just overwrites the same *-postfix entries.
"""
import json, glob, os, subprocess, sys

REPO = '/home/caimlas/llm-benchmarks'
D = "2026-12-17T01:00:00+00:00"

# key: probe result name (/tmp/pp_probe_<key>.json); model file for entry naming
MAP = {
 'inkq8-v100-r':   ('Inkling-2-Mini-Q8_0.gguf [prefill]', 'V100'),
 'inkq4nl-v100-r': ('Inkling-2-Mini-IQ4_NL.gguf [prefill]', 'V100'),
 'lucev100-r':     ('luceqwen4-fast-regime [prefill]', 'V100'),
 'basev100-r':     ('Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf [prefill]', 'V100'),
 'inkq4nl-3090-r': ('Inkling-2-Mini-Q8_0.gguf [prefill]', 'RTX 3090'),
 'inkq2xxs-3090-r':('Inkling-2-Mini-Q8_0.gguf [prefill]', 'RTX 3090'),
 'luce3090-r':     ('luceqwen4-fast-regime [prefill]', 'RTX 3090'),
 'base3090-r':     ('Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf [prefill]', 'RTX 3090'),
}
# 3090 inkling lanes probe DIFFERENT quants than the V100 q8 row; keep files explicit
FILE = {
 'inkq8-v100-r':   'Inkling-2-Mini-Q8_0.gguf',
 'inkq4nl-v100-r': 'Inkling-2-Mini-IQ4_NL.gguf',
 'inkq4nl-3090-r': 'Inkling-2-Mini-IQ4_NL.gguf',
 'inkq2xxs-3090-r':'Inkling-2-Mini-UD-IQ2_XXS.gguf',
 'lucev100-r':     'LuceQwen4-35B-Fast-UD-Q4_K_XL',
 'luce3090-r':     'LuceQwen4-35B-Fast-UD-Q4_K_XL',
 'basev100-r':     'Qwen4-35B-A3B-UD-Q4_K_M',
 'base3090-r':     'Qwen4-35B-A3B-UD-Q4_K_M',
}

def main():
    br = json.load(open(f'{REPO}/bench_results.json'))
    got = {}
    for key in MAP:
        f = f'/tmp/pp_probe_{key}.json'
        if not os.path.exists(f):
            print('MISSING', key); continue
        got[key] = json.load(open(f))
    if not got:
        print('nothing to collect yet'); return 1
    for key, d in got.items():
        entry, card = MAP[key]
        e = br.setdefault(entry, {})
        if key.endswith('3090-r'):
            slot = e.setdefault('memclock_fix_rerun_3090', {})
        else:
            slot = e.setdefault('memclock_fix_rerun_v100', {})
        slot[key] = {"pp512": d['pp512'], "tg128": d['tg128'], "gpu": card,
                     "date": D, "note": "post memory-frequency fix; llama-bench b13171 -p512 -n128 -r2 fa q8kv, idle card"}
        print(f"{key:16} pp512={d['pp512']} tg128={d['tg128']}")
    json.dump(br, open(f'{REPO}/bench_results.json','w'), indent=1)
    print('bench_results updated for', len(got), 'keys')

if __name__ == '__main__':
    sys.exit(main() or 0)
