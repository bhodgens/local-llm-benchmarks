#!/usr/bin/env python3
"""WS26 Run 3 (baseline part): classify failure signatures in the existing ws25 proxy logs."""
import json, os, re

def deg(text):
    if not text:
        return 0.0
    lines = [l for l in text.splitlines() if l.strip()]
    if not lines:
        return 0.0
    bad = 0
    for l in lines:
        letters = sum(c.isalpha() for c in l)
        digits = sum(c.isdigit() for c in l)
        if len(l) > 20 and digits > 3 * max(letters, 1):
            bad += 1
    runs = re.findall(r'(?:\d+\s){8,}|[\d.]{14,}|[{}()\[\]|]{12,}', text)
    return min(1.0, bad / len(lines) + 0.2 * min(len(runs), 3))

def tail_collapse(text):
    """True if the final ~600 chars are dominated by one repeated token
    (single digit, big digit run, or repeated short word) — the degenerate signature."""
    t = text[-600:] if len(text) > 600 else text
    if len(t) < 50:
        return False
    # repeated single char (digit/symbol) run
    if re.search(r'(\d)\1{40,}', t) or re.search(r'[^\w\s]{20,}', t):
        return True
    # repeated digit-run token
    m = re.findall(r'\d[\d,.]{30,}', t)
    if m:
        return True
    # same short token repeated many times in tail
    words = re.findall(r'\S+', t)
    if words:
        from collections import Counter
        w, c = Counter(words).most_common(1)[0]
        if len(w) <= 12 and c >= 15:
            return True
    return False

def classify(recs, label, show=3):
    crash = ramble = 0
    lines = []
    for i, r in enumerate(recs):
        full = (r.get('reasoning_text') or '') + '\n' + (r.get('content') or '')
        if r.get('finish_reason') != 'stop':
            tc = tail_collapse(full)
            if tc:
                crash += 1
            else:
                ramble += 1
            lines.append((i, tc, r.get('completion_tokens'), repr(full[-100:])))
    print(label)
    for i, tc, tk, tl in lines[:len(lines)]:
        print(f'  nonstop{i} tok={tk} collapse={int(tc)} tail={tl}')
    print(f'  => fail(non-stop): crash/degenerate={crash} coherent-ramble={ramble}')
    return crash, ramble

import sys
tags = sys.argv[1:] or ['ws25-T1-n4096', 'ws25-T2-n4096', 'ws25-T3-n4096']
for tag in tags:
    path = f'/home/caimlas/llm-benchmarks/results/{tag}-proxy.jsonl'
    if not os.path.exists(path):
        print(tag, 'MISSING'); continue
    recs = [json.loads(l) for l in open(path) if l.strip()]
    classify(recs, tag)
