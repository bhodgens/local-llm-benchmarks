#!/usr/bin/env python3
"""Ingest strata-hy4 SQ-64 iGPU legs (jobs 952/953) into the house ledger."""
import json, subprocess, datetime, os

REPO = '/home/caimlas/llm-benchmarks'
os.chdir(REPO)

# ---- 1) artifacts snapshot ----
os.makedirs(f'{REPO}/results/hy4-strata-sq/', exist_ok=True)
for f in ('ladder_headon.json', 'ladder_headoff.json', 'ladder_headon_131k.json',
          'ladder_headoff_131k.json', 'canon_headon.json', 'canon_headoff.json',
          'cfg_headon.json', 'cfg_headoff.json'):
    r = subprocess.run(['ssh', '-o', 'ConnectTimeout=8', 'borg',
                        f'cat /home/caimlas/strata-hy4-out/{f} 2>/dev/null'],
                       capture_output=True, text=True, timeout=30)
    if r.stdout.strip():
        open(f'{REPO}/results/hy4-strata-sq/{f}', 'w').write(r.stdout)
# accept-rate proof lines from the engine log (serve_headon.log was empty; engine writes to the install log)
acc = subprocess.run(['ssh', '-o', 'ConnectTimeout=8', 'borg',
                      'grep -iE "\\[spec\\]|drafter|dfly" /home/caimlas/.local/share/strata/install/strata-hy4-flash-sq-64.log 2>/dev/null | tail -60'],
                     capture_output=True, text=True, timeout=30)
open(f'{REPO}/results/hy4-strata-sq/accept_headon_engine.log', 'w').write(acc.stdout)

# ---- 2) bench_results join entries ----
br = json.load(open(f'{REPO}/bench_results.json'))
key = 'Hy4-Flash-SQ-64.strata [dflat-sq64-iGPU]'
br[key] = {
    'engine': 'strata-hy4 0.1.83 (hip-halo build 158d71b461b2+rocm)',
    'model_id': 'hy4-flash-sq-64',
    'card': 'borg Strix iGPU gfx1151',
    'host': 'borg',
    'entry_name': 'Hy4-Flash-SQ-64.strata',
    'head': 'dfly2 ON',
    'streamctx': {
        '512':   {'prefill': [438.5, 428.4], 'decode': [29.3, 33.1]},
        '2048':  {'prefill': [617.7, 616.6], 'decode': [28.5, 30.9]},
        '16384': {'prefill': [640.7, 617.7], 'decode': [23.8, 27.1]},
    },
    'jobs': ['952'],
    'recorded': datetime.datetime.now(datetime.UTC).isoformat(timespec='seconds'),
    'notes': 'SQ-64 mmap from NVMe (no load phase); 131K rung 400s (filler>max-ctx), retry queued',
}
key_off = 'Hy4-Flash-SQ-64.strata [dflat-sq64-iGPU-off]'
br[key_off] = {
    'engine': 'strata-hy4 0.1.83 (hip-halo)',
    'model_id': 'hy4-flash-sq-64',
    'card': 'borg Strix iGPU gfx1151',
    'host': 'borg',
    'entry_name': 'Hy4-Flash-SQ-64.strata',
    'head': 'off (control)',
    'streamctx': {
        '512':   {'prefill': [442.6, 406.3], 'decode': [29.7, 32.6]},
        '2048':  {'prefill': [608.6, 608.2], 'decode': [30.4, 25.5]},
        '16384': {'prefill': [620.2, 622.6], 'decode': [23.0, 22.2]},
    },
    'jobs': ['953'],
    'recorded': datetime.datetime.now(datetime.UTC).isoformat(timespec='seconds'),
}
json.dump(br, open(f'{REPO}/bench_results.json', 'w'), indent=1)

# ---- 3) progress row ----
d = json.load(open(f'{REPO}/results/progress.json'))
row = {
    'name': 'Hy4-Flash SQ-64 (Strata iGPU, DFly2)',
    'model': 'tencent/Hy4-flash via strata-engine/Hy4-Flash-Strata SQ-64 + Engram-Q8 (sha b2cc38fe/ab0cf9b3)',
    'card': 'Strix iGPU (gfx1151, 124GiB UMA)',
    'host': 'borg',
    'engine': 'strata-hy4 0.1.83 hip-halo (commit 4f07a6b18)',
    'head': 'dfly2 ON — fired: 1.266 accepted drafts/verify step, histogram 65/71/48/15..., K=7 adaptive tree; benefit mild at depth (16K +12%, 2K +6%) ~neutral at 512',
    'speed': 'pp512 ~434, pp16K ~629 (RISES with depth), decode 31.2/29.7/25.5 head-on, 31.2/28.0/22.6 head-off; 131K pending rerun',
    'lcb': None, 'tau2': None,
    'jobs': ['952', '953'],
    'recorded': '2026-12-19T08:05:00+00:00',
    'notes': 'STRATA SQ-REGIME ANTI-COLLAPSE CONFIRMED vs llama.cpp offload (7af3fea: pp 180->65 @131K collapse, +49/+32/+16% head). Here resident-flat like ERNIE: pp RISES 434->629 512->16K; head benefit neutral on iGPU (verify cost, m8 117ms). DFly2 native to strata-hy4 (no separate dfly GGUF needed; --dfly-model optional external Q8_0). Packs: SQ-64 62.03GB + Engram 67.58GB on NVMe mmap.',
}
d['models'] = [m for m in d['models'] if m.get('name') != row['name']]
d['models'].append(row)
json.dump(d, open(f'{REPO}/results/progress.json', 'w'), indent=1)

# ---- 4) QUEUE.md ----
q = open(f'{REPO}/QUEUE.md').read()
q += ('\n- 2026-12-19 STRATA-HY4 iGPU DONE (jobs 952/953, results/hy4-strata-sq/): SQ-64 resident-flat — '
      'pp 434@512 -> 629@16K (rises; llama.cpp offload collapsed 180->65), decode ~31/29/25 on vs 31/28/22 off, '
      'DFly2 mild at depth (+12% 16K); 131K rung 400s = filler exceeded --max-context 131072, rerun at 0.98x queued; R9700 legs 954/955 in chain (flashnext prod loop is pre-existing /root/strata-0211 deletion — owner fix, trap restart will not cure it).\n')
open(f'{REPO}/QUEUE.md', 'w').write(q)
print('ingest done')
