# V100 Strata dormant-switch A/B sweep (task #6) — 2026-12-19

Lane: Qwen4 GSQ-RCO IQ3_XXS + Strata PR#9651 build-v100 (q4_lite geometry, sm_70,
@217f15d, engine 0.1.79) on Tesla V100 32GB, MTP --spec 3, parallel 2.
Arming path: lane JSON `"env"` dict -> serve/server.py child_env (verified line
~4431) -> engine process. No rebuild needed: all 10 switch strings present in the
Dec-14 binary (`strings` check; GR_V70 lives in libstrata_kernels.a, also armed).

Harness: scripts/job_v100_switch_ab.sh -> photon_probe.py streamed ladder
(ctx 512/12288/131072/262144, ptok 516/11762/124274/248920, T=0, 1 rep/rung,
2 baseline reps interleaved as drift bracket). Jobs: pilot 827/833-842 (ran under
V100 co-tenancy incl. Cascade-3 job 916 -> absolute deltas NOT usable, kept for
reference), clean round 917-929 (contention-free, FIFO serial), round-3 tie-out
961-963 for the pp512 rung, quality gates 855/964/965.

Baseline (median of clean-round baseline-r2/r3): pp 463/1877/1897/1670,
decode 148/156/129/120. Reproduces the stock record (1,334/1,887/1,675) at
131K/262K; the Dec-15 12K figure (1,334) was pre-memclock-fix.

## Matrix (clean round, delta vs baseline median; pp/dec t/s)

| arm (single switch=1) | pp512 | pp12K | pp131K | pp262K | dec131K | dec262K |
|---|---|---|---|---|---|---|
| baseline (median) | 463 | 1877 | 1897 | 1670 | 128.6 | 119.7 |
| VERIFY_DEVICE_HITS | 434 -6% | 1628 -13% | 1891 -0% | 1674 +0% | 115.5 -10% | 112.4 -6% |
| PLE_COMPACT | 490 +6% | 1826 -3% | 1897 -0% | 1673 +0% | 122.9 -4% | 112.4 -6% |
| PLE_COPY_STREAM | 436 -6% | 1686 -10% | 1846 -3% | 1671 +0% | 118.9 -8% | 113.0 -6% |
| DEQUANT_SIDE | 374 -19% | 1370 -27% | 1692 -11% | 1506 -10% | 114.1 -11% | 113.2 -5% |
| GR_UP75 | 495 +7% | 1802 -4% | 1896 -0% | 1673 +0% | 119.1 -7% | 113.2 -5% |
| GU_SWIGLU | 282 -39% | 1231 -34% | 1888 -0% | 1673 +0% | 120.3 -6% | 118.4 -1% |
| QSA_ROWS | 542 +17% | 1676 -11% | 1897 -0% | 1671 +0% | 116.8 -9% | 113.1 -6% |
| GR_V70 | 373 -20% | 1679 -10% | 1897 -0% | 1672 +0% | 116.7 -9% | 114.7 -4% |
| PF_WMMA | 642 +38% | 1329 -29% | 1895 -0% | 1683 +1% | 108.9 -15% | 123.0 +3% |
| PEER_HEAD_SPLIT+Q8_INPLACE | 426 -8% | 1577 -16% | 1891 -2% | 1672 +0% | 126.7 -1% | 115.8 -3% |

Round-3 tie-out (pp512 only meaningful): baseline-r5 455, pf-wmma 645 (+42%),
qsa-rows 429 (-6% — round-2 +17% did NOT reproduce).

## Reading

- The long-ctx rungs (131K/262K, 65-150 s prefill legs) are the reliable signal:
  every arm lands within noise of baseline or NEGATIVE. No switch wins >5% at
  serving-relevant depth.
- pp512 is cold-jitter dominated (baseline itself swung 345-562 across runs);
  only PF_WMMA repeats its short-prompt win (+38/+42% on two independent rounds).
- PF_WMMA: quality gate PASSED despite the lossy flag — 10/10 greedy byte-identical
  vs baseline, LCB-25q 0.88 / 0 empties. But its 12K leg is -28/-29% both rounds
  and 131K decode -15%/-5%: the WMMA path only helps sub-1K cold prompts. Net zero
  for the lane's serving profile.
- DEQUANT_SIDE, GU_SWIGLU, GR_V70, PEER+Q8 are clear losers on Volta (GU_SWIGLU
  -34% at 12K; GR_V70 claimed bit-exact token-split read but -10..-20% here;
  PEER/Q8 = dual-V100 path, no-op-to-negative on one card as predicted — no P2P
  fallback line, decode within -1..-8%).
- VERIFY_DEVICE_HITS: the 3090-era concern (verification tax on a card that needs it)
  confirmed mildly negative here (-6..-10%) — it is NOT in the sm_70 default table and
  should stay out.
- No combo leg was run: the sweep produced zero confirmed winners, so "best 2 winners"
  is empty by construction.
- QSA_ROWS quality gate (job 965, post-tie-out check): 10/10 greedy byte-identical vs baseline, LCB-25 0.96 / 0 empty — switch is output-safe, just speed-negative at depth (+17% pp512 was jitter; tie-out -6%). Confirms the keep-defaults verdict is a performance call, not a correctness one.

## Ship recommendation (V100 qwen4 row)

KEEP DEFAULTS: ship the stock sm_70 nv-defaults table only; do NOT add any of the ten
tested switches to the V100 Qwen4 GSQ lane config. All measured deltas at serving
depth are 0..-27% (pre-existing table aside). PF_WMMA is quality-safe but only
speeds cold sub-1K prompts while costing mid-depth prefill — not warranted.

## Files

- matrix.json (pilot round, all tags) / matrix_clean.json (authoritative) / matrix.txt
- lane_*.json, engine_*.log, probe_*.log per tag; greedy_*.jsonl + lcb25_*.json (gates)
- scripts/job_v100_switch_ab.sh, scripts/job_v100_switch_quality.sh,
  scripts/collect_v100_switch_matrix.py
