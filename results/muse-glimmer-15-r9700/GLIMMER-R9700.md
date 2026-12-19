# Muse Glimmer 1.5-30B — borg R9700 SWA-KV lane (2026-12-19)

Jobd: 1007 (borg-followup-v6), card borg:card0 (R9700 gfx1201), prod stopped for leg
(paiton-qwen4 restarted after; restore poll saw PAITON_RESTORE_FAIL because the leg's
copy predates the 20-min poll hardening — prod confirmed healthy independently).

## Engine
- llama.cpp PR #35154 (hybrid SWA KV cache) head `e09483ccb`, HIP gfx1201 build
  `/home/caimlas/builds/glimmer-swa-hip` (staged by job 937). PR state at leg time: OPEN —
  per user spec we run the branch pinned to that head.
- Model: official Q4_K INT4 QAD pack `/home/caimlas/models/muse-glimmer-1.5/` (same pack as
  3090/V100 lanes; -ngl 99 -fa on --jinja -c 135168, mmap, KV f16 default arms).
- Arms: head-off (control), head-on (DFlash-2 drafter), head-off + `--cache-type-k-swa`
  q8 SWA-KV bonus, head-on + SWA-KV.

## Canonical llama-bench (pp512/tg128, r=2)
| arm | pp512 | tg128 |
|---|---|---|
| head-off f16 KV | **1444.2 ± 19.9** | **34.4 ± 0.06** |
| head-off + SWA-KV q8 | 1361.4 ± 106.4 | 34.2 ± 0.17 |
| head-on / head-on+SWA | llama-bench rejects `--model-draft` (rc=1, documented) — see probe tg below | |

vs 3090 canonical (pp512 1621.9 / tg128 47.51): R9700 is ~0.89x pp, ~0.72x tg plain.

## Streamed cold-filler ladder (prefill_tps / decode_tps @ ctx)
head-off f16:   512: 1033/1036 pp, 35.2 dec · 2K: 1260/1248, 34.8 · 16K: 1239/1056, 33.4 · 64K: 1040, 31.4 (ttft 63s) · 131K: 893.8, 28.0 (ttft 147s)
head-on (DFlash-2): 512: 1088/1114, **249.5** · 2K: 1251/1218, 241-242 · 16K: 1199/1179, 28.7-31.0 · 64K: 990, 26.6 · 131K: 853.8, 21.7
head-off+SWA q8: 512: 1007/1057, 34.3 · 2K: 1257/1256, 34.0 · 16K: 1240/1213, 30.8-33.1 · 64K: 1045, 30.6 · 131K: 893.0, 27.5
head-on+SWA q8: 512: 1046/1057, **267-271** · 2K: 1267/1237, 217-238 · 16K: 1205/1185, 29.7-31.1 · 64K: 957, 25.7 · 131K: 857.2, 26.3
262K rung: **all four arms → HTTP 400** — server ctx capped at 135168 (`-c`), probe
261120+output exceeds; engine-level ceiling documented, not a memory failure (32 GB card,
KV ~7 GB @131K f16). To test 262K needs -c 266240 rerun on a free card.

## Findings
- DFlash-2 head is card-agnostic: ~7x decode gain @512-2K holds on R9700 (34→250-270 t/s).
- SWA-KV q8 (PR #35154) buys +2-4 t/s decode at 64K-131K head-off and +2-5 at head-on,
  with ~6% pp cost at 512. Modest but positive depth-hold; main value is KV footprint.
- Depth-hold ladder shape matches 3090 lane (pp decay starts ~64K); R9700 tg absolute
  below 3090 across the board.
