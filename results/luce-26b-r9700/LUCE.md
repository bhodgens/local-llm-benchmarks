# LuceLoop-26B-Fast IQ4_NL + DSpark sidecar — borg R9700 native luce_server lane (2026-12-19)

Jobd: 1008 (borg-followup-v6), card borg:card0, prod stopped (trap restored paiton:
PAITON_RESTORED polls=18 ≈9 min cold load — vLLM prod restart is slow; scripts hardened
to 40×30s polls in 4b71f1ea).

## Engine
- Native `luce_server` (Lucebox/LuceLoop), rebuilt by job 938 at `f31770f` for gfx1201+gfx1151.
  Build gate passed: repo HAS a HIP/ROCm path (no CUDA-only block).
- Model `/home/caimlas/models/LuceLoop-26B-Fast-IQ4_NL.gguf` (17.6GB) + sidecar
  `mtp.safetensors` (635,801,416 B, staged Dec-17).
- Head-ON: `--draft /home/caimlas/models/mtp.safetensors` — server log confirms real DSpark
  load: "3 layers + rnn_hidden Markov (rank=256, block=8, folded lm_head=52.1 MiB)".
- Head-OFF: `--no-draft` (true target-only; banner shows `draft = (none)`).

## Results (streamed cold-filler probe; pp = prefill_tps, dec = decode_tps)
| ctx | head-ON | head-OFF |
|---|---|---|
| 512 | 1298/1134 pp, 93-102 dec | 1356/1160 pp, 89-98 dec |
| 2K | 2730/2817, 98.8-108.8 | 2777/2649, 98.2-102.9 |
| 16K | 3455/3420, 80.4-88.2 | 3393/3381, 85.6-94.3 |
| 64K | 3055, 55.6 | 3081, 58.9 |
| 131K | 2679, 48.7 | 2661, 49.8 |

Accept-rate proof (head-on server log): dspark steps with accepted 34.5-54.8%, 1.81-2.11
tok/step (e.g. "accepted=61/177 (2.11/step, 34.5%)").

## Findings
- vs Dec-7 llama.cpp-HIP row (74.5 decode / 3143 pp): luce_server native decode is
  **+25-32% plain** (89-98 vs 74.5) but its short-pp is slower than the Dec-7 number
  (that pp likely used a different bench shape); at 2K+ luce_server pp 2.6-3.4K matches.
- **Vendor claim 2.01x decode w/ DSpark: NOT reproduced on R9700.** Head-ON ≈ head-OFF
  (±5%) at every rung — DSpark's ~1.9-2.1 accepted/step is cancelled by draft+verify
  overhead on this GPU at these ctx sizes; the accept vw profile shows pos_acc collapsing
  after position 2. Net spec gain ≈ 1.0x, not 2x. (On CPU-heavy or slower-decode targets
  the same accept rate would pay off; on a fast R9700 it doesn't.)
- Depth-hold is flat pp 2.7-3.4K through 131K, decode 49-59 at 64-131K.
