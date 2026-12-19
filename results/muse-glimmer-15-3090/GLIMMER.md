# Muse Glimmer 1.5-30B — socrates lanes (2026-12-18/19)

Identity (verified via HF api + model card, all created 2026-12-18):
- `meta-models/Muse-Glimmer-1.5-30B` — Meta's new 30B-class multimodal instruct
  (org=meta-models, license Apache-2.0, weights open: BF16 59.6GB safetensors).
- Arch: dense 52-layer transformer, hidden 6656, GQA 32/2 heads, head_dim 128,
  3:1 sliding(2048)/full hybrid attention, logit-softcap 20, vocab 202048,
  ctx 1,048,576. Vision encoder + projector (image+video input, text output).
  NOT MoE (intermediate 19968 dense MLP). `model_type: muse_glimmer` /
  `muse_glimmer_text`, class `MuseGlimmerForConditionalGeneration`.
- Native head: DFlash-2 drafter (`DFlash2DraftModel`, qwen3-arch 5 layers,
  ~2.8B, QAT W4A16), shipped as `dflash-*.gguf` (1.88 GB) in the GGUF repo
  plus `-assistant` safetensors twins. Head requirement satisfied natively.
- Repos: `-GGUF` (official: Q4_K 15.7GB + mmproj 1.66GB + drafter 1.88GB),
  `-INT4`, `-NVFP4` (Blackwell-only — dead fleet-wide), `-ExecuTorch`,
  unsloth/MLX/exl3 third-party waves same day.

llama.cpp support state (origin/master e922afc6ea @ 2026-12-18 23:46Z):
- Base arch `muse-glimmer` was ALREADY upstream (Muse Glimmer 1.0 era;
  src/models/muse-glimmer.cpp); PR #35153 (1.5 vision/video mtmd+converter)
  MERGED today. `--spec-type draft-dflash` auto-upgrades to draft-dflash2
  for this drafter (block_size=16, mask 201818, n_extract=5).
- PR #35154 (hybrid `--cache-type-k-swa`) still OPEN — not needed for our legs
  (F16 KV). Build: fat CUDA sm_70+sm_86 rel, /ssd/builds/glimmer-src/build/bin.

Fit decision:
- 3090 (24GB): Q4_K 15.7 + drafter 1.9 = 17.6GB resident, F16 KV 131K leg fit
  within ~24GB (n_slots=1); full-resident w/ long-ctx headroom -> PRIMARY.
- V100 (32GB): same GGUF loads fully, sm_70 dequant-FMA path on Q4_K (K-class,
  Volta-safe; no MoE/int8-MMA kernels in play). Draft works (loaded, accepts).
  Measured SECONDARY leg.
- 3060 (11.9GB usable): 15.7GB pack > card. Needs partial offload = CPU-bound
  decode; NOT worth a lane today. 3060 stays on in-flight legs 659/660-epoch work.
- NVFP4: sm_120 only — dead fleet-wide. EXL3 6.0bpw: sm_75+ → 3090-only option,
  not needed (official GGUF native).

## Speed (house regimen: streamed cold-fill ladder + canonical pp512/tg128)

### 3090 primary (jobs 800-805; probes client-streamed, greedy, effort=low)

llama-bench canonical (no draft; job 801): **pp512 = 1621.9 t/s, tg128 = 47.51 t/s**
(llama-bench rejects --model-draft: "invalid parameter" — head leg not available
in canonical harness, streamed arms carry the head numbers instead).

| depth | pp head-off | pp head-on | dec head-off | dec head-on | head gain |
|---|---|---|---|---|---|
| 512   | 1193.4 | 1154.8 | 48.0 | 125.2 (161/89 reps) | ~+160% noisy |
| 2K    | 1338.7 | 1285.5 | 47.6 | 74.3 | +56% |
| 16K   | 1450.6 | 1412.9 | 46.9 | 85.6 | +82% |
| 131K  | 1144.7 | 1126.3 | 42.2 | 49.3 | +17% (rep0 59.1 / rep1 39.5) |

Accept-rate proof (server log, draft-dflash2): mean accept len 2.6–7.1,
acceptance 0.11–0.41 on random-word filler; healthy short-prompt arm 0.32/5.77
and warmup 1.0 (2/2). Decode gain is real but NOISY across reps — 128-token
decode legs under spec hit block-boundary quantization; depth-decay visible
(16K +82% → 131K +17%) = Volta-free but spec-eff collapse at long ctx.
VRAM: 18.0GB used (nvidia-smi during head-on).

### V100 secondary (jobs 808-809, ladder 512/2K/16K, c=33792)

| depth | pp off | pp on | dec off | dec on |
|---|---|---|---|---|
| 512  | 599.0 | 545.5 | 42.7 | 68.0 |
| 2K   | 727.7 | 693.9 | 42.4 | 32.6 |
| 16K  | 726.4 | 706.7 | 40.0 | 36.7 |

Volta loads the arch clean (Q4_K dequant-FMA, as predicted — no IQ/MMQ dead-ends).
Bare decode 40-43 ≈ 3090's 47-48 minus ~13%. BUT head is NET-NEGATIVE at
2K/16K depth on sm_70 (draft pass itself runs at Volta FMA speed, accept
2.6-7.1 too low to pay for it) — head-off is the V100 recommendation.
131K leg not run on V100 (33K ctx sized for resident+KV; 131K F16 KV needs
~21GB KV alone, fits but pp ~730 t/s → ~3min/rung × reps — skipped, 3090 leg
covers the depth point).

## Notes / gotchas for next lanes
- `--parallel 2` + draft-dflash on this build: agent llama-server DIED silently
  between LCB and tau2 legs (job 807 tau2 = 15/15 infrastructure_error
  Connection-refused). Single-slot lane fixed (810/811).
- Server honors request `chat_template_kwargs.reasoning_effort` AND
  `--reasoning-effort low`; template does NOT close on `none`-scale → use low
  (house Inkling lesson applies verbatim).
- Chat template exposes `<|start|>/<|message|>` special tokens; llama.cpp
  parser common/parsers/muse-glimmer.cpp handles reasoning split;
  `/v1/models` serves the full GGUF path as model id.

## Quality (3090, effort=low, greedy, head ON, single-slot)
- LCB 75q (job 810): **pass@1 0.9467 (71/75), 0 empties**. vs Muse Glimmer 1.0 row
  0.7467/15-empty (later flagged empty-content-broken) -> genuine +20pt class jump.
  807 lcb leg KeyErrors (alias registered after submit); rerun clean.
- tau2 airline 15 seed42 (job 812): **all-15 0.267 (4/15), valid-avg 0.571 (4/7
  clean sims)**; invalid: 4 empty_response + 4 max_steps. 807 tau2 leg was
  15/15 infrastructure_error — agent server (dflash + `--parallel 2`) died
  silently right after its LCB leg (dir archived .INFRA807). 3060-hosted
  user-sim tax applies (house precedent strata-3090 0.20 flagged non-causal);
  do not read 0.267 as agentic-broken.
