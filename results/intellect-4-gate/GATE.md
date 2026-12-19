# INTELLECT-4 intake gate — 2026-12-19 (unit: sa intellect-4 research)

Model: PrimeIntellect/INTELLECT-4, created 2026-12-18T04:49Z, MIT, snapshot 05bf9276cb6da.
Verdict: **NOT LOADABLE on this fleet today. head=native-mtp-exists-but-stripped-from-I4-checkpoint (see §3). No bench lane run; no board IN/OUT (no GPU touched).**

## 1. Parent-recon corrections (verified deltas)
- "296.3 GB **BF16**" is WRONG. The repo holds **MXFP8 native weights** (F8_E4M3 + U8/UE8M0 scales, modelopt MXFP8 quantization_config). Byte-split of all 44 shard headers: F8_E4M3 281.3 GB + U8 scales 8.8 GB + BF16 6.1 GB (embed/head/shared-experts/compressor) + F32 0.1 GB = 296.3 GB. ~284B total params per README (13B active, not 6B; config: topk 6 of 256 experts, moe_intermediate 2048).
- The README's linked "BF16 weights" repo `PrimeIntellect/INTELLECT-4-bf16` returns **401 (not-visible/not-yet-published)** via API and raw. Watch it.
- Architecture: DeepseekV4ForCausalLM / model_type deepseek_v4 — confirmed. 43 layers, hidden 4096, kv_heads=1 (MLA), index_topk=512 DSA, max_pos 1,048,576, num_nextn_predict_layers=1 in config.
- **Tokenizer is NOT the base model's**: I4 = 128,000 base tokens + RLM special tokens (`<｜environment｜>`, `<｜system｜>`…) in a 10.07 MB tokenizer.json; DeepSeek base = 128,000 + placeholder tokens, 6.37 MB. vocab_size 129,280 both. **INTELLECT-4 has no Jinja chat template** (README says render via `renderers` lib; tokenizer.json ships none). Any llama.cpp quality/tau2/LCB lane needs a house chat-template shim before scoring is meaningful.

## 2. Head requirement — documented per board rule
- Native head: DeepSeek V4 family ships **MTP** (`mtp.0.*`, 1,577 tensors in DeepSeek-V4-Flash-Base) + official **DSpark** spec-decode repos: deepseek-ai/DeepSeek-V4-Flash-DSpark (created 2026-06-27, 110k dl), DeepSeek-V4-Pro-DSpark. llama.cpp supports `--spec-type draft-dspark` + `--dspark` export (conversion/deepseek.py DeepseekV4DSparkModel).
- **BUT the INTELLECT-4 post-train checkpoint STRIPPED the mtp.* tensors** (index.json: 0 mtp keys; only-in-I4 vs base = the `.weight_scale` renames; base-only = mtp.1577 + `.scale` naming). No draft/Eagle3/MTP file anywhere in the repo, none in the org, nothing on ModelScope (404), no INTELLECT-4-bf16 visibility, no third-party draft repo.
- Verdict for the row: **head=none-upstream-for-I4-weights**. The base-model DSpark draft exists but target weights diverged (post-trained) — using it as I4's draft would be an invalid accept-rate measurement. If a future quantizer exports `mtp-*.gguf` from the BASE checkpoint only, that pair is a DeepSeek-V4-Flash lane, not an I4 lane.

## 3. Engine support status (verified 2026-12-19 ~06:20Z)
- **llama.cpp**: arch MERGED (deepseek4 + deepseek41 model files, DSpark, lightning indexer PR #24231, V4 KV k-pools in-flight **#34996** open 2026-12-19). **No I4-specific PR/issue exists** (api.github searches: intellect-4 → 0 results in repo). DRY-RUN PROOF (log: convert-dryrun-79513e8.log, master 79513e8fbb, --remote): converter recognizes arch, downloads tokenizer, converts hash routing tables (blk.0-2 ffn_gate_tid2eid → I32 {6,129280}) — then dies: `KeyError: layers.0.ffn.experts.0.w1.weight` in `_write_mxfp4_expert_tensor` because it demands `.scale`-suffixed expert scales (DeepSeek official naming) while I4 uses ModelOpt `.weight_scale`. The modelopt branch in conversion/base.py only handles `.weight_scale_inv`, not `.weight_scale` with F8_E4M3+UE8M0. **Gate = small upstream patch or house fork** (~rename pass + route F8 experts through mxfp4 passthrough; base.py already has UE8M0 decode for `.scale`). Estimate hours, not days.
- Strata: families = Qwen4/Ling-3.2/Inkling-2/Hy4-Flash only; no deepseek-v4/intellect pack or in-flight PR found (search 'deepseek'/'intellect' in Niko1221/Strata issues → 0 matches).
- vLLM: official path; README: support on vLLM main, expected 0.37.0 (nightly now). Needs `--tokenizer-mode intellect4 --reasoning-parser intellect4 --tool-call-parser intellect4` + TP4 → **HARD-BLOCKED below sm_90** (house rule: DSA kernels/FP8). Our fleet has no Hopper/Blackwell.
- Unsloth/bartowski/HF GGUF: **zero INTELLECT-4 quant packs** anywhere (search + org listing). Unsloth's last model = Muse-Glimmer-1.5-30B (2026-12-19); their V4.1-Flash-1214-GGUF took ~3 days after release. (Note: unsloth V4-Flash-0731 pack lists IQ quants under per-quant dirs; root shows dspark sidecar 10.9 GB. Use the per-dir sizes below for fit.) Precedent pack sizes same-arch: IQ2_XXS ≈ 91 GB, IQ3_XXS ≈ 104 GB, UD-Q4_K_XL ≈ 155 GB, dspark sidecar 10.9 GB.
- NInfer/nefon/qwengine: no day-0 I4 packs found (HF searches empty; only V4.1-Flash community packs mentioning NInfer variants).

## 4. Fit math → best card
Weights floor ≈ 284B × ~0.56 B/param at Q4 ≈ 155 GB (house precedent above); MXFP8-native ≈ 150 GB.
- borg Strix iGPU (124 GiB UMA, GTT unlocked, 124 GB RAM): **only viable host** — Q4_K_XL resident-ish w/ --n-cpu-moe streaming (expect hy4-style depth collapse at 131K per commit 7af3fea results/hy4-strix-head/; measure anyway), or IQ3_XXS 104 GB for flat-resident arm. /home has 300–311 GB free (verified today; /root NO-GO).
- borg R9700 32 GB: IQ2_XXS + heavy CPU expert streaming only — marginal, not the primary card.
- socrates 3090/V100: no (24/32 GB ≪ floor; V100 Volta floors also kill MoE kernel options).
- Disk trap: BF16 shards (if companion lands) = 590 GB — exceeds borg /home free AND socrates /home (33 GB) and /ssd (0 GB). Never bulk-download the BF16 pair; go remote/streamed or wait for a GGUF pack.

## 5. Staged plan (nothing executed — no loadable artifact existed)
1. **Watch (highest EV, cheapest)**: poll every ~4-6 h (cron-able, CPU-only): (a) HF search `INTELLECT-4 gguf` for unsloth/bartowski/Xylolabs/magnitudedev/ISTA packs — V4-Flash precedent says packs appear <1 wk; (b) `PrimeIntellect/INTELLECT-4-bf16` 401→200; (c) api.github.com search repo:ggml-org/llama.cpp "intellect-4" / issue "MXFP8 weight_scale deepseek_v4" — the naming gate; (d) #34996 merge.
2. **If a GGUF pack lands**: canonical lane = borg Strix iGPU llama.cpp (HIP build e922afc6ea-class, gfx1151), queue AFTER sibling chain (884→898 last known borg tail; poll /v1/jobs). Arms: head=none-upstream single-arm ladder 512→131K + pp512/tg128 NAME-pinned; no on/off arms possible (no head).
3. **House conversion fallback** (only if pack ETA slips >48 h): fork master 79513e8fbb + patch conversion to accept `.weight_scale` F8_E4M3 (the dry-run failure above is the exact patch site: deepseek.py:737 / base.py:654 modelopt branch); convert --remote (no 296 GB local copy needed — remote reader proven working on socrates bench-venv torch 2.11); output MXFP4_MOE ≈ 150 GB → borg /home (300 GB verified). Chat-template shim + tokenizer note from §1 REQUIRED in the row (otherwise quality legs are meaningless). Budget: patch ~2-4 h + remote convert ~4-8 h at HF CDN speed.
4. Submit nothing to jobd until a loadable pack or a passing dry-run→real-convert exists. Do not stage a BF16 download anywhere on the fleet (no FS has 590 GB free).

Evidence files: convert-dryrun-79513e8.log (this dir).
