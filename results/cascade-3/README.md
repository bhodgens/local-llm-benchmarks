# Cascade-3-30B-A3B lane (socrates, 2026-12-19)

Model: nvidia/Nemotron-Labs-Cascade-3-30B-A3B (NemotronHForCausalLM, mamba-hybrid
52L = 23 M / 23 E / 6 *, 128e top-6 +1 shared, ctx 1M, OpenMDW-1.1). Day-0: created 2026-12-18,
no community GGUF/EXL3 packs existed (poller: unsloth/bartowski/mradermacher/ggml-org/DevQuasar
+ global 'Cascade-3 GGUF' search every ~12 min — only MLX packs appeared, useless here).

## Packs (self-built, /ssd/llms/cascade-3/)
- BF16 63.2GB downloaded (jobs 887 conv), then deleted post-convert to save /ssd (re-downloadable).
- Q8_0 33.59GB (base, kept) -> Q4_K_M 24.52GB (--allow-requantize; jobs 899 failed on ENOSPC,
  903 reclaim, 904 ok). Q8->Q4 requant noted in verdict as quality-tax risk.
- Engine: llama.cpp origin/master 79513e8fbb built fat sm_70+86 (/home/caimlas/git/llama.cpp-c3).
  CRITICAL: installed /usr/local build 8953 LACKS nemotron-h-moe.cpp (file merged 2026-12-16+);
  arch only loads on master builds. convert_hf_to_gguf.py from same worktree.

## Head (spec-decode) status
NO native head exists for Cascade-3. Verified: model.safetensors.index.json 6243 tensors ->
zero mtp/nextn/draft/eagle; nvidia org listing fully paged (1128 models) -> no Cascade-3
companion; guessed names return 401 == nonsense names also 401 anonymously (HF hides existence),
but card has no spec-decode section and vLLM recipe ships none. NemotronH MTP export path in
llama.cpp requires num_nextn_predict_layers>0 -> config has none. Head-ON/OFF leg: documented skip.

## Speed (house protocol; jobs)
- testload: 909 3090 RC=0, 910 V100 RC=0 (Volta runs the K-class dequant-FMA path clean).
- canonical pp512/tg128: V100 full-fit 2346.95 / 152.15 (915) <<< 3090 spill(45) 104.36 / 23.62 (912)
- ladder 512/2K/16K 3090 (930, --reasoning off): prefill 39-107 (rises w/ depth — spill-bound),
  decode 10-26 noisy. 131K documented skip (>40min projected ttft).
- V100 ladder: retry job 966 (first attempts 916/936 died on port-18340 collision with the 3090
  lane's still-live server; per-lane ports + busy-guard now in script).

## Failure log (real)
- 899 quantize ENOSPC (/ssd hit 100% with BF16+Q8+partial Q4) -> 903 reclaimed.
- 905 testload raced missing file + llama.cpp master renamed --no-cnv -> -st; jobd CPU jobs
  don't get CUDA_VISIBLE_DEVICES -> name-resolve fallback added.
- ladder v1: --chat-template-kwargs enable_thinking=false deprecated (reasoning stayed ON ->
  empty first token -> probe 503 storm); fix --reasoning off.

## V100 ladder (job 966, final)
512: pp 891/900, dec 151.8/149.5 | 2K: pp 1874/1864, dec 149.7/148.4 | 16K: pp 2260/2230, dec 142.9/134.1.
Flat decode ramp (-8%), prefill rises with depth (cold-load overhead amortizes) -> NO depth
collapse on Volta full-fit. 3090 spill lane is speed-degenerate (104 pp canonical) -> V100 = GO lane.

## 131K rung (job 976, c=135168)
pp 1593/1586, dec 105.7/107.3, ttft ~82s/run. 1M-ctx model runs clean
on Volta at 128K: -30% pp / -29% dec vs 16K — ramp, not collapse. Head-off
complete: canonical + full ladder on the GO card.
