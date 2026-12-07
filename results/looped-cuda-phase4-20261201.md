# Phase 4 Profile - Looped CUDA on V100: per-pass cost, kernel breakdown, ranked fusion work

- Date: 2026-12-01 (UTC), host socrates, GPU Tesla V100-class 32GB (GV100GL, sm_70)
- Build: bhodgens-llama.cpp build-cuda 0.7.0-dev (b12275-dc850d71e)
- Model: ~/models/bonsai-looped-f32.gguf (arch qwen35_looped, 64 phys -> 112 slots, loop core [24,40), T_max 4)
- Input perf table: looped-cuda-2026-12-01.md (corrected -ngl 999 numbers)
- Profile: /tmp/t3prof-100tok.nsys-rep (nsight-systems 2024.6.2; nsys+ncu+nvprof all present on socrates)

## T1 - Per-extra-pass cost (from the -ngl 999 S5 table)

| Config | Gen t/s | ms/token |
|---|---|---|
| Stock | 63.1 | 15.85 |
| Looped T=1 | 60.8 | 16.45 |
| Looped T=2 | 45.8 | 21.83 |
| Looped T=3 | 37.0 | 27.03 |

- Marginal T=1 -> T=2: +5.39 ms/token (t/s drop 15.0)
- Marginal T=2 -> T=3: +5.19 ms/token (t/s drop 8.8)
- Marginal cost is CONSTANT at ~5.3 ms/token. The "diminishing" t/s drop (15.0 then 8.8) is pure
  arithmetic: the same 5.3 ms added against a smaller base shrinks the t/s delta. Constant-additive
  prediction for T=3 is 36.7 t/s vs 37.0 measured (0.8% error). NO evidence of weight-cache reuse
  improving later passes, and no superlinear blowup either. Decode scales exactly linearly in passes.

## T2 - Kernel breakdown (nsys, 100-token T=3 decode, greedy)

Profiled run itself: 50.7 t/s prompt, 35.2 t/s generation (~28.4 ms/token under profiler).

Top kernels by GPU time share (decode phase, 17019 kernels, 747 ms total kernel busy):

| Share | Kernel | ms/token (approx) |
|---|---|---|
| 38.2% | dequantize_block_ptq1_0<f16> (1200 inst) | ~4.8 |
| 25.1% | cutlass_70_wmma_tensorop_s161616gemm_f16 32x32 (528) | ~3.2 |
| 19.2% | cutlass_70_wmma_tensorop_s161616gemm_f16 16x16 (672) | ~2.3 |
| 5.6% | mul_mat_vec_ptq1_0_pt (direct ternary matvec, 600+600) | ~0.7 |
| 1.7% | gated_delta_net_cuda (linear attention core) | ~0.2 |
| ~2.9% | mul_mat_vec_q (non-ptq matmuls: exit LoRA, head) | ~0.4 |
| 0.8% | add_rms_norm_f32 (795 inst) | ~0.1 |
| ~4.5% | elementwise chain: quantize_q8_1, convert_unary, fwht_cuda_block, unary_gated silu, splitKreduce | ~0.6 |

Decode-phase wall accounting (window after weight-load copies): GPU kernel busy ~44%,
memcpy ~13% (D2H 380 MB, H2D 23 MB - sampling/logit sync, not weights), CPU/gap ~43%.

Read of the breakdown:
- ~44% of kernel time is dequantize->f16->cutlass GEMM round trip. Weights are read once by the
  dequant kernel, written f16 to workspace, then re-read f16 by the GEMM - roughly double traffic
  vs a direct ternary matvec. The direct path (mul_mat_vec_ptq1_0_pt) exists and is only 5.6%,
  but is not used for the large GEMMs.
- ~43% of decode wall is CPU-side gaps (kernel launch / sync between the many small ops of the
  overlay: 2 gate matmuls + 16 mixers + 16 core evals + LoopCD + exit LoRA per pass).

## T3 - Bandwidth floor vs measured

Naive leaf estimate (6 GB ternary weights re-read per extra pass @ 900 GB/s) gives a 6.67 ms/pass
floor - but that is the WRONG denominator: each pass evaluates only the 16 core layers [24,40),
i.e. ~16/112 of the 7.9 GB GGUF, ~1.1 GB per pass -> true re-read floor is ~1.2 ms/pass.
Measured marginal is 5.3 ms/pass = ~4.4x the floor. The gap is explained by the kernel data:
dequant f16 round trip (doubles weight traffic + writes a 2x f16 workspace) and launch gaps.
Weight-cache reuse is NOT what keeps the cost down - the small per-pass footprint is.

## T4 - Ranked Phase 4 work list

1. [HIGH - already leaf 04, do not duplicate] MTP drafting: only mechanism that attacks the pass
   cost itself (~5.3 ms/pass; full recovery of T=2/T=3 toward 60 t/s). All fusion below touches
   the remaining ~28% overhead, not the pass cost.
2. [HIGH - biggest non-MTP lever] CUDA-graph the decode step. 43% of decode wall is CPU gaps.
   Capturing the per-pass graph (the structure is static per T) should recover most of
   ~10-12 ms/token at T=3. No new kernels required.
3. [MEDIUM] Dequant-free ternary GEMM: extend the existing mul_mat_vec_ptq1_0_pt direct path to
   the large GEMMs (currently dequant->f16->cutlass at 38% of kernel time). Removes the f16
   workspace round trip (~doubles effective weight traffic). Payoff ~3-5 ms/token kernel time.
4. [LOW] Fuse overlay elementwise chains (rms_norm+add, silu gates, quantize/convert): ~8% of
   kernel time across many small launches; partially addressed anyway by item 2.
5. [NONE] No anomaly found: scaling is clean-linear in passes; the earlier 10x slowdown was
   -ngl 99 slot spill (already corrected in 03).

## Bottom line

T=3 costs 27 ms/token = 16.45 (T=1 baseline) + 2 x 5.3 (passes). Of the 5.3 ms/pass, ~1.2 is an
irreducible bandwidth floor, and the rest is dequant round trip + launch gaps - both fusible.
MTP drafting (leaf 04) remains the dominant play; graph capture is the second.
