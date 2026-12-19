#144 gate session closed 2026-12-19 (hermes subagent).
State: ~/lcb-gh/blockprune @ 355e09e052 + 3 uncommitted fixes:
  1. ggml/cmake/common.cmake - fattn mma-instance glob uses COMBINATION (was stale TYPE_K/V) - fixes link
  2. ggml/src/ggml-cuda/quantize.cu - mmq_get_q8_1_ds_layout: add PTQ1_0 -> D4 (mirrors mmq.cuh) - fixes abort quantize.cu:56
  3. ggml/src/ggml-cuda/mmq.cuh - switch default: J=64 fallback instead of abort (temporary; J_best=0 pick bug open)
Open blocker: stock PTQ1_0 mmvq dispatch crashes (ncols_dst=10240 sm_86 / 248320 sm_70, ids=nil) with blockprune OFF.
b135 build runs the same model fine on the same 3090 -> fork-lineage regression, not blockprune commits.
All #144 GPU gate cells NOT-RUN. Report: Mac /Users/caimlas/loopedqwen-photon-144-gates.md
