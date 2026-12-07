# WS54 — posmask decode-tax bisect (ship model, V100 PG500-216, sm_70)

Build: ~/git/posmask-eval @ adf0a2c86 (temporary instrumentation in src/llama-graph.cpp
was REVERTED — tree verified clean vs HEAD; only the pre-existing staged
scripts/posmask-parity-gpu.sh from ws53 remains untouched, not mine).
Models: ~/models/looped-omega0-vendorhead.gguf (qwen35_looped T=3) + Bonsai-PTQ1_0-stock.
Paired same-session, GGML_CUDA_BATCH_INVARIANT=1, -fa on, load<1 at launch.
Artifacts: socrates:~/ws54/*.nsys-rep,*.sqlite,*.bench.txt,*.csv-adjacent logs.

## Headline

The -15% decode tax is NOT the kernels. It is ~100% loss of graph reuse, caused by
llm_graph_input_posmask::can_reuse dereferencing a wild params.mctx — the ws53
gate-2f crash bug's silent-perf twin, same root cause.

## Evidence

1. nsys paired runs with --cuda-graph-trace=node (off2/on2), same workload:
   - GPU kernel busy: off 10.248s vs on 10.290s (+0.4%). Per decode step:
     busy 58.15ms (off) vs 58.44ms (on) = +0.5%.
   - Per-step SPAN (wall): 64.99ms off vs 75.49ms on -> +10.5ms/step, host-side.
   - Attention kernels themselves (on vs off): vec_posmask 162.5ms vs vec 156.0ms
     (+4.2%), f16_posmask 38.9 vs 33.8ms (+15%), scanner kpos_to_KV_max decode
     20.1ms + prefill 1.0ms. Total attention delta ~ +0.5% of step busy time.
     Hypotheses 1 (routing), 2 (scanner), 3 (per-element int math) are ALL minor.
   - Host gaps >1ms inside decode window: off 10 gaps / 17ms vs on 421 gaps / 1.36s.
     ~94% of on-side gap time is NOT attributed to any CUDA API call (pure host
     compute = graph rebuild + recapture work), clustered after the final
     mul_mat_vec_ptq1_0_pt (end of forward, before sample).
   - cudaMemcpyAsync: on has +260 small copies in-window (1024B kpos uploads ×
     layers × rebuilds); copy busy otherwise identical (6294 vs 6296 MB).

2. Host instrumentation (temporary, reverted):
   - posmask::set_input: 1.3-1.7us/call incl. kpos fill — negligible (option B moot).
   - posmask::can_reuse: misses = 64/64 (100%) while can_reuse_kq_mask hits 64/64.
   - params.mctx->get_n_kv() inside can_reuse returns GARBAGE across consecutive
     decode steps: -1, -1344079264, 0, 1, 1253666856... The build-time-bound
     this->mctx returns sane 160/256. The shape check can therefore never match
     -> res->can_reuse() false EVERY decode step -> full graph rebuild + recapture
     per token. Same wild-pointer lifetime as the ws53 2f SIGSEGV (MTP chain
     sched/res swap, llama-context.cpp:2468); crash is 4% nondeterministic,
     reuse-miss is every step.

3. Decisive controls (paired, r=2-3, same session):
   ship tg128 off (reuse on)                 36.76 +/- 0.14
   ship tg128 on  (as-is)                    31.24 +/- 0.06   = -15.0% (reproduces ws53 -15.4%)
   ship tg128 off + LLAMA_GRAPH_REUSE_DISABLE=1  31.29 +/- 0.07   ~= ON side exactly
   stock tg128 on 51.51/51.53 ~= stock off+noreuse 51.73 (ws53: off 60.53, on 51.67)
   pp512 ship: off 578.07 on 574.30 (-0.65%); pp = few big batches, reuse barely
   applies; kernel residual +0.4% explains it.
   llama-cli -n 200 x3/side: off Gen 5.2/5.2/5.2 on 5.2/5.2/5.2 (long-prompt
   low-t/s cell, not discriminating; tg128 is).

## Fix attempts

- Kernel-side options A/C: after the reuse fix, residual kernel cost is ~0.5%
  decode / ~1.5% prefill — under the 3% bar; not worth vec GQA-tiling work now.
- Option B (scanner caching): set_input is already 1.5us; the scanner kernels sum
  to 21ms over the whole run. Moot.
- can_reuse bypass variants tested and REJECTED: forcing res=true (or checking
  against the bound this->mctx) makes reuse succeed but ABORTS downstream at
  llama-kv-cache.cpp:1364 GGML_ASSERT(n_stream == 1) in set_input_kpos — the
  posmask input built for one cache context gets applied to the draft (MTP chain)
  context, which has a different stream layout. The shape check is load-bearing;
  the fix must validate against the ACTUAL target cache (owned by the sibling
  llama-graph.cpp can_reuse fix — coordinate: fix must keep can_reuse returning
  false when the bound context differs from params.mctx's cache, rather than
  merely avoiding the wild read).
- src/ tree left clean (verified diff vs HEAD empty; rebuild of stock binary done).

## Default-state recommendation

Ship-on is defensible ONLY once the sibling can_reuse fix lands; then re-run ws53
gate 5 expecting tg128 on ~= 36.5-37 t/s (residual -0.5% kernel tax, + the
-7.97 MiB/token buffer win retained). The measured -15% is a bug artifact, not a
feature cost. If the fix does not land in this ship window: apply option D
(opt-in: GGML_POSMASK_ENABLE=1 required in build_attn_inp_posmask_impl) citing
ws53 + ws54 — a 15% decode regression and 4% SIGSEGV rate are not worth shipping.
Do not substitute kernel A/B/C work for the reuse fix; it changes nothing (proven
by the noreuse control landing exactly on the on-side number).
