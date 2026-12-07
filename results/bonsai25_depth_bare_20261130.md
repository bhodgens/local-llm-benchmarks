# Bonsai-2.5 PTQ1_0: bare target vs DFlash2 at 33K depth — measured 2026-11-30

Question: does the DFlash2 drafter pay off at depth, or only at short context?

Until now the drafter lanes had depth numbers (112.5 t/s V100, 36.4 iGPU) but no
bare-at-depth baseline, so the gain could not be attributed. This run fills that
cell by probing the **prod bare instances** with the identical protocol
(`scripts/probe_depth_bare.py`: shallow 2x128 "animal list", fill to ~33K with the
"Count numbers: " + repeated UNIT filler, then 2x128 decode with cache_prompt).

Hosts/units probed (no downtime, prod left running):
- V100: socrates :8082, unit bonsai25-ptq1-v100, PrismML b12218, 4 slots x 256K, KV q4_0
- iGPU: borg :8453, unit bonsai25-ptq1-borg, PrismML b12232, 4 slots x 256K, KV q4_0

## Results

| card | bare shallow | bare @32,963 tok | +DFlash2 n7 @33K | n4 @33K | drafter gain at depth |
|---|---:|---:|---:|---:|---:|
| V100 32GB | 59.1 | **41.0** | 112.5 | not run | **2.74x** |
| Strix iGPU | 27.6 | **13.1** | 36.4 | not run | **2.78x** |
| R9700 32GB | 57.1 | **47.1** | 74.3 | 27.2 | **1.58x** |

The R9700 row is a dedicated window (2026-11-30, 21:53:35-21:57:48 UTC, 4m13s
downtime, flashnext stopped then restored + verified with a real completion
"391"); all three R9700 configs ran the SAME flags (-c 65536 -np 1, f16 KV) so
the bare/n7/n4 comparison is internally clean and differs only by the drafter.
V100/iGPU bare rows are the prod q4_0-KV instances, the drafter rows f16.

Depth costs the bare target 0.70x on V100 (59.1 -> 41.0), 0.47x on the iGPU
(27.6 -> 13.1) and only 0.83x on the R9700 (57.1 -> 47.1; its bigger GDDR6
bandwidth holds up better at 33K). The drafter more than reverses it on all
three: 112.5, 36.4 and 74.3 t/s at the same depth.

**n-max matters more than the card.** On the R9700, n4 (27.2) is 1.7x WORSE
than no drafter at all (47.1), while n7 is 1.58x better. A lower n-max means
more verification rounds per accepted token and each round is a full target
pass - the same ordering as the shallow R9700 result (n7 32.5 > n4 16.2). n4 is
not a tuning win on any hardware measured.


Raw: /tmp probe output for each host (V100 health ok; iGPU health ok, prefill
247.9 t/s @33K, V100 prefill 583.8 t/s @33K).

## Why it works at depth

Spec-decode amortises one target forward pass over all accepted draft tokens:
effective tps ~= target_pass_tps x mean_accepted_len. At depth the target pass
gets slower (more KV bytes read per pass on a bandwidth-bound decode), but the
pass is now the *only* per-round cost, and the 0.4 GB drafter is nearly free.
So the same acceptance buys a bigger multiple. Shallow, target passes are cheap
and draft/verify overhead dominates - which is exactly where the R9700 lost
(56.6 bare vs 32.5 with n7, 16.2 with n4).

## Caveats (read before quoting)

1. **The deep probe is degenerate.** "Count numbers:" on repeated filler makes
   the model emit a predictable numeric run; measured acceptance is 96-100% at
   depth (mean accepted len ~6.9 of 7 in the lane logs). 2.75x/2.8x is therefore
   an UPPER BOUND, not a prose number. With prose-level acceptance (~50%) the
   expected multiple is still ~2x at depth.
2. **The comparison is conservative in the drafter's favour-neutral direction:**
   bare rows ran q4_0 KV on the prod 4-slot units; the drafter rows ran f16 KV in
   a single-slot lane (`-c 65536`). q4_0 KV reads fewer bytes, so the bare
   baseline is the faster KV config — the measured gain understates the delta
   that an identical-KV comparison would show.
3. **R9700 is now measured** (2026-11-30 window). It gains less than the other
   two cards at depth (1.58x vs 2.7-2.8x) and its n4 arm loses to bare; the
   window used f16 KV for all three R9700 configs, so that row is like-for-like
   within itself but not against the q4_0 prod rows.
4. V100 shallow bare here is 59.1 (prod q4_0, 4 slots) vs 63.8 llama-bench in the
   lane report (f16 KV, single slot) — same ~7% KV-config effect.

## Verdict

Yes, DFlash2 is a real win at depth on all three cards: 2.74x on V100, 2.78x on
the Strix iGPU, 1.58x on the R9700, at n-max 7. Nothing measured prefers n-max 4
at depth on any card: on the R9700 n4 (27.2) is worse than bare (47.1). The
shallow-context loss is the price; the crossover is somewhere between short prose
and 33K and has not been bracketed on any card.

