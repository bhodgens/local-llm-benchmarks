# Job-641 root cause: NInfer Inkling-2-Mini V100 quality regression (LCB empties + tau2 0.20)

Date: 2026-12-18 · Forensics: jobs 710–717 (offline replay + live V100 probes), no new model data invented.

## Verdict

**Primary root cause (LCB): `reasoning_effort="none"` is an empty-answer mode on Inkling
via NInfer, not a thinking switch.** The LCB harness (oai_runner.py, LCB_DISABLE_THINKING=1)
sends `reasoning_effort: "none"` for inkling aliases. NInfer 0.19 parses it faithfully
(request.h `parse_requested_reasoning_effort`: none→None; inkling2 frontend.cpp maps
`ReasoningEffort::None` → template context `reasoning_effort="none"`; server logs it as
"thinking off" — so H2/H4 wire bugs are dead). But the Inkling **template's own "none"
scale does not stop rambling**: greedy replay (v4/v5 probes, temp 0, 4096 budget, exact LCB
call shape, spec ON *and* OFF byte-identical) shows the model emitting 9K–60K chars into
`reasoning_content` and never opening the content channel → `finish_reason=length`,
`content=""` → LCB records an empty output → scored 0.

Evidence (job 712 + 714 + 715, `/tmp/coding-bench/logs/ninfer_641_probe_server_{on,off}.log`,
714/715 jobd logs):
- q2784 effort=none@4096: finish=length, content=0, reasoning=8,859 chars — IDENTICAL spec ON/OFF.
- q2730 effort=none@16384: still length, reasoning=60,028 chars (budget exhaustion, not hard loop).
- effort=low@4096 (v5): 5/8 former empties now produce clean code with `finish=stop`
  (2784/2785/2882/2884/2850); 3 remain long-ramblers (2730/1883_B/2810) — the hard tail.
- Server default (template default ≈ xhigh thinking): also length on those.

So the "17/75 empty" is NOT a DSpark corruption bug (H3 rejected: spec ON/OFF identical),
NOT SSE/streaming (H2: non-stream same), NOT clamp/context (H4: 4096 budget respected,
prompts ~500–900 tok), NOT contention (H5: 641 server log has zero errors/restarts across
178 requests, cache hits normal).

**Why llama.cpp Q8 baseline "had 0 empties":** it didn't. The house llama.cpp Q8_0 rows carry
the same empty family: Q8_0 intake 19/75, Q8_0 no-reasoning 15/75 (same qids: 2730, 2784,
1883_B/C, 2808, 2810, 2811, 2817, 2825, 2828, 2837, 2849, 2872, 2877 — 14/17 of the NInfer
empties overlap). The commit-7202886 "llama.cpp Q8: 0.80, 0 empties" comparison cell is wrong
on the empties AND on the baseline value (0.80 is the *no-reasoning* rerun row; intake row is
0.7333). The 75q/0-empty pair never existed on llama.cpp for this pack.

**tau2 0.20 (H1 rejected):** agent-side serving is healthy — NInfer logs "tool calls 1"
rounds, tool_calls carry parsed names+arguments, no empty assistant turns in the rerun
(0 empty-assistant vs llama.cpp baseline rows also ~0). The fingerprint decomposes as:
- 4/15 `empty_response`: the **user simulator** (LFM2.5-8B on 3060, b13171) hits
  `finish_reason=length` mid-`reasoning_content` (2,400–3,600 completion tokens, content
  empty). Harness counts it as a termination, scores 0 (tau2 orchestrator: empty message =
  graceful terminate, "not a quality signal"). Same tax lands on every lane sharing this sim
  (LFM2.5-8B row itself: 7 empties; MiniCPM5-2B: 5–9; qwengine-3090: 10/15).
- 7/15 max_steps: agent wanders (re-queries get_reservation_details), partially Inkling
  verbosity at default xhigh effort — model behavior, not engine.
- llama.cpp Q8 Inkling tau2 on the same protocol was **0.067** (intake row, 14/15 timeout);
  the quoted "0.533" is LFM2.5-8B-CRW's own user-sim score (final_results.json) / the old
  Qwythos-sim Bonsai number — misattributed in the 7202886 message. NInfer 0.20–0.267 vs
  llama.cpp 0.067 is an *improvement*, within seed noise of the Inkling family (0.067–0.267
  across engines/quants).

## Strata-3090 (job 564) linkage

**tau2 half: SAME root cause, harness-side** — 3 empty_response sims there are also
user-sim empty turns (verified: 0 empty assistant, 3 empty-user in strata sims); the 564 row
was already flagged non-causal on the same reasoning (sim host 3060 LFM2.5 flakiness,
qwengine-3090 landed the identical 0.20). **LCB half: NOT the same** — strata-3090 shows
0/75 empties (Qwen4 family honors `enable_thinking:false` chat_template_kwargs; the suspect
`reasoning_effort=none` param is Inkling-lane-only; strata shim shares no such parameter).
The "17/75-ish" strata empties figure in the parent note never existed in the artifacts.

## Fix shipped (request-side; engine-side option filed)

1. `llm-benchmarks/scripts/lane_generic.py`: sets `LCB_INKLING_EFFORT_LOW=1` for
   ninfer+inkling lanes (full 75q kept).
2. `LiveCodeBench lcb_runner/runner/oai_runner.py`: honors that env → sends
   `reasoning_effort="low"` instead of `"none"` for inkling/luceloop local lanes (default
   behavior unchanged for every other row; LLM-styled rows untouched).
3. `shim_ninfer_serve.sh`: `NINFER_REASONING_LOOP` passthrough added but documented DEAD on
   Inkling-2 (job 716: server FATAL warmup "Inkling-2 has no reasoning-loop guard").
4. Engine-side (upstream, file-worthy): Inkling-2 template's effort=none scale should close
   the reasoning channel instead of letting the model ramble to budget; `--reasoning-loop`
   unsupported on this model family leaves no server-side mitigation.
5. tau2 legs: no harness change shipped this session — user-sim truncation tax is fleet-wide
   (documented); a sim-side fix (bigger sim budget or content-first sampling) is a separate
   house item affecting all lanes equally.

## Validation (jobs 717, V100, DSpark ON, harness effort=low)

Full 75q LCB rerun: **pass@1 0.7867, 9/75 empty** (vs 0.7733/17 on effort=none).
Resolved 10 of the 17 empties (1883_C, 2784, 2785, 2808, 2811, 2825, 2828, 2872, 2882, 2884);
residual hard-rambler tail 9 (1883_B, 2730, 2810, 2817, 2833, 2837, 2845, 2849, 2877) —
7 overlap the llama.cpp Q8 empty set (its no-reasoning row: 15/75). The remaining gap to
llama.cpp no-reasoning 0.80 is Inkling model ramble shared across engines, not
NInfer-specific. Output dir `.../Inkling-2-Mini Q8 NInfer 0.19 DSpark (V100)`; job-641
raw outputs preserved at `...-job641-effortnone`. tau2 rerun with server
--reasoning-effort low: job 719 (see row notes for result).
