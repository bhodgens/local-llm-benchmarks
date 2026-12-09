Status: RUNNING

# WS63 - MEDIUM-40 decisive depth-quality ladder (pre-registered)

## Rationale (why this experiment)
ws62 easy75 reladder saturated: LoRA-live arms hit 72/75 = 96%, the whole
ladder (T=1..T=3, LoRA on/off, seed 42/43) spans only 4 problems (68-72/75).
Ceiling compression makes depth reads unresolvable at easy tier. MEDIUM tier
is the decisive band: LCB release_latest medium pool = 383 usable problems,
expected pass rates ~40-70% for this model = real headroom both directions.
Pre-registered BEFORE arms start; thresholds frozen at launch.

## Fixture
- Selection: ~/llm-benchmarks/scripts/lcb-harness/medium40.json
  (select_medium40.py mirrors select_easy75.py: difficulty==medium, drop
  0-test problems, sort by (contest_date, question_id), stride index
  int(k*pool/40), k=0..39. pool=383, picked=40, deterministic (verified:
  regenerate -> identical picked list + sha256).
  sha256_of_picked_list = 2cd611545c9483d94d72038158cb548442e1fa5729a29fc833e0c8cec8f4cc2e
  date spread 2023-05-07 -> 2025-03-22.
- Prompts: ~/ws63-prompts/lcb_msgs_medium40.json via ws63_dump_msgs.py
  (same format_prompt_generation(OpenAIChat) composition as ws59/ws62).
- Binary: ~/git/posmask-eval @ 8deeeddc5 (post-#19, unchanged, reused as-is).
- Generation: greedy temp 0, seed 42 all arms, BI=1, -fa on, ship model
  looped-omega0-vendorhead.gguf, max_tokens 8192 under -c 16384.
  Smoke (2026-12-07): 16384-ctx + f16 KV fits GPU0 alongside foreign procs
  (server ~8.6 GB, GPU0 32 GB); 'loop lora: core=96 coda=72 gated=yes
  disabled_env=0' line confirmed; ~20 tok/s.

## Arms (4, sequential on GPU0 - GPU1 NOT free at launch: 10.6/12.2 GB
## foreign haru-server > 500 MiB rule; ports 46401+)
X1  ship T=1 LoRA-OFF seed 42   (control; per post-#19 note T=1 core pass is
                                   ungated base math -> X1 = vanilla domain)
X2  ship T=3 LoRA-ON  seed 42   (depth+LoRA top rung)
X3  ship T=2 LoRA-ON  seed 42   (depth+LoRA middle rung)
X4  ship T=3 LoRA-OFF seed 42   (depth-only anchor vs X2; same-run LoRA A/B)

Reads:
  DEPTH read : X1 -> X3, X1 -> X2 (does extra passes help with LoRAs live)
  LoRA read  : X4 vs X2 (adapters at fixed T=3)
  DEPTH-without-LoRA sanity: X1 vs X4 (is depth doing anything if adapters off)

Activation proof per arm MANDATORY (ws62/C5 doctrine): 'loop lora:' line
captured to ws63-<arm>.proof; lora-on arm without line = ARM VOID.

## Noise-floor definition (ws62 saturation lesson)
No seed-43 twin arm at medium tier (budget): the pre-registered noise proxy
is the observed net flip count |X1 - X4| = pure code-path difference at
identical weights-minus-LoRA, same seed. Call this F. On ws62 the seed-only
floor was 0 net / 2 flips at 75q; F here doubles as the depth-without-LoRA
measurement AND the floor any PASS claim must clear.

## Decision rule (pre-registered, exact binomial on discordant pairs)
For a pair (A,B): net = passes(B) - passes(A); b = number of problems B
passes that A fails, c = number A passes that B fails; exact two-sided
binomial p = P(X >= max(b,c) | n=b+c, p=0.5) * 2, capped at 1.
  PASS     : net(X1->X3) or net(X1->X2) >= +5 AND p < 0.05 AND net > F
             (beats the pre-registered flip-noise floor).
  FLAT     : |net| <= 2 for both depth pairs (X1->X2, X1->X3).
  NEGATIVE : net <= -3 with p < 0.2 for either depth pair.
  INCONCLUSIVE: anything else (e.g. net +3/+4, or net >= +5 but p >= 0.05)
             -> no claim either way; next lever = long-budget/omega arm,
             NOT easy-tier re-runs.
LoRA read reported separately, same stats: X4->X2. No PASS/FLAT verdict is
mixed into the LoRA read.

## First-class secondary metrics (per arm, reported regardless of verdict)
- Truncation/cap rate: fraction of cells with finish_reason == "length" at
  the 8192 cap (medium tier walls vs easy walls - ws62 W4 easy: 5/75 length).
- Wall rate: runaway char-run regex hits (expected ~0 post-#19).
- fail_extract vs fail_exec split (grader v2 aggregates).
- median + p90 gen tokens/sec per arm.
If any arm's cap rate > 25% the ladder is cap-starved: report as
LIMITED-cap context and treat depth deltas as lower bounds only.

## Analysis mechanics
lcb_grade.py --raw per arm -> ws63-<arm>-v2.json (same as ws62). Pairwise
sign/binomial comparisons computed by hand from per_q pass booleans.

## Expected runtime / ETA basis
ws62 W4: mean 46 s/cell at 4096 cap, mean 1048 tok. Medium gens longer:
budget 2-3.5 h/arm x 4 serial = 8-14 h GPU0. Chain reports per-arm timing.

## What each outcome means
- PASS   -> depth-quality is LIVE on unsaturated tier; restore depth claim
            with numbers; proceed to omega/LoopCD sweep + harder tiers.
- FLAT   -> looped depth adds nothing even at medium with LoRAs live ->
            remaining suspects: gate openness, omega, long-budget protocol;
            consider O5 brand pivot evidence.
- NEGATIVE -> adapters/depth actively hurt; investigate #19 interaction
            (gating) before any retrain decisions.
- LoRA read moves while depth read does not -> MIXED per ws62: adapters fix
            correctness not quality -> O2/O5 branch.
