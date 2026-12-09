# WS64 - Staged-MTP (issue #21) A/B: speed + acceptance, LLAMA_MTP_STAGED on-vs-off

Status: QUEUED (chain waits for ws63 to release GPU0, serial).
Launch: 2026-12-08. Binary: socrates ~/git/ws64-eval @ 121ee65a3 (merged HEAD,
#21 staged-hidden MTP draft graph). Chain: ws64_chain.sh detached,
artifacts socrates:~/llm-benchmarks/results/ws64/.

## Rationale
ws62 W4->W5 showed MTP -2 at n=75 easy; the report attributed it to "#21
stock-hidden draft cost" - the legacy draft route re-ran the nextn block on
a staged hidden the looped head never trained on. 121ee65a3 adds a staged
draft graph (graph_mtp from_staged_hidden) plus the A/B knob
LLAMA_MTP_STAGED=0 (legacy delegate). ws64 measures what the fix buys:
tg t/s and draft acceptance at T=2/T=3, staged-on vs legacy, same binary,
same model, same seed.

## Fixture / env (identical to ws32 speed ladder method + ws35 curve)
- Model: looped-omega0-vendorhead.gguf (ship file, LoRAs live post-#19).
- Env per arm: CUDA_VISIBLE_DEVICES=0, LLAMA_LOOPED_PASSES=T,
  GGML_CUDA_BATCH_INVARIANT=1; staged-off adds LLAMA_MTP_STAGED=0;
  staged-on leaves it unset (default = staged route).
- FA policy: off at T>=2 (ship policy). -c 8192, --jinja, deepseek
  reasoning format, -lv 5, --no-warmup, greedy temp 0.
- MTP spec: draft-mtp n-max 3 n-min 0 p-min 0.1 (unchanged).
- Prompt: ws28 long_1 (1518 tok).

## Legs per arm (ws64_cell.py, fresh server each)
1. tg: 3x 256-tok greedy -> median tokens/s from response timings
   (ws32_speed.py method; print_timing lines as cross-check).
2. curve: 1x 1024-tok greedy on the same server -> ws35_curve.py on the
   server log: per-window acceptance, slope/1000 tok, DECAY/FLAT verdict,
   overall acceptance (print_timing authoritative).
3. proofs (fail-fast, arm VOID otherwise, checked AFTER legs since the
   staged line fires at first draft decode):
   - staged-on MTP arm: 'mtp draft: staged looped hidden' >=1 line;
   - legacy (STAGED=0) MTP arm: that line MUST be absent;
   - every MTP arm: 'loop lora:' line present (LoRAs live).
   Written to ws64-<tag>.proof per arm (ws62/C5 doctrine).

## Arms (6, serial on GPU0)
| tag | T | MTP | staged |
|---|---|---|---|
| S0-smoke | 3 | on | on (short E2E smoke; chain continues past it) |
| T2-staged | 2 | on | on |
| T2-legacy | 2 | on | off |
| T3-staged | 3 | on | on |
| T3-legacy | 3 | on | off |
| T2-nomtp | 2 | off | n/a |
| T3-nomtp | 3 | off | n/a |

## Pre-registered reads
- PRIMARY #21 read: T2/T3 staged vs legacy on the SAME binary:
  (a) tg ratio (staged/legacy) - expect >=1.0 if the skipped nextn re-run
      pays; (b) overall acceptance delta; (c) curve verdict FLAT both sides
      (no WS29-style cliff introduced).
- Speedup vs MTP-off: staged tg / nomtp tg at each T (ws32 baseline for
  reference: T2 47.0 -> 63.1, T3 38.2 -> 52.7 legacy stock-hidden).
- Quality is NOT in scope here (ws63 medium-40 owns quality); ws64 is the
  speed/acceptance half of the #21 close-out.
- MARGINAL rule: |tg| < 2% = neutral. Acceptance change < 0.02 = neutral.
- Staged PASS-for-ship: no DECAY verdict, acceptance >= legacy - 0.02,
  tg >= legacy (proof gates green). Then #21 close-out cites ws64.
- Noise control: 3-rep medians only (greedy determinism; same binary, same
  seed -> tg variance is scheduling noise; ws62 showed 0 net flips seed->seed).

## Launch evidence (2026-12-08 03:53-04:01)
- Build: ~/git/ws64-eval @ 121ee65a3, CUDA sm_70 Release, rc=0.
- Gate suite: test-looped-mtp 16/16 PASS **on CPU**. CUDA leg ABORTS:
  tiny fixture SSM head dim 8 vs GDN CUDA dispatch cases {16,32,64,128}
  (gated_delta_net.cu:413 default abort) - pre-existing kernel coverage
  gap, NOT a #21 defect (Metal build passes all 16). Evidence:
  launch-gate-attempt1-cuda.log + launch-gate.log.
- Smoke fix: this fork answers /health BEFORE model load finishes; first
  smoke gen 503'd 'Loading model'. Cell + launcher now gate on the
  'model loaded' log line. Manual smoke2 on the ship model: 256/256 tok
  gen, 'mtp draft: staged looped hidden (issue #21)' x1,
  'loop lora: core=96 coda=72 gated=yes disabled_env=0',
  print_timing 'draft acceptance = 0.084 (51 accepted / 607 generated)'
  on a 90-tok prompt (short prompt = low acceptance; long_1 arms are the
  real curve cells).
- Chain: ws64_chain.sh detached pid 1520614, polling ws63, arms will run
  on the fixed cell script (synced after the 503 lesson, before any cell
  executes).

## Expected runtime
ws63 remaining ~2 arms x ~2h at medium tier. Each ws64 cell ~5-8 min
(4 gens + server boot ~90s). Chain total ~1h. GPU1 intentionally unused
(ws32/ws62/63 doctrine: serial, clean GPU0; GPU1 held by foreign haru-server).
