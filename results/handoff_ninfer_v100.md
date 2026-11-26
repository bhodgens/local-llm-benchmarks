# Handoff: NInfer + DSpark on the socrates V100 for Inkling-2-Mini

Prepared 2026-11-24. Target: socrates, GPU 0 (Tesla V100 32 GB).
Goal: measure plain decode, DSpark decode, prefill, and LCB for Inkling-2-Mini
under NInfer, then compare against our llama.cpp V100 rows and the Mac MLX row.
NOT yet approved to execute. Stage only until the user says go.

## Why this matters

Our measured V100 llama.cpp numbers are a floor, not a clean engine comparison:

| Engine | Quant | Decode (c1) | LCB pass@1 | Notes |
|---|---|---:|---:|---|
| llama.cpp build-bench 29b52d398 | Q8_0 27.8 GB | 30.8 tok/s | 0.733 | reasoning on |
| llama.cpp build-bench 29b52d398 | IQ4_NL 17.6 GB | 33.8 tok/s | 0.653 | reasoning on |
| llama.cpp build-bench 29b52d398 | Q8_0 | ~30 tok/s | 0.80 | reasoning_effort="none" (minimum; not fully off) |
| Rapid-MLX 1.1.0, M2 Ultra | MLX 4-bit | 28.5 tok/s | 0.72 | reasoning forced high |

NInfer publishes 93-94 tok/s average over 12 chats with DSpark and 78 tok/s
plain on a V100 32 GB, at full 262,144-token context with vision. Same GPU
class. If it holds on our card, it is about 3x our llama.cpp decode.

The abliterated Ingine engine is NOT an option here: its kernels are `sm_120a`
only (RTX 5090). NInfer has a first-class `sm_70` V100 build.

## Machine state at handoff

- socrates GPU 0: Tesla PG500-216 / V100, 32768 MiB total, 14514 MiB in use by
  `gemma4-12b-qat.service` (production, active) on port 8082.
- GPU 1: RTX 3060 12 GB, 8555 MiB used. Do not touch.
- Disk /home: 1.9 TB total, 241 GB free.
- Python: `/home/caimlas/bench-venv/bin/python` (pyarrow 24.0.0 available).
- uv: `/home/caimlas/.local/bin/uv`.
- No existing `~/ninfer*` or `~/build-v100`.
- Port 18095 free. No benchmark llama-server running.
- `sudo -n` works on socrates.

## Lifecycle rule (do not skip)

The V100 production service is `gemma4-12b-qat.service`. Stop it ONLY for the
benchmark window. Restore it in a `finally` block even on failure.

Snapshot whatever is active at lane start, do not hardcode the restore target:
active V100 units observed historically include `gemma4-12b-qat` and
`btl4-q4km`. Confirm at start with `systemctl is-active`.

  sudo -n systemctl stop gemma4-12b-qat.service
  # ... benchmark ...
  sudo -n systemctl start gemma4-12b-qat.service   # in finally

Verify afterward: `systemctl is-active gemma4-12b-qat.service` returns `active`
and GPU 0 memory drops back near idle (~286 MiB).

## Install and build (from the NInfer model card)

Repo: https://github.com/ashalliants/ninfer-3090 (Apache-2.0).
Maintained artifact: https://huggingface.co/WarlaxZ/Inkling-2-Mini-NInfer-V100

```bash
cd ~
git clone https://github.com/ashalliants/ninfer-3090
cd ninfer-3090
BUILD_DIR=$HOME/build-v100 scripts/v100_build.sh ninfer ninfer-serve
```

This builds for `sm_70` from source on Linux. No prebuilt V100 binary exists.
Budget 30-45 min. Check `scripts/v100_build.sh` and the V100 guide in the repo
before running; flags may have moved since this doc was written.

## Model artifact

Pinned file `inkling2-mini-q8.ninfer`:
- bytes: 23,914,098,432 (22.3 GiB)
- SHA-256: `2167c0c0ff2ebb5d9dcf7ea5c8289ce13239bdc5104aac053af79a3b8cf009c1`
- artifact id: `36220e7183a840f7b32ccda590f1fcb9`
- Unsloth UD-Q8_K_XL GGUF, repacked byte-exact, plus DSpark drafter and vision tower.
- Layers 0-19 experts NVFP4, layers 20-23 BF16 (held as MXFP8 on 24 GB cards;
  on V100 they stay as stored).

Download and verify with the repo's pinned script:

```bash
cd ~/ninfer-3090
scripts/download-model.sh inkling2-mini
```

Budget 15-25 min. Do not skip the SHA-256 check.

## Serve (plain and DSpark)

From `~/ninfer-3090`:

```bash
# Plain decode baseline
BUILD_DIR=$HOME/build-v100 ~/build-v100/apps/ninfer-serve \
  models/inkling2-mini-q8.ninfer --vision --port 18095 --max-context 8192

# DSpark (the model's own 3-layer draft head; greedy output equals plain greedy)
BUILD_DIR=$HOME/build-v100 ~/build-v100/apps/ninfer-serve \
  models/inkling2-mini-q8.ninfer --vision --spec dspark --port 18095 --max-context 8192
```

Check the server's exact CLI on the built binary; `--port` and `--max-context`
names were taken from the model card and repo README. Use `--fit-context` if
the chosen context does not fit.

OpenAI endpoint: `http://127.0.0.1:18095/v1`, no API key.

Reasoning: NInfer serves reasoning separately in `message.reasoning_content`.
Inkling 2 Mini has no true off switch; use `reasoning_effort="none"` as a STRING.
A numeric `0` is rejected by llama.cpp-style servers and silently falls back to
default. This exact bug already cost one failed LCB run on socrates (see
`/tmp/lcb_v100_inkling_noreason.log`, first attempt).

## Benchmark ladder (one server at a time, control both sides)

Stage work under `~/llm-benchmarks/scripts/`. Reuse the harness style from
`intake_inkling2_v100.py` (speed probe, 75-problem LCB). Keep a timestamped
output JSON under `~/llm-benchmarks/results/`.

Speed, median of 6 samples per config, fixed prompts:
1. plain, greedy, 256 output tokens, 8K context.
2. DSpark, greedy, same prompts and context. Record acceptance if exposed.
3. prefill: 1K, 8K, 32K, 100K cold prompts; use server usage stats.
4. c8 aggregate if `--max-concurrency 8` is available. Expect N > 1 to disable DSpark.

Acceptance gate: DSpark greedy output byte-equal to plain greedy on the same
prompts. The model card reports this held on all tested prompts; verify here.

LCB (if time allows; ~2 h at these settings):
- The LCB runner is already patched on socrates to send
  `reasoning_effort="none"` (string) for any alias containing "inkling".
  Patch lives in `~/git/LiveCodeBench/lcb_runner/runner/oai_runner.py` line ~65.
- Alias `local/inkling2-mini-q8-v100-noreason` is already registered in
  `~/git/LiveCodeBench/lcb_runner/lm_styles.py`.
- Runner script: `/tmp/run-v100-lcb.sh` (points at port 18095).
- Use the same 75-problem set, temp 0, max_tokens 8192.
- Output dir: `~/git/LiveCodeBench/output/Inkling-2-Mini Q8_0 no reasoning (V100)`.
  Use a NEW dir name for this run; do not overwrite the llama.cpp result.

Reference results to compare
- NInfer author numbers: 94.4 tok/s DSpark, 78.8 plain over 12 chats;
  120.7 peak on maths; 1,930 tok/s prefill at 8K with `--prefill-chunk 8192`.
- Our llama.cpp Q8_0: 30.8 tok/s, LCB 0.733 (reasoning on) / 0.80 (minimum).
- Our Mac MLX 4-bit: 28.5 tok/s, LCB 0.72 (reasoning high).
- FlashNext on the same LCB set: 0.947 (reasoning off).

## Constraints and gotchas

- Never use `pkill -f` patterns that can match the calling shell. Kill by PID.
- One GPU job at a time. Stop each server before starting the next.
- Restore `gemma4-12b-qat.service` even if the build or run fails.
- Do not touch GPU 1 (RTX 3060), port 8082, or any other host's services.
- Do not commit credentials or API keys.
- No installer will run `curl | bash`; clone the repo and read the build script first.
- If the build fails, stop. Report the error. Do not route around it with a
  different engine without asking.

## Deliverables when done

- `~/llm-benchmarks/results/<timestamp>-ninfer-inkling2-v100.json` keyed by
  display name, with `speed`, `prefill`, `lcb`, `quant`, `engine_commit`, and
  `reasoning_setting` fields.
- A short verdict: does NInfer on our V100 beat 30.8 tok/s and LCB 0.80?
- Production service active and GPU 0 back near idle.

## Sources

- NInfer repo: https://github.com/ashalliants/ninfer-3090
- Model card (pinned hashes and V100 numbers):
  https://huggingface.co/WarlaxZ/Inkling-2-Mini-NInfer-V100
- Prior local handoff: `handoff_rapid-mlx_inkling2.md` (results dir on socrates)
- Current comparison data: `/Users/caimlas/inkling2-opt/bench-results.json`
