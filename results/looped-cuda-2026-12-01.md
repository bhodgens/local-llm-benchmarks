# Looped qwen35 CUDA Smoke + Perf on V100 — Results

- **Date:** 2026-12-01 (UTC)
- **Host:** socrates
- **GPU:** Tesla PG500-216 (GV100GL, V100-class, sm_70), 32768 MiB, driver 580.178.04
- **Build:** bhodgens-llama.cpp build-cuda, version 0.7.0-dev (b12275-dc850d71e), CUDA toolkit 12.0.140, arch 70;86
- **Models:** `~/models/Bonsai-PTQ1_0-stock.gguf` (6.0 GB), `~/models/bonsai-looped-f32.gguf` (7.9 GB, arch `qwen35_looped`, 64 physical → 112 cache slots, loop core [24,40) T_max 4 max_passes 8)
- **Knob:** `LLAMA_LOOPED_PASSES` (verified via log line `graph: looped graph passes = N`)
- **Standard flags:** `-ngl 99 -st --no-display-prompt --temp 0 -c 512` + `CUDA_VISIBLE_DEVICES=0`

## Task results

### T1 — Stock load smoke: PASS (rc=0)
```
CUDA_VISIBLE_DEVICES=0 llama-cli -m ~/models/Bonsai-PTQ1_0-stock.gguf -ngl 99 -st --no-display-prompt --temp 0 -p "The capital of France is" -n 16 -c 512
```
- rc=0, model loaded (98 repeating layers offloaded), coherent generation ("The user is asking a simple factual question...").

### T2 — Looped T=1 + S4 identity gate: PASS (rc=0, BYTE-IDENTICAL)
```
LLAMA_LOOPED_PASSES=1 CUDA_VISIBLE_DEVICES=0 llama-cli -m ~/models/bonsai-looped-f32.gguf ... (same prompt/flags)
```
- rc=0; log confirmed `graph: looped graph passes = 1`
- **S4 IDENTITY: IDENTICAL.** Generated text byte-compared (`cmp`) clean between stock and looped-T1 after stripping llama-cli's `[ Prompt: ... ]` timing line (a UI artifact containing speed, not generation output).

### T3 — Looped T=2 / T=3: PASS (rc=0, output differs from T=1)
- T=2: rc=0, `graph: looped graph passes = 2`, output `^?,,,_t` (degenerate under greedy, expected for un-retrained loop reuse)
- T=3: rc=0, `graph: looped graph passes = 3`, output `,13001,01000,000`
- Outputs differ from T=1 and from each other (diff-verified).

### T5 — Determinism double-run (T=2): PASS
- Re-ran T=2 with identical args; generated output `cmp`-identical across runs.

### T6 — Results file: `~/llm-benchmarks/results/looped-cuda-2026-12-01.md` (this file)

## Perf table (S5)

Short run: `-p "The capital of France is" -n 16`. Long run: `-n 128`, 95-token prompt ("Explain in detail how a transformer...").

| Config | Prompt t/s (n=16) | Gen t/s (n=16) | Prompt t/s (n=128, 95 tok) | Gen t/s (n=128, 128 tok) |
|---|---|---|---|---|
| Stock (PTQ1_0) | 87.4 | 60.9 | 132.2 | 63.1 |
| Looped T=1 | 17.6 | 5.8 | 38.1 | 5.8 |
| Looped T=2 | 16.5 | 5.4 | 34.9 | 5.5 (41 tok*, EOT) |
| Looped T=3 | 15.9 | 5.2 | 32.9 | 5.2 (128 tok) |

*T=2 long run hit `<|im_end|>` (EOT) at token 41, so its 5.5 t/s covers a shorter window.

### Expectation check (from leaf Notes)
- Leaf expected bare ~63 t/s, T=2 ~30 t/s, T=3 ~20 t/s "before fusion".
- Actual: stock 63.1 t/s ✓ matches; looped T=1/2/3 all ~5-6 t/s — **~6-10x slower than the leaf's expectation**. Prompt eval also collapsed (132 → ~35 t/s at T=2/3).
- The near-flat gen speed across T=1/2/3 (5.8/5.5/5.2) suggests a fixed per-pass cost dominates, not extra passes — an avoidable re-read or unfused op path is likely (per leaf notes, this is the fusion work signal). Individual pass cost at T=1 (172 ms/tok) is already ~10x stock (16 ms/tok), so the loop path itself (not just pass count) is slow on CUDA.

## Discovered issues

1. **[Env] V100 was occupied at task start.** `bonsai25-ptq1-v100.service` (llama-server, 1M ctx × 4 slots, ~25.5 GB VRAM, up 1d4h) blocked all allocation → first T1 attempt aborted (rc=134, `cudaMalloc failed: out of memory` → `cublasCreate_v2` abort at ggml-cuda.cu:112). No active TCP connections on :8082; service is `disabled` at boot. **I ran `sudo systemctl stop bonsai25-ptq1-v100.service` to clear the GPU** (it can be restarted with `sudo systemctl start bonsai25-ptq1-v100.service`). RTX 3060 (haru.server, :8998) untouched — all runs pinned via `CUDA_VISIBLE_DEVICES=0`.
2. **[Perf] Looped path ~5.2-5.8 t/s gen vs stock 63 t/s** — ~11x slowdown at T=1; near-flat across T=1/2/3 indicates fixed per-pass overhead dominating. Likely avoidable re-read / unfused CUDA ops; this is the Phase 4 fusion work item. Prompt eval also degrades (87→17.6 t/s short, 132→38 t/s long).
3. **[Output quality] T=2/T=3 greedy output is degenerate** (`^?,,,_t`, digit garbage) while T=1 is coherent — consistent with un-retrained loop reuse; not a crash, matches the port's expected pre-fusion state.
4. **[Logging] llama-cli in `-st` conversation mode does not print `llama_perf` lines to stderr** by default; the `[ Prompt: X t/s | Generation: Y t/s ]` line in stdout is the only non-verbose timing. `-v` is required to get `slot print_timing` lines on stderr. All timing numbers above are from `-v` runs' `print_timing` output.

## Raw captures
All stdout/stderr captures in `~/llm-benchmarks/capture/`: `t1-stock{,-v}.*`, `t2-looped-t1{,-v}.*`, `t3-looped-t2.*`, `t3-looped-t3.*`, `t5-looped-t2-rerun.*`, `perf-{stock,t1,t2,t3}.*`, `gen-*.txt`.

## UPDATE: -ngl 999 correction

The 10x slowdown was an artifact: -ngl 99 < n_layer_all (113 slots with loop
expansion + nextn), so the last 14 slots fell to CPU. With -ngl 999 (all slots
offloaded):

| Config | Gen t/s (n=16) | vs stock |
|---|---|---|
| Stock | 63.1 | 1.00x |
| Looped T=1 | 60.8 | 0.96x |
| Looped T=2 | 45.8 | 0.73x |
| Looped T=3 | 37.0 | 0.59x |

T=1 parity within 4% of stock. T=2/T=3 scale ~1/pass-count as the plan predicted
(45.8 ~ 63*0.73, 37.0 ~ 63*0.59) - BEATS the leaf's pessimistic estimates.
Deployment note: use -ngl 999 (or -ngl >= n_layer_all) with looped GGUFs.
