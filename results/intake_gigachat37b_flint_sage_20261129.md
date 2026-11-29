# V100 Intake+Quality Lane — GigaChat4-37B / Flint / Sage-A1.5 (2026-11-29)

Models: ai-sage/GigaChat4-37B-A4B Q4_K_M, unsloth/flint-GGUF UD-Q4_K_XL, InternScience/Sage-A1.5 Q4_K_M (+mmproj).
Hardware: Tesla PG500-216 (V100 32GB, sm_70) full offload. ONE prod window: bonsai25-ptq1-v100 stopped 10:17, restored+verified 14:00 (health ok, 8-token completion " Paris."). tau2 user-sim LFM2.5-8B on the RTX 3060 (CPU-offload mode, :18099; TTS server :8001 untouched).

## Engines

| Model | Build | Commit | Note |
|---|---|---|---|
| GigaChat4-37B | `~/git/llama.cpp-pr32767/build-gigachat4` | PR #32767 (0541e50e2, 12430) | `gigachat4` arch NOT in master (verified grep); official vendor recipe uses the PR branch. Flags: `-sm layer -ctk/-ctv q8_0 --reasoning-format deepseek --spec-type draft-mtp --spec-draft-n-max 3 -c 65536` |
| Flint | `~/git/llama.cpp-master/build-flint` | 918fe468d (12843) | contains a37cc4610 "add Flint (#30928)"; `-c 32768` (not 64K: 23.33 GiB weights + KV headroom, per prep notes) |
| Sage-A1.5 | same master build | 918fe468d (12843) | arch string `qwen35moe`; +mmproj (clip/qwen3vl_merger, text legs only); MTP draft n-max 3 (blk.40.nextn.* verified) |

## Intake findings

| Model | File | Arch | Total / Active params | MTP in GGUF | Vocab / template | Verdict |
|---|---|---|---|---|---|---|
| GigaChat4-37B | 21.66 GiB (23 253 070 016 B, sha256 recorded) | `gigachat4`, 33L + 1 nextn, GDN/Mamba2 ssm.*, MLA kv=1 head kl576 | 38.26 B total; expert-math active ≈ 4.61 B (192e top-8 + 1 shared) — matches "37B-A4B" | YES: 12 nextn tensors, `nextn_predict_layers=1` | 128 256; 44.6K-char chatml-v5 template, `reasoning` switch (default ON), tool-calling | PASS — MTP drafting verified live (56–63% accept) |
| Flint | 23.33 GiB (25 054 688 704 B) | `flint`, 49L, 256e top-6 + 2 shared, SW-513 (35 sliding/14 full) | 39.79 B total; active ≈ 2.82 B — matches "~2.5B active" claim | NO nextn tensors → no MTP lane | 150 144; 2.3K-char native template, no thinking switch | PASS — but quality well below claims (see below) |
| Sage-A1.5 | 20.22 GiB + 0.84 GiB mmproj | `qwen35moe`, 41L, 256e top-8, hybrid SSM (full_attention_interval=4) | 35.51 B total; active ≈ 3.52 B — matches "35B, 3B active" tweet | YES: 4 nextn tensors (blk.40.nextn.*) | 248 320; 9.0K-char template with `enable_thinking` | PASS serving; tau2 behavior anomaly (see notes) |

## Results (75q release_latest LCB · 60q exec-scored HE · tau2 airline 15 tasks seed 42)

| Model | LCB | HE | tau2 | tg128 (bench) | pp512 (bench) | pp8K (probe) | decode notes |
|---|---|---|---|---|---|---|---|
| GigaChat4-37B Q4_K_M (MTP-3) | **0.7733** | 0.650 | 0.133 (2/15) | 76.17 | 929.1 | 495.3 | shallow 96.5–97.0; deep@35K 43.0; MTP accept 62.8% probe / 56.6% tau2 |
| Flint UD-Q4_K_XL | 0.5333 | **0.800** | **0.200** (3/15) | 96.46 | **2662.8** | **2776.8** | shallow 92.7–92.9; deep@26.5K 83.3 |
| Sage-A1.5 Q4_K_M (MTP-3) | 0.7467 | 0.3167 | 0.000 (0/15) | **114.88** | 2557.3 | 1571.2 | shallow 120–122; deep@26.5K 152 |
| (ref) Bonsai-2.5 PTQ1_0 | 0.8533 | 0.700 | 0.467 | 63.79 | 885.0 | 821.7 | prior lane |

Thinking was suppressed per-request on all LCB runs (LCB_DISABLE_THINKING; GigaChat uses `chat_template_kwargs.reasoning=false`, Flint template has no switch — allowlist registered in oai_runner, aliases in lm_styles, all three verified in LanguageModelStore).

## Verdicts

- **GigaChat4-37B-A4B is the real find**: LCB 77.3% from a 4.6B-active MoE at 76–97 t/s on V100, MTP drafting works day-zero (1.4× class speedup consistent with vendor's H100 ratio). tau2 0.133 (12/15 sims hit the 300s timeout — long reasoning turns vs CPU user-sim; agent reliability trails Bonsai-2.5 by a wide margin). Best paper score among the three, as expected; credible 1M-ctx orchestrator candidate.
- **Flint UD-Q4_K_XL: quality NOT matching claims** on this slice — LCB 53.3% (vs SWE-bench-verified 74.2 marketing, different benchmark but the coding signal is weak: HE 80% only). It is the preflight champion: 2.66K t/s pp512 + 96.5 t/s tg128 + tiny deep-ctx penalty (83 at 26K) from the sliding-window design. Fine KV math (23.3 GiB fit at -c 32768).
- **Sage-A1.5 splits hard**: LCB 74.7% and 114.9 t/s tg128 (fastest decode of the session; SSM-hybrid keeps deep-ctx decode at 152) — but HE 31.7% and tau2 0.000 with 10 empty assistant turns + 8 timeouts in the airline sims. Its enable_thinking template routes poorly under the suppression kwargs used here; on paper a strong coder, in this canonical harness family it did not deliver. Recommend a thinking-ON tau2/LCB rerun before any fleet use.

## Process notes

1. `gigachat4` arch is absent from master HEAD 918fe468d — the PR branch build was required (vendor README confirms PR #32767). `--sm` long-form rejected by PR build (only `-sm`); fixed in lane script.
2. llama-bench must run with the lane server stopped (VRAM); first attempt OOMed silently and returned header-only output. Lane restructured: probe → stop → bench → restart.
3. speed_probe_v3's `/completion` path is rejected by master build in some configs (HTTP 400) — new `scripts/dflash_lora/speed_probe_chat.py` (same protocol, robust) used for Flint/Sage re-probes in a short post-lane GPU gap (prod stopped ~6 min, restarted and verified).
4. tau2 user-sim: 3060 holds TTS (:8001) + rumble; full offload OOMed — LFM2.5-8B served `-ngl 0` CPU-mode on :18099. Same sim config across all three models (comparable; slows timeout-prone agents).
5. GigaChat chat sanity returned empty content via chat-completions in probes (`content` empty, reasoning channel carries text) but HE/LCB runners read it fine — scores unaffected; noted as a probe artifact.
6. Downloads: all three verified by sha256 (`/home/files/llms/{gigachat4-37b,flint,sage-a1.5}/*.sha256`); sizes match HF paths-info (23.25/25.05/21.71+0.90 GB).
7. Disk after: /home 107 GB free (95% used). No model files purged.

## Artifacts

- Lane script: `scripts/gfs_lane_v100.py`; probe: `scripts/dflash_lora/speed_probe_chat.py`
- Sidecar + logs: `/tmp/gfs_lane/{results.json,lane.log,server_*.log,lcb_*.log,he_*.log,tau2_*.log,probe_flint.json,probe_sage.json}`
- Intake JSONs: `/home/caimlas/.hermes/cache/scratch/intake_{flint,gigachat,sage}.json`, templates dumped alongside
- HE raw: `results/humaneval_{gigachat,flint,sage}_20261129.jsonl`
- tau2 saves: `~/git/tau2-bench/data/simulations/gfs_{gigachat,flint,sage}_*`
- LCB outputs: `~/git/LiveCodeBench/output/{alias dirs}`
- Engines: `~/git/llama.cpp-master/build-flint`, `~/git/llama.cpp-pr32767/build-gigachat4` (llama-bench added to PR build via unit `lbench-prbuild`)
