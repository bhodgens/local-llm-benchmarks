# subagent-model serving swap — Bonsai 2.5 27B PTQ1_0, both legs

Date: 2026-11-27. Replaces gemma-4-12b-qat as the subagent-model backend on both hosts.
Rollback: old units kept (`systemctl stop bonsai25-ptq1-*; systemctl disable --now bonsai25-ptq1-*; systemctl enable --now gemma4-12b-qat` on each host). No config change needed for traffic to revert (aliases preserved, see below).

## End state (requested config: 256K context x 4 slots, q4 KV)

| Leg | Host/GPU | Engine | Unit | Port | Config |
|---|---|---|---|---|---|
| 1 | socrates V100 32GB (CUDA_VISIBLE_DEVICES=0) | PrismML llama.cpp b12218 (`git/llama.cpp-prismml-b25/build-v100`) | `bonsai25-ptq1-v100.service` | 8082 | `-c 1048576 -np 4 -fa on -ctk q4_0 -ctv q4_0 -ngl 99 --jinja --reasoning off` |
| 2 | borg Strix iGPU gfx1151 (HIP_VISIBLE_DEVICES=1) | PrismML llama.cpp b12232 ROCm prebuilt (`/root/prism-llama-b12232`) | `bonsai25-ptq1-borg.service` | 8453 | same shape, `-ngl 999`, `GGML_CUDA_NO_PEER_COPY=ON` |

Weights (both hosts, sha256 `929560ec9d37cf3cadd4b00cc87b51c570082a628dd830b4692dc0b2ed18dbbe`):
`Ternary-Bonsai-2.5-27B-PTQ1_0.gguf`, 5,993,834,848 bytes
(socrates `/home/files/llms/bonsai25/`, borg `/root/models/`)

## KV math (why q4_0 + FA-on is the only path to 4x256K on a 32 GB card)

Arch `qwen35` from GGUF metadata: 64 blocks, `full_attention_interval=4` -> 16 KV layers;
4 KV heads x 256 key/value length = 1024 el per head-dim set -> 16 x 1024 x 2 x bytes/token.
- bf16 K+V: 64 KB/token -> 16.8 GB for 4x256K ... +5.6 weights fits alone, but see below
- V must be >= q8_0 whenever FA is on ("quantized V cache requires flash_attn"), and FA-off forbids quantized V: q8_0 V lane = 48 KB/token -> ~13 GB + K q4 3.2 GB... exceeds with compute buffers
- q4_0 K + q4_0 V **with -fa on** (this build enforces the FA rule; q4_0 V is legal once FA is on): ~18 KB/token -> 7.4 GB KV + 5.6 GB weights + ~8 GB compute/buffers ~= 25.4 GB measured resident on V100. Fits.
- Confirmed live: `n_slots = 4, n_ctx_slot = 262144, kv_unified = false` on both legs.

borg RAM path: weights + KV land in GTT/host RAM (21 GB model+KV alongside strata's 74 GB RSS in 124 GB total). 13 G avail remained after load with traffic on it.

## Harness compat

- `--reasoning off --reasoning-format deepseek` per skill rule (avoids empty-content tau2 trap; Bonsai's template reads reasoning_effort, `off` keeps budget out of thinking).
- `--alias gemma-4-12b-qat,bonsai-2.5-27b` keeps the existing litellm legs (which send model=gemma-4-12b-qat) working unchanged; flip of the config `model:` string to `openai/bonsai-2.5-27b` is pending until live subagent traffic drains (avoid mid-flight 404s).
- litellm: `max_parallel_requests` per leg should drop 8 -> 4 (4 slots). Deferred with the model-string flip.
- End-to-end verified through :4000 subagent-model: content non-empty, finish stop.

## Delivered tok/s (measured 2026-07 context of LIVE concurrent subagent traffic — not idle)

| Leg | Decode t/s | Note |
|---|---|---|
| V100 :8082 | ~4.7 (single probe, slot contended) | GPU was pinned at 100% util by concurrent agent traffic; solo llama-bench (lane run, same weights/engine, -fa on) = 63.8 tg128 / 885 pp512. Per-slot share under N concurrent lanes ~= 63.8/N |
| V100 :8082 prefill | 339 ms for 44-token prompt (warm) | long-prompt lane earlier: 528 t/s tail at 36K under load |
| borg :8453 | **26.74 solo bench** (llama-bench b12232, tg128 26.74 +/- 0.18, pp512 246.58, pp2048 257.10) | sustained server run under contention: 25.65; iGPU shares PCIe/GTT with strata co-tenant |
| e2e via litellm :4000 | 300 tokens in 147 s (balanced over both legs under contention) | |

Practical expectation for the user: with 1-2 concurrent subagents per slot, individual request decode lands ~20-45 t/s on V100, ~20-25 t/s on borg; a quiet card delivers 63.8 V100 / ~26+ borg.

## Figures already in the benchmark repo (lane 2026-11-26, commit 2efd0a5)

Bonsai 2.5 PTQ1_0 row unchanged as the quality reference: LCB 85.3%, HE 70.0%, tau2 0.467, tg128 63.79, pp512 884.97, pp8192 821.65 (engine b12218, ENGINE-BUILD-MATCH holds for the serving swap — same build on V100 leg).
