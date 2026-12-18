# ERNIE-5.5-Flash HTR v3 on borg Strix iGPU (gfx1151) — depth ladder, 2026-12-18

**Verdict: HCA compressed-KV + vLLM-HTR = RESIDENT-FLAT regime. No hy4-style collapse.
DSpark head gain holds at depth (no decay), accept ~3.0-3.6 tok/step reproduced.**

Stack: vLLM-HTR v0.3.1 (`ghcr.io/hawgauto/vllm-htr@sha256:ecb15ba0...`, rootful podman)
+ `hstolte/ERNIE-5.5-Flash-Preview-HTR` v3 (HTR halo-trellis 3.13 bpw, 101.87 GiB target
+ 5.14 GiB DSpark K2 `draft/`, NVFP4 KV, 1M ctx). Engine loaded **107.26 GiB**,
GPU KV pool **1,069,855 tokens** (log-verified). jobd jobs: 647 (download), 650 (image),
651 (cancelled — group bug), 653–657 (diagnostics), **658 (lane)**.

## Numbers (client-streamed, cold-fill, greedy; house protocol)

| ctx | pp (head-on) | dec (head-on) | pp (head-off) | dec (head-off) | head gain |
|---|---:|---:|---:|---:|---:|
| 512  | 382.0 | 37.8 | 403.8 | 23.1 | +64% |
| 2K   | 800.6 | 45.5 | 778.9 | 23.2 | +96% |
| 16K  | 806.5 | 39.4 | 814.6 | 23.4 | +68% |
| 131K | 738.3 | 36.8 | 745.4 | 22.8 | +61% |

(2K head-on gain +96% rests on the 45.5 rep pair vs 23.2; mean tok/step log lines 3.0–3.6.)

Depth profile: pp **rises** 382→807 (fixed-overhead amortisation, PHOTON-like) then
**-8%** at 131K; decode drifts 45.5→36.8 (-19% 2K→131K), head-off decode **flat**
23.1–23.4 across ALL depths. Contrast hy4 IQ2_AH same card: pp 180/156/65 (-64%),
decode 9.4/8.1/5.8, head benefit +49/+32/+16% decaying. The 112 GiB fully-resident
MoE never touches host paging — HCA's 128-tok compression + NVFP4 pool keeps the KV
inside the window, and DSpark drafting stays profitable even at 131K.

## Head proof (required per protocol)
7 `SpecDecoding metrics` lines in server_headon.log: mean acceptance length
3.53/3.11/3.59/3.00/4.00/3.19/3.02, per-position rates 0.84→0.20, avg draft
acceptance 40–52%. Head-off boot log has **zero** SpecDecoding lines (control valid).
Prometheus `/metrics` counters captured (metrics_headon_prom.txt).

## vs published (author self-report, hstolte README)
- B=1 decode claimed 27.9–39.6 → measured 36.8–45.5 ✔ (met/exceeds; greedy vs baidu sampling)
- cold pp claimed 568–620 @8–32K → measured 800–807 @2–16K, 738 @131K ✔ exceeds
- mean_acc 3.08 → measured 3.0–3.6 ✔ reproduced
- no-spec B=1 claimed 18.8 → measured 22.8–23.4 ✔ exceeds (different filler)
First independent confirmation outside the authors' box; quality legs (LCB/tau2) out of scope.

## Two blocking env bugs found + fixed (borg-specific)
1. **iGPU invisible in container.** The image bakes `ROCR_VISIBLE_DEVICES=0` +
   `HIP_VISIBLE_DEVICES=0`; passing `--device=/dev/dri` (both cards) makes index 0 the
   R9700 and `HIP_VISIBLE_DEVICES=1` → hipInit rc=100. Fix: pass **only
   `--device=/dev/dri/renderD129`** — iGPU becomes device 0 with the full unified window.
2. **62.47 GiB GTT ceiling.** Kernel 7.0.0-44 amdgpu DKMS defaults TTM pool to ~62 GiB.
   Runtime unlock (no reboot): `rmmod amdgpu amddrm_ttm_helper amdttm; modprobe amdttm
   pages_limit=32505856; modprobe amdgpu gttsize=126976 no_system_mem_limit=1` →
   torch reports 124.0 GiB, 112 GiB hipMalloc OK (118 fails — KHO keeps ~9 GiB).
   NOT persistent across reboot; no grub edit was consented this session.
3. Podman root NSS can't resolve `render` by name → `--group-add "$RGID"` (993).

## Files
- ladder_headon.json / ladder_headoff.json (+ early/131k parts) — raw probe legs
- server_headon.log / server_headoff.log / *_boot.log — engine evidence (accept lines)
- accept_headon.log / accept_headoff.log / metrics_headon_prom.txt — head proof
- sha_target.log (rc=0), sha_draft.log (rc=1 — upstream SHA256SUMS stale; local
  sha256 == HF LFS oids for all 4 draft shards, verified)
- scripts: ernie_depth_probe.py, job_ernie_htr_lane.sh, gtt_probe.py (in llm-benchmarks/scripts)
