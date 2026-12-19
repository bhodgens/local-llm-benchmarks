# DSV41-FLASH-STRIX lane — intake + host decision (2026-12-19)

Model: AtomicChat/DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-GGUF
(DeepSeek-V4.1-Flash-1214 base, rank-1 uncensor adapter @ scale 2.0 baked into
shards 4-7; 40 routed expert tensors keep base bytes per cards/merge.json.)

## Host/quant decision

Repo tiers (HF api tree, verified bytes): IQ2_XXS-Engram-Q3_K 222.88 GB,
IQ1_M 231.47, IQ2_XS-Engram-Q2_K 246.09, IQ2_XXS 248.99, IQ2_XS 292.17,
Q2_K-Fast 303.70 (Q2_K-Fast duplicated in subdir — count once). DSpark draft
sidecar 8.5 GB, mmproj BF16 0.97, LoRA 0.46 (do NOT load — baked in).

**socrates = honest NO-GO row.** Cards: RTX 3090 24 GB, V100/PG500 32 GB,
RTX 3060 12 GB (jobd device probe, live). Smallest full tier IQ1_M = 231.47 GB
> largest card 32 GB by 7.2x. Even attention+dense-only GPU residency is not a
regime this harness benches (house rule: no test-load jobs on cards that cannot
hold a meaningful working set). No smaller tier exists in this repo.

**borg Strix iGPU (gfx1151, 124 GiB UMA + 2TB NVMe) = chosen regime.**
Precedent: hy4 IQ2_AH 135 GB ran there at 6-9 t/s with --n-cpu-moe 40 + mmap
(results/hy4-strix-head). Chosen quant: **IQ2_XXS-Engram-Q3_K (222.88 GB)** —
README cards/rungs.json shows it is the smallest build and the repo pairs it
with the Q3_K Engram table (best quality/size among the two compact Engram
pairings; IQ1_M is 8.6 GB larger with IQ4_NL table and IQ1 trunk = worse
quality). README notes Maya DS4 1.2.16 supports IQ4_NL Engram tables only —
for Q3_K/Q2_K tables llama.cpp is the prescribed engine. Engine: existing HIP
build /home/caimlas/lcpp-hy4-build @ lcpp-hy4 6234f7e — verified in-tree:
MODEL_ARCH.DEEPSEEK41, src/models/deepseek41.cpp (errors on non-converted
dspark sidecar), common/speculative.cpp draft-dspark wired, libllama.so
contains graph_dspark symbols.

Disk gate (measured 08:16Z): / on borg ext4, 253 GB free at /home (same fs)
≥ 231.4 GB needed (223 model + 8.5 draft), ~21 GB margin after. Never /root.
RAM at start 38 GB avail + 32 GB swap + mmap/lazy page-cache streaming —
the hy4 pattern keeps the big shards evictable, peak RSS sized by --n-cpu-moe.

## Lane

- Download: /home/caimlas/dsv41_dl_borg.sh (single-writer curl -C -, per-file
  sha256 vs repo SHA256SUMS, .lane-ready marker), detached on borg from
  08:16Z, ~21 MB/s (DSpark done 08:18, shard 3 of IQ2_XXS-Engram-Q3_K in
  flight at 08:27).
- Legs: jobd gpu queue, arch=gfx1151, mem 96 GiB, host_pin via chain:
  - 974 = head-ON (draft-dspark, --spec-draft-n-max 4) — depends_on 967
  - 975 = head-OFF control + canonical llama-bench -p512 -n128 -r2 — depends_on 974
  - script: scripts/job_dsv41_strix_head.sh (hy4 v3 recipe + gate on
    .lane-ready, accept proof grep 'draft acceptance', ladder 2048/16384 x2
    + 131072 x1 gated on projected pp<2400s, -cache-type-k q8_0 fallback
    NOT enabled by default — hy4 baseline kept FA-on/q8 out for like-for-like;
    see below)
- Output: results/dsv41-strix-head/ (ladder_headon/headoff.json,
  accept_headon.log, llama_bench_ctl.json, server logs).
- Gates: quality legs ONLY if decode >10 t/s @2K (expect hy4-like 5-9 t/s
  regime-limited at 223 GB streamed → document and stop). Depth-collapse
  contrast row vs hy4 is the deliverable either way.
- Queue slip check per brief: if borg chain (954/955 → 967-973) slips >48h,
  deliver staged-partial (download+sha done, legs queued).

## Board
IN: DSV41-Flash IQ2_XXS-Engram-Q3_K @ borg Strix UMA (jobs 974/975), download
    lane running on borg detached.
OUT (pre-committed): socrates 3090/V100/3060 NO-GO row (no card ≤ 231 GB tier);
    R9700 32 GB discrete also NO-GO (strata-hy4 lane precedent: 135 GB model
    only ran on iGPU UMA; R9700 legs stay for resident quants).
