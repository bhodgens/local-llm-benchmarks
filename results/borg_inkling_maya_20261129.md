# Inkling-2-Mini on borg (R9700 gfx1201 + iGPU Strix gfx1151) — speed lanes, 2026-11-28/29

Perf only (no LCB/tau2 legs this session). Same IQ4_NL file on both devices:
`/root/models/Inkling-2-Mini-IQ4_NL.gguf`, sha256 cbdf3fa9...81af4, 17.6 GB.
Maya lane uses the official Maya-L NVFP4 pack (17.6 GB) + DSpark drafter 0.4 GB.

## llama.cpp inkling2-speed fork (carl0sfelipe, 2eb2530ec, HIP gfx1151;gfx1201)

| device | shape (q4_0 KV, fa on) | fits | shallow t/s | at-depth t/s | depth |
|---|---|---|---|---|---|
| R9700 | c4 x 256K (prod shape) | NO (34.4 GB > 32) | — | — | — |
| R9700 | c4 x 64K | yes | 53.7 / 54.0 | 53.3 | 63K |
| R9700 | c4 x 32K | yes | 53.4 / 52.6 | 53.3 | 32K |
| R9700 | c1 x 192K | yes | 26.2 | 26.2 | 188K (likely CPU spill) |
| iGPU | c4 x 256K (prod) | YES | 34.1 / 34.2 | 34.4 / 34.5 | 251K |
| iGPU | c8 x 128K q4_0 | yes (93->82 GB RAM) | 34.5 | 25.1 (slot0 @126K) | 126K |
| iGPU | c8 concurrent x8 busy | — | 12.0 t/s AGGREGATE (1.5/lane) | — | shallow |
| dual | R9700+iGPU `-d ROCm0,ROCm1 -sm row` | REFUSED at load: "device ROCm0 does not support split buffers" (HIP) | | | |

Correctness gate on every lane: 17*23 -> 391, no corruption (llama.cpp #32710 class).

## Project Maya v1.1.84 (maya-ik2 engine, HIP; build-hip rebuilt gfx1201;gfx1151)

Model: Inkling-2-Mini-Maya-L-NVFP4.gguf (17.6 GB), DSpark drafter on, fp8 KV
(16 KiB/tok, loop-shared). Single-stream engine (no c>1). x1 slots.

| config | fits | shallow t/s | at-depth t/s | fresh prefill |
|---|---|---|---|---|
| R9700 x1 256K (--bench) | yes, 22.3 GiB resident | 113.0 (82.9-141.9), boot-measure 96.1 | 35.5 @247K | 1187 @8K / 339 @247K |
| R9700 x1 512K | yes (resident) | 88-93 | 25.5 @462K | 207 @462K |
| R9700 x1 1M (offload/streaming) | boots | 19-42 | 9.3 @660K | 134 @660K |
| iGPU APU x1 256K | yes | 43.4 | 22.4 @247K | 583 @247K |

## Verdicts

- 256K concurrent prod shape: llama.cpp fork iGPU c4x256K q4_0 (~34 t/s single-active-lane, flat to depth) remains the config.
- Short/mid ctx single stream: Maya R9700 113 t/s is the borg record (2.1x fork, 1.3x flashnext prod 86.3). DSpark earns it (87 plain -> 113 drafter+lookup, 64% accept).
- Maya depth is a decay curve on the R9700: 113 -> 35 (250K) -> 25 (460K) -> 9 (660K). 1M "works", is not usable.
- Concurrency on the iGPU is bandwidth-shared: 8 busy lanes = half of 1 lane. Lanes pay only when mostly idle.
- No hybrid expert placement path exists on AMD for Inkling in any public engine (Maya: HIP-gated out; fork: HIP refuses split buffers).
- Inkling offers no q4 KV in Maya (fp8/f16 only); llama.cpp fork does (q4_0, iq2_xxs possible but router near-ties make <q4 risky).

Artifacts: borg /root/bench/inkling_borg_20261129/, /root/bench/maya_fork_20261128/,
/root/maya/project-maya (+ maya-bench-results.txt), /root/bench25/ (bonsai dflash lanes).
