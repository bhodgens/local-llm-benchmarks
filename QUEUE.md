# Benchmark Queue

Models queued for benchmarking. Not yet downloaded or run.

---

## 1. MiniMax-H3 (realrebelai/MiniMax-H3_GGUFs)

- Source: https://huggingface.co/realrebelai/MiniMax-H3_GGUFs/tree/main
- Target GPU: V100 (CUDA0, 32GB)
- Requested quant: Q4_K_M

### Available Q4_K_M files

| File | Size | Type |
|------|------|------|
| MiniMax-H3-FL2VA-Q4_K_M.gguf | 19.9 GB | Text-to-Video (FL2VA = Flow matching Language-to-Video-Audio) |
| qwen3vl-32B-MiniMax-H3-Q4_K_M.gguf | 14.6 GB | Vision-Language (Qwen3-VL-32B + MiniMax-H3) |

### BLOCKER: Not a text-only LLM

This repo is a multimodal/video generation model. Tagged: text-to-video, minimax, comfyui.
The FL2VA variant is a video generation model requiring ComfyUI + separate VAE files
(https://huggingface.co/Comfy-Org/MiniMax-H3/tree/main/vae). It cannot run in llama.cpp
as a chat/coding model and is not benchmarkable with HumanEval/LCB/Aider.

The qwen3vl-32B variant is a vision-language model (may support text generation via
llama.cpp if the architecture is supported). This is the more viable candidate for the
coding benchmark suite, but requires --mmproj and vision support.

### Download URL (qwen3vl variant - more viable for text benchmarks)
```
https://huggingface.co/realrebelai/MiniMax-H3_GGUFs/resolve/main/qwen3vl-32B-MiniMax-H3-Q4_K_M.gguf
```
Dest: /home/files/llms/qwen3vl-32B-MiniMax-H3-Q4_K_M.gguf

### Download URL (FL2VA video variant)
```
https://huggingface.co/realrebelai/MiniMax-H3_GGUFs/resolve/main/MiniMax-H3-FL2VA-Q4_K_M.gguf
```
Dest: /home/files/llms/MiniMax-H3-FL2VA-Q4_K_M.gguf

### Needs resolution before benchmarking
1. Which Q4_K_M file? (FL2VA video vs qwen3vl text+vision)
2. llama.cpp architecture support for MiniMax-H3 / qwen3vl-32B unverified
3. If FL2VA: cannot use coding benchmark suite, needs ComfyUI workflow instead
4. VAE files needed separately for FL2VA variant

---

## 2. Qwen3.6-35B-A3B-Escha-W2 (EschaLabs)

- Source: https://huggingface.co/EschaLabs/Qwen3.6-35B-A3B-Escha-W2
- Target GPU: V100 (CUDA0, 32GB)
- Quant: 2-bit eschamoe (NOT Q4_K_M, NOT GGUF)

### Model details

| Property | Value |
|----------|-------|
| Base | Qwen3.6-35B-A3B (MoE, 256 experts) |
| Quantization | 2-bit eschamoe (mixed 2/3-bit per projection), int8 dense |
| Format | Safetensors (3 shards, 12.3 GB total) |
| Min GPU | 16 GB VRAM, NVIDIA Ampere (sm_80) required |
| Runtime | escha (SGLang engine or ZML engine) -- NOT llama.cpp |
| API | OpenAI-compatible /v1 on port 30000 |
| License | Apache-2.0 |

### BLOCKER: V100 is sm_70 (Volta), below sm_80 (Ampere) minimum

The escha runtime requires Ampere or newer. V100 compute capability 7.0 < 8.0 minimum.
Triton (used by SGLang engine) does not support sm_70. The model will not run on V100.

### BLOCKER: Not GGUF, requires escha runtime

This is safetensors with custom eschamoe quantization. Cannot be loaded by llama.cpp.
Requires installing escha runtime (separate repo: EschaLabs/escha-runtime-qwen3moe).
Needs Python 3.12, torch==2.9.x, CUDA 12.8+.

### Download
```
hf download EschaLabs/Qwen3.6-35B-A3B-Escha-W2 --local-dir /home/files/llms/escha-w2
```
(3 safetensors shards: 5.37 + 5.31 + 1.62 GB = 12.3 GB)

### Needs resolution before benchmarking
1. V100 (sm_70) does not meet sm_80 minimum -- consider 3060 (sm_86) instead?
2. Requires escha/SGLang runtime install (not llama.cpp)
3. torch==2.9.x + CUDA 12.8 dependency chain may conflict with existing setup
4. Not Q4_K_M -- this is a 2-bit quant, much more aggressive

---

## 3. BTL-4 (badtheorylabs/BTL-4) -- ACTIVE

- Source: https://huggingface.co/badtheorylabs/BTL-4
- GGUF: https://huggingface.co/bartowski/badtheorylabs_BTL-4-GGUF
- Base: Ornith-1.0-35B (qwen3_5_moe arch, MoE)
- Tags: agentic, tool-use, code, reasoning, image-text-to-text
- License: Apache-2.0
- Claimed: LCB v6 66.1%, BFCL v4 73.5%, SWE-bench Verified 78.4%
- Generation settings: temp=1.0, top_p=0.95, ctx 262144 native
- Reasoning: deepseek format, must strip reasoning from old turns

### Phase 1: IQ2_XXS on 3060 (12GB, sm_86) -- COMPLETE
- File: badtheorylabs_BTL-4-IQ2_XXS.gguf (9.78 GB)
- Full GPU offload, --reasoning off, --jinja, --reasoning-format deepseek
- Harness: tok/s + LCB (75 problems) + tau2 (airline, 15 tasks)
- Script: scripts/run_btl4_iq2xxs.py
- Results: tok/s=72.9, LCB=50.7%, tau2=0.38 (5/15 passed), VRAM=9905 MiB
- User sim: Qwythos-27B on V100 (Gemma ExLlamaV3 needs Ampere+, cannot use V100)

### Phase 2: Q4_K_M on V100 (32GB, sm_70) -- COMPLETE
- Done (pre-2026-09-07): LCB 0.92, tau2 0.20, 88.8 t/s (progress entry `BTL-4 Q4_K_M`).
- Also benched: DogukanUrker community Q4_K_M build (91.7 t/s, LCB 0.92, tau2 0.40)
  - statistically same model, see 2026-09-07 block below.

---

## Queued: ThumbLLM model (Qwen3.5-4B-MTP Q4_K_M) -- COMPLETE

- Benched earlier (see progress `Qwen3.5-4B-MTP Q4_K_M (ThumbLLM)`):
  LCB 0.56, tau2 0.2727 (backfilled via tau2_backfill_3models.py).

---

## Queued: Qwopus3.8-27B-Flash MTP Q4_K_M (V100) -- COMPLETE

- Benched 2026-09-06/07: sanity 96%, LCB 0.773 (clean rerun), tau2 0.2667
  (backfill), MTP n3 42.9 t/s. Interesting result: its LCB strength does NOT
  transfer to agentic tool use (0.267 vs plain Qwen3.8 MTP 0.40).

---

## Disk Space

Note: the "366 GB free" figure above predates 2026-09-07. Current: ~38 GB free
(after 20 GB BTL-4 + 2.7 GB MiniCPM + 0.35 GB draft downloads + 37 GB pip cache
purge). /home sits near capacity; prune before adding >30 GB models.

---

## Queued (2026-09-07): Qwen3.8-27B-OBLITERATED-Mythos-Class-Agentic Q4_K_M

- Source: https://huggingface.co/medismera/Qwen3.8-27B-OBLITERATED-Mythos-Class-Agentic
- Quant: Q4_K_M (community GGUF when published; otherwise quant from safetensors)
- Family: Qwen3.8-27B abliteration ("OBLITERATED") x Mythos-class agentic tune.
  Note the Qwen3.8 family needed the allowlist fix for thinking suppression
  (qwen38 token now in oai_runner.py); verify enable_thinking:false live before
  LCB, fall back to --reasoning-budget 0 if the template ignores it.
- Target: V100 full offload (~16 GB at Q4_K_M)
- Harness: full lane per house pattern (speed probe -> sanity:25 -> LCB 75
  thinking-off -> tau2 airline/15/seed42/conc2 w/ LFM user sim on 3060)
- Context of interest: benchmarks BOTH against the Qwen3.8 family results
  (0.4667-0.50 tau2, 0.80-0.88 LCB) and against Qwythos-9B-Mythos (the
  Mythos-trace line, LCB 0.587/tau2 0.40)
- Status: QUEUED (not downloaded, not run)

---

# OPEN ITEMS (2026-09-07 audit)

## Genuinely runnable, needs user decision
- **MiniCPM5-2B tau2 variance check**: GPU lanes scored 0.571 (3060) vs 0.333
  (V100); traced to 3 bistable agent-loop tasks, McNemar p=0.42 on LCB (noise).
  Optional: 3-seed tau2 average for a defensible single number (~45 min).
  Blocked until Haru-4B releases the 3060 (holding 10.6/12.3 GB) AND the
  MiniCPM5-2B-Q8_0.gguf is re-downloaded (~2.7 GB, pruned in a disk purge;
  openbmb/MiniCPM5-2B-GGUF).

## QUEUED (2026-12-10): MiniCPM5-15B-A2.5B Q4_K_M rerun — root cause fixed
- Dec-8 row invalid on both legs. VERIFIED root cause of the 25/75 LCB empties
  AND tau2 0.0 (14/15 empty_response): thinking was never suppressed —
  `lane_minicpm5_q4_v100.py` did not export `LCB_DISABLE_THINKING=1` (the
  oai_runner 'minicpm' allowlist entry is gated behind that env var, so the
  kwarg never fired), and the tau2 launch had no `--chat-template-kwargs`.
  Model thought through the 4096 budget -> content="". Same bug class as the
  2026-09-06 LCB empty-content audit.
- FIX APPLIED to scripts/lane_minicpm5_q4_v100.py (2026-12-10): LCB leg now
  sets LCB_DISABLE_THINKING=1; tau2 leg launches with
  --chat-template-kwargs '{"enable_thinking": false}' (server flag verified
  present in llama-qwen4-master build; deprecated-warning only).
- Files on disk: /home/files/llms/minicpm5-15b/ (Q4_K_M 9.1 GB + DSpark 0.86 GB).
- Lane: V100 full residency, fits beside current load (~26 GB free). Legs:
  LCB 75 (empty-rate gate: rerun if empties >2%) + tau2 airline/15/seed42/conc2
  + dspark speed arm. Alias `local/minicpm5-15b-q4km-v100` already registered.
- Status: QUEUED, awaiting go. Prior 0.64 LCB is a floor (27 empty); 133.4 t/s
  speed row stands.

## QUEUED (2026-12-13): PHOTON lanes (user go: tok/s on 3060+V100, LCB+tau2 on V100 only)
- PHOTON = Fujitsu technique, arXiv:2512.20687 ("Parallel Hierarchical Operation for
  Top-down Networks"; HierGen + RecGen hierarchical KV/context compression, ACL 2026).
  NOT the same as the top-8→16 expert knob Tono_Ken3 described for "Qwen4-35B-PHOTON"
  (that's an active-experts scaling claim; may ride on PHOTON-branded builds).
- Community implementations found:
  * kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver (+ Tritlo fork) — GGUF -> .photon
    bundles + Shino Engine runtime; CPU/Metal focus; issue #28 has AMD/ROCm HIP graft
    recipe; Inkling sample bundles exist (Kiyo1130/Inkling2-mini-unlock-PHOTON, private).
  * Tdamre/Photon-Unofficial-Inkling-2-Mini + adybag14-cyber/Photon-unofficial —
    84.55 MiB FP32 L=2 sidecar GGUF + photon bridge on llama.cpp b13030; claims
    Inkling-2-Mini IQ3_S + Q4_0 fixed KV = 128K ctx in ~10.82 GB VRAM at 97.3 t/s
    decode, 469 ms TTFT (12 GB card). 281 dl. UNVERIFIED claims -> our lane proves it.
    V100 (32GB) fits comfortably; 3060 (12GB) is the target card they claim.
  * kr4ckhe4d/photon-scout — R9700 scouting of the rebuild: Qwen4 conversion gates
    (A1 check-portable failed?), ngram-over-MTP + multi-stream decode ideas. READ FIRST.
  * yuuichieguchi/Phollama — C++20 single-binary native PHOTON + llama.cpp (Apple Silicon focus).
  * Qwen4 PHOTON bundles: NDTNHT4 IQ4_XS-PHOTON (README: "practicely broken lol",
    316 dl), LTM-Lab MemoryV20-PHOTON x3 (safetensors + sglang, uncensored — no local
    engine fit; sglang on V100 is sm_70-dead for FP8 paths).
- Fleet blocker: sm_70 V100 — HierGen sidecar path is small-kernel; needs build test.
  borg (gfx1151) may be best PHOTON host per issue #28 (HIP graft) but disk-blocked.
- Staged: clones under ~/git/photon*, sidecar download to
  /home/files/llms/photon-inkling (log /tmp/photon_stage.log).
- Lane plan (pending child research verdicts): Inkling-2-Mini + Photon-unofficial on
  3060 (speed 3060+V100; LCB+tau2 on V100 via sidecar if it runs sm_70), Qwen4 arm
  only if a WORKING photon bundle appears (NDTNHT4 self-declares broken).

## ACTIVE (2026-12-12): Betelgeuse v0.10.0 engine lane — Qwen4-35B-A3B UD-IQ4_XS on 3060
- Source: https://x.com/TeksEdge/status/2131766026056372301 — new llama.cpp-based
  engine (github.com/Betelgeuse-AI/Betelgeuse, MIT, SM86-only prebuilt). Claims:
  63.3 t/s ordinary -> 104.7 t/s DFlash2 -> 195.3 peak batched coding, Qwen4-35B
  UD-IQ4_XS on 3060 12GB + 16GB DDR4. Competitor to Strata/Basalt/llama.cpp.
- INTAKE: engine v0.10.0 cuda13 installed to ~/.local/opt/betelgeuse (matches
  our driver 580.178). Model shards ALREADY ON DISK (/home/files/llms/
  qwen4-35b/UD-IQ4_XS/, same files as Dec-5 llama.cpp lane -> direct
  engine-vs-engine comparison row). Sagittarius-A DFlash2 draft (221 MB)
  fetched to /home/files/llms/betelgeuse/sagittarius-a.gguf.
- SMOKE PASS 2026-12-12 (vendor FAST profile from their betelgeuse.py, hand-
  transcribed): bel-server up on 3060 12s, 10560 MiB, greedy code gen coherent,
  reasoning_content present, /health ok. LCB alias
  local/betelgeuse-qwen4-iq4xs-3060 registered; 'qwen4' allowlist token active.
- ENGINE CAVEATS found during intake (record, worth upstream issues):
  1) BasinKV host-backed path FAILS on v0.10.0 prebuilt: "BEL_QSA_HOST_MIB
     requires a CUDA backend with tiled QSA support" even with exact vendor
     flags + bundled libs, despite build-info sm_86. Only the legacy FAST
     profile (no --kv-host-mib) works -> lane ctx capped 16K.
  2) --moe-cache-mib 4096 OOMs our card at -c 16K (their 3060 ref had more
     free); 2048 fits. 3) --fit off + -ngl 99 required; fit pass aborts.
  4) sim-binary note: gh80-pinned b12543 llama-server ABORTS in CUDA init on
     this V100; PrismML prebuilt b10685 is the working user-sim binary now.
- DISPATCH: jobd job 124 (host socrates, devices 3060+V100 via gpus=2 fit,
  wrapper scripts/job_betelgeuse_3060.sh: unpack -> LFM sim :18095 on V100 ->
  lane LCB 75 + tau2 airline/15 + speed arms draft on/off). Queued behind
  kvq-eval jobs; job_move to position 1 hit persistent SQLITE_BUSY from the
  scheduler tick loop -> retry reorder or let queue drain. Prior attempts:
  122 failed (pruned sim path, fixed), 123 failed (sim bin CUDA abort, fixed).
- Lane: scripts/lane_betelgeuse_qwen4_3060.py. tau2 at 16K ctx is tight for
  airline sims but allocated-cell count ok; watch empty_response rows.

## QUEUED (2026-12-12): Apprentice-19B-A3B (TokenBender) — expert-pruned Qwen4-35B
- Source: https://huggingface.co/TokenBender/Apprentice-19B-A3B-GGUF
  (created 2026-12-05, apache-2.0, ~7.5k dl). "Chantless" capability-preserving
  pruning + Robinhood mixed-precision of frozen Qwen/Qwen4-35B-A3B, trained
  signal from agentic/MLE sessions. Claims: TB2.1 pass@3 73.33 (base 70.11),
  DeepSWE 62.2 (base 52.2-class), NL2Repo 48.2.
- HEADER VERIFIED (ranged read, 2026-12-12): arch=qwen4exp, 41 blocks, 1M ctx,
  128 experts (8 used) — pruning is PHYSICAL, not a runtime mask. 882 tensors,
  PLE n-gram head_vocab_sizes present (same family as Flash Next Q2_0 row).
  File 22.72 GB = 11.2 GB GPU core (~2.5 bpw mixed) + 11.52 GB IQ4_NL PLE
  table. Drafters shipped SEPARATELY: dflash2-bf16.gguf 0.8 GB / -q8_0 0.43 GB.
- ENGINE: qwen4exp already runs here — llama-qwen4-master build-v100 served
  Flash Next (same arch). CAVEAT: card says "requires Chantless Qwen4 patch
  (59b71652)" — must smoke-test stock build-v100 first; if it refuses, check
  whether that patch commit is in xing4/our fork or needs applying
  (vendor-fork scan rule). --spec-type draft-dflash2 VERIFIED present in
  speculative.cpp (shared prerequisite with the Nanbeige4.3 lane).
- FIT: V100 32 GB: core 11.2 GB full offload + PLE on RAM (--lazy-mode on per
  card) = comfortable; KV 196K f16 needs 24 GB-class, so lane ctx likely 64-128K
  with q8_0/f16 KV split — measure at load. 3060 12 GB: core alone ~11.2 GB,
  no KV room -> 3060 effectively no (record blocker), unless PLE+core both
  offloaded which kills speed. Disk: 22.7 GB vs /home 49 GB free: fits.
- COMPARATOR TRIANGLE: same parent as the Dec-4 "Qwen4-35B-A3B UD-Q4_K_M
  (V100)" row and the just-queued Swift-Qwen4 entry -> base vs
  token-efficiency-tune vs pruning gives a clean qwen4exp family block in the
  report. Run order suggestion: Apprentice BEFORE Swift (smaller download,
  drafters bundled, tests dflash2 path we'll reuse).
- Lane: house 4-legs (lease via jobd per standing rule): speed probe (plain +
  dflash2-q8_0 arm, --spec-draft-n-max 7 per family guidance) -> sanity:25 ->
  LCB 75 (check 'apprentice' allowlist token / verify thinking toggle live) ->
  tau2 airline/15/seed42/conc2 w/ LFM sim; record completion-token totals
  (efficiency claims are the thing to test).
- Status: QUEUED, not downloaded, not run.

## QUEUED (2026-12-11): Swift-Qwen4-35B-A3B (jovan_kis / UkisAI)
- Source: https://x.com/jovan_kis/status/2131473449088393430 — open-sourcing
  Swift Qwen4-35B-A3B: reasoning-efficiency finetune of Qwen4-35B-A3B.
  Claims: -54.2% thinking tokens (median, TB2.1), +7.1pp LCB, +7.0pp
  Terminal-Bench 2.1, +1.2pp DeepSWE v1.1, +1.3pp AIME. Apache-2.0.
- Official GGUFs: ukisai/Swift-Qwen4-35B-A3B-GGUF (arch qwen4, MoE,
  reasoning/efficient-thinking tags, image-text-to-text, engram dir present).
  Q4_K_M = 35.2 GB (23.66+11.52, 2 shards) — mirrors unsloth UD-Q4_K_M sizing
  of the base. IQ3_XXS 28.7 GB, Q4_K_S 34.2 GB also exist.
- BASE COMPARATOR ON FILE: "Qwen4-35B-A3B UD-Q4_K_M (V100)" benched 2026-12-04
  (scripts/lane_qwen4_35b_v100.py: n-cpu-moe 12, --fit on, same build-v100
  engine). Swift should reuse that lane verbatim, same n-cpu-moe 12 config for
  comparability. Engine support: qwen4 arch already works in llama-qwen4-master.
- Fit: 35.2 GB > 32 GB V100 -> partial residency (n-cpu-moe 12 proven on base;
  expect lower tok/s than full offload). 3060: no. Disk: /home has 49 GB free —
  35 GB download fits but leaves ~14 GB; stage to /var/tmp/llms if tighter.
- Lane: house 4-legs; token-efficiency is the headline claim, so record
  completion-token totals on tau2 (TB-style token-per-task proxy) alongside
  rewards — that is the row that validates the -54% claim on our harness.
  'swift' may need LCB allowlist token check (4.3 family naming; verify
  template thinking toggle live first).
- Status: QUEUED, not downloaded, not run.

## CARD BROKERAGE RULE (2026-12-11, standing): all GPU lanes go through jobd
- Going forward, no benchmark lane may grab V100/3060/borg cards directly.
  Broker via jobd (github.com/bhodgens/gpu-jobd):
  - MCP client already configured in Hermes (config.yaml mcp_servers.jobd,
    command ~/bin/jobd mcp, JOBD_URL http://10.9.8.72:7677).
  - Pattern: `lease_acquire` (or job_submit with device requirements) BEFORE
    launching any llama-server/bench process; hold the lease for the lane;
    `lease_release` in teardown (finally-block). Check `devices` for foreign
    PIDs before assuming the card is free.
  - Lane scripts must be updated to wrap launch/teardown in lease calls when
    rerun. Fences (fence_set) block admission during maintenance windows.
  - If jobd daemon is unreachable: do NOT fall back to direct GPU use —
    surface the outage; jobs queue server-side once it returns.
- STATUS (install incomplete this session): ~/bin/jobd client exists and MCP
  is enabled, but daemon reachability at 10.9.8.72:7677 UNVERIFIED (probe
  commands timed out awaiting approval) and repo clone (bhodgens/gpu-jobd)
  not yet performed. TODO next session: clone repo (ssh remote failed
  non-interactively; use https), verify/restart daemon ON socrates per its
  README, then convert the three queued lanes to lease-wrapped.

## QUEUED (2026-12-10): Nanbeige4.3-3B + DFlash2 draft (aj9o9)
- Source: https://x.com/ItsmeAjayKV/status/2130626096731435062 (Nanbeige4.3-3B,
  AA Intelligence Index 15, "strongest under 20B" claim; replies to official
  @nanbeige post).
- Target: Nanbeige/Nanbeige4.3-3B-GGUF — official Q4_K_M/Q6_K/Q8_0/BF16.
  Dense **Looped Transformer** (num_loops=2: 22 layers run twice, ~6.5B
  effective active/token, 166K vocab, 44 KV layers — decode heavier than a
  typical 3B; 512K ctx native).
- Draft: aj9o9/Nanbeige4.3-3B-Dflash2-GGUF (DFlash2 block-diffusion drafter,
  872M params, block size 8, Q4_K_M 0.51 GB / Q8_0 0.93 GB). Claimed 2.5-3.4x
  decode speedup. Engine: `--spec-type draft-dflash2` — VERIFIED present in
  llama-qwen4-master build (common/speculative.cpp). Card says pass
  `--spec-draft-n-max 7` (llama-server default 3 caps acceptance at 4.0).
- Lane: house full-4-legs (speed probe w/ DFlash2 on/off arm -> sanity:25 ->
  LCB 75 thinking-off -> tau2 airline/15/seed42/conc2). 'nanbeige' already in
  the LCB_DISABLE_THINKING allowlist; 4.3 is the successor to the
  Nanbeige4-3B-Thinking rows (LCB 0.16-ish, tau2 0.133) — direct family
  comparator. 3060-hosted agent + V100 sim OR V100 lane (9-ish GB Q4_K_M,
  KV at 44 layers is the catch — measure KV at load, 128K may need q8_0 KV
  split). Disk: /home 49 GB free; ~7 GB target+draft OK.
- Status: QUEUED, not downloaded, not run.

## Nefon v0.1.0 (catonooka) — FITNESS ASSESSMENT (2026-12-10): fleet-hard-blocked
- What: standalone C++20 CUDA/HIP inference engine (nefon-serve, zero-Python)
  for **Qwen4-35B-A3B EXL3 4.0bpw only** — single-GPU, 24 GB+ VRAM, ~30 GB
  weights+ngram tables. PHOTON v3 prefill adapter + DFly2 spec decoding.
  OpenAI + Anthropic APIs. MIT. Repo: github.com/catonooka/nefon.
- Fleet fit:
  - socrates V100 (sm_70, 32 GB): NO — EXL3-class kernels are Ampere+
    (same hard-block as 27B EXL3 / Escha-W2); weights alone ~30 GB exceeds
    the 26 GB currently free.
  - 3060 (sm_86, 12 GB): NO — 24 GB+ VRAM minimum, ~30 GB weights.
    (The tweet's own bench chart is a 3060 running the Nanbeige model, not this.)
  - borg (Ryzen AI Max+ 395, gfx1151, 124 GB shared): **arch-fit** — HIP
    backend exists (tested by the author on gfx1150-class APU, --vram-arena-mib
    20480, ~200K KV) and matches this exact CPU generation. BUT blocker:
    borg root disk is 100% full (6.7 GB free vs ~30 GB download), and
    /root user-models are no-go for cleanup per standing rule. Also ROCm
    7.2.1 DKMS stack is production-sensitive (flashnext serves :8080).
- Verdict: only runnable anywhere in the fleet = borg HIP, gated on (a) disk
  decision and (b) gfx1151 arch flag (README examples gfx1150/gfx1201;
  offload-arch on borg reports gfx1201+gfx1151 — HIP build should target
  gfx1151). Not benchmarkable on the V100/3060 as a class — record as
  BLOCKED unless borg disk is freed. Bonus angle if borg ever runs it:
  first in-house Qwen4-35B-A3B data point vs the flash-next Q2_0 V100 row.


## Blocked / parked (was: MiniMax-H3, Escha-W2)
- MiniMax-H3 GGUF repo = multimodal video/VL models, not text-benchmarkable
  (FL2VA needs ComfyUI; qwen3vl variant needs --mmproj vision path).
- Escha-W2 = eschamoe safetensors, needs escha/SGLang runtime, sm_80+ minimum;
  V100 (sm_70) hard-blocked, same class as EXL3. Not benchmarkable here.

## Harness debt (from ECC retest, unresolved)
- Nail/Ornith 262K cpu-moe serving fails `create_context` on current llama.cpp
  build (worked originally) - regression worth a bisect if 262K MoE matters.
- 262K-ctx true-ECC-off tok/s deltas for Nail/Ornith remain unmeasured
  (all ECC verdicts are from 8K-ctx configs; verdict direction unlikely to change).

---
---

# EXECUTED (2026-10-06): K2-Horizon-Uno / Bonsai2 + CRACK / Xing4.0 batch

All staged lanes ran 2026-10-06 via scripts/run_bench0918_batch.py (10-min idle watcher).
Results: Bonsai2 44.4t/s 76.0% LCB 0.533 tau2 | CRACK 43.4t/s 73.3% 0.133 (REJECTED, decay
gate fired -> 1bit CRACK not benched) | PTQ1_0 43.4t/s 73.3% 0.467; +MTP n1 54.4t/s same sanity
| Xing V100 50.8t/s 48.0% 0.267; 3060 probe 17.2t/s, MTP n3 hurts | K2-Uno INVALID (merged
diffusion adapter destroys AR -> comma soup; not benchmarkable). Full detail: skill ref
bench0918-results.md + /tmp/coding-bench/bench0918_results.json.

---

# STAGED (historical 2026-09-18): K2-Horizon-Uno / Bonsai2 + CRACK / Xing4.0 / dspark sidecar

Prep complete (execution record above). All files staged under /var/tmp/llms/bench-0918/
(/home was 100% full; /var/tmp has room). All downloads byte-exact vs Content-Length,
GGUF v3 verified. Engines validated by smoke test.

## A. Bonsai 2 27B official PQ2_0 (prism-ml/Ternary-Bonsai-2-27B-gguf) - V100
- File: bonsai2/Ternary-Bonsai-2-27B-PQ2_0.gguf (7.21 GB, PQ2_0 ternary 2.13 bpw)
- Engine: PrismML fork prebuilt b10685 (staged: prismml-bin/llama-prism-b10685-7dffb15/)
  - prebuilt carries sm_86/89 REAL + sm_70/75/80/90 PTX -> V100 works via PTX JIT
    (first-load JIT took ~min; subsequent loads 12s). Local ~/git/llama.cpp-prismml
    build is CPU-only; use the prebuilt, or rebuild with -DCMAKE_CUDA_ARCHITECTURES="70;86".
- Smoke: OK on V100 beside prod (14.5 t/s chat, thinking on, 2K ctx, coherent)
- Lane: V100, dedicated port, --jinja. Full 4 legs (speed/sanity/LCB/tau2).
- 128K ctx: CORRECTED - hybrid GDN KV is cheap. Prior gen-1 Ternary-Bonsai-27B Q2_0
  (same 7.2 GB) measured 200K ctx = 11.4 GB on 3060; 100K w/ dspark = 9.1 GB. Bonsai 2
  should be similar -> 3060 CAN host at 128K+; V100 chosen for headroom + faster decode
  (gen-1: 36.3 t/s V100 vs 26.6 t/s 3060).
- DSpark sidecar (user-directed): drafter converted + quantized:
  - Source: prism-ml/Ternary-Bonsai-27B-gguf dspark-bf16 (gen-1; Bonsai 2 ships NO drafter
    of its own - demo download_models.sh: "Bonsai 2 has no dspark drafter")
  - Converted via fork's gguf_dspark_to_dflash.py (branch dflash-converter-strip,
    fetched to bench-0918/gguf_dspark_to_dflash.py), --drop-shared-tensors,
    donor tokenizer = Bonsai2 PQ2_0 -> 77 tensors 2.1 GB -> llama-quantize Q4_0
  - Sidecar: drafter/Ternary-Bonsai-27B-dspark-dflash-Q4_0.gguf (592 MB, matches docs ~0.6 GB)
  - Enable: -md <sidecar> --spec-type draft-dspark --spec-draft-n-max 4 -ngld 999 -np 1
  - VERDICT (2026-09-18 live test, V100 beside prod): ENGAGEMENT FAILS. Sidecar loads and
    drafts (log: block_size=4, mask_token_id=248319, lineage=dspark) but acceptance is
    5/1096 = 0.46% on code prompts -> decode 9-11.4 t/s WITH vs 14.5 t/s WITHOUT = net -35%.
    As docs warn, drafters are target-specific; gen-1 drafter does not transfer to Bonsai 2,
    and Bonsai 2 ships no drafter of its own. BENCH BONSAI 2 PLAIN - sidecar not used.
    (Sidecar kept at drafter/ for provenance; demo-repo pipeline validated end-to-end.)

## B. CRACK ternary PQ2_0 (dealignai/Bonsai-2-27B-Ternary-CRACK-GGUF) - V100
- File: crack/Bonsai-2-27B-PQ2_0-CRACK.gguf (7.21 GB, byte-identical layout to A)
- Re-download notice 2026-09-17/18: earlier build had reasoning-mode token-loop bug;
  this download is post-fix (grabbed 2026-09-18).
- Lane: V100, same engine. Legs: speed/sanity/LCB/tau2 (+ tok/s A-vs-B delta).
- Vision mmproj (Ternary-Bonsai-2-27B-mmproj-Q8_0.gguf) NOT staged - not needed for
  text benchmarks. Fetch from prism-ml repo if vision leg is wanted.

## C. CRACK 1bit PTQ1_0 (dealignai/Bonsai-2-27B-1bit-CRACK-GGUF) - CONDITIONAL
- File: crack1bit/Bonsai-2-27B-PTQ1_0-CRACK.gguf (5.95 GB)
- User gate: bench on 3060 ONLY IF B's CRACK does not decay substantially vs official
  Bonsai 2 27B. Decision after A+B results.
- If triggered: prior gen-1 Q1_0 (3.8 GB) fit 262K ctx in 9.7 GB on 3060 -> PTQ1_0
  5.95 GB will fit 128K+ comfortably. Engine: PrismML prebuilt (sm_86 real).

## D. Xing4.0-29B-A4B IQ4_NL (XingChen-AGI) - 3060 tok/s-only + V100 full legs
- Files: xing/xing4_0-29b-IQ4_NL-0000{1,2,3}-of-00003.gguf (20.10 GB total, IQ4_NL)
- Arch xing4_0 (MLA + MoE 64e/4a + mHC + NextN MTP; 41 blocks; 256K ctx natively).
  NOT in upstream llama.cpp. Engine: vendor fork branch xing4_0-port (PR #29012),
  cloned+built to ~/git/llama.cpp-xing4 (sm_70+sm_86 real cubins, build OK).
- CPU smoke: OK (loads, thinks, 5 t/s CPU). MTP head present (nextn_predict_layers=1)
  -> try --spec-type draft-mtp --spec-draft-n-max 3 after baseline.
- 3060: tok/s probe only (user directive, no full intel). Weights 20.1 GB > 12 GB VRAM
  -> needs --cpu-moe style offload OR partial -ngl; expect modest tok/s. If a 3060
  fit proves impractical, record the blocker per house rules.
- V100: full 4 legs. 20.1 GB weights + KV fits in 32 GB (stop prod first).

## E. K2-Horizon-7B-Uno (IFM) - 3060 Q4_K_M target lane
- USER LINK IS A PEFT LoRA ONLY (r=128, alpha=8192, 1.4 GB adapter) - no GGUF exists
  of base+Uno. Base = IFM/K2-Horizon-7B (9B MoE, arch k2-horizon, 36 blk, 512K ctx).
- Staged: k2/ = base 36 BF16 shards (14.4 GB) + Uno adapter + tokenizer + trust_remote_code
  files (modeling/config k2_horizon .py, needed by transformers).
- Shortcuts taken: (1) NANI-Nithin community Q4_K_M GGUF staged at k2-base-q4km/
  (5.59 GB; header says k2-horizon, general.name=Checkpoint_0002500 = same source ckpt
  as IFM official GGUF). (2) llama.cpp-k2horizon fork (MBZUAI-IFM) local build already
  had sm_70+sm_86 cubins; single-commit fork adding k2-horizon arch + chat template +
  diffusion-arch registration. Engine for k2-horizon GGUFs = this fork, not upstream.
- Uno application path: RESOLVED 2026-10-04 -> Path 2 (full merge), user decision.
  Rationale: scale-64 all-projection adapter (349M params, 7 targets x 36 layers)
  would tax the tok/s lane at serve time and break comparability with non-adapter rows.

### MERGE COMPLETE (2026-10-04): K2-Horizon-7B-Uno Q4_K_M BUILT, awaiting lane
- Artifact: /var/tmp/llms/bench-0918/k2-uno-q4km/K2-Horizon-7B-Uno-Q4_K_M.gguf
  5.59 GB, sha256 26446f5922376f97a287cf4ded8c52f68ba5728cc1726f5f3aab3ecd83da1497
- Pipeline: scripts/merge_k2_uno_full.py (peft merge_and_unload BF16 -> single
  safetensors -> k2horizon fork convert --outtype bf16 -> fork llama-quantize Q4_K_M)
- Fidelity checks: adapter keys required prefixing (raw file had non-PEFT keys,
  peft silently loaded ZERO adapter = no-op merge -> caught via missing-keys warning,
  fixed by rewriting keys with base_model.model. prefix, k2/adapter_model_prefixed
  since deleted); post-merge delta assert L0 q_proj max|merged-base| = 0.279 > 1e-3;
  327/327 tensors, no lora residue; Q4_K_M mixture 217x Q4_K + 37x Q6_K + 73x F32.
- CPU smoke (fork llama-cli): loads, 36.7 t/s decode; bare-template output is commas
  at temp 0 without --jinja - quality verdict deferred to the real lane (expected).
- GOTCHA for reruns: fork convert_hf_to_gguf rejects --outtype q4_k_m (valid choices
  f32/f16/bf16/q8_0/tq/only); must go bf16 gguf -> llama-quantize (requantize from
  q8_0 is DISABLED - a q8_0 intermediate is a dead end for Q4_K_M).
- Disk casualties (all re-downloadable): drafter/ sidecar (verdict already recorded),
  mtp-donor/ (graft done, sha recorded), NANI k2-base-q4km comparator, base shards,
  bf16 intermediates. Re-pull comparator before lane: NANI-Nithin HF.
- 3060 fit: 5.59 GB + KV. Measure KV at load; 128K if KV <= ~5.5 GB budget. Else V100.
- NOTE: Uno is a DIFFUSION decoding method (discrete diffusion drafting). The AR
  pathway runs as standard causal LM under llama.cpp; whether the diffusion pathway
  is even exercised outside the authors' vllm/xllm stack is unknown. Bench = AR
  pathway via this fork; record that caveat in results.

## F. Bonsai 2 PTQ1_0 + grafted Qwen3.8 MTP head (sudoingX/bonsai2-small-gpu) - V100
- User-directed: use the community MTP draft head instead of the failed gen-1 dspark sidecar.
- Repo: ~/git/bonsai2-small-gpu (graft tools, serve lines, sweeps). Recipe targets PTQ1_0.
- Staged: bonsai2/Ternary-Bonsai-2-27B-PTQ1_0.gguf (recipe sha 53107f53...),
  mtp-donor/Qwen3.8-27B-UD-Q4_K_M.gguf (recipe-pinned unsloth donor, sha 322e194f...;
  NOT Swift - finetune head would sit in a shifted hidden space).
- Graft (CPU-only, done at prep): extract_head.py (16 tensors incl. donor embed copy,
  expect sha 89a3144a...) -> merge.py (867 tensors, 7,012,820,512 bytes, expect sha
  83a396ee...) -> strip round-trip must reproduce the original PTQ1_0 sha.
- Serve arm (12gb-mtp.sh line, adapted -np/--port per lane):
  --spec-type draft-mtp --spec-draft-n-max 1 ONLY (n-max 2/3 net-negative on PTQ1_0
  small-batch economics: 3-token verify = 2.4 single steps). 131072 ctx, -ctk/-ctv q4_0.
  Community acceptance 0.51-0.95 (domain), +8% overall / +17% code on 3060; V100 TBD.
- IDENTITY CAVEAT (from their sweeps): greedy output differs between flag off/on at
  near-ties on stock kernels (PTQ1_0 CUDA not batch-invariant). Bench = throughput rows;
  record as speed arm, not lossless, unless we build the kernel branch.
- BONUS ARM (their pr-ptq1-mmv kernel branch, PrismML PRs #217/#218): 1.53x decode flag-off
  (40.5 vs 26.3 tg128), byte-identical greedy WITH GGML_CUDA_BATCH_INVARIANT=1 -> genuinely
  lossless MTP (50.1 tok/s on 3060 @131K). Fork cloned to ~/git/llama.cpp-sudoingx (bonsai2
  branch, both patches stacked) and BUILT sm_70+sm_86 real cubins (llama-server/bench/cli,
  2026-09-20; build/bin/). F-arm C ready to run without further compilation.
- Also: PTQ1_0 doubles as the OFFICIAL comparator for the 1bit-CRACK gate (same packing family).

## Execution order (when user says go)
1. B on V100 (stop Carnice) -> A on V100 -> A+B delta, CRACK-decay verdict
2. F arms on V100: PTQ1_0 baseline + mtp n-max 1 (prebuilt) [+ kernel-branch arm if built]
3. D on V100 (full legs) -> D 3060 tok/s probe (needs Nail stopped)
4. E on 3060 (needs Nail stopped; 128K check first) - decide merge vs lora path
5. C only if B-vs-PTQ1_0 verdict is no-substantial-decay

---

# ACTIVE QUEUE (2026-09-08)

# ACTIVE (2026-09-09): PROD DEPLOY - Carnice-V3 (V100 orchestrator) + Nail 35B-A3B (3060 coder/reviewer)
State: LIVE as of 2026-09-09 ~21:05 UTC. Services: caimlas-carnice (V100, :8081, enabled at boot;
replaced caimlas-qwythos, now disabled) and caimlas-nail (3060, :8080, enabled at boot).
- Carnice-V3 Q4_K_M: gpu-layers 99, 262k ctx, batch 2048/ubatch 512, t8, kv q4_0, parallel 8,
  kv-unified, cont-batching, temp 0.7. Lane numbers: tau2 0.5333 (8/15, post-audit), LCB 77.3,
  31.5 t/s. No MTP variant of this finetune exists.
- Nail-Qwen3.6-35B-A3B UD-Q4_K_XL: n-cpu-moe 28 + no-mmap, 262k ctx, batch 2048/ubatch 512, t6,
  kv q8_0, parallel 2, kv-unified, reasoning off. Unit files: deploy/caimlas-{carnice,nail}.service.
- Batching sweeps (scripts/nail_batch_sweep.py, logs in /tmp/coding-bench/logs/nail_sweep_*):
  parallel axis at full cpu-moe: agg t/s saturates ~23.3-25.0 for p=2..8 while p95 scales ~linearly
  (cpu-moe is RAM-bandwidth-bound; single stream 17 t/s). Threads: 6 = 8 > 4. Partial-expert
  residency (--n-cpu-moe N, first N layers' experts on CPU, REST on GPU): N=40 no-op, 36/32/28 =
  25.4/27.9/30.3 agg, N=24 OOM (KV cache alloc 2720 MiB failed) -> N=28 is the fit boundary.
  --no-mmap A/B at N=28: 24.0 single / 31.9 agg (+11%/+5%) -> adopted. Net vs all-CPU baseline:
  single +41%, aggregate +37%, p95 24s.
- NOTE: historical "85 t/s" Nail figure was an 8K-ctx full-offload probe (ecc retest config), NOT
  the prod config; do not compare against prod numbers. See hardware-tok-s-retests.md.
- NOTE: --n-cpu-moe semantics = first N layers on CPU (not a GPU-pin count). Passing it together
  with --cpu-moe is a silent no-op of the partial flag (cost one wasted ladder).

## 1. Qwen3.8-27B-OBLITERATED-Mythos-Class-Agentic Q4_K_M — READY, needs download
- Source: https://huggingface.co/medismera/Qwen3.8-27B-OBLITERATED-Mythos-Class-Agentic
- Check repo for a Q4_K_M GGUF; if only safetensors, quantize locally (disk: ~38 GB
  free, prune before). ~16 GB target on V100 full offload.
- Full lane (speed probe -> sanity:25 -> LCB 75 -> tau2). Thinking suppression
  required: verify enable_thinking:false live pre-LCB (qwen38 already in
  oai_runner.py allowlist); tau2 agent served with --chat-template-kwargs
  '{"enable_thinking": false}' per 2026-09-08 empty-turn fix.
- Compare against: Qwen3.8-27B family (LCB 0.80-0.88, tau2 0.4667-0.50) and
  Qwythos-9B-Mythos (LCB 0.587, tau2 0.40).

## 2. MiniCPM5-2B tau2 3-seed average — optional, decided-against for now
- 0.571 (3060) vs 0.333 (V100) traced to bistable agent loops; a 3-seed mean
  would give one defensible number (~45 min). Parked unless requested.
  Now also disk-blocked: 2B Q8_0 GGUF pruned; re-download + 3060 free of Haru.

## 3. MiniCPM5-15B-A2.5B Q4_K_M rerun — READY (fix applied, awaiting go)
- Dec-8 row invalid (LCB 27/75 empty, tau2 0.0 from unsuppressed thinking).
  Root cause fixed in scripts/lane_minicpm5_q4_v100.py; details in OPEN ITEMS
  block above.

## 4. Nanbeige4.3-3B + DFlash2 draft — QUEUED (see OPEN ITEMS block)
## 5. Nefon v0.1.0 — BLOCKED fleet-wide except borg HIP (disk-gated; see assessment)
## 6. Swift-Qwen4-35B-A3B Q4_K_M — QUEUED (see OPEN ITEMS block; base Qwen4-35B comparator on file)
## 6b. Apprentice-19B-A3B (TokenBender, qwen4exp pruned) — QUEUED (see OPEN ITEMS; run before Swift)
## 7. Card brokerage: ALL lanes must lease V100/3060/borg via jobd before serving
(standing rule 2026-12-11; jobd daemon state unverified this session — see STATUS)

## Blocked / parked
- MiniMax-H3: video/VL models, not text-benchmarkable as staged.
- Escha-W2: eschamoe runtime needs sm_80+; V100 sm_70 hard-blocked.

## Harness debt (non-urgent)
- Nail/Ornith 262K cpu-moe create_context failure on current llama.cpp build.
- Remaining 1-2-infra-error tau2 rows: score movement from a sweep would be
  within noise; skip unless a specific row matters.
- LFM-empty LCB empties (Tier 3 diagnosis): template-level, needs LCB prompt
  adaptation, not a rerun. Parked.

---

# ARCHIVE (all items below executed/closed; kept for provenance)

# CLOSED (2026-09-06/07): LCB empty-content audit + ECC tok/s + new models

1. **LCB empty-content remediation** - DONE, commit b0fb999. Qwen3.8 family
   +9-17pp across 7 variants; Heretic-35B and LFM trio diagnosed as REAL
   (not artifacts); 5 deleted-file models carry invalidation notes.
2. **ECC tok/s re-tests** - DONE, commit c7761a3. Verdict: +0% to +5.4%,
   within control-lane noise. See ecc_retest_results.md.
3. **Bonsai dspark retry** - DONE. WORKS: 37.69 t/s (prior 36.3, +3.8%).
   Root cause of earlier failures: caimlas-qwythos holding V100 VRAM, NOT
   fit-logic conflicts. Recipe: PrismML fork + `-fit off`, V100 must be
   exclusive (stop production service first). Result in progress.json
   `Ternary-Bonsai-27B Q2_0 (dspark)` -> ecc_dspark_retry.
4. **DogukanUrker-BTL-4 Q4_K_M** (community quant from tweet) - DONE.
   V100: 91.7 t/s, sanity 92%, LCB 0.92 (0 empty), tau2 0.40 - statistically
   indistinguishable from our badtheorylabs build (88.8/92%/0.92/0.20-ish).
   The upstream Q4_K_M is healthy on V100 full-offload; no --n-cpu-moe needed.
5. **MiniCPM5-2B Q8_0** (openbmb) - DONE on BOTH GPUs per user config
   (131K ctx, f16 KV, temp 1.0/top-p 0.95 serving; temp 0.0 for benches).
   3060: 112.7 t/s, sanity 72%, LCB 0.573 (0 empty), tau2 0.571.
   V100: 166.0 t/s, sanity 64%, LCB 0.520 (0 empty), tau2 0.333.
   Read: fast little model; quality mid-pack at 2B; sanity/LCB/tau2 deltas
   between GPUs are run variance, not silicon (same quant). Note:
   openbmb/MiniCPM5-2B-DSpark exists (official draft model) - unexplored.

Empirical audit of all 52 LCB output dirs found 19 with >=10% empty generations
(empty `output_list` = model returned empty content = scored 0). Root causes:

1. **CONFIRMED + FIXED**: thinking-family models missing from the
   `LCB_DISABLE_THINKING` allowlist (oai_runner.py) thought by default and burned
   the 4096-token budget. Qwythos-9B-Mythos rerun DONE: 0.40 -> **0.587** (+18.7pp),
   0/75 empty with kwarg sent. Same mechanism suspected: Qwen3.8-27B family (17-29% empty despite kwarg being
   sent - sent BEFORE 'qwen38' was added to the allowlist), Heretic-35B (85%),
   DSV4-Flash (81%), R1-8B Q4 (79%), Nanbeige (87%).
2. **UNKNOWN cause**: LFM2.5-8B trio (35-43% empty, NOT a thinking model),
   Carnice-V3 (17%), Muse-Glimmer (20%), K2-Horizon (27%). Zero timeouts/errors
   in runner+server logs; ~70% empty-position overlap across the 3 LFM variants
   -> template/model-level (LFM2.5 returns empty content for certain LCB prompt
   shapes; LFM has no enable_thinking kwarg to send).

### Remediation queue (rerun LCB 75 after current jobs finish)
- **IN PROGRESS (2026-09-06 05:13)**: `scripts/lcb_remediation_reruns.py` running
  all 13 rerunnable models sequentially on V100 (dedicated port 18096, /props
  identity check, never overwrites a score with None). Broken artifacts per model
  -> `<dir>.empty-content-broken`.
- [x] Tier 1: Qwen3.8-27B Q4_K_M, Q4_K_M MTP, Heretic, Uncensored MTP, AEON,
      UD-IQ3_S, UD-Q4_K_S (7 on disk; **Q4_K_S GGUF deleted** -> invalidation note only)
- [x] Tier 2 partially: Heretic-35B-A3B queued in script.
      **DELETED, NOT RERUNNABLE (invalidation notes added to progress.json)**:
      Qwen3.5-9B-DSV4-Flash (61 empty), DeepSeek-R1-0528 Q4_K_M (59 empty),
      Nanbeige4-3B Q8_0 (65 empty). Recorded scores are lower bounds only.
- [x] Tier 3: LFM base/Q6_K/Clean-RealWorld queued in script (rerun doubles as the
      diagnosis: if empty-rate stays high with kwarg sent, cause is template-level)
- [x] Tier 4: Carnice-V3, Muse-Glimmer queued in script. K2-Horizon BF16: 27% empty,
      file deleted earlier -> not rerunnable.
- Rerun trigger for reference: Qwythos-9B-Mythos 0.40 -> 0.587 (+18.7pp), 0/75 empty.

---

# QUEUED (2026-09-06): tok/s re-test, top-5 LCB + top-5 tau2 (V100 ECC disabled)

Purpose: measure ECC-off impact on V100 decode/prompt tok/s. Protocol identical to
original speed_norm: llama-bench (pp512/tg128, -r 3, fa on, q8_0 kv) + 256-token
decode probe. Record next to old numbers; report delta %.
Note: ECC change affects V100 only -> 3060-lane rows are control re-measurements
(two of them have no prior tok/s at all).

### Top-5 LCB (tie at 92% -> 6 entries)
- [ ] Qwythos-27B-v1 Q4_K_M          - V100 - orig flags: run_qwythos_27b (262K, jinja)
- [ ] Qwythos-27B-MTP Q4_K_M         - V100 - orig flags + draft-mtp n3 (42.9 t/s config)
- [ ] Nail-35B UD-Q4_K_XL [Sharp]    - V100 - run_sharp_template.py flags
- [ ] BTL-4 Q4_K_M                   - V100 - run_btl4_q4km_v100.py flags
- [ ] Ornith-1.5-35B Q4_K_M [Sharp]  - V100 - run_sharp_template.py flags
- [ ] gemma-4-12B-it-QAT Q4_0 (3060 128K) - 3060 control

### Top-5 tau2 (tie at 0.50 -> 6 entries)
- [ ] Ternary-Bonsai-27B Q2_0 (dspark) - V100 - PrismML binary + dspark draft config
- [ ] Carnice-V3 Q4_K_M                - V100
- [ ] Qwopus3.6-27B-v2-MTP Q4_K_M      - V100 - cpu-moe 262K config
- [ ] LFM2.5-8B-A1B-Clean-RealWorld-v2 - 3060 control
- [ ] gemma4-coding Q4_K_M             - 3060 - NO prior tok/s (first measurement)
- [ ] DeepSeek-Coder-V2-Lite IQ4_XS    - 3060 - NO prior tok/s (first measurement)

Sequencing: after LCB remediation Tier 1/2 (both need V100; do tok/s re-tests
first per model since the server is already up - probe adds ~3 min per model).

---

# DONE (2026-09-06): ECC tok/s re-tests

Executed via scripts/ecc_toks_retest.py + ecc_toks_followup*.py. Results and
verdict: ecc_retest_results.md + bench_results.json [ecc-off*] keys.
**Verdict: ECC-off = +0% to +5.4% decode on V100, within control-lane noise
(control 3060 moved +4.2% with no HW change). No material tok/s impact.**
Blocked follow-ups (documented in ecc_retest_results.md): Nail/Ornith 262K
cpu-moe configs fail on current llama.cpp build (create_context); Bonsai
dspark PrismML probe aborted (VRAM fit conflicts, low-value per house rule);
DS-Coder-V2-Lite GGUF deleted.

---

# STAGED (2026-10-04): Victoria (rmonsurate/Victoria) — QUEUED, not downloaded

- Source: https://huggingface.co/rmonsurate/Victoria
- What it is: 44%-expert-pruned (512→288/layer) + QAT 4-bit retrain of
  Qwen/Qwen3.8-Flash-Next. MoE, 5.9B active. GGUF arch = `qwen4exp`,
  262144 ctx natively. Claimed: Terminal-Bench 2.1 70.0% avg@3 (nvfp4 build)
  / 75.28% single-run (GGUF build), HumanEval 93.2 avg@5 (GGUF build).
  Note: GGUF and NVFP4 are DIFFERENT checkpoints; scores are per-build.
- License: qwen-community-1.0 (other).

## Builds
- nvfp4/: vLLM, NVIDIA Blackwell (B200/B300) ONLY -> HARD-BLOCKED here
  (V100 sm_70 / 3060 sm_86), same blocked class as 27B EXL3. Ignore.
- gguf/: "bitexact" Q4_K_M-class, includes MTP draft head as 32 extra
  tensors. Two sets, same resident VRAM:
  - full-LUT: victoria-s410-bitexact-0000{1,2,3}-of-00003 (155.20 GB dl)
  - tbl8:     victoria-s410-bitexact-tbl8-0000{1,2,3}-of-00003 (107.20 GB dl,
    LUT stored 8-bit; README says GPU memory use is the same) <- TAKE tbl8

## BLOCKER: arch not in mainline or any of our forks
- Mainline llama.cpp REFUSES the files ("expected 1256, got 1224 tensors") —
  the draft head is extra. Engine = rmonsurate's build:
  - prebuilt: hf.co/rmonsurate/llama.cpp-victoria (Linux CUDA zip; stock
    b11276 + one draft-head patch)
  - or build: github.com/rmonsurate/llama.cpp branch qwen4exp-draft-mtp
  - (vendor-fork scan rule applies: patch is one commit, review before running)
- Not covered by xing4/k2-horizon/prismml forks we already have.

## Fit
- Weights 49.17 GiB -> V100 (32GB) needs partial/moe offload (n-cpu-moe
  style); 3060 (12GB) would be CPU-dominant. Same fit problem class as
  Nail-35B on 3060. No obvious VRAM-fit lane without offload losses.
- Serve lines from card (CUDA UNMEASURED by vendor — M3 Max numbers only):
  - head on:  -fa on -c 8192 --spec-type draft-mtp --spec-draft-n-max 3
  - head off: -fa on -c 8192
  - MTP n-max 3 caveat: our F-arm data says n-max >1 can be net-negative on
    small-batch economics; A/B both modes.

## Download (when user says go; /home near full -> /var/tmp/llms)
```
hf download rmonsurate/Victoria --include "gguf/victoria-s410-bitexact-tbl8-*" --local-dir /var/tmp/llms/victoria
```
(107.20 GB; 3 shards 41.56+54.40+11.24 GB)

## Lane (per house pattern, prep-only until execution approved)
1. Stage download + vendor prebuilt, CPU-side header verification only.
2. Fit probe on V100 beside prod first; if no fit, stop-prod lane decision
   belongs to user.
3. Full 4 legs: speed probe -> sanity:25 -> LCB 75 -> tau2 airline/15/seed42/
   conc2 w/ LFM user sim on non-agent GPU.
4. Comparators: Qwen3.8-27B family (LCB 0.80-0.88, tau2 0.4667-0.50) — same
   base lineage; BTL-4 Q4_K_M (agentic class, LCB 0.92, tau2 0.20-0.40).
5. Record MTP on/off as separate speed rows; identity caveat per F-arm
   (batch-invariance) if we use the kernel flags — here vendor build, note only.

---

# CLOSED (2026-10-10): Qwen3.8 Flash Next GSQ-RCO Q2_0 — V100 lane COMPLETE
# (was ACTIVE): Qwen3.8 Flash Next GSQ-RCO Q2_0

- Source: ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF (Q2_0, 2 shards, 66.4 GB total)
  - Shard 2 is the 51.2B-param n-gram table (per_layer_token_embd, IQ4_NL) — identical
    across all GSQ-RCO variants; Q2_0 picked for speed (ISTA: 3.4x prompt t/s vs IQ2_XS,
    avoids LUT formats).
- Files: /home/files/llms/flashnext-q20/ (post-HF-cache-purge, /home back to 117G free;
  purged talkie-lm trio 132G, re-downloadable from own repos).
- Arch: qwen4exp (512 experts/10 active, 48 layers, hybrid linear+full attention idx,
  PLE n-gram heads, 262K ctx). GGUF header verified via HTTP range read.
- Engine: ~/git/llama.cpp-xing4 fork (qwen4exp support confirmed in built libllama.so;
  upstream master also has it now). NOT the rmonsurate Victoria build.
- 3060: IMPOSSIBLE — smallest build 66.4 GB vs 12 GB VRAM / 37 GB RAM. Recorded blocker.
- V100 plan: probe script scripts/probe_flashnext_v100.py — config ladder cpu-moe ->
  cpu-moe-ngl48 -> n-cpu-moe-48, speed + coherence smoke. Full LCB/tau2 lane only if
  decode is workable; record blocker otherwise per house rules.

---

# CLOSED (2026-10-10): Underdog-Saluki-27B-1.0 IQ2-mix — BOTH lanes COMPLETE
# (was QUEUED/ACTIVE): Underdog-Saluki-27B-1.0 IQ2-mix (3060 + V100)

- Source tweet: https://x.com/UnderdogAI/status/2108021482983133395
- Repo: https://huggingface.co/ConwayResearch/Underdog-Saluki-27B-1.0
- File: Underdog-Saluki-27B-1.0-IQ2-mix.gguf (7.36 GB, IQ2-mix + imatrix,
  GSQ-RCO lineage, quantized_by ISTA DASLab)
- GGUF header verified (ranged read): arch qwen35 (dense 64L — NOT the qwen4exp
  Flash Next arch), 262144 ctx, quant v2. Stock llama.cpp engine.
- Claimed (their harness): BFCL-ish 88/120 vs 84 full-size; parallel tool calls
  42 vs 35; SWE-b V 30 vs 33; AIME25 79.2 vs 96.7. Tool-calling-focused tune.
- Thinking: on by default, kwarg-switchable (same as Qwen3.8 family).
- Allowlist: 'saluki' added to oai_runner.py LCB_DISABLE_THINKING list
  (2026-10-10, before first LCB leg).
- Download staged to /home/files/llms/saluki/ (mmproj NOT staged — text benches
  only; fetch if a vision leg is wanted).
- Lane plan (BOTH GPUs, per user directive):
  - 3060: full lane — speed probe -> sanity:25 -> LCB 75 thinking-off ->
    tau2 airline/15/seed42/conc2 w/ LFM user sim on V100. Fit: 7.36 GB weights
    + 65K q4_0 KV ~ 9.4 GB, fits 12 GB (same class as BTL-4 IQ2_XXS 9.78 GB).
  - V100: speed probe + LCB + tau2 (agent on V100, user sim on 3060) for the
    cross-GPU comparison row; full offload trivial.
- Comparators: Qwen3.8-27B family rows (LCB 0.80-0.88, tau2 0.4667-0.50);
  BTL-4 IQ2_XXS 3060 row (72.9 t/s, tau2 0.38) as the 2-bit-on-3060 class.
- Status: downloading (7.36 GB). Run after Flash Next lane completes (V100 busy).

---

# EXECUTED (2026-10-10): Flash Next + Saluki lanes — COMPLETE

- Flash Next GSQ-RCO Q2_0 (V100, n-cpu-moe 8, xing4 fork): 13.27 t/s, sanity 84%,
  LCB 94.7% (71/75, 0 empty, report-best LCB), tau2 0.0667 (1/15, 2 infra).
  Fit ladder recorded: full offload OOM 37.3GB / cpu-moe 1.63 / N24 5.7 / N16 8.02 /
  N8 12.21-13.27 (31.1GB VRAM). MTP head absent from quant. LCB needs
  --openai_timeout 900 (300s default aborts at 7.6 t/s decode dips; attempt-2
  failure preserved in failures[]). Verdict: elite 2-bit coder, unusable agent
  in this config. 3060 hard-blocked (66.4GB smallest build) — blocker stands.
- Saluki IQ2-mix: 3060 = 20.41 t/s, 84%, LCB 64.0%, tau2 0.3333.
  V100 = 28.69 t/s, 84%, LCB 74.7%, tau2 0.20.
  Same-quant GPU delta LCB 64->74.7 (+10.7pp) mirrors the MiniCPM5-2B
  bistable-agent variance class; tau2 0.333(3060) vs 0.20(V100) likewise
  (2 infra errors each). Vs Qwen3.8-27B family (LCB 80-88, tau2 0.47-0.50):
  2-bit IQ2-mix costs real codegen + agent depth; tool-calling tune (vendor
  BFCL claim) does not transfer to tau2 conversational loops.
- LCB aliases registered: local/flashnext-qwen38-q20, local/saluki-27b-iq2mix,
  local/saluki-27b-iq2mix-v100. Allowlist tokens: flash-next/flashnext/saluki.


---

## Prefill probes: top-scorer union (STAGED, not run)

- Script: `scripts/prefill_union_probes.py` (launch manually: `python3 scripts/prefill_union_probes.py`, optional per-model name args)
- Union of: top-12 LCB, top-10 decode tok/s, top-5 tau2 — unique set, one pp512 probe each
- Excluded (already have prefill in bench_results.json): MiniCPM-V 4.7, Qwythos-27B-MTP, Nail [Sharp], BTL-4 Q4_K_M, gemma-4-12B (3060 128K), Ornith-1.5 [Sharp], LFM2.5-8B base + Q6_K + Clean-RealWorld-v2, Qwen3.5-4B ThumbLLM, Carnice-V3
- Excluded (file-dup of a queued/probed entry): MiniCPM5-2B Q8_0 (3060), BTL-4 Q4_K_M (think)
- Protocol: llama-bench pp512, -fa on, -ngl 99, q8_0 KV, -d 8192, -r 3, -t 8, V100/GPU0 only
- After running: `python3 scripts/generate_report.py` picks results up automatically

| # | Model | File | GPU |
|---|-------|------|-----|
| 1 | Qwen3.8-Flash-Next GSQ-RCO Q2_0 (V100) | /home/files/llms/flashnext-q20/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf | V100 |
| 2 | Muse-Glimmer-30B-UD-Q4_K_XL (think) | /home/files/llms/Muse-Glimmer-30B-UD-Q4_K_XL.gguf | V100 |
| 3 | Qwythos-27B-v1 Q4_K_M | /home/files/llms/gguf/Qwythos-27B-Q4_K_M.gguf | V100 |
| 4 | DogukanUrker-BTL-4 Q4_K_M | /home/files/llms/dogukanurker-btl4-q4km/BTL-4-Q4_K_M.gguf | V100 |
| 5 | Bonsai-2-27B Ternary CRACK PQ2_0 (think) | /var/tmp/llms/bench-0918/crack/Bonsai-2-27B-PQ2_0-CRACK.gguf | V100 |
| 6 | gemma-4-26B-A4B-it-QAT Q4_0 | /home/files/llms/gemma-4-26B-A4B-it-QAT-Q4_0.gguf | V100 |
| 7 | MiniCPM5-2B Q8_0 (V100) | /home/files/llms/MiniCPM5-2B-Q8_0.gguf | V100 |
| 8 | Ternary-Bonsai-2-27B PQ2_0 (V100) | /var/tmp/llms/bench-0918/bonsai2/Ternary-Bonsai-2-27B-PQ2_0.gguf | V100 |
| 9 | Qwen3.8-27B Q4_K_M | /home/files/llms/Qwen3.8-27B-Q4_K_M.gguf | V100 |

---

## Flint (Recursive) — unsloth/flint-GGUF (COMPLETE 2026-11-29)

- Source: user link (unsloth/flint-GGUF; X post NFT_Chen 2112825844305682477 was about a DIFFERENT model, Sage-A1.5 — see next entry)
- What: 39.8B MoE, ~2.5B active (256 experts top-6 + shared), 49L, 262K ctx, sliding-window 513, arch FlintForCausalLM, coding-agent focus (claims SWE-bench-V 74.2)
- File: flint-UD-Q4_K_XL.gguf 25.05GB -> /home/files/llms/flint/ (download script /tmp/dl_flint_sage.sh, bg proc)
- Engine: upstream master REQUIRED — support merged 2026-10-21 a37cc4610 "models : add Flint (FlintForCausalLM) #30928"; local bench branch 229 commits behind -> separate build dir (build-bench-flint), do NOT touch prod-linked builds
- Fit: V100 32GB full offload OK (25GB wts + q8_0 KV). 3060: no.
- RESULT 2026-11-29: LCB 53.3, HE 80.0, tau2 0.200, tg128 96.5, pp512 2663, pp8K 2777. No MTP tensors in GGUF. Quality below coding-agent claims; prefill champion. See results/intake_gigachat37b_flint_sage_20261129.md

## Sage-A1.5 (Shanghai AI Lab) — InternScience/Sage-A1.5 (COMPLETE 2026-11-29)

- Source: X post NFT_Chen 2112825844305682477 ("35B MoE, 3B active, agent/science"; claims SWE-Pro 61.2, FS-Olympiad 81.0)
- What: model_type qwen3_5_moe (Qwen3_5MoeForConditionalGeneration), 40L, 256e top-8 + shared(512), 262K ctx, HYBRID linear/full attention (3 linear : 1 full, full_attention_interval=4), multimodal (mmproj 0.9GB), MTP head in base repo (model-mtp.safetensors)
- Files: official GGUF repo InternScience/Sage-A1.5-Q4_K_M-GGUF: Sage-A1.5-Q4_K_M.gguf 21.71GB + Sage-A1.5-mmproj.gguf -> /home/files/llms/sage-a1.5/
- Engine: upstream master (qwen3_5_moe already present); same new build as Flint lane
- Fit: V100 32GB OK (21.7GB wts; linear-attn = small KV). 3060: no.
- Intake: header check scripts/gguf_mtp_check.py (verify MTP presence in the GGUF, never filename); verify active-param math vs tweet's "3B active"; lane port 18096; LCB allowlist+lm_styles registration before LCB leg; tau2 sim on OTHER GPU; stop caimlas-minicpm-v100 for the V100 lane; thinking ON/OFF pair (Qwen lineage — probe template class first); downloads verified vs paths-info sizes (21.71/0.9/25.05 GB)
- RESULT 2026-11-29: LCB 74.7, HE 31.7, tau2 0.000 (10 empty turns + 8 timeouts under thinking-suppression; recommend thinking-ON rerun), tg128 114.9 (fastest of session), pp512 2557. MTP present + drafted live. See results/intake_gigachat37b_flint_sage_20261129.md

## GigaChat4-708B-A41B (Sber/ai-sage) — STAGED, FIT BLOCKER on V100 (2026-11-29)

- Source: https://huggingface.co/ai-sage/GigaChat4-708B-A41B (FP8) + GGUF repo ai-sage/GigaChat4-708B-A41B-GGUF
- Target: socrates V100 (per user queue request)
- What: 708B total / 41B active MoE (256e top-8 + 1 shared, 3 dense), 64L/7168h, 1M ctx (YaRN from 32K).
  Hybrid attention: 48x GatedDeltaNet linear + 16x MLA+DSA (index_topk 2048, ships trained indexer weights).
  Recurrent MTP drafter (1 layer) + separate DFlash2 drafter. MIT. Instant+reasoning per-request.
- GGUF quants: Q4_K_M 429 GB (9 shards), Q6_K 583, Q8 755, BF16 1.42 TB. No quant below Q4_K_M published.
- Engines: llama.cpp support is DAY-ZERO (official GGUF repo ships llama-server recipes incl. --spec-type draft-mtp);
  vLLM/SGLang day-zero but FP8-native path needs Hopper/Ada -- V100 sm_70 has NO fp8, CUDA-only anyway.

### BLOCKERS (708B on this box)
1. socrates: 46 GB RAM, V100 32 GB VRAM, /home 180 GB free -> 429 GB GGUF does not fit in RAM, VRAM, or on disk.
   Even a self-converted IQ2_XXS (~190 GB) exceeds box RAM + free disk.
2. CPU-only would be the only mode anyway (41B active x ~2.5 B/tok -> single-digit t/s on 46 GB dual-channel).
3. Needs: >=512 GB RAM host (EPYC/Threadripper class) + fast NVMe for mmap tier, or the vendor's own
   8xH100/2-node recipe. NOT benchmarkable on the V100 as queued.

### FALLBACK (same family, fits) — needs user ack to substitute
- ai-sage/GigaChat4-37B-A4B-GGUF: Q4_K_M single file 23.3 GB -> fits V100 32 GB; 4B active; 1M ctx;
  GDN linear layers = fixed recurrent state (cheap KV), MTP drafting official (150 -> 213 t/s on H100; expect
  ~40-80 t/s on V100 + layer-split to 46 GB RAM for long ctx). This is the credible 1M-context orchestrator
  candidate for the fleet plan. Intake: header check for MTP tensors (scripts/gguf_mtp_check.py), verify
  active-param math, lane port 18097, --reasoning-format deepseek, thinking ON/OFF pair.
- Queue disposition: 708B = STAGED-BLOCKED (revisit if a big-RAM box joins the fleet); 37B = COMPLETE 2026-11-29 (LCB 77.3, HE 65, tau2 0.133, tg128 76.2 / served-MTP 97; results/intake_gigachat37b_flint_sage_20261129.md).

## 2026-12-14 status (post-compact continuation)
- STRATA #9651 V100 A/B DONE (jobs 223 stock / 225 armed, fixed token sizing):
  stock: 12K 1,344 t/s | 131K 1,873 t/s | 262K PASS 1,671 t/s | 2x72K multilane wall 75.5s
  armed(PHOTON v3+DSA): 12K 1,338 | 131K 1,622 (-13%) | 262K PASS 1,246 (-25%) | multilane 87.4s
  VERDICT: PHOTON adapter costs prefill t/s on sm_70; no VRAM saving seen at these ctx
  (peak ~28.3GB armed vs ~23GB stock). Its win is KV-footprint at multi-lane density,
  not single-stream speed. 262K+ WORKS either way on one V100.
- Minico/LFM tau2 comparison lanes dispatched: 226 minico-q8, 227 minico-q4,
  228 LFM2.5-8B-CRW, 229 LFM2.5-1.2B (3060, lane protocol = minicpm5-2b baseline).
- Kiyo bundle SHA256-VERIFIED (c22cad7d...); Shino lane resubmitted as job 230 (V100).
- Borg: nefon HIP build OK for gfx1151 (nefon-serve 0.4.1); gfx1201 (R9700) FAILS
  upstream bug: 16-byte uint4 bit-cast into 32-byte wmma_hv_t in mcg_codebook.cuh
  (12 errors, one file). EXL3 dl retried xet-disabled; FP8 (Nao-png) 40G/55 files in.
- TensorFold Target-PHOTON: .tpkv sidecar + FITQ pack staged (6.1MB + 15GB), but NO
  engine loader: TFINKPH1/target_photon absent from TensorFold main + inkling2-small-tp.
  BLOCKED upstream (recipe doc-only, no impl). 3060 lane parked pending engine.
- probe leak fix validated in production: jobs 223/225 tore down their engines.

## 2026-12-14 completion pass
- tau2 RECONCILED: harness 'Average Reward' excludes empty_response sims;
  file all-15 counts them as 0. Apprentice 0.50 valid / 0.333 all-15 (5 empty);
  MiniCPM5-2B seeds 0.400/0.667/0.286 valid vs 0.267/0.267/0.133 all-15 (5/9/8 empty);
  Swift-Qwen4 0.091 valid / 0.067 all-15. Both figures in progress.json now.
- MINICO vs LFM (3060, same protocol, LFM-sim user): Minico-Q8 0.125 valid/7 empty;
  Minico-Q4 0.333/6; LFM2.5-1.2B 0.545/4; LFM2.5-8B-CRW 0.50/7; (LFM3-1.7B 0.267 old
  protocol, 0 empty). VERDICT: Minico-M2 is NOT competitive on tool calling at its size;
  LFM2.5-1.2B is the best sub-2B tool-caller on this fleet. Minico decode 127.5 t/s.
- PHOTON A/B FINAL:
  * Strata #9651 V100: armed PHOTON+DSA LOSES prefill speed (-13..-25%) — no VRAM win
    at 262K single-stream; value only in KV footprint at density. 262K+ CONFIRMED both arms.
  * nefon HIP iGPU (gfx1151): armed WINS BIG (+154% @131K, +258% @262K, 2,995 t/s agg).
    Engine/arch dependence confirmed. R9700 blocked by upstream gfx1201 WMMA bug.
  * Shino + Kiyo bundle V100: HierGen prefill 241K tok in 4.35 s (~56K t/s), decode ~53,
    262K PASS. Quality legs (LCB/tau2) not yet run on Shino.
- 1M CONTEXT: Qwen4 native 1M — tested to 262K here; Strata refused >270K on 32GB V100.
- PARKED/BLOCKED: TensorFold Target-PHOTON (no engine loader exists upstream — doc-only);
  Nao-png engine (segfault in hipMemcpy under rocm6.4 torch on Strix, HSA_ENABLE_SDMA=0
  no help — likely needs their tested env); Lux (cargo 1.75 too old for lockfile; rustup
  install not consented). Betelgeuse BasinKV 512K path (upstream V100 refusal).
- All lanes finished or canceled cleanly; jobd queue empty; borg lease 32 released;
  no orphaned GPU processes (probe teardown verified in prod, jobs 223/225/233/238).

## 2026-12-17 memclock-fix rerun + 3090 set (closed)
- V100 A/B: 513-516 unchanged vs pre-fix (V100 FB clock pinned; bug = consumer cards). Old V100 rows stand.
- 3090 llama.cpp baselines: inkling IQ4_NL 2,668pp/94tg (524), IQ2_XXS 2,497/102 (525); Luce 3090 quarantined (offload); base 3090 159/6.0 CPU-bound.
- qwengine 3090: LCB 0.84 (426), tau2 0.200 w/ user-sim caveat (529), ladder flat 68-99 decode 16K-262K resident 22.4GiB.
- Strata PR#9651 sm_86 q4_lite rebuild -> 537/538: 3090 ladder 2,411/2,551/2,201 pp; armed = stock parity (ARM_GATE_OK snapshots in results/artifacts).
- Queue: empty of bench lanes. Remaining optional: Strata-3090 quality legs (LCB/tau2) if user wants.


## 2026-12-18 ERNIE-5.5-Flash HTR Strix lane (closed, speed_done)
- vLLM-HTR v0.3.1 (rootful podman, digest ecb15ba0) + hstolte HTR v3 3.13bpw pack
  (107 GiB, sha target OK; draft SHA256SUMS stale upstream, LFS-oid match verified)
  serving gfx1151 iGPU 1M ctx NVFP4. Jobs 647/650/651c/653-657/658. results/ernie-strix/.
- RESIDENT-FLAT depth ladder (hy4 contrast): head-on pp 382/800/807/738, dec
  37.8/45.5/39.4/36.8 @512/2K/16K/131K; head-off dec FLAT 23.1-23.4. DSpark gain
  +64/+96/+68/+61% no decay, accept len 3.0-3.6 (7 log lines) = published 3.08 repro.
- Published band met/exceeds independently first time. Two env fixes: renderD129-only
  device pass (image bakes ROCR_VISIBLE_DEVICES=0) + amdttm pages_limit reload for the
  124 GiB window (NOT reboot-persistent; no grub consent). Quality legs out of scope.
- Queue: empty of bench lanes.

- 2026-12-18: 3060 inkling re-probes evicted twice by actor "hermes"/"api" outside my sessions (575/576 @11:39 UTC, 644/645 @07:17 UTC) — resubmitting as G4. NInfer quality landed (641): LCB 0.7733/tau2 0.20 = regression vs llama.cpp; agentic pick reverts pending harness root-cause. ERNIE-5.5 pushed 527fd8b; hy4 other-engine intel: Strata hy4 = per-family engine add (NOT full strata update: 0.2.32 swapped qwen4 main engines).
- 2026-12-18 ROOT-CAUSED (jobs 712-717, results/ninfer-641-rootcause.md): NInfer Inkling LCB empties = harness effort=none -> Inkling template rambles in reasoning to budget (finish=length, content empty). Spec ON/OFF byte-identical = DSpark innocent; server loop-guard unavailable on Inkling (716 FATAL). Fix = lanes send effort=low -> 75q rerun 0.7867 / 9 empty (was 0.7733/17). Baseline audit: llama.cpp 'Q8 0.80/0 empty' misattributed (0.80 row has 15/75; intake 0.7333/19; tau2 0.533 was never Inkling - Inkling Q8_0 canonical tau2 = 0.0667). tau2 0.20 = user-sim truncation tax, same fingerprint as strata-564 -> non-causal CONFIRMED for BOTH (564 LCB actually 0/75 empty). NInfer V100 agentic pick: unflag - quality stands with corrected comparison; full-protocol tie-out vs llama.cpp no-reasoning pending (effort-low LCB + 719 tau2).
- 2026-12-19 COMPLETE (jobs 800-812, results/muse-glimmer-15-3090/GLIMMER.md): Muse Glimmer 1.5-30B day-0 — REAL, meta-models (Meta), Apache-2.0 open weights, dense 52L hybrid-SWA VLM, 1M ctx, native DFlash-2 drafter. llama.cpp master lane (PR #35153 merged day-of; PR #35154 hybrid SWA-KV OPEN = watch item; --cache-type-k-swa unavailable until it lands). 3090 PRIMARY: canonical 1621.9 pp / 47.51 tg; streamed ladder head-off dec 48.0/47.6/46.9/42.2 vs head-on 125/74/86/49 (+161/+56/+82/+17%, accept 2.6-7.1); LCB 0.9467 / 0 empties (effort=low, head ON); tau2 airline 0.267 all-15 / 0.571 valid, 4 empties+4 max_steps (3060-sim tax caveat; 807 parallel2+dflash server-death = infra, archived). V100 SECONDARY GO: dec 42.7/42.4/40.0 head-OFF — head NET-NEGATIVE on sm_70 at depth; run V100 lanes headless. 3060: no lane (15.7GB pack > 11.9GB usable). NVFP4 repo = sm_120 only, dead fleet-wide; EXL3 sm_75+ = 3090-only alt. borg R9700 (gfx1201): plausible later via llama.cpp-ROCm once #35154 + hip FA q4_1 land — RECOMMENDATION ONLY, lane queue held by 757-760.


## 2026-12-19 borg follow-up queue SUBMITTED (unit: sa borg-followup, wait-target 820->823 chain)
- Prereqs staged as CPU jobs: 851 glimmer-strix HIP build (master e922afc6ea, gfx1151),
  852 glimmer-SWA build (PR #35154 head e09483c — PR still OPEN at submit, branch
  ruanslv/swa-kv-cache-types pinned; bonus SWA arms run on R9700 leg either way),
  853 pack push socrates->borg (Q4_K 15.7GB + dflash 1.88GB, size-verified),
  854 lucebox main-ff + luce_server rebuild (gfx1201+gfx1151, dec-7 binary rollback kept).
- Serial GPU chain after parent 823 done + prod health gate:
  884 ERNIE qprep (iGPU: HTR v0.3.1 head-on sample30 -> head-off sample30 -> DSpark
  byte-equality gate -> head-off server LEFT UP on :8095)
  -> 888 ERNIE quality (socrates 3060-sim: tunnel :18098 + rewrite-proxy :18099,
  LCB75 ETE + tau2-15; fixes speed_done row)
  -> 891 Glimmer iGPU ladder (head-off + DFlash-2 head-on; 512/2K/16K x2, 64K/131K/262K x1,
  pp512/tg128 canonical llama-bench; KV-alloc datum captured; HIP_VISIBLE_DEVICES=1)
  -> 894 Glimmer R9700 SWA-KV (prod stop/restore; f16 arms + swa q8_0 bonus arms if
  --cache-type-k-swa present in build; compare vs 3090 canonical 1621.9/47.51)
  -> 896 Paiton tau2 cert (socrates 3060-sim, prod :8090 endpoint, model qwen4, no rebuild)
  -> 897 Paiton depth ladder (borg cpu, streamed 512..261120 vs prod)
  -> 898 LuceLoop-26B R9700 (luce_server DSpark head-on via sidecar auto-discovery vs
  --draft none control; ladder 512..131K; vs Dec-7 plain row 74.5/3143)
- hy4 quality (leg 5) submitted after reading 820-823 ladder JSONs + parent-recorded rows.
- Board GPU-own.log IN/OUT from my side (socrates->Mac ssh works; borg->Mac blocked).
- LCB aliases registered (repo LiveCodeBench 9453693): local/ernie55-htr-igpu,
  local/glimmer15-r9700-swa, local/hy4-flash-strata-{igpu,r9700}.


## 2026-12-19 borg follow-up queue SUBMITTED (unit: sa borg-followup, wait-target chain 820->823)
- Prereqs staged as CPU jobs: 851 glimmer-strix HIP build (master e922afc6ea, gfx1151),
  852 glimmer-SWA build (PR #35154 head e09483c — PR still OPEN at submit, branch
  ruanslv/swa-kv-cache-types pinned; bonus SWA arms run on R9700 leg either way),
  853 pack push socrates->borg (Q4_K 15.7GB + dflash 1.88GB, size-verified),
  854 lucebox main-ff + luce_server rebuild (gfx1201+gfx1151, dec-7 binary rollback kept).
- Serial GPU chain after parent 823 done + prod health gate:
  884 ERNIE qprep (iGPU: HTR v0.3.1 head-on sample30 -> head-off sample30 -> DSpark
  byte-equality gate -> head-off server LEFT UP on :8095)
  -> 888 ERNIE quality (socrates 3060-sim: tunnel :18098 + rewrite-proxy :18099,
  LCB75 ETE + tau2-15; fixes speed_done row)
  -> 891 Glimmer iGPU ladder (head-off + DFlash-2 head-on; 512/2K/16K x2, 64K/131K/262K x1,
  pp512/tg128 canonical llama-bench; KV-alloc datum captured; HIP_VISIBLE_DEVICES=1)
  -> 894 Glimmer R9700 SWA-KV (prod stop/restore; f16 arms + swa q8_0 bonus arms if
  --cache-type-k-swa present in build; compare vs 3090 canonical 1621.9/47.51)
  -> 896 Paiton tau2 cert (socrates 3060-sim, prod :8090 endpoint, model qwen4, no rebuild)
  -> 897 Paiton depth ladder (borg cpu, streamed 512..261120 vs prod)
  -> 898 LuceLoop-26B R9700 (luce_server DSpark head-on via sidecar auto-discovery vs
  --draft none control; ladder 512..131K; vs Dec-7 plain row 74.5/3143)
- hy4 quality (leg 5) submitted after reading 820-823 ladder JSONs + parent-recorded rows.
- Board GPU-own.log IN/OUT from my side (socrates->Mac ssh works; borg->Mac blocked).
- LCB aliases registered (repo LiveCodeBench 9453693): local/ernie55-htr-igpu,
  local/glimmer15-r9700-swa, local/hy4-flash-strata-{igpu,r9700}.

---

## Cascade-3-30B-A3B day-0 speed lane (2026-12-19, hermes-cascade3)
- DONE: BF16 -> Q8_0 -> Q4_K_M self-conv lane on lcpp master 79513e8f (nemotron_h_moe);
  testloads 3090+V100 pass; canonical V100 2346.95/152.15, 3090-spill 104.36/23.62;
  3090 ladder done; no head exists (documented skip). See results/cascade-3/README.md.
- DONE: V100 ladder full 512-131K (966+976): dec 150->106 -29% @131K, pp up-ramp to 2.26K then 1.59K; no collapse. LCB 75q + tau2 airline quality legs NOT run (speed-only
  day-0 per task scope; quality = next lane, needs --reasoning low-effort parity + served-id alias).
- WATCH: community GGUF packs (poller ran ~6h day-0: none). Jpluethe/...-GGUF (Q4_K_M) + dsif2012 oQ4e/oQ6e/oQ8e appeared ~16h post-release
  (day-0 poll window missed them); cross-check canonical vs Jpluethe pack when quality lane runs. NemotronH LiteTree drafting PRs #35096/#35097
  open (unmerged) — future head lane candidate.

- 2026-12-19 STRATA-HY4 iGPU DONE (jobs 952/953, results/hy4-strata-sq/): SQ-64 resident-flat — pp 434@512 -> 629@16K (rises; llama.cpp offload collapsed 180->65), decode ~31/29/25 on vs 31/28/22 off, DFly2 mild at depth (+12% 16K); 131K rung 400s = filler exceeded --max-context 131072, rerun at 0.98x queued; R9700 legs 954/955 in chain (flashnext prod loop is pre-existing /root/strata-0211 deletion — owner fix, trap restart will not cure it).

- v3 RE-ANCHOR (same day): parent chain moved 932/933->939-942->952-955 (940 failed on
  strata serve --profile arg, fixed by parent; my v1 jobs 884/888/891/894/896-898 all
  canceled — one stale-leg risk caught: 894 had stopped prod before cancel, restored
  paiton manually; flashnext unit itself is BROKEN: run-ud262k-prod.sh -> missing
  /root/strata-0211/squashfs-root control path, crash-loop counter 50+; stopped+disabled
  by me, REPORTED to parent, NOT fixed (foreign /root). paiton-qwen4 :8090 = prod now).
  My serial chain resubmitted on new tail 955: 967 ernie-qprep -> 968 ernie-quality ->
  969 glimmer-iGPU -> 970 glimmer-R9700-SWA -> 971 paiton-tau2 -> 972 paiton-depth ->
  973 luce26b. R9700 legs restore paiton ONLY (no flashnext start).
- Staging done: 851 strix HIP build e922afc6e OK, 937 SWA build e09483cc OK (--cache-type-k-swa
  present), 938 luce_server rebuild f31770f OK (--no-draft flag), 853 packs on borg
  (Q4_K 15.7GB + dflash 1.88GB size-verified). hy4 quality leg (5) anchors after 973;
  card decision from /home/caimlas/strata-hy4-out ladder JSONs (939 headon + 953 headoff + 954/955).
- 2026-12-19 V100 Strata dormant-switch sweep CLOSED (jobs 917-929,961-965, results/v100-switch-sweep/SWEEP.md): 10 Volta-safe switches A/B on Qwen4 GSQ IQ3_XXS V100 lane, contention-free serial round + pp512 tie-out + quality gates. ZERO wins >5% at serving depth (long-ctx pp/dec 0..-27%); PF_WMMA +38/+42% pp512 only, quality PASS (10/10 greedy byte-eq, LCB-25q 0.88/0-empty) but -29% 12K-prefill -> cold-short-prompt niche, not shipped; DEQUANT_SIDE/GU_SWIGLU/GR_V70/PEER+Q8 losers; QSA_ROWS pp512 win failed tie-out. Ship = keep sm_70 defaults, add none.

- 2026-12-19 C3-QUALITY: job 985 (v3) LCB leg died on missing LanguageModelStore alias (fixed: local/c3-v100 + local/dsv41-igpu registered); tau2 leg ran = 15/15 empty_response at the agent tool-call turn (trajectory shows user-sim fed an assistant-authored opener; agent goes silent exactly when a tool call is needed — model quirk candidate, NOT harness env leak). Direct probes (T0/T0.7, tools present, prose path) produce content fine; tool path emits clean tool_calls. Retry as job 986 s42. If 986 repeats 15/15, quarantine tau2 row (day-0 nvidia quirk) and keep LCB. My stray 18350 probe server killed (had tripped jobd device locks).

- 2026-12-19 HY4-R9700 v7: 979 QUARANTINED (pp63/dec2.5 was CPU-thrash — engine booted while podman paiton container kept 30.8GB; my guard stopped a phantom systemd unit). Resubmit 991->992 (podman stop/start guard, r9700/ artifact dir). 980 canceled pre-lease (same bug, no data lost). DSV41: cancel wave 967-972 by api actor (unit re-queued 987-990); my 974/975 canceled (lease held idle through ~2.5h download) -> v2 993->994 chained behind 982, download lane verified single-writer shard3 46/78.6GiB. Board: hy4 r9700 + dsv41 legs re-IN.

- 2026-12-19 HY4 iGPU v7: 981/982 done — canon re-measure reproduces (pp423/dec33.5 vs 392/25.2, head +33% decode); 126K rung 400s on BOTH arms with filler safely under ctx — engine-side cap suspect, next iGPU window will capture the 400 response body before retry (queued behind dsv41 993/994).

- 2026-12-19 CASCADE-3 unit CLOSED (deleg_2e7f86ba, 3a40005). Parent recheck: 4 community packs exist but NO head files anywhere; companion repos absent (401 = nonexistent). Quality on 986. Watcher relaunched (dies with children otherwise).

- 2026-12-19 G5: 3060 inkling IQ2_XXS/IQ1_M probes re-queued (998/999) — G4 659/660 died in the api-actor cancel wave.

- v4 FINAL chain (transient podman render-group failure killed v3 967-972; shift/set-u bug
  killed 973 mid-run before any data; both fixed in a7f336d/b623578):
  iGPU lane: 987 ernie-qprep -> 988 ernie-quality(3060-sim) -> 989 glimmer-iGPU ladder.
  R9700 lane: 1000 glimmer-SWA -> 1001 luce26b -> 1002 paiton-tau2 -> 1003 paiton-depth(cpu, prod).
  Parent chain v2: 939 headon DONE + 953 headoff DONE (iGPU artifacts in strata-hy4-out/);
  R9700 legs 941/942/954/955 canceled by parent (awaiting re-queue) — hy4-quality card
  decision currently iGPU (only leg with both arms done); R9700 arms TBD.
  NOTE for parent: flashnext unit broken (strata-0211 path missing; crash-loop counter 50+;
  I stopped+disabled it, paiton-qwen4 :8090 serves prod). 940 died on `strata serve`
  missing --profile arg (job_strata_hy4_strix_v2.sh headoff run).

- 2026-12-19 INGEST: hy4 R9700 v8 clean (995/996): R9700 ladder 110->344->651 RISES, dec 36.1/33.6 head on/off, quadlet prod guard OK; 131K rung 400s = ENGINE deep-chat cap (fails even at DEEP=126K; both cards) — ladder-to-16K recorded, cap investigation watch-item. C3 LCB 0.4133 = effort=none misroute w/ 42 empties (INVALID vs house protocol — alias __effort shape; effort-low rerun next). tau2 v1 dir quarantined, rerun 1010. G5 998/999 failed: I passed model path where job_pp_probe wants a LANE JSON — resubmit correct shape.

- 2026-12-19 G5b CLOSED: 3060 Inkling post-memclock pp512/tg128 = IQ2_XXS 997/61.9, IQ1_M 1000/63.2 (dec +20..23% vs pre-fix 49.9/51.3). 5-generation saga done (557/558/619/620/644/645/659/660/998/999 -> 1013/1014).

- 2026-12-19 C3 LCB v6 DONE: 0.48 reasonoff-VALID (1011). v1 0.4133 superseded per root-cause (no template knobs -> server --reasoning off). tau2 v8 = 1015 running. ctx-ceiling ladder job 1016 chained behind dsv41 iGPU chain (probe now captures 400 error bodies: server raises ContextOverflow w/ prompt/room/floor text).

- 2026-12-19 C3 TAU2 QUARANTINED: 1015 reproduced empties (14/15, turn-3 content-empty, no tool_calls) after 985 (15/15); direct probes clean both times; user-sim role-reversal anomaly unique to this model in harness. Forensics in results/cascade-3/TAU2_QUARANTINE.json; v8 sims archived .invalid-1015. LCB 0.48 = sole quality axis.

- 2026-12-19 I4 GATE RE-POLL: still zero packs (main repo 2 dl; HF search: only I2/I3 community quants), llama.cpp search shows no I4 support PRs. Parked; next poll when packs appear or weekly.

- LEGS RECORDED 11:45Z: glimmer R9700 SWA lane (jobd 1007, PR#35154 head e09483ccb HIP
  gfx1201): canonical 1444/34.4 vs 3090 1622/47.5; DFlash 7x@512 collapses 16K+; SWA-KV q8
  +2-4 dec at depth, -6% pp; 262K = -c 135168 engine cap (400s, all arms) not VRAM ->
  results/muse-glimmer-15-r9700/. Luce 26B native luce_server (jobd 1008, f31770f):
  vendor 2.01x DSpark NOT reproduced (head-on==off +-5% every rung, accept 1.8-2.1/step
  eaten by verify overhead); native decode +25-32% vs Dec-7 llama.cpp row ->
  results/luce-26b-r9700/. Paiton depth ladder (jobd 1005): pp flat 8.3-8.5K 16K-131K,
  262K 400 at max_model_len edge -> results/paiton-w4a8-r9700/ (first 1003 run discarded,
  contaminated by mid-probe prod restart). In flight: 987-989 ernie/glimmer-iGPU, 1009
  paiton tau2, then leg5 hy4-quality decision. PAITON_RESTORE timing fixed 4b71f1ea.

- PAITON CERTIFIED 18:50Z (jobd 1009 done rc=0): tau2 airline 15q s42 = 0.0667 (1/15 valid;
  13 user-sim timeouts = harness tax per house rule, empty=1, user_stop=1 with the passing
  trial COMMUNICATE+DB clean). LCB stands at Dec-9 0.8133 (1009 LCB alias KeyError fixed in
  lm_styles for future). Depth ladder 1005: pp flat 8.3-8.5K 16K-131K, 262K=engine-cap 400.
  results/paiton-w4a8-r9700/QUALITY.md + tau2.json recorded; progress row -> completed.

- LEG-5 SUBMITTED (19:35Z): hy4 quality = iGPU winner (ladder comparison from 939/953
  vs 995/996 logs: iGPU head-on pp 1908-3178/dec 2667-3765 @512-16K vs R9700 78-651/20-38;
  R9700 ~4-5x slower everywhere). Chain: 1018 serve-hold (strata-hy4 iGPU dfly2 :18271,
  marker-gated <=10h) -> 1019 quality (socrates 3060 tunnel, LCB75 effort=low + tau2 15q,
  ETE=1 per strata-lane precedent). hy4 lm_styles aliases verified + lane-alias added
  (local/hy4-strata-igpu). 131K rungs = engine-cap 400s on BOTH cards (documented, parent
  notes 981/982 too). iGPU legs (987-989) + 1018 all queue behind parent 993 card1 lease.

- 2026-12-19 DSV41 v3 RE-ARM: 993 LIVELock forensics — server State:R, 100% CPU (2500 ticks/25s), ZERO rchar delta, zero rung output 12.5h, /health ok => CPU-spin in draft-dspark long-prompt prefill path, NOT IO-bound; my earlier "jam/deep-prefill" guess was wrong, and unit deleg_8f34c892 exit flag matched. Canceled 993/994/1016 (mine), killed orphan server+probe, freed iGPU. v2 probe (hy4_depth_probe_v2.py): per-rung wall budget min(4500, ntok*1.6+900)s + 300s socket-gap timeout => rung death now recorded as error, lane advances. Resubmitted head-ON 1020 -> head-OFF 1021 -> ctxcap 1022 (stall_timeout 4h backstop). Download COMPLETE .lane-ready 216GiB. DSV41 lane now self-drives with watchdog.
- 2026-12-19 /ssd space: gsq-iq3xxs = LIVE (lethalbeats Qwen4 GSQ-RCO IQ3_XXS split + mtp-rt head used by V100 IQ3 rows + switch sweep) — KEEP. shino-cache (17G orphan base.gguf Dec14) delete approved by user in chat but consent prompt timed out 2x (rm chains require interactive approve); user can run: rm -rf /ssd/llms/shino-cache -> frees 17G, /ssd 66G free > 59G NemoChonk checkpoint. NemoChonk engine BUILT OK (/ssd/builds/nemo-build strata-nemochonk sm_86), unit tests PASS through CUDA-vs-codec bit-exact + MoE router checks (suite still running when polled).

- 2026-12-20 NEMOCHONK DAY-0 LAUNCHED: clone approved+done (5876228 mistral5-nano-sm86); engine self-built sm_86 (/ssd/builds/nemo-build, 25 unit tests PASS bit-exact incl CUDA-vs-codec + MoE router); shino-cache 17G removed by user -> /ssd 66G; checkpoint 59GB downloaded (mistralai/NemoChonk-Nano-95B-A7B-Preview, 4 shards BF16+MXFP4, ungated). Jobs 1028 MTP->1029 plain on 3090 (vram 22G gate, stall 3h). Engine loads HF safetensors DIRECTLY (no GGUF), native MTP depth-3, tekken tokenizer. Vendor claim 92.9-96 t/s single-3090 -> discount rule applies at ingest. /ssd now 6.4G free — trim gsq-iq3xxs/later before next big download.
- 2026-12-20 TWITTER REVIEW (Krrishagar 2134370983725461623): 5 open PRs all SM120-gated (RTX PRO 6000 Blackwell) — vllm #75861 Inkling-2-Mini +40-72%, #75862 Qwen4-35B +34%, #75863 Muse-Glimmer-1.5 Split-KV SWA (900K dec 9.6->57.2 BF16 / 10.5x NVFP4), sglang #59706 Qwen4 MoE, humming #296 W4A16. NOT portable: (a) code gated is_device_capability_family(120) — never fires on sm_86/sm_70/ROCm; (b) our lanes are llama.cpp/NInfer/Strata/Lucebox, not vLLM; (c) 0/5 merged. TRANSFERABLE: #75863 mechanism (FA2 disables GQA-packing+split-KV on SWA layers + multi-token verify -> SM idleness -> long-ctx decode collapse) explains our Glimmer R9700 depth curve + hy4 collapse = future R9700 ROCm Split-KV Triton lane idea; KL-parity gate (top-1 + forward-KL top-20 temp0) worth adopting for ERNIE DSpark byte-gate. PRs watchlisted.

- 2026-12-21 BORG DOWN: last good probe 22:19 UTC 12-20; now unreachable at L2 from socrates AND titan (10.9.8.195, ARP INCOMPLETE both sides). All borg lanes canceled-to-requeue: 1021/1022/1026/1027 (dsv41 v3 arms, ctxcap, ERNIE GID-fixed qprep+quality) — resubmit when borg returns. Zombie 1020 (admitted 10:43 pre-death) waiting on jobd 4h stall kill. NOT a network issue on socrates side — host is down/off. ERNIE v2 GID fix validated by probe (numeric 29/27 works, host-name 993 collides) but untested in-lane.
- 2026-12-21 NEMOCHONK v1 postmortem: BOTH 1028/1029 reached READY (boot clean, 69-135s load, 29-31% VRAM experts + 44-46G host RAM) then serve died on stdin EOF (jobd detaches tty, serve is stdin-protocol). Wait-loop raced the death -> exit 3. v2 = --bench-only single exec (< /dev/null), no serve phase. Jobs 1030 MTP -> 1031 plain. Engine itself works; v1 artifacts prove boot on 3090 sm_86.

- 2026-12-21 BORG AUTOPSY: root cause = NVMe write-timeout storms (12:42, 19:52 tags aborting) + amdgpu_amdkfd_restore_userptr_worker mutex-hung task (15:31) + 62x journald "memory pressure" flushes, then silent stop 22:11 (journal just ends — hard hang, likely NVMe controller wedge under memory pressure; no OOM-kill, no kernel panic logged). fsck note: FAT volume unmounted dirty (EFI). User power-cycled 05:08. paiton container stuck "Created" post-reboot (name-in-use from pre-crash) — rm -f + quadlet restart restored prod; serving qwen4 :8090 verified 05:22. flashnext still inactive (owner /root/strata-0214 line-13 fix still pending).
- 2026-12-21 BORG REQUEUE ALL: 1032 dsv41-headon -> 1033 headoff -> 1034 ctxcap -> 1035 ernie-qprep(GID-fixed) -> 1036 ernie-quality -> 1037 paiton-tau2 (LCB alias registered pre-run this time). NemoChonk day-0 ingested as regime-limited (MTP arm NET-NEGATIVE vs plain, promote-thrash signature: pp 2.85->95 ramping, 1518 promotes; vendor 92.9-96 t/s NOT reproduced) — 1038/1039 = --promote 0 rerun on 3090 to test the paging hypothesis.

- 2026-12-21 NEMO PROMOTE-0 VERDICT: stable 61-62 pp / 18-22 tg flat, 0 promotes — variance cause = paging (confirmed), but stable ceiling is expert-bandwidth-limited and MTP stays net-negative. Vendor 92.9-96 not reproduced; LCB/tau2 gated off (dec<10 rule). NemoChonk lane CLOSED as speed-only regime-limited.
