# ws53 posmask-on SIGSEGV — crash + matrix report

**Host:** socrates (Tesla PG500-216 GPU0 / RTX 3060 GPU1)
**Repo:** `~/git/posmask-eval` @ `adf0a2c86` (branch looped-qwen35, "posmask: leaf 05 C6 — MRoPE text-only relaxation with sticky vision guard, MTP chain n_pos>=3 views")
**Build:** `~/git/posmask-eval/build` (CUDA sm_70, GNU 13.3.0, build 12331)
**Model:** `~/models/looped-omega0-vendorhead.gguf` (`qwen35_looped`, `nextn_predict_layers=1`, rope.dimension_sections=[11,11,10,0])
**Date of investigation:** 2026-12-04 22:00–23:30 UTC (crashes occurred 21:53 UTC during gate2a)

---

## 1. Cell status matrix (gate2a, from driver.out + on-disk .txt/.path/.log files)

CLI: `build/bin/llama-cli -m looped-omega0-vendorhead.gguf -ngl 999 -c 8192 -n 256 --temp 0 --seed 42 -fa on --single-turn -v --no-display-prompt --no-context-shift` (+ `--spec-type draft-mtp` for *mtp tags; `LLAMA_ATTN_POS_MASK_DISABLE=1` on off-cells, unset on on-cells; `GGML_CUDA_BATCH_INVARIANT=1` exported for all).

| tag (looped T / MTP per logs) | p0 | p1 | p2 | p3 |
|---|---|---|---|---|
| stock (T-none, no MTP) | identical | identical | identical | **off: completed (1064 B); on: SIGKILLed at startup (~3 s in, 2 B out, no .path) — UNVALIDATED** |
| T1 (looped T=1, **no MTP active**) | identical | identical | identical | identical |
| T2 (looped T=2, **no MTP active**) | identical | identical | identical | identical |
| T3 (looped T=3, **no MTP active**) | identical | identical | identical | identical |
| T3mtp (looped T=3 + draft-mtp) | identical | identical | **off: completed (2141 B, draft_n=242 accepted=133); on: SIGSEGV at byte 1399 (predicted_n=94/256)** | not run (set -e abort) |
| T1mtp (looped T=1 + draft-mtp) | **off: completed (1540 B); on: SIGSEGV at byte 1098 (predicted_n=34/256)** | not run | not run | not run |
| T2mtp (looped T=2 + draft-mtp) | identical | identical | identical | identical |

Notes:
- "identical" = byte-identical off vs on stream **and** `posmask on` recorded in `.path` (ON path active, no dense fallback).
- The gate script's header always prints "mtp" (`${MTP:+mtp}` with `MTP=0` is non-empty — bash quoting bug in the header line only; actual flags verified from per-cell logs: `speculative.types":"none,draft-mtp"` present only in T*mtp tags).
- Both crashed ON cells: the truncated `.on.txt` is a **byte-exact prefix** of the completed `.off.txt` (`cmp -n 1399/1098` clean) — no output corruption before the fault, and the parent's "prefix-DIFFERS" note for T1mtp p0 was wrong (earlier naive `diff` included trailing timing lines; `head -c 1098 off | cmp - on` → rc=0).
- `ws53-gate2b` (fa-off cells): all 8 identical, unaffected.
- stock p3 SIGKILL: kernel journal for 21:49 shows **no** OOM-killer or segfault entry; host had 42 GB available; process `52810` reported `Killed` by bash. Cause unresolved (external SIGKILL — likely a stray cleanup/watchdog; low priority per task scope). It was a different signal (SIGKILL) and different code path than the two SIGSEGVs below.

## 2. Kernel fault records — all five captured SIGSEGVs are the same instruction

`journalctl -k` (identical `Code:` bytes on every event, faulting opcode marked `<8b> 87 90 00 00 00`):

```
Dec 04 21:53:45 kernel: llama-cli[54583]: segfault at 779313873010 ip 00007793826d28a4 ... error 4 in libllama.so.0.7.0[7793824c1000+320000]   (gate2a T3mtp p2 on)
Dec 04 21:53:58 kernel: llama-cli[54684]: segfault at 72ed4fd54010 ip 000072edda2d28a4 ... error 4 in libllama.so.0.7.0[72edda0c1000+320000]   (gate2a T1mtp p0 on)
Dec 04 22:20:00 kernel: llama-cli[64698]: segfault at 74e3d7b15030 ip 000074e460ed28a4 ... error 4 ... (repro stress iter 14)
Dec 04 22:21:27 kernel: llama-cli[65138]: segfault at 7054b7b14000 ip 00007055406d28a4 ... error 4 ... (repro stress iter 22)
Dec 04 23:23:57 kernel: llama-cli[80177]: segfault at 7e5e33bd6030 ip 00007e5ea2ad28a4 ... error 4 ... (repro vlog iter 19)
```

`ip - vma_base = 0x2118a4` in **all five** events (file-offset mapping; true symbol vaddr = 0xc1000 + 0x2118a4 = `0x2d28a4`). `error 4` = user-mode read of a not-present page. Faulting instruction (and the entire function):

```
00000000002d28a0 <_ZNK22llama_kv_cache_context8get_n_kvEv>:
  2d28a0: endbr64
  2d28a4: mov 0x90(%rdi),%eax   <-- FAULT: %rdi = the llama_kv_cache_context* (`this`/mctx) is invalid
  2d28aa: ret
```

## 3. Reproduction

**Recipe (original crashing cell, exact):**
```bash
cd ~/git/posmask-eval
env -u LLAMA_ATTN_POS_MASK_DISABLE CUDA_VISIBLE_DEVICES=0 GGML_CUDA_BATCH_INVARIANT=1 LLAMA_LOOPED_PASSES=3 \
  build/bin/llama-cli -m ~/models/looped-omega0-vendorhead.gguf -p 'def solve(n):' \
  -ngl 999 -c 8192 -n 256 --temp 0 --seed 42 -fa on --single-turn --no-display-prompt \
  --no-context-shift --spec-type draft-mtp [-v]
```
(gate2a used `-v`; crash occurs with and without it.)

**Results — the crash IS reproducible but NOT deterministic.** Same recipe, repeated back-to-back on the same GPU (only one of my llama processes at a time; GPU0 verified free of compute apps before each launch; a user-owned 18 GB llama-server started on GPU0 at 22:27, *after* all the crashes below, and never co-existed with a crash; no foreign process was ever killed):

| arm | config | crashes / runs |
|---|---|---|
| r1, r2 | exact recipe, -v, BI=1, T=3, mtp, posmask-on | 0 / 2 |
| r3 | same, no -v | 0 / 1 |
| **stress30** | same, **no -v**, BI=1 | **2 / 30** (iters 14, 22) |
| **vlog** | same, **-v**, BI=1 | **1 / 40** (iter 19; its -v log tail = same `yield_to_que / decline task` mid-generation signature, task id 107) |
| **gdb4** (under cuda-gdb) | same, no -v, BI=1 | **1 / 21** (iter 21) |
| poff | same but `LLAMA_ATTN_POS_MASK_DISABLE=1` | 0 / 25 |
| noreuse | same posmask-on but `LLAMA_GRAPH_REUSE_DISABLE=1` | 0 / 25 |
| nobi | same posmask-on, **BI unset** | 0 / 20 |

Overall: **4/94 posmask-on + draft-mtp + BI=1 + graph-reuse runs segfaulted (~4 %); 0/70 control runs crashed in any arm** (posmask-off, reuse-disabled, or BI-off). `ulimit -c` was 0 and `core_pattern` pipes to apport; `/var/crash/` stayed empty → no cores; the cuda-gdb live backtrace below substitutes.

## 4. Backtrace (cuda-gdb, CRASH.out: `~/llm-benchmarks/results/ws53-repro/gdb4/CRASH.out`)

```
Thread 8 "llama-cli" received signal SIGSEGV, Segmentation fault.
0x00007ffff5ed28a4 in llama_kv_cache_context::get_n_kv() const () from .../build/bin/libllama.so.0
#0  llama_kv_cache_context::get_n_kv() const
#1  llm_graph_input_posmask::can_reuse(llm_graph_params const&)
#2  llm_graph_result::can_reuse(llm_graph_params const&)
#3  llama_context::process_ubatch(llama_ubatch const&, llm_graph_type, llama_memory_context_i*, ggml_status&)
#4  llama_context::decode(llama_batch_ext const&)
#5  server_context_impl::decode(int&, int)::{lambda()#2}::_M_invoke   [libllama-server-impl.so]
#6  server_queue::yield_to_queue(std::function<void ()>&&)
#7  server_context_impl::decode(int&, int)
#8  server_context_impl::update_slots()
#9  server_queue::start_loop(long)
#10 server_run(...)  #11 llama_server(...)  #12 cli_server::start lambda thread
=> mov 0x90(%rdi),%eax
rdi 0x7ffb77b0df80   (invalid mctx pointer; +0x90 on not-present page)
rbx 0x7fff9c9a0f10
```

Faulting call site in `llm_graph_input_posmask::can_reuse` (disasm `0x2b2c10`): loads `rdi = [params+0xaef0]` (i.e. `params.mctx`), stores it to `this->mctx`, then `call get_n_kv` — this is **C6's new first line** at `src/llama-graph.cpp:99`:
```cpp
res &= self_kpos && self_kpos->ne[0] == mctx->get_n_kv();   // mctx from params, wild -> fault
```

## 5. Root-cause assessment

- Fault = **invalid `llama_kv_cache_context*`** dereferenced during the graph **reuse** check, only on the **posmask-on + draft-mtp** path (`llm_graph_input_posmask::can_reuse`, the C6-added input). With graph reuse disabled (0/25) or posmask off (0/25 — the dense-path `llm_graph_input_attn_kv::can_reuse` performs the same `mctx->get_n_kv()` through `can_reuse_kq_mask` but never faulted in these arms), the crash disappears.
- The suspect path named in the task is confirmed as the fault site: `src/models/qwen35.cpp:1127-1152` (`pm_chain = pm != nullptr && (n_pos == 1 || n_pos >= 3)` MTP chain kpos/qpos row-offset views) is what makes the **MTP chain graph carry a `llm_graph_input_posmask`**, and those chain graphs are exactly what `llama_context::decode` caches and swaps per batch-shape via `mtp_chain_entry` (`src/llama-context.cpp:2468-2473`): `std::swap(sched/gf_res_prev/gf_res_prev_active, chain_e->...)`. The posmask input object persists across decodes inside `mtp_chain_cache`, holding a captured `const llama_kv_cache_context * mctx` (set in the `can_reuse` line 95 `this->mctx = mctx` and in the ctor). `llama_kv_cache_context` objects are short-lived per-decode pool objects — the "epoch hazard" the code already documents for kpos contents at `src/llama-kv-cache.cpp:1368-1371` ("kpos is re-uploaded each set_input so a reused graph never sees positions frozen at fill time (C4 epoch hazard)").
- The nondeterminism (~4 %) with everything else fixed (greedy, seed 42, batch-invariant kernels, single process, byte-identical output when it *doesn't* crash) points to a **lifetime race on the memory-context pointer in the MTP-chain reuse path**: the wild `params.mctx`/captured mctx window opens only when the async worker thread (`server_queue::yield_to_queue` frames #5-#9 — llama-cli runs the embedded server) does the reuse check while the chain entry / kv-cache context is being recycled under load. Draft acceptance history (crash mid-draft: last log lines are `spec draft_impl … gen = 2` / `generate_draft: … #draft=2, pos_next=149`) — i.e. right at the boundary where the next chain-step ubatch reuses the cached graph.
- NOT required for the crash: `-v` (crashed with and without), a specific T (both T=1 and T=3 crashed; T=2 was 4/4 clean but n is small), GPU contention (crashes on clean GPU0), specific prompt (both `def solve(n):` and `The quick brown fox jumps` crashed).
- **Required combo (best-effort bisect): posmask ON + `--spec-type draft-mtp` + graph reuse enabled + `GGML_CUDA_BATCH_INVARIANT=1`** (removing any one of the four gave 0/20–0/25). Caveats: no stress arm for stock(no-looped)+mtp+posmask-on (gate2a stock was MTP-off due to the header bug — all looped T∈{1,2,3} non-MTP cells passed 12/12); `LLAMA_LOOPED_PASSES` presence was not A/B'd against non-looped mtp under stress. BI=1's necessity may be statistical (~4 % rate vs 0/20 — could also just be slower/rarer kernel routing) — worth one more 30-run arm at BI-off if certainty is needed.
- `posmask off: <reason>` lines: **none** appear in any crash log (`grep -ohE 'posmask off.{0,80}'` empty for both gate2a crash logs); last path marker before each fault is `build_attn_inp_posmask_impl: posmask on` — the ON path was active and steady (no dense-fallback decline, no decline-reason lines) right up to the segfault.

## 6. Suggested next step (no source was modified — read-only investigation)

Instrument or fix at `src/llama-graph.cpp:92-104`: the C6 `can_reuse` is the only posmask-input deref of the *fresh* `params.mctx` before validating it against the graph the input was built for; compare how `llm_graph_input_attn_kv::can_reuse` (line 807) survives the same deref (it runs in the 0/25 posmask-off arm), and audit `mtp_chain_entry`'s cached `llm_graph_result` inputs against kv-context pool recycling (the C4 epoch-hazard pattern) — e.g. have posmask `can_reuse` verify identity/epoch of its captured mctx instead of dereferencing, or invalidate `mtp_chain_cache` when kv contexts are rebuilt (`llama-context.cpp:796` clears it on KV size change; a chain entry can still outlive its `mctx`).

## 7. Artifact paths

- Original cells/logs: `socrates:~/llm-benchmarks/results/ws53-*.txt[.log|.path]`, driver: `ws53-gate2a-driver.out`
- Repro runs: `socrates:~/llm-benchmarks/results/ws53-repro/` (`stress30.out`, `queue4.out`, `queue5.out`, `stress_14/22.log` (0 B — crash before flush), `vlog_19.log` tail, `gdb4/CRASH.out` = full backtrace)
- This report: `/Users/caimlas/loopedqwen-ws53-crash-notes.md` (Mac) + `socrates:~/llm-benchmarks/results/ws53-crash-notes.md`
