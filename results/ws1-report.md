# WS1 — LoopedQwen MTP 0% draft acceptance: root cause + fix

**Verdict: (A) converter/wiring bug — and specifically THREE bugs in the MTP overlay of
`tools/loopedqwen-convert/convert_looped_qwen35.py`.**
The trunk is fine, the looped port is fine, and the invocation is fine. Every failure
reproduces with the *vendor* trunk; every configuration with a corrected head accepts
drafts.

Host: socrates, V100 32 GB (index 0, exclusively mine), CUDA 12.0 sm_70, repo
`~/git/bhodgens-llama.cpp` @ a2d2e4608. Raw logs: `~/llm-benchmarks/results/ws1-*.log`.

---

## 1. Acceptance numbers (real, V100, greedy, -n 64, same prompt and flags)

Prompt (identical everywhere):
`def add(a: int, b: int) -> int:\n    """Return the sum of two integers."""\n`
Flags (vendor preset, `presets/llama.cpp/mtp-cuda.json`):
`-ngl 99 -fa on -c 4096 -np 1 --spec-type draft-mtp --spec-draft-n-min 0 --spec-draft-n-max 3 --spec-draft-p-min 0.1 -n 64 --temp 0 --top-k 1 -st`

| # | Trunk | Head | gen drafts | acc drafts | gen tokens | **acc tokens** | **rate** | acc/pos |
|---|-------|------|-----------|-----------|-----------|---------------|---------|---------|
| 0 | vendor `-mtp.gguf` (stock trunk) | vendor | 21 | 17 | 63 | **41** | **65.1 %** | 0.810 / 0.619 / 0.524 |
| 1 | stock `Bonsai-PTQ1_0-stock.gguf` | **ours (original converter)** | 62 | **0** | 183 | **0** | **0.0 %** | — |
| 2 | looped T=1 (`bonsai-looped-f32.gguf`) | vendor | 20 | 20 | 58 | **43** | **74.1 %** | 1.000 / 0.700 / 0.450 |
| 3 | stock | **ours (corrected)** | 27 | 22 | 78 | **35** | **44.9 %** | 0.815 / 0.296 / 0.185 |
| 4 | looped T=1 | **ours (corrected, reconverted)** | 21 | 21 | 61 | **42** | **68.9 %** | 1.000 / 0.619 / 0.381 |

Logs: `ws1-vendor-baseline.log`, `ws1-leg-i-stock-ourhead.log`, `ws1-leg-ii-looped-vendorhead2.log`,
`ws1-fixedhead-stock.log`, `ws1-converter-fixed-t1.log`.

Note: row 2's head is the vendor head **minus `nextn.shared_head_norm`** (14 of 15 tensors) — the
looped loader cannot consume that tensor yet (§6), so it was skipped rather than left to fail the
load. Row 0 and row 3 use the full 15-tensor head.

Exit criterion met: acceptance > 0 in four configurations. Failing configurations:
**row 1 only** (our original head, on any trunk — 0/183).

What the bisect says:

* Row 1 = 0 % on the *vendor's own* trunk, while row 0 = 65 % on the same trunk ⇒ **the
  head tensors we wrote are wrong**, not the trunk, not the spec path.
* Row 2 = 74 % ⇒ **the looped trunk transfers perfectly**; T=1 is a drop-in replacement.
  So (B) trunk/weights mismatch is dead.
* Row 0 > 0 with the stock preset ⇒ **the draft-mtp invocation is correct**. (C) is dead.
* Rows 3–4 ⇒ the corrected converter recovers acceptance on both trunks.

---

## 2. Step 0 — binary sanity (no rebuild needed)

* `build-cuda/bin/llama-server` is 17 888 bytes because this tree builds split binaries:
  the real code is `libllama-server-impl.so` next to it. `ldd` resolves every dependency
  (`libllama-server-impl.so`, `libllama-common.so.0`, `libllama.so.0`, `libggml-cuda.so.0`,
  `libcudart.so.12`, `libcublas.so.12` …). `llama-cli` is 1 459 416 bytes + `libllama-cli-impl.so`.
* `llama-cli --version` → `version: 0.7.0-dev (build 12275, commit dc850d71e)`.
* `--spec-type` lists `draft-mtp` (`--help` line 405; registered in `common/speculative.cpp:176`).
  Baseline row 0 proves the path end-to-end, so nothing was rebuilt.

## 3. Step 1 — assets

| file | bytes | sha256 |
|---|---|---|
| `~/models/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf` | 6 232 818 944 | `e0fc5f3d47b9c926d52677d303b19df356a2376614b3e1cb9973865fc04ca431` ✅ matches |
| `~/models/mtp-cuda.json` | 14 471 | preset, byte-downloaded for the flag values above |

Downloaded with `curl` only; nothing installed.

## 4. Step 3 — is an external MTP head file supported? **No.**

The draft context shares the *target model's* weights; there is no head-file argument.

* `common/common.cpp:1747` — `mparams.load_mtp = params.load_mtp || (spec types contains draft-mtp)`
  is set on the **target** model params.
* `common/common.cpp:1281` — `/*.shares_model =*/ !has_draft, // an MTP context runs on the
  weights of the main model`.
* `common/speculative.cpp:4287` — logs `creating MTP draft context against the target model '<path>'`;
  `:4219` sets `cparams.ctx_type = LLAMA_CONTEXT_TYPE_MTP` on that same model.
* `common/speculative.cpp:4358` — the MTP impl is only enabled when `params.draft.ctx_dft != nullptr`,
  and `ctx_dft` is the MTP context of the target model (above).
* `--model-draft/-md` is a *different* mechanism (separate draft model); `tools/imatrix/imatrix.cpp:1950`
  states draft-mtp is the only type that does not take `-md`.

⇒ **Combined GGUFs must be built offline.** Done with `gguf-py` (ReaderField.contents is a
method, tensor shape is reversed vs numpy, `add_array` rejects numpy arrays — hence plain
lists/`add_key_value`). Helper used: `/tmp/ws1_make_combined.py` (kept on socrates).

## 5. Steps 4/5 — the head tensor diff, tensor by tensor

Vendor head lives at **blk.64** with `qwen35.block_count = 65` + `qwen35.nextn_predict_layers = 1`
(15 tensors). Ours lives at **blk.112** (`nl = 64 + (T_max-1)*16 = 112`, correct for the
looped slot expansion) but has only **14** tensors.

Full tensor dumps: `~/llm-benchmarks/results/ws1-vendor.tsv`, `ws1-stock.tsv`, `ws1-looped.tsv`.

| vendor `blk.64.*` | shape | ours `blk.112.*` | verdict |
|---|---|---|---|
| `nextn.eh_proj` | [10240,5120] | present | name/shape ok |
| `nextn.enorm` | [5120] | ← **`mtp.norm`** | **WRONG SOURCE** |
| `nextn.hnorm` | [5120] | ← `mtp.pre_fc_norm_hidden` | ok |
| `nextn.shared_head_norm` | [5120] | **absent** | **MISSING** (`mtp.norm`, sparse col) |
| `attn_q` / `attn_k` / `attn_v` / `attn_output` | [5120,12288] / [5120,1024] / [5120,1024] / [6144,5120] | present | shape ok, **layout transposed** |
| `ffn_gate` / `ffn_up` / `ffn_down` | [5120,17408] / [5120,17408] / [17408,5120] | present | shape ok, **layout transposed** |
| `attn_q_norm` / `attn_k_norm` / `attn_norm` / `post_attention_norm` | [256]/[256]/[5120]/[5120] | present | ok |

Norms are identifiable by correlation against the three sidecar norms (measured, full vectors):

```
vendor blk.64.nextn.enorm             corr +1.0000  with mtp.pre_fc_norm_embedding   (corr -0.27 with mtp.norm)
vendor blk.64.nextn.hnorm             corr +0.9999  with mtp.pre_fc_norm_hidden
vendor blk.64.nextn.shared_head_norm  corr +0.9995  with mtp.norm
```
So the mapper had `mtp.norm → enorm` (wrong: `enorm` is the *embedding* pre-norm) and dropped
the real `shared_head_norm` entirely (`mtp: no mapping for mtp.pre_fc_norm_embedding.weight`).

Where it bites in the graph (`src/models/qwen35.cpp:706+`, `graph_mtp`):
`e_norm = build_norm(tok_embd, layer.nextn.enorm)` is concatenated with `h_norm` and fed to
`eh_proj`, and `head_norm_w = layer.nextn.shared_head_norm ? … : model.output_norm`.
With the wrong `enorm` **and** the missing head norm, every draft logit is garbage → 0 %
acceptance while still logging candidate probabilities. Exactly the observed symptom.

### The layout bug

`load_bf16_raw()` returned a **ne-ordered** view (`reshape(shape[::-1])`) and the loop then did
`np.ascontiguousarray(arr.T)` for every `hf_layout` tensor, while `add_tensor_info` *already*
reverses the python shape into ne. Net effect: each head matrix was stored transposed.
Measurement on `eh_proj` (ne order, both 10240×5120): `corr(ours, vendor) = 0.000`,
`corr(oursᵀ, vendor) = +0.151`, `corr(vendor, sidecar_flat) = −0.000`. (Per-tensor correlation
of these head matrices against the Q4_0 vendor copy is not a clean identity test — note the
vendor heads are **not** in `prism.hadamard.weight_names` (0 of 401) yet correlate ~0 with the
sidecar either way — so the *acceptance experiments* are the discriminator: same names, only
layout changed, 0/183 → 35/78.)

## 6. The fix (committed)

Branch `ws1-mtp-map`, commit `ebd792afd`, **only** `tools/loopedqwen-convert/convert_looped_qwen35.py`,
not pushed. Tree left checked out on `ws1-mtp-map`; `git status` clean.

* `convert_looped_qwen35.py:56-60` — `load_bf16_raw` keeps the safetensors shape instead of
  reshaping to reversed dims.
* `convert_looped_qwen35.py:251-254` — no `.T` for HF-layout tensors (flat order already
  matches ggml ne order).
* `convert_looped_qwen35.py:206-216` — `MTP_MAP`: `mtp.pre_fc_norm_embedding → nextn.enorm`,
  `mtp.pre_fc_norm_hidden → nextn.hnorm`, `mtp.norm → nextn.shared_head_norm`.
* `convert_looped_qwen35.py:231` + `:240-242` — `MTP_SHARED_HEAD_NORM = False` switch and its
  skip guard; see next section.

Re-converted: `~/models/bonsai-looped-f32-mtpfixed.gguf` (7 938 461 664 B, 14/15 head tensors,
`mtp: shared_head_norm skipped`, `nextn tensors: 15 (present)` in the self-check). Its blk.112
head is **byte-identical, 14/14**, to the independently built `head-fixed.gguf` that produced
rows 3 and 4 (`ws1_cmp_files.py` output). Row 4 is that file, run end-to-end.

### One required src follow-up (not mine to make)

`src/models/qwen35-looped.cpp:348-350` creates `eh_proj/enorm/hnorm` but **not**
`shared_head_norm`. Emitting the tensor today is fatal: `src/llama-model-loader.cpp:1423`
throws `wrong number of tensors; expected N, got N-1` (verified — the 15-tensor looped file
would not load). Fix is one line after `:350`, mirroring `src/models/qwen35.cpp:121`:

```cpp
layer.nextn.shared_head_norm = create_tensor(ml,
        tn(LLM_TENSOR_NEXTN_SHARED_HEAD_NORM, "weight", il), { n_embd },
        TENSOR_NOT_REQUIRED);
```
Then flip `MTP_SHARED_HEAD_NORM = True` in the converter. Without it the graph falls back to
`model.output_norm` and still accepts ~69 % (row 4), so this is a quality item, not a blocker.

## 7. What to do next, in order

1. Land the one-line `shared_head_norm` create in `src/models/qwen35-looped.cpp` (after :350,
   `TENSOR_NOT_REQUIRED` so pre-fix GGUFs keep loading), flip `MTP_SHARED_HEAD_NORM = True`,
   reconvert, re-run row 4. Expect a small gain at depth 2–3.
2. Re-run T=2 and T=3 (`LLAMA_LOOPED_PASSES=2/3`) on `bonsai-looped-f32-mtpfixed.gguf` to
   confirm acceptance scales with T (was 0/26, 0/46 before).
3. Measure speed, not just acceptance: rows 3–4 draft at 165–240 ms vs 84 ms for the vendor
   file — `dur(b,g,a)` shows the looped trunk's draft context is far slower per call. Check
   `LLAMA_MTP_KV_ONLY` / chained drafts (`LLAMA_MTP_CHAIN=1`) before claiming a 1.5× speedup.
4. Seed/RMSNorm sanity: rows 3–4 accept 100 % of drafts at position 0 but decay faster at
   depth 2–3 than the vendor head (0.62/0.38 vs 0.70/0.45 on the same trunk) — revisit once
   (1) lands; if it persists, compare `mtp.norm` vs `output_norm` fallback numerically.
5. Optional: quantize the head to Q4_0 like the vendor (ours is F32, +1.68 GB) and keep the
   `prism.hadamard.*` metadata untouched (head tensors are correctly absent from the list).

## 8. Artifacts on socrates (disk was at 96 % before; now 99 %, 33 GB free)

| path | size | what |
|---|---|---|
| `~/models/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf` | 6.2 GB | vendor trunk+head (sha verified) |
| `~/models/bonsai-looped-f32-mtpfixed.gguf` | 7.9 GB | **reconverted with the fix** ← use this |
| `~/models/bonsai-looped-f32.gguf` | 7.9 GB | original (broken head), untouched |
| `~/models/stock-plus-ourhead.gguf` | 7.7 GB | bisect leg (i) |
| `~/models/looped-plus-vendorhead2.gguf` | 6.5 GB | bisect leg (ii) |
| `~/models/stock-plus-fixedhead.gguf` | 7.7 GB | corrected head on vendor trunk (row 3) |
| `~/models/looped-plus-fixedhead.gguf` | 7.9 GB | corrected head on looped trunk (row 4, duplicate of the reconvert) |
| `~/models/head-fixed.gguf` | 1.7 GB | validated 15-tensor head overlay |
| `~/llm-benchmarks/results/ws1-*` | — | all logs + tensor dumps (`ws1-vendor.tsv` etc.) |

`stock-plus-ourhead.gguf`, `looped-plus-vendorhead2.gguf`, `stock-plus-fixedhead.gguf`,
`looped-plus-fixedhead.gguf` can be deleted (≈30 GB) now that the numbers are recorded;
`Bonsai-PTQ1_0-stock.gguf` and `bonsai-looped-f32.gguf` are originals — keep.
