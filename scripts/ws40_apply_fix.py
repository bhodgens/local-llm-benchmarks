#!/usr/bin/env python3
"""WS40 fix: zero recurrent-state row DATA in seq_rm rm_all (cross-request NaN carrier)."""
import sys

path = "/home/caimlas/git/bhodgens-llama.cpp/src/llama-memory-recurrent.cpp"
src = open(path).read()

old = """    const bool rm_all = p0 == 0 && p1 == std::numeric_limits<llama_pos>::max();
    if (rm_all) {
        set_rs_idx(seq_id, 0);
        rpl_reset(seq_id);
    }
"""

new = """    const bool rm_all = p0 == 0 && p1 == std::numeric_limits<llama_pos>::max();
    if (rm_all) {
        set_rs_idx(seq_id, 0);
        rpl_reset(seq_id);

        // WS40 cross-request contamination: a metadata-only wipe leaves the row DATA intact, so
        // NaN/inf produced late in a removed request's generation survives into whatever sequence
        // reuses the row next - find_slot() points the fresh cell's src0 at the freed row, and the
        // build_rs() zeroing is multiplicative (ggml_scale_inplace), which cannot clear non-finite
        // values (0*NaN = NaN). Memset the removed sequence's rows across all snapshot planes at
        // the request-erase boundary. Without this, a walled generation (blown GDN state) poisons
        // every later request with a byte-identical degenerate stream, independent of its prompt.
        if (!hparams.no_alloc && !is_empty()) {
            const uint32_t n_planes = 1 + n_rs_seq;

            auto zero_cell_rows = [&](uint32_t cell) {
                for (size_t il = 0; il < r_l.size(); ++il) {
                    if (r_l[il] != nullptr) {
                        const size_t rb = ggml_row_size(r_l[il]->type, hparams.n_embd_r());
                        for (uint32_t p = 0; p < n_planes; ++p) {
                            ggml_backend_tensor_memset(r_l[il], 0, (size_t)(p*size + cell)*rb, rb);
                        }
                    }
                    if (s_l[il] != nullptr) {
                        const size_t sb    = ggml_row_size(s_l[il]->type, hparams.n_embd_s());
                        const uint32_t np_s = rpl ? 2 : n_planes; // replay mode: plane 0 + record bank
                        for (uint32_t p = 0; p < np_s; ++p) {
                            ggml_backend_tensor_memset(s_l[il], 0, (size_t)(p*size + cell)*sb, sb);
                        }
                    }
                    if (p_l[il] != nullptr) {
                        const size_t pb = ggml_row_size(p_l[il]->type, hparams.ple_conv_state());
                        for (uint32_t p = 0; p < n_planes; ++p) {
                            ggml_backend_tensor_memset(p_l[il], 0, (size_t)(p*size + cell)*pb, pb);
                        }
                    }
                }
            };

            if (seq_id >= 0) {
                const int32_t cell = cells[seq_id].tail;
                // only erase a cell that the sequence owns exclusively (shared cells stay)
                if (cell >= 0 && cells[cell].seq_id.size() == 1) {
                    zero_cell_rows((uint32_t) cell);
                }
            } else {
                for (uint32_t i = 0; i < size; ++i) {
                    if (!cells[i].is_empty()) {
                        zero_cell_rows(i);
                    }
                }
            }
        }
    }
"""

if src.count(old) != 1:
    print("ANCHOR NOT UNIQUE/FOUND: count=%d" % src.count(old)); sys.exit(1)
src = src.replace(old, new)
open(path, "w").write(src)
print("PATCHED", path)
