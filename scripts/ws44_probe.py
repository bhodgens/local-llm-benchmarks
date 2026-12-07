#!/usr/bin/env python3
"""WS44 probe (temporary, NOT for commit): where does T=2 MTP poison survive the rm_all wipe?

Env-gated LLAMA_WS44_PROBE=1. Adds:
 - rm_all SKIP/DID log (tail cell state at wipe)
 - full-cell non-finite scan at rm_all pre/post and at request start (find_slot with pos0)
"""
import sys

C = "/home/caimlas/git/bhodgens-llama.cpp/src/llama-memory-recurrent.cpp"
H = "/home/caimlas/git/bhodgens-llama.cpp/src/llama-memory-recurrent.h"

src = open(C).read()

HELPER = '''
// WS44 probe (temporary): scan all cells/planes for non-finite f32 lanes.
void llama_memory_recurrent::ws44_probe(const char * where) const {
    static const bool on = getenv("LLAMA_WS44_PROBE") != nullptr;
    if (!on || hparams.no_alloc) {
        return;
    }
    const uint32_t n_planes = 1 + n_rs_seq;
    int total = 0;
    char line[512];
    for (uint32_t c = 0; c < size; ++c) {
        for (size_t il = 0; il < r_l.size(); ++il) {
            long nr = 0, ns = 0, np = 0;
            if (r_l[il] != nullptr) {
                const size_t rb = ggml_row_size(r_l[il]->type, hparams.n_embd_r());
                std::vector<float> buf(rb / sizeof(float));
                for (uint32_t p = 0; p < n_planes; ++p) {
                    ggml_backend_tensor_get(r_l[il], buf.data(), (size_t)(p*size + c)*rb, rb);
                    for (float v : buf) if (!std::isfinite(v)) ++nr;
                }
            }
            if (s_l[il] != nullptr) {
                const size_t sb = ggml_row_size(s_l[il]->type, hparams.n_embd_s());
                std::vector<float> buf(sb / sizeof(float));
                for (uint32_t p = 0; p < (rpl ? 2u : n_planes); ++p) {
                    ggml_backend_tensor_get(s_l[il], buf.data(), (size_t)(p*size + c)*sb, sb);
                    for (float v : buf) if (!std::isfinite(v)) ++ns;
                }
            }
            if (p_l[il] != nullptr) {
                const size_t pb = ggml_row_size(p_l[il]->type, hparams.ple_conv_state());
                std::vector<float> buf(pb / sizeof(float));
                for (uint32_t p = 0; p < n_planes; ++p) {
                    ggml_backend_tensor_get(p_l[il], buf.data(), (size_t)(p*size + c)*pb, pb);
                    for (float v : buf) if (!std::isfinite(v)) ++np;
                }
            }
            if (nr || ns || np) {
                snprintf(line, sizeof(line), "WS44PROBE %s nlayer=%d cell=%u il=%zu r=%ld s=%ld p=%ld\\n",
                        where, (int) r_l.size(), c, il, nr, ns, np);
                LLAMA_LOG_ERROR("%s", line);
                ++total;
                if (total > 40) { LLAMA_LOG_ERROR("WS44PROBE %s ...truncated\\n", where); return; }
            }
        }
    }
    LLAMA_LOG_ERROR("WS44PROBE %s done n_dirty_lines=%d (nlayer=%d size=%u planes=%u)\\n",
            where, total, (int) r_l.size(), size, n_planes);
}
'''

anchor = "bool llama_memory_recurrent::seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {"
if src.count(anchor) != 1:
    print("FAIL seq_rm anchor"); sys.exit(1)
src = src.replace(anchor, HELPER + "\n" + anchor)

OLD_RMW = '''        if (!hparams.no_alloc && !is_empty()) {
            const uint32_t n_planes = 1 + n_rs_seq;'''
NEW_RMW = '''        if (!hparams.no_alloc && !is_empty()) {
            const int32_t probe_tail = seq_id >= 0 ? cells[seq_id].tail : -2;
            LLAMA_LOG_ERROR("WS44PROBE rm_all enter seq=%d tail=%d nlayer=%d size=%u\\n",
                    (int) seq_id, (int) probe_tail, (int) r_l.size(), size);
            ws44_probe("rm_all_pre");
            const uint32_t n_planes = 1 + n_rs_seq;'''
if src.count(OLD_RMW) != 1:
    print("FAIL rmw anchor"); sys.exit(1)
src = src.replace(OLD_RMW, NEW_RMW)

# log skip vs did at the tail-only zeroing site
OLD_TAIL = '''            if (seq_id >= 0) {
                const int32_t cell = cells[seq_id].tail;
                // only erase a cell that the sequence owns exclusively (shared cells stay)
                if (cell >= 0 && cells[cell].seq_id.size() == 1) {
                    zero_cell_rows((uint32_t) cell);
                }
            } else {'''
NEW_TAIL = '''            if (seq_id >= 0) {
                const int32_t cell = cells[seq_id].tail;
                // only erase a cell that the sequence owns exclusively (shared cells stay)
                if (cell >= 0 && cells[cell].seq_id.size() == 1) {
                    LLAMA_LOG_ERROR("WS44PROBE rm_all DID memset seq=%d cell=%d nseq=%u\\n",
                            (int) seq_id, (int) cell, (unsigned) cells[cell].seq_id.size());
                    zero_cell_rows((uint32_t) cell);
                } else {
                    LLAMA_LOG_ERROR("WS44PROBE rm_all SKIP memset seq=%d cell=%d nseq=%u\\n",
                            (int) seq_id, (int) cell,
                            cell >= 0 ? (unsigned) cells[cell].seq_id.size() : 0u);
                }
            } else {'''
if src.count(OLD_TAIL) != 1:
    print("FAIL tail anchor"); sys.exit(1)
src = src.replace(OLD_TAIL, NEW_TAIL)

# post-memset scan: end of rm_all memset block (right after the else-for loop closes)
OLD_END = '''                for (uint32_t i = 0; i < size; ++i) {
                    if (!cells[i].is_empty()) {
                        zero_cell_rows(i);
                    }
                }
            }
        }
    }'''
NEW_END = '''                for (uint32_t i = 0; i < size; ++i) {
                    if (!cells[i].is_empty()) {
                        zero_cell_rows(i);
                    }
                }
            }
            ws44_probe("rm_all_post");
        }
    }'''
if src.count(OLD_END) != 1:
    print("FAIL end anchor"); sys.exit(1)
src = src.replace(OLD_END, NEW_END)

# probe at find_slot entry, only for request-start batches (pos 0)
FS_ANCHOR = "bool llama_memory_recurrent::find_slot(const llama_ubatch & ubatch) {\n    const uint32_t n_seq_tokens = ubatch.n_seq_tokens;"
FS_NEW = "bool llama_memory_recurrent::find_slot(const llama_ubatch & ubatch) {\n    if (ubatch.n_seqs > 0 && ubatch.pos[0] == 0) { ws44_probe(\"find_slot_pos0\"); } // WS44 probe\n    const uint32_t n_seq_tokens = ubatch.n_seq_tokens;"
if src.count(FS_ANCHOR) != 1:
    print("FAIL find_slot anchor"); sys.exit(1)
src = src.replace(FS_ANCHOR, FS_NEW)

open(C, "w").write(src)

h = open(H).read()
hanchor = "class llama_memory_recurrent : public llama_memory_i {"
if h.count(hanchor) != 1:
    print("FAIL h anchor"); sys.exit(1)
h = h.replace(hanchor, hanchor + "\npublic: // WS44 probe (temporary)\n    void ws44_probe(const char * where) const;\nprivate:")
open(H, "w").write(h)

print("WS44 probe applied")
