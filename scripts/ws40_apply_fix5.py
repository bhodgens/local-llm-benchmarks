import sys
p = "/home/caimlas/git/bhodgens-llama.cpp/src/llama-memory-recurrent.cpp"
s = open(p).read()

anchor = """    if (n_rs_seq != 0) {
        set_rs_idx(seq_id, 0);
    }
}
"""
if s.count(anchor) != 1:
    print("anchor count", s.count(anchor)); sys.exit(1)

new = """    if (n_rs_seq != 0) {
        set_rs_idx(seq_id, 0);

        // WS40 cross-request contamination: a restore defines the sequence state as plane 0 (rs_idx is
        // forced to 0 and only the logical row travels in the blob). Snapshot planes 1..n_rs_seq are
        // NOT part of the blob - whatever the previous occupant of these rows left there (a walled
        // generation's NaN speculation state) is live garbage that the next rollback read (set_rs_idx(k)
        // on a speculative reject) would pull into the graph, poisoning logits to NaN for the whole new
        // request. Zero the un-restored planes after every successful read.
        if (!hparams.no_alloc) {
            for (size_t il = 0; il < r_l.size(); ++il) {
                if (r_l[il] != nullptr) {
                    const size_t rb = ggml_row_size(r_l[il]->type, hparams.n_embd_r());
                    ggml_backend_tensor_memset(r_l[il], 0, (size_t) size * rb, (size_t) n_rs_seq * size * rb);
                }
                if (s_l[il] != nullptr) {
                    const size_t sb = ggml_row_size(s_l[il]->type, hparams.n_embd_s());
                    const uint32_t planes_s = rpl ? 2 : 1 + n_rs_seq; // replay: plane 1 is the record bank (restored)
                    if (planes_s > 1) {
                        ggml_backend_tensor_memset(s_l[il], 0, (size_t) size * sb, (size_t) (planes_s - 1) * size * sb);
                    }
                }
                if (p_l[il] != nullptr) {
                    const size_t pb = ggml_row_size(p_l[il]->type, hparams.ple_conv_state());
                    ggml_backend_tensor_memset(p_l[il], 0, (size_t) size * pb, (size_t) n_rs_seq * size * pb);
                }
            }
        }
    }
}
"""
s = s.replace(anchor, new)
open(p, "w").write(s)
print("PATCHED state_read planes")
