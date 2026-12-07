#!/usr/bin/env python3
"""WS44 probe3 (temporary): expose ws44_probe via C API and call it at first_tok
to learn whether the rs cache is dirty by the time all-NaN logits appear."""
import sys

MR = "/home/caimlas/git/bhodgens-llama.cpp/src/llama-memory-recurrent.h"
MH = "/home/caimlas/git/bhodgens-llama.cpp/src/llama-memory-hybrid.h"
MHc = "/home/caimlas/git/bhodgens-llama.cpp/src/llama-memory-hybrid.cpp"
M  = "/home/caimlas/git/bhodgens-llama.cpp/src/llama-memory.h"
CX = "/home/caimlas/git/bhodgens-llama.cpp/src/llama-context.cpp"
CH = "/home/caimlas/git/bhodgens-llama.cpp/include/llama.h"
SV = "/home/caimlas/git/bhodgens-llama.cpp/tools/server/server-context.cpp"

def sub(path, old, new, count=1):
    src = open(path).read()
    if src.count(old) != count:
        print("FAIL %s: anchor count=%d\n%s" % (path, src.count(old), old[:80]))
        sys.exit(1)
    open(path, "w").write(src.replace(old, new))
    print("patched", path)

# 1) base interface: virtual no-op
sub(M,
"    virtual void state_read (llama_io_read_i  & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) = 0;",
"    virtual void state_read (llama_io_read_i  & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) = 0;\n\n    // WS44 probe (temporary)\n    virtual void ws44_probe(const char * where) const { (void) where; }")

# recurrent already declares ws44_probe in its header (probe1). make it override-compatible: it's 'public:' added — ensure 'const' matches. ok.

# 2) hybrid: forward to recr + attn (attn no-op for now)
sub(MH,
"    llama_memory_recurrent * get_mem_recr() const;",
"    llama_memory_recurrent * get_mem_recr() const;\n\n    void ws44_probe(const char * where) const override; // WS44 probe (temporary)")

sub(MHc,
"llama_kv_cache * llama_memory_hybrid::get_mem_attn() const {",
"void llama_memory_hybrid::ws44_probe(const char * where) const { // WS44 probe (temporary)\n    mem_recr->ws44_probe(where);\n}\n\nllama_kv_cache * llama_memory_hybrid::get_mem_attn() const {")

# 3) C API shim
sub(CX,
"size_t llama_state_seq_get_size(llama_context * ctx, llama_seq_id seq_id) {",
"void llama_ws44_probe(llama_context * ctx, const char * where) { // WS44 probe (temporary)\n    if (ctx && ctx->memory) {\n        ctx->memory->ws44_probe(where);\n    }\n}\n\nsize_t llama_state_seq_get_size(llama_context * ctx, llama_seq_id seq_id) {")

sub(CH,
"    LLAMA_API uint32_t llama_n_rs_seq   (const struct llama_context * ctx);",
"    LLAMA_API uint32_t llama_n_rs_seq   (const struct llama_context * ctx);\n\n    // WS44 probe (temporary)\n    LLAMA_API void llama_ws44_probe(llama_context * ctx, const char * where);")

# 4) server first_tok probe: scan caches too
sub(SV,
'''                SLT_INF(slot, "WS44PROBE first_tok task=%d tok=%d tgt_nf=%d(first=%d) dft_nf=%d(first=%d)\\n",
                        slot.task->id, (int) result.tok, nf_t, fd_t, nf_d, fd_d);''',
'''                SLT_INF(slot, "WS44PROBE first_tok task=%d tok=%d tgt_nf=%d(first=%d) dft_nf=%d(first=%d)\\n",
                        slot.task->id, (int) result.tok, nf_t, fd_t, nf_d, fd_d);
                llama_ws44_probe(slot.ctx_tgt, "at_first_tok");
                if (slot.ctx_dft) { llama_ws44_probe(slot.ctx_dft, "at_first_tok_dft"); }''')

print("probe3 applied")
