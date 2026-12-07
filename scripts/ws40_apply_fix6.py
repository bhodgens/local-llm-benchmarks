import sys
p = "/home/caimlas/git/bhodgens-llama.cpp/tools/server/server-context.cpp"
s = open(p).read()

anchor = """        ctx_tgt_seq_rm_type = common_context_can_seq_rm(ctx_tgt);
        if (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_NO) {
            SRV_WRN("%s", "speculative decoding not supported by this context\\n");
        }
"""
if s.count(anchor) != 1:
    print("anchor count", s.count(anchor)); sys.exit(1)

new = anchor + """
        // WS40: qwen35_looped + draft-mtp - context checkpoints carry stale recurrent rollback
        // planes across requests: a walled generation's NaN snapshot planes travel in the
        // PARTIAL_ONLY checkpoint blob and re-seed the next request's position-0 state, producing
        // byte-identical degenerate outputs from token 0. Proven: with checkpoints disabled the
        // exact poison sequence is clean (ws40 expI/fixM) while every in-memory sanitize variant
        // stayed poisoned. Disable checkpoint-based memory preservation for the looped arch; prefix
        // reuse falls back to the normal prompt-cache path.
        {
            char loop_key_buf[128] = {0};
            if (llama_model_meta_val_str(model.get(), "general.architecture", loop_key_buf, sizeof(loop_key_buf)) > 0
                    && std::string(loop_key_buf) == "qwen35_looped") {
                if (params_base.n_ctx_checkpoints > 0) {
                    SRV_WRN("%s", "context checkpoints disabled for qwen35_looped (cross-request state contamination, ws40)\\n");
                }
                params_base.n_ctx_checkpoints = 0;
            }
        }
"""
s = s.replace(anchor, new)
open(p, "w").write(s)
print("PATCHED server-context")
