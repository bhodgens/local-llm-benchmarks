#!/usr/bin/env python3
"""WS44 probe2 (temporary): at first generated token of each request, report
non-finite logits count for ctx_tgt and ctx_dft. Identifies which context is
poisoned when a pos-0 '3'-stream is produced despite clean recurrent state."""
import sys

P = "/home/caimlas/git/bhodgens-llama.cpp/tools/server/server-context.cpp"
src = open(P).read()

anchor = '''    bool process_token(completion_token_output & result, server_slot & slot) {
        // remember which tokens were sampled - used for repetition penalties during sampling
        const std::string token_str = result.text_to_send;'''
if src.count(anchor) != 1:
    print("FAIL anchor"); sys.exit(1)

probe = '''    bool process_token(completion_token_output & result, server_slot & slot) {
        { // WS44 probe (temporary): first-token logits finiteness per ctx
            static const bool ws44_on = getenv("LLAMA_WS44_PROBE") != nullptr;
            if (ws44_on && slot.generated.text.empty() && slot.task) {
                auto scan = [](llama_context * ctx, int & nf, int & first) {
                    nf = 0; first = -1;
                    if (!ctx) { return; }
                    const float * lt = llama_get_logits(ctx);
                    if (!lt) { return; }
                    const int nv = llama_model_n_vocab(llama_get_model(ctx));
                    for (int i = 0; i < nv; ++i) {
                        if (!std::isfinite(lt[i])) { if (first < 0) first = i; ++nf; }
                    }
                };
                int nf_t, fd_t, nf_d, fd_d;
                scan(slot.ctx_tgt, nf_t, fd_t);
                scan(slot.ctx_dft, nf_d, fd_d);
                SLT_INF(slot, "WS44PROBE first_tok task=%d tok=%d tgt_nf=%d(first=%d) dft_nf=%d(first=%d)\\n",
                        slot.task->id, (int) result.tok, nf_t, fd_t, nf_d, fd_d);
            }
        }
        // remember which tokens were sampled - used for repetition penalties during sampling
        const std::string token_str = result.text_to_send;'''

src = src.replace(anchor, probe)
open(P, "w").write(src)
print("probe2 applied")
