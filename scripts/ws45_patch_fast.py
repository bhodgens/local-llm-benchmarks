#!/usr/bin/env python3
"""WS45 fast node probe v2: op-type filtered scan (GDN nodes + graph outputs)."""
import re

CX = "/home/caimlas/git/bhodgens-llama.cpp/src/llama-context.cpp"
s = open(CX).read()

m = re.search(r"// WS45 probe \(temporary\):[^\n]*\nstatic uint64_t ws45_fnv.*?\nstatic void ws45_probe_graph\(ggml_cgraph \* gf, bool prefill\)[\s\S]*?\n\}\n", s)
if not m:
    print("FAIL helper locate"); raise SystemExit(1)

helper = '''// WS45 probe (temporary): node-level NaN bisection. Scans GDN op nodes (attn out +
// snapshot tail) and graph output tensors after each prefill eval and the first few
// decode evals. Op-type filter keeps D2H traffic manageable.
static uint64_t ws45_fnv(const unsigned char * b, size_t n) {
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ull; }
    return h;
}
static void ws45_probe_graph(ggml_cgraph * gf, bool prefill) {
    static const bool on = getenv("LLAMA_WS45_PROBE") != nullptr;
    if (!on || !gf) { return; }
    static int decode_window = 0;
    if (prefill) { decode_window = 2; }
    else if (decode_window > 0) { --decode_window; }
    else { return; }
    static std::vector<float> buf;
    int shown = 0;
    for (int i = 0; i < ggml_graph_n_nodes(gf) && shown < 16; ++i) {
        ggml_tensor * n = ggml_graph_node(gf, i);
        if (!n || n->data == nullptr || n->type != GGML_TYPE_F32) { continue; }
        const bool is_gdn    = n->op == GGML_OP_GATED_DELTA_NET;
        const bool is_output = (n->flags & GGML_TENSOR_FLAG_OUTPUT) != 0;
        const bool is_conv   = n->op == GGML_OP_SSM_CONV;
        const bool is_norm   = n->op == GGML_OP_RMS_NORM || n->op == GGML_OP_L2_NORM;
        if (!is_gdn && !is_output && !is_conv && !is_norm) { continue; }
        const size_t tot = ggml_nelements(n);
        buf.resize(tot);
        ggml_backend_tensor_get(n, buf.data(), 0, tot*sizeof(float));
        const float * d = buf.data();
        size_t nf = 0, first = 0;
        const size_t step = is_output ? 1 : 7;
        for (size_t j = 0; j < tot; j += step) { if (!std::isfinite(d[j])) { if (!nf) first = j; ++nf; } }
        if (nf) {
            LLAMA_LOG_ERROR("WS45PROBE node %d op=%d '%s' ne=[%lld,%lld,%lld,%lld] nf=%zu/%zu first=%zu hash=%016llx\\n",
                i, (int) n->op, n->name,
                (long long)n->ne[0], (long long)n->ne[1], (long long)n->ne[2], (long long)n->ne[3],
                nf, tot, first, (unsigned long long) ws45_fnv((const unsigned char*)d, std::min<size_t>(tot, 32768)*4));
            ++shown;
        }
    }
}
'''
s = s[:m.start()] + helper + s[m.end():]
open(CX, "w").write(s)
print("fast node probe v2 applied")
