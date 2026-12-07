#!/usr/bin/env python3
"""WS45 ctx probe (temporary): after graph compute of PREFILL-sized batches, scan
cgraph nodes (stride-sampled, device-safe) for non-finite f32 data. Env LLAMA_WS45_PROBE=1.
The first dirty node per prefill eval pinpoints where the T=2 in-prefill NaN forms."""

CX = "/home/caimlas/git/bhodgens-llama.cpp/src/llama-context.cpp"
src = open(CX).read()

HELPER = """
// WS45 probe (temporary): node-level NaN bisection for prefill graphs
static uint64_t ws45_fnv(const unsigned char * b, size_t n) {
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ull; }
    return h;
}
static void ws45_probe_graph(const ggml_cgraph * gf) {
    static const bool on = getenv("LLAMA_WS45_PROBE") != nullptr;
    if (!on || !gf) { return; }
    // only prefill-sized graphs: find the logits output, need n_tokens >= 128
    bool prefill = false;
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        const ggml_tensor * n = ggml_graph_node(gf, i);
        if (n && n->data && strstr(n->name, "logits") && n->ne[1] >= 128) { prefill = true; break; }
    }
    if (!prefill) { return; }
    static std::vector<float> buf;
    int shown = 0;
    for (int i = 0; i < ggml_graph_n_nodes(gf) && shown < 10; ++i) {
        const ggml_tensor * n = ggml_graph_node(gf, i);
        if (!n || n->data == nullptr || n->type != GGML_TYPE_F32) { continue; }
        const size_t tot = ggml_nelements(n);
        if (tot > 64u*1024u*1024u) { continue; }
        buf.resize(tot);
        ggml_backend_tensor_get(n, buf.data(), 0, tot*sizeof(float));
        const float * d = buf.data();
        size_t nf = 0, first = 0;
        for (size_t j = 0; j < tot; j += 17) { if (!std::isfinite(d[j])) { if (!nf) first = j; ++nf; } }
        if (nf == 0 && tot <= 1048576) { // small node: full pass to avoid misses
            nf = 0;
            for (size_t j = 0; j < tot; ++j) { if (!std::isfinite(d[j])) { if (!nf) first = j; ++nf; } }
        }
        if (nf) {
            LLAMA_LOG_ERROR("WS45PROBE node %d '%s' op=%d ne=[%lld,%lld,%lld,%lld] nf=%zu/%zu first=%zu hash=%016llx\n",
                i, n->name, (int) n->op,
                (long long)n->ne[0], (long long)n->ne[1], (long long)n->ne[2], (long long)n->ne[3],
                nf, tot, first, (unsigned long long) ws45_fnv((const unsigned char*)d, std::min<size_t>(tot, 65536)*4));
            ++shown;
        }
    }
}
"""

anchor = "ggml_status llama_context::graph_compute("
if src.count(anchor) != 1:
    print("FAIL ctx anchor"); raise SystemExit(1)
src = src.replace(anchor, HELPER + "\n" + anchor, 1)

ret_anchor = """    // fprintf(stderr, "splits: %d\\n", ggml_backend_sched_get_n_splits(sched));

    return status;"""
if src.count(ret_anchor) != 1:
    print("FAIL return anchor", src.count(ret_anchor)); raise SystemExit(1)
src = src.replace(ret_anchor, """    // fprintf(stderr, "splits: %d\\n", ggml_backend_sched_get_n_splits(sched));

    ws45_probe_graph(gf); // WS45 probe (temporary)

    return status;""")

open(CX, "w").write(src)
print("WS45 ctx probe applied")
