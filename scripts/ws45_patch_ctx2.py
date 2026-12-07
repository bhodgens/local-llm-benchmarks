#!/usr/bin/env python3
"""WS45 ctx probe fix (temporary):
 - fix literal-newline format-string bug
 - const-correct ggml_graph_node
 - scan every PREFILL eval fully; scan the first 3 DECODE evals per request
   (window opens after each prefill)
"""

CX = "/home/caimlas/git/bhodgens-llama.cpp/src/llama-context.cpp"
src = open(CX).read()

# 1) fix broken format string (literal newline inside the LLAMA_LOG_ERROR)
bad = 'hash=%016llx\n",'
good = 'hash=%016llx\\n",'
if src.count(bad) == 1:
    src = src.replace(bad, good)
    print("fixed format string")
else:
    print("format-string count:", src.count(bad))

# 2) const-correctness: ggml_graph_node takes non-const cgraph
src = src.replace("static void ws45_probe_graph(const ggml_cgraph * gf) {",
                  "static void ws45_probe_graph(ggml_cgraph * gf) {")
src = src.replace("const ggml_tensor * n = ggml_graph_node(gf, i);",
                  "ggml_tensor * n = ggml_graph_node(gf, i);")

# 3) replace prefill gate with prefill-or-early-decode logic
old_gate = """    // only prefill-sized graphs: find the logits output, need n_tokens >= 128
    bool prefill = false;
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        ggml_tensor * n = ggml_graph_node(gf, i);
        if (n && n->data && strstr(n->name, "logits") && n->ne[1] >= 128) { prefill = true; break; }
    }
    if (!prefill) { return; }
"""
new_gate = """    // scan prefills fully; scan the first few decode graphs after a prefill
    bool prefill = false;
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        ggml_tensor * n = ggml_graph_node(gf, i);
        if (n && n->data && strstr(n->name, "logits") && n->ne[1] >= 128) { prefill = true; break; }
    }
    static int decode_window = 0;
    if (prefill) {
        decode_window = 4;
    } else if (decode_window > 0) {
        --decode_window;
    } else {
        return;
    }
"""
if src.count(old_gate) == 1:
    src = src.replace(old_gate, new_gate)
    print("gate replaced")
else:
    print("gate count:", src.count(old_gate))

# 4) tag P/D on the log line
src = src.replace('LLAMA_LOG_ERROR("WS45PROBE node %d \'%s\' op=%d',
                  'LLAMA_LOG_ERROR("WS45PROBE %s node %d \'%s\' op=%d')
src = src.replace('                i, n->name, (int) n->op,',
                  '                prefill ? "P" : "D", i, n->name, (int) n->op,')

open(CX, "w").write(src)
print("WS45 ctx probe fixed")
