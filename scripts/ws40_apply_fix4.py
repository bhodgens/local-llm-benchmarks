import sys
p = "/home/caimlas/git/bhodgens-llama.cpp/ggml/src/ggml-cuda/gated_delta_net_l8.cuh"
s = open(p).read()
old1 = "                s[m * 4 + r] = g_val * s[m * 4 + r] + kr[m * 4 + r] * delta_col;"
if s.count(old1) != 1:
    print("anchor1 count", s.count(old1)); sys.exit(1)
s = s.replace(old1, "                s[m * 4 + r] = isfinite(g_val * s[m * 4 + r] + kr[m * 4 + r] * delta_col) ? g_val * s[m * 4 + r] + kr[m * 4 + r] * delta_col : 0.0f; // WS40 guard")
old2 = "                        snap[my_col * S_v + r * 32 + n + 8 * m] = s[m * 4 + r];"
if s.count(old2) != 1:
    print("anchor2 count", s.count(old2)); sys.exit(1)
s = s.replace(old2, "                        snap[my_col * S_v + r * 32 + n + 8 * m] = isfinite(s[m * 4 + r]) ? s[m * 4 + r] : 0.0f; // WS40 guard")
open(p, "w").write(s)
print("PATCHED l8 kernel")
