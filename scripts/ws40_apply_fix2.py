#!/usr/bin/env python3
"""WS40 fix #2: guard GDN state writeback against non-finite values (all CUDA kernels + CPU)."""
import sys

def patch(path, pairs):
    src = open(path).read()
    for old, new, cnt in pairs:
        c = src.count(old)
        if c != cnt:
            print("FAIL %s: anchor count %d != %d for %r" % (path, c, cnt, old[:70])); sys.exit(1)
        src = src.replace(old, new)
    open(path, "w").write(src)
    print("PATCHED", path)

GUARD_DEF = """
// WS40 cross-request contamination guard: once a GDN state entry overflows to +-inf, the delta-net
// update computes g*S + k*delta = inf - inf = NaN, and NaN is permanent: it rides snapshot planes and
// context checkpoints across requests, and the rs zeroing is multiplicative (0*NaN = NaN) so it cannot
// be cleaned. A non-finite state entry carries no usable information anyway - the target verifies and
// rejects the resulting tokens - so clamp it to 0 at writeback: finite trajectories stay bit-identical
// and a blown generation restarts cold instead of poisoning later requests.
static __forceinline__ __device__ float gdn_guard_state(float x) {
    return isfinite(x) ? x : 0.0f;
}

"""

# main decode kernel: guard the two register updates (state AND attn use the guarded value)
patch("/home/caimlas/git/bhodgens-llama.cpp/ggml/src/ggml-cuda/gated_delta_net.cu", [
    ("template <int S_v, bool KDA, bool keep_rs_t, bool RAW, bool G_PRECOMPUTED>\n__global__",
     GUARD_DEF + "template <int S_v, bool KDA, bool keep_rs_t, bool RAW, bool G_PRECOMPUTED>\n__global__", 1),
    ("s_shard[c][r]  = g_val * s_shard[c][r] + k_reg[r] * delta_col;",
     "s_shard[c][r]  = gdn_guard_state(g_val * s_shard[c][r] + k_reg[r] * delta_col);", 1),
    ("s_shard[0][r]  = expf(g_t[i]) * s_shard[0][r] + k_reg[r] * delta_col;",
     "s_shard[0][r]  = gdn_guard_state(expf(g_t[i]) * s_shard[0][r] + k_reg[r] * delta_col);", 1),
])

# l8p prefill kernel: guard the state writeback
patch("/home/caimlas/git/bhodgens-llama.cpp/ggml/src/ggml-cuda/gated_delta_net_l8p.cuh", [
    ("                    state[lcol[j] * S_v + r * 32 + n + 8 * m] = s[j][m * 4 + r];",
     "                    state[lcol[j] * S_v + r * 32 + n + 8 * m] = isfinite(s[j][m * 4 + r]) ? s[j][m * 4 + r] : 0.0f;", 1),
])

# mma prefill kernel: guard the state_out writeback
patch("/home/caimlas/git/bhodgens-llama.cpp/ggml/src/ggml-cuda/gated-delta-net-mma.cu", [
    ("            a.state_out[soff + (v0 + c + acc::get_j(i)) * D + r + acc::get_i(i)] = state[j].x[i];",
     "            a.state_out[soff + (v0 + c + acc::get_j(i)) * D + r + acc::get_i(i)] = isfinite(state[j].x[i]) ? state[j].x[i] : 0.0f;", 1),
])

print("ALL KERNEL PATCHES OK")
