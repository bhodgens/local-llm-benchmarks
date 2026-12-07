import re
p = "/home/caimlas/git/bhodgens-llama.cpp/ggml/src/ggml-cuda/gated_delta_net.cu"
s = open(p).read()
# locate the helper block (comment run + function) sitting inside the kernel body
m = re.search(r"(?:// [^\n]*\n)+static __forceinline__ __device__ float gdn_guard_state\(float x\) \{\n    return isfinite\(x\) \? x : 0\.0f;\n\}\n", s)
assert m, "block not found"
block = m.group(0)
s = s[:m.start()] + s[m.end():]
anchor = "template <int S_v, bool KDA, bool keep_rs_t, bool RAW, bool G_PRECOMPUTED>"
assert s.count(anchor) == 1
s = s.replace(anchor, block + "\n" + anchor)
open(p, "w").write(s)
print("MOVED OK")
