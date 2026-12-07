import sys
p = "/home/caimlas/git/bhodgens-llama.cpp/src/llama-memory-recurrent.cpp"
s = open(p).read()

# helper: add a sanitize member usage inline in state_read_data after each read_tensor of r/p
old_r = """        if (cell_count) {
            // Read and set the keys for the whole cell range
            io.read_tensor(r_l[il], head * r_size_row, cell_count * r_size_row);
        }
"""
new_r = """        if (cell_count) {
            // Read and set the keys for the whole cell range
            io.read_tensor(r_l[il], head * r_size_row, cell_count * r_size_row);
            state_sanitize_nonfinite(r_l[il], head * r_size_row, cell_count * r_size_row); // WS40
        }
"""
assert s.count(old_r) == 1, "r anchor"
s = s.replace(old_r, new_r)

old_p = """            if (cell_count) {
                io.read_tensor(p_l[il], head * p_size_row, cell_count * p_size_row);
            }
"""
new_p = """            if (cell_count) {
                io.read_tensor(p_l[il], head * p_size_row, cell_count * p_size_row);
                state_sanitize_nonfinite(p_l[il], head * p_size_row, cell_count * p_size_row); // WS40
            }
"""
assert s.count(old_p) == 1, "p anchor"
s = s.replace(old_p, new_p)

# S block: find read_tensor for s_l in the non-transposed branch
old_s = """            if (cell_count) {
                // Read and set the values for the whole cell range
                io.read_tensor(s_l[il], head * s_size_row, cell_count * s_size_row);
            }
"""
if s.count(old_s) != 1:
    # print candidate context
    i = s.find("io.read_tensor(s_l[il]")
    print("S anchor not unique; context:\n", s[i-300:i+200]); sys.exit(1)
new_s = """            if (cell_count) {
                // Read and set the values for the whole cell range
                io.read_tensor(s_l[il], head * s_size_row, cell_count * s_size_row);
                state_sanitize_nonfinite(s_l[il], head * s_size_row, cell_count * s_size_row); // WS40
            }
"""
s = s.replace(old_s, new_s)

# add the helper definition right before state_read_data's body or as static free function above it
anchor_fn = "bool llama_memory_recurrent::state_read_data(llama_io_read_i & io, uint32_t cell_count) {"
assert s.count(anchor_fn) == 1, "fn anchor"
helper = """// WS40 cross-request contamination: restore-boundary sanitizer. A walled generation under FA-off +
// looped depth can leave NaN in the recurrent state (GDN snapshot planes, and the conv/R rows fed by
// non-finite activations). Context checkpoints and slot files then carry the NaN verbatim, and any
// later request that restores one starts with a NaN state: all logits NaN -> constant argmax -> the
// byte-identical degenerate stream, independent of the prompt. The graph's rs zeroing is
// multiplicative (0*NaN = NaN) and cannot clean it. Sanitize the restored region in place: non-finite
// f32 lanes become 0; finite data is untouched, so healthy restores are bit-identical.
static void state_sanitize_nonfinite(ggml_tensor * t, size_t offset, size_t nbytes) {
    if (t == nullptr || t->type != GGML_TYPE_F32 || nbytes == 0) {
        return;
    }

    std::vector<uint8_t> buf(nbytes);
    ggml_backend_tensor_get(t, buf.data(), offset, nbytes);

    float * data = (float *) buf.data();
    const size_t n = nbytes / sizeof(float);

    size_t n_fixed = 0;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(data[i])) {
            data[i] = 0.0f;
            ++n_fixed;
        }
    }

    if (n_fixed > 0) {
        ggml_backend_tensor_set(t, buf.data(), offset, nbytes);
        LLAMA_LOG_WARN("%s: sanitized %zu non-finite recurrent state lanes (layer tensor %s)\\n",
                __func__, n_fixed, t->name);
    }
}

"""
s = s.replace(anchor_fn, helper + anchor_fn)
open(p, "w").write(s)
print("PATCHED state_read_data")
