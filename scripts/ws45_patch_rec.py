#!/usr/bin/env python3
"""WS45 recurrent probe extension: fingerprint r-row CONTENT (not just NaN count)
at at_first_tok so two poisoned prompts can be compared for byte-identity.
Also fingerprint the graph-input state tensor read (gdn src row) where possible."""

C = "/home/caimlas/git/bhodgens-llama.cpp/src/llama-memory-recurrent.cpp"
src = open(C).read()

old = '''            if (nr || ns || np) {
                snprintf(line, sizeof(line), "WS44PROBE %s nlayer=%d cell=%u il=%zu r=%ld s=%ld p=%ld\\n",
                        where, (int) r_l.size(), c, il, nr, ns, np);
                LLAMA_LOG_ERROR("%s", line);
                ++total;'''
new = '''            if (nr || ns || np) {
                // WS45: fingerprint the full r row (all planes) for byte-identity comparison
                char hashes[256];
                hashes[0] = 0;
                if (r_l[il] != nullptr && nr) {
                    const size_t rb = ggml_row_size(r_l[il]->type, hparams.n_embd_r());
                    std::vector<float> hb(rb / sizeof(float));
                    char * q = hashes;
                    for (uint32_t p = 0; p < n_planes && p < 4; ++p) {
                        ggml_backend_tensor_get(r_l[il], hb.data(), (size_t)(p*size + c)*rb, rb);
                        uint64_t h = 1469598103934665603ull;
                        const unsigned char * bb = (const unsigned char *) hb.data();
                        for (size_t bi = 0; bi < rb; ++bi) { h ^= bb[bi]; h *= 1099511628211ull; }
                        q += snprintf(q, sizeof(hashes) - (q - hashes), "h%u=%016llx ", p, (unsigned long long) h);
                    }
                }
                snprintf(line, sizeof(line), "WS44PROBE %s nlayer=%d cell=%u il=%zu r=%ld s=%ld p=%ld %s\\n",
                        where, (int) r_l.size(), c, il, nr, ns, np, hashes);
                LLAMA_LOG_ERROR("%s", line);
                ++total;'''
if src.count(old) != 1:
    print("FAIL fingerprint anchor", src.count(old)); raise SystemExit(1)
src = src.replace(old, new)
open(C, "w").write(src)
print("WS45 r-fingerprint applied")
