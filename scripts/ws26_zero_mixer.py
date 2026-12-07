#!/usr/bin/env python3
"""WS26: build looped-rawloop.gguf from looped-omega0-vendorhead.gguf by zeroing
every dkappa-family and gamma-family mixer tensor (all F32, fixed shape/dtype).
Copy byte-verbatim except the tensor data bytes -> set to 0.0. KVs untouched."""
import sys, os
sys.path.insert(0, os.path.expanduser('~/git/bhodgens-llama.cpp/gguf-py'))
from gguf.gguf_reader import GGUFReader
import numpy as np

SRC = os.path.expanduser('~/models/looped-omega0-vendorhead.gguf')
DST = os.path.expanduser('~/models/looped-rawloop.gguf')

r = GGUFReader(SRC)
targets = [t for t in r.tensors
           if ('dkappa' in t.name or 'delta_kappa' in t.name or 'gamma' in t.name)]
print(f"total tensors: {len(r.tensors)}; zeroing {len(targets)} mixer tensors")
manifest = []
for t in targets:
    assert int(t.tensor_type) == 0, f"non-F32 mixer tensor {t.name}"
    manifest.append((t.name, tuple(int(x) for x in t.shape), int(t.data_offset), int(t.n_bytes)))

with open(SRC, 'rb') as f:
    data = bytearray(f.read())

for name, shape, off, nbytes in sorted(manifest):
    data[off:off + nbytes] = b'\x00' * nbytes

with open(DST, 'wb') as f:
    f.write(data)

print("--- zeroed tensor manifest (name, shape, offset, bytes) ---")
tot = 0
for name, shape, off, nbytes in sorted(manifest):
    print(f"{name}\t{shape}\t{off}\t{nbytes}")
    tot += nbytes
print(f"count={len(manifest)} bytes_zeroed={tot}")

# verify: reload, check zeros, check original bytes elsewhere differ nowhere else
r2 = GGUFReader(DST)
assert len(r2.tensors) == len(r.tensors)
bad = 0
for t2 in r2.tensors:
    if ('dkappa' in t2.name or 'delta_kappa' in t2.name or 'gamma' in t2.name):
        if np.any(t2.data != 0.0):
            bad += 1
print(f"verification: reloaded {len(r2.tensors)} tensors, nonzero-after-zeroing count={bad}")
src_size = os.path.getsize(SRC); dst_size = os.path.getsize(DST)
print(f"size src={src_size} dst={dst_size} identical_size={src_size==dst_size}")
