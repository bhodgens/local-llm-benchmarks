#!/usr/bin/env python3
"""In-place F32 tensor patcher for GGUF files (same-shape, same-type only).

Used to run MTP head bisect experiments without rewriting 8 GB files: the
target file keeps its header and offsets, only the tensor payload bytes change.

  ws1c_patch.py <target.gguf> --plus1 name[,name...]
  ws1c_patch.py <target.gguf> --from <donor.gguf> name[,name...]
  ws1c_patch.py <target.gguf> --from <donor.gguf> --dtype q4 name   # requant
  ws1c_patch.py <target.gguf> --dump name
"""
import argparse
import struct
import sys

import numpy as np

TYPES = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 8: "Q8_0", 30: "BF16"}
SIZES = {0: (1, 4), 1: (1, 2), 2: (32, 18), 3: (32, 20), 8: (32, 34),
         30: (1, 2)}


def rd(f, fmt):
    return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]


def rd_str(f):
    return f.read(rd(f, "<Q")).decode("utf-8", "replace")


def skip_val(f, t):
    if t in (0, 1, 2, 3, 4, 5, 6, 7, 10, 11, 12):
        fmts = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i",
                6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
        rd(f, fmts[t])
    elif t == 8:
        rd_str(f)
    elif t == 9:
        et = rd(f, "<I")
        for _ in range(rd(f, "<Q")):
            skip_val(f, et)


def parse(f):
    assert f.read(4) == b"GGUF"
    rd(f, "<I")
    nt = rd(f, "<Q")
    for _ in range(rd(f, "<Q")):
        rd_str(f)
        skip_val(f, rd(f, "<I"))
    meta = {}
    for _ in range(nt):
        name = rd_str(f)
        ne = [rd(f, "<Q") for _ in range(rd(f, "<I"))]
        ttype = rd(f, "<I")
        off = rd(f, "<Q")
        meta[name] = (ttype, ne, off)
    ds = f.tell()
    return meta, (ds + 31) // 32 * 32


def dequant(raw, ttype, nel, ne):
    if ttype == 0:
        return np.frombuffer(raw, dtype="<f4").astype(np.float32)
    if ttype == 1:
        return np.frombuffer(raw, dtype="<f2").astype(np.float32)
    if ttype == 30:
        return (np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16).view(np.float32)
    if ttype == 2:
        nblk = nel // 32
        a = np.frombuffer(raw, dtype=np.uint8).reshape(nblk, 18)
        d = a[:, :2].copy().view("<f2").astype(np.float32).reshape(nblk, 1)
        q = a[:, 2:]
        lo = (q & 0x0F).astype(np.float32) - 8.0
        hi = (q >> 4).astype(np.float32) - 8.0
        return (np.concatenate([lo, hi], axis=1) * d).reshape(nel)
    raise NotImplementedError(ttype)


def q4_roundtrip(x, ne):
    """ggml quantize_row_q4_0 then dequantize_row_q4_0 (blk 32 on ne[0])."""
    x = np.asarray(x, dtype=np.float32)
    n0 = int(ne[0])
    if n0 % 32:
        raise SystemExit("ne0 not divisible by 32")
    blocks = x.reshape(-1, 32)
    idx = np.argmax(np.abs(blocks), axis=1)
    mx = blocks[np.arange(blocks.shape[0]), idx]
    d = (mx / -8.0).astype(np.float16).astype(np.float32)   # fp16 scale
    zero = d == 0.0
    safe = np.where(zero, 1.0, d)
    q = np.rint(blocks / safe[:, None] + 8.0).clip(0, 15)
    out = (q - 8.0) * d[:, None]
    out[zero] = 0.0
    return out.reshape(-1)


def read_tensor(f, meta, ds, name):
    ttype, ne, off = meta[name]
    bs, ts = SIZES[ttype]
    nel = int(np.prod(ne))
    f.seek(ds + off)
    raw = f.read((nel // bs) * ts)
    return ttype, ne, dequant(raw, ttype, nel, ne)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("target")
    ap.add_argument("names", nargs="?")
    ap.add_argument("--from", dest="donor")
    ap.add_argument("--plus1", action="store_true")
    ap.add_argument("--q4", action="store_true",
                    help="round values through ggml Q4_0 quant/dequant")
    ap.add_argument("--dump", action="store_true")
    ap.add_argument("--donor-prefix", default=None,
                    help="rewrite this donor name prefix (e.g. blk.64.)")
    ap.add_argument("--target-prefix", default=None,
                    help="to this target name prefix (e.g. blk.112.)")
    a = ap.parse_args()

    names = [n.strip() for n in (a.names or "").split(",") if n.strip()]
    with open(a.target, "r+b") as f:
        meta, ds = parse(f)
        for n in names:
            if n not in meta:
                sys.exit(f"error: {n} not in target")
            ttype, ne, off = meta[n]
            if ttype != 0:
                sys.exit(f"error: {n} is {TYPES[ttype]}, patcher only writes F32")
            nel = int(np.prod(ne))
            f.seek(ds + off)
            cur = np.frombuffer(f.read(nel * 4), dtype="<f4").astype(np.float32)
            if a.dump:
                print(f"{n}: mean={cur.mean():.5f} min={cur.min():.5f} "
                      f"max={cur.max():.5f} sha={hash(cur.tobytes())&0xffff:x}")
                continue
            if a.plus1:
                new = cur + 1.0
            elif a.q4 and not a.donor:
                new = q4_roundtrip(cur, ne)
            elif a.donor:
                dn = n
                if a.donor_prefix and a.target_prefix:
                    if not n.startswith(a.target_prefix):
                        sys.exit(f"error: {n} outside target prefix")
                    dn = a.donor_prefix + n[len(a.target_prefix):]
                with open(a.donor, "rb") as g:
                    dm, dds = parse(g)
                    _, dne, dv = read_tensor(g, dm, dds, dn)
                if list(dne) != list(ne):
                    sys.exit(f"error: shape mismatch {n}: {dne} vs {ne}")
                new = dv.astype(np.float32)
                if a.q4:
                    new = q4_roundtrip(new, ne)
            else:
                sys.exit("nothing to do: pass --plus1 or --from")
            f.seek(ds + off)
            f.write(np.ascontiguousarray(new, dtype="<f4").tobytes())
            print(f"patched {n}: mean {cur.mean():.5f} -> {new.mean():.5f}")
        f.flush()


if __name__ == "__main__":
    main()
