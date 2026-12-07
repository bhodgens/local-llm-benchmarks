import sys, os
sys.path.insert(0, os.path.expanduser("~/git/bhodgens-llama.cpp/gguf-py"))
import gguf
def dump(path, out):
    r = gguf.GGUFReader(path)
    lines = []
    lines.append(f"### FILE {path}  size={os.path.getsize(path)}")
    lines.append("## KV")
    for k in sorted(r.fields.keys()):
        f = r.fields[k]
        try: v = f.contents()
        except Exception as e: v = f"<err {e}>"
        if isinstance(v, (bytes, bytearray)): v = f"<{len(v)} bytes>"
        if isinstance(v, list) and len(v) > 12: v = f"<list len={len(v)}>"
        lines.append(f"{k}\t{v}")
    lines.append("## TENSORS  name\tne\tdtype\tbytes")
    for t in r.tensors:
        lines.append(f"{t.name}\t{list(t.shape)}\t{t.tensor_type.name}\t{t.n_bytes}")
    open(out,"w").write("\n".join(lines)+"\n")
    print(f"wrote {out}: {len(r.tensors)} tensors, {len(r.fields)} kv")
dump(sys.argv[1], sys.argv[2])
