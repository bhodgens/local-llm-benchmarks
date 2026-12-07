#!/usr/bin/env python3
"""WS9 analysis: medians over the 3 non-warmup repeats, canonical CSV + diag CSV."""
import json
import statistics as st

RES = "/home/caimlas/llm-benchmarks/results"
RAW = f"{RES}/ws9-raw.jsonl"

cells = []
with open(RAW) as f:
    for line in f:
        line = line.strip()
        if line:
            c = json.loads(line)
            cells.append(c)          # last entry per cell wins
best = {}
for c in cells:
    best[c["cell"]] = c
cells = list(best.values())

CANON = ["c01", "c02", "c03", "c04", "c05", "c06", "c07", "c08", "c09", "c10"]
DIAG = ["c11", "c12"]
cells.sort(key=lambda c: (CANON + DIAG).index(c["cell"]) if c["cell"] in CANON + DIAG else 99)

rows = []
for c in cells:
    rr = [r for r in c["rows"] if r["rep"] > 0 and r.get("ev_ms", 0) > 0]
    if not rr:
        continue
    dec = [r["ev_tok"] / (r["ev_ms"] / 1000.0) for r in rr]
    pre = [r["pe_tok"] / (r["pe_ms"] / 1000.0) for r in rr if r.get("pe_ms", 0) > 0]
    wall = [r["ev_ms"] / 1000.0 for r in rr]
    accs = [r["acc"] for r in rr if "acc" in r]
    mlens = [r["acc_mean"] for r in rr if "acc_mean" in r]
    dmed = st.median(dec)
    mlen = st.median(mlens) if mlens else None
    row = {
        "cell": c["cell"], "model": c["model"], "passes": c["passes"],
        "mtp": c["mtp"], "label": c["label"], "n": len(rr),
        "prefill_tps_med": round(st.median(pre), 1) if pre else "",
        "prefill_tps_spread": f"{min(pre):.1f}-{max(pre):.1f}" if pre else "",
        "decode_tps_med": round(dmed, 2),
        "decode_tps_spread": f"{min(dec):.2f}-{max(dec):.2f}",
        "decode_wall_s_med": round(st.median(wall), 3),
        "decode_wall_s_spread": f"{min(wall):.2f}-{max(wall):.2f}",
        "ms_per_token_med": round(1000.0 / dmed, 1),
        "accept_med": round(st.median(accs), 4) if accs else "",
        "accept_spread": f"{min(accs):.3f}-{max(accs):.3f}" if accs else "",
        "meanlen_med": round(mlen, 2) if mlen else "",
        "ms_per_step_derived": round(1000.0 * mlen / dmed, 1) if mlen else "",
    }
    rows.append(row)

cols = ["cell", "label", "model", "passes", "mtp", "n", "prefill_tps_med",
        "prefill_tps_spread", "decode_tps_med", "decode_tps_spread",
        "decode_wall_s_med", "decode_wall_s_spread", "ms_per_token_med",
        "accept_med", "accept_spread", "meanlen_med", "ms_per_step_derived"]

def dump(path, sel):
    with open(path, "w") as f:
        f.write(",".join(cols) + "\n")
        for r in rows:
            if r["cell"] in sel:
                f.write(",".join('"%s"' % str(r[k]) if "," in str(r[k]) else str(r[k])
                                 for k in cols) + "\n")

dump(f"{RES}/ws9-perf.csv", CANON)
dump(f"{RES}/ws9-perf-diag.csv", DIAG)

hdr = f"{'cell':5} {'pass':4} {'mtp':5} {'prefill':>7} {'decode':>16} {'wall_s':>13} {'ms/tok':>7} {'acc':>14} {'mlen':>5} {'ms/step':>8}"
print(hdr); print("-" * (len(hdr) + 20))
for r in rows:
    print(f"{r['cell']:5} {str(r['passes']):4} {str(r['mtp']):5} {str(r['prefill_tps_med']):>7} "
          f"{str(r['decode_tps_med'])+' ('+r['decode_tps_spread']+')':>16} "
          f"{str(r['decode_wall_s_med'])+' ('+r['decode_wall_s_spread']+')':>13} "
          f"{str(r['ms_per_token_med']):>7} "
          f"{str(r['accept_med'])+' ('+r['accept_spread']+')':>14} "
          f"{str(r['meanlen_med']):>5} {str(r['ms_per_step_derived']):>8}")

d = {r["cell"]: r for r in rows}

def rat(on, off):
    if on in d and off in d:
        return d[on]["decode_tps_med"] / d[off]["decode_tps_med"]
    return None

print("\npairs:")
for on, off, name in [("c02", "c01", "stock: vendor pair / vanilla"),
                      ("c03", "c01", "stock: our head / vanilla"),
                      ("c05", "c04", "T=1: our head / no MTP"),
                      ("c06", "c04", "T=1: vendor head / no MTP"),
                      ("c08", "c07", "T=2: our head / no MTP"),
                      ("c10", "c09", "T=3: our head / no MTP"),
                      ("c11", "c09", "T=3: vendor head / no MTP")]:
    print(f"  {name:38} {rat(on, off):.3f}x" if rat(on, off) else f"  {name}: n/a")

print("\nloop vs vanilla (no MTP):")
for cid in ["c04", "c07", "c09"]:
    print(f"  {cid} T={d[cid]['passes']}: {d[cid]['decode_tps_med']:.2f} t/s "
          f"= {rat(cid, 'c01'):.3f}x  ms/token {d[cid]['ms_per_token_med']}")
print("\ncost of an extra pass (ms/token): "
      f"T1 {d['c04']['ms_per_token_med']} -> T2 {d['c07']['ms_per_token_med']} (+{d['c07']['ms_per_token_med']-d['c04']['ms_per_token_med']:.1f}) "
      f"-> T3 {d['c09']['ms_per_token_med']} (+{d['c09']['ms_per_token_med']-d['c07']['ms_per_token_med']:.1f})")
