#!/usr/bin/env python3
"""maya-nemochonk stdio-protocol speed probe.
Drives `maya-nemochonk --serve` directly: sends GEN <n> <ids> lines, parses the
engine's own 'nemochonk serve: prompt P tokens (R reused) in X ms, Y tok/s; decode
Z tokens in W ms, T tok/s' line per rung. No HTTP, no tokenizer needed.

argv: <engine_bin> <model.gguf> <tag> <ctx_ladder_csv> <out.json> [--drafting-off]
Decode is engine-STATS based (greedy single-stream); MTP drafting tokens are VERIFIED
tokens so tok/s here counts real output tokens only (engine discards rejected drafts
before its timing). Per house rule these are cross-checked against the quality-lane
chat numbers when that runs.
"""
import subprocess, sys, re, json, time, os, random

engine, model, tag, ladder_s, outp = sys.argv[1:6]
OFF = "--drafting-off" in sys.argv[6:]   # NB: out.json is argv[5]; the flag rides argv[6]
ladder = [int(x) for x in ladder_s.split(",")]
rng = random.Random(42)

args = [engine, "--serve"]
if os.environ.get("NC_PROBE_FAMILY") == "hy4":
    args += ["--pack", model]   # hy4: --pack <maya-hy4 dir>, no --backend/--model
    _mc = os.environ.get("NC_PROBE_MAXCTX")
    if _mc: args += ["--max-context", _mc]
elif os.environ.get("NC_PROBE_FAMILY") == "glimmer":
    args += ["--model", model, "--ctx", os.environ.get("NC_PROBE_MAXCTX") or str(max(ladder) + 512)]
else:
    args += ["--model", model, "--backend", os.environ.get("NC_PROBE_BACKEND", "cuda"),
             "--max-context", os.environ.get("NC_PROBE_MAXCTX") or str(max(ladder) + 512)]
_extra = os.environ.get("NC_PROBE_EXTRA", "")
if _extra: args += _extra.split()
if os.environ.get("NC_PROBE_FAMILY") != "glimmer":   # glimmer engine: no --drafting (draft via --draft file)
    args += ["--drafting", os.environ.get("NC_PROBE_DRAFT") or ("off" if OFF else "auto")]
env = dict(os.environ, CUDA_VISIBLE_DEVICES=os.environ.get("CUDA_VISIBLE_DEVICES", "0"))

proc = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)

def read_until(pred, deadline):
    buf = []
    while time.time() < deadline:
        line = proc.stdout.readline()
        if not line:
            raise RuntimeError("ENGINE_EOF " + "|".join(buf[-3:]))
        buf.append(line.strip())
        if pred("\n".join(buf)):
            return buf
    raise RuntimeError("WALL_DEADLINE " + "|".join(buf[-3:]))

FAM = os.environ.get("NC_PROBE_FAMILY", "nemochonk")
if FAM == "hy4":
    STAT = re.compile(r"maya hy4 serve: prompt \d+ tokens = (?P<reused>\d+) reused \+ \d+ read in [\d.]+ ms \((?P<pp>[\d.]+) tok/s\), "
                      r"\d+ generated in [\d.]+ ms \((?P<dec>[\d.]+) tok/s\)")
elif FAM == "glimmer":
    STAT = re.compile(r"DONE (?P<gt>\d+) (?P<pt>\d+) (?P<pps>[\d.]+) (?P<dcs>[\d.]+) (?:stop|length|cancel|eos)")
else:
    STAT = re.compile(r"nemochonk serve: prompt \d+ tokens \((?P<reused>\d+) reused\) in [\d.]+ ms, (?P<pp>[\d.]+) tok/s; "
                      r"decode \d+ tokens in [\d.]+ ms, (?P<dec>[\d.]+) tok/s")


maxid = int(os.environ.get("NC_PROBE_MAXID", "32000"))
runs = []
try:
    read_until(lambda s: "READY" in s, time.time() + int(os.environ.get("NC_PROBE_READY_S", "900")))
    for ctx in ladder:
        ids = ",".join(str(rng.randrange(3, maxid)) for _ in range(ctx))
        t0 = time.time()
        _gopt = " temperature=0" if FAM == "glimmer" else ""
        proc.stdin.write(f"GEN 128{_gopt} {ids}\n"); proc.stdin.flush()
        try:
            lines = read_until(lambda s: STAT.search(s), time.time() + 3600)
        except RuntimeError as e:
            runs.append({"ctx": ctx, "error": str(e)[:200], "secs": round(time.time()-t0)})
            json.dump({"tag": tag, "ladder": ladder, "runs": runs}, open(outp, "w"), indent=1)
            continue
        m = None
        for ln in reversed(lines):
            if (m := STAT.search(ln)): break
        if FAM == "glimmer":
            pp = int(m.group("pt")) * 1000.0 / float(m.group("pps")); dec = int(m.group("gt")) * 1000.0 / float(m.group("dcs")); reused = 0
        else:
            pp = float(m.group("pp")); dec = float(m.group("dec")); reused = int(m.group("reused"))
        runs.append({"ctx": ctx, "prefill_tps": pp, "decode_tps": dec,
                     "reused": reused, "secs": round(time.time()-t0)})
        print(f"RUNG {ctx}: pp={pp} dec={dec} reused={reused}", flush=True)
        json.dump({"tag": tag, "ladder": ladder, "runs": runs}, open(outp, "w"), indent=1)
finally:
    try:
        proc.stdin.write("QUIT\n"); proc.stdin.flush()
    except Exception:
        pass
    proc.terminate()
    try: proc.wait(timeout=20)
    except Exception: proc.kill()

bad = [r for r in runs if "error" in r]
print(("PROBE_PARTIAL " if bad else "PROBE_OK ") + outp, flush=True)
sys.exit(3 if len(bad) == len(runs) else 0)
