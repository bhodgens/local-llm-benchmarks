#!/usr/bin/env python3
"""Lane 1/2/3 speed protocol: start scratch server, run speed_probe,
stop, archive log. Usage: run_lane.py <tag> <binary-dir> <model> <drafter> [lora] [extra-flags...]
Env: PORT, LD_LIBRARY_PATH passed through."""
import json, os, subprocess, sys, time, urllib.request

tag    = sys.argv[1]
binary = sys.argv[2]
model  = sys.argv[3]
drafter= sys.argv[4]
lora   = sys.argv[5] if len(sys.argv) > 5 and sys.argv[5] != "-" else None
extra  = sys.argv[6:]
PORT   = int(os.environ.get("PORT", "18098"))
LOGDIR = f"/home/caimlas/llm-benchmarks/results/dflash_lora_{time.strftime('%Y%m%d')}"
os.makedirs(LOGDIR, exist_ok=True)
LOG    = f"{LOGDIR}/{tag}_server_{int(time.time())}.log"

args = [os.path.join(binary, "llama-server"), "-m", model,
        "--host", "127.0.0.1", "--port", str(PORT),
        "-fa", "on", "-ngl", "99", "-c", "65536", "-np", "1",
        "--jinja", "--reasoning", "off", "--reasoning-format", "deepseek",
        "--no-webui", "-ngld", "999", "--model-draft", drafter,
        "--spec-type", "draft-dflash", "--spec-draft-n-max", os.environ.get("NMAX","7"),
        "--spec-draft-p-min", "0", "--spec-draft-n-cpu-moe", "0", "--metrics"]
if lora: args += ["--lora-scaled", f"{lora}:1.25"]
args += extra

lf = open(LOG, "w", buffering=1)
lf.write(f"# {' '.join(args)}\n")
p = subprocess.Popen(args, stdout=lf, stderr=subprocess.STDOUT)

def read_draft_stats():
    stats = []
    try:
        for line in open(LOG, errors="ignore"):
            if "draft" in line.lower() and ("accept" in line.lower() or "decod" in line.lower()):
                stats.append(line.strip())
    except Exception: pass
    return stats

try:
    ready = False
    for _ in range(360):
        if p.poll() is not None:
            print(json.dumps({"lane": tag, "error": "server died", "log": LOG,
                              "tail": open(LOG, errors='ignore').read()[-600:]}))
            sys.exit(0)
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=3); ready = True; break
        except Exception: time.sleep(4)
    if not ready:
        print(json.dumps({"lane": tag, "error": "health timeout", "log": LOG})); sys.exit(0)
    r = subprocess.run([sys.executable,
        "/home/caimlas/llm-benchmarks/scripts/dflash_lora/speed_probe_v3.py", str(PORT)],
        capture_output=True, text=True, timeout=2400)
    probe = r.stdout.strip() or r.stderr[-500:]
    llama_bench = None
    if os.path.exists(os.path.join(binary, "llama-bench")):
        b = subprocess.run([os.path.join(binary, "llama-bench"), "-m", model,
                "-ngl", "99", "-fa", "on", "-p", "512", "-n", "128", "-r", "1"],
                capture_output=True, text=True, timeout=1800)
        llama_bench = b.stdout[-800:] + "||ERR||" + b.stderr[-200:]
    print(json.dumps({"lane": tag, "log": LOG, "probe": probe,
                      "bench": llama_bench, "draft_lines": read_draft_stats()}, indent=1))
finally:
    p.terminate()
    for _ in range(30):
        if p.poll() is not None: break
        time.sleep(2)
    if p.poll() is None: p.kill()
    lf.close()
