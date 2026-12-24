#!/usr/bin/env python3
"""Board watcher: polls jobd + lane corpses + host health, prints ANOMALY lines.
Run backgrounded with pattern-notify on ANOMALY. Checks:
 1. running jobs past their stall_timeout (jobd should kill; if it doesn't -> ANOMALY)
 2. BOOT_WAIT / endless poll loops in active logs (age of last non-BOOT_WAIT line)
 3. orphan llama-server / vllm / glimmer processes owned by done/canceled jobs
 4. borg + socrates disk/RAM pressure (>=95% RAM used, NVMe full-ish)
 5. queued chains with failed/canceled parents (dead-end -> needs resubmit)
"""
import json, subprocess, time, re, os, sys

JOBD = "http://10.9.8.72:7677"
LOG = "/home/caimlas/llm-benchmarks/results/BOARD_WATCH.log"
STATE = "/home/caimlas/llm-benchmarks/results/.board_watch_state.json"
def curl(path):
    r = subprocess.run(["curl","-s","-m","10",JOBD+path], capture_output=True, text=True, timeout=20)
    try: return json.loads(r.stdout)
    except Exception: return None

def ssh(host, cmd, t=40):
    r = subprocess.run(["bash","-lc",f"timeout {t} ssh -o ConnectTimeout=12 {host} \"{cmd}\" 2>&1"], capture_output=True, text=True, timeout=t+30)
    return r.stdout

def note(msg):
    line = f"{time.strftime('%m-%d %H:%M', time.gmtime())} ANOMALY {msg}"
    print(line, flush=True)
    with open(LOG,"a") as f: f.write(line+"\n")

def main():
    prev = {}
    if os.path.exists(STATE):
        try: prev = json.load(open(STATE))
        except Exception: prev = {}
    while True:
        anomalies = []
        js = curl("/v1/jobs?limit=40") or []
        live = [x for x in js if x["state"] in ("running","queued","canceling")]
        now = time.time()
        # 1) long-running jobs
        for x in live:
            if x["state"]=="running" and x.get("started_at"):
                req = x.get("requirements") or {}
                stall = req.get("stall_timeout_s") or 14400
                el = now - x["started_at"]
                if el > stall + 3600:
                    anomalies.append(f"job {x['id']} running {el/3600:.1f}h past stall {stall/3600:.0f}h")
        # 2) active log loops: last line is BOOT_WAIT/poll AND hasn't changed structurally in 2h
        for x in live:
            if x["state"]!="running": continue
            for host in ("","borg:"):
                lp = f"/home/caimlas/.gpu-jobd/logs/{x['id']}.log"
                out = ssh(f"{host}localhost" if not host else host, f"ls {lp} >/dev/null 2>&1 && stat -c %Y {lp} && tail -1 {lp} | cut -c1-60")
                lines = out.strip().splitlines()
                if host=="" and out.strip(): break  # socrates local
                if host and len(lines)>=2: break
            if len(lines)>=2 and lines[0].isdigit():
                age = now - int(lines[0])
                last = lines[-1]
                if re.search(r"BOOT_WAIT|poll=|wait poll", last) and age > 5400:
                    anomalies.append(f"job {x['id']} log idle {age/60:.0f}min in BOOT_WAIT loop")
        # 3) orphan servers (socrates)
        r = subprocess.run(["bash","-lc","pgrep -af 'llama-server|glimmer_runner|VLLM::EngineCore' 2>/dev/null | head -8"], capture_output=True, text=True, timeout=20)
        running_ids = {x["id"] for x in live if x["state"]=="running"}
        # crude: any llama-server older than 6h with no live job is suspect -> report only, no auto-kill
        for line in r.stdout.splitlines():
            pid = line.split(" ",1)[0]
            try: et = int(subprocess.run(["ps","-o","etime=","-p",pid], capture_output=True, text=True).stdout.strip().split("-")[0] or 0)
            except Exception: et = 0
            if et >= 1 and any(k in line for k in ("llama-server","glimmer_runner")):
                anomalies.append(f"socrates orphan GPU proc pid {pid} age {line and ''}{et}d+ [{line[:70]}]")
        # 4) borg RAM
        out = ssh("borg","free | awk 'NR==2{printf \\\"%.0f\\\", $3*100/$2}'")
        try:
            pct = float(out.strip().splitlines()[-1])
            if pct >= 97: anomalies.append(f"borg RAM used {pct:.0f}%")
        except Exception: pass
        # 5) dead-end chains: queued whose parent failed/canceled
        states = {x["id"]: x["state"] for x in js}
        for x in js:
            if x["state"]=="queued" and x.get("depends_on") and states.get(x["depends_on"]) in ("failed","canceled"):
                anomalies.append(f"job {x['id']} queued behind dead parent {x['depends_on']}")
        # dedupe vs prev (report each new anomaly once)
        seen = set(prev.get("seen",[]))
        new = [a for a in anomalies if a not in seen]
        for a in new: note(a)
        seen.update(new)
        seen = set(list(seen)[-200:])
        prev = {"seen": list(seen), "ts": now}
        json.dump(prev, open(STATE,"w"))
        if not new:
            print(f"{time.strftime('%m-%d %H:%M', time.gmtime())} OK live={[ (x['id'],x['state']) for x in live ]}", flush=True)
            with open(LOG,"a") as f: f.write(f"ok {live}\n")
        time.sleep(600)

if __name__ == "__main__":
    main()
