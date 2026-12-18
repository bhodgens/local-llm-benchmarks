#!/usr/bin/env bash
# jobd (borg, card0): pp@131K rung on BOTH R9700 engines, sequential, hard-capped
# so the whole job stays <25 min. Lucebox q8_0 KV fits 352K; llama.cpp leg uses
# q8_0 KV -c 133120. Each engine: one cold ~128K-token streaming request,
# timeout 480s; on timeout record "not run, reason=timeout".
set -uo pipefail
RUN=/home/caimlas/inkling_remeasure_20261217
GGUF=/home/caimlas/models/Inkling-2-Mini-IQ4_NL.gguf
LUCE=/home/caimlas/git/lucebox/server/build-hip/luce_server
BENCHDIR=/home/caimlas/lcpp-build
PY=/home/caimlas/photon/venv/bin/python
[ -x "$PY" ] || PY=python3

cleanup(){ [ -n "${P:-}" ] && kill $P 2>/dev/null; pkill -f "build-hip/luce_serv[e]r" 2>/dev/null; pkill -f "lcpp-build/bin/llama-serv[e]r" 2>/dev/null; sleep 3; echo CLEANUP_DONE; }
trap cleanup EXIT
pgrep -f "build-gohip/bin/llama-cl[i]" && { echo FOREIGN; exit 3; }

waitup(){ local port=$1 pat=$2; for i in $(seq 1 200); do curl -s -m 3 http://127.0.0.1:$port/health 2>/dev/null | grep -qE "$pat" && return 0; sleep 3; done; return 1; }

run131(){ # $1=port $2=model $3=outjson
timeout 540 $PY - "$1" "$2" "$3" <<'EOF'
import json, time, random, string, sys, urllib.request as ur
port, model, outp = int(sys.argv[1]), sys.argv[2], sys.argv[3]
words=[ "".join(random.choices(string.ascii_lowercase,k=random.randint(4,9))) for _ in range(42000) ]
prompt="[probe pp131k] Summarize the following text in one sentence.\n\n"+" ".join(words)
body={"model":model,"messages":[{"role":"user","content":prompt}],"max_tokens":2,"temperature":0.3,"stream":True}
req=ur.Request(f"http://127.0.0.1:{port}/v1/chat/completions",json.dumps(body).encode(),{"Content-Type":"application/json"})
t0=time.time(); ttft=None; usage=None
try:
    for line in ur.urlopen(req, timeout=520):
        s=line.decode("utf-8","replace").strip()
        if ttft is None and s.startswith("data:") and "[DONE]" not in s and ("content" in s or "reasoning" in s):
            ttft=round(time.time()-t0,2)
        if s.startswith("data:") and "usage" in s:
            try:
                d=json.loads(s[5:]); u=d.get("usage") or {}
                if u.get("prompt_tokens"): usage=u
            except Exception: pass
except Exception as e:
    print("STREAM_ERR", type(e).__name__, str(e)[:120])
el=round(time.time()-t0,2)
pt=(usage or {}).get("prompt_tokens",0)
out={"elapsed_s":el,"ttft_s":ttft,"usage":usage,"pp131k_tps": round(pt/el,1) if (usage and el>10) else None}
json.dump(out,open(outp,"w"),indent=1); print(json.dumps(out))
EOF
}

echo "=== 131K L1 Lucebox $(date -u +%FT%TZ)"
$LUCE $GGUF --profile inkling2-r9700 --port 8090 --host 127.0.0.1 > $RUN/luce_131k.log 2>&1 &
P=$!
if waitup 8090 '"ok|"status"|model'; then
  run131 8090 luce $RUN/luce_pp131k.json
  grep -E "dspark|prefill" $RUN/luce_131k.log | tail -4
else echo "LUCE_NOT_UP"; tail -10 $RUN/luce_131k.log; fi
kill $P 2>/dev/null; wait $P 2>/dev/null; P=""; sleep 5

echo "=== 131K L2 llama.cpp-HIP $(date -u +%FT%TZ)"
HIP_VISIBLE_DEVICES=0 $BENCHDIR/bin/llama-server -m $GGUF --port 8091 --host 127.0.0.1 -ngl 99 -fa on -c 133120 --cache-type-k q8_0 --cache-type-v q8_0 > $RUN/llahip_131k.log 2>&1 &
P=$!
if waitup 8091 '"ok'; then
  run131 8091 x $RUN/llahip_pp131k.json
else echo "LLA_NOT_UP"; tail -10 $RUN/llahip_131k.log; fi
kill $P 2>/dev/null; wait $P 2>/dev/null; P=""
$LUCE --version 2>&1 | head -2 > $RUN/luce_version.txt || true
$BENCHDIR/bin/llama-bench --version 2>&1 | grep -m1 version > $RUN/llahip_version.txt || true
echo "JOB_131K_DONE $(date -u +%FT%TZ)"
