#!/usr/bin/env bash
# jobd (borg, card0): llama.cpp-HIP pp@131K rung only (573 leg L2 400'd: prompt
# 150410 tok > ctx 133120). Serve with -c 155648 q8_0 KV, same ~150K filler.
set -uo pipefail
RUN=/home/caimlas/inkling_remeasure_20261217
GGUF=/home/caimlas/models/Inkling-2-Mini-IQ4_NL.gguf
BENCHDIR=/home/caimlas/lcpp-build
PY=/home/caimlas/photon/venv/bin/python
[ -x "$PY" ] || PY=python3
cleanup(){ [ -n "${P:-}" ] && kill $P 2>/dev/null; pkill -f "lcpp-build/bin/llama-serv[e]r" 2>/dev/null; sleep 2; echo CLEANUP_DONE; }
trap cleanup EXIT
pgrep -f "build-gohip/bin/llama-cl[i]" && { echo FOREIGN; exit 3; }
HIP_VISIBLE_DEVICES=0 $BENCHDIR/bin/llama-server -m $GGUF --port 8091 --host 127.0.0.1 -ngl 99 -fa on -c 155648 --cache-type-k q8_0 --cache-type-v q8_0 > $RUN/llahip_131k2.log 2>&1 &
P=$!
R=0; for i in $(seq 1 260); do curl -s -m 3 http://127.0.0.1:8091/health 2>/dev/null | grep -q '"ok"' && { R=1; break; }; sleep 3; done
[ $R -eq 1 ] || { echo LLA_NOT_UP; tail -12 $RUN/llahip_131k2.log; exit 4; }
timeout 540 $PY - <<'EOF'
import json, time, random, string, urllib.request as ur
words=[ "".join(random.choices(string.ascii_lowercase,k=random.randint(4,9))) for _ in range(42000) ]
prompt="[probe pp131k2] Summarize the following text in one sentence.\n\n"+" ".join(words)
body={"model":"x","messages":[{"role":"user","content":prompt}],"max_tokens":2,"temperature":0.3,"stream":True}
req=ur.Request("http://127.0.0.1:8091/v1/chat/completions",json.dumps(body).encode(),{"Content-Type":"application/json"})
t0=time.time(); ttft=None; usage=None
try:
    for line in ur.urlopen(req, timeout=520):
        s=line.decode("utf-8","replace").strip()
        if ttft is None and s.startswith("data:") and "[DONE]" not in s and "content" in s:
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
json.dump(out,open("/home/caimlas/inkling_remeasure_20261217/llahip_pp131k.json","w"),indent=1)
print(json.dumps(out))
EOF
echo "JOB_131K2_DONE $(date -u +%FT%TZ)"
