#!/usr/bin/env bash
# Paiton W4A8 (qwen4) prod-endpoint depth prefill ladder — streamed cold probes
# against the RUNNING prod server (no rebuild, no lease). vLLM-family: engine
# counters unreliable, client-side timing only. Runs on borg.
set -uo pipefail
PORT=8090
PY=/home/caimlas/photon/venv/bin/python
PROBE=/home/caimlas/llm-benchmarks/scripts/hy4_depth_probe.py
OUT=/home/caimlas/paiton-depth-out
mkdir -p $OUT
NO_PROXY="127.0.0.1,localhost"; export NO_PROXY no_proxy=127.0.0.1,localhost
curl -s -m 5 http://127.0.0.1:$PORT/v1/models | tee $OUT/models.txt | head -c 200; echo
for rung in 512 8192 16384 65536 131072 261120; do
  reps=2; [ $rung -ge 65536 ] && reps=1
  $PY $PROBE $PORT "paiton-$rung" $rung "$OUT/ladder_$rung.json" --reps $reps 2>&1 | tee "$OUT/ladder_$rung.out"
  echo "rung $rung rc=$? $(date -u +%T)"
done
# decode quick probe (house 256-token x2 best) on a short cold prompt
$PY - <<'EOF'
import json, time, urllib.request as ur, random, string
words = " ".join("".join(random.choices(string.ascii_lowercase,k=7)) for _ in range(80))
best = 0
for _ in range(2):
    body = json.dumps({"model":"qwen4","messages":[{"role":"user","content":f"List 300 fruits. filler {words}"}],
                       "max_tokens":256,"temperature":0.7,"stream":True,
                       "stream_options":{"include_usage":True}}).encode()
    t0 = None; n = 0
    try:
        r = ur.urlopen(ur.Request("http://127.0.0.1:8090/v1/chat/completions", body, {"Content-Type":"application/json"}), timeout=900)
        for line in r:
            s = line.decode()
            if s.startswith("data:") and "[DONE]" not in s:
                if t0 is None: t0 = time.time()
                n += s.count("content")
    except Exception as e:
        print("decode probe err", e)
print("decode_probe done")
EOF
$PY - <<'EOF'
import json, glob
for f in sorted(glob.glob("/home/caimlas/paiton-depth-out/ladder_*.json")):
    try:
        d = json.load(open(f))
        for r in d.get("runs", []):
            print(f.split('/')[-1], r.get("ctx"), "pp", r.get("prefill_tps"), "dec", r.get("decode_tps"), "ttft", r.get("ttft_s"))
    except Exception as e: print(f, "ERR", e)
EOF
echo PAITON_DEPTH_DONE $(date -u +%FT%TZ)
