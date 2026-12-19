#!/usr/bin/env bash
# V100 switch-sweep QUALITY gate (>5% winners only):
#  1) greedy byte-equality vs baseline on 10 fixed prompts (T=0, 96 tok)
#  2) LCB-25q sanity (house runner, release_latest, effort via LCB_DISABLE_THINKING=1,
#     alias reused from the stock V100 row: local/strata-stock-q4lite-v100)
# Usage: job_v100_switch_quality.sh <arm-tag> [STRATA_X=1 ...]
set -e
TAG="${1:?tag}"; shift || true
source /home/caimlas/llm-benchmarks/scripts/gpu_index.sh
REPO=/home/caimlas/llm-benchmarks
OUT=$REPO/results/v100-switch-sweep
BASELINE=$OUT/greedy_baseline.jsonl
mkdir -p "$OUT"
PORT=$(( 18400 + $(printf '%s-q' "$TAG" | cksum | cut -d' ' -f1) % 60 ))
WANT=$(gpu_index Tesla)
GOT="${CUDA_VISIBLE_DEVICES:-}"
if [ -n "$GOT" ] && [ "$GOT" != "$WANT" ]; then
  echo "LEASE_MISMATCH: jobd gave idx $GOT but sweep needs Tesla (idx $WANT)"; exit 1
fi
export CUDA_VISIBLE_DEVICES="$WANT"
LANE="$OUT/lane_q_$TAG.json"
ENVS_JSON=$(/home/caimlas/bench-venv/bin/python -c '
import json,sys
d={}
for a in sys.argv[1:]:
    k,v=a.split("=",1); d[k]=v
print(json.dumps(d))' "$@")
/home/caimlas/bench-venv/bin/python - "$REPO/lanes/strata-photon-stock.json" "$LANE" "$ENVS_JSON" "$TAG" "$PORT" <<'EOF'
import json, sys
base, outp, envs, tag, port = sys.argv[1:6]
c = json.load(open(base))
c["env"] = json.loads(envs)
c["port"] = int(port)
c["model_name"] = f"qwen4-gsq-sw-{tag}"
json.dump(c, open(outp, "w"), indent=1)
EOF
RUNLOG=$OUT/q_${TAG}_$(date +%s).log
cd /ssd/builds/photon/strata-pr/terminal
export PYTHONPATH=/ssd/builds/photon/strata-pr/terminal
/home/caimlas/bench-venv/bin/python -m serve.server --engine strata --config "$LANE" --port "$PORT" --host 127.0.0.1 --no-api-key >"$RUNLOG" 2>&1 &
SPID=$!
trap 'kill -9 "$SPID" 2>/dev/null; pkill -9 -f "serve.server --engine strata --config $LANE" 2>/dev/null; true' EXIT
UP=0
for i in $(seq 1 240); do
  kill -0 "$SPID" 2>/dev/null || { echo SERVER_DIED; tail -30 "$RUNLOG"; exit 1; }
  curl -s --max-time 3 "http://127.0.0.1:$PORT/health" | grep -q '"ok"' && { UP=1; break; }
  sleep 5
done
[ "$UP" = 1 ] || { echo HEALTH_TIMEOUT; tail -30 "$RUNLOG"; exit 1; }
curl -s --max-time 5 "http://127.0.0.1:$PORT/health" > "$OUT/qhealth_$TAG.json" || true

# ---- 1) greedy byte-equality, 10 fixed prompts -------------------------------
# (when TAG=baselineq this leg WRITES greedy_baseline.jsonl; arms compare against it)
BL_TARGET=$([ "$TAG" = "baselineq" ] && echo "$BASELINE" || echo "$OUT/greedy_$TAG.jsonl")
/home/caimlas/bench-venv/bin/python - "$PORT" "$BL_TARGET" "$([ "$TAG" = "baselineq" ] && echo "" || echo "$BASELINE")" <<'EOF'
import json, sys, urllib.request as ur, hashlib, os
port, outp, basep = sys.argv[1:4]
BASE = f"http://127.0.0.1:{port}"
mid = (json.load(ur.urlopen(BASE+"/v1/models", timeout=10))["data"] or [{}])[0]["id"]
PROMPTS = [
 "Write a Python function that returns the nth Fibonacci number.",
 "Fix the bug: for i in range(10): if i % 2 = 0: print(i)",
 "What is 17 * 23? Explain briefly.",
 "Write a regex that matches a semver version string.",
 "Summarize: The mitochondrion is the powerhouse of the cell.",
 "Implement binary search in C on a sorted int array.",
 "Translate to French: The server is restarting tonight.",
 "Give three advantages of SSDs over HDDs, one line each.",
 "Why does a glass of ice water overflow as it melts? Answer in 2 sentences.",
 "Write a SQL query joining users and orders for orders above 100 dollars.",
]
def greedy(p, n=96):
    body={"model":mid,"messages":[{"role":"user","content":p}],
          "max_tokens":n,"temperature":0.0}
    rq=ur.Request(BASE+"/v1/chat/completions",json.dumps(body).encode(),
                  {"Content-Type":"application/json"})
    d=json.load(ur.urlopen(rq,timeout=600))
    m=d["choices"][0]["message"]
    return m.get("content") or m.get("reasoning_content") or ""
rows=[{"prompt":p,"text":greedy(p)} for p in PROMPTS]
for r in rows: r["sha"]=hashlib.sha256(r["text"].encode()).hexdigest()[:16]
with open(outp,"w") as f:
    for r in rows: f.write(json.dumps(r)+"\n")
if basep and os.path.exists(basep):
    bl=[json.loads(l) for l in open(basep)]
    same=sum(1 for a,b in zip(bl,rows) if a["sha"]==b["sha"])
    print(f"BYTEEQ {os.path.basename(outp)} vs baseline: {same}/{len(rows)} identical "
          f"diffs={[i for i,(a,b) in enumerate(zip(bl,rows)) if a['sha']!=b['sha']]}")
else:
    print("BYTEEQ baseline stored:", outp if not basep else "baseline file missing")
EOF

# ---- 2) LCB-25q sanity (skip on baselineq: baseline quality already on record, LCB 0.92)
if [ "$TAG" != "baselineq" ]; then
  cd /home/caimlas/git/LiveCodeBench
  rm -rf "output/local-strata-sw-$TAG" 2>/dev/null || true
  OPENAI_KEY=none OPENAI_BASE_URL="http://127.0.0.1:$PORT/v1" HF_ALLOW_CODE_EVAL=1 LCB_DISABLE_THINKING=1 \
  /home/caimlas/bench-venv/bin/python -m lcb_runner.runner.main \
    --model "local/strata-stock-q4lite-v100" --scenario codegeneration \
    --release_version release_latest --n 1 --temperature 0.0 --max_tokens 4096 \
    --num_problems 25 --openai_timeout 900 --evaluate \
    > "$OUT/lcb25_${TAG}.log" 2>&1
  /home/caimlas/bench-venv/bin/python - "$OUT" "$TAG" <<'EOF'
import json,sys,glob,os
out,tag=sys.argv[1:3]
p=glob.glob('/home/caimlas/git/LiveCodeBench/output/Strata-stock-Q4lite*eval.json')
# house runner writes output/<display>; take the newest eval json
cands=sorted(glob.glob('/home/caimlas/git/LiveCodeBench/output/**/Scenario.codegeneration_1_0.0_eval.json',recursive=True),key=os.path.getmtime)
if cands:
    ev=json.load(open(cands[-1]))
    row=[e for e in ev if isinstance(e,dict) and e.get('pass@1') is not None]
    if row:
        op=cands[-1].replace('_eval','')
        outs=json.load(open(op)) if os.path.exists(op) else []
        empt=sum(1 for x in outs for g in (x.get('output_list') or []) if not (g or '').strip())
        res={"pass_at_1":row[0]['pass@1'],"problems":len(ev),"empties":empt,"source":cands[-1]}
        json.dump(res,open(f"{out}/lcb25_{tag}.json","w"),indent=1)
        print("LCB25",tag,row[0]['pass@1'],f"{empt} empty")
else:
    print("LCB25_NO_OUTPUT see log")
EOF
fi
echo QUALITY_DONE "$TAG"
