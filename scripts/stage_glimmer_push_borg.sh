#!/usr/bin/env bash
# jobd CPU job on SOCRATES: push Muse Glimmer 1.5 packs to borg (identical files,
# avoids a second HF pull). borg -> socrates ssh is not enabled; socrates -> borg is.
set -uo pipefail
S=/ssd/llms/muse-glimmer-1.5
D=/home/caimlas/models/muse-glimmer-1.5
ssh -o ConnectTimeout=10 -o BatchMode=yes borg "mkdir -p $D"
for f in Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf; do
  want=$( [ "$f" = "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf" ] && echo 15686273440 || echo 1883980192 )
  got=$(ssh -o ConnectTimeout=10 -o BatchMode=yes borg "stat -c %s $D/$f 2>/dev/null || echo 0")
  if [ "$got" = "$want" ]; then echo "HAVE $f"; continue; fi
  echo "PUSH $f $(date -u +%T)"
  scp -o ConnectTimeout=15 -o BatchMode=yes "$S/$f" "borg:$D/$f.tmp" || { echo SCP_FAIL $f; exit 1; }
  ssh -o BatchMode=yes borg "test \$(stat -c %s $D/$f.tmp) = $want && mv $D/$f.tmp $D/$f && echo OK $f || { echo SIZE_FAIL $f; exit 2; }" || exit 2
done
ssh -o BatchMode=yes borg "cd $D && sha256sum *.gguf > SHA256SUMS.local.txt && df -h /home/caimlas | tail -1 && touch /home/caimlas/glimmer_stage_done.txt"
echo STAGE_DONE $(date -u +%FT%TZ)
