#!/usr/bin/env bash
# CPU leg on borg: pull Muse Glimmer 1.5 GGUF packs from socrates (identical files,
# avoids HF re-pull). Verifies sizes.
set -uo pipefail
D=/home/caimlas/models/muse-glimmer-1.5
mkdir -p $D
for f in Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf; do
  want=$( [ "$f" = "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf" ] && echo 15686273440 || echo 1883980192 )
  if [ -s "$D/$f" ] && [ "$(stat -c %s "$D/$f")" = "$want" ]; then echo "HAVE $f"; continue; fi
  echo "SCP $f $(date -u +%T)"
  scp -o ConnectTimeout=15 -o BatchMode=yes "caimlas@socrates:/ssd/llms/muse-glimmer-1.5/$f" "$D/$f.tmp" || { echo SCP_FAIL $f; exit 1; }
  [ "$(stat -c %s "$D/$f.tmp")" = "$want" ] || { echo SIZE_FAIL "$f" got=$(stat -c %s "$D/$f.tmp") want=$want; mv "$D/$f.tmp" "$D/$f.partial"; exit 2; }
  mv "$D/$f.tmp" "$D/$f"; echo "OK $f"
done
sha256sum $D/*.gguf > $D/SHA256SUMS.local.txt
df -h /home/caimlas | tail -1
echo STAGE_DONE $(date -u +%FT%TZ)
touch /home/caimlas/glimmer_stage_done.txt
