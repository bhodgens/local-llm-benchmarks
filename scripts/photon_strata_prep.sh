#!/bin/bash
# Strata PR #9651 PHOTON lane prep (CPU-only, no lease needed):
# split trunk, build q4_lite pack (compat-bf16), extract MTP runtime.
set -ex
D=/ssd/llms/gsq-iq3xxs
S=/ssd/builds/photon/strata-pr
PY=/home/caimlas/bench-venv/bin/python
cd "$D"
$PY "$S/terminal/tools/qwen4_split_gguf.py" --gguf Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-Strata-00001-of-00002.gguf --out trunk40_gsq_rco.gguf
$PY "$S/terminal/tools/iq_pack.py" --gguf trunk40_gsq_rco.gguf --out pack_gsq_rco --compat-bf16
$PY "$D/extract_mtp_rt.py" --gguf Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-Strata-00001-of-00002.gguf --out mtp-rt
ls -la pack_gsq_rco mtp-rt | head -20
echo PREP_DONE
