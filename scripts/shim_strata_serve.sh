#!/bin/bash
# shim: absorb lane_generic llama-server argv, launch Strata PR#9651 python harness.
# lane_generic extras must include: --strata-lane /path/to/strata-config.json
PORT=18148
LANE=""
while [ $# -gt 0 ]; do
  case "$1" in
    --port) PORT="$2"; shift 2;;
    --strata-lane) LANE="$2"; shift 2;;
    *) shift;;
  esac
done
[ -f "$LANE" ] || { echo "missing --strata-lane cfg: $LANE" >&2; exit 1; }
cd /ssd/builds/photon/strata-pr/terminal
export PYTHONPATH=/ssd/builds/photon/strata-pr/terminal
exec /home/caimlas/bench-venv/bin/python -m serve.server --engine strata --config "$LANE" --port "$PORT"
