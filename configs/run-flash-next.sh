#!/usr/bin/env bash
set -euo pipefail
export STRATA_API_KEY
STRATA_API_KEY="$(tr -d '\r\n' < /etc/llama/api-key)"
export PYTHONPATH="/opt/strata/control:/opt/strata/control/tools"
exec /usr/bin/taskset -c 0-7 /opt/strata/control/python/bin/python3 -m serve.server \
  --engine strata \
  --config /etc/llama/strata-flash-next.json \
  --host 0.0.0.0 \
  --port 8080 \
  --no-fit-max-tokens
