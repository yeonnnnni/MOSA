#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
cd "$AFFORDANCE_ROOT"
exec "$AFFORDANCE_PYTHON" -m experiments.run_pilot "$@"
