#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
cd "$AFFORDANCE_ROOT"

deadline="${1:-2026-12-03T10:21:00+09:00}"
out="${2:-runs/architecture_overnight}"
mkdir -p "$out"
exec 9>"$out/worker.lock"
flock -n 9
available_seconds=$(( $(date -d "$deadline" +%s) - $(date +%s) ))
if (( available_seconds <= 0 )); then
  printf '종료 시각이 지났습니다.\n' >&2
  exit 2
fi
timeout --signal=TERM --kill-after=10s "${available_seconds}s" \
  "$AFFORDANCE_PYTHON" -m experiments.overnight_train --out "$out" --deadline "$deadline"
