#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
cd "$AFFORDANCE_ROOT"
deadline="${1:-2026-12-03T10:21:00+09:00}"
out="${2:-runs/architecture_overnight}"
mkdir -p "$out"

report() {
  if [[ -f experiments/report_overnight.py ]] && [[ -f "$out/protocol.json" ]]; then
    CUDA_VISIBLE_DEVICES='' "$AFFORDANCE_PYTHON" -m experiments.report_overnight --run "$out"
  fi
}

bash scripts/run_overnight_gpu2.sh "$deadline" "$out" >> "$out/worker.log" 2>&1 &
worker_pid=$!
printf '%s\n' "$worker_pid" > "$out/worker.pid"
(
  while kill -0 "$worker_pid" 2>/dev/null; do
    report >> "$out/report.log" 2>&1 || true
    sleep 240
  done
) &
reporter_pid=$!

code=0
wait "$worker_pid" || code=$?
kill "$reporter_pid" 2>/dev/null || true
wait "$reporter_pid" 2>/dev/null || true
printf '{"exit_code": %s, "finished_at": "%s"}\n' "$code" "$(date -Is)" > "$out/worker_exit.json"
report >> "$out/report.log" 2>&1 || true
if (( code == 124 )); then
  exit 0
fi
exit "$code"
