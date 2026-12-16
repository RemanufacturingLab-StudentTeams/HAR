#!/usr/bin/env bash
# Benchmark geselecteerde modellen op een video of een model op meerdere video's.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=run_common.sh
source "$SCRIPT_DIR/run_common.sh" "$@"

echo "[4/4] Benchmarkvergelijking uitvoeren..."

EXIT_CODE=0
"$PYTHON" -u src/benchmark_compare.py --config configs/baseline.yaml "$@" || EXIT_CODE=$?
if [ "$EXIT_CODE" -eq 0 ]; then
    echo
    echo "Klaar. De rapporten zijn automatisch gegenereerd."
else
    echo
    echo "ERROR: Benchmark is gestopt met code $EXIT_CODE." >&2
fi
exit "$EXIT_CODE"
