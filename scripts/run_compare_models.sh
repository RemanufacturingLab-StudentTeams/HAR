#!/usr/bin/env bash
# Taakbewust benchmarkrapport over de run-CSV's in outputs/.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=run_common.sh
source "$SCRIPT_DIR/run_common.sh" "$@"

echo "[4/4] Taakbewust benchmarkrapport uitvoeren..."

EXIT_CODE=0
"$PYTHON" -u src/compare_models.py --config configs/baseline.yaml "$@" || EXIT_CODE=$?
if [ "$EXIT_CODE" -eq 0 ]; then
    echo
    echo "Klaar. Het rapport staat in outputs/Disassembly1/comparison."
else
    echo
    echo "ERROR: Benchmarkrapport is gestopt met code $EXIT_CODE." >&2
fi
exit "$EXIT_CODE"
