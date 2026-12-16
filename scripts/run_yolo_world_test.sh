#!/usr/bin/env bash
# YOLO-World (open-vocabulary) op de video uit configs/baseline.yaml.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=run_common.sh
source "$SCRIPT_DIR/run_common.sh" "$@"

echo "[4/4] YOLO-World-test uitvoeren..."

EXIT_CODE=0
"$PYTHON" -u src/run_yolo_world_video.py --config configs/baseline.yaml "$@" || EXIT_CODE=$?
if [ "$EXIT_CODE" -eq 0 ]; then
    echo
    echo "Klaar. Resultaten staan in outputs/Disassembly1/yolo_world."
else
    echo
    echo "ERROR: YOLO-World-test is gestopt met code $EXIT_CODE." >&2
fi
exit "$EXIT_CODE"
