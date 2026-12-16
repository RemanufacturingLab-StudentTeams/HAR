#!/usr/bin/env bash
# RF-DETR-segmentatie op de video uit configs/baseline.yaml.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=run_common.sh
source "$SCRIPT_DIR/run_common.sh" "$@"

if ! "$PYTHON" -c "import rfdetr" 2>/dev/null; then
    echo "ERROR: rfdetr ontbreekt; draai met --upgrade om requirements opnieuw te installeren." >&2
    exit 1
fi

echo "[4/4] RF-DETR-seg-test uitvoeren..."

EXIT_CODE=0
"$PYTHON" -u src/run_rfdetr_seg_video.py --config configs/baseline.yaml "$@" || EXIT_CODE=$?
if [ "$EXIT_CODE" -eq 0 ]; then
    echo
    echo "Klaar. Resultaten staan in outputs/Disassembly1/rfdetr_seg."
else
    echo
    echo "ERROR: RF-DETR-seg-test is gestopt met code $EXIT_CODE." >&2
fi
exit "$EXIT_CODE"
