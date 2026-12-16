#!/usr/bin/env bash
# SAM 3.1 + ByteTrack-tracking op de video uit configs/baseline.yaml.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=run_common.sh
source "$SCRIPT_DIR/run_common.sh" "$@"

if ! "$PYTHON" -c "import ultralytics; from ultralytics.models.sam import SAM3SemanticPredictor; from ultralytics.trackers.byte_tracker import BYTETracker" 2>/dev/null; then
    echo "ERROR: ultralytics met SAM 3.1- en ByteTrack-ondersteuning ontbreekt; draai met --upgrade." >&2
    exit 1
fi

if [ -f "models/sam3.1_multiplex.pt" ]; then
    echo "Lokaal SAM 3.1-checkpoint gevonden: models/sam3.1_multiplex.pt (geen Hugging Face-login nodig)."
else
    echo "Let op: models/sam3.1_multiplex.pt ontbreekt; de SAM 3.1-gewichten van facebook/sam3.1"
    echo "vereisen een goedgekeurde Hugging Face-toegangsaanvraag en een login via 'hf auth login'."
fi

echo "[4/4] SAM 3.1 + ByteTrack-test uitvoeren..."

EXIT_CODE=0
"$PYTHON" -u src/run_sam31_tracking.py --config configs/baseline.yaml "$@" || EXIT_CODE=$?
if [ "$EXIT_CODE" -eq 0 ]; then
    echo
    echo "Klaar. Resultaten staan in outputs/Disassembly1/sam31_tracking."
else
    echo
    echo "ERROR: SAM 3.1 + ByteTrack-test is gestopt met code $EXIT_CODE." >&2
fi
exit "$EXIT_CODE"
