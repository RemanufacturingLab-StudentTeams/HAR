#!/usr/bin/env bash
# SAM3-segmentatie op de video uit configs/baseline.yaml.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=run_common.sh
source "$SCRIPT_DIR/run_common.sh" "$@"

if ! "$PYTHON" -c "import sam3, triton" 2>/dev/null; then
    echo "ERROR: sam3 of triton ontbreekt; draai met --upgrade om requirements opnieuw te installeren." >&2
    exit 1
fi

echo "Let op: de SAM3-gewichten van facebook/sam3 vereisen een goedgekeurde"
echo "Hugging Face-toegangsaanvraag en een login via 'hf auth login'."

echo "[4/4] SAM3-test uitvoeren..."

EXIT_CODE=0
"$PYTHON" -u src/run_sam3_video.py --config configs/baseline.yaml "$@" || EXIT_CODE=$?
if [ "$EXIT_CODE" -eq 0 ]; then
    echo
    echo "Klaar. Resultaten staan in outputs/Disassembly1/sam3."
else
    echo
    echo "ERROR: SAM3-test is gestopt met code $EXIT_CODE." >&2
fi
exit "$EXIT_CODE"
