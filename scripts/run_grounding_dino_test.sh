#!/usr/bin/env bash
# Grounding DINO (open-vocabulary) op de video uit configs/baseline.yaml.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=run_common.sh
source "$SCRIPT_DIR/run_common.sh" "$@"

if ! "$PYTHON" -c "import transformers" 2>/dev/null; then
    echo "ERROR: transformers ontbreekt; draai met --upgrade om requirements opnieuw te installeren." >&2
    exit 1
fi

echo "[4/4] Grounding DINO-test uitvoeren..."

EXIT_CODE=0
"$PYTHON" -u src/run_grounding_dino_video.py --config configs/baseline.yaml "$@" || EXIT_CODE=$?
if [ "$EXIT_CODE" -eq 0 ]; then
    echo
    echo "Klaar. Resultaten staan in outputs/Disassembly1/grounding_dino."
else
    echo
    echo "ERROR: Grounding DINO-test is gestopt met code $EXIT_CODE." >&2
fi
exit "$EXIT_CODE"
