#!/usr/bin/env bash
# X-CLIP-actieclassificatie op de video uit configs/baseline.yaml.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=run_common.sh
source "$SCRIPT_DIR/run_common.sh" "$@"

if ! "$PYTHON" -c "import torch, transformers" 2>/dev/null; then
    echo "ERROR: torch/transformers ontbreken; draai met --upgrade om requirements.txt opnieuw te installeren." >&2
    exit 1
fi

echo "X-CLIP downloadt bij de eerste run microsoft/xclip-base-patch16-zero-shot"
echo "naar de Hugging Face-cache (eenmalig, enkele honderden MB)."

echo "[4/4] X-CLIP-actieclassificatie uitvoeren..."

EXIT_CODE=0
"$PYTHON" -u src/run_action_test.py --config configs/baseline.yaml --model xclip "$@" || EXIT_CODE=$?
if [ "$EXIT_CODE" -eq 0 ]; then
    echo
    echo "Klaar. Actievoorspellingen staan in outputs/Disassembly1/xclip."
else
    echo
    echo "ERROR: X-CLIP-test is gestopt met code $EXIT_CODE." >&2
fi
exit "$EXIT_CODE"
