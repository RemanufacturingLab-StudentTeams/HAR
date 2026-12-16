#!/usr/bin/env bash
# ActionCLIP-actieclassificatie op de video uit configs/baseline.yaml.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=run_common.sh
source "$SCRIPT_DIR/run_common.sh" "$@"

if ! "$PYTHON" -c "import torch, clip" 2>/dev/null; then
    echo "ERROR: torch/clip ontbreken; draai met --upgrade om requirements.txt opnieuw te installeren." >&2
    exit 1
fi

echo "ActionCLIP downloadt bij de eerste run de OpenAI-CLIP ViT-gewichten en"
echo "het ActionCLIP Kinetics-checkpoint (~430 MB) naar models/."

echo "[4/4] ActionCLIP-actieclassificatie uitvoeren..."

EXIT_CODE=0
"$PYTHON" -u src/run_action_test.py --config configs/baseline.yaml --model actionclip "$@" || EXIT_CODE=$?
if [ "$EXIT_CODE" -eq 0 ]; then
    echo
    echo "Klaar. Actievoorspellingen staan in outputs/Disassembly1/actionclip."
else
    echo
    echo "ERROR: ActionCLIP-test is gestopt met code $EXIT_CODE." >&2
fi
exit "$EXIT_CODE"
