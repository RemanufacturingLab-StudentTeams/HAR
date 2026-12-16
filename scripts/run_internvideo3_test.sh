#!/usr/bin/env bash
# InternVideo3-actieclassificatie op de video uit configs/baseline.yaml.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=run_common.sh
source "$SCRIPT_DIR/run_common.sh" "$@"

if ! "$PYTHON" -c "import torch, torchvision, transformers" 2>/dev/null; then
    echo "ERROR: InternVideo3-dependencies ontbreken (torch/torchvision/transformers); draai met --upgrade." >&2
    exit 1
fi

echo "InternVideo3 downloadt bij de eerste run yanziang/InternVideo3-8B-Instruct"
echo "naar de Hugging Face-cache (remote code, eenmalig, ~18 GB in bf16)."

echo "[4/4] InternVideo3-actieclassificatie uitvoeren..."

EXIT_CODE=0
"$PYTHON" -u src/run_action_test.py --config configs/baseline.yaml --model internvideo3 "$@" || EXIT_CODE=$?
if [ "$EXIT_CODE" -eq 0 ]; then
    echo
    echo "Klaar. Actievoorspellingen staan in outputs/Disassembly1/internvideo3."
else
    echo
    echo "ERROR: InternVideo3-test is gestopt met code $EXIT_CODE." >&2
fi
exit "$EXIT_CODE"
