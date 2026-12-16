#!/usr/bin/env bash
# SmolVLM2-actieclassificatie op de video uit configs/baseline.yaml.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=run_common.sh
source "$SCRIPT_DIR/run_common.sh" "$@"

if ! "$PYTHON" -c "import torch, transformers, num2words" 2>/dev/null; then
    echo "ERROR: SmolVLM2-dependencies ontbreken (torch/transformers/num2words); draai met --upgrade." >&2
    exit 1
fi

echo "SmolVLM2 downloadt bij de eerste run HuggingFaceTB/SmolVLM2-2.2B-Instruct"
echo "naar de Hugging Face-cache (eenmalig, ~5 GB in bf16)."

echo "[4/4] SmolVLM2-actieclassificatie uitvoeren..."

EXIT_CODE=0
"$PYTHON" -u src/run_action_test.py --config configs/baseline.yaml --model smolvlm2 "$@" || EXIT_CODE=$?
if [ "$EXIT_CODE" -eq 0 ]; then
    echo
    echo "Klaar. Actievoorspellingen staan in outputs/Disassembly1/smolvlm2."
else
    echo
    echo "ERROR: SmolVLM2-test is gestopt met code $EXIT_CODE." >&2
fi
exit "$EXIT_CODE"
