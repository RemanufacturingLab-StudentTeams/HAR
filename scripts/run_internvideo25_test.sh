#!/usr/bin/env bash
# InternVideo2.5-actieclassificatie met de gepinde transformers 4.47-runtime.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=run_common.sh
source "$SCRIPT_DIR/run_common.sh" "$@"

if ! "$PYTHON" -c "import torch, torchvision, transformers, timm, einops, sentencepiece, google.protobuf" 2>/dev/null; then
    echo "ERROR: InternVideo2.5-dependencies ontbreken (torch/torchvision/transformers/timm/einops/sentencepiece/protobuf); draai met --upgrade." >&2
    exit 1
fi
echo "InternVideo2.5 downloadt bij de eerste run OpenGVLab/InternVideo2_5_Chat_8B"
echo "naar de Hugging Face-cache (remote code, eenmalig, ~16 GB in bf16)."
echo "flash-attn is optioneel: de adapter gebruikt hem automatisch als hij is"
echo "geinstalleerd en valt anders terug op eager attention."
if [ ! -d "third_party/vitra_runtime/transformers" ]; then
    echo "[3/5] Gepinde transformers 4.47-runtime installeren..."
    "$PYTHON" -m pip install --quiet --disable-pip-version-check --no-deps --target third_party/vitra_runtime -r requirements-vitra.txt
fi
echo "InternVideo2.5 draait in een subprocess met transformers 4.47.1."
echo "[4/4] InternVideo2.5-actieclassificatie uitvoeren..."
EXIT_CODE=0
"$PYTHON" -u src/run_action_test.py --config configs/baseline.yaml --model internvideo25 "$@" || EXIT_CODE=$?
if [ "$EXIT_CODE" -eq 0 ]; then
    echo
    echo "Klaar. Actievoorspellingen staan in outputs/Disassembly1/internvideo25."
else
    echo
    echo "ERROR: De InternVideo2.5-test is gestopt met code $EXIT_CODE." >&2
fi
exit "$EXIT_CODE"
