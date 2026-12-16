#!/usr/bin/env bash
# InternVideo2-actieclassificatie op de video uit configs/baseline.yaml.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=run_common.sh
source "$SCRIPT_DIR/run_common.sh" "$@"

if ! "$PYTHON" -c "import torch, transformers, timm, einops, open_clip" 2>/dev/null; then
    echo "ERROR: InternVideo2-dependencies ontbreken (torch/transformers/timm/einops/open_clip_torch); draai met --upgrade." >&2
    exit 1
fi

echo "InternVideo2 downloadt bij de eerste run OpenGVLab/InternVideo2_CLIP_S"
echo "naar de Hugging Face-cache (remote code, eenmalig)."
echo "flash-attn is niet nodig: de configuratie gebruikt gewone attention."

echo "[4/4] InternVideo2-actieclassificatie uitvoeren..."

EXIT_CODE=0
"$PYTHON" -u src/run_action_test.py --config configs/baseline.yaml --model internvideo2 "$@" || EXIT_CODE=$?
if [ "$EXIT_CODE" -eq 0 ]; then
    echo
    echo "Klaar. Actievoorspellingen staan in outputs/Disassembly1/internvideo2."
else
    echo
    echo "ERROR: InternVideo2-test is gestopt met code $EXIT_CODE." >&2
fi
exit "$EXIT_CODE"
