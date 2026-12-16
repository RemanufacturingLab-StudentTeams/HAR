#!/usr/bin/env bash
# VITRA zero-shot handactie-voorspelling (optioneel met HaWoR/MoGe/MANO).
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=run_common.sh
source "$SCRIPT_DIR/run_common.sh" "$@"

if ! "$PYTHON" -c "import sys; sys.path.insert(0, 'third_party/VITRA'); import vitra.models" 2>/dev/null; then
    echo "ERROR: de VITRA-repo is niet gevonden of niet importeerbaar." >&2
    echo "Clone hem eenmalig vanuit de projectmap:" >&2
    echo "  git clone https://github.com/microsoft/VITRA.git third_party/VITRA" >&2
    echo "Installeer daarna de runtime-dependencies met:" >&2
    echo "  scripts/run_vitra_test.sh --upgrade" >&2
    exit 1
fi
if ! "$PYTHON" -c "import sentencepiece, accelerate, transformers, scipy, smplx, pytorch_lightning, omegaconf, skimage, utils3d, yacs, trimesh" 2>/dev/null; then
    echo "ERROR: VITRA-runtime (sentencepiece/accelerate/transformers/scipy/HaWoR-dependencies) ontbreekt;" >&2
    echo "draai dit script met --upgrade om requirements.txt opnieuw te installeren." >&2
    exit 1
fi
echo "Let op: VITRA laadt Paligemma2 (google/paligemma2-3b-mix-224) en heeft daarvoor"
echo "Hugging Face-toegang nodig. Vraag die aan op de modelpagina en log in met 'hf auth login'."
echo "Het 3B-checkpoint (~12 GB) wordt bij de eerste run naar de HF-cache gedownload."
echo "Let op: de HaWoR/MANO-handreconstructie vereist MANO_RIGHT.pkl in"
echo "third_party/VITRA/weights/mano (registratie/licentie via https://mano.is.tue.mpg.de/)."
echo "Zonder dat bestand stopt pass 1 met een uitleg; de VITRA-inferentie zelf kan wel verder"
echo "met een bestaand statebestand (vitra_state_path of vitra_states_path)."
echo "Let op: VITRA is getraind met transformers 4.47.1. Deze stap draait daarom in"
echo "een subprocess met third_party/vitra_runtime op de PYTHONPATH; de hoofd-venv"
echo "blijft op transformers 5.x voor SAM3."
if [ ! -d "third_party/vitra_runtime/transformers" ]; then
    echo "[3/5] VITRA-runtime (transformers 4.47.1) installeren..."
    "$PYTHON" -m pip install --quiet --disable-pip-version-check --no-deps --target third_party/vitra_runtime -r requirements-vitra.txt
fi
echo "[4/4] VITRA-test uitvoeren..."
EXIT_CODE=0
"$PYTHON" -u src/run_vitra_test.py --config configs/baseline.yaml "$@" || EXIT_CODE=$?
if [ "$EXIT_CODE" -eq 0 ]; then
    echo
    echo "Klaar. Actievoorspellingen staan in outputs/Disassembly1/vitra."
else
    echo
    echo "ERROR: De VITRA-test is gestopt met code $EXIT_CODE." >&2
fi
exit "$EXIT_CODE"
