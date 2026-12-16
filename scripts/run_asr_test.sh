#!/usr/bin/env bash
# Spraakannotatie met een eigen omgeving (.venv-asr), los van de hoofd-venv.
# Voorbeelden:
#   scripts/run_asr_test.sh data/opname_3min.m4a --combi small --vanaf 88
#   scripts/run_asr_test.sh data/opname_3min.m4a --models vosk,small,medium
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_ROOT"

mkdir -p models data outputs
VENV_DIR="$PROJECT_ROOT/.venv-asr"
if [ -x "$VENV_DIR/bin/python" ]; then
    PYTHON="$VENV_DIR/bin/python"
elif [ -x "$VENV_DIR/Scripts/python.exe" ]; then
    PYTHON="$VENV_DIR/Scripts/python.exe"
else
    PYTHON="$VENV_DIR/bin/python"
fi

if [ ! -x "$PYTHON" ]; then
    PYTHON_BIN="$(command -v python3 || command -v python || true)"
    if [ -z "$PYTHON_BIN" ]; then
        echo "ERROR: Python 3 is niet gevonden. Installeer Python 3 en probeer opnieuw." >&2
        exit 1
    fi
    echo "[1/3] Omgeving .venv-asr maken..."
    "$PYTHON_BIN" -m venv .venv-asr
    if [ -x "$VENV_DIR/bin/python" ]; then
        PYTHON="$VENV_DIR/bin/python"
    elif [ -x "$VENV_DIR/Scripts/python.exe" ]; then
        PYTHON="$VENV_DIR/Scripts/python.exe"
    fi
    echo "[2/3] Pakketten installeren uit requirements-asr.txt..."
    "$PYTHON" -m pip install --disable-pip-version-check -r requirements-asr.txt
fi
if [ ! -d "models/vosk-model-small-nl-0.22" ]; then
    echo "[3/3] Vosk-model downloaden..."
    "$PYTHON" src/download_vosk.py
fi
if [ "$#" -eq 0 ]; then
    echo "Gebruik: scripts/run_asr_test.sh data/opname.m4a [opties]"
    echo "  scripts/run_asr_test.sh data/opname_3min.m4a --combi small --vanaf 88"
    echo "  scripts/run_asr_test.sh data/opname_3min.m4a --models vosk,small,medium"
    exit 1
fi

"$PYTHON" src/run_asr_test.py "$@"
