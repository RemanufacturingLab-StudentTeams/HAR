#!/usr/bin/env bash
# Zet de resultaten van run_asr_test.sh om naar een Excel-bestand voor de spreker.
# Voorbeeld: scripts/run_asr_excel.sh outputs/opname_3min --vanaf 88
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_ROOT"

VENV_DIR="$PROJECT_ROOT/.venv-asr"
if [ -x "$VENV_DIR/bin/python" ]; then
    PYTHON="$VENV_DIR/bin/python"
elif [ -x "$VENV_DIR/Scripts/python.exe" ]; then
    PYTHON="$VENV_DIR/Scripts/python.exe"
else
    PYTHON="$VENV_DIR/bin/python"
fi
if [ ! -x "$PYTHON" ]; then
    echo "ERROR: .venv-asr ontbreekt. Draai eerst scripts/run_asr_test.sh." >&2
    exit 1
fi
if [ "$#" -eq 0 ]; then
    echo "Gebruik: scripts/run_asr_excel.sh outputs/opname_3min [--vanaf 88]"
    exit 1
fi

"$PYTHON" src/asr_naar_excel.py "$@"
