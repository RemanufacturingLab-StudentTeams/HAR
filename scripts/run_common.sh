#!/usr/bin/env bash
# Gedeelde setup voor alle scripts/run_*.sh: venv + pip fast-check.
#
# Gebruik vanuit een startscript:
#   source "$SCRIPT_DIR/run_common.sh" "$@"
#
# Na afloop staan VENV_DIR en PYTHON in de omgeving en is de projectmap
# actief. Het script retourneert 1 bij een fout; de caller moet dan stoppen.
#
# Portability: zoekt python3/python op PATH en maakt een .venv aan als die
# nog niet bestaat. Een .venv van een andere pc of Python-versie wordt
# automatisch opnieuw aangemaakt. Git is alleen nodig als packages
# geinstalleerd moeten worden (requirements bevat git-URL's).

_SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
_PROJECT_ROOT="$(cd -- "$_SCRIPT_DIR/.." && pwd)"
cd "$_PROJECT_ROOT" || {
    echo "ERROR: Kan de projectmap niet openen." >&2
    return 1 2>/dev/null || exit 1
}

# Mappen die niet in git staan maar wel nodig zijn voor modeldownloads.
mkdir -p models data outputs

VENV_DIR="$_PROJECT_ROOT/.venv"

_venv_python() {
    if [ -x "$VENV_DIR/bin/python" ]; then
        echo "$VENV_DIR/bin/python"
    elif [ -x "$VENV_DIR/Scripts/python.exe" ]; then
        echo "$VENV_DIR/Scripts/python.exe"
    else
        echo "$VENV_DIR/bin/python"
    fi
}

PYTHON="$(_venv_python)"
HASH_FILE="$VENV_DIR/.duplo_req_hash.txt"
FORCE_UPGRADE=0
for _arg in "$@"; do
    case "$_arg" in
        --upgrade|--upgrade=*) FORCE_UPGRADE=1 ;;
    esac
done
unset _arg

export PYTHONUTF8=1
export PYTHONIOENCODING=utf-8
export PIP_DISABLE_PIP_VERSION_CHECK=1

_find_python() {
    local candidate
    for candidate in python3 python; do
        if command -v "$candidate" >/dev/null 2>&1; then
            if "$candidate" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)' >/dev/null 2>&1; then
                PYTHON_CMD=("$candidate")
                return 0
            fi
            echo "Waarschuwing: $candidate is ouder dan Python 3.10 en wordt overgeslagen." >&2
        fi
    done
    return 1
}

if ! _find_python; then
    echo "ERROR: Python 3.10 of nieuwer is niet gevonden." >&2
    echo "Installeer Python 3 via je pakketbeheerder en probeer opnieuw." >&2
    return 1 2>/dev/null || exit 1
fi

# --- Bestaande venv controleren; een venv van een andere pc is onbruikbaar ---
if [ -e "$VENV_DIR" ]; then
    if [ ! -x "$PYTHON" ]; then
        echo "[1/3] Bestaande .venv hoort niet bij deze omgeving; opnieuw aanmaken..."
        rm -rf "$VENV_DIR"
    elif ! "$PYTHON" -c "import sys" >/dev/null 2>&1; then
        echo "[1/3] Bestaande .venv is beschadigd; opnieuw aanmaken..."
        rm -rf "$VENV_DIR"
    fi
fi

CREATED_VENV=0
if [ ! -x "$PYTHON" ]; then
    echo "[1/3] Virtuele omgeving aanmaken met ${PYTHON_CMD[*]}..."
    if ! "${PYTHON_CMD[@]}" -m venv "$VENV_DIR"; then
        echo "ERROR: Aanmaken van de virtuele omgeving is mislukt." >&2
        echo "Op Debian/Ubuntu is meestal 'sudo apt install python3-venv' nodig." >&2
        return 1 2>/dev/null || exit 1
    fi
    CREATED_VENV=1
    PYTHON="$(_venv_python)"
else
    echo "[1/3] Bestaande virtuele omgeving gebruiken."
fi

if [ "$CREATED_VENV" -eq 1 ]; then
    "$PYTHON" -m pip install --quiet --prefer-binary --disable-pip-version-check --upgrade pip
fi

# --- NVIDIA-GPU: CUDA-build van torch installeren voordat de overige
# requirements worden geinstalleerd, zodat er geen CPU-variant in de venv
# belandt. ---
if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
    echo "[CUDA] NVIDIA-GPU gevonden; CUDA-torch controleren..."
    if ! "$PYTHON" src/duplo/cuda_torch_setup.py; then
        echo "Waarschuwing: CUDA-torch kon niet worden geinstalleerd." >&2
        echo "Er wordt zo nodig een standaard torch-build gebruikt; gebruik eventueel --device cpu." >&2
    fi
fi

# --- pip fast-check: sla install over als requirements ongewijzigd zijn ---
SKIP_INSTALL=0
CURRENT_HASH=""
SAVED_HASH=""
if [ "$FORCE_UPGRADE" -eq 0 ] && [ -f "$HASH_FILE" ] && [ -f requirements.txt ]; then
    CURRENT_HASH="$("$PYTHON" -c 'import hashlib,pathlib; print(hashlib.sha256(pathlib.Path("requirements.txt").read_bytes()).hexdigest())' 2>/dev/null || true)"
    SAVED_HASH="$(cat "$HASH_FILE" 2>/dev/null || true)"
    if [ -n "$CURRENT_HASH" ] && [ "$CURRENT_HASH" = "$SAVED_HASH" ]; then
        SKIP_INSTALL=1
    fi
fi

if [ "$SKIP_INSTALL" -eq 1 ]; then
    echo "[2/3] Requirements ongewijzigd, pip install overgeslagen."
else
    echo "[2/3] Python packages controleren en installeren..."
    if ! command -v git >/dev/null 2>&1; then
        echo "ERROR: Git is nodig voor een aantal requirements (git-URL's)." >&2
        echo "Installeer Git via je pakketbeheerder en probeer opnieuw." >&2
        return 1 2>/dev/null || exit 1
    fi
    if ! "$PYTHON" -m pip install --prefer-binary --disable-pip-version-check -r requirements.txt; then
        echo "ERROR: Een of meer packages konden niet worden geinstalleerd." >&2
        echo "Controleer je internetverbinding en of Python 3.10+ geschikt is" >&2
        echo "voor alle packages; draai dit script daarna opnieuw." >&2
        return 1 2>/dev/null || exit 1
    fi
    "$PYTHON" -c 'import hashlib,pathlib; print(hashlib.sha256(pathlib.Path("requirements.txt").read_bytes()).hexdigest())' > "$HASH_FILE"
fi

echo "[3/3] Imports verifieren..."
if ! "$PYTHON" -c "import cv2, numpy, pandas, torch, yaml, tqdm; print('Alle vereiste imports zijn beschikbaar.')"; then
    echo "ERROR: De Python-omgeving is niet compleet." >&2
    return 1 2>/dev/null || exit 1
fi

export VENV_DIR
export PYTHON
export DUPLO_COMMON_OK=1
