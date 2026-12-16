#!/usr/bin/env bash
# Gedeelde setup voor start.sh en terminal.sh (niet los starten).
# Maakt .venv aan en installeert requirements.txt, alleen als dat nodig is.
# Daarna is de projectmap actief en wijst $PY naar de Python van de venv.

cd "$(dirname "${BASH_SOURCE[0]}")" || exit 1

VENV=".venv"
PY="$VENV/bin/python"
STAMP="$VENV/.requirements-ok"   # kopie van requirements.txt na een geslaagde installatie

fail() {
    printf '\nFOUT: %s\n' "$1" >&2
    exit 1
}

find_python() {
    local cmd
    for cmd in python3 python; do
        if "$cmd" -c 'import sys; sys.exit(sys.version_info < (3, 10))' >/dev/null 2>&1; then
            echo "$cmd"
            return 0
        fi
    done
    return 1
}

# Ook een .venv van Windows of van een andere pc werkt hier niet: opnieuw maken.
if ! "$PY" -c 'import pip' >/dev/null 2>&1; then
    BASE_PY="$(find_python)" || fail "Python 3.10 of nieuwer is niet gevonden.
Debian/Ubuntu:  sudo apt install python3 python3-venv"
    echo "Eerste keer: Python-omgeving maken..."
    "$BASE_PY" -m venv --clear "$VENV" || fail "de Python-omgeving maken is mislukt.
Debian/Ubuntu:  sudo apt install python3-venv"
fi

if ! cmp -s requirements.txt "$STAMP"; then
    echo "Onderdelen installeren, dit kan een paar minuten duren..."
    "$PY" -m pip install -q --disable-pip-version-check -r requirements.txt \
        || fail "installeren is mislukt. Controleer je internetverbinding en probeer opnieuw."
    cp requirements.txt "$STAMP"
fi
