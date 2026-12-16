#!/usr/bin/env bash
# Automatische unittests (zonder model of GPU).
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=run_common.sh
source "$SCRIPT_DIR/run_common.sh" "$@"

echo "[4/4] Unittests uitvoeren..."

EXIT_CODE=0
"$PYTHON" -m unittest discover -s tests -v || EXIT_CODE=$?
if [ "$EXIT_CODE" -eq 0 ]; then
    echo
    echo "Klaar. Alle unittests zijn geslaagd."
else
    echo
    echo "ERROR: Een of meer unittests zijn mislukt (code $EXIT_CODE)." >&2
fi
exit "$EXIT_CODE"
