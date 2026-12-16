#!/usr/bin/env bash
# Het menu in de terminal op Linux (tegenhanger van terminal.bat).
# Zonder kleuren/animaties (bijv. voor een screenreader): terminal.sh --plain
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

exec "$PY" menu.py "$@"
