#!/usr/bin/env bash
# Start de desktop-app op Linux (tegenhanger van start.bat).
# Liever het menu in de terminal, of geen beeldscherm (server)? Gebruik terminal.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

if [ -z "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ]; then
    fail "geen grafische omgeving gevonden. Gebruik het menu:  bash terminal.sh"
fi
exec "$PY" gui.py
