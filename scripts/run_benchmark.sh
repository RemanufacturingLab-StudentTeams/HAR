#!/usr/bin/env bash
# Alias voor run_compare_models.sh: taakbewust benchmarkrapport.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec "$SCRIPT_DIR/run_compare_models.sh" "$@"
