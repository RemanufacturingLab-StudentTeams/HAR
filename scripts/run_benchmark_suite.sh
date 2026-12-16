#!/usr/bin/env bash
# Eerst de unittests, daarna het taakbewuste benchmarkrapport.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
"$SCRIPT_DIR/run_unit_tests.sh" "$@"
"$SCRIPT_DIR/run_compare_models.sh" "$@"
