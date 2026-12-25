#!/usr/bin/env bash
# Run every test file, a few at a time. Prints failures in full and exits non-zero if there are any.
set -u
[ $# -eq 0 ] || { echo "Runs every test and takes no arguments. JOBS=2 tools/check.sh runs two files at a time instead of eight."; exit 2; }
cd "$(dirname "$0")/.."
export MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
logs=$(mktemp -d)
trap 'rm -rf "$logs"' EXIT
export logs
one() {
  log="$logs/$(basename "$1").log"
  .venv/bin/python -m pytest -q -p no:cacheprovider -W ignore "$1" > "$log" 2>&1
  code=$?
  [ $code -eq 0 ] && tail -1 "$log" >> "$logs/passed" || { echo "FAILED $1 (exit $code)"; tail -40 "$log"; exit 1; }
}
export -f one
ls tests/test_*.py | xargs -P "${JOBS:-8}" -I{} bash -c 'one {}'
code=$?
echo "$(ls tests/test_*.py | wc -l) files, $(grep -o '[0-9]* passed' "$logs/passed" | awk '{n+=$1} END {print n+0}') tests passed, $(grep -o '[0-9]* skipped' "$logs/passed" | awk '{n+=$1} END {print n+0}') skipped"
exit $code
