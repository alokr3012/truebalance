#!/usr/bin/env bash
# Usage: ./verify.sh [path/to/bfb_checker.py]     (set PYTHON to choose the interpreter)
set -euo pipefail
CHECKER=$(realpath "${1:-$(dirname "$0")/../bfb_checker.py}")
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1
PY=${PYTHON:-python3}
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

$PY -m unittest discover -s tests -q
$PY -c "import json
for line in open('testcases/borrowers.jsonl', encoding='utf-8'):
    case = json.loads(line); case.pop('truth'); print(json.dumps(case))" > "$TMP/in.jsonl"
PYTHONHASHSEED=1 $PY run.py --input "$TMP/in.jsonl" --output "$TMP/a.csv"
PYTHONHASHSEED=2 $PY run.py --input "$TMP/in.jsonl" --output "$TMP/b.csv"
cmp "$TMP/a.csv" "$TMP/b.csv" && echo "deterministic"
$PY scripts/check_output.py "$TMP/in.jsonl" "$TMP/a.csv"
$PY "$CHECKER" --problem PS-03 --repo . --run
