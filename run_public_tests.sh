#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/code/analysis:$ROOT/code/sensitivity:$ROOT/synthetic_data:$ROOT/code"
export PYTHONSAFEPATH=1
export PYTHONDONTWRITEBYTECODE=1
python -P -m unittest discover -s tests -p 'test*.py' -v
python -P -m unittest discover -s tests/analysis -p 'test*.py' -v
python -P -m unittest discover -s tests/sensitivity -p 'test*.py' -v
python -P code/verify_aggregates.py
