#!/usr/bin/env bash
# Chains the pipeline after run_exp1.sh / run_ext.sh: wait for stage A + extension -> validation-only selection
# -> stage B seeds 1,2 -> final analysis. Resumable.
set -euo pipefail
cd "$(dirname "$0")"
PY=../.venv/bin/python
until grep -q "STAGE A-EXT DONE" logs/stageA.out 2>/dev/null; do sleep 60; done
$PY analyze.py > logs/analyze_stageA.out 2>&1
bash run_seeds.sh
$PY analyze.py > logs/analyze_final.out 2>&1
echo "ALL DONE"
