#!/usr/bin/env bash
# Experiment 2, end to end (resumable: encoding skips cached models). ~1.5 h on one RTX 5090.
set -euo pipefail
cd "$(dirname "$0")"
export TOKENIZERS_PARALLELISM=false
PY=../.venv/bin/python
mkdir -p logs results
$PY -m pytest -q test_hub.py
$PY encode.py                                              >> logs/encode.log 2>&1
$PY encode.py --bank_img                                   >> logs/encode_bankimg.log 2>&1
$PY tune.py        2>&1 | grep -v -i warn | tee logs/tune.log        # validation only
$PY evaluate.py    2>&1 | grep -v -i warn | tee logs/evaluate.log    # test, selected settings
$PY hnsw_eval.py   2>&1 | grep -v -i warn | tee logs/hnsw.log        # InfoNCE seeds 0-2
$PY ablations.py   2>&1 | grep -v -i warn | tee logs/ablations.log   # validation only
$PY analyze.py     2>&1 | grep -v -i warn | tee logs/analyze.log
echo "EXP2 DONE"
