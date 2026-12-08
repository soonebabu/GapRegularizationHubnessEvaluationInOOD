#!/usr/bin/env bash
# Experiment 1, resumable. Stage A: lambda sweep on seed 0 (selection uses VALIDATION only).
# Stage B (run_seeds.sh) repeats the selected configs with seeds 1, 2.
set -euo pipefail
cd "$(dirname "$0")"
export TOKENIZERS_PARALLELISM=false
PY=../.venv/bin/python
mkdir -p logs

done_train() { [[ -f runs/$1/train_log.json ]] && $PY -c "import json,sys;sys.exit(0 if json.load(open('runs/$1/train_log.json'))['done'] else 1)"; }
job() {  # job <name> <seed> [train args]
  local name=$1 seed=$2; shift 2; local d=${name}_s${seed}
  done_train $d || $PY train.py --name $name --seed $seed "$@" > logs/$d.train.log 2>&1
  [[ -f runs/$d/eval.json ]] || $PY evaluate.py --run $d > logs/$d.eval.log 2>&1
  grep -h "^\[$d\] t2i5k" logs/$d.eval.log || true
}

$PY -m pytest -q test_losses.py
[[ -f runs/zeroshot/eval.json ]] || $PY evaluate.py --run zeroshot > logs/zeroshot.eval.log 2>&1

SEED=${SEED:-0}
job nce $SEED
for la in 0.3 1 3 10 30; do job swd${la} $SEED --align swd --lambda_align $la; done
for lg in 0.3 1 3;        do job geo${lg} $SEED --lambda_geo $lg; done
for la in 1 3 10 30; do for lg in 0.3 1; do
  job swd${la}_geo${lg} $SEED --align swd --lambda_align $la --lambda_geo $lg; done; done
for la in 1 10;      do job cen${la} $SEED --align centroid --lambda_align $la; done
echo "STAGE A DONE"
