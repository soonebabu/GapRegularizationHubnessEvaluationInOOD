#!/usr/bin/env bash
# Stage A extension (amendment, added after swd0.3/swd1 showed lambda_a=0.3 already closes ~80% of the gap):
# smaller alignment weights. Same seed, same validation-only selection rule.
set -euo pipefail
cd "$(dirname "$0")"
export TOKENIZERS_PARALLELISM=false
PY=../.venv/bin/python
until grep -q "STAGE A DONE" logs/stageA.out; do sleep 30; done
done_train() { [[ -f runs/$1/train_log.json ]] && $PY -c "import json,sys;sys.exit(0 if json.load(open('runs/$1/train_log.json'))['done'] else 1)"; }
job() { local name=$1 seed=$2; shift 2; local d=${name}_s${seed}
  done_train $d || $PY train.py --name $name --seed $seed "$@" > logs/$d.train.log 2>&1
  [[ -f runs/$d/eval.json ]] || $PY evaluate.py --run $d > logs/$d.eval.log 2>&1
  grep -h "^\[$d\] t2i5k" logs/$d.eval.log || true; }
for la in 0.01 0.03 0.1; do job swd${la} 0 --align swd --lambda_align $la; done
for la in 0.03 0.1 0.3; do for lg in 0.3 1; do job swd${la}_geo${lg} 0 --align swd --lambda_align $la --lambda_geo $lg; done; done
echo "STAGE A-EXT DONE"
