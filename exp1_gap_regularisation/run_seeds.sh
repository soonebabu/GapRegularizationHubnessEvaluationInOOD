#!/usr/bin/env bash
# Stage B: seeds 1, 2 for InfoNCE and every config named in results/selection.json (validation-only selection).
set -euo pipefail
cd "$(dirname "$0")"
export TOKENIZERS_PARALLELISM=false
PY=../.venv/bin/python
NAMES=$($PY -c "import json;s=json.load(open('results/selection.json'))['selected'];print(' '.join(sorted(set(['nce',*s.values()]))))")
echo "stage B configs: $NAMES"
done_train() { [[ -f runs/$1/train_log.json ]] && $PY -c "import json,sys;sys.exit(0 if json.load(open('runs/$1/train_log.json'))['done'] else 1)"; }
for seed in 1 2; do for n in $NAMES; do
  args=$($PY -c "
import json;c=json.load(open('runs/${n}_s0/config.json'))
print(f\"--align {c['align']} --lambda_align {c['lambda_align']} --lambda_geo {c['lambda_geo']}\")")
  d=${n}_s${seed}
  done_train $d || $PY train.py --name $n --seed $seed $args > logs/$d.train.log 2>&1
  [[ -f runs/$d/eval.json ]] || $PY evaluate.py --run $d > logs/$d.eval.log 2>&1
  grep -h "^\[$d\] t2i5k" logs/$d.eval.log || true
done; done
echo "STAGE B DONE"
