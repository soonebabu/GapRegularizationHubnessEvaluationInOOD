#!/usr/bin/env bash
# Experiment 1b: Experiment 1 with FULL fine-tuning instead of LoRA. Resumable. Same grid, same validation-only
# selection, same seeds as exp1_gap_regularisation. Only added step: choose the learning rate (step 0).
#   step 0  InfoNCE seed 0 at lr in {5e-6, 1e-5, 2e-5} (runs_lr/), pick best val R@10   -> results/lr_choice.json
#   step 1  stage A, seed 0: the 28 Experiment 1 settings at that lr                      -> runs/
#   step 2  validation-only selection (analyze)                                           -> results/selection.json
#   step 3  stage B: InfoNCE + selected settings, seeds 1, 2
#   step 4  final analysis                                                                -> results/final.md etc.
set -euo pipefail
cd "$(dirname "$0")"
export TOKENIZERS_PARALLELISM=false
PY=../.venv/bin/python
mkdir -p logs runs runs_lr results

done_train() { [[ -f $1/train_log.json ]] && $PY -c "import json,sys;sys.exit(0 if json.load(open('$1/train_log.json'))['done'] else 1)"; }

echo "== step 0: learning rate $(date)"
for lr in 5e-6 1e-5 2e-5; do
  d=runs_lr/nce_lr${lr}_s0
  done_train $d || $PY train_full.py --name nce_lr${lr} --seed 0 --lr $lr --runs_dir runs_lr > logs/lr_${lr}.train.log 2>&1
  grep -h " ep 10 " logs/lr_${lr}.train.log || true
done
LR=$($PY - <<'P'
import json,glob
best={}
for f in glob.glob("runs_lr/*/train_log.json"):
    L=json.load(open(f)); best[L["config"]["name"].split("_lr")[1]]=L["best_val_r10"]
lr=max(best,key=best.get)
json.dump({"val_r10_by_lr":best,"chosen_lr":lr},open("results/lr_choice.json","w"),indent=2)
print(lr)
P
)
echo "chosen lr = $LR"
if [[ ! -d runs/nce_s0 ]]; then
  cp -r runs_lr/nce_lr${LR}_s0 runs/nce_s0
  $PY -c "import json;p='runs/nce_s0/';[json.dump({**(d:=json.load(open(p+f))),**({'name':'nce'} if f=='config.json' else {'config':{**d['config'],'name':'nce'}})},open(p+f,'w'),indent=2) for f in ('config.json','train_log.json')]"
fi

job() {  # job <name> <seed> [train args]
  local name=$1 seed=$2; shift 2; local d=${name}_s${seed}
  done_train runs/$d || $PY train_full.py --name $name --seed $seed --lr $LR "$@" > logs/$d.train.log 2>&1
  [[ -f runs/$d/eval.json ]] || $PY evaluate_full.py --run $d > logs/$d.eval.log 2>&1
  grep -h "^\[$d\] t2i5k" logs/$d.eval.log || true
}

echo "== step 1: stage A $(date)"
job nce 0
for la in 0.01 0.03 0.1 0.3 1 3 10 30; do job swd${la} 0 --align swd --lambda_align $la; done
for lg in 0.3 1 3; do job geo${lg} 0 --lambda_geo $lg; done
for la in 0.03 0.1 0.3 1 3 10 30; do for lg in 0.3 1; do
  job swd${la}_geo${lg} 0 --align swd --lambda_align $la --lambda_geo $lg; done; done
for la in 1 10; do job cen${la} 0 --align centroid --lambda_align $la; done

echo "== step 2: selection $(date)"
$PY analyze_full.py > logs/analyze_stageA.out 2>&1 || { tail -20 logs/analyze_stageA.out; exit 1; }
cat results/selection.json

echo "== step 3: stage B $(date)"
NAMES=$($PY -c "import json;s=json.load(open('results/selection.json'))['selected'];print(' '.join(sorted(set(['nce',*s.values()]))))")
for seed in 1 2; do for n in $NAMES; do
  args=$($PY -c "
import json;c=json.load(open('runs/${n}_s0/config.json'))
print(f\"--align {c['align']} --lambda_align {c['lambda_align']} --lambda_geo {c['lambda_geo']}\")")
  job $n $seed $args
done; done

echo "== step 4: final analysis $(date)"
$PY analyze_full.py > logs/analyze_final.out 2>&1 || { tail -20 logs/analyze_final.out; exit 1; }
cat results/final.md
echo "ALL DONE $(date)"
