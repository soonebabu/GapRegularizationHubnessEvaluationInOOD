# Experiment 1b: Experiment 1 with full fine-tuning instead of LoRA

**Question.** Is LoRA what holds Experiment 1 back, and is full fine-tuning worth its cost? Same loss
(`InfoNCE + λa·d·SW₂² + λg·KL-geo`), same data, grid, selection rule, seeds and test protocol as
[`../exp1_gap_regularisation`](../exp1_gap_regularisation/README.md). The only differences:

* all 151,277,312 CLIP weights are trained (LoRA: 1,966,080); logit scale still frozen at 100;
* the KL-geo teacher is a separate frozen copy of zero-shot CLIP (LoRA disabled its adapters instead);
* the learning rate is re-chosen (step 0): LoRA's 2e-4 is far too high for full fine-tuning.
  InfoNCE seed 0 at lr ∈ {5e-6, 1e-5, 2e-5}; the best val R@10 is used for every run. Fixed before any test result.

Code: `model_full.py` (CLIPFull, same interface as CLIPLoRA). `train_full.py`, `evaluate_full.py`, `analyze_full.py`
run Experiment 1's `train.py`, `evaluate.py`, `analyze.py` unchanged with the model swapped. `runs/zeroshot` links to
Experiment 1's zero-shot run. `bench.py` times one training step for LoRA vs full on a fixed GPU batch.

```bash
bash run_full.sh                 # resumable: lr check, stage A (28), selection, stage B (seeds 1, 2), analysis
../.venv/bin/python bench.py     # -> results/bench.json
```

## Compute cost (bench.py, RTX 5090, batch 256, fp16 autocast)

| | trainable params | ms / step | ms / step with KL-geo teacher | peak GPU memory | checkpoint |
|---|---|---|---|---|---|
| LoRA | 1.97 M | 65.8 | 98.9 | 6.9 GB | 7.9 MB |
| full fine-tuning | 151.3 M | 87.0 (1.32×) | 111.1 (1.12×) | 10.3 GB (10.9 with teacher) | 303 MB (fp16) |

Results: `results/final.md`, `results/lr_choice.json`, `results/selection.json`, `results/bootstrap.json`.

## Results (finished 2026-12-04; test, mean ± std over 3 seeds; lr 1e-5 chosen on validation)

| model (selected on validation) | 65K R@10 full | 65K R@10 LoRA | full − LoRA [95% CI] | vs full InfoNCE [95% CI] | gap | HNSW ndis@90 |
|---|---|---|---|---|---|---|
| InfoNCE | **48.18 ± 0.36** | 47.12 | +1.06 [0.70, 1.42] | – | 0.862 | **470** |
| + SWD (λa 0.03) | 48.10 ± 0.16 | 46.87 | +1.23 [0.87, 1.59] | −0.08 [−0.28, 0.12], p = 0.41 | 0.629 | 499 |
| + KL-geo (λg 0.3) | **48.27 ± 0.14** | 46.53 | +1.73 [1.38, 2.08] | +0.09 [−0.17, 0.34], p = 0.49 | 0.901 | 582 |
| + SWD + KL-geo (0.03, 0.3) | 47.83 ± 0.28 | 46.47 | +1.37 [1.02, 1.72] | −0.35 [−0.61, −0.09], p = 0.008 | 0.810 | 588 |
| + SWD + KL-geo (0.1, 0.3) (gap-at-iso-recall) | 47.16 ± 0.18 | – | – | −1.01 [−1.35, −0.69], p < 0.001 | 0.487 | 592 |

All full − LoRA differences p < 0.001 (`compare_lora.py` → `results/vs_lora.md`). Relaxation chain holds on 39/39 runs.

**Reading.** Full fine-tuning is better than LoRA for every model (+1.1 to +1.7 R@10 on 65K). It also removes most of
the penalty of the light regularisers: SWD and KL-geo are now statistically tied with InfoNCE (with LoRA they were
−0.25 and −0.58, p < 0.001), but none of them beats it, and SWD + KL-geo still loses. Strong SWD costs much less
recall than under LoRA (λa = 10: −1.7 vs −4.5 at seed 0) and makes HNSW cheaper (ndis@90 398 vs 473). Cost: ~24 s per
epoch vs ~21 s for LoRA (data loading dominates), ~4 min per training run, 14.3 GB peak GPU memory, 303 MB per checkpoint.
