# Experiment 1 — Can InfoNCE + sliced-Wasserstein + KL-geometry reduce the modality gap *and* raise retrieval recall on MS-COCO?

Self-contained, re-organised version of the COCO experiments. It reads the existing Karpathy-based splits in
`data/coco_splits` (built by `../prepare_data.py`, override with `COCO_DATA`) read-only and writes nothing outside this folder. Theory: [THEORY.md](THEORY.md).

## Setup (fixed for every run)
* CLIP ViT-B/32 + LoRA (r=32, α=64, q/v projections of both towers, 1,966,080 trainable params). Logit scale is **frozen at 100**.
* Train 40K COCO images, one random caption of 5 per image per epoch. 10 epochs, bs 256, AdamW lr 2e-4, cosine schedule, fp16 autocast. **All losses are computed in fp32.**
* Loss: `L = InfoNCE + λa · d·SW₂²(I,T) + λg · ½ΣKL(P_zero-shot ‖ P_student)` (`losses.py`).
  The SWD uses 256 fresh random directions per step. The geometry KL uses τ = 0.05 and the zero-shot CLIP as teacher.
* **Validation, used for all selection:** 5,000 captions of the 1K val images against a 5K gallery (those 1K + 4K other Karpathy-val images).
  The checkpoint is the epoch with the best val t2i R@10.
* **Test, reported only:** Karpathy 5K test (5K images, 25K captions), plus the 65K gallery (5K test + 60K train-pool distractors)
  for text→image search, HNSW cost, and the gap metrics. The splits are disjoint (asserted in `../prepare_data.py`).

## Protocol (fixed before any result was seen)
**Stage A (seed 0):** InfoNCE; SWD λa ∈ {0.3, 1, 3, 10, 30}; geometry λg ∈ {0.3, 1, 3}; SWD+geometry
λa ∈ {1, 3, 10, 30} × λg ∈ {0.3, 1}; centroid λ ∈ {1, 10} as a reference.

**Selection (validation only), per family (SWD, geometry, SWD+geometry):**
1. `best-recall` = the config with the highest val R@10.
2. `gap-at-iso-recall` = the config with the lowest val gap among those whose val R@10 ≥ InfoNCE val R@10 − 0.5.

**Stage B:** the selected configs and InfoNCE are re-trained with seeds 1 and 2. Test results are reported as mean ± std over 3 seeds.
The significance test is a paired cluster bootstrap of the seed-averaged per-query hits: the 5K test images are resampled with all 5 captions of each kept, with 10,000 resamples.

## Files
| file | role |
|---|---|
| `losses.py` | InfoNCE, scaled SWD, KL geometry, centroid (reference) |
| `test_losses.py` | 11 tests incl. the relaxation chain vs exact W₂ (Hungarian) |
| `train.py` / `evaluate.py` | training with val selection / test evaluation |
| `run_exp1.sh`, `run_seeds.sh` | Stage A / Stage B (resumable) |
| `analyze.py` | tables, bootstrap, figures → `results/` |
| `runs/<name>_s<seed>/` | `train_log.json`, `lora_best.pt`, `eval.json`, `hits.npz` (per-query), `emb_test.npz` |
| `logs/` | raw stdout of every train/eval job (evidence) |

## Reproduce
```bash
cd ProjectDL/coco_exp1
../.venv/bin/python -m pytest -q test_losses.py
bash run_exp1.sh            # stage A (~2.5 h on one RTX 5090)
bash run_seeds.sh           # stage B
../.venv/bin/python analyze.py
```

### Protocol amendment (logged 2026-12-04, before any selection)
After the first two SWD runs, λa = 0.3 had already closed about 80% of the test gap, so the grid was extended downwards
(`run_ext.sh`): SWD λa ∈ {0.01, 0.03, 0.1}; SWD+geo λa ∈ {0.03, 0.1, 0.3} × λg ∈ {0.3, 1}. The selection rule is unchanged and uses validation only.
Only the two test numbers printed in the log (swd0.3, swd1) were seen before this amendment.

## Final results (test, mean ± std over 3 seeds; written by `analyze.py` to `results/final.md`)

| model (selected on validation) | t2i 5K R@1 | t2i 5K R@10 | t2i 65K R@10 | gap ‖Δμ‖ | d·SW₂² | HNSW ndis@90 | R@10 at 500 ndis |
|---|---|---|---|---|---|---|---|
| zero-shot CLIP | 30.51 | 66.82 | 32.15 | 0.827 | 0.694 | 815 | 27.89 |
| **InfoNCE** | **45.14 ± 0.13** | **81.73 ± 0.08** | **47.12 ± 0.12** | 0.883 | 0.790 | **478** | **45.24** |
| InfoNCE + SWD (λa = 0.03) | 45.04 ± 0.06 | 81.60 ± 0.14 | 46.87 ± 0.05 | 0.785 | 0.638 | 500 | 44.79 |
| InfoNCE + KL-geo (λg = 0.3) | 44.57 ± 0.29 | 81.29 ± 0.11 | 46.53 ± 0.09 | 0.893 | 0.806 | 593 | 43.26 |
| InfoNCE + SWD + KL-geo | 44.59 ± 0.11 | 81.23 ± 0.09 | 46.47 ± 0.01 | 0.863 | 0.754 | 604 | 43.19 |

Paired cluster bootstrap vs InfoNCE (65K R@10): SWD −0.25 [−0.40, −0.10], KL-geo −0.58 [−0.82, −0.35],
SWD+KL-geo −0.65 [−0.90, −0.40]; all p < 0.001. The relaxation chain ‖Δμ‖² ≤ d·SW₂² ≤ W₂² ≤ E‖x−y‖² holds on the test
embeddings of all 37 runs.

**Reading.** With the correct d-scaling, SWD is a strong gap closer (λa = 0.3 removes ~80% of the gap, λa ≥ 3 removes
~97%), but every gain in gap costs recall, so validation picks the weakest setting (λa = 0.03). The KL-geometry term keeps
zero-shot neighbourhoods (kNN overlap 0.54 → 0.68) but costs recall and makes HNSW search more expensive. Experiment 2
asks what *does* limit recall: hubness.
