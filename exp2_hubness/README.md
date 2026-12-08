# Experiment 2 — Hubness: measure it, remove it, and project queries locally

**Question.** Experiment 1 showed that closing the modality gap does not raise recall. Does *hubness* (a few images
appearing in the top-10 of many unrelated captions) limit recall instead, and can a training-free correction plus a
query-aware geometry step beat plain InfoNCE?

**Answer (test, InfoNCE, 3 seeds, 65K index).** Yes.

| | R@1 | R@10 | R@10 (5K) | skew N10 | irrelevant top-10 slots | HNSW ndis@90 | R@10 at 500 ndis |
|---|---|---|---|---|---|---|---|
| InfoNCE only | 19.13 | 47.11 | 81.73 | 3.24 | 41.10% | 478 | 45.24 |
| + inverted softmax (best plain hub correction) | 21.34 | 49.49 | 82.82 | 1.35 | 42.18% | 515 | 47.17 |
| **+ QAGP-Q (hub correction + query-aware local projection)** | **21.50** | **49.89** | **83.11** | 1.41 | **40.73%** | **441** | **47.65** |

QAGP-Q vs InfoNCE only: **+2.77 R@10 [2.38, 3.17]**, +2.37 R@1, p < 0.001 (paired cluster bootstrap, 10K resamples).
QAGP-Q vs the best plain hub correction: +0.39 R@10 [0.22, 0.57], p < 0.001. It was chosen on validation for every
model family before the test set was read. It is the only method that also lowers the share of category-irrelevant
top-10 results, and it makes HNSW search 8% cheaper than plain InfoNCE.

## Method

Everything is post hoc on Experiment 1's checkpoints; nothing is retrained. The reference **caption bank** is the 200K
captions of the 40K training images, so no bank caption describes an image of the test or validation index.

1. **Hubness.** Exact top-k (k = 1, 5, 10, 20, 50) of the 25K test captions over the 65K index. Per image, the
   k-occurrence N_k counts how many queries have it in their top-k. Reported: skew (Fisher-Pearson g1, biased),
   anti-hub %, share of all slots held by the top 1% / 5% of images, max and percentiles.
2. **Useful vs harmful hubs.** Hubs are the top 1% of images by raw N10. Each top-10 slot is labelled correct,
   relevant (COCO category Jaccard ≥ 0.5 with the query's image) or irrelevant. A hub is *harmful* if more than half its
   appearances are irrelevant, *useful* otherwise. Labels are used for diagnosis only, never by a method.
3. **Hub corrections** (per-image penalty, one inner product, HNSW-compatible):
   CSLS `s = q·x − β r_k(x)`; inverted softmax (IS) `s = q·x − τ log Σ_c exp(c·x/τ)`; QB-Norm (IS only for queries whose
   raw top-1 is in the bank's activation set).
4. **QAGP-Q, query-aware local projection.** `q' = (1−γ) q + γ Σ_j softmax(q·c_j/t) v_j` over the K bank captions c_j
   nearest to q, where v_j is the training image paired with c_j. The index is the IS index. Each query takes a small
   step across the gap along its own neighbourhood of real image–caption pairs, instead of the global shift that
   hurt in v1/v2. Selected for InfoNCE: K = 10, t = 0.03, γ = 0.08, τ = 0.015.
5. **QAGP-H, index-side projection** (also tested): `x' = (1−γ) x + γ h_k(x)`, with h_k(x) the mean of the bank captions
   nearest to x, plus the CSLS penalty. Same recall as IS and cheaper search (ndis@90 480), but no recall gain.

All hyperparameters are chosen on the **validation index** (1K val images + 16.3K other Karpathy-val/pool images, 5K val
captions) by mean val R@10 over a family's seeds (`tune.py`, `results/selection.json`). The test set is read only by
`evaluate.py` and `hnsw_eval.py`.

## Findings

* **Fine-tuning reduces hubness but does not remove it.** N10 skew is 7.46 for zero-shot CLIP and 3.24 for InfoNCE. With
  InfoNCE the top 1% of images still hold 7.4% of all top-10 slots, and 19% of failed queries have a harmful hub in
  their top-10.
* **Hub correction is the lever that Experiment 1's gap loss was not.** All corrections cut skew by about 2.4×, cut the
  N10 of harmful hubs by 66–75%, raise the useful share of hub slots from 72% to 75–76%, and add about 2.4 R@10 points.
* **Global geometric moves hurt; a small local query step helps.** On validation, per-modality centering costs −3.2
  R@10 and the caption profile, useful-hub term, Sinkhorn and a zero-shot ensemble add at most +0.4 over IS. A local query
  projection with γ ≤ 0.1 adds +0.5 (`results/val_ablations.csv`). Larger steps (γ ≥ 0.2) lose recall.
* **After correction, Experiment 1's regularisers stop mattering.** SWD / KL-geo / both + QAGP-Q are within
  −0.10 to −0.15 R@10 of InfoNCE + QAGP-Q (p = 0.17–0.28). Before correction they were −0.24 to −0.65 (p ≤ 0.001).
* **Caveat.** Useful hubs lose appearances as well (−74% for QAGP-Q), only proportionally fewer than harmful ones. The
  methods manage useful hubs by ratio and do not protect them in absolute terms. All numbers are for CLIP ViT-B/32 on
  MS-COCO.

## Files

| file | role |
|---|---|
| `config.py` | paths, model list, grids |
| `hub.py` | exact search, bank statistics, CSLS / IS / QB-Norm / QAGP-H / QAGP-Q, hubness and hub-quality metrics, bootstrap |
| `test_hub.py` | 8 unit tests (exact top-k, CSLS identity r = x·h, MIPS form, skew, labels, QB-Norm gate, projection, bootstrap) |
| `encode.py` | one-off encoding of every split with Experiment 1's checkpoints → `cache/` (~4.4 GB; deleted after the run, regenerated by run_exp2.sh) |
| `tune.py` | validation grid → `results/val_grid.csv`, `results/selection.json` |
| `evaluate.py` | test: retrieval, hubness, useful/harmful hubs → `results/test_eval.csv`, `results/hits/*.npz` |
| `hnsw_eval.py` | faiss HNSW cost per method → `results/hnsw.csv`, `results/hnsw_sweep.csv` |
| `ablations.py` | validation ablations A–F → `results/val_ablations.csv` |
| `analyze.py` | tables + bootstrap + figures → `results/results.md`, `results/bootstrap.json`, `results/figures/` |
| `run_exp2.sh` | everything, in order (~25 min on one RTX 5090) |
