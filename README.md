# Gap Regularization and Hubness Evaluation for Cross-Modal Retrieval

CLIP ViT-B/32 fine-tuned on MS-COCO (Karpathy splits), evaluated on text→image search over a 65K-image index.

## Experiments

- **`exp1_gap_regularisation/`**: LoRA fine-tuning with InfoNCE plus a sliced-Wasserstein gap loss and/or a KL geometry loss. It tests whether closing the modality gap raises retrieval recall. It does not: the gap closes, but recall drops slightly.
- **`exp1b_full_finetune/`**: Experiment 1 repeated with full fine-tuning instead of LoRA.
- **`exp2_hubness/`**: Post-hoc hubness analysis on Experiment 1's models. A hub correction plus a query-aware local projection (QAGP-Q) raises 65K R@10 by about +2.8 over InfoNCE.

## Data

Only **MS-COCO 2014** is needed:

- `train2014.zip`, `val2014.zip`, `annotations_trainval2014.zip` from <https://cocodataset.org/#download>
- the Karpathy split, fetched automatically from Hugging Face (`yerevann/coco-karpathy`)

One command downloads both and builds the splits (train 40K, val 1K, test 5K, distractors 60K):

```bash
python prepare_data.py          # images -> data/coco_raw, split files -> data/coco_splits
```

If COCO is already on disk, run `python prepare_data.py --coco_root /path/to/coco --skip_download`.
To keep the split files somewhere else, set `export COCO_DATA=/path/to/coco_splits`.

## Run

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt   # torch from the cu128 index for recent GPUs

cd exp1_gap_regularisation && bash run_exp1.sh && bash run_ext.sh && bash run_seeds.sh && ../.venv/bin/python analyze.py
cd ../exp1b_full_finetune  && bash run_full.sh
cd ../exp2_hubness         && bash run_exp2.sh      # needs Experiment 1's checkpoints (runs/*/lora_best.pt)
```

Checkpoints and embeddings are not stored in this repo. The scripts write them to each experiment's `runs/` folder.
