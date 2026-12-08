"""Experiment 2 paths and fixed settings. Everything Experiment 2 writes stays inside this folder."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
EXP1 = os.path.join(os.path.dirname(HERE), "exp1_gap_regularisation")
sys.path.insert(0, EXP1)  # reuse Experiment 1's model and encoding code (CLIPLoRA, encode_*)

DATA = os.environ.get("COCO_DATA", os.path.join(os.path.dirname(HERE), "data", "coco_splits"))  # built by ../prepare_data.py
EXP1_RUNS = os.path.join(EXP1, "runs")             # LoRA checkpoints trained in Experiment 1
CACHE = os.path.join(HERE, "cache")                # fp16 embeddings (regenerable, deleted after the run)
RESULTS = os.path.join(HERE, "results")

SEEDS = (0, 1, 2)
FAMILIES = {  # Experiment 1 configs chosen on validation, see exp1_gap_regularisation/results/selection.json
    "nce": "InfoNCE",
    "swd0.03": "InfoNCE+SWD",
    "geo0.3": "InfoNCE+KL-geo",
    "swd0.03_geo0.3": "InfoNCE+SWD+KL-geo",
}
MODELS = ["zeroshot"] + [f"{f}_s{s}" for f in FAMILIES for s in SEEDS]

KS = (1, 5, 10, 20, 50)        # k-occurrence N_k
BANK_KMAX = 50                 # largest k used for the caption-bank statistics
HUB_FRAC = 0.01                # hubs = top 1% of images by N_10 of the uncorrected model

# Validation grids (selection by mean validation R@10 over the seeds of a family; test never used)
GRID_K = (5, 10, 20, 50)
GRID_BETA = (0.0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0)
GRID_GAMMA = (0.05, 0.1, 0.2, 0.3)       # QAGP-H projection strength
GRID_TAU = (0.005, 0.0075, 0.01, 0.0125, 0.015, 0.02, 0.03)   # inverted-softmax / QB-Norm temperature
GRID_QK = (10, 20, 50)                 # QAGP-Q: bank neighbours of the query
GRID_QTQ = (0.01, 0.03)                # QAGP-Q: softmax temperature over them
GRID_QG = (0.02, 0.04, 0.06, 0.08, 0.1)  # QAGP-Q: projection step
GRID_QTAU = (0.01, 0.0125, 0.015)      # QAGP-Q: IS temperature of the index
METHODS = ("csls", "is", "qbnorm", "qagp", "qagpq")  # hub corrections compared with raw

# HNSW (same as Experiment 1)
EF = (10, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024)
BUDGETS = (300, 500, 1000)
