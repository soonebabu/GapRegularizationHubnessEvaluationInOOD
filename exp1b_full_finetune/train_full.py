"""Experiment 1 training with FULL fine-tuning: runs exp1_gap_regularisation/train.py unchanged, with the LoRA
model swapped for model_full.CLIPFull. Same arguments as train.py; pass --lr explicitly (LoRA default is 2e-4).
Adds peak GPU memory and total wall time to train_log.json."""
import json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "exp1_gap_regularisation"))
import torch
import train as T
from model_full import CLIPFull

T.CLIPLoRA = CLIPFull
if __name__ == "__main__":
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    T.main()
    a = T.parse_args()
    p = os.path.join(a.runs_dir, f"{a.name}_s{a.seed}", "train_log.json")
    log = json.load(open(p))
    log["mode"] = "full"
    log["wall_time_s"] = time.time() - t0
    log["peak_gpu_mem_gb"] = torch.cuda.max_memory_allocated() / 1e9
    json.dump(log, open(p, "w"), indent=2)
