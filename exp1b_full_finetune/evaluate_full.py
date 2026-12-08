"""Experiment 1 test evaluation for full fine-tuned checkpoints (exp1_gap_regularisation/evaluate.py unchanged)."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "exp1_gap_regularisation"))
import evaluate as E
from model_full import CLIPFull

E.CLIPLoRA = CLIPFull
if __name__ == "__main__":
    E.main()
