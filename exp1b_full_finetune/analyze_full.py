"""Experiment 1 analysis (exp1_gap_regularisation/analyze.py unchanged) on runs/ of this folder -> results/."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
sys.path.insert(0, os.path.join(HERE, "..", "exp1_gap_regularisation"))
import analyze as A
if __name__ == "__main__":
    A.main()
