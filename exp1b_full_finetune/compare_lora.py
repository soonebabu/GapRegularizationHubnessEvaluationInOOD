"""Full fine-tuning vs LoRA (Experiment 1), same model family: paired cluster bootstrap on seed-averaged per-query
hits (10,000 resamples of the 5K test images, all 5 captions kept). -> results/vs_lora.json, results/vs_lora.md"""
import json, os
import numpy as np
L = "../exp1_gap_regularisation/runs"
PAIRS = [("nce", "nce", "InfoNCE"), ("swd0.03", "swd0.03", "+ SWD (λa 0.03)"), ("geo0.3", "geo0.3", "+ KL-geo (λg 0.3)"),
         ("swd0.03_geo0.3", "swd0.03_geo0.3", "+ SWD + KL-geo (0.03, 0.3)")]
KEYS = [("t2i_65k", 2, "65K R@10"), ("t2i_65k", 0, "65K R@1"), ("t2i_5k", 2, "5K R@10"), ("t2i_5k", 0, "5K R@1")]
rng = np.random.default_rng(0)
idx = rng.integers(0, 5000, size=(10000, 5000))
def hits(d, n, k, c):
    return np.mean([np.load(f"{d}/{n}_s{s}/hits.npz")[k][:, c].astype(float) for s in (0, 1, 2)], 0)
out, md = {}, ["| model | metric | LoRA | full | Δ full − LoRA [95% CI] | p |", "|---|---|---|---|---|---|"]
for f, l, lab in PAIRS:
    out[lab] = {}
    for k, c, kl in KEYS:
        d = (hits("runs", f, k, c) - hits(L, l, k, c)).reshape(5000, 5).mean(1)
        bs = d[idx].mean(1) * 100
        diff = 100 * d.mean(); lo, hi = np.percentile(bs, [2.5, 97.5])
        p = min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean()))
        a, b = 100 * hits(L, l, k, c).mean(), 100 * hits("runs", f, k, c).mean()
        out[lab][kl] = {"lora": a, "full": b, "diff": diff, "ci95": [lo, hi], "p_two_sided": p}
        md.append(f"| {lab} | {kl} | {a:.2f} | {b:.2f} | {diff:+.2f} [{lo:+.2f}, {hi:+.2f}] | {p:.4f} |")
json.dump(out, open("results/vs_lora.json", "w"), indent=2)
open("results/vs_lora.md", "w").write("\n".join(md) + "\n")
print("\n".join(md))
