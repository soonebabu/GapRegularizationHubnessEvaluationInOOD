"""Validation-only ablations: query-aware geometry projections and hub-management variants (test never read).

Every variant is evaluated on the validation index (17.3K images, 5K val captions) for InfoNCE seeds 0-2; the table
reports, per variant, the best setting of its small grid (mean over seeds). Each is compared with raw InfoNCE and
with inverted softmax (IS, tau = 0.01), the reference hub correction.

  A  per-modality centering      x <- norm(x - mu_index), q <- norm(q - mu_bank)            (global geometry move)
  B  local query projection      q' = (1-g) q + g * sum_j w_j v_j over the K bank captions nearest to q, v_j = their
                                 paired training images (a per-query translation across the gap) + IS
  C  centred caption profile     x' = (1-g) x + g (h_k(x) - mu_bank), CSLS penalty                (QAGP-H variant)
  D  useful-hub protection       IS penalty - delta * u(x), u(x) = softmax-weighted image-image cosine between x and
                                 the paired images of the bank captions that retrieve x (label-free usefulness)
  E  Sinkhorn balancing          entropic OT between bank and index, uniform image marginal (IS = 1 column step)
  F  zero-shot geometry at test  s = q.x + w q0.x0 (concatenated 1024-d), + IS

    ../.venv/bin/python encode.py --bank_img --models nce_s0 nce_s1 nce_s2
    ../.venv/bin/python ablations.py       # -> results/val_ablations.csv, results/val_ablations_grid.csv
"""
import os

import numpy as np
import pandas as pd
import torch

import config as C
import hub
from common import get_device  # Experiment 1
from tune import val_data

TAU = 0.01
nrm = lambda A: A / np.linalg.norm(A, axis=1, keepdims=True)


@torch.no_grad()
def sinkhorn_bias(X, B, tau, iters, dev, ch=8192):
    Xt, Bt = hub.T(X, dev), hub.T(B, dev)
    a, b = torch.zeros(len(Bt), device=dev), torch.zeros(len(Xt), device=dev)
    for _ in range(iters):
        for i in range(0, len(Bt), ch):
            a[i:i + ch] = tau * torch.logsumexp((Bt[i:i + ch] @ Xt.t() - b) / tau, 1)
        for i in range(0, len(Xt), ch):
            b[i:i + ch] = tau * torch.logsumexp((Xt[i:i + ch] @ Bt.t() - a) / tau, 1)
    return b.cpu().numpy()


@torch.no_grad()
def usefulness(X, V, topi, topv, K, tau, dev, ch=4096):
    Vt, Xt = hub.T(V, dev), hub.T(X, dev)
    out = np.empty(len(X), np.float32)
    for i in range(0, len(X), ch):
        cos = (Vt[torch.as_tensor(topi[i:i + ch, :K] // 5, device=dev)] * Xt[i:i + ch, None]).sum(-1)
        w = torch.softmax(hub.T(topv[i:i + ch, :K], dev) / tau, 1)
        out[i:i + ch] = (w * cos).sum(1).cpu().numpy()
    return out


def run_model(m, dev):
    X, Q, B, gt = val_data(m)
    V = np.load(os.path.join(C.CACHE, f"{m}_bankimg.npy")).astype(np.float32)
    rows = []

    def add(variant, I, setting):
        h = hub.recall(I, gt)
        rows.append({"model": m, "variant": variant, "setting": setting, "R@1": 100 * h[1].mean(), "R@10": 100 * h[10].mean()})

    st = hub.bank_stats(X, B, dev, kmax=C.BANK_KMAX, taus=(TAU,))
    b_is = TAU * st["lse"][TAU]
    add("raw InfoNCE", hub.topk_search(Q, X, 10, dev)[0], "-")
    add("IS (reference)", hub.topk_search(Q, X, 10, dev, bias=b_is)[0], f"tau={TAU}")
    # A centering
    mu_i, mu_t = X.mean(0), B.mean(0)
    Xc, Qc, Bc = nrm(X - mu_i), nrm(Q - mu_t), nrm(B - mu_t)
    add("A centering", hub.topk_search(Qc, Xc, 10, dev)[0], "no hub correction")
    stc = hub.bank_stats(Xc, Bc, dev, kmax=10, taus=(TAU, 0.02))
    for t in (TAU, 0.02):
        add("A centering + IS", hub.topk_search(Qc, Xc, 10, dev, bias=t * stc["lse"][t])[0], f"tau={t}")
    # B local query projection
    for K in (5, 20, 50):
        for tq in (0.01, 0.03):
            P = hub.query_projection(Q, B, V, K, tq, dev)
            for g in (0.05, 0.1, 0.2, 0.35):
                add("B local query projection + IS", hub.topk_search((1 - g) * Q + g * P, X, 10, dev, bias=b_is)[0],
                    f"K={K} tq={tq} g={g}")
    # C centred caption profile
    H = hub.caption_profile(B, st["topi"], 50, dev)
    r = st["topv"].mean(1)
    for g in (0.05, 0.1, 0.2):
        for beta in (0.4, 0.6, 0.8):
            add("C centred caption profile", hub.topk_search(Q, (1 - g) * X + g * (H - mu_t), 10, dev, bias=beta * r)[0],
                f"k=50 g={g} beta={beta}")
    # D useful-hub protection
    for K in (10, 50):
        u = usefulness(X, V, st["topi"], st["topv"], K, TAU, dev)
        for d in (0.025, 0.05, 0.1, 0.2):
            add("D useful-hub protection", hub.topk_search(Q, X, 10, dev, bias=b_is - d * u)[0], f"K={K} delta={d}")
    # E Sinkhorn
    for t in (0.01, 0.015, 0.02):
        for it in (2, 3, 5):
            add("E Sinkhorn", hub.topk_search(Q, X, 10, dev, bias=sinkhorn_bias(X, B, t, it, dev))[0], f"tau={t} iters={it}")
    # F zero-shot geometry at test time
    X0, Q0, B0, _ = val_data("zeroshot")
    for w in (0.1, 0.2, 0.3):
        s = np.sqrt(w)
        Xw, Qw, Bw = (np.concatenate([a, s * b], 1) for a, b in ((X, X0), (Q, Q0), (B, B0)))
        stw = hub.bank_stats(Xw, Bw, dev, kmax=10, taus=(0.01, 0.015, 0.02))
        for t in (0.01, 0.015, 0.02):
            add("F zero-shot geometry + IS", hub.topk_search(Qw, Xw, 10, dev, bias=t * stw["lse"][t])[0], f"w={w} tau={t}")
    return rows


def main():
    dev = get_device()
    rows = []
    for m in [f"nce_s{s}" for s in C.SEEDS]:
        rows += run_model(m, dev)
        print(f"[ablation] {m} done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(C.RESULTS, "val_ablations_grid.csv"), index=False)
    agg = df.groupby(["variant", "setting"])[["R@1", "R@10"]].agg(["mean", "std"]).reset_index()
    agg.columns = ["variant", "setting", "R@1", "R@1_std", "R@10", "R@10_std"]
    best = agg.sort_values("R@10", ascending=False).groupby("variant", sort=False).head(1)
    ref = float(agg[agg.variant == "IS (reference)"]["R@10"].iloc[0])
    raw = float(agg[agg.variant == "raw InfoNCE"]["R@10"].iloc[0])
    best = best.assign(d_vs_raw=best["R@10"] - raw, d_vs_IS=best["R@10"] - ref).sort_values("variant")
    best.to_csv(os.path.join(C.RESULTS, "val_ablations.csv"), index=False)
    print(best.to_string(index=False, float_format=lambda v: f"{v:.2f}"))


if __name__ == "__main__":
    main()
