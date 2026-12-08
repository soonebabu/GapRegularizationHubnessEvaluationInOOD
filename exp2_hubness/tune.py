"""Validation-only hyperparameter selection for the hub corrections (the test set is never read here).

Validation index = 1K val images + 16.3K other images (17.3K); queries = the 5K val captions.
Grid: CSLS (k, beta), IS (tau), QB-Norm (tau), QAGP-H (k, gamma, beta), QAGP-Q (K, tq, gamma, tau). Selection per Experiment-1 family and
method: highest validation R@10 averaged over the family's seeds (ties -> higher R@1). The family's *final* method
is the correction with the highest selected validation R@10.

    ../.venv/bin/python tune.py      # -> results/val_grid.csv, results/selection.json
"""
import json
import os

import numpy as np
import pandas as pd

import config as C
import hub
from common import get_device  # Experiment 1

HP = {"csls": ["k", "beta"], "is": ["tau"], "qbnorm": ["tau"], "qagp": ["k", "gamma", "beta"], "qagpq": ["K", "tq", "gamma", "tau"]}


def family_of(model):
    return model if model == "zeroshot" else model.rsplit("_s", 1)[0]


def val_data(m):
    E = np.load(os.path.join(C.CACHE, f"{m}.npz"))
    f = lambda k: E[k].astype(np.float32)
    return np.concatenate([f("val_img"), f("valx_img")]), f("val_txt"), f("bank_txt"), np.repeat(np.arange(len(E["val_img"])), 5)


def grid_for_model(m, dev):
    X, Q, B, gt = val_data(m)
    st = hub.bank_stats(X, B, dev, kmax=C.BANK_KMAX, taus=tuple(sorted(set(C.GRID_TAU) | set(C.GRID_QTAU))))
    act = hub.activation_set(B, X, dev)
    rows = []

    def add(method, I, **hp):
        h = hub.recall(I, gt)
        rows.append({"model": m, "family": family_of(m), "method": method, **hp,
                     "R@1": 100 * h[1].mean(), "R@5": 100 * h[5].mean(), "R@10": 100 * h[10].mean(),
                     "skew10": hub.hub_stats(hub.occurrences(I, len(X), 10))["skew"]})

    add("raw", hub.topk_search(Q, X, 10, dev)[0])
    for t in C.GRID_TAU:
        add("is", hub.topk_search(Q, X, 10, dev, bias=t * st["lse"][t])[0], tau=t)
        add("qbnorm", hub.qbnorm_search(Q, X, st["lse"][t], act, t, 10, dev)[0], tau=t)
    for k in C.GRID_K:
        r = st["topv"][:, :k].mean(1)
        H = hub.caption_profile(B, st["topi"], k, dev)
        for beta in C.GRID_BETA:
            if beta > 0:
                add("csls", hub.topk_search(Q, X, 10, dev, bias=beta * r)[0], k=k, beta=beta)
            for g in C.GRID_GAMMA:
                Xp, b = hub.qagp_index(X, H, r, g, beta)
                add("qagp", hub.topk_search(Q, Xp, 10, dev, bias=b)[0], k=k, gamma=g, beta=beta)
    V = np.load(os.path.join(C.CACHE, f"{m}_bankimg.npy")).astype(np.float32)
    for K in C.GRID_QK:
        for tq in C.GRID_QTQ:
            P = hub.query_projection(Q, B, V, K, tq, dev)
            for g in C.GRID_QG:
                Qp = (1 - g) * Q + g * P
                for t in C.GRID_QTAU:
                    add("qagpq", hub.topk_search(Qp, X, 10, dev, bias=t * st["lse"][t])[0], K=K, tq=tq, gamma=g, tau=t)
    return rows


def select(df):
    sel = {}
    for fam, g in df.groupby("family"):
        s = {"raw": {"val_R@10": float(g[g.method == "raw"]["R@10"].mean())}}
        for meth, cols in HP.items():
            agg = g[g.method == meth].groupby(cols)[["R@10", "R@1"]].mean().reset_index()
            best = agg.sort_values(["R@10", "R@1"], ascending=False).iloc[0]
            s[meth] = {c: (int(best[c]) if c in ("k", "K") else float(best[c])) for c in cols}
            s[meth]["val_R@10"] = float(best["R@10"])
        s["final"] = max(HP, key=lambda mm: s[mm]["val_R@10"])
        sel[fam] = s
    return sel


def main():
    dev = get_device()
    os.makedirs(C.RESULTS, exist_ok=True)
    rows = []
    for m in C.MODELS:
        rows += grid_for_model(m, dev)
        print(f"[tune] {m}: {len(rows)} rows", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(C.RESULTS, "val_grid.csv"), index=False)
    sel = select(df)
    json.dump(sel, open(os.path.join(C.RESULTS, "selection.json"), "w"), indent=2)
    for fam, s in sel.items():
        print(f"[select] {fam}: final={s['final']} | " + " | ".join(f"{m} {v}" for m, v in s.items() if m != "final"))


if __name__ == "__main__":
    main()
