"""Test evaluation (reported only; hyperparameters come from results/selection.json, chosen on validation).

For every model in config.MODELS and every method (raw, CSLS, QB-Norm, QAGP-H):
  * exact t2i retrieval R@1/5/10 on the 65K index (5K test + 60K distractors, 25K test captions) and on the 5K index;
  * hubness of N_k (k = 1, 5, 10, 20, 50) on the 65K index;
  * useful vs harmful hubs: top-10 slots labelled correct / relevant (COCO category Jaccard >= 0.5 with the query's
    image) / irrelevant; hubs = top 1% of images by the *raw* N_10, fixed across methods;
  * per-query hits saved to results/hits/<model>.npz for the paired bootstrap.

    ../.venv/bin/python evaluate.py        # -> results/test_eval.csv, results/hits/*.npz
"""
import json
import os
import time

import numpy as np
import pandas as pd

import config as C
import hub
from common import get_device  # Experiment 1
from tune import family_of


def method_rankers(sel, G, B, V, st, act, dev):
    """Returns {method: fn(Q, kmax) -> top-k indices} for the selected hyperparameters on index G."""
    f = {"raw": lambda Q, k: hub.topk_search(Q, G, k, dev)[0]}
    b_csls = (sel["csls"]["beta"] * st["topv"][:, :sel["csls"]["k"]].mean(1)).astype(np.float32)
    f["csls"] = lambda Q, k: hub.topk_search(Q, G, k, dev, bias=b_csls)[0]
    t_is = sel["is"]["tau"]
    b_is = (t_is * st["lse"][t_is]).astype(np.float32)
    f["is"] = lambda Q, k: hub.topk_search(Q, G, k, dev, bias=b_is)[0]
    t_qb = sel["qbnorm"]["tau"]
    f["qbnorm"] = lambda Q, k: hub.qbnorm_search(Q, G, st["lse"][t_qb], act, t_qb, k, dev)[0]
    s = sel["qagp"]
    H = hub.caption_profile(B, st["topi"], s["k"], dev)
    Xq, bq = hub.qagp_index(G, H, st["topv"][:, :s["k"]].mean(1), s["gamma"], s["beta"])
    f["qagp"] = lambda Q, k: hub.topk_search(Q, Xq, k, dev, bias=bq)[0]
    s2 = sel["qagpq"]
    b_q = (s2["tau"] * st["lse"][s2["tau"]]).astype(np.float32)
    proj = lambda Q: (1 - s2["gamma"]) * Q + s2["gamma"] * hub.query_projection(Q, B, V, s2["K"], s2["tq"], dev)
    f["qagpq"] = lambda Q, k: hub.topk_search(proj(Q), G, k, dev, bias=b_q)[0]
    return f


def main():
    dev = get_device()
    sel_all = json.load(open(os.path.join(C.RESULTS, "selection.json")))
    meta = json.load(open(os.path.join(C.CACHE, "meta.json")))
    cats = meta["test_cats"] + meta["dis_cats"]
    os.makedirs(os.path.join(C.RESULTS, "hits"), exist_ok=True)
    rows = []
    for m in C.MODELS:
        t0 = time.time()
        sel = sel_all[family_of(m)]
        E = np.load(os.path.join(C.CACHE, f"{m}.npz"))
        Ti, Q, B = (E[k].astype(np.float32) for k in ("test_img", "test_txt", "bank_txt"))
        G = np.concatenate([Ti, E["dis_img"].astype(np.float32)])
        n = len(G)
        gt = np.repeat(np.arange(len(Ti)), 5)
        taus = tuple({sel["is"]["tau"], sel["qbnorm"]["tau"], sel["qagpq"]["tau"]})
        V = np.load(os.path.join(C.CACHE, f"{m}_bankimg.npy")).astype(np.float32)
        st = hub.bank_stats(G, B, dev, kmax=C.BANK_KMAX, taus=taus)
        rank65 = method_rankers(sel, G, B, V, st, hub.activation_set(B, G, dev), dev)
        st5 = {"topi": st["topi"][:len(Ti)], "topv": st["topv"][:len(Ti)], "lse": {t: st["lse"][t][:len(Ti)] for t in taus}}
        rank5 = method_rankers(sel, Ti, B, V, st5, hub.activation_set(B, Ti, dev), dev)

        I_raw = None
        hits = {}
        for meth, fn in rank65.items():
            I = fn(Q, max(C.KS))
            h = hub.recall(I, gt)
            h5 = hub.recall(rank5[meth](Q, 10), gt)
            L = hub.slot_labels(I, gt, cats)
            if meth == "raw":
                I_raw, L_raw = I, L
                N10_raw = hub.occurrences(I, n, 10)
                hubs = np.zeros(n, bool)
                hubs[np.argsort(-N10_raw, kind="stable")[:int(C.HUB_FRAC * n)]] = True
                bad = np.bincount(I[:, :10].ravel(), weights=(L[:, :10] == 0).ravel(), minlength=n)
                harmful_hub = hubs & (bad / np.maximum(N10_raw, 1) > 0.5)
                useful_hub = hubs & ~harmful_hub
            N10 = hub.occurrences(I, n, 10)
            row = {"model": m, "family": family_of(m), "method": meth, "is_final": meth == sel["final"],
                   **{f"R@{k}": 100 * h[k].mean() for k in (1, 5, 10)},
                   **{f"R@{k}_5k": 100 * h5[k].mean() for k in (1, 5, 10)},
                   **hub.hub_quality(I, L, hubs, n),
                   "N10_of_raw_harmful_hubs": int(N10[harmful_hub].sum()),
                   "N10_of_raw_useful_hubs": int(N10[useful_hub].sum()),
                   "n_raw_harmful_hubs": int(harmful_hub.sum()), "n_raw_useful_hubs": int(useful_hub.sum())}
            fail = ~h[10]
            hub_in_top = (hubs[I[:, :10]] & (L[:, :10] == 0)).any(1)
            row["fail_with_harmful_hub_pct"] = 100 * float((fail & hub_in_top).sum() / max(fail.sum(), 1))
            for k in C.KS:
                for key, v in hub.hub_stats(hub.occurrences(I, n, k)).items():
                    row[f"N{k}_{key}"] = v
            rows.append(row)
            hits[meth] = np.stack([h[1], h[5], h[10]], 1)
        np.savez_compressed(os.path.join(C.RESULTS, "hits", f"{m}.npz"), **hits)
        r = {x["method"]: x for x in rows if x["model"] == m}
        print(f"[test] {m}: R@10 65K " + " ".join(f"{k} {v['R@10']:.2f}" for k, v in r.items()) +
              " | skew N10 " + " ".join(f"{k} {v['N10_skew']:.2f}" for k, v in r.items()) +
              f" ({time.time() - t0:.0f}s)", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(C.RESULTS, "test_eval.csv"), index=False)


if __name__ == "__main__":
    main()
