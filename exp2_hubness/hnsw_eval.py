"""HNSW search cost of raw / CSLS / QAGP-H on the 65K test index (same faiss settings as Experiment 1).

CSLS, IS and QAGP-H are single inner products (QAGP-Q changes only the query), so they are searched as an ordinary IndexHNSWFlat over the augmented
513-d vectors [x', -beta r(x)] with queries [q, 1]. QB-Norm is not a fixed inner product and is not indexed.

    ../.venv/bin/python hnsw_eval.py --models nce_s0 nce_s1 nce_s2   # -> results/hnsw.csv, results/hnsw_sweep.csv
"""
import argparse
import json
import os
import time

import faiss
import numpy as np
import pandas as pd

import config as C
import hub
from common import get_device  # Experiment 1
from tune import family_of


def cost_at(target, nd, rec):
    """ndis at which ANN recall@10 first reaches target (log-linear interpolation)."""
    nd, rec = np.asarray(nd, float), np.maximum.accumulate(np.asarray(rec, float))
    if rec[0] >= target:
        return float(nd[0])
    if rec[-1] < target:
        return float("nan")
    j = int(np.argmax(rec >= target))
    t = (target - rec[j - 1]) / (rec[j] - rec[j - 1])
    return float(np.exp(np.log(nd[j - 1]) + t * (np.log(nd[j]) - np.log(nd[j - 1]))))


def sweep(V, Qa, exact10, gt):
    faiss.omp_set_num_threads(1)
    idx = faiss.IndexHNSWFlat(V.shape[1], 32, faiss.METRIC_INNER_PRODUCT)
    idx.hnsw.efConstruction = 200
    t0 = time.time()
    idx.add(V)
    build = time.time() - t0
    rows = []
    for ef in C.EF:
        idx.hnsw.efSearch = ef
        faiss.cvar.hnsw_stats.reset()
        _, I = idx.search(Qa, 10)
        rows.append({"efSearch": ef, "ndis": faiss.cvar.hnsw_stats.ndis / len(Qa),
                     "ann_recall10": float((np.sort(I, 1)[:, :, None] == exact10[:, None, :]).any(2).mean()),
                     "task_r10": 100 * float((I == gt[:, None]).any(1).mean())})
    return rows, build


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=[f"nce_s{s}" for s in C.SEEDS])
    a = ap.parse_args()
    dev = get_device()
    sel_all = json.load(open(os.path.join(C.RESULTS, "selection.json")))
    summ, allrows = [], []
    for m in a.models:
        sel = sel_all[family_of(m)]
        E = np.load(os.path.join(C.CACHE, f"{m}.npz"))
        Q, B = E["test_txt"].astype(np.float32), E["bank_txt"].astype(np.float32)
        G = np.concatenate([E["test_img"], E["dis_img"]]).astype(np.float32)
        gt = np.repeat(np.arange(len(E["test_img"])), 5)
        st = hub.bank_stats(G, B, dev, kmax=C.BANK_KMAX, taus=tuple({sel["is"]["tau"], sel["qagpq"]["tau"]}))
        V_bank = np.load(os.path.join(C.CACHE, f"{m}_bankimg.npy")).astype(np.float32)
        cfg = ["raw", "csls", "is", "qagp", "qagpq"]
        for meth in cfg:
            Qm = Q
            Xp, b = G, np.zeros(len(G), np.float32)
            if meth == "csls":
                b = sel["csls"]["beta"] * st["topv"][:, :sel["csls"]["k"]].mean(1)
            elif meth == "is":
                b = sel["is"]["tau"] * st["lse"][sel["is"]["tau"]]
            elif meth == "qagp":
                s_ = sel["qagp"]
                H = hub.caption_profile(B, st["topi"], s_["k"], dev)
                Xp, b = hub.qagp_index(G, H, st["topv"][:, :s_["k"]].mean(1), s_["gamma"], s_["beta"])
            elif meth == "qagpq":
                s2 = sel["qagpq"]
                b = s2["tau"] * st["lse"][s2["tau"]]
                Qm = (1 - s2["gamma"]) * Q + s2["gamma"] * hub.query_projection(Q, B, V_bank, s2["K"], s2["tq"], dev)
            b = b.astype(np.float32)
            Qa = np.ascontiguousarray(np.concatenate([Qm, np.ones((len(Q), 1), np.float32)], 1))
            V = hub.augmented(Xp, b)
            exact10 = np.sort(hub.topk_search(Qa, V, 10, dev)[0], 1)
            rows, build = sweep(V, Qa, exact10, gt)
            nd, rc, tr = ([r[c] for r in rows] for c in ("ndis", "ann_recall10", "task_r10"))
            s = {"model": m, "family": family_of(m), "method": meth, "is_final": meth == sel["final"], "build_s": build,
                 "exact_R@10": 100 * float((exact10 == gt[:, None]).any(1).mean()),
                 "ndis@90": cost_at(0.90, nd, rc), "ndis@95": cost_at(0.95, nd, rc),
                 "ann_recall@ef1024": rc[-1]}
            for bud in C.BUDGETS:
                s[f"B@{bud}"] = float(np.interp(bud, nd, tr)) if nd[0] <= bud <= nd[-1] else float("nan")
            summ.append(s)
            allrows += [{"model": m, "method": meth, **r} for r in rows]
            print(f"[hnsw] {m} {meth}: exact R@10 {s['exact_R@10']:.2f} ndis@90 {s['ndis@90']:.0f} "
                  f"B@500 {s['B@500']:.2f} B@1000 {s['B@1000']:.2f} (build {build:.0f}s)", flush=True)
    pd.DataFrame(summ).to_csv(os.path.join(C.RESULTS, "hnsw.csv"), index=False)
    pd.DataFrame(allrows).to_csv(os.path.join(C.RESULTS, "hnsw_sweep.csv"), index=False)


if __name__ == "__main__":
    main()
