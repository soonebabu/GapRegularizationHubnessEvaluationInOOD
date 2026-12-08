"""Experiment 1 evaluation on the Karpathy 5K test split (never used for selection).

    ../.venv/bin/python evaluate.py --run zeroshot          # first: geometry reference
    ../.venv/bin/python evaluate.py --run swd1_geo1_s0

Writes runs/<run>/{eval.json, hits.npz, emb_test.npz}.
* retrieval : t2i / i2t R@1,5,10 on the 5K test set (5K images, 25K captions) + RSUM; t2i R@1,5,10 on the
              65K-image gallery (5K test + 60K distractors).
* gap       : ||mu_I - mu_T|| (5K images vs 25K captions); relaxation chain on the 5K (image, first caption)
              pairs: ||dmu||^2 <= d*SW2^2 (10K directions) <= exact W2^2 (Hungarian, 5K x 5K) <= paired E||I-T||^2;
              paired cosine; linear separability (5-fold logistic regression, image vs caption).
* geometry  : intra-modal kNN@10 overlap with zero-shot CLIP (images; first captions).
* hnsw      : faiss IndexHNSWFlat (IP, M=32, efC=200, 1 thread) on the 65K gallery; efSearch sweep for the 25K
              caption queries and 1K in-distribution control images; ndis@90/95 (ANN recall@10 vs exact),
              cost ratio, task R@10 at fixed ndis budgets.
"""
import argparse
import json
import os
import time

import faiss
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score

from common import encode_captions, encode_image_paths, get_device, load_jsonl, seed_all, topk_ip
from losses import random_directions, sw2_sq
from model import CLIPLoRA
from train import DATA

EF = [10, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024]
BUDGETS = [300, 500, 1000]


def cost_at(target, nd, rec):
    nd, rec = np.asarray(nd, float), np.maximum.accumulate(np.asarray(rec, float))
    if rec[0] >= target:
        return float(nd[0])
    j = int(np.argmax(rec >= target))
    if rec[j] < target:
        return float("nan")
    t = (target - rec[j - 1]) / (rec[j] - rec[j - 1])
    return float(np.exp(np.log(nd[j - 1]) + t * (np.log(nd[j]) - np.log(nd[j - 1]))))


def hnsw_sweep(index, Q, exact10, gt=None):
    Q = np.ascontiguousarray(Q, dtype=np.float32)
    rows = []
    for ef in EF:
        index.hnsw.efSearch = ef
        faiss.cvar.hnsw_stats.reset()
        t0 = time.perf_counter()
        _, I = index.search(Q, 10)
        dt = time.perf_counter() - t0
        ann = float(np.mean([len(set(x) & set(y)) / 10 for x, y in zip(I, exact10)]))
        rows.append({"efSearch": ef, "ndis": faiss.cvar.hnsw_stats.ndis / len(Q), "ms_per_query": 1e3 * dt / len(Q),
                     "ann_recall10": ann,
                     "task_r10": None if gt is None else 100.0 * float((I == gt[:, None]).any(1).mean())})
    return rows


def knn_overlap(A, B, k=10, device="cpu"):
    a = topk_ip(A, A, k + 1, device)[:, 1:]
    b = topk_ip(B, B, k + 1, device)[:, 1:]
    return float(np.mean([len(set(x) & set(y)) / k for x, y in zip(a, b)]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--runs_dir", default="runs")
    ap.add_argument("--data_dir", default=DATA)
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    seed_all(0)
    dev = get_device()
    out = os.path.join(a.runs_dir, a.run)
    os.makedirs(out, exist_ok=True)

    test = load_jsonl(os.path.join(a.data_dir, "test.jsonl"))
    dis = load_jsonl(os.path.join(a.data_dir, "distractors.jsonl"))
    ctrl = load_jsonl(os.path.join(a.data_dir, "control.jsonl"))
    assert len(test) == 5000 and len(dis) == 60000 and all(len(r["captions"]) == 5 for r in test)

    model = CLIPLoRA().to(dev).eval()
    if a.run != "zeroshot":
        model.load_lora(os.path.join(out, "lora_best.pt"))
    t0 = time.time()
    enc = lambda recs: encode_image_paths(model, [r["image_path"] for r in recs], dev, workers=a.workers)
    Ti, Tt = enc(test), encode_captions(model, [c for r in test for c in r["captions"]], dev)
    Di, Ci = enc(dis), enc(ctrl)
    print(f"[{a.run}] encoded in {time.time() - t0:.0f}s", flush=True)
    del model
    torch.cuda.empty_cache()

    R = {}
    gt = np.repeat(np.arange(5000), 5)
    # ---------- retrieval ----------
    top5k = topk_ip(Tt, Ti, 10, dev)
    h5 = top5k == gt[:, None]
    top_i2t = topk_ip(Ti, Tt, 10, dev)
    hi = (top_i2t // 5) == np.arange(5000)[:, None]
    G = np.concatenate([Ti, Di])
    top65 = topk_ip(Tt, G, 10, dev)
    h65 = top65 == gt[:, None]
    ret = {}
    for k in (1, 5, 10):
        ret[f"t2i_5k_R@{k}"] = 100.0 * float(h5[:, :k].any(1).mean())
        ret[f"i2t_5k_R@{k}"] = 100.0 * float(hi[:, :k].any(1).mean())
        ret[f"t2i_65k_R@{k}"] = 100.0 * float(h65[:, :k].any(1).mean())
    ret["rsum_5k"] = sum(ret[f"{d}_5k_R@{k}"] for d in ("t2i", "i2t") for k in (1, 5, 10))
    R["retrieval"] = ret
    np.savez_compressed(os.path.join(out, "hits.npz"),
                        t2i_5k=np.stack([h5[:, :k].any(1) for k in (1, 5, 10)], 1),
                        t2i_65k=np.stack([h65[:, :k].any(1) for k in (1, 5, 10)], 1),
                        i2t_5k=np.stack([hi[:, :k].any(1) for k in (1, 5, 10)], 1))

    # ---------- modality gap / relaxation chain ----------
    I1, T1 = Ti, Tt[::5]  # 5K paired (image, first caption)
    dmu = Ti.mean(0) - Tt.mean(0)
    dirs = random_directions(512, 10000, "cpu", generator=torch.Generator().manual_seed(0))
    dsw = float(512 * sw2_sq(torch.from_numpy(I1), torch.from_numpy(T1), dirs=dirs))
    Cm = ((I1 ** 2).sum(1)[:, None] + (T1 ** 2).sum(1)[None] - 2 * I1 @ T1.T).astype(np.float64)
    r, c = linear_sum_assignment(Cm)
    w2 = float(Cm[r, c].mean())
    ot_recovers_pair = float((c == r).mean())
    paired = float(((I1 - T1) ** 2).sum(1).mean())
    Xl = np.concatenate([I1, T1]); yl = np.r_[np.zeros(5000), np.ones(5000)]
    lin = cross_val_score(LogisticRegression(max_iter=2000, C=1.0), Xl, yl,
                          cv=StratifiedKFold(5, shuffle=True, random_state=0)).mean()
    R["gap"] = {"centroid_gap": float(np.linalg.norm(dmu)), "dmu_sq": float(I1.mean(0) @ I1.mean(0) - 2 * I1.mean(0) @ T1.mean(0) + T1.mean(0) @ T1.mean(0)),
                "d_sw2_sq": dsw, "w2_sq_exact": w2, "paired_sq": paired, "ot_plan_equals_gt_pair": ot_recovers_pair,
                "paired_cos": float((I1 * T1).sum(1).mean()), "linear_sep_acc": float(lin),
                "img_norm_of_mean": float(np.linalg.norm(Ti.mean(0))), "txt_norm_of_mean": float(np.linalg.norm(Tt.mean(0)))}

    # ---------- geometry vs zero-shot ----------
    np.savez_compressed(os.path.join(out, "emb_test.npz"), img=Ti.astype(np.float16), txt=Tt.astype(np.float16))
    if a.run == "zeroshot":
        R["geometry"] = {"img_knn10_overlap_zs": 1.0, "txt_knn10_overlap_zs": 1.0}
    else:
        z = np.load(os.path.join(a.runs_dir, "zeroshot", "emb_test.npz"))
        zi, zt = z["img"].astype(np.float32), z["txt"].astype(np.float32)
        R["geometry"] = {"img_knn10_overlap_zs": knn_overlap(Ti, zi, device=dev),
                         "txt_knn10_overlap_zs": knn_overlap(T1, zt[::5], device=dev)}

    # ---------- HNSW search cost (65K gallery) ----------
    faiss.omp_set_num_threads(1)
    t0 = time.time()
    index = faiss.IndexHNSWFlat(512, 32, faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efConstruction = 200
    index.add(np.ascontiguousarray(G, dtype=np.float32))
    build = time.time() - t0
    txt_rows = hnsw_sweep(index, Tt, top65, gt)
    ctrl_rows = hnsw_sweep(index, Ci, topk_ip(Ci, G, 10, dev))
    nd = lambda rows: [x["ndis"] for x in rows]
    rc = lambda rows: [x["ann_recall10"] for x in rows]
    tn, tr = np.array(nd(txt_rows)), np.array([x["task_r10"] for x in txt_rows])
    h = {"build_s": build, "text": txt_rows, "control": ctrl_rows,
         "text_ndis@90": cost_at(0.90, nd(txt_rows), rc(txt_rows)), "text_ndis@95": cost_at(0.95, nd(txt_rows), rc(txt_rows)),
         "ctrl_ndis@90": cost_at(0.90, nd(ctrl_rows), rc(ctrl_rows)), "ctrl_ndis@95": cost_at(0.95, nd(ctrl_rows), rc(ctrl_rows))}
    h["cost_ratio@90"] = h["text_ndis@90"] / h["ctrl_ndis@90"]
    for b in BUDGETS:
        h[f"task_r10@{b}"] = float(np.interp(b, tn, tr)) if tn[0] <= b <= tn[-1] else float("nan")
    R["hnsw"] = h
    json.dump(R, open(os.path.join(out, "eval.json"), "w"), indent=2)
    g = R["gap"]
    print(f"[{a.run}] t2i5k R@1/5/10 {ret['t2i_5k_R@1']:.2f}/{ret['t2i_5k_R@5']:.2f}/{ret['t2i_5k_R@10']:.2f} "
          f"i2t5k R@1 {ret['i2t_5k_R@1']:.2f} t2i65k R@10 {ret['t2i_65k_R@10']:.2f} rsum {ret['rsum_5k']:.1f} | "
          f"gap {g['centroid_gap']:.4f} dmu2 {g['dmu_sq']:.4f} dSW {dsw:.4f} W2 {w2:.4f} paired {paired:.4f} "
          f"lin {lin:.3f} | geo img {R['geometry']['img_knn10_overlap_zs']:.3f} | ndis@90 {h['text_ndis@90']:.0f} "
          f"ratio {h['cost_ratio@90']:.2f} R10@500 {h['task_r10@500']:.2f} ({time.time() - t0:.0f}s hnsw)", flush=True)


if __name__ == "__main__":
    main()
