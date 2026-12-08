"""Experiment 1 analysis: stage-A sweep table, validation-only selection, 3-seed test table, paired bootstrap,
figures. Writes results/{stageA.csv, selection.json, final.csv, final.md, bootstrap.json, fig_*.png}.

    ../.venv/bin/python analyze.py            # after run_exp1.sh (+ run_seeds.sh for the final table)
"""
import glob
import json
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RUNS, OUT = "runs", "results"
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 200})


def family(name):
    if name == "nce": return "InfoNCE"
    if name == "zeroshot": return "zero-shot"
    if name.startswith("cen"): return "centroid"
    if "_geo" in name: return "SWD+geo"
    if name.startswith("swd"): return "SWD"
    if name.startswith("geo"): return "geo"
    return "?"


def load():
    rows = []
    for d in sorted(glob.glob(f"{RUNS}/*/eval.json")):
        run = os.path.basename(os.path.dirname(d))
        e = json.load(open(d))
        m = re.match(r"(.+)_s(\d+)$", run)
        name, seed = (m.group(1), int(m.group(2))) if m else (run, -1)
        r = {"run": run, "name": name, "seed": seed, "family": family(name)}
        tl = f"{RUNS}/{run}/train_log.json"
        if os.path.exists(tl):
            L = json.load(open(tl))
            c = L["config"]
            r.update(lambda_align=c["lambda_align"] if c["align"] != "none" else 0.0, lambda_geo=c["lambda_geo"])
            best = max(L["epochs"][1:], key=lambda x: x["val_r10"])
            r.update(best_epoch=best["epoch"], val_r10=best["val_r10"], val_r1=best["val_r1"], val_gap=best["val_gap"],
                     val_dsw=best["val_dsw"])
        else:
            z = None
        r.update(e["retrieval"]); r.update(e["gap"]); r.update(e["geometry"])
        r.update({k: v for k, v in e["hnsw"].items() if not isinstance(v, list)})
        rows.append(r)
    return pd.DataFrame(rows)


def label(name):
    if name in ("nce", "zeroshot"): return {"nce": "InfoNCE", "zeroshot": "zero-shot CLIP"}[name]
    m = re.match(r"swd([\d.]+)_geo([\d.]+)", name)
    if m: return f"InfoNCE+SWD(λa={m.group(1)})+KL-geo(λg={m.group(2)})"
    m = re.match(r"swd([\d.]+)$", name)
    if m: return f"InfoNCE+SWD(λa={m.group(1)})"
    m = re.match(r"geo([\d.]+)$", name)
    if m: return f"InfoNCE+KL-geo(λg={m.group(1)})"
    m = re.match(r"cen([\d.]+)$", name)
    if m: return f"InfoNCE+centroid(λ={m.group(1)})"
    return name


def select(A):
    """Validation-only selection rule fixed in README.md."""
    base = A[A.name == "nce"].iloc[0]
    sel = {}
    for fam in ["SWD", "geo", "SWD+geo"]:
        F = A[A.family == fam]
        if F.empty: continue
        sel[f"{fam}:best-recall"] = F.loc[F.val_r10.idxmax(), "name"]
        ok = F[F.val_r10 >= base.val_r10 - 0.5]
        if not ok.empty:
            sel[f"{fam}:gap-at-iso-recall"] = ok.loc[ok.val_gap.idxmin(), "name"]
    return {"nce_val_r10": float(base.val_r10), "selected": sel}


KEYS = ["t2i_5k_R@1", "t2i_5k_R@5", "t2i_5k_R@10", "i2t_5k_R@1", "i2t_5k_R@5", "i2t_5k_R@10", "rsum_5k",
        "t2i_65k_R@1", "t2i_65k_R@10", "centroid_gap", "dmu_sq", "d_sw2_sq", "w2_sq_exact", "paired_sq",
        "paired_cos", "linear_sep_acc", "img_knn10_overlap_zs", "txt_knn10_overlap_zs", "text_ndis@90",
        "cost_ratio@90", "task_r10@500", "task_r10@1000"]


def bootstrap(names, B=10000):
    """Paired bootstrap vs InfoNCE over the 25K test queries on seed-averaged per-query hits."""
    def hits(name, key, col):
        H = [np.load(f"{RUNS}/{name}_s{s}/hits.npz")[key][:, col].astype(float) for s in (0, 1, 2)
             if os.path.exists(f"{RUNS}/{name}_s{s}/hits.npz")]
        return np.mean(H, 0), len(H)
    # cluster bootstrap: resample the 5K test IMAGES and keep all 5 captions of each (captions of one image are
    # correlated, so resampling captions independently would give too-narrow intervals)
    rng = np.random.default_rng(0)
    img = rng.integers(0, 5000, size=(B, 5000)).astype(np.int32)

    def boot_means(d):  # mean of d over each resample, in chunks (memory)
        per_img = d.reshape(5000, 5).sum(1)
        return np.concatenate([per_img[img[i:i + 500]].sum(1) / 25000 for i in range(0, B, 500)])
    res = {}
    for n in names:
        if n == "nce": continue
        res[n] = {}
        for key, col, tag in [("t2i_5k", 0, "t2i_5k_R@1"), ("t2i_5k", 2, "t2i_5k_R@10"), ("t2i_65k", 0, "t2i_65k_R@1"),
                              ("t2i_65k", 2, "t2i_65k_R@10")]:
            a, na = hits(n, key, col); b, nb = hits("nce", key, col)
            d = a - b
            bs = boot_means(d) * 100
            res[n][tag] = {"diff": 100 * d.mean(), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                           "p_two_sided": float(min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean()))),
                           "n_seeds": [na, nb]}
    return res


def main():
    D = load()
    D.to_csv(f"{OUT}/all_runs.csv", index=False)
    A = D[(D.seed == 0) | (D.name == "zeroshot")].copy()
    A["label"] = A.name.map(label)
    cols = ["label", "family", "lambda_align", "lambda_geo", "best_epoch", "val_r10", "val_gap", "t2i_5k_R@1",
            "t2i_5k_R@10", "t2i_65k_R@10", "rsum_5k", "centroid_gap", "d_sw2_sq", "w2_sq_exact", "linear_sep_acc",
            "img_knn10_overlap_zs", "text_ndis@90", "task_r10@500"]
    A.sort_values(["family", "lambda_align", "lambda_geo"])[cols].to_csv(f"{OUT}/stageA.csv", index=False)
    S = select(A[A.name != "zeroshot"])
    json.dump(S, open(f"{OUT}/selection.json", "w"), indent=2)
    print(json.dumps(S, indent=2))

    # chain check on every run
    chain = (D.dmu_sq <= D.d_sw2_sq * 1.02) & (D.d_sw2_sq <= D.w2_sq_exact + 1e-6) & (D.w2_sq_exact <= D.paired_sq + 1e-6)
    print(f"relaxation chain holds on test embeddings for {chain.sum()}/{len(D)} runs")

    final_names = ["zeroshot", "nce"] + sorted(set(S["selected"].values()))
    F = D[D.name.isin(final_names)]
    g = F.groupby("name")[KEYS]
    T = g.mean().add_suffix("_mean").join(g.std().add_suffix("_std")).join(F.groupby("name").size().rename("n_seeds"))
    T = T.loc[[n for n in final_names if n in T.index]]
    T.to_csv(f"{OUT}/final.csv")
    with open(f"{OUT}/final.md", "w") as f:
        show = ["t2i_5k_R@1", "t2i_5k_R@10", "i2t_5k_R@1", "rsum_5k", "t2i_65k_R@10", "centroid_gap", "d_sw2_sq",
                "linear_sep_acc", "img_knn10_overlap_zs", "text_ndis@90", "task_r10@500"]
        f.write("| model | seeds | " + " | ".join(show) + " |\n|" + "---|" * (len(show) + 2) + "\n")
        for n, r in T.iterrows():
            cells = [f"{r[k + '_mean']:.3f}" if "gap" in k or "sw" in k or "acc" in k or "overlap" in k else f"{r[k + '_mean']:.2f}"
                     for k in show]
            if r.n_seeds > 1:
                cells = [c + f" ± {r[k + '_std']:.2f}" if not ("gap" in k or "sw" in k or "acc" in k or "overlap" in k)
                         else c + f" ± {r[k + '_std']:.3f}" for c, k in zip(cells, show)]
            f.write(f"| {label(n)} | {int(r.n_seeds)} | " + " | ".join(cells) + " |\n")
    print(open(f"{OUT}/final.md").read())
    if (F.groupby("name").size() >= 3).sum() >= 2:
        BS = bootstrap([n for n in final_names if n != "zeroshot"])
        json.dump(BS, open(f"{OUT}/bootstrap.json", "w"), indent=2)
        for n, v in BS.items():
            print(label(n), {k: f"{x['diff']:+.2f} [{x['ci95'][0]:+.2f},{x['ci95'][1]:+.2f}] p={x['p_two_sided']:.4f}" for k, x in v.items()})
    figures(D, A, S, final_names)


def figures(D, A, S, final_names):
    col = {"InfoNCE": "#222222", "SWD": "#1f77b4", "geo": "#2ca02c", "SWD+geo": "#d62728", "centroid": "#9467bd",
           "zero-shot": "#7f7f7f"}
    # 1. gap vs recall trade-off (stage A, seed 0) on val and on test
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for fam, G in A.groupby("family"):
        ax[0].scatter(G.val_gap, G.val_r10, c=col[fam], label=fam, s=40) if fam != "zero-shot" else None
        ax[1].scatter(G.centroid_gap, G["t2i_65k_R@10"], c=col[fam], label=fam, s=40)
        for _, r in G.iterrows():
            t = r["name"].replace("swd", "a").replace("_geo", " g").replace("geo", "g").replace("cen", "c")
            if fam != "zero-shot":
                ax[0].annotate(t, (r.val_gap, r.val_r10), fontsize=7, xytext=(3, 2), textcoords="offset points")
            ax[1].annotate(t, (r.centroid_gap, r["t2i_65k_R@10"]), fontsize=7, xytext=(3, 2), textcoords="offset points")
    ax[0].set(xlabel="val centroid gap ‖μI−μT‖", ylabel="val t2i R@10 (5K gallery)", title="Validation (used for selection)")
    ax[1].set(xlabel="test centroid gap ‖μI−μT‖", ylabel="test t2i R@10, 65K gallery (%)", title="Test (seed 0)")
    ax[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_gap_vs_recall.png"); plt.close(fig)

    # 2. lambda sweeps
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    nce = A[A.name == "nce"].iloc[0]
    for fam, lg, sty in [("SWD", 0.0, "o-"), ("SWD+geo", 0.3, "s--"), ("SWD+geo", 1.0, "^--"), ("centroid", 0.0, "x:")]:
        G = A[(A.family == fam) & (A.lambda_geo == lg)].sort_values("lambda_align")
        if G.empty: continue
        lab = f"{fam}" + (f" λg={lg}" if fam == "SWD+geo" else "")
        c = col[fam] if fam != "SWD+geo" else ("#ff7f0e" if lg == 0.3 else "#d62728")
        ax[0].plot(G.lambda_align, G.centroid_gap, sty, c=c, label=lab)
        ax[1].plot(G.lambda_align, G["t2i_65k_R@10"], sty, c=c, label=lab)
    for a_, k in zip(ax, ["centroid_gap", "t2i_65k_R@10"]):
        a_.axhline(nce[k], c="k", lw=1, ls="-", label="InfoNCE")
        a_.set_xscale("log"); a_.set_xlabel("λa (d·SW₂² weight; centroid λ)")
    ax[0].set(ylabel="test centroid gap", title="Gap vs alignment weight")
    ax[1].set(ylabel="test t2i R@10, 65K (%)", title="Recall vs alignment weight"); ax[0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_lambda_sweep.png"); plt.close(fig)

    # 3. relaxation chain per final model (seed 0)
    F0 = D[D.name.isin(final_names) & ((D.seed == 0) | (D.name == "zeroshot"))].set_index("name").loc[
        [n for n in final_names if n in set(D.name)]]
    fig, ax = plt.subplots(figsize=(10, 4))
    x = np.arange(len(F0)); w = 0.2
    for i, (k, lab) in enumerate([("dmu_sq", "‖Δμ‖²"), ("d_sw2_sq", "d·SW₂²"), ("w2_sq_exact", "W₂² (exact)"),
                                  ("paired_sq", "E‖I−T‖² (paired)")]):
        ax.bar(x + (i - 1.5) * w, F0[k], w, label=lab)
    ax.set_xticks(x, [label(n).replace("InfoNCE+", "").replace(")+", ")\n+") for n in F0.index], fontsize=7)
    ax.set(ylabel="squared distance", title="Relaxation chain on test embeddings (seed 0): ‖Δμ‖² ≤ d·SW₂² ≤ W₂² ≤ paired")
    ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(f"{OUT}/fig_relaxation_chain.png"); plt.close(fig)

    # 4. training curves for final models (seed 0)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for n in final_names:
        p = f"{RUNS}/{n}_s0/train_log.json"
        if not os.path.exists(p): continue
        E = json.load(open(p))["epochs"]
        ax[0].plot([e["epoch"] for e in E], [e["val_gap"] for e in E], "o-", ms=3, label=label(n))
        ax[1].plot([e["epoch"] for e in E], [e["val_r10"] for e in E], "o-", ms=3, label=label(n))
    ax[0].set(xlabel="epoch", ylabel="val centroid gap", title="Gap during training")
    ax[1].set(xlabel="epoch", ylabel="val t2i R@10 (5K)", title="Validation recall during training")
    ax[1].legend(fontsize=7); fig.tight_layout(); fig.savefig(f"{OUT}/fig_training_curves.png"); plt.close(fig)

    # 5. HNSW recall vs cost (seed 0)
    fig, ax = plt.subplots(figsize=(6, 4.2))
    for n in final_names:
        p = f"{RUNS}/{n}_s0/eval.json" if n != "zeroshot" else f"{RUNS}/zeroshot/eval.json"
        if not os.path.exists(p): continue
        rows = json.load(open(p))["hnsw"]["text"]
        ax.plot([r["ndis"] for r in rows], [r["task_r10"] for r in rows], "o-", ms=3, label=label(n))
    ax.set_xscale("log"); ax.set(xlabel="distance computations per query (ndis)", ylabel="task R@10, 65K HNSW (%)",
                                 title="Text→image HNSW: recall vs search cost")
    ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(f"{OUT}/fig_hnsw_recall_vs_cost.png"); plt.close(fig)


if __name__ == "__main__":
    main()
