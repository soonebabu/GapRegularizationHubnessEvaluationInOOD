"""Experiment 2 tables, paired bootstrap and figures -> results/.

    ../.venv/bin/python analyze.py
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config as C
import hub

R = C.RESULTS
FIG = os.path.join(R, "figures")
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 200,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "axes.edgecolor": "#999999", "text.color": "#191919", "axes.labelcolor": "#191919",
                     "xtick.color": "#666666", "ytick.color": "#666666"})
METH = {"raw": "raw", "csls": "CSLS", "is": "Inverted softmax", "qbnorm": "QB-Norm (query-gated)",
        "qagp": "QAGP-H (index-side projection)", "qagpq": "QAGP-Q (query-side projection)"}
COL = {"raw": "#9a9a9a", "csls": "#257de0", "is": "#f47230", "qbnorm": "#00b894", "qagp": "#6a4ce2", "qagpq": "#008a17"}
FAMS = ["zeroshot"] + list(C.FAMILIES)
FAMLAB = {"zeroshot": "zero-shot CLIP", **C.FAMILIES}


def pm(s):
    return f"{s.mean():.2f} ± {s.std(ddof=0):.2f}" if len(s) > 1 else f"{s.mean():.2f}"


def md(df):
    cols = list(df.columns)
    return "\n".join(["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)] +
                     ["| " + " | ".join(str(v) for v in r) + " |" for r in df.values])


def main():
    df = pd.read_csv(os.path.join(R, "test_eval.csv"))
    sel = json.load(open(os.path.join(R, "selection.json")))
    out = []

    # ---------- 1. hubness of the uncorrected models (exact search, 65K index, 25K test captions)
    raw = df[df.method == "raw"]
    t = []
    for f in FAMS:
        g = raw[raw.family == f]
        for k in C.KS:
            t.append([FAMLAB[f], k, pm(g[f"N{k}_skew"]), pm(g[f"N{k}_antihub_pct"]), pm(g[f"N{k}_top1pct_share"]),
                      pm(g[f"N{k}_top5pct_share"]), pm(g[f"N{k}_max"]), pm(g[f"N{k}_p99"])])
    hub_tab = pd.DataFrame(t, columns=["model", "k", "skew N_k", "anti-hubs %", "top-1% share %", "top-5% share %",
                                       "max N_k", "p99 N_k"])
    out += ["## 1. Hubness of the uncorrected embeddings (65K index, exact search)", md(hub_tab), ""]

    # ---------- 2. main table: every family x method
    t = []
    for f in FAMS:
        for m in METH:
            g = df[(df.family == f) & (df.method == m)]
            t.append([FAMLAB[f], METH[m] + (" ★" if sel[f]["final"] == m else ""), len(g), pm(g["R@1"]), pm(g["R@5"]),
                      pm(g["R@10"]), pm(g["R@10_5k"]), pm(g["N10_skew"]), pm(g["N10_antihub_pct"]),
                      pm(g["N10_top1pct_share"]), pm(g["slot_irrelevant_pct"]), pm(g["fail_with_harmful_hub_pct"])])
    main_tab = pd.DataFrame(t, columns=["model", "method", "seeds", "R@1", "R@5", "R@10", "R@10 (5K)", "skew N10",
                                        "anti-hubs %", "top-1% share %", "irrelevant top-10 slots %",
                                        "failures with a harmful hub %"])
    out += ["## 2. Test retrieval and hubness after correction (65K index; ★ = method chosen on validation)",
            md(main_tab), ""]

    # ---------- 3. useful vs harmful hubs (hub set = top 1% by raw N10, fixed per model)
    t = []
    for f in FAMS:
        for m in METH:
            g = df[(df.family == f) & (df.method == m)]
            gr = df[(df.family == f) & (df.method == "raw")]
            t.append([FAMLAB[f], METH[m], pm(g["n_raw_harmful_hubs"]), pm(g["n_raw_useful_hubs"]),
                      pm(g["N10_of_raw_harmful_hubs"]), f"{100 * (g['N10_of_raw_harmful_hubs'].values / gr['N10_of_raw_harmful_hubs'].values - 1).mean():+.1f}",
                      pm(g["N10_of_raw_useful_hubs"]), f"{100 * (g['N10_of_raw_useful_hubs'].values / gr['N10_of_raw_useful_hubs'].values - 1).mean():+.1f}",
                      pm(g["hub_useful_frac"] * 100)])
    hq = pd.DataFrame(t, columns=["model", "method", "# harmful hubs", "# useful hubs", "N10 of harmful hubs", "Δ %",
                                  "N10 of useful hubs", "Δ %", "useful share of hub slots %"])
    out += ["## 3. Useful vs harmful hubs (hubs = top 1% of images by raw N10; harmful = >50% of its top-10 "
            "appearances are category-irrelevant)", md(hq), ""]

    # ---------- 4. paired cluster bootstrap on seed-averaged hits (65K R@1 / R@10)
    def hits(f, m):
        return np.mean([np.load(os.path.join(R, "hits", f"{x}.npz"))[m].astype(float)
                        for x in C.MODELS if (x == f if f == "zeroshot" else x.rsplit("_s", 1)[0] == f)], 0)
    comps = [("nce", m, "nce", "raw") for m in ("csls", "is", "qbnorm", "qagp", "qagpq")]
    comps += [("nce", "qagpq", "nce", "is"), ("nce", "qagpq", "nce", "csls"), ("nce", "qagp", "nce", "is"), ("nce", "qbnorm", "nce", "is"), ("nce", "is", "nce", "csls")]
    comps += [(f, sel[f]["final"], "nce", sel["nce"]["final"]) for f in C.FAMILIES if f != "nce"]
    comps += [(f, "raw", "nce", "raw") for f in C.FAMILIES if f != "nce"]
    t, bj = [], []
    for fa, ma, fb, mb in comps:
        A, B = hits(fa, ma), hits(fb, mb)
        r1 = hub.cluster_bootstrap(A[:, 0], B[:, 0])
        r10 = hub.cluster_bootstrap(A[:, 2], B[:, 2])
        name = f"{FAMLAB[fa]} + {METH[ma]}  vs  {FAMLAB[fb]} + {METH[mb]}"
        t.append([name, f"{r1['diff']:+.2f} [{r1['ci_lo']:+.2f}, {r1['ci_hi']:+.2f}]", f"{r1['p_two_sided']:.4f}",
                  f"{r10['diff']:+.2f} [{r10['ci_lo']:+.2f}, {r10['ci_hi']:+.2f}]", f"{r10['p_two_sided']:.4f}"])
        bj.append({"comparison": name, "R@1": r1, "R@10": r10})
    json.dump(bj, open(os.path.join(R, "bootstrap.json"), "w"), indent=2)
    out += ["## 4. Paired cluster bootstrap (65K index, seed-averaged hits, 10,000 resamples of the 5K test images)",
            md(pd.DataFrame(t, columns=["comparison", "Δ R@1 [95% CI]", "p", "Δ R@10 [95% CI]", "p"])), ""]

    # ---------- 5. HNSW
    if os.path.exists(os.path.join(R, "hnsw.csv")):
        h = pd.read_csv(os.path.join(R, "hnsw.csv"))
        t = [[METH[m], pm(g["exact_R@10"]), pm(g["ndis@90"]), pm(g["B@300"].dropna()) if g["B@300"].notna().any() else "–",
              pm(g["B@500"]), pm(g["B@1000"]), pm(g["ann_recall@ef1024"])]
             for m in ["raw", "csls", "is", "qagp", "qagpq"] for g in [h[h.method == m]]]
        out += ["## 5. HNSW on the 65K index, InfoNCE seeds 0-2 (faiss IndexHNSWFlat M=32, efC=200, 1 thread)",
                md(pd.DataFrame(t, columns=["method", "exact R@10", "ndis@90", "B@300", "B@500", "B@1000", "ANN recall@ef1024"])), ""]
        sw = pd.read_csv(os.path.join(R, "hnsw_sweep.csv"))
        fig, ax = plt.subplots(figsize=(6.4, 4))
        for m in ["raw", "csls", "is", "qagp", "qagpq"]:
            g = sw[(sw.model == "nce_s0") & (sw.method == m)]
            ax.plot(g.ndis, g.task_r10, "-o", color=COL[m], lw=2, ms=4, label=METH[m])
        for b in C.BUDGETS:
            ax.axvline(b, color="#cccccc", lw=0.8, ls=":")
        ax.set_xscale("log"); ax.set_xlabel("distance computations per query (ndis, log scale)")
        ax.set_ylabel("task R@10 (%)"); ax.set_title("HNSW recall vs search cost, InfoNCE seed 0, 65K index", loc="left")
        ax.legend(frameon=False, fontsize=8); fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_hnsw.png")); plt.close(fig)

    # ---------- 6. validation ablations
    if os.path.exists(os.path.join(R, "val_ablations.csv")):
        ab = pd.read_csv(os.path.join(R, "val_ablations.csv"))
        out += ["## 6. Validation ablations, InfoNCE seeds 0-2 (best setting of each variant; test never used)",
                md(ab.assign(**{c: ab[c].map(lambda v: f"{v:+.2f}" if c.startswith("d_") else f"{v:.2f}")
                                for c in ["R@1", "R@1_std", "R@10", "R@10_std", "d_vs_raw", "d_vs_IS"]})), ""]
        ab = ab[ab.variant != "raw InfoNCE"].sort_values("d_vs_raw")
        fig, ax = plt.subplots(figsize=(8, 3.8))
        c = ["#f47230" if v == "IS (reference)" else ("#257de0" if d >= 0 else "#9a9a9a") for v, d in zip(ab.variant, ab.d_vs_raw)]
        ax.barh(ab.variant, ab.d_vs_raw, xerr=ab["R@10_std"], color=c, height=0.6, error_kw={"ecolor": "#666666", "lw": 1})
        ax.axvline(0, color="#666666", lw=0.8)
        for y, d in enumerate(ab.d_vs_raw):
            ax.text(d + (0.08 if d >= 0 else -0.08), y, f"{d:+.2f}", va="center", ha="left" if d >= 0 else "right", fontsize=8)
        ax.set_xlabel("Δ validation R@10 vs raw InfoNCE (points, mean ± std over 3 seeds)")
        ax.set_title("Validation ablations (InfoNCE): global moves hurt, a small local query step helps", loc="left", fontsize=10)
        fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_ablations.png")); plt.close(fig)

    # ---------- figures: R@10 per family x method; hub fate; N10 distributions
    fig, ax = plt.subplots(figsize=(8, 4.4))
    w = 0.15
    for j, m in enumerate(METH):
        y = [df[(df.family == f) & (df.method == m)]["R@10"].mean() for f in FAMS]
        e = [df[(df.family == f) & (df.method == m)]["R@10"].std(ddof=0) for f in FAMS]
        ax.bar(np.arange(len(FAMS)) + (j - 2.5) * w, y, w * 0.92, yerr=e, color=COL[m], label=METH[m],
               error_kw={"ecolor": "#666666", "lw": 0.8})
    ax.set_xticks(range(len(FAMS)), [FAMLAB[f] for f in FAMS], fontsize=8)
    ax.set_ylim(25, 51); ax.set_ylabel("t2i R@10 (%), 65K index")
    ax.set_title("Hub correction raises recall for every model (test, mean ± std over seeds)", loc="left")
    ax.legend(frameon=False, fontsize=7.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_recall.png")); plt.close(fig)

    g = df[df.family == "nce"].groupby("method")[["N10_of_raw_harmful_hubs", "N10_of_raw_useful_hubs"]].mean()
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    x = np.arange(len(METH))
    ax.bar(x - 0.2, [g.loc[m, "N10_of_raw_harmful_hubs"] for m in METH], 0.38, color="#ec4647", label="harmful hubs")
    ax.bar(x + 0.2, [g.loc[m, "N10_of_raw_useful_hubs"] for m in METH], 0.38, color="#00b894", label="useful hubs")
    ax.set_xticks(x, [METH[m].split(" (")[0] for m in METH], fontsize=8)
    ax.set_ylabel("top-10 appearances (N10), summed")
    ax.set_title("InfoNCE: what happens to the raw model's hubs", loc="left")
    ax.legend(frameon=False, fontsize=8); fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_hub_fate.png")); plt.close(fig)

    open(os.path.join(R, "results.md"), "w").write("# Experiment 2 results\n\n" + "\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main()
