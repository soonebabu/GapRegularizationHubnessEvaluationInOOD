"""Experiment 2 core: exact search, hubness statistics, hub corrections, useful/harmful hub labelling.

Notation: queries q (captions), index images x, caption bank B (200K training captions, no image of the index).
All vectors are L2-normalised; similarity = inner product.

Methods (each one is a score s(q, x); retrieval = top-k of s over the index):
  raw    : s = q.x
  CSLS   : s = q.x - beta * r_k(x),  r_k(x) = mean of the k largest x.c over c in B      (hub penalty)
  IS     : inverted softmax (Smith et al., ICLR 2017): s = q.x - tau * log sum_c exp(c.x/tau). One column step of
           entropic optimal transport between the bank and the index; a single inner product (HNSW-compatible).
  QB-Norm: dynamic inverted softmax (Bogolin et al., CVPR 2022). s = q.x/tau - log sum_c exp(c.x/tau) if the raw
           top-1 image of q is in the activation set A (images that are the top-1 of some bank caption), else q.x.
  QAGP-Q : query-aware local projection + IS (this work). q' = (1 - g) q + g p(q), p(q) = sum_j softmax(q.c_j/tq) v_j over
           the K bank captions c_j nearest to q, v_j = their paired training images: each query is moved a small step
           across the gap along its *own* neighbourhood of real image-caption pairs (a global shift hurts). Index side
           is the IS index [x, -tau lse(x)]; only the query changes, so it is HNSW-compatible.
  QAGP-H : index-side query-aware geometry projection + hub penalty (this work)
           x' = (1 - gamma) x + gamma h_k(x),  h_k(x) = mean of the k bank captions closest to x
           s  = q.x' - beta r_k(x)            (note r_k(x) = x.h_k(x))
           h_k(x) is "what x is retrieved for". A harmful hub is close to many unrelated captions, so h_k(x) is a
           blurred mean with a small norm and q.h_k(x) is low for most queries; a useful hub (retrieved by one kind of
           caption) keeps a long h_k(x) and keeps scoring high for queries of that kind. Because s is a single
           inner product with [q, 1] and [x', -beta r], QAGP-H runs in an ordinary MIPS / HNSW index.
"""
import numpy as np
import torch
from scipy.stats import skew


def T(X, dev):
    return torch.as_tensor(np.ascontiguousarray(X), dtype=torch.float32, device=dev)


@torch.no_grad()
def topk_search(Q, X, k, dev, bias=None, chunk=4096):
    """Exact top-k of q.x - bias(x) for every row of Q. Returns (idx int64 (nq,k), score float32 (nq,k))."""
    Xt = X if torch.is_tensor(X) else T(X, dev)
    bt = None if bias is None else (bias if torch.is_tensor(bias) else T(bias, dev))
    I = np.empty((len(Q), k), np.int64)
    S = np.empty((len(Q), k), np.float32)
    for i in range(0, len(Q), chunk):
        s = T(Q[i:i + chunk], dev) @ Xt.t()
        if bt is not None:
            s -= bt
        v, j = s.topk(k, dim=1)
        I[i:i + chunk], S[i:i + chunk] = j.cpu().numpy(), v.cpu().numpy()
    return I, S


@torch.no_grad()
def bank_stats(X, B, dev, kmax=50, taus=(), chunk=2048):
    """For every index image: its kmax nearest bank captions (indices, sims, descending) and, per tau,
    log sum_c exp(x.c / tau) over the whole bank (for QB-Norm)."""
    Bt = T(B, dev)
    n = len(X)
    topi = np.empty((n, kmax), np.int64)
    topv = np.empty((n, kmax), np.float32)
    lse = {t: np.empty(n, np.float32) for t in taus}
    for i in range(0, n, chunk):
        s = T(X[i:i + chunk], dev) @ Bt.t()
        v, j = s.topk(kmax, dim=1)
        topi[i:i + chunk], topv[i:i + chunk] = j.cpu().numpy(), v.cpu().numpy()
        for t in taus:
            lse[t][i:i + chunk] = torch.logsumexp(s / t, dim=1).cpu().numpy()
    return {"topi": topi, "topv": topv, "lse": lse}


@torch.no_grad()
def activation_set(B, X, dev, chunk=8192):
    """Bool (n_index,): image is the exact top-1 of at least one bank caption (QB-Norm's activation set)."""
    top1, _ = topk_search(B, X, 1, dev, chunk=chunk)
    a = np.zeros(len(X), bool)
    a[top1[:, 0]] = True
    return a


def caption_profile(B, topi, k, dev, chunk=8192):
    """h_k(x) = mean of the k bank captions nearest to x. Returns float32 (n, d)."""
    Bt = T(B, dev)
    out = np.empty((len(topi), Bt.shape[1]), np.float32)
    for i in range(0, len(topi), chunk):
        j = torch.as_tensor(topi[i:i + chunk, :k], device=dev)
        out[i:i + chunk] = Bt[j].mean(1).cpu().numpy()
    return out


@torch.no_grad()
def query_projection(Q, B, V, K, tq, dev, chunk=2048):
    """p(q) = softmax(q.c/tq)-weighted mean of the paired images V[j // 5] of the K bank captions nearest to q."""
    Bt, Vt = T(B, dev), T(V, dev)
    out = np.empty_like(Q, dtype=np.float32)
    for i in range(0, len(Q), chunk):
        v, j = (T(Q[i:i + chunk], dev) @ Bt.t()).topk(K, dim=1)
        w = torch.softmax(v / tq, 1)
        out[i:i + chunk] = (w[:, :, None] * Vt[j // 5]).sum(1).cpu().numpy()
    return out


def qagp_index(X, H, r, gamma, beta):
    """Index vectors and bias of QAGP-H (gamma=0 gives CSLS, gamma=beta=0 gives raw)."""
    return ((1 - gamma) * X + gamma * H).astype(np.float32), (beta * r).astype(np.float32)


def augmented(Xp, bias):
    """MIPS form: <[q,1], [x', -bias]> = q.x' - bias, for an HNSW index."""
    return np.ascontiguousarray(np.concatenate([Xp, -bias[:, None]], 1), dtype=np.float32)


def qbnorm_search(Q, X, lse, act, tau, k, dev):
    """Dynamic inverted softmax: inverted-softmax ranking for queries whose raw top-1 is in the activation set."""
    Ir, Sr = topk_search(Q, X, k, dev)
    Ii, _ = topk_search(Q, T(X, dev) / tau, k, dev, bias=lse)  # q.x/tau - lse(x)
    use = act[Ir[:, 0]]
    return np.where(use[:, None], Ii, Ir), use


# ---------------------------------------------------------------- metrics
def recall(I, gt, ks=(1, 5, 10)):
    eq = I == gt[:, None]
    return {k: eq[:, :k].any(1) for k in ks}


def occurrences(I, n, k):
    return np.bincount(I[:, :k].ravel(), minlength=n)


def hub_stats(N):
    """Statistics of a k-occurrence vector N (one count per index image).
    skew = Fisher-Pearson coefficient g1 = m3 / m2^1.5 (biased, no small-sample correction; 0 if var = 0)."""
    N = np.asarray(N, np.float64)
    s = np.sort(N)[::-1]
    tot = s.sum()
    n = len(N)
    g1 = 0.0 if N.var() == 0 else float(skew(N, bias=True))
    out = {"n_images": n, "total_occ": tot, "mean": N.mean(), "median": float(np.median(N)), "std": N.std(),
           "max": N.max(), "skew": g1, "antihub_pct": 100.0 * float((N == 0).mean())}
    for p in (90, 95, 99, 99.9):
        out[f"p{p}"] = float(np.percentile(N, p))
    for f in (0.01, 0.05):
        out[f"top{int(f * 100)}pct_share"] = 100.0 * float(s[:max(1, int(round(f * n)))].sum() / tot) if tot else 0.0
    return out


def jaccard(a, b):
    a, b = set(a), set(b)
    return 1.0 if not a and not b else len(a & b) / len(a | b)


def slot_labels(I, gt, cats, k=10, thr=0.5):
    """Label each of the top-k slots of each query: 2 = correct image, 1 = relevant (COCO category Jaccard with the
    query's correct image >= thr), 0 = irrelevant. cats: list of category-id lists for every index image."""
    L = np.zeros((len(I), k), np.int8)
    cs = [frozenset(c) for c in cats]
    for q in range(len(I)):
        g = gt[q]
        for j in range(k):
            x = I[q, j]
            L[q, j] = 2 if x == g else (1 if jaccard(cs[x], cs[g]) >= thr else 0)
    return L


def hub_quality(I, L, hubs, n, k=10):
    """Useful vs harmful hub occurrences for a fixed hub set (bool (n,)), from top-k slots labelled by slot_labels."""
    Ik, Lk = I[:, :k].ravel(), L[:, :k].ravel()
    h = hubs[Ik]
    useful = int(((Lk >= 1) & h).sum())
    harmful = int(((Lk == 0) & h).sum())
    occ = np.bincount(Ik, minlength=n)
    bad = np.bincount(Ik, weights=(Lk == 0), minlength=n)
    harmful_hubs = int(((bad / np.maximum(occ, 1) > 0.5) & hubs).sum())
    return {"hub_occ_useful": useful, "hub_occ_harmful": harmful,
            "hub_useful_frac": useful / max(useful + harmful, 1), "n_harmful_hubs": harmful_hubs,
            "slot_relevant_pct": 100.0 * float((Lk >= 1).mean()), "slot_irrelevant_pct": 100.0 * float((Lk == 0).mean())}


def cluster_bootstrap(hits_a, hits_b, n_caps=5, n_boot=10000, seed=0):
    """Paired cluster bootstrap of mean(hits_a) - mean(hits_b) in points; clusters = images (all 5 captions kept)."""
    a = hits_a.reshape(-1, n_caps).mean(1)
    b = hits_b.reshape(-1, n_caps).mean(1)
    d = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), (n_boot, len(d)))
    bs = d[idx].mean(1) * 100
    return {"diff": 100 * float(d.mean()), "ci_lo": float(np.percentile(bs, 2.5)), "ci_hi": float(np.percentile(bs, 97.5)),
            "p_two_sided": float(min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean())))}
