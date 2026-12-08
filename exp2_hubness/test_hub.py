"""Unit tests for Experiment 2 (run: ../.venv/bin/python -m pytest -q test_hub.py)."""
import numpy as np
import pytest
import torch

import config  # noqa: F401  (sets the Experiment 1 import path)
import hub

DEV = torch.device("cpu")
rng = np.random.default_rng(0)


def unit(n, d=16):
    X = rng.normal(size=(n, d)).astype(np.float32)
    return X / np.linalg.norm(X, axis=1, keepdims=True)


def test_topk_matches_numpy():
    Q, X, b = unit(37), unit(101), rng.random(101).astype(np.float32)
    I, S = hub.topk_search(Q, X, 5, DEV, bias=b, chunk=8)
    ref = Q @ X.T - b
    assert (I == np.argsort(-ref, 1)[:, :5]).all()
    assert np.allclose(S, np.take_along_axis(ref, I, 1), atol=1e-5)


def test_bank_stats_and_csls_identity():
    X, B = unit(50), unit(300)
    st = hub.bank_stats(X, B, DEV, kmax=10, taus=(0.05,), chunk=7)
    s = X @ B.T
    assert np.allclose(st["topv"], -np.sort(-s, 1)[:, :10], atol=1e-5)
    assert np.allclose(st["lse"][0.05], np.log(np.exp(s / 0.05).sum(1)), atol=1e-3)
    H = hub.caption_profile(B, st["topi"], 10, DEV, chunk=9)
    # r_k(x) = x . h_k(x) when h_k is the plain mean of the k nearest bank captions
    assert np.allclose(st["topv"].mean(1), (X * H).sum(1), atol=1e-5)


def test_augmented_inner_product_equals_score():
    X, H, Q = unit(40), unit(40), unit(9)
    r = rng.random(40).astype(np.float32)
    Xp, b = hub.qagp_index(X, H, r, 0.3, 0.4)
    V = hub.augmented(Xp, b)
    Qa = np.concatenate([Q, np.ones((9, 1), np.float32)], 1)
    assert np.allclose(Qa @ V.T, Q @ (0.7 * X + 0.3 * H).T - 0.4 * r, atol=1e-5)
    Xr, br = hub.qagp_index(X, H, r, 0.0, 0.0)
    assert np.allclose(Xr, X) and not br.any()


def test_hub_stats():
    N = np.array([0, 0, 0, 1, 9])
    s = hub.hub_stats(N)
    assert s["antihub_pct"] == 60 and s["max"] == 9 and s["total_occ"] == 10
    m = N - N.mean()
    assert s["skew"] == pytest.approx((m ** 3).mean() / (m ** 2).mean() ** 1.5)
    assert s["top1pct_share"] == 90.0  # top-1% of 5 images rounds to 1 image
    assert hub.hub_stats(np.ones(7))["skew"] == 0.0  # zero variance


def test_slot_labels_and_quality():
    I = np.array([[0, 1, 2], [2, 1, 0]])
    gt = np.array([0, 2])
    cats = [[1], [1, 2], [3]]
    L = hub.slot_labels(I, gt, cats, k=3)
    assert L.tolist() == [[2, 1, 0], [2, 0, 0]]
    hubs = np.array([False, True, True])
    q = hub.hub_quality(I, L, hubs, 3, k=3)
    assert q["hub_occ_useful"] == 2 and q["hub_occ_harmful"] == 2


def test_qbnorm_gate():
    Q, X = unit(20), unit(30)
    lse = rng.random(30).astype(np.float32)
    act = np.zeros(30, bool)
    I, use = hub.qbnorm_search(Q, X, lse, act, 0.05, 5, DEV)
    assert not use.any() and (I == hub.topk_search(Q, X, 5, DEV)[0]).all()  # empty activation set -> raw


def test_bootstrap_zero_diff():
    h = rng.random(500) > 0.5
    r = hub.cluster_bootstrap(h, h, n_boot=200)
    assert r["diff"] == 0 and r["ci_lo"] == 0 and r["ci_hi"] == 0


def test_query_projection():
    Q, B, V = unit(6), unit(40), unit(8)
    P = hub.query_projection(Q, B, V, 3, 0.05, DEV, chunk=4)
    s = Q @ B.T
    for i in range(6):
        j = np.argsort(-s[i])[:3]
        w = np.exp(s[i, j] / 0.05); w /= w.sum()
        assert np.allclose(P[i], (w[:, None] * V[j // 5]).sum(0), atol=1e-5)
