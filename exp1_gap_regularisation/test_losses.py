"""Unit tests for the Experiment-1 losses, including numerical checks of the relaxation chain (THEORY.md).
Run: ../.venv/bin/python -m pytest -q test_losses.py
"""
import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

from losses import centroid, geometry_kl, info_nce, neighbourhood_kl, random_directions, sw2_sq, swd_loss, total_loss

torch.manual_seed(0)
D = 512


def unit(n, d=D, shift=None):
    x = torch.randn(n, d)
    if shift is not None:
        x = x + shift
    return F.normalize(x, dim=-1)


def exact_w2_sq(X, Y):
    C = (torch.cdist(X.double(), Y.double()) ** 2).numpy()
    r, c = linear_sum_assignment(C)
    return float(C[r, c].mean())


# ---------------- Prop. 1: ||dmu||^2 <= d*SW2^2 <= W2^2 <= paired ----------------

def test_relaxation_chain_on_gapped_clouds():
    """Two unit-norm clouds with a modality-gap-like offset; n=400 so exact W2 is cheap."""
    g = torch.Generator().manual_seed(1)
    n = 400
    mu = torch.randn(D, generator=g)
    X = unit(n, shift=0.15 * mu)
    Y = unit(n, shift=-0.15 * mu)
    dirs = random_directions(D, 20000, "cpu", generator=g)
    dmu = centroid(X, Y).item()
    dsw = swd_loss(X, Y, dirs=dirs).item()
    w2 = exact_w2_sq(X, Y)
    paired = ((X - Y) ** 2).sum(1).mean().item()
    assert dmu <= dsw * 1.02, (dmu, dsw)      # MC tolerance of 2 % on the lower bound
    assert dsw <= w2 + 1e-6, (dsw, w2)
    assert w2 <= paired + 1e-6, (w2, paired)


def test_swd_equals_centroid_for_pure_translation():
    """d*SW2^2(X, X+delta) -> ||delta||^2 (E[theta theta^T] = I/d), so lambda is comparable with centroid."""
    X = torch.randn(256, D)
    delta = 0.05 * torch.randn(D)
    dirs = random_directions(D, 50000, "cpu", generator=torch.Generator().manual_seed(2))
    dsw = swd_loss(X, X + delta, dirs=dirs).item()
    assert abs(dsw - centroid(X, X + delta).item()) / centroid(X, X + delta).item() < 0.03


def test_swd_permutation_invariant_and_zero_on_identical():
    X = unit(128)
    assert swd_loss(X, X[torch.randperm(128)]).item() < 1e-10


def test_swd_sees_shape_difference_that_centroid_misses():
    a = torch.randn(256, D); b = 3.0 * torch.randn(256, D)
    a, b = a - a.mean(0), b - b.mean(0)
    assert centroid(a, b).item() < 1e-8
    assert swd_loss(a, b).item() > 1.0


def test_sw_is_unbiased_mc_average():
    """Averaging two independent direction sets equals the estimate on their union."""
    X, Y = unit(64), unit(64, shift=0.3)
    d1, d2 = random_directions(D, 100, "cpu"), random_directions(D, 100, "cpu")
    a = 0.5 * (sw2_sq(X, Y, dirs=d1) + sw2_sq(X, Y, dirs=d2))
    b = sw2_sq(X, Y, dirs=torch.cat([d1, d2], 1))
    assert torch.allclose(a, b, atol=1e-7)


# ---------------- Prop. 2: neighbourhood KL ----------------

def test_geometry_zero_iff_same_neighbourhoods_and_rotation_invariant():
    I, T = unit(64), unit(64)
    Q, _ = torch.linalg.qr(torch.randn(D, D))
    assert abs(geometry_kl(I, T, I.clone(), T.clone()).item()) < 1e-6
    assert abs(geometry_kl(I @ Q, T @ Q, I, T).item()) < 1e-4  # rotations preserve all inner products


def test_geometry_positive_after_translate_and_renormalise():
    """A gap-closing move (shift + renormalise) changes inner products non-uniformly -> KL > 0."""
    X = unit(64)
    Xs = F.normalize(X + 0.5 * torch.randn(D), dim=-1)
    assert neighbourhood_kl(X, Xs).item() > 1e-3


def test_kl_nonnegative_random():
    for _ in range(5):
        assert neighbourhood_kl(unit(32), unit(32)).item() >= -1e-6


# ---------------- total loss ----------------

def test_total_loss_and_grads_finite():
    I_raw = torch.randn(64, D, requires_grad=True)
    T_raw = torch.randn(64, D, requires_grad=True)
    I_t, T_t = unit(64), unit(64)
    for align in ["none", "swd", "centroid"]:
        for lg in [0.0, 1.0]:
            I, T = F.normalize(I_raw, dim=-1), F.normalize(T_raw, dim=-1)
            L, _ = total_loss(I, T, I_t, T_t, align=align, lambda_align=1.0, lambda_geo=lg)
            assert torch.isfinite(L)
            gI, gT = torch.autograd.grad(L, [I_raw, T_raw])
            assert torch.isfinite(gI).all() and torch.isfinite(gT).all()


def test_swd_gradient_reduces_gap():
    """One gradient step on d*SW2^2 alone moves the two centroids closer."""
    I_raw = (torch.randn(128, D) + 2.0).requires_grad_(True)
    T_raw = (torch.randn(128, D) - 2.0).requires_grad_(True)
    I, T = F.normalize(I_raw, dim=-1), F.normalize(T_raw, dim=-1)
    gap0 = (I.mean(0) - T.mean(0)).norm().item()
    gI, gT = torch.autograd.grad(swd_loss(I, T), [I_raw, T_raw])
    with torch.no_grad():
        I2, T2 = F.normalize(I_raw - 5.0 * gI, dim=-1), F.normalize(T_raw - 5.0 * gT, dim=-1)
    assert (I2.mean(0) - T2.mean(0)).norm().item() < gap0


def test_info_nce_low_for_perfect_pairs():
    x = unit(64)
    assert info_nce(x, x).item() < 1e-3
