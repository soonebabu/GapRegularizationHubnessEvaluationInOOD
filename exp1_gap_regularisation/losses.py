"""Experiment 1 losses: InfoNCE + sliced-Wasserstein gap loss + KL geometry-preservation loss.

All losses are computed in float32. See THEORY.md for the derivations referenced below.

L = L_nce + lambda_a * L_swd + lambda_g * L_geo

* L_nce  : symmetric InfoNCE at the frozen CLIP logit scale s = 100. It learns the cross-modal *pairing*.
* L_swd  : d * SW_2^2(I, T) (Monte-Carlo over n_dirs fresh uniform directions every call). It matches
           the *marginal distributions* of the two modalities and so targets the modality gap.
           Relaxation chain (THEORY.md, Prop. 1):  ||mu_I - mu_T||^2 <= d*SW_2^2 <= W_2^2 <= E||I_i - T_i||^2.
           The factor d makes lambda directly comparable with the centroid loss (equal for pure translations).
* L_geo  : 0.5 * sum_m mean_i KL(P^teacher_i || P^student_i), with P_i = softmax_{j != i}(<x_i, x_j> / tau)
           computed inside each modality. Teacher = zero-shot CLIP (LoRA adapters disabled). It keeps
           intra-modal *neighbourhoods*, which L_swd alone is free to scramble (it is permutation invariant).
"""
import torch
import torch.nn.functional as F

MASK = -1e4  # finite diagonal mask (never -inf: avoids 0 * -inf = nan inside KL)


def _f32(*xs):
    return [x.float() for x in xs]


def info_nce(I, T, s=100.0):
    I, T = _f32(I, T)
    logits = s * I @ T.t()
    tgt = torch.arange(I.shape[0], device=I.device)
    return 0.5 * (F.cross_entropy(logits, tgt) + F.cross_entropy(logits.t(), tgt))


def centroid(I, T):
    """||mu_I - mu_T||^2 (reference loss only; the lower end of the relaxation chain)."""
    I, T = _f32(I, T)
    return ((I.mean(0) - T.mean(0)) ** 2).sum()


def random_directions(d, n_dirs, device, generator=None):
    """n_dirs i.i.d. directions uniform on S^{d-1} (normalised Gaussians), shape (d, n_dirs)."""
    return F.normalize(torch.randn(d, n_dirs, device=device, generator=generator), dim=0)


def sw2_sq(X, Y, n_dirs=256, dirs=None):
    """Monte-Carlo SW_2^2 between the empirical measures of X (n,d) and Y (n,d), equal sizes.
    1-D W_2 between equal-size empirical measures is exact: match sorted projections."""
    X, Y = _f32(X, Y)
    assert X.shape == Y.shape, "sliced W2 by sorting needs equal sample sizes"
    if dirs is None:
        dirs = random_directions(X.shape[1], n_dirs, X.device)
    px = torch.sort(X @ dirs, dim=0).values
    py = torch.sort(Y @ dirs, dim=0).values
    return ((px - py) ** 2).mean(0).mean()  # mean over samples -> 1-D W2^2 per direction; mean over directions


def swd_loss(I, T, n_dirs=256, dirs=None):
    """d * SW_2^2: the scaled sliced-Wasserstein gap loss used in Experiment 1."""
    return I.shape[1] * sw2_sq(I, T, n_dirs, dirs)


def kl_rows(P_logits, Q_logits):
    """Row-wise KL(softmax P || softmax Q). Returns a vector with one value per row (>= 0)."""
    P_logits, Q_logits = _f32(P_logits, Q_logits)
    logp = F.log_softmax(P_logits, dim=1)
    logq = F.log_softmax(Q_logits, dim=1)
    return (logp.exp() * (logp - logq)).sum(dim=1)


def _mask_diag(S):
    return S.masked_fill(torch.eye(S.shape[0], dtype=torch.bool, device=S.device), MASK)


def neighbourhood_kl(X_t, X, tau=0.05):
    """mean_i KL(P^t_i || P_i), P_i = softmax_{j != i}(<x_i, x_j>/tau). Zero iff every row of the student
    similarity matrix equals the teacher's up to a per-row constant (THEORY.md, Prop. 2)."""
    X_t, X = _f32(X_t, X)
    return kl_rows(_mask_diag(X_t @ X_t.t() / tau), _mask_diag(X @ X.t() / tau)).mean()


def geometry_kl(I, T, I_t, T_t, tau=0.05):
    return 0.5 * (neighbourhood_kl(I_t, I, tau) + neighbourhood_kl(T_t, T, tau))


def total_loss(I, T, I_t=None, T_t=None, s=100.0, align="none", lambda_align=0.0, lambda_geo=0.0,
               tau=0.05, n_dirs=256):
    """L = InfoNCE + lambda_align * align_loss + lambda_geo * geometry_kl. Returns (loss, detached terms)."""
    L = info_nce(I, T, s)
    logs = {"nce": L.detach()}
    if align != "none" and lambda_align > 0:
        if align == "swd":
            La = swd_loss(I, T, n_dirs)
        elif align == "centroid":
            La = centroid(I, T)
        else:
            raise ValueError(align)
        L = L + lambda_align * La
        logs["align"] = La.detach()
    if lambda_geo > 0:
        Lg = geometry_kl(I, T, I_t, T_t, tau)
        L = L + lambda_geo * Lg
        logs["geo"] = Lg.detach()
    with torch.no_grad():
        logs["batch_gap"] = (I.float().mean(0) - T.float().mean(0)).norm()
    logs["total"] = L.detach()
    return L, logs
