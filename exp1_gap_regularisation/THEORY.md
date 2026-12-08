# Experiment 1 — why InfoNCE + sliced-Wasserstein + KL-geometry is a valid objective

Notation: image embeddings $x_i$, caption embeddings $y_i$ on the unit sphere $S^{d-1}$, $d=512$.
$\mu_I, \mu_T$ are the modality distributions and $\bar x, \bar y$ their means.
The **modality gap** is $\Delta = \|\bar x - \bar y\|$.

$$\mathcal L \;=\; \underbrace{\mathcal L_{\text{NCE}}}_{\text{pairing}} \;+\; \lambda_a\,\underbrace{d\cdot SW_2^2(\mu_I,\mu_T)}_{\text{marginal distributions (gap)}} \;+\; \lambda_g\,\underbrace{\tfrac12\textstyle\sum_{m\in\{I,T\}}\mathbb E_i\,\mathrm{KL}\!\left(P^{0}_{m,i}\,\|\,P_{m,i}\right)}_{\text{intra-modal neighbourhoods}}$$

## Proposition 1 — the relaxation chain (gap ≤ scaled SWD ≤ W₂ ≤ paired distance)

$SW_2^2(\mu,\nu)=\mathbb E_{\theta\sim\mathrm{Unif}(S^{d-1})}\,W_2^2(\theta_\#\mu,\theta_\#\nu)$. Then

$$\|\bar x-\bar y\|^2 \;\le\; d\cdot SW_2^2(\mu_I,\mu_T)\;\le\; W_2^2(\mu_I,\mu_T)\;\le\;\mathbb E\|x_i-y_i\|^2 .$$

*Proof.* Use $\mathbb E_\theta[\theta\theta^\top]=I/d$.

1. **Lower bound.** In 1-D, $W_2^2(a,b)\ge(\mathbb E a-\mathbb E b)^2$, by Jensen on any coupling. So
   $W_2^2(\theta_\#\mu_I,\theta_\#\mu_T)\ge(\theta^\top(\bar x-\bar y))^2$. Averaging over θ gives
   $SW_2^2\ge\|\bar x-\bar y\|^2/d$.
2. **Middle bound.** Let $\pi^\*$ be the optimal $W_2$ coupling in $\mathbb R^d$. Projecting it gives a feasible coupling
   for every θ, so $W_2^2(\theta_\#\mu_I,\theta_\#\mu_T)\le\mathbb E_{\pi^\*}(\theta^\top(x-y))^2$. Averaging over θ gives
   $SW_2^2\le W_2^2/d$.
3. **Upper bound.** The ground-truth pairing $(x_i,y_i)$ is one feasible coupling. ∎

**Consequences.**
* $d\cdot SW_2^2$ is a **valid relaxation of $W_2^2$**. It is tractable at O(L·n log n) per batch, with L directions and exact 1-D OT by sorting. It upper-bounds the centroid gap, so driving it to 0 forces $\Delta\to0$.
* It also matches second- and higher-order shape: $d\cdot SW_2^2-\|\bar x-\bar y\|^2\ge0$ measures the difference in spread or shape that the centroid loss cannot see.
* For a pure translation $y=x+\delta$, $d\cdot SW_2^2=\|\delta\|^2$ exactly. **λ is therefore on the same scale as the centroid loss**.
  The earlier `coco_qagp` code used un-scaled $SW_2^2$, which is about 500× smaller, so "SWD λ=10" there was about centroid λ=0.02 and was effectively a no-op. This table is from the saved embeddings, test set, 2,000 pairs:

  | run | ‖Δμ‖² | raw SW₂² (old loss) | d·SW₂² | W₂² (exact) |
  |---|---|---|---|---|
  | zero-shot | 0.679 | 0.0014 | 0.702 | 1.381 |
  | old swd λ=10 | 0.688 | 0.0013 | 0.669 | 1.355 |
  | old centroid λ=10 | 0.001 | 0.00005 | 0.026 | 1.205 |

* **Unbiased mini-batch estimator.** For each direction, sorting gives the exact 1-D $W_2^2$ between the two batch empirical measures. Averaging over fresh i.i.d. directions is an unbiased Monte-Carlo estimate of the batch $SW_2^2$, and it is differentiable almost everywhere. With n = 256 per batch it is a biased-high estimate of the population quantity: two batches from the same distribution give $SW>0$. This sets a floor that the loss cannot push below.
* SWD is **permutation-invariant**. It can be minimised by moving points to the other modality's locations without keeping who-is-near-whom. Nothing in it preserves semantic structure, which is why the next term is needed.

## Proposition 2 — the KL geometry loss is a proper neighbourhood-preservation divergence

For modality $m$ and anchor $i$, define $P_{m,i}(j)=\mathrm{softmax}_{j\ne i}(\langle z_i,z_j\rangle/\tau)$, with τ = 0.05. $P^0$ is computed with the frozen
zero-shot CLIP (LoRA adapters disabled), and the loss is the forward KL $\mathrm{KL}(P^0_{i}\,\|\,P_{i})$.

* $\mathrm{KL}\ge0$, and it equals $0$ **iff** $\langle z_i,z_j\rangle-\langle z^0_i,z^0_j\rangle=c_i$ for all $j\ne i$. That is, each anchor's similarity
  profile is preserved up to a per-anchor constant.
* It is **invariant to any rotation of the whole embedding**. A rotation preserves all inner products, so the loss leaves the model free to rotate or
  re-orient a modality. Under that constraint, InfoNCE and SWD can still move the modalities together.
* It is **not** invariant to "translate then renormalise". For example $z\mapsto(z-\delta)/\|z-\delta\|$, which is how post-hoc gap closing works, changes
  inner products non-uniformly, so the KL measures how much a gap-closing move distorts each modality's neighbourhoods.
* Forward KL (teacher‖student) is mode-covering: it penalises the student most for losing neighbours the teacher considered close.
  That is the failure mode relevant to retrieval.

## Why the three terms are complementary

| term | what it constrains | what it ignores |
|---|---|---|
| InfoNCE | which caption goes with which image (relative, per row) | absolute location of each modality, so a gap is allowed |
| d·SW₂² | the full marginal distribution of each modality (location + shape) | the pairing and the neighbourhoods (permutation-invariant) |
| KL geometry | intra-modal neighbourhoods relative to zero-shot CLIP | cross-modal location, and global rotations |

The hypothesis tested by Experiment 1: *SWD can close the gap; KL keeps the semantic neighbourhoods from collapsing
while it does so; InfoNCE keeps the cross-modal pairing; so retrieval should not drop and may improve.*

All statements above are checked numerically in `test_losses.py`. They are also checked on real test embeddings in every
`eval.json` (`gap.dmu_sq ≤ gap.d_sw2_sq ≤ gap.w2_sq_exact ≤ gap.paired_sq`, with the exact $W_2$ computed by Hungarian
assignment on 5,000 × 5,000 image–caption pairs).
