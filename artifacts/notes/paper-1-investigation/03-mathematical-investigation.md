# Mathematical investigation of the deep dive

This file re-derives the mathematics of the 49-page external assessment ([the deep dive](sources/paper-1-deep-dive-verbatim.pdf),
sections 1, 2 and 5 above all, with the maths in 3, 6 and 7), marks every equation and claim correct, correct with conditions,
wrong (with a counterexample) or unverifiable, and builds toys whose sampling gap is known exactly. Each check is a `MATH-##` item
and cites the coverage register's `DOC-###` ids ([coverage register](01-document-coverage.jsonl)).

All numbers come from one CPU script and its output folder:

- code: `2-classifier-guidance/scripts/paper1/paper1_gap_toys.py`
- results: `/datasets/mmolefe/poe_repair_min/paper1/paper1-investigation-gap-toys/` (`gaussian.json`, `lighting.json`,
  `pixels.json`, `counting.json`, `support.json`, `checks.json`, `fk.json`)
- rerun: `/home-mscluster/mmolefe/miniforge3/envs/co3/bin/python 2-classifier-guidance/scripts/paper1/paper1_gap_toys.py all`
  (about 4 minutes on 16 cores), then `... fk` (about 3.5 minutes). Seed 20261203. `fk-counting` reruns only the counting and
  degeneracy parts of `fk.json`.

The Feynman-Kac implementation reviewed is `2-classifier-guidance/scripts/paper1/paper1_fk_product.py` at commit `cdaf733e`
(P1-bj), with its CLEVR runs under `/datasets/mmolefe/poe_repair_min/paper1/paper1-p1bj-*`.

## Words this uses

| Symbol | Meaning |
|---|---|
| $u = \sigma^2$ | the noise variance. EDM2 adds $\mathcal N(0, uI)$ to a clean picture (variance exploding) |
| $p_{i,u} = p_i * \mathcal N(0,uI)$ | expert $i \in \{R, B, E\}$ (red, blue, empty) after noise $u$ |
| $s_i = \nabla \log p_{i,u}$, $D_i = x + u\, s_i$ | the expert's score and its denoised picture (Tweedie) |
| $D_{\text{sum}} = D_R + D_B - D_E$ | the plain sum, as `paper1_interaction.combined()` computes it |
| $h_u = p_{R,u}\, p_{B,u} / p_{E,u}$, $q_u = h_u / Z_u$ | the product of the noised experts, unnormalised and normalised. $D_{\text{sum}} = x + u \nabla \log h_u$ exactly |
| $p_P \propto p_R p_B / p_E$, $P_u p_P$, $D_P$ | the clean product, its noised version, and that version's denoiser |
| sampling gap | $D_P - D_{\text{sum}}$ |
| interaction gap | $D_J - D_P$, with $D_J$ the joint data's denoiser |
| $a = s_R - s_E$, $b = s_B - s_E$ | what each concept adds to the empty scene's score |
| $C_u(x) = a^\top b = \langle D_R - D_E,\, D_B - D_E \rangle / \sigma^4$ | the expert-only interaction term |
| gap size | root mean square per pixel value of $D_P - D_{\text{sum}}$ over $x \sim P_u p_P$, in pixel units on the -1 to 1 scale. "Gap over sigma" divides it by $\sigma$, which is how much the sampler's velocity $(x - D)/\sigma$ is off |

## Verdicts at a glance

| Item | What it checks | Verdict |
|---|---|---|
| MATH-01 | the decomposition $\Delta^* = (D_P - D_{\text{sum}}) + (D_J - D_P)$ (DOC-011, DOC-012) | correct, with conditions: needs $p_P$ to exist |
| MATH-02 | existence and normalisability of the clean product (DOC-053, DOC-054, DOC-055, DOC-057, DOC-181) | the support concern is correct; the tail concern at positive noise is wrong for bounded image data and correct for unbounded models; counterexamples built |
| MATH-03 | the PDE $\partial_u h = \tfrac12\nabla^2 h - h\,a^\top b$ and its normalised form (DOC-020, DOC-021, DOC-023, DOC-024) | correct, with conditions; checked numerically |
| MATH-04 | when the gap is zero (DOC-026, DOC-027, DOC-028, DOC-030, DOC-031) | correct and strengthened to "if and only if"; the shared-background claim holds only for backgrounds that do not couple the two concepts' pixels |
| MATH-05 | the plain sum on mixture experts is a temperature mismatch in pair weights (new) | proved; checked to 1e-14 |
| MATH-06 | the expert-error term (DOC-016, DOC-017, DOC-018) | correct as an identity; incomplete, because learned fields need not be gradients |
| MATH-07 | the Duhamel total-variation bounds (DOC-034, DOC-035, DOC-036, DOC-037, DOC-038) | correct, with conditions; vacuous at image dimension unless the reference level $\tau$ is large |
| MATH-08 | an exact identity linking the integrated squared denoiser gap to $C_u$ (new, answers DOC-037) | proved; checked to 1e-7 |
| MATH-09 | the CLEVR diagnostic $C_u$ (DOC-041, DOC-042, DOC-044 to DOC-049, DOC-052) | correct; already logged by P1-bj; its scaling shows the support problem on CLEVR |
| MATH-10 | the Feynman-Kac weight for the signed product (DOC-059 to DOC-061, DOC-066 to DOC-068) | correct, sign included, for the ODE as well as the SDE |
| MATH-11 | review of `paper1_fk_product.py` (commit `cdaf733e`) | weight right; final pick by highest weight is biased; corrected-sampler weight sign needs units |
| MATH-12 | the positive control it must pass (DOC-072, DOC-073, DOC-075, DOC-076, DOC-078, DOC-086, DOC-089, DOC-091) | passes at 256 steps with churn; fails at 32 steps; DOC-078 is out of date |
| MATH-13 | deterministic sampler plus weights (new) | weights can have infinite variance; shown on two toys |
| MATH-14 | the deterministic transport alternative (DOC-092, DOC-093, DOC-094) | correct, with conditions |
| MATH-15 | distilling the product correction, and the classifier ratio (DOC-099, DOC-103, DOC-105, DOC-106) | correct, with conditions |
| MATH-16 | the nonzero-gap toys and their gap sizes (task 3) | built: seven families, each with a positive and a negative control |
| MATH-17 | closing the sampling gap can move the sample away from the joint (new) | shown on two toys |
| MATH-18 | counting counterexample (DOC-171, DOC-173, DOC-174) | built: perfect experts, exact product, miscount probability 1.0 |
| MATH-19 | when perfect experts imply perfect composed counts (DOC-180, DOC-181, DOC-182) | DOC-180 correct but vacuous for red-only and blue-only experts; sufficient conditions stated |
| MATH-20 | arithmetic in the deep dive (DOC-007, page 4, 5.5, DOC-281, DOC-283, 7.8) | correct |

The deep dive has no list named SG-01 to SG-13 (checked in the text and on pages 4 to 14 and 44 to 46 as images). The only
nonzero-gap toy it asks for is the "coupled Gaussian-mixture toy" (DOC-073, DOC-076) and the tracker line "Build an analytical toy
with a nonzero sampling gap" (page 45). MATH-16 builds that toy and six more.

---

## MATH-01: the decomposition is an identity once the product exists

**Claim** (DOC-011, DOC-012). $\Delta^* = D_J - D_{\text{sum}} = (D_P - D_{\text{sum}}) + (D_J - D_P)$ is an exact identity, provided
the clean product exists and all denoisers use the same noise process.

**Derivation.** Add and subtract $D_P$. Nothing else is needed, so the identity holds pointwise in $(x, \sigma)$ for any function
$D_P$. The content lies in what $D_P$ is: the posterior mean $\mathbb E[x_0 \mid x_0 + \sigma\epsilon = x]$ for $x_0 \sim p_P$. That
requires $p_P$ to be a probability density (MATH-02). One further fact makes $D_{\text{sum}}$ a denoiser of something: the
coefficients $(1, 1, -1)$ sum to 1, so

$$D_{\text{sum}} = x + u\,(s_R + s_B - s_E) = x + u\,\nabla\log h_u .$$

The plain sum is therefore the exact denoiser-form field of $h_u$, the product of the noised experts, and the sampling gap is
$u\,(\nabla \log P_u p_P - \nabla \log h_u)$: two different distributions at the same noise level (DOC-059).

**Verdict.** Correct, with the condition that $p_P$ exists. Every toy below checks the identity numerically, since each computes
$D_P$, $D_{\text{sum}}$ and $D_J$ separately.

**For experiments.** On CLEVR the identity is only as meaningful as the existence of $p_P$ there, which MATH-02 and MATH-09 put in
doubt. Where the product does not exist, the reference-level product of MATH-02 is the object to decompose against.

## MATH-02: when the clean product exists

**Claims** (DOC-053, DOC-054, DOC-055, DOC-057, DOC-181). The red-only, blue-only and empty experts may have incompatible or
singular supports, so $p_R p_B / p_E$ may be undefined; at positive noise division by $p_{E,u}$ "can still cause tail and
normalisation problems"; define the product at a small reference noise $\tau$ and vary $\tau$.

**Derivation, by case.**

1. *Gaussian experts.* $p_R p_B / p_E$ is Gaussian with precision $\Lambda_0 = \Sigma_R^{-1} + \Sigma_B^{-1} - \Sigma_E^{-1}$ and is
   normalisable if and only if $\Lambda_0$ is positive definite. Counterexample: in one dimension, red and blue variance 1, empty
   variance 0.4: $\Lambda_u = 2/(1+u) - 1/(0.4+u)$ is negative for $u < 0.2$. The product of noised experts is a distribution only
   for $\sigma > 0.447$, so the Feynman-Kac target path (MATH-10) stops being a distribution before it reaches the picture
   (`gaussian.json`, `G-nonnormalisable`).
2. *The path can break in the middle even when both ends exist.* In the lighting toy L1 (MATH-16, row b) the clean product exists
   and equals the joint, and $h_u$ is normalisable at large $\sigma$, yet $\Lambda_u$ has a negative eigenvalue for
   $\sigma \in [0.023, 0.226]$ (`lighting.json`, `sigma_range_not_normalisable_fine_grid`). With background-pixel noise 0.01 (L3)
   the clean product does not exist at all.
3. *Bounded data at positive noise: always normalisable.* If every expert's clean support lies in a ball of radius $\rho$ (pixels in
   $[-1,1]$ give $\rho = \sqrt d$), then $p_{R,u}(x) \le c\, e^{-(|x|-\rho)^2/2u}$ and $p_{E,u}(x) \ge c'\, e^{-(|x|+\rho)^2/2u}$
   for $|x| > \rho$, so
   $$h_u(x) \le C\, \exp\!\Big(-\frac{|x|^2 - 6\rho|x| + \rho^2}{2u}\Big),$$
   which is integrable, and $Z_u > 0$. For image experts the product of noised experts is a proper distribution at every
   $\sigma > 0$. DOC-054's "tail problem at positive noise" is wrong for image data and right only for unbounded models such as the
   Gaussians in cases 1 and 2.
4. *Bounded data at zero noise: can fail.* Red and blue uniform on $[0,1]$, empty density $2x$ on $[0,1]$: $p_P \propto 1/(2x)$ is
   not integrable. The noised products exist and their normaliser grows without bound: $Z_u$ = 1.23, 1.76, 2.35, 2.67 at
   $u$ = 0.1, 0.01, 0.001, 0.0003, with the share of mass within 0.05 of the edge rising 0.08, 0.17, 0.35, 0.44 (`support.json`,
   `S1`).
5. *Disjoint supports.* Red uniform on $[0,1]$, blue on $[2,3]$, empty on $[-1,4]$: $p_R p_B = 0$ everywhere, so $p_P$ is undefined.
   The normalised $q_u$ exists at every $u > 0$ and collapses onto $x = 1.5$ (standard deviation 0.77, 0.24, 0.072, 0.022 at
   $u$ = 1, 0.1, 0.01, 0.001), a point neither expert ever produces: the minimiser of the summed squared distances to the two
   supports (`S2`). A sampler that follows $h_u$ exactly ends on a hybrid.
6. *Single atoms (Dirac experts).* $\mathcal N(x; r, u)\,\mathcal N(x; b, u) / \mathcal N(x; e, u) =
   \mathcal N(x;\, r + b - e,\, u)\; e^{(r-e)^\top(b-e)/u}$, so $q_u = \mathcal N(r + b - e, u) \to \delta_{r+b-e}$: pixel
   arithmetic, the red picture plus the blue picture minus the empty one. Where the objects overlap that is an additive blend, a
   hybrid.
7. *Empirical experts (a finite training set per expert, memorised).* With one empty atom, $q_u$ is the mixture over pairs $(i,j)$
   of $\mathcal N(r_i + b_j - e, u)$ with log weights $(r_i - e)^\top(b_j - e)/u$ (MATH-05 with $K = 0$). As $u \to 0$ all mass
   goes to the pairs maximising $(r_i - e)^\top (b_j - e)$: the limit is degenerate. With several empty atoms the limit is a point
   maximising $F(x) = \max_{ij}[(r_i - e_{k})(b_j - e_{k}) - \tfrac12 (x - r_i - b_j + e_k)^2]$ with $e_k$ the empty atom nearest
   $x$. In the 1-D example (red atoms {0, 1}, blue {0.5, 3}, empty {0, 2}) the predicted point is $x = 1.0$, on the boundary
   between the two empty atoms and equal to no $r_i + b_j - e_k$; the mass within 0.2 of it is 0.30, 0.72, 0.99, 1.00, 1.00 at
   $u$ = 0.3, 0.1, 0.03, 0.01, 0.003 (`S3`).
8. *The reference-level product of DOC-055.* $q_\tau \propto p_{R,\tau} p_{B,\tau} / p_{E,\tau}$ exists for every $\tau > 0$ for image
   data (case 3), so it is a well-posed target. It depends on $\tau$ in the way cases 5 to 7 show: as $\tau$ shrinks it concentrates
   on pairs whose deviations from the empty picture are most aligned. Results must be reported as a function of $\tau$, as DOC-055
   asks.

**DOC-181** (a red-only expert implicitly says "no blue objects"). Correct, and it is the same fact as case 5 in image space: a
picture with a red and a blue object lies off both experts' supports. Division by $p_E$ only removes this constraint when the red
expert's distribution over the "blue part" of the picture equals the empty expert's (the factorised condition of MATH-04).

**Verdict.** DOC-053 and DOC-181: correct. DOC-054: wrong for bounded image data at positive noise (proof in case 3), correct for
unbounded models (cases 1 and 2). DOC-055: correct and well-posed for image data at any $\tau > 0$. DOC-057: correct.

**For experiments.** The CLEVR evidence that the clean product is near-singular is in MATH-09. The decomposition should be stated
against $q_\tau$ for a few $\tau$ (0.05, 0.2, 0.5), and Feynman-Kac weights should stop accumulating below $\sigma = \sqrt\tau$
(MATH-11, item 4).

## MATH-03: the PDE for the product of noised experts

**Claim** (DOC-020, DOC-021, DOC-023, DOC-024). $\partial_u h_u = \tfrac12 \nabla^2 h_u - h_u\, a^\top b$, and
$\partial_u q_u = \tfrac12\nabla^2 q_u - q_u (a^\top b - \mathbb E_{q_u}[a^\top b])$.

**Derivation.** Each noised expert solves the heat equation, so
$\partial_u \log p_{i,u} = \tfrac12(\nabla\!\cdot s_i + |s_i|^2)$. With $S = s_R + s_B - s_E = \nabla \log h_u$:

$$\partial_u \log h_u - \tfrac12\frac{\nabla^2 h_u}{h_u}
= \tfrac12\big(|s_R|^2 + |s_B|^2 - |s_E|^2 - |S|^2\big).$$

Writing $s_R = s_E + a$, $s_B = s_E + b$, the right side is $\tfrac12(-2a^\top b) = -a^\top b$. Integrating over $x$ (boundary terms
vanish when $h_u$ and $\nabla h_u$ decay, which case 3 of MATH-02 guarantees for image data) gives
$\partial_u \log Z_u = -\mathbb E_{q_u}[a^\top b]$, hence the normalised form.

**Numerical check** (`checks.json`, `pde`). 1-D mixture experts with unequal component variances and a two-atom empty. The maximum
residual of the PDE divided by the maximum of $|\partial_u h|$ is 2.8e-4, 8.5e-5, 1.4e-5 at $u$ = 0.05, 0.3, 1; flipping the sign of
the source term gives 2.66, 1.69, 0.66, so the check can tell the sign.

**Verdict.** Correct, with the conditions that all three noised densities are positive and $h_u$ is normalisable with decaying
gradient (true for image data at $u > 0$; not true on the Gaussian intervals of MATH-02 cases 1 and 2).

## MATH-04: the gap is zero exactly when $C_u$ is constant

**Claims** (DOC-026 to DOC-028, DOC-030, DOC-031). $a^\top b = 0$ everywhere is sufficient; $a^\top b = c(u)$ is sufficient;
disjoint coordinates are sufficient but not necessary; the channel-separated toy is an example; a shared independent background
cancels exactly.

**Derivation.** If $C_u$ is constant on the support of $q_u$ for every $u$, MATH-03 reduces to the heat equation and $q_u = P_u q_0$:
zero gap. Conversely, if $D_P = D_{\text{sum}}$ for all $(x,u)$, then $q_u$ and $P_u p_P$ have the same score and the same mass, so
they are equal, $q_u$ solves the heat equation, and MATH-03 forces $q_u(C_u - \mathbb E_{q_u} C_u) = 0$. So:

$$\text{sampling gap} \equiv 0 \iff C_u \text{ is } q_u\text{-almost surely constant for every } u.$$

The deep dive's two conditions are the special cases $c = 0$ and $c \neq 0$. A case with $c \ne 0$: equal covariances, means shifted
along overlapping directions ($a$ and $b$ are constant vectors with $a^\top b = 0.5 + 0.5 = 1$); the gap is 2e-16 at every level
(`gaussian.json`, `G0a-shared-cov`).

**Relation to projective composition.** Bradley et al.'s factorised setting (each concept changes only its own block of coordinates
relative to a shared background distribution, and the blocks are independent under every expert) gives $a$ supported on the red
block and $b$ on the blue block, so $a^\top b = 0$. Orthogonal changes of basis preserve isotropic noise, so blocks may be any
orthogonal subspaces, not only pixel or channel blocks. The literature register owns the exact statement of their theorem; this
paragraph claims only the consequence above.

**The shared background (DOC-031).** Correct only in a restricted sense. If $x = (y, z)$ and every expert is
$f_i(y)\,g(z)$ with the same $g$, the $z$-part of the scores is identical across experts and cancels from $a$ and $b$. But a
background that is independent of the objects and shared by all three experts can still couple them when it is spatially
correlated. Counterexample (`pixels.json`, `A-background`): a 16-pixel strip, red objects in pixels 0 to 7, blue in 8 to 15, never
overlapping, every expert adding the same background $b \sim \mathcal N(0, K_{bg})$. With a white background the gap is 1e-16. With
an Ornstein-Uhlenbeck background ($K_{bg} = 0.09\,e^{-|p-q|/3}$) the clean product's pair log weights spread by 15.0 nats (a red
object at pixels 6 to 7 beside a blue object at 8 to 9 against the two far apart) and the gap reaches 0.018 (0.025 of $\sigma$ at
$\sigma = 0.28$). The mechanism is MATH-05: log weights $(r_i - e)^\top (K + uI)^{-1} (b_j - e)$, and $K^{-1}$ couples neighbouring
pixels. In pixel space an occluded background is not a separate coordinate block either, so "independent background" on CLEVR does
not imply a factorised score.

**The channel-separated toy (DOC-030).** Its red square is (1, -1, -1) and blue (-1, -1, 1) on a black (-1, -1, -1) background, so
the deviations from the empty picture are (2, 0, 0) and (0, 0, 2): orthogonal. MATH-05 then gives a zero gap exactly, as P1-bg found,
although the squares overlap in pixel position.

**Verdict.** DOC-026, DOC-027, DOC-028, DOC-030: correct, and the conditions are also necessary in the "constant" form.
DOC-031: correct only for backgrounds that occupy their own coordinates or are uncorrelated across the pixels the two concepts touch;
counterexample above.

## MATH-05: on mixture experts the plain sum is a temperature mismatch

**Statement.** Let red and blue be mixtures $\sum_i \pi_i \mathcal N(r_i, K)$ and $\sum_j \pi'_j \mathcal N(b_j, K)$ with one shared
component covariance $K$ (a memorised training set has $K = s^2 I$ with small $s$; an added Gaussian background makes $K$ larger),
and let the empty expert be the single component $\mathcal N(e, K)$. Then, with $m_{ij} = r_i + b_j - e$,

$$h_u \propto \sum_{ij} \pi_i\pi'_j\, e^{(r_i - e)^\top (K + uI)^{-1} (b_j - e)}\, \mathcal N(m_{ij}, K + uI),$$
$$P_u p_P \propto \sum_{ij} \pi_i\pi'_j\, e^{(r_i - e)^\top K^{-1} (b_j - e)}\, \mathcal N(m_{ij}, K + uI).$$

**Derivation.** $\mathcal N(x;r,V)\,\mathcal N(x;b,V)/\mathcal N(x;e,V) = \mathcal N(x;\, r+b-e,\, V)\, e^{(r-e)^\top V^{-1}(b-e)}$ for
any covariance $V$ (complete the square; $|r|_V^2 + |b|_V^2 - |e|_V^2 - |r+b-e|_V^2 = -2(r-e)^\top V^{-1}(b-e)$). Apply it with
$V = K + uI$ for the noised experts and with $V = K$ for the clean ones, then noise the clean mixture.

**In words.** The plain sum and the true noised product share every component. They differ only in how much weight each red and
blue pair gets: the product weights a pair by how aligned the two objects' departures from the empty picture are, measured at the
experts' own sharpness $K$; the plain sum measures the same alignment at the blurred sharpness $K + \sigma^2 I$, so at high noise it
treats all pairs as nearly equal. The gap is zero exactly when the alignment is the same for every pair (MATH-04).

**Numerical check.** Every pixel toy computes $D_R + D_B - D_E$ from the experts and the pair-mixture denoiser with these weights
separately; the largest disagreement is 5e-15 (`pixels.json`, `identity_max_abs_error`).

**For experiments.** On CLEVR the empty expert is not one atom (lighting and camera vary), so the formula is not exact there, but
its prediction is checkable cheaply: compute $(r_i - e)^\top (b_j - e)$ over pairs of real red-only and blue-only training renders
against the mean empty render, split by whether the objects overlap, touch or are apart. Positive alignment at overlap (shared
shadows, both darker than the floor) predicts that the exact product prefers merged objects; negative alignment (red and blue
departing from grey in opposite channel directions) predicts it avoids them. MATH-17 and MATH-18 show both regimes.

## MATH-06: the expert-error term

**Claim** (DOC-016, DOC-017, DOC-018). $D_J - \hat D_{\text{sum}} = (D_J - D_P) + (D_P - D_{\text{sum}}) + (D_{\text{sum}} - \hat D_{\text{sum}})$,
and the learned correction can absorb all three.

**Derivation.** An identity (add and subtract). The third term is linear: $(D_R - \hat D_R) + (D_B - \hat D_B) - (D_E - \hat D_E)$.

**What it leaves out.**

1. "True expert" must mean the population distribution of each expert's training renders. The ideal denoiser of the finite training
   set is a memorising mixture (MATH-02 case 7) whose product is degenerate; a network that generalises sits between the two, so the
   third term contains generalisation as well as fitting error.
2. A learned $\hat D_i$ need not be $x + u\nabla\log$ of any density: its implied score field may not be a gradient. Then "the product
   of the learned experts" has no density and Feynman-Kac weighting with the learned fields (MATH-10) has no exact target. An
   alternative split, $D_J - \hat D_{\text{sum}} = (D_J - D_P) + (D_P - D_{\hat P}) + (D_{\hat P} - \hat D_{\text{sum}})$, with
   $\hat P$ the product of the learned experts' implied densities, is the one Feynman-Kac can act on, and it exists only when those
   densities exist.
3. The terms are evaluated wherever the correction is evaluated. Training reads them at noised joint pictures, sampling at plain-sum
   trajectory states (section 6.3 of the deep dive), and the share each term takes differs between the two.

**Verdict.** Correct as an identity; incomplete as a model of what Feynman-Kac can correct. A cheap measurement of the third term:
the curl of $\hat D_i$ (antisymmetric part of its Jacobian, by finite differences on two random directions) at a few states per
noise level.

## MATH-07: the total-variation bounds

**Claims** (DOC-034, DOC-035, DOC-036, DOC-037, DOC-038).
$\mathrm{TV}(q_u, P_u q_0) \le \tfrac12\int_0^u \mathbb E_{q_v}|C_v - \mathbb E_{q_v}C_v|\,dv$, and
$\le \tfrac14\int_0^u \operatorname{osc}_x C_v\,dv$ when $C_v$ is bounded; these use the experts only; they do not bound the
pointwise denoiser gap; $D_P - D_{\text{sum}} = \sigma^2(s_P - s_{\text{sum}})$.

**Derivation.** Write MATH-03 as $\partial_u q = \tfrac12\nabla^2 q + f_u$ with $f_u = -q_u(C_u - \mathbb E_{q_u} C_u)$. Duhamel:
$q_u = P_u q_0 + \int_0^u P_{u-v} f_v\,dv$. The heat semigroup contracts $L^1$, so
$\|q_u - P_u q_0\|_1 \le \int_0^u \|f_v\|_1 dv$, and $\mathrm{TV} = \tfrac12\|\cdot\|_1$ gives the first bound. For a random variable
in $[m, M]$, $\mathbb E|X - \mathbb EX| \le (M-m)/2$ (attained by two equal atoms at the ends), which gives the second.
$D_i = x + \sigma^2 s_i$ is Tweedie's formula, and the coefficients of $D_{\text{sum}}$ sum to 1, so
$D_P - D_{\text{sum}} = \sigma^2(s_P - s_{\text{sum}})$.

**Numerical check** (`checks.json`, `tv_bound_and_kl_identity`). The 1-D mixture experts of MATH-03:

| $u$ | TV | first bound |
|---|---|---|
| 0.051 | 0.218 | 0.250 |
| 0.300 | 0.343 | 0.597 |
| 0.973 | 0.222 | 0.731 |
| 4.0 | 0.070 | 0.790 |

The bound holds and is tight at small $u$.

**Why it is vacuous for pictures.** For bounded data noised by the same $u$, $a = (\bar r(x) - \bar e(x))/u$ when all component
variances are equal (posterior means lie in the data's hull), so $|C_u| \le \delta_R\delta_B/u^2$, with $\delta_R$ the largest
distance between a red picture and an empty one. Then the oscillation bound from a reference level $\tau$ is at most
$\tfrac12\delta_R\delta_B(1/\tau - 1/u)$. For 64 by 64 by 3 pictures that differ from the empty scene by about 0.5 per value over a
few hundred pixels, $\delta_R\delta_B$ is of order 100 or more (about 15 by 15 for 300 pixels), so the bound exceeds 1 (and says
nothing) unless $\tau$ is of order 100, that is $\sigma$ near 10. From $\tau = 0$ both bounds diverge for near-singular experts, since $\int_0 dv/v^2 = \infty$. For Gaussian-tailed experts
$C_v$ is unbounded and the oscillation bound is infinite.

The expectations are under $q_v$, which is not what the plain-sum sampler visits, so "uses the experts only" also needs samples of
$q_v$: Feynman-Kac particles, or another product sampler.

**Verdict.** DOC-034, DOC-035, DOC-038: correct, with the conditions above. DOC-036: correct that no joint data is needed;
misleading in that the bound is not computable from the plain-sum sampler's own states and is vacuous at image scale. DOC-037:
correct; MATH-08 supplies the Fisher-information link it asks for.

## MATH-08: an exact identity for the integrated denoiser gap

**Statement.** With $p_u = P_u p_P$ (the noised clean product) and $q_u$ as above, under the regularity of MATH-03,

$$\mathrm{KL}(p_u \,\|\, q_u) + \frac12\int_0^u \mathbb E_{p_v}\big|s_P - s_{\text{sum}}\big|^2 dv
= \int_0^u \big(\mathbb E_{p_v} C_v - \mathbb E_{q_v} C_v\big)\,dv .$$

Because $\mathbb E_{p_v}|s_P - s_{\text{sum}}|^2 = \mathbb E_{p_v}|D_P - D_{\text{sum}}|^2 / v^2$, this says: the squared sampling
gap integrated over noise levels (weighted by $1/\sigma^4$) is at most twice the integrated difference between the average of
$C_v$ under the true noised product and under the product of noised experts.

**Derivation.** $\frac{d}{du}\mathrm{KL}(p\|q) = \int \partial_u p \log\frac pq - \int \frac pq \partial_u q$. Insert
$\partial_u p = \tfrac12\nabla^2 p$ and MATH-03 for $q$, integrate by parts:
$\tfrac12\int \nabla^2 p\,\log\frac pq = -\tfrac12\int p\,\nabla\log p\cdot\nabla\log\frac pq$ and
$\tfrac12\int \frac pq\nabla^2 q = -\tfrac12\int p\,\nabla\log\frac pq\cdot\nabla\log q$, so
$$\frac{d}{du}\mathrm{KL}(p_u\|q_u) = -\tfrac12\,\mathbb E_{p_u}\big|\nabla\log p_u - \nabla\log q_u\big|^2 + \mathbb E_{p_u}C_u - \mathbb E_{q_u}C_u .$$
Integrate from 0, where $p_0 = q_0$.

**Numerical check.** Gaussian G3 (16 dimensions, closed form for every term): residuals 4e-8, -4e-7, -2e-7, -6e-8 at $u$ = 0.1, 1,
10, 50 against terms of size 0.003 to 0.3 (`checks.json`, `kl_identity_gaussian_G3`). The 1-D mixture grid: residuals 2e-5 to
3e-4 against terms of size 0.03 to 0.8.

**Verdict.** New and proved under the same conditions as MATH-03. It is the missing step DOC-037 asks for, in integrated form.

**For experiments.** It turns the diagnostic into a number with meaning: the integrated gap is bounded by how much the mean of
$C_v$ shifts between the true product and the product of noised experts. The first expectation needs samples of the true product
(unavailable on CLEVR); the second needs Feynman-Kac particles. On the toys both are exact, and it can serve as a unit test of any
future gap estimator.

## MATH-09: the CLEVR diagnostic $C_u$ is already on disk, and it shows the support problem

**Claims** (DOC-041, DOC-042, DOC-044 to DOC-049, DOC-052). Compute $C_u = (D_R - D_E)^\top(D_B - D_E)/\sigma^4$ at every step from
the three predictions; its variation, not its size, is what matters; per-pixel contributions are diagnostics only.

**Derivation.** $a = s_R - s_E = (D_R - D_E)/\sigma^2$ and likewise $b$, so the denoiser form is exact. By MATH-03 and MATH-04
only the non-constant part of $C_u$ under $q_u$ moves probability, so DOC-045's "variance across samples" is the right primary read
and DOC-044's "mean absolute inner product" is not diagnostic on its own (G0a has $C_u \equiv 1$ and zero gap). The per-pixel split
$C_u = \sum_p a_p b_p$ is a decomposition of one number, not of a density ratio (DOC-042 correct).

**It costs nothing on CLEVR, and it already exists.** `paper1_fk_product.py` computes, per particle and step, the increment
$(t_i^2 - t_{i+1}^2)\,\langle D_R - D_E, D_B - D_E\rangle / \hat t_i^4$ from the three expert outputs it already evaluates, and logs
the spread across the 8 particles of a case as `increment_std`. Dividing by $t_i^2 - t_{i+1}^2$ gives the spread of $C_u$; multiplying
by $\hat t_i^4$ gives the spread of $\langle D_R - D_E, D_B - D_E\rangle$ in squared pixel units. From
`paper1-p1bj-plain/rows/summary-c2.json` (128 cases, count 2, churn 40, median over cases):

| step | $\sigma$ | spread of the log-weight increment (nats) | spread of $\langle D_R - D_E, D_B - D_E\rangle$ |
|---|---|---|---|
| 12 | 6.46 | 0.013 | 5.3 |
| 16 | 2.17 | 1.08 | 45 |
| 20 | 0.60 | 2.28 | 6.3 |
| 24 | 0.12 | 4.71 | 0.47 |
| 26 | 0.047 | 11.2 | 0.15 |
| 28 | 0.016 | 22.2 | 0.031 |
| 30 | 0.0043 | 15.9 | 0.0015 |

**What the scaling says.** If the experts had smooth densities with bounded scores, $D_R - D_E = \sigma^2(s_R - s_E)$ would make
$\langle D_R - D_E, D_B - D_E\rangle$ fall like $\sigma^4$ and the increments vanish as $\sigma \to 0$. On CLEVR it falls like
$\sigma^{1.5}$ between steps 26 and 28 and like $\sigma^{2.3}$ between 28 and 30, and the increments stay at 10 to 20 nats per step
to the end. The score differences $s_R - s_E$ and $s_B - s_E$ grow without bound as $\sigma \to 0$, which is the near-singular
support of MATH-02 (cases 5 to 7) measured on the real experts. It also explains why every P1-bj case ends with one surviving
ancestor (`distinct_origins_at_end_mean` 1.0 for counts 1, 2 and 3; from step 21 on, 122 to 128 of the 128 cases resample at every step).

**Recipe for the full diagnostic** (no training, sampling-only GPU time): rerun `paper1_fk_product.py sample --base plain
--equal-weights` with a flag that saves, per step, the per-particle $C_u$, its per-pixel map $a_p b_p$ and its cosine
$a^\top b/(|a||b|)$, on touching and apart cases (DOC-046, DOC-047, DOC-049). The equal-weights run reads $C_u$ under the plain-sum
proposal, not under $q_u$; the weighted run reads it under an approximation of $q_u$; report both.

**Verdict.** DOC-041, DOC-042, DOC-045, DOC-052: correct. DOC-044: correct as stated (it only claims "magnitude"), not a gap
measure. DOC-046 to DOC-049: well-defined diagnostics; DOC-048 (correlation with the learned correction) has no theorem behind it and
is exploratory.

## MATH-10: the Feynman-Kac weight for $p_R p_B / p_E$

**Claims** (DOC-059 to DOC-061, DOC-066 to DOC-068). The product of noised experts and the noised clean product differ; Feynman-Kac
follows the first and reaches the clean product at $\sigma = 0$; reversing time turns the source term into $+q_u(C_u - \mathbb E C_u)$;
the weight is $d\log w = C_u\,dr$ for "the appropriate reverse-SDE proposal".

**Target sequence.** $q_u$, from $u = U = 80^2$ down to $u = 0$, where $q_0 = p_P$. The intermediate targets are $q_u$, not
$P_u p_P$ (DOC-061 correct).

**Weight under the probability-flow ODE.** Let $r = U - u$. The proposal moves particles by $dx/dr = \tfrac12 S$, with
$S = \nabla \log h_u$ (the plain sum's ODE in variance units: $dx/d\sigma = (x - D_{\text{sum}})/\sigma$ with $du = 2\sigma d\sigma$).
Its density obeys $\partial_r\rho = -\tfrac12\nabla\cdot(\rho S)$. The target obeys, from MATH-03 with
$\tfrac12\nabla^2 q = \tfrac12\nabla\cdot(qS)$,
$$\partial_r q = -\tfrac12\nabla\cdot(qS) + q\,(C_u - \mathbb E_{q_u}C_u).$$
A weighted particle measure $\rho w$ with $d\log w/dr = g$ obeys $\partial_r(\rho w) = -\tfrac12\nabla\cdot(\rho w S) + g\,\rho w$, so
$g = C_u$ up to a constant that self-normalisation removes.

**Weight under the reverse SDE.** $dx = S\,dr + dW_r$ gives $\partial_r\rho = -\nabla\cdot(\rho S) + \tfrac12\nabla^2\rho$. For the
target, $-\nabla\cdot(qS) + \tfrac12\nabla^2 q = -\tfrac12\nabla^2 q = -\tfrac12\nabla\cdot(qS)$ because $S = \nabla\log q$, so the same
$g = C_u$ results. The Laplacian terms cancel in both cases only because the proposal's drift is the exact score of $h_u$.

**Under EDM2's churned Heun step** (`S_churn`, $\gamma = \min(S_{\text{churn}}/32, \sqrt2 - 1)$, $\hat t_i = t_i(1+\gamma)$): the
noise-adding half moves $u$ up by $\hat t_i^2 - t_i^2$ under the heat equation, while the target moves by heat plus source, so it
carries $-(\hat t_i^2 - t_i^2)\,C$; the ODE half from $\hat t_i$ to $t_{i+1}$ carries $+(\hat t_i^2 - t_{i+1}^2)\,C$. With $C$ read
once at $(\hat x_i, \hat t_i)$:
$$\Delta\log w_i = (t_i^2 - t_{i+1}^2)\,\frac{\langle D_R - D_E,\; D_B - D_E\rangle(\hat x_i, \hat t_i)}{\hat t_i^{\,4}} .$$

**The full recipe.**

| Part | Requirement |
|---|---|
| proposal | the plain sum, ODE or SDE or churned Heun; the weight above is valid for all three in continuous time |
| initialisation | particles from $\mathcal N(0, U I)$ carry an exact initial log weight $\log h_U(x) - \log \mathcal N(x; 0, UI)$; to first order in $1/U$ this is $\langle x, D_{\text{sum}}(x, \sigma_{\max})\rangle / \sigma_{\max}^2$ plus a constant. On the toys it changed nothing systematic (MATH-12); its spread is about $\lvert m_R + m_B - m_E\rvert / \sigma_{\max}$ for data means $m_i$, estimated (not measured) at a fraction of a nat on CLEVR |
| resampling | when the effective sample size $(\sum w)^2/\sum w^2$ falls below a threshold (N/2 is standard); reset log weights to zero; never after the last step |
| output | a sample of the target is a particle drawn with probability proportional to its weight, or weighted statistics. The highest-weight particle is not a sample of the target |
| discretisation | the left-point rule above is first order. 32 steps were not enough on the toys; 256 were (MATH-12) |
| a reference level | to target $q_\tau$ (MATH-02 case 8), stop adding increments below $\sigma = \sqrt\tau$ and finish the trajectory unweighted |

**Verdict.** DOC-059, DOC-060, DOC-061, DOC-066, DOC-067: correct. DOC-067's "for the appropriate reverse-SDE proposal" undersells it:
the same weight is exact for the probability-flow ODE. DOC-068: correct.

## MATH-11: review of `paper1_fk_product.py` (commit `cdaf733e`)

1. **Weight formula: right.** `product_increment` computes
   $(t_i^2 - t_{i+1}^2)\langle D_R - D_E, D_B - D_E\rangle/\hat t_i^4$ in float64 over all 3 by 64 by 64 values, with the experts
   captured inside the same denoiser call. That is MATH-10 exactly, sign included. Its docstring derivation from Skreta et al.'s
   Proposition 3.3 agrees with mine.
2. **Churn bookkeeping: right.** The docstring's split into $-(\hat t^2 - t_i^2)g$ and $+(\hat t^2 - t_{i+1}^2)g$ is MATH-10's.
3. **Final pick: biased.** "The final picture of a case is its highest-weight particle." That selects the mode of the weighted
   particle set, not a draw from the target. On the counting strip (MATH-12), groups of 8 particles, 256 steps, correct weights:
   the argmax pick gives an overlap rate of 0.874, a pick drawn in proportion to the weights gives 0.647, and the exact target is
   0.653 (`fk.json`, `groups-of-8/steps-256/*-pick`). On CLEVR every case ends with one ancestor, so the bias there is small in
   practice, but the rule should be a weighted draw (or report weighted statistics) so that the method estimates the product.
4. **Weight collapse on CLEVR: not a code bug, a property of the target.** MATH-09 shows the increments do not vanish as
   $\sigma \to 0$, which is what a near-singular product does. With 8 particles every case collapses to one lineage, so a P1-bj result
   is a best-of-8 selection by a product-alignment score with resampled copies, not a sample of the product (DOC-089 applies). A
   reference-level run (no increments below $\sigma = 0.05$, 0.2 and 0.5) is the fix to try; the code needs one condition on the
   increment.
5. **Corrected base.** The docstring states honestly that the product weight is not the Feynman-Kac weight for the corrected
   sampler. The missing term, for a correction $\delta$ added in denoiser units so that the drift's score is
   $S + \delta/u$, is $+\tfrac12(\nabla\cdot\delta + S^\top\delta)/u$ per unit of $r$ under the ODE (from
   $\partial_r q = -\nabla\cdot(q\,\tfrac12(S+\delta/u)) + \tfrac12\nabla\cdot(q\,\delta/u) + q(C - \mathbb EC)$), and twice that
   under the reverse SDE. The docstring's "$-(\mathrm{div}\,\delta + \langle s, \delta\rangle)$ per unit of sigma" matches only if
   "per unit of sigma" means per unit decrease of $\sigma$ and a factor $1/\sigma$ is included. It is not used in the code, so no run
   is affected; the docstring should state its units.
6. **Toy subcommand.** The built-in 2-D toy is a valid nonzero-gap positive control (G1 below, gap up to 0.38 of $\sigma$). Its
   recorded results agree with my independent implementation: unweighted 32-step ODE variance ratio 0.33 there against 0.305 from my
   exact moment equations (MATH-16).

**Verdict.** The weight is correct; the pick rule should change; the CLEVR collapse is the target's near-singularity and the
reference-level variant should run before any reading of P1-bj as "the product".

## MATH-12: the positive control the implementation must pass

**Claims** (DOC-072, DOC-073, DOC-075, DOC-076, DOC-078, DOC-086, DOC-089, DOC-091). Validate on the zero-gap toy, then on a coupled
Gaussian toy with a known nonzero gap, then on CLEVR; a null with 8 particles cannot be read as "no gap".

**The test** (bars fixed in the code as `FK_BARS` before any run): 20,000 particles in one group (so the test is of the weight, not
of particle count), churn 40, 256 steps. Pass when the weighted mean is within 0.02 (root mean square per coordinate) of the exact
product mean and every coordinate's variance ratio lies in [0.95, 1.05]; on the counting strip, when the weighted overlap rate is
within 0.02 of the exact one. The unweighted sampler must fail the same bar, or the toy has no teeth.

**Results** (`fk.json`). G3 is the 16-dimensional coupled Gaussian (red narrows coordinates 0 to 3 to variance 0.2, blue narrows 2
to 5 to variance 0.3, means shifted; DOC-076's "shared background and concept-dependent covariances", with the empty expert as the
shared unit background).

| Toy | Steps, churn | Unweighted | P1-bj weight | Passes |
|---|---|---|---|---|
| G1 (P1-bj's own 2-D toy) | 256, 40 | variance ratio 0.88 to 0.90 | mean error 0.007, ratio 0.97 to 1.01 | yes; unweighted fails |
| G3 (16 dimensions) | 256, 40 | ratio 0.89 to 1.02 | mean error 0.007, ratio 0.97 to 1.03 | yes; unweighted fails |
| G3 | 32, 40 | ratio 0.84 to 1.11 | ratio 0.98 to 1.11 | no |
| G3 | 256, 0 (ODE) | ratio 0.44 to 1.02 | ratio 0.88 to 1.17 | no (MATH-13) |
| counting strip, angle 60, s 0.5 | 256, 40 | overlap 0.572 against 0.653 | 0.644 | yes; unweighted fails |
| counting strip | 32, 40 | 0.552 | 0.596 | no |

A trapezoid variant of the weight (using Heun's second evaluation) and the exact initial weight did not improve the 32-step results
consistently (rows `trap`, `trap+init`), so the 32-step failure is the sampler's own discretisation, which also shows in the
unweighted variance ratios on coordinates with no gap.

**Reading.** The implementation passes the nonzero-gap positive control at 256 steps with churn, and corrects about half of the gap
at the production setting of 32 steps. DOC-078 ("a nonzero-gap analytical benchmark is not documented") is out of date: P1-bj's
`toy` subcommand is one, and G3 and the counting strip are stronger ones. DOC-089 and DOC-091 are correct and sharpened by MATH-09:
with 8 particles and one surviving lineage per case, a P1-bj null says nothing about the size of the CLEVR gap.

**What the CLEVR run should add.** A 256-step run on a small subset (the toy says 32 steps under-correct), the reference-level
variant, the weighted-draw pick, and the particle sweep of DOC-079 to DOC-083 on that subset.

## MATH-13: the deterministic sampler with weights can have infinite-variance weights

**Statement.** Importance weights from a proposal $\mathcal N(\mu, \kappa\,\sigma_t^2)$ to a target $\mathcal N(\mu, \sigma_t^2)$
have finite variance only if $\kappa > 1/2$. The plain-sum ODE contracts the product's variance in the coupled directions: its
final variance ratio is 0.305 on G1 and 0.44 on G3 (exact moment equations, `gaussian.json`, `plain_sum_sampler_final`). Both are
below 1/2, so the deterministic sampler plus Feynman-Kac weights has infinite-variance weights there, and more particles converge
very slowly. That is what the toys show: G1 with churn 0 stays at variance ratio 0.74 at 256 steps (P1-bj's own record: 0.87 at 256
and 0.91 to 0.94 at 1,024), while with churn 40 (unweighted variance ratio 0.88 to 0.90, above 1/2) it passes.

**For experiments.** Run Feynman-Kac on CLEVR only with churn (P1-bj's default of 40 is right), and treat any `--churn 0` weighted
result as unreliable.

## MATH-14: the deterministic transport alternative

**Claims** (DOC-092, DOC-093, DOC-094). $v_u = -\tfrac12 s_{\text{sum}} + w_u$ with $\nabla\cdot(q_u w_u) = q_u(C_u - \mathbb E_{q_u}C_u)$;
with $w = \nabla\phi$ a weighted Poisson equation; not cheap in 12,288 dimensions.

**Derivation.** For a pure transport $\partial_u q = -\nabla\cdot(q v)$ to reproduce MATH-03 in forward $u$, write
$\tfrac12\nabla^2 q = -\nabla\cdot(q\,(-\tfrac12 S))$; then $v = -\tfrac12 S + w$ requires $-\nabla\cdot(qw) = -q(C - \mathbb E C)$,
as stated. The right side integrates to zero, which is the solvability condition, and a solution of the weighted Poisson equation
exists and is unique up to constants when $q_u$ satisfies a Poincaré inequality. Near a degenerate target (MATH-02 cases 5 to 7)
that constant blows up and $w$ becomes large, which is the transport version of the weight collapse.

**Verdict.** Correct, with conditions. Not built.

## MATH-15: distilling the product correction, and the classifier ratio

**Claim** (DOC-099, DOC-103). Train $G_\phi$ with $\mathbb E\,\|x_0 - D_{\text{sum}}(x_\sigma) - G_\phi(x_\sigma)\|^2$, $x_0 \sim \hat p_P$,
then $H_\theta$ on joint data.

**Derivation.** The minimiser is $G^* = \mathbb E[x_0 \mid x_\sigma] - D_{\text{sum}} = D_{\hat P} - D_{\text{sum}}$: the sampling gap
of whatever $\hat p_P$ the sampler produced. Correct, with two conditions beyond DOC-103's "the sampler must be validated":
$\hat p_P$ must be the product at the chosen reference level $\tau$ (MATH-02), and $H_\theta$ is trained at noised joint pictures,
where $G_\phi$ is evaluated off its own training distribution wherever the joint puts mass that the product does not (touching,
non-hybrid scenes). The second stage's target is the interaction gap only where $G_\phi$ generalises there.

**Claim** (DOC-105, DOC-106). $p_J \propto p_P L$ with $L \propto p_J/p_P$; a calibrated classifier's odds, prior-corrected,
estimate it; extreme ratios defeat resampling.

**Derivation.** Correct when $p_J$ is absolutely continuous with respect to $p_P$. For twisted sampling the optimal intermediate
twist is $\mathbb E_{p_P}[L(x_0)\mid x_\sigma] = p_{J,\sigma}(x_\sigma)/p_{P,\sigma}(x_\sigma)$, which a classifier between noised
joint and noised product pictures at level $\sigma$ estimates. A classifier trained against plain-sum samples instead estimates the
ratio to the plain sum's output, a different but also usable target. MATH-02 case 5 is DOC-106's extreme case: when the product puts
no mass on non-hybrid touching scenes, $L$ is infinite there.

**Verdict.** Both correct, with the conditions stated.

## MATH-16: toys with a known nonzero sampling gap

Every family has a negative control whose gap is exactly zero by MATH-04 or MATH-05, and the code reports it to machine precision,
which is the evidence that the positive controls' gaps are not numerical error. "Gap" is the largest root mean square of
$D_P - D_{\text{sum}}$ over the 32 EDM2 levels (pixel units); "gap over $\sigma$" its largest ratio to $\sigma$; "sampler KL" is
$\mathrm{KL}$ from the plain-sum sampler's exact final distribution to the product (probability-flow ODE / reverse SDE, exact start).

| Task | Toy (file, key) | Control | Gap | Gap over $\sigma$ (at $\sigma$) | What the plain sum ends with |
|---|---|---|---|---|---|
| (a) shared independent background | strip, white background (`pixels`, `A-background/white`) | negative | 1e-16 | 3e-14 | |
| (a) | strip, Ornstein-Uhlenbeck background (`A-background/correlated`) | positive | 0.018 | 0.025 (0.28) | pair log weights wrong by up to 15 nats at $\sigma = 0$ |
| (b) correlated background and object features | lighting, objects = background + offset (`lighting`, `L0`) | negative | 1e-15 | 1e-14 | exact |
| (b) | lighting, object brightness scales with lighting, background pixel exact (`L1`) | positive; clean product equals the joint (KL 1.3e-5) | 0.098 | 0.66 (0.12) | KL 2.1 / 1.9; $h_u$ not normalisable for $\sigma \in [0.023, 0.226]$ |
| (b) | as L1, background noise 1e-4 (`L2`) | positive, interaction gap also nonzero (KL joint to product 0.16) | 0.37 | 0.79 (0.077) | KL 1.9 / 1.6 |
| (c) coupled Gaussians | equal covariances, overlapping means (`gaussian`, `G0a`) | negative, $C_u \equiv 1$ | 2e-16 | 1e-16 | exact |
| (c) | disjoint coordinates (`G0b`) | negative, $C_u \equiv 0$ | 7e-15 | 2e-16 | exact |
| (c) | P1-bj's 2-D toy (`G1`) | positive | 0.59 | 0.38 (1.17) | KL 0.58 / 0.065; ODE variance ratio 0.305 |
| (c) | 16 dimensions, two shared coordinates (`G3`) | positive; the Feynman-Kac test | 0.15 | 0.11 (0.84) | KL 0.39 / 0.066; ODE variance ratio 0.44 on shared coordinates |
| (d) overlapping squares | 8 by 8, 2 by 2 squares, orthogonal colours (`pixels`, `P0a`) | negative (the P1-bg situation) | 9e-16 | 2e-14 | overlap rate 0.140 against exact 0.150 |
| (d) | shared channel, red left half, blue right half (`P0b`) | negative | 3e-16 | 2e-14 | no overlaps, as exact |
| (d) | colours 60 degrees apart, s = 0.05 (`P1-shared-60deg-s0.05`) | positive | 0.115 | 0.106 (0.84) | overlap rate 0.622 against exact 1.000 |
| (d) | the same, s = 0.5 | positive | 0.091 | 0.088 (0.84) | 0.425 against 0.987 |
| (d) with shadows | orthogonal colours, each square shades the column to its right (`P2`, s = 0.05) | positive: shadows alone create a gap | 0.152 | 0.151 (0.84) | 0.189 against 1.000 |
| (e) coupling strength, Gaussians | expert directions 90, 75, 60, 45, 30, 15, 0 degrees apart (`G2-angle-*`) | 90 negative | 0, 0.18, 0.33, 0.45, 0.54, 0.59, 0.61 | 0, 0.090, 0.165, 0.223, 0.263, 0.288, 0.296 | ODE KL 0, 0.039, 0.12, 0.21, 0.27, 0.31, 0.32 |
| (e) coupling strength, squares | colour angle 90, 75, 45, 30, 0 degrees, s = 0.5 (`E-angle-*`) | 90 negative | 3e-16, 0.053, 0.093, 0.098, 0.100 | 3e-14, 0.057, 0.079, 0.077, 0.074 | exact overlap 0.150, 0.703, 1.000, 1.000, 1.000 |

Notes. The overlap rates of the plain-sum sampler come from 4,000 Heun trajectories (32 steps, no churn), each read by its nearest
pair component; the pair-level total variation also stored in `pixels.json` has a sampling floor of about 0.3 at 4,000 samples over
2,401 pairs and should not be read. Under joint-distributed queries (P1-bg's protocol), the stored projection share of the gap on
the correction is often negative (for example -5.2 at $\sigma = 2.9$ in P1 at s = 0.5): see MATH-17.

**For experiments.** These toys are the unit tests for any gap estimator, any Feynman-Kac variant (MATH-12) and any distilled gap
correction (MATH-15): each has an exact answer per noise level. The squares toys with shadows (P2) are the closest to CLEVR's
contact region and need no colour overlap to produce a gap.

## MATH-17: closing the sampling gap can move the picture away from the joint

**Statement, by example.** In the squares toy at colour angle 60 degrees, the exact product puts all its mass on overlapping
(hybrid) pairs (overlap 1.000 at s = 0.05; 0.987 at s = 0.5), while the plain-sum sampler overlaps 0.62 (0.42) of the time and the
joint, by construction, never. On the counting strip at 60 degrees and s = 0.1, the exact product reads correctly 0% of the time
and the plain-sum sampler 4.8%. The plain sum is closer to the joint than the exact product is. Under joint queries the sampling gap
points against the correction (negative projection shares, MATH-16 note): the sampling gap and the interaction gap partly cancel,
and the correction is smaller than either.

**Why.** MATH-05: the product upweights pairs whose departures from the empty picture are aligned, and the plain sum flattens those
weights at high noise. When the aligned pairs are the physically wrong ones (overlaps, shared shadows), sampling the product
exactly makes things worse.

**For experiments.** "Feynman-Kac repairs the product" and "Feynman-Kac improves CLEVR" are different claims. DOC-087 ("FKC repairs
CLEVR blending, so sampling was contributing") and DOC-088 need a third reading: Feynman-Kac makes blending worse, so the product
itself prefers blends and the sampling gap was hiding part of the interaction gap. MATH-05's cheap pair-alignment check on real
renders predicts which of the three to expect before the GPU run.

## MATH-18: a counting counterexample with perfect experts and an exact product

**Claims** (DOC-171, DOC-173, DOC-174). Perfect experts are neither sufficient nor necessary for perfect composed counts; correct
counts do not give a compatible arrangement; collision merges objects.

**The construction** (`counting.json`). A strip of 10 pixels with 2 colour channels and background 0. The red expert is the uniform
mixture over the 45 placements of two single-pixel red objects (colour (1, 0)), with pixel noise of standard deviation s; the blue
expert the same with colour $(\cos\theta, \sin\theta)$; the empty expert is the background with the same noise. The counter calls a
pixel red or blue within distance 0.5 of that colour, background within 0.5 of 0, and otherwise unrecognised; a picture is correct
when it has exactly 2 red, 2 blue and no unrecognised pixel. By MATH-05 the exact product is the mixture over pairs of placements of
the overlay $r_i + b_j$ with log weight $k_{ij}\cos\theta / s^2$, where $k_{ij}$ is the number of shared pixels; an overlay with a
shared pixel has an unrecognised pixel there, so every overlapping pair is a miscount.

| Angle | s | Red expert's own samples counted correctly | Exact product miscounts | All four objects merged into two hybrids | Plain-sum sampler reads correctly |
|---|---|---|---|---|---|
| 60 | 0.1 | 1.000 | 1.000 | 1.000 | 0.048 |
| 60 | 0.03 | 1.000 | 1.000 | 1.000 | 0.046 |
| 90 | 0.1 | 1.000 | 0.378 (= 17/45) | 0.022 | 0.616 |
| 120 | 0.1 | 1.000 | 1e-22 | 1e-45 | 0.987 |

**The counterexample** is the first row: both experts count perfectly on their own samples, the product is sampled exactly, and the
composition miscounts with probability 1, because the product's weight $e^{k\cos\theta/s^2}$ (e^100 for two shared pixels) prefers
stacking each red object on a blue one. At 90 degrees (deviations orthogonal, zero sampling gap, the P1-bg situation) the exact
product still miscounts whenever independent placements collide, 17 of 45. The over-generation the deep dive reports on CLEVR
(section 5.5) cannot come from this mechanism: an exact product of one-atom-empty mixtures only overlays, so it can
merge objects but never add one. Extra objects must come from the sampling gap, the experts' own errors, the correction or the
repair.

**Verdict.** DOC-171, DOC-173, DOC-174: correct, now with an exact instance.

## MATH-19: when perfect experts do give perfect composed counts

**Claim** (DOC-180). If red is supported on $\mathcal C_R = \{N_R = n_R\}$, blue on $\mathcal C_B$, and the product exists, then
$\operatorname{supp} p_P \subseteq \mathcal C_R \cap \mathcal C_B$, and exact sampling satisfies both counts.

**Derivation.** $p_P = 0$ wherever $p_R = 0$ or $p_B = 0$, so the inclusion holds; exact sampling then lands in the intersection.
Correct. It is vacuous for red-only and blue-only experts (DOC-181, DOC-182): if $\mathcal C_R$ is read by the same counter on the
composed picture, a red-only expert's support contains no picture with blue objects, so the intersection contains no picture with
both colours and the product does not exist (MATH-02 case 5). If instead each count is read only on its own expert's pictures, the
inclusion says nothing about composed pictures.

**Sufficient conditions that are not vacuous.**

1. *Factorised experts and local counters.* Coordinates split, after an orthogonal change of basis, into blocks $(x_1, x_2, x_3)$
   with $p_E = g_1 g_2 g_3$, $p_R = f_1 g_2 g_3$, $p_B = g_1 f_2 g_3$; the red count depends on $x_1$ only and the blue on $x_2$
   only. Then $p_P = f_1 f_2 g_3$ exists, the sampling gap is zero (MATH-04), and perfect experts give perfect composed counts
   with the plain sum itself. Moving objects break this in pixel space; it can hold in an object-slot or scene-graph representation.
2. *One-atom-empty mixtures* (MATH-05). Composed counts are perfect under the exact product if and only if every pair with
   positive weight is non-overlapping. As $s \to 0$ this holds if and only if every overlapping pair has smaller alignment
   $(r_i - e)^\top(b_j - e)$ than the best non-overlapping pair: true when the two colours depart from the background in opposed
   directions (angle 120: miscount 1e-22), false when they are aligned (angle 60). In the opposed case the limiting product is the
   uniform distribution over non-overlapping placements, which is the joint of this toy.

**Verdict.** DOC-180 correct and vacuous for the experts used here. DOC-181 correct. DOC-182 correct: the disjoint-channel toy sits
under condition 2 with orthogonal colours, where the product overlays objects freely (17 of 45 placements collide) and only a
channel-wise counter calls those correct.

## MATH-20: arithmetic in the deep dive

| Claim | Check |
|---|---|
| page 3: 354, 407, 442, 474, 514 of 626 are 56.5%, 65.0%, 70.6%, 75.7%, 82.1% | 56.55, 65.02, 70.61, 75.72, 82.11: correct |
| DOC-007: +14 points; best-of-four +25.6 | 70.61 - 56.55 = 14.06; 82.11 - 56.55 = 25.56: correct |
| section 5.5: 101 + 68 + 15 = 184 failures, 54.9%, 37.0%, 8.2% | 184 = 626 - 442; 54.89, 36.96, 8.15: correct |
| section 5.5: 114 of 256 (44.5%) and 70 of 370 (18.9%) | 44.53, 18.92; 256 + 370 = 626, 114 + 70 = 184: correct |
| section 6.1: +35 counts, +51 contact | 442 - 407, 562 - 511: correct |
| page 11: 64 by 64 by 3 = 12,288 | correct (the EDM2 experts here run in pixel space, `paper1_sample.unit_noise`) |
| DOC-281: $K = n_R n_B = 9$; page 33 illustration 100 by 9 by 0.4 = 360 | correct |
| DOC-283, 7.8: $N_{\text{contact}}$, $N^*(T)$, $\eta(T)$, 3,000 / 300 = 10 times, 90% less | correct as definitions; $N^*$ needs $M(N)$ estimated with confidence intervals across training seeds, since a noisy $M$ is not monotone in $N$ |

## What this means for the experiments

1. **Run Feynman-Kac at a reference level before reading P1-bj.** The CLEVR weights collapse because the increments do not shrink
   as $\sigma \to 0$ (MATH-09); stop the weight below $\sigma$ = 0.05, 0.2 and 0.5 and report effective sample size and distinct
   ancestors per level. Replace the highest-weight pick with a weighted draw (MATH-11).
2. **Use 256 steps on a small subset for the validation reading.** 32 steps under-correct even on the Gaussian test (MATH-12).
   Keep churn on (MATH-13).
3. **Predict the sign before the GPU run.** Compute the pair alignment $(r_i - e)^\top(b_j - e)$ over real red-only and blue-only
   renders against the mean empty render, split by overlap, contact and apart (MATH-05). Positive alignment at contact predicts that
   exact product sampling makes blending worse (MATH-17).
4. **State the decomposition against $q_\tau$** for a few $\tau$, since the clean product is near-singular on CLEVR (MATH-02,
   MATH-09).
5. **Give any future gap estimator the toys of MATH-16 as unit tests,** including the shadow toy, which produces a gap with
   orthogonal colours, and the lighting toy, where the clean product equals the joint and the plain sum still ends at KL 2.1.
6. **Do not read a counting improvement from Feynman-Kac as evidence about interaction** without MATH-18's distinction: an exact
   product can miscount with probability 1 under perfect experts, and can only merge objects, never add them.
