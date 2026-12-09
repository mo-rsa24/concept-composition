# When composition needs a learned term: three errors, one diagnostic

The owner's framing for Paper 1, stated formally. A product of experts can fail for three separate reasons, each has
its own remedy, and a cheap measurement says which one a benchmark suffers from before any method is run. Paper 1's
correction is the remedy for one of the three, which is why it wins on CLEVR touching scenes and loses on Coloured
MNIST and zero-example CelebA. Paper 2's stacked dials sit in the same frame as a fourth case.

## Words this uses

**Plain sum.** $D_\text{sum} = D_a + D_b - D_\varnothing$: two experts' guesses of the clean picture, minus the
unconditioned (or empty-scene) model's, at one noise level $\sigma$.

**The missing term.** $\delta = D_\text{joint} - D_\text{sum}$, everything the plain sum lacks. With
$D(x;\sigma) = x + \sigma^2 \nabla_x \log p_\sigma(x)$ it is a score difference times $\sigma^2$.

## The identity

Bayes' rule at noise level $\sigma$, for a noisy picture $x$ and two conditions $a$ and $b$:

$$
p_\sigma(x \mid a, b) \;=\; \frac{p_\sigma(x \mid a)\, p_\sigma(x \mid b)}{p_\sigma(x)} \cdot r_\sigma(x) \cdot \frac{p(a)\,p(b)}{p(a,b)},
\qquad r_\sigma(x) = \frac{p(a, b \mid x)}{p(a \mid x)\, p(b \mid x)} \text{ with } x \text{ noisy at } \sigma .
$$

Taking $\sigma^2 \nabla_x \log$ of both sides:

$$
\delta_\sigma(x) \;=\; \sigma^2\, \nabla_x \log r_\sigma(x).
$$

$r_\sigma$ asks: once you have seen the noisy picture, do the two conditions still tell you anything about each other?
If not ($r_\sigma = 1$ everywhere) the plain sum is exact at that noise level. On CLEVR the subtracted model is the
empty-scene expert, not an unconditioned one, so the exact form there is the four-cell odds ratio
$\frac{p_\sigma(x \mid a,b)\,p_\sigma(x \mid \text{neither})}{p_\sigma(x \mid a)\,p_\sigma(x \mid b)}$, with each expert's own training
scenes as its condition. This is CFGComposer's copula score
(its Eq. 9) and the quantity CoInD's and DCFM's penalties drive to zero (the [four-methods figure](four-methods-one-term.png)).

## Three errors

$\delta$ has three sources. In the formula, interaction and marginal bias are one term (both live in $r_0 \ne 1$ as the
experts learned it); they are told apart only operationally, by which remedy closes the gap. The experts are trained models, so write $\hat p(x \mid a)$ for what expert $a$ learned.

| Error | What it is | Zero when | Remedy | Needs joint examples? |
|---|---|---|---|---|
| **1. Sampler error** | Conditions independent given the clean picture ($r_0 = 1$) but not given the noisy one ($r_\sigma \ne 1$ for $\sigma > 0$): noise blurs the evidence, so the sum of noisy scores is not the score of the noisy product (Du et al. 2023) | never exactly; small when the concepts occupy separate pixels | a consistent product sampler: Langevin or HMC correctors, sequential Monte Carlo (Du et al., SuperDiff, FKC) | no |
| **2. Interaction** | Conditions dependent even given the clean picture ($r_0 \ne 1$): the joint holds something neither concept carries alone (contact, occlusion, shadow, two objects sharing pixels) | the concepts are conditionally independent given the clean picture (CoInD's CI relation, Eq. 27) | learn it from joint examples: CFGComposer (a whole joint model), Paper 1 (a small correction) | **yes** |
| **3. Marginal bias** | An expert learned $p_\text{train}(x \mid a)$, which differs from the target's $p(x \mid a)$: its training data carried the other concept in a skewed way (CelebA: every smiling face it saw is female) or not at all in the way the target needs (CLEVR: lone scenes) | each expert's training data has the target's marginal for its concept | debias the experts: CoInD, DCFM (enforce independence across seen combinations) | no, but needs the combinations around it |

A learned correction trained on joint data estimates errors 1, 2 and 3 together, as they appear in that data. Two
consequences follow. Where joint data has no example of a combination, the correction learns that the combination is
absent (D46: the correction pulls "smiling male" requests toward smiling women, 35.0 percent, and serious men, 28.4
percent). Where the error is mostly sampler error, a correction pays for joint data to fix what a sampler fixes with
none: it can learn the sampler error, but at a cost in joint data and, on Coloured MNIST so far, badly fitted.

## The diagnostic

Run a consistent product sampler on the plain sum, with no joint data, and compare it with the joint model:

- **It reaches the joint model:** the benchmark is dominated by sampler error. Use a corrector. A learned correction
  can only tie, at a cost in joint data.
- **It stays well below:** interaction or marginal bias remains. Telling those two apart takes a second read: whether
  debiasing the experts with no joint example of the target combination closes the gap (marginal bias), or only joint
  examples do (interaction).

The diagnostic is one-sided. A corrector that fails may be under-run (too few steps, too small a step), so the
sampler's settings are fixed and stated before the read.

## Where each benchmark sits, by what is measured so far

| Benchmark | Corrector on the plain sum | Reading | Our correction |
|---|---|---|---|
| CLEVR, red touching blue | plain sum with 20 Langevin steps: 0 of the first 66 touching seeds meet (supervisor.md, 27 November) | interaction and marginal bias (lone-scene experts) dominate | wins at 800 to 1,300 joint scenes (D14, D30); ties at full data (EXP-G-06) |
| Squares toy (exact) | sampler gap computed exactly: at most 8e-13 per pixel (P1-bg) | pure interaction | the corrector helps the learned term (0.895 to 0.996), not the plain sum (0.000) |
| Coloured MNIST, seen pairs | plain sum 0.805 to 0.988 with 20 Langevin steps; joint 0.988 (D48) | sampler error | below the plain sum (0.758): costly here and badly fitted or overshooting (D44d separates the two) |
| Coloured MNIST, unseen pairs | plain sum 0.380 to 0.637; joint 0.987 (D48) | sampler error plus a remainder: marginal bias (each digit expert saw 5 colours) or an under-run corrector (Friday option J2 separates them) | 0.596, below the corrected plain sum |
| CelebA, smiling male held out | not run | marginal bias with zero examples; the true interaction between smiling and male is unmeasured | learns the absence (0.189 against the plain sum's 0.692) |

## What this lets Paper 1 claim

A learned correction is the right remedy where the interaction error is large and some joint examples exist, and only
there. The diagnostic predicts, before the method runs, which benchmarks those are. The claim is falsifiable per
benchmark: write the diagnostic's reading first, then run the correction, and check the prediction.

This is a scope condition, stated with its own test, not an excuse after the fact. It only reads that way if the
diagnostic's prediction is written before each benchmark's method result. For CLEVR, Coloured MNIST and CelebA the
results already exist, so those three illustrate the frame; the claim's test is the next benchmark run in order:
diagnostic, prediction, then method.

**A CelebA experiment that needs an interaction** pairs attributes that change the same pixels and depend on each other
in real faces (for example eyeglasses with eye shape, or a hat with hair), at k joint examples, against a joint model
on the same k. Smiling and male, held out entirely, tests marginal bias, which is CoInD's question.

**Prior work this must cite.** Du et al. 2023 (sampler error, MCMC remedy); Bradley et al., projective composition
(conditions under which composition is exact: disjoint factors); CoInD (the CI relation and marginal bias);
CFGComposer (the copula score as a learned interaction). The new part is the three-way split measured on real
benchmarks and used to predict where each remedy wins.

## Paper 2 in the same frame

Dials (LoRA sliders on SDXL) trained apart and stacked: each dial is a condition with a strength. Stacking two dials
trained apart gives the same identity with $r_\sigma$ measured between dials, so interference between dials is an
interaction error, and a stacking correction is Paper 1's remedy applied to dials. The strength adds a continuous axis:
whether the interaction changes with the strength. Paper 2 must answer the objection the SDXL LoRA work met: when the
joint is one prompt away, a learned joint-minus-product term adds little. The answer is that dials control what a
prompt cannot (a count, an identity, a strength), so the joint is not available by prompting.
