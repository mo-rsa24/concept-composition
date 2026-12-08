# Reading the residual: what the correction is, and how to see it

What fourteen papers and our own algebra say about the residual between the joint model and the plain sum of experts
(the thing Paper 1's correction learns), why the earlier SDXL measurements of it (norms, MSE, CLIP similarity, MDS plots)
did not predict which pairs fail, and which measurements can. Read on 8 December 2026 from a ChatGPT discussion of the
literature and the papers it cites. The tests it leads to are group I of [the Friday list](friday-options.md#i-reading-the-residual).

## Words this uses

- **The plain sum:** the composed denoiser D_R + D_B − D_E (red expert plus blue expert minus empty-scene expert).
- **The residual:** the joint denoiser minus the plain sum. The correction is trained to predict it.
- **Denoiser units:** differences between clean-picture guesses D. Score units divide by σ², noise-prediction units by σ.
  Sizes compared across noise levels mean different things in each.
- **The two pushes:** a = D_R − D_E and b = D_B − D_E, what each concept does to the picture relative to an empty scene.

## The short answers

| Question | Answer |
|---|---|
| Is an analysis of the residual possible? | Yes, but not through its size. Its exact meaning is known (below). What carries information is its pieces per noise level in denoiser units, how much the two pushes overlap (a·b), its effect on counts and contact, and the part of it that actually changes the distribution |
| Can we interpret what the correction does at each sampling step? | Yes. Three noise bands do different jobs ([the noise-level picture](/datasets/mmolefe/poe_repair_min/paper1/paper1-friday-options/residual-reading/figures/what-happens-at-each-noise-level.png)): at the highest noise only a mean image shows; in a middle window the pick between a hybrid and two objects is made; at low noise the possible end points are fixed. Tests I2, I4 and I6 locate these bands on our models |
| Where can the scores be interpreted? | Per noise level, per pixel, in denoiser units, and most of all in the middle window and at pixels where the two objects interact (contact, occlusion, shadow). Not through whole-picture norms or one plot pooled over all steps |
| Can they be visualised? | Yes: per-pixel maps of the residual and of the overlap of the two pushes; the mean "both minus singles" image; runs of the joint, plain and corrected models from one starting noise, showing where they part; the share of starts that settle on two objects at each noise level. Pooled PCA or MDS of trajectories cannot work: one direction, the shrinking noise, holds 99.94 to 99.997 percent of a trajectory's variance |
| Would it help? | For Paper 1, yes: it explains why plain composition fails at contact and predicts that a correction switched off at low noise can only change the pick, not the end point (test I2 could change the recipe). Whether any of it predicts which SDXL pairs fail is unknown; test I1 decides that at no GPU cost |

## What the residual is

**Exactly:** if the four kinds of scene (both colours, red only, blue only, empty) are treated as the four cells of one
mixture, the ideal correction is

D_joint − (D_R + D_B − D_E) = σ² ∇ log [ P(both | x) P(empty | x) / ( P(red only | x) P(blue only | x) ) ]

σ² times the uphill direction of the 2×2 table's log odds ratio, judged from the noisy picture. It holds for any four
distributions (the mixture's own density and priors cancel), so it applies to our checkpoints as they are. The plain sum is
exact when the odds ratio does not change with the picture. Consequences:

- The exact residual is a gradient. The "rotating, harmless" error of
  [Diffusion Models Observe Only Gradients](https://arxiv.org/abs/2606.06179) can only come from network error.
- At the best fit of its training, plain sum plus correction is the joint denoiser for the given counts and layout, so the
  method targets the joint scene distribution.
- In the Gaussian approximation ([Hidden Linear Structure](https://arxiv.org/abs/2311.10892)) the residual is the gradient
  of a quadratic classifier's log odds: a fixed mean "both minus singles" image at high noise, a bump near σ² equal to each
  direction's variance, and a double count at low noise in directions either colour could occupy but the empty scene does
  not.
- Bradley's condition for composition ([Local Mechanisms](https://arxiv.org/abs/2509.16447)) and Concept Algebra's "causal
  separability" ([Concept Algebra](https://arxiv.org/abs/2302.03693)) are stricter special cases of the odds ratio staying
  constant. Both fail where objects interact, which is where D35 found the correction working.

**Where samples end up:** [Liu and Zuazua](https://arxiv.org/abs/2605.12231) prove that exactly mixed experts that reproduce
their training data send every sampling path to a combination of training points, one per expert. A numerical check with
three experts lands on red scene + blue scene − empty scene. That is a valid joint scene only when the objects do not touch,
occlude or shade each other. Their bound on how much a late error can do, converted to our units (∫ |r_D|²/σ dσ finite),
means a correction that fades at low noise can only change which end point is picked.

## Why the earlier measurements could not predict failure

1. **Size is dominated by things unrelated to failure.** A noise prediction's size is about √d whatever the picture shows
   ([Geometric Regularity](https://arxiv.org/abs/2506.10177)); more than 99 percent of a whole prediction is the trivial
   Gaussian part; at low noise the residual in score units is dominated by fine detail.
2. **The pick is invisible at most noise levels.** Weights between modes show only where the sampler is still undecided
   between them ([an exact example](/datasets/mmolefe/poe_repair_min/paper1/paper1-friday-options/residual-reading/figures/residual-norm-misses-mode-weights.png):
   at noise 0.1 the gap between two denoisers with wrong mode weights is 1e-14 while the KL divergence is 0.511). An
   average over all steps dilutes it ([Blindness of score-based methods](https://arxiv.org/abs/2008.10087)).
3. **The measured residual includes network error, mostly of the harmless kind.** On CIFAR-10 a trained network keeps about
   10 units of squared error of which about 0.2 changes the distribution (gradients paper, Figure 4). The SDXL residual was a
   difference of network outputs. Whether their harmless parts cancel is unknown.
4. **End points are fixed by geometry, not weights.** At low noise the field depends only on where the training pictures
   are (Liu and Zuazua), so a low-noise norm sees geometry.

CLIP similarity compares the prompts' text, not what each concept does to the picture. The earlier cross-seed cosine of
0.002 is below the roughly 0.004 typical of random directions in 65,536 dimensions, so it may carry no information.

## The fourteen papers in one line each

| Paper | What it gives us |
|---|---|
| [Concept Algebra](https://arxiv.org/abs/2302.03693) | concepts add cleanly under "causal separability"; its Figure 8 shows a direction learned on deer failing on nurses |
| [Local Mechanisms](https://arxiv.org/abs/2509.16447) | a location-bound condition for composition; its own three-animal prompt fails in all 10 shown seeds |
| [Concept Discovery](https://arxiv.org/abs/2605.07078) | needs an image of the target; its useful idea is finding where the field settles at a fixed noise level (test I4) |
| [Hidden Linear Structure](https://arxiv.org/abs/2311.10892) | the Gaussian picture of the residual (test I5) |
| [Geometric Regularity](https://arxiv.org/abs/2506.10177) | trajectories are nearly straight and share one shape, so pooled plots cannot separate pairs; runs from one start can (test I6) |
| [Observe Only Gradients](https://arxiv.org/abs/2606.06179) | network error is mostly harmless; a critic measures the part that matters (test I7) |
| [Gauge Freedom](https://arxiv.org/abs/2402.03845) | the same decomposition; a gradient-form correction would allow accept-or-reject samplers as in Reduce, Reuse, Recycle |
| [Liu and Zuazua](https://arxiv.org/abs/2605.12231) | where exactly mixed experts send samples (tests I2, I3) |
| [Intrinsic dimension](https://arxiv.org/abs/2212.12611) | at a hybrid it measures distance off the data, not dimension; weak for us |
| [Score-based Riemannian metric](https://arxiv.org/abs/2505.11128) | reduces to Euclidean distance plus change in log-density; weak for us |
| [Interpretable directions](https://arxiv.org/abs/2303.11073) | masked Jacobian probes of the correction's colour-owning features |
| [Factorize and compose](https://arxiv.org/abs/2408.13256) | isolated factors do not compose (25 percent), a few joint examples fix it (94 percent); supports Paper 1's small joint-data budget |
| [Spatial guidance](https://arxiv.org/abs/2404.05384) | per-region guidance maps (inside test I1); its "best on all settings" claim is contradicted by its own tables |
| [Zero-shot classifier](https://arxiv.org/abs/2303.16203) | log-probabilities from shared-noise denoising errors; the four-term version splits into ‖r‖², a noise term and a·b, so it partly repeats the old norm |

"Spacetime Geometry of Denoising in Diffusion Models" (cited by ChatGPT) was not found on arXiv.

## How this was read

The design session read the gradients paper, Gauge Freedom and Concept Algebra in full with their key figures, and checked
the odds-ratio identity and the three-term split of the four-condition likelihood score by hand. Four readers read the other
eleven in full with their figures. Their page citations and small numerical checks were not re-checked. Papers, rendered
pages, figures and check scripts are in `/datasets/mmolefe/poe_repair_min/paper1/paper1-friday-options/residual-reading/`.
