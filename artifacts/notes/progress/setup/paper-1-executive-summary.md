# Paper 1 in brief: learning the interaction between two separately trained diffusion models

A self-contained summary for a deep-dive discussion with another assistant. It states the setting,
the mathematics, what has been measured, what failed, the open problems with the reasoning behind
each, and the questions we want worked through. Numbers are from the project's own reads up to
3 December 2026. "Blind" means counted by independent reviewer agents on shuffled, unlabelled
pictures (second reviewers agree on 95 to 98.5 percent of calls, depending on the round); "automatic" means a colour-blob counter
that misreads about one picture in seven and flatters some methods, so only blind numbers are claims.

## The idea in one paragraph

Two image generators are trained apart: one has only ever seen red objects, the other only blue.
Neither has seen a red and a blue object together. We want pictures with both, including where they
touch. Adding the two models' outputs (a product of experts) is the standard way to combine them, and
it fails exactly where the objects meet: both models claim the same pixels and the result melts into
a purple-black blend. Our method keeps both experts frozen and learns a small correction network from
a modest set of joint pictures. The correction adds what the sum is missing. The claim we want to
make: **given two pretrained experts, a small learned correction trained on few joint examples
matches or beats a joint model trained on the same joint data.** The real-world case: a hospital
holds one model trained on films with disease A and another trained on disease B, and too few films
showing both to train a joint model. If the correction learns the interaction from a few joint films,
the two models can be used together. We think of the experts plus the correction as a **sample
amplifier**: a few joint examples, combined with what the experts already know, produce many good
joint samples. That framing is our hypothesis; the minimum-joint-set experiment below is what tests it.

## The setting

- **Experts.** Three frozen EDM2 diffusion models at 64 by 64 pixels (edm2-img64-xs, 124 million
  weights each): red objects, blue objects, and an empty scene. Red and blue are told how many
  objects to draw (1, 2 or 3). Each was trained on 15,000 lone renders (5,000 per count), 2 million
  images seen; the empty model on 5,000 empty renders.
- **Composition.** At every denoising step the plain sum is `D_sum = D_red + D_blue - D_empty`
  (D is a model's guess of the clean picture). Method A adds a learned correction `delta`, applied
  twice per step.
- **The correction.** A convolutional network (width 192, about 9.9 million weights) that reads the
  noisy picture, the three experts' guesses, the noise level and the asked count, and outputs a
  correction picture. Trained with the standard EDM2 denoising loss on joint scenes, never sampled
  during training.
- **Joint data.** 7,274 rendered scenes where a red and a blue object touch, equal counts.
- **Test set.** 626 touching cases never used in training (134 with one of each, 236 with two,
  256 with three); a separate set of 384 tuning cases for screening.
- **Rival.** A joint model of the same size trained from scratch on the same 7,274 scenes.

## The mathematics, briefly

Write `p_r`, `p_b`, `p_e` for the experts' clean distributions and `p_sigma` for a distribution
noised to level sigma. The product we would like to sample is

```
p_prod(x)  proportional to  p_r(x) * p_b(x) / p_e(x)
```

The plain sum adds the noised experts' scores, `grad log p_r,sigma + grad log p_b,sigma - grad log p_e,sigma`.
For sigma above zero this is in general **not** the score of the noised product,
`grad log (p_prod)_sigma`, because noising and multiplying do not commute (Du et al., Reduce Reuse
Recycle). The correction is trained toward the joint data's denoiser, so its target splits into two
parts:

```
delta*  =  D_joint - D_sum
        =  (D_prod - D_sum)      +   (D_joint - D_prod)
            sampling gap              interaction
```

- **Sampling gap:** what the sum gets wrong about the experts' own product. It comes only from what
  the experts share.
- **Interaction:** what real joint pictures have that the product never has: who sits in front,
  contact without blending, shadows cast across, shared lighting, and the counts that touching can
  break (merging, hiding).

**An exact result.** On a 16 by 16 toy of coloured squares, with experts written as Gaussian mixtures
over their training pictures, every term above is computable in closed form. The sampling gap is
zero to rounding (at most 8e-13) at all 32 noise levels, inside and outside the overlap, so the whole
correction is interaction. The reason is analytic: red lives only in the red channel and blue only in
the blue channel on a black canvas, so the experts factorise by coordinates and the sum of noised
denoisers equals the noised product's denoiser. This matches Bradley et al. (projective composition):
composition by sums is exact when the parts are independent and disjoint. On CLEVR the objects share
colour channels, the grey floor, the light and shadows, so a sampling gap can exist there; its size
is not yet known.

## What has been measured (626 touching test cases)

| Version | Counts right | Red meets blue | All three right | Compute (Method A = 1) | How read |
|---|---|---|---|---|---|
| Plain sum, and every training-free method tried | 0 | 0 | 0 | 1 | automatic |
| Method A (the correction, twice per step) | 354 | 572 (automatic) | | 1 | blind |
| Joint model on the same data | 311 | 522 | | about 0.2 (66.5 network calls per picture) | automatic |
| Joint model + our layout repair | 407 | 511 | 340 | about 0.2 | blind |
| Correction + object-centre head + layout repair ("best version") | **442** | 562 | 407 | 1.06 | blind |
| Method A, best of 4 tries | 474 | 578 | 433 | 4 | blind |
| **Best version, best of 4 tries** | **514** | 569 | **472** | 4.2 | blind |

- **The best version beats the joint model given the same repair on contact** (562 against 511,
  p 0.000002, one-sided exact McNemar), and the contact lead holds for every correction variant and
  every training seed. **The counts lead is not robust:** 442 against 407 (p 0.009) depends on the
  object-centre head, which learns from renderer object masks the joint model never saw (Method A
  with repair against the joint model with repair is 405 against 407 blind), and on the first of
  three training seeds (433, 430 and 384 automatic with repair, mean 416, against the joint model's
  421 automatic).
- **Compute is not matched.** The joint model is one network per step: 66.5 network calls per
  picture against the best version's 332.6 (0.169 against 0.766 seconds per picture on the same
  RTX 3090), so at the best version's single-try cost the joint model could take best of 4 or 5.
- **At equal compute our method leads:** best version with 4 tries 514 against Method A with 4 tries
  474 (p 0.0017). But Method A with 4 tries beats the best version with 1 try (474 against 442,
  p 0.014), so compute must be reported beside every count.
- **Purple blending is essentially gone:** 1 picture of 626 in the best version.
- **Reading each expert separately matters:** the same network without the experts' outputs gets
  161 against 266 all-right; one that sees only the experts' sum gets 230, with contact 529 against
  572 (automatic).
- **The contact rule transfers, counting does not:** trained only on one red and one blue object,
  contact on count pairs never trained is 0.946 of full training; counts right 0 of 256 at three
  and three.
- **More joint data raises counts up to 3,000 scenes, then only contact:** at 1,500, 3,000 and 7,274
  joint scenes, counts right 213, 301, 299 and contact 510, 534, 572 (automatic, one training each).
  Two 1,500-scene runs land 16 counts apart and training seeds up to 49 apart, so the flat part and
  the late contact rise both sit inside the run-to-run spread.
- **The experts are not the count bottleneck:** read with an accurate learned counter, the experts
  alone draw both counts right on 569 of 626 (the colour-blob counter's 411 was mostly an undercount
  at 2 and 3 objects), while the composition gets 394; making the experts count right alone (574 of
  626 by the blob read) moves composed counts only from 336 to 349. The count loss happens in the
  composition.
- **Training luck is large:** the best version trained with three seeds reads 433, 430 and 384 counts
  right with repair (automatic); 442 blind is the first seed. The other two have not been counted
  blind yet, so the honest headline is a mean over seeds still to be measured.
- **Where the best version still fails (blind calls):** of 184 count misses, 101 have too many
  objects, 68 too few, 15 the right total split wrongly; 114 of the 184 are at three and three;
  64 of 626 draw red and blue apart instead of touching.

## What has not worked

| Lever | Tried | Result |
|---|---|---|
| Network size | width 192 to 384 | no better |
| Whole-picture view | self-attention, a 4-layer transformer branch, red-to-blue cross-attention, object slots | only object slots passed a screen (+22 against Method A); none beat the best version (slots with the centre head +11, slots with repair +15, against a +20 bar) |
| Extra losses | object-presence penalty, a count loss on the predicted picture, mask and depth-order heads, boundary weighting | none moved counts; boundary weighting raised contact (+14) |
| Sampling tricks | classifier and discriminator guidance, Langevin steps (on the plain and the corrected sum: -41 and -62 counts, they reshuffle the layout), count guidance, a centre-steering dial | null or worse |
| Preference training | DPO on count-right against count-wrong | +22 blind (376 against 354), small |
| More tries | best of 8 against best of 4 | +15 (584 against 569 automatic), gains stop past 4 |
| Count adapters on the experts | rank-16 LoRA, 5,000 updates | experts alone 411 to 527 both right, but only +13 to +18 inside the composition |

What did work: an explicit object-level signal (the object-centre head, +47 blind) and explicit
object-level steps while sampling (layout repair, +51 blind; best of 4, +72 blind).

## The open problems, and why each matters

### 1. Counting

Count errors can come from four places, and today they are mixed together:

1. **The experts' own errors.** Alone, both experts draw their own count right on only 411 of 626.
   No correction can recover objects an expert does not draw.
2. **The sampling gap.** If adding the experts' guesses mis-places mass, objects can merge or split.
3. **The interaction.** Touching objects can merge or hide one another.
4. **The ceiling of learning from joint data.** A joint model trained on the same scenes counts right
   on only 311 (407 with repair): counting is hard for diffusion models generally, and the
   literature says scale alone does not fix it (Demystifying Numerosity, 2510.11117).

**Our plan is to remove these one at a time** with the best counting methods already read, so the
correction is left with only the interaction: make each expert count right alone (count adapters plus
a Make-It-Count-style repair, 2406.10210), give the joint model the same help, then compose. Counts
lost between "experts alone" and "composed" then belong to the correction or the sampling gap.

### 2. The sampling gap

The toy proves the gap is zero when experts own disjoint parts of the picture. On CLEVR it is
unmeasured. The data-free way to close it is **Feynman-Kac weighting** (Feynman-Kac correctors,
2503.02819): run several copies (particles) of each picture, weight each copy at every step by how
well it fits the true product, copy the heavy ones and drop the light ones. If touching pairs still
melt after that, the sampling gap was not the cause and the problem is all interaction. A second
version adds a weight toward the joint pictures themselves (a classifier that tells joint pictures
from composed ones, as an accept-reject signal, twisted sequential Monte Carlo). Methods like CO3
need a model that already understands the joint request; in our setting no such model exists, and
**the learned correction is our stand-in for that joint signal**, learned once from a few joint
pictures.

### 3. Confounds besides counting

| Confound | Status |
|---|---|
| The experts' own count errors | being removed (above) |
| The empty-scene model's errors, added at every step | never measured; a check is running |
| Training luck between seeds | blind count of seeds 1 and 2 owed |
| The automatic counter | handled: claims use blind counts |
| Extra compute from tries | handled: equal-compute comparisons |
| A lenient occlusion check (reviewers marked "correct" when unsure) | open: a stricter question is needed |
| Test scenes resemble training scenes | partly: the transfer test covers unseen count pairs, not new layouts |

### 4. The minimum joint set (the novelty)

The claim that matters most for real use is **how few joint pictures the correction needs, against a
joint model trained on the same few.** Planned and not started: 50, 100, 200, 500 and 1,000 touching
scenes, the correction and a joint model trained at each size, contact and counts read separately.
What we already know: at 1,500 scenes contact is 510 of 626 and at 7,274 it is 572; the low end is
unmeasured. A related finding from the same project, on a toy of shapes with captions: when about 9
percent of each single caption's training pictures also show the other shape, the product starts
drawing both shapes separately, and with a Langevin corrector every model at 9 percent or more draws
300 of 300 correctly, while at 0 and 2.4 percent it stays at 0. So a small share of joint examples
can unlock a product. On MNIST digits the same idea gave a null. The correction route and the caption
route are two ways of feeding a few joint examples to a product; whether either scales to real data
is open.

## Running now (written bars, predictions before results)

- **Bigger experts** (edm2-img64-s, otherwise identical): bar, alone both right on at least 470 of
  626 (today 411); prediction 440 to 500. If they pass, the combined recipe runs on them.
- **The combined recipe** (centre head, boundary weighting, twice as long with weight averaging,
  repair, best of 4) on the current experts at 1,500, 3,000 and 7,274 scenes, three seeds, with
  ablations removing one part at a time.
- **Count-right experts and the decomposition read** (above).
- **A correction that starts as a copy of the expert's own network** (ControlNet-style, 124 million
  weights, zero-initialised so it begins by changing nothing): tests whether pretrained object
  features help where size alone did not; prediction +0 to +20 counts.
- **Count adapters retrained** with three fixes: three times longer, training pictures checked by a
  learned counter that is 99.9 percent accurate on clean pictures (the old one is about 85 percent),
  and active only at high noise where counts are decided; bar, experts alone both right at least 560.
- **Feynman-Kac weighting** on the plain and the corrected sum, the classifier weight, and the
  empty-model check.

## Questions for the deep dive

1. **The split.** Is `delta* = (D_prod - D_sum) + (D_joint - D_prod)` the right decomposition? Under
   what conditions on the experts (overlapping support, shared coordinates, a shared background) is
   the sampling gap provably small, and can its size be bounded from the experts alone?
2. **Closing the gap.** Can Feynman-Kac weighting or another corrector sample the noised product
   exactly in practice at 64 by 64 with 8 to 16 particles? Is there a cheaper deterministic fix?
3. **Network regimes.** The interaction is local (contact, occlusion, shading) and partly global
   (counts, layout, light). Which architecture fits that split: a local convolutional correction plus
   a small global module, slots, a copy of the expert's own network? Which inductive biases (locality,
   equivariance to translation, object-centric slots, depth order) should help, and why did every
   generic global view fail here?
4. **Size and pretraining.** Should the correction be small and trained from scratch, or a
   zero-initialised copy of an expert? What does the literature on ControlNet-style adapters say about
   sample efficiency?
5. **Counting.** If both experts counted perfectly, would the composition count perfectly, or can the
   interaction itself create count errors (merging, hiding)? Is counting part of the interaction, or a
   separate global property that needs an explicit object-level step?
6. **Confounds.** What other confounds should be isolated before the paper's claims can be trusted?
7. **The minimum joint set.** What would make a correction learn from 50 to 500 joint examples: strong
   priors from the experts, augmentation that keeps lighting consistent, a local architecture that
   sees many contact patches per picture, meta-learning across pairs, or a correction defined only at
   the overlap? What would a convincing comparison against a joint model at equal data look like?
8. **Real-world transfer.** For two medical image models trained on separate diseases, which parts of
   the interaction are the analogue of contact and occlusion (overlapping findings, one finding hiding
   another), and what would the minimum joint set look like there?

## Related work

| Paper | arXiv id | What it does | Relation |
|---|---|---|---|
| Composable Diffusion (Liu et al.) | 2206.01714 | sums diffusion scores for AND on CLEVR | the plain-sum baseline |
| Reduce, Reuse, Recycle (Du et al.) | 2302.11552 | shows score sums are not the noised product's score; MCMC correctors | defines the sampling gap |
| Mechanisms of Projective Composition (Bradley et al.) | 2502.04549 | composition is exact for independent, disjoint factors; CLEVR up to 9 objects | explains the toy's zero gap; disjointness breaks at contact |
| Feynman-Kac Correctors | 2503.02819 | particle weighting for products | running as the sampling-gap test |
| SuperDiff | 2412.17762 | training-free weights for AND and OR | run: 0 of 626 contact |
| DCFM (Morshed and Boddeti) | 2606.10153 | composes attributes from separate data silos; retrains experts; pushes the interaction to zero | a neighbour, not the same problem: no joint examples, attributes of one object |
| CO3 | 2509.25940 | corrects a product toward the model's own joint prompt | needs a joint model, which our setting lacks |
| Catastrophic Compositional Generation | 2606.23920 | no inference-time fix repairs a target outside the experts' data | why a trained correction is needed |
| How Diffusion Models Learn to Factorize and Compose | 2408.13256 | a few compositional examples suffice; the need grows linearly | motivates the minimum joint set |
| Make It Count | 2406.10210 | detects a missing instance mid-sampling and adds it | our layout repair is the same idea |
| Demystifying Numerosity | 2510.11117 | scaling and LoRA do not fix counting | why counts need object-level steps |
| ControlNet (Zhang et al.) | 2302.05543 | a zero-initialised trainable copy of the base network | the copy correction being tested |
| Local Mechanisms of Compositional Generalization | 2509.16447 | count-generalising models on CLEVR have local scores | supports a local correction |

No paper found trains an additive correction on a product of frozen, separately trained experts from
a small joint set with a network that reads the experts' outputs.
