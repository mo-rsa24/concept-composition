# Paper 1: what to try from Friday to push the results further

The owner's list for Friday 11 December 2026, when Paper 1's sessions resume. Every option the design session found on
8 December is here, ordered by group, cheapest first inside each group. Nothing on this page is registered: each option
gets its question, comparison, bars and prediction written in [the design file](review-experiment-designs.md) before any
of its pictures exist, as every Paper 1 experiment does.

The owner's aims for this round, in their words: more successes, less joint data, an explanation for the lost shine and
specular highlights, better Coloured MNIST, and dropping expensive parts of the method (the layout, three of the four
tries).

## Words this uses

- **A try:** one full run of the sampler from one starting noise. The best recipe draws four tries per case.
- **The pick:** keeps the first try the learned counter accepts (counts right and red touching blue), else the first try
  with counts right.
- **The pixel rule:** the automatic contact read the pick uses: some red pixel within 1 pixel of some blue pixel.
- **A screen:** a quick comparison on the 384 tuning cases before anything is run on the 626 evaluation cases.
- **The best recipe:** D15 (counts right 614, contact 621 of 626 by blind reviewers), with the layout drawn by a rule, a
  repair at step 14, removal of extra objects at step 18, guidance from weaker copies of the experts on steps 23 to 31,
  and four tries.
- **Network calls per try:** how many times any network runs to draw one try. Ours: 424 (358 for the three experts and the
  correction, 66 for the guidance copies). The joint model: 132.

## Table of contents

- [What the 8 December reading found](#what-the-8-december-reading-found)
- [A: reads that draw no new pictures](#a-reads-that-draw-no-new-pictures)
- [B: more successes per try](#b-more-successes-per-try)
- [C: other samplers](#c-other-samplers)
- [D: a cheaper method](#d-a-cheaper-method)
- [E: less joint data](#e-less-joint-data)
- [F: the lost shine](#f-the-lost-shine)
- [G: Coloured MNIST](#g-coloured-mnist)
- [H: kept for Papers 2 and 3](#h-kept-for-papers-2-and-3)
- [I: reading the residual](#i-reading-the-residual)
- [J: what the 9 December reads say about when a correction helps](#j-what-the-9-december-reads-say-about-when-a-correction-helps)
- [Suggested order for Friday](#suggested-order-for-friday)
- [Where everything is](#where-everything-is)

## What the 8 December reading found

Ten papers were read in full against a 47-page ChatGPT discussion of them. Five readers took two papers each; their
claims checks are summarised below. **On Friday the design session reads LOGSI, the temperature paper and GAF itself**,
because the readers' page citations were not spot-checked.

| Paper | What it does for us |
|---|---|
| Logical Guidance of Stochastic Interpolants (LOGSI, 2610.38648) | On our kind of sampler its "drift interaction" is zero and its method is a sampler step followed by Langevin settling steps, which D8 and D48 already test. Its four-case algebra gives an exact meaning for our correction (option E1). Its settling step is 3 to 8 times larger than D48's |
| Temperature sampling (2607.10853) | On our sampler, tempering every step is exactly scaling the starting noise by one number (option B6). Tempering only steps 0 to 10 does nothing |
| Function Projection (2605.06272) | Needs examples of the new target, so cannot be zero-shot; smallest test 30 examples; its one flexible variant copies its examples (option E3) |
| TAG (2510.04533) | At our highest noise it only scales the guess (a contrast push); a version centred on the empty-scene guess is an early guidance weight (option B7) |
| Posterior-mean cap (2609.24287) | Limits the clean-image guess from growing brighter; our pictures fail the other way (option A5 checks whether it would ever act) |
| C2FG (2603.08155) | Its rising guidance ramp matches a schedule that already failed our screens; its EDM2 gain is within noise. Not pursued |
| DivIn (2606.02453) | Its signal is flat at our starting noise and pushes toward weaker objects. Its offshoot, stopping failing tries early, saves nothing here (see A1) |
| Generative Anchored Fields (GAF, 2511.22693) | Its refinement loop needs only our denoiser and uses 8 to 16 network evaluations per try instead of 63 (option C3) |
| Linear-DPO (2605.21123) | Made its own model worse on low-quality preference pairs; small gains. Paper 2 only (option H1) |
| Where generative difficulty resides (2608.00626) | No direct support for changing what the correction predicts; its DINOv2 model fuses two animals into one body, our chimera failure |

**What our own tries showed** (all 2,504 tries of the best recipe, read by the counter and the pixel rule, not by blind
reviewers; [the sheet](/datasets/mmolefe/poe_repair_min/paper1/paper1-friday-options/figures/near-misses-and-removals.png),
[the single-try chart](/datasets/mmolefe/poe_repair_min/paper1/paper1-friday-options/figures/single-try-against-tries.png)):

| Finding | Number |
|---|---|
| A single try passes 61 percent of the time | 1,525 of 2,504; four tries lift cases with counts and contact both right from 382 to 613 of 626 |
| Tries pass or fail independently | cases with 0 to 4 passing tries: 13, 96, 211, 217, 89, against 14.6, 91.1, 213.0, 221.2, 86.1 if every try had the same 61 percent chance |
| Contact is what a single try loses most | 840 tries miss contact, 312 miss counts; with one object of each colour counts are right in 534 of 536 tries, contact in 382 |
| Most missed contacts are near misses | 486 of the 840 leave a red-to-blue gap of 3 pixels or less; several look touching to the eye |
| The layout's planned gap does not matter, drawn size does | contact 0.69, 0.74, 0.71 across the planned-spacing bands (one object of each colour); 0.36 when the drawn objects fall 2 to 3 pixels short of the spacing, about 0.76 when they cover it |
| The step-18 removal breaks contact | in 192 of 723 removal tries the edit itself destroyed a contact the preview had; in 117 of them an object touching nothing could have been removed instead |
| Crowded layouts cause count errors | with two or three of each colour, counts right in 0.78 of tries when two centres sit under 5 pixels apart, 0.97 beyond 14 pixels; the rule allows 3.7 pixels, less than one object's radius (about 4.3) |
| Stopping at the first accepted try gives the same pictures for less | 1,009 tries instead of 2,504 (1.6 per case), about 680 network calls per picture instead of about 1,700; the joint model stops at about 1.5 tries too, so the ratio between the two stays about 3.4 |

**What D8 already showed about samplers** (384 tuning cases, finished 5 December, listed in STATE as not yet judged):
fresh noise in the late steps and restarts did not lower KID (0.96 to 1.08 of the reference) and fresh noise lost counts.
Two Langevin corrector steps per noise level on steps 0 to 15, in place of the second application of the correction,
lowered KID×1000 from 647 to 401 and brought object brightness to the real renders' level (red 0.443 against real 0.435),
but lost contact (313 against 346 of 384 by the pixel rule).

## A: reads that draw no new pictures

| # | Option | Why | Cost |
|---|---|---|---|
| A1 | **Stop at the first accepted try.** Write it into the method and the compute comparison | same pictures, 60 percent fewer calls (above) | none |
| A2 | **Read D8 against its registered bar.** Arm 6 passed its quality bar; decide what that means for the shine (F) | it is the only measured lever on the lost shine so far | none |
| A3 | **Check the pixel rule against reviewers.** One blind round on about 120 near-miss tries (gaps of 1, 2, 3 and 4 pixels) | if reviewers call 2 to 3 pixel gaps touching, the pick throws away good tries and loosening it raises successes with no sampler change; if not, near misses are a real target (B4) | one reviewer round |
| A4 | **A cost and value table for every part of the recipe** from runs already made: what each of the layout, the second correction application, the step-14 repair, the step-18 removal, the guidance copies and the extra tries costs in calls and buys in counts and contact | shows what to drop first (D) | none, if earlier ablations cover each part; otherwise noted as a gap |
| A5 | **Log, on one small run, the size of each term per step**: the correction, the second application, the guidance term, and how often a posterior-mean cap would act | turns our hand-made step windows into a measured profile; drops the cap if it would never act | under 1 GPU-hour |

## B: more successes per try

All are screened on the 384 tuning cases, first try only, against the best recipe, then the winners together. Anything
that changes the shared layout or pick is applied to the joint rival too in any comparison with it.

| # | Option | Why | Cost |
|---|---|---|---|
| B1 | **The removal spares objects that touch the other colour** when another object of the same colour can go | 117 tries lost contact to the removal with an alternative available; about +3 points per try (an estimate from the logs, not a measurement) | a rule change in the step-18 planner, no extra calls |
| B2 | **Wider spacing between the layout's other centres**, about one object's diameter instead of 3.7 pixels | count errors and removals fall steeply with spacing; about +5 to 8 points per try with two or three of each colour (estimate). Uses no joint data. Cost to report: fewer overlapping objects in the layouts | a constant in the layout rule |
| B3 | **Plan the touching pair slightly closer**, 0.85 to 0.95 of the summed median radii instead of 1.0 to 1.15 | drawn objects come out smaller than the median often enough to open a gap; about +3 to 5 points of contact (estimate) | a constant in the layout rule |
| B4 | **Close near-miss gaps on purpose.** At the step-18 preview, if the touching pair is 1 to 4 pixels apart, shift one object toward the other in the clean guess and keep the noise, as the existing repair edits do; optionally a few settling steps after (C4) | 486 of 840 contact misses are near misses; the largest possible gain on this list | about a day of code, then a 2 GPU-hour screen. Decide after A3 |
| B5 | **Settling steps after the repair and removal edits only** (LOGSI's step, not at every step) | the edits leave grey holes and broken seams (bottom rows of the sheet); D8's corrector improved the look | a few extra evaluations at two steps |
| B6 | **Scale the starting noise** by 0.95, 1.0, 1.05, 1.10 (the temperature paper's method on our sampler) | tries are independent, so a better single draw pays directly; below 1 sharpens, above 1 diversifies | one number; a short screen |
| B7 | **TAG centred on the empty-scene guess**, on steps 9 to 18, at 1.05 to 1.3 | no extra calls; low expectation, more likely to move appearance than contact | a short screen |

## C: other samplers

The owner asked whether samplers other than Heun would make a difference. What is known and what is open:

| # | Sampler | What we know | What it could change |
|---|---|---|---|
| C1 | **Fresh noise late in the run (EDM's stochastic sampler) and restarts** | tested in D8: no quality gain, counts lost | not pursued |
| C2 | **Langevin corrector steps in place of the second application** | D8 arm 6: KID 647 to 401, brightness matched real, contact 346 to 313 of 384 | combined with B1 to B4, it may keep the look and win back contact. The most promising sampler change for the shine |
| C3 | **GAF's refinement loop** (keep one estimate of the clean picture, re-noise it with the same starting noise each step) at 8 and 16 steps | untested; on ImageNet 8 such steps scored FID about 16 against about 8 for Heun at 20 steps | per-try cost from 63 evaluations to 8 to 16 |
| C4 | **A multistep solver that reuses past evaluations** (DPM-Solver++ 2M or UniPC, one evaluation per step) at 16 to 24 steps | untested here; EXP-B-06 (step counts) is registered and not run | per-try cost from 63 evaluations to about 16 to 24. The repairs at steps 14 and 18 must move to their noise levels (3.83 and 1.17), not their step numbers |
| C5 | **The Langevin corrector on Coloured MNIST** (D48, read 9 December, against the correction) | with 20 corrector steps the correction falls on unseen pairs (0.596 to 0.473) while the plain sum rises (0.380 to 0.637, and 0.805 to 0.988 on seen pairs, the joint model's level); see group J | the plain product is closer to right than its deterministic samples show; the correction's field is the worse one |

A faster solver cuts our cost and the joint model's in the same proportion, so it does not narrow the ratio between the
two. The ratio comes from how many networks run per evaluation (up to 8 for us, 2 for the joint model); options D2 and D3
are the ones that change it.

## D: a cheaper method

| # | Option | Why | Cost |
|---|---|---|---|
| D1 | **One or two tries instead of four**, once B1 to B4 lift a single try | if a single try reaches about 70 percent, about 1.4 tries per case and about 5 cases failing all four instead of 13 (estimate) | the screen of B plus one run at 1, 2 and 4 tries |
| D2 | **Drop the guidance copies** (66 of 424 calls per try) if A4 shows they buy little | cuts per-try calls about 16 percent | one screen |
| D3 | **Drop the second correction application** where C2's corrector replaces it | the second application is a full extra correction call on steps 0 to 15 | inside C2 |
| D4 | **No layout.** Re-measure the layout's value (D13 measured it before the B fixes) on the improved recipe | the layout is the method's largest assumption; the rule draws it from single-colour scenes only, so it is cheap to compute but a reviewer will ask what the method does without it | one screen, no layout against layout |

## E: less joint data

| # | Option | Why | Cost |
|---|---|---|---|
| E1 | **A correction written as a classifier over the four kinds of scene** (both colours, red only, blue only, empty). The exact identity: the ideal correction is σ² times the gradient of the log odds ratio P(both)·P(empty) / (P(red only)·P(blue only)), each judged from the noisy picture | the classifier form can learn from all the single-colour scenes as three of its four classes, not only from the joint scenes; it is a gradient by construction | a new training; first a cheap check: does the current correction point the same way as the classifier's gradient, per noise level |
| E2 | **Fine-tune the correction toward contact on single tries**: plain fine-tuning on counter-accepted tries, against a preference version (Linear-DPO) on pairs that branch late from the same starting noise | a single try passes 61 percent of the time, so there is room; plain fine-tuning is the strong baseline | small trainings |
| E3 | **Few-shot fit for the held-out 3 red with 3 blue** (Function Projection's idea): per-noise-level weights on the correction and the two expert differences, fitted on 10 to 50 scenes of that combination, reported apart from the zero-shot result | asks how few examples of a new combination close the gap; never mixed with D31's zero-shot claim | minutes, after D31 reads |
| E4 | **Inclusive expert fine-tuning** (D49, deferred to Friday) | the experts' count label acts on the whole scene (D42) | already designed |

## F: the lost shine

| # | Option | Why | Cost |
|---|---|---|---|
| F1 | **Find the step where the metal look is lost.** What is already measured on existing pictures (share of colour regions whose inner brightness spans more than 0.3, a metal-like look; [the chart](/datasets/mmolefe/poe_repair_min/paper1/paper1-friday-options/residual-reading/figures/metal-like-objects-by-recipe.png), scripts `shine*.py` beside it): real renders 8.9, 10.3, 12.5 percent for one, two, three of each colour; each expert alone 10.3 (red) and 11.6 (blue) against its training renders' 13.6 and 11.9; the best recipe 3.6, 2.6, 1.6; the older recipe P1-cz 7.3, 6.7, 5.1; adding late guidance and switching the late second application off each lower it; D8's corrector raises it to 10.2, 7.5, 5.9; the joint model overshoots (20.3, 17.8, 18.6). Near-white glints are rare in all real sets (1.8 percent of real pictures) and are not the measure. Still to find: which sampler step (plain sum, first correction application, repair, removal, late guidance) removes the metal look, from per-step clean-picture guesses on matched seeds | the experts keep it, so it is lost in composition or in the recipe's late steps | under 1 GPU-hour |
| F2 | **The interpretation to test**: a metal object's look is set by reflections of its neighbours and the scene, pixels where the two experts' contributions do not simply add, so the correction has to draw them, and a regression fitted on little joint data averages them toward matte. The redraw probe (I10) finds each matte object plausible to the joint model, so the loss is in how often metal is drawn, not in implausible objects | the odds-ratio identity predicts the correction is largest where pixels do not add | inside F1 |
| F3 | **C2's corrector** as the measured lever: it already brought brightness to the real level | D8 arm 6 | inside C2 |

## G: Coloured MNIST

| # | Option | Why | Cost |
|---|---|---|---|
| G1 | **D48 is read** (9 December): against the correction on its bars (−0.123, interval −0.154 to −0.091; FID 9.28 above the 8.27 bar). The follow-ups are J2 and J3 | | none |
| G2 | **Ask why the correction scores below the plain sum on seen pairs** (both right 0.743 against 0.808) | a correction that hurts where it was trained is fitting badly, not only failing to extrapolate; check training length, its size per noise level, and the seen-pair errors by digit | reads of existing runs |
| G3 | **The classifier-form correction (E1) on Coloured MNIST**, where training is cheap | it can learn from the single-attribute data; the identity also explains why unseen pairs fail: their "both" term has no data behind it | a small training |
| G4 | **Write down the identity's prediction for D31 before D31 reads**: the held-out combination's "both" term has no data, so the correction should struggle unless touching transfers from smaller counts | a prediction made before the result | a few lines |

## H: kept for Papers 2 and 3

| # | Option |
|---|---|
| H1 | Linear-DPO for the identity dial: first score the old adapter's preference margins on training and held-out pairs, which needs no training, to see whether the old failure was memorisation |
| H2 | The posterior-mean cap on stacked SDXL dials at high strength, with the norm anchored on the base model's guess |
| H3 | Function Projection with LoRA outputs as the basis and weights fitted by least squares from 30 to 128 examples |
| H4 | For medical images: the odds-ratio form of co-occurring pathologies, with a healthy scan as the empty case |

## I: reading the residual

Measurements that show what the correction does and why the plain sum fails, from
[the residual reading](reading-the-residual.md). They serve a Paper 1 section on why composition fails and what the
correction does; I1 also decides whether a measure can predict which SDXL pairs fail, which could become its own paper.

| # | Test | Why | Cost |
|---|---|---|---|
| I1 | **On the old SDXL cache, at steps 0 to 10: how much the two concepts push the same pixels** (a·b and per-pixel overlap of the two pushes), against the pairs' compose-or-fail labels; also how often the two animals appear together in training captions | the one untested piece of the likelihood score; caption co-occurrence is the rival explanation from the factorize paper | no GPU; the four raw predictions per step are in `poe_repair/experiments/interaction_term/cache.py`'s cache |
| I2 | **Switch the correction off below noise 0.5, 0.2 or 0.05** on CLEVR touching cases | Liu and Zuazua predict a correction that stops early can only change which end point is picked; could change the recipe | under 1 GPU-hour |
| I3 | **Distance from each plain-sum picture to red + blue − empty of its nearest training scenes** | tests where plain-sum samples end up, and whether the failures are the cases where objects interact | CPU, minutes |
| I4 | **Where the plain sum and the corrected sum settle at each noise level**: from noised starts, repeat x ← x + 0.5 (D − x) about 100 times, read the result with the counter, report the share that settles on two objects | shows at which noise level the two-object outcome exists and how much the correction widens it | GPU, minutes |
| I5 | **How much of the correction a Gaussian or linear model explains, per noise level**, with the mean "both minus singles" image | separates the simple statistical part from the part where the pick between outcomes can live | no training, about 16,000 forward passes |
| I6 | **The joint model, the plain sum and the corrected sum run from the same starting noise**: the noise level where they part, per seed, against whether the seed fails | locates the middle window on our models without pooled plots | small run |
| I7 | **The gradients paper's critic on the plain sum and on the corrected sum against joint scenes**: the part of each error that changes the distribution, at 800, 1,300 and 6,546 joint scenes | a data-size comparison that needs neither the counter nor reviewers | small training |
| I8 | **Comparative strips**: the clean-picture guess at about 12 steps for the joint model, the plain sum and the corrected sum from one starting noise, with a row of per-pixel residual maps under them (taken from I6's run). A one-model version from saved states is [here](/datasets/mmolefe/poe_repair_min/paper1/paper1-friday-options/residual-reading/figures/clean-guess-strips-p1cz-count1.png): the arrangement appears between step 9 (noise 13) and step 13 (noise 5) | the paper figure that shows where composition goes wrong | inside I6 |
| I9 | **Plots with fixed or meaningful axes**: every step's clean-picture guess projected into one PCA or UMAP map fitted on final pictures, one path per seed coloured by outcome; and per step, the counter's "two objects" probability against the red-to-blue gap in pixels | the 2D views that can show where passing and failing seeds split; pooled views of noisy states show only the noise schedule | CPU, after I6 |
| I10 | **Redraw maps (off-manifold probe)**: re-noise a finished picture to noise 0.3 or 1.0, redraw it with the joint model asked for the same counts (8 draws averaged), and map the per-pixel change. Already run on one picture per set and count ([the sheet](/datasets/mmolefe/poe_repair_min/paper1/paper1-friday-options/residual-reading/figures/off-manifold-redraw-maps.png), 21 s on CPU): mean change at noise 1.0 of 0.012, 0.028, 0.038 for the plain sum against 0.006, 0.009, 0.010 for the best recipe, 0.007, 0.008, 0.011 for the joint model and 0.007, 0.009, 0.010 for real renders. To do: all 626 pictures per set, and the maps' share inside 3 pixels of contact | a per-picture implausibility map that needs no counter; first evidence that our pictures are as plausible per picture as real ones | CPU, minutes |
| I11 | **Eigen-images of the denoiser's Jacobian in the middle window** (noise 13 to 3): for an exact denoiser the Jacobian is the posterior covariance over σ², so its top eigen-images show what the picture can still become; for the plain sum, eigenvalues outside 0 to 1 mark incoherence. Read Manor and Michaeli (2024) first | pictures of "fused or separate", "touching or not" while the sampler is deciding | seconds per state with Jacobian-vector products |

## J: what the 9 December reads say about when a correction helps

D44b, D44c, D46 and D48 all went against the correction (supervisor page, 9 December). Read from their own files:

| Read | What the files show |
|---|---|
| D46, CelebA with smiling men held out (`paper1-d46-read/d46-read.json`) | the correction's pictures fall into the two seen neighbours of the held-out cell: smiling women 35.0 percent and serious men 28.4 percent, against 9.8 and 15.7 percent for the plain sum; both right 0.189 against 0.692 for the plain sum and 0.814 for the joint model |
| D48, Coloured MNIST with 20 Langevin steps (`paper1-d48-read/d48-read.json`) | the plain sum on seen pairs rises from 0.805 to 0.988, the joint model's 0.988; on unseen pairs from 0.380 to 0.637. The correction reaches only 0.783 on seen pairs and falls to 0.473 on unseen ones. Every error is the digit; colour is right 0.98 to 1.00 everywhere |

The reading: the correction learns the dependence in its training data, exactly as the odds-ratio identity says it should
([the residual reading](reading-the-residual.md)). With a combination held out, that data says the combination never
happens, so the correction pushes away from it. Where the two attributes do not interact in the pixels (digit and stroke
colour, smile and gender), the plain product is close to right and fails mainly because the deterministic sampler does
not sample it; Langevin steps recover most of it. On CLEVR touching objects the two experts' pixels do interact, which is
where a correction is needed. So Paper 1's claim is about interaction in the pixels, not about unseen attribute
combinations.

| # | Test | Why | Cost |
|---|---|---|---|
| J1 | **The plain sum with Langevin steps on CLEVR touching cases**, and the correction with the same steps, same seeds, first try only, read by the counter and pixel contact | the control a reviewer will ask for after D48: if properly sampled products compose touching objects, the correction's value shrinks. The end-point theorem predicts they do not, because the product itself puts mass on red + blue − empty superpositions that are wrong where objects touch | about 2 GPU-hours |
| J2 | **The plain sum on Coloured MNIST with LOGSI's larger step and more steps** (K 20, 50; step 0.05σ² and 0.15σ²) | does unseen both-right keep rising toward 0.99 (too little sampling) or stop near 0.64 (the digit expert never saw that digit in that colour) | about 3 GPU-hours |
| J3 | **Why the correction is the worse field on seen MNIST pairs** (0.783 against 0.988 for the plain sum, both with Langevin): its size per noise level, and its errors by digit | a correction that hurts where it was trained is fitted badly, not only failing to extrapolate (G2 asks the same at K = 0) | reads of existing runs |
| J5 | **DCFM's silo setting (parked behind J2)**: the prep session's proposal to run our method in DCFM's Coloured MNIST setup (arXiv 2606.10153, section 6.1: 10 clients, 100 digit-colour pairs, half on no client, IID and Dirichlet 0.1 splits, FID on seen and unseen pairs; DCFM prints unseen FID 11.41 and 9.29). The arm worth running there is the plain sum with Langevin steps, which needs no joint data and so respects the silos by construction, against a reimplemented DCFM (no public code). The learned-correction arm, and where it trains, only if J2 or J3 show the correction helping on Coloured MNIST, which D44, D44b, D48 say it does not | a like-for-like comparison with DCFM, where our cheapest candidate is the one with no correction | not costed; ten client trainings plus a reimplementation, only after J2 |
| J4 | **Before D31 reads, write the prediction** from D46's pattern: with 3 red and 3 blue held out of all joint training, the correction may pull toward the seen counts (2 + 2, or wrong splits), while the layout still asks for six objects | D31 is the CLEVR version of D46's held-out cell | a few lines |

## Suggested order for Friday

1. **Morning, no GPU:** read D48, D44b, D44c, D46 and D8 against their bars (A2, G1). The design session reads LOGSI,
   the temperature paper and GAF in full itself. Write A1 and G4.
2. **Register and launch the cheap screens together:** B1, B2, B3 and their combination, B6, and C2 combined with the
   winners, on 384 cases, first try only. Register A3's reviewer round on near misses. Register A5 and F1 as one small
   logged run.
3. **Once A3 reads:** build B4 (close near misses) or loosen the pick.
4. **Cost:** C3 and C4 screens, then D1 to D4 on the improved recipe.
5. **Confirm** the winning recipe on the 626 evaluation cases with stop-at-first-accepted, a blind round, and the joint
   rival given the same shared changes.
6. **Training items** in parallel where GPUs are free: E1's cheap direction check, then E1 or E2, G3.
7. **J4 first thing Friday**, before D31's sheet is read; J1 with the step-2 screens, since it decides how Paper 1 frames
   its claim.
8. **Reading the residual:** I1 and I3 on day one (no GPU); I2 with the step-2 screens, since it can change the recipe;
   I4 to I7 after that, I5 and A5 sharing one logged run.

## Where everything is

| What | Where |
|---|---|
| The ten papers (PDF and text) and the ChatGPT discussion | `/datasets/mmolefe/poe_repair_min/paper1/paper1-friday-options/papers/` |
| The single-try analysis scripts and their data | `/datasets/mmolefe/poe_repair_min/paper1/paper1-friday-options/analysis/`; run from a scratch folder in this order: `join.py`, `layout_check.py`, `gaps.py`, then `removal.py`, `removal2.py`, `sizes.py`, `sheet.py` (CPU, `co3` python) |
| The three figures | `/datasets/mmolefe/poe_repair_min/paper1/paper1-friday-options/figures/` |
| The fourteen residual papers, their rendered figure pages, and the check scripts for group I | `/datasets/mmolefe/poe_repair_min/paper1/paper1-friday-options/residual-reading/` |
| D8's numbers | `/datasets/mmolefe/poe_repair_min/paper1/paper1-d8-samplers/screen/d8-screen.md` |
| The best recipe's tries and pick | `/datasets/mmolefe/poe_repair_min/paper1/paper1-d15-tries-626/`, `/datasets/mmolefe/poe_repair_min/paper1/paper1-d15-pick/` |
