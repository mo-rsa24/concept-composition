# Paper 1 and its neighbours: the consolidated Friday register

Everything waiting to run or be read from Friday 11 December 2026 00:00 UTC, in one place, as of 9 December about 14:00 UTC. It gathers three records that were separate: [the Friday options list](friday-options.md), the owner's choices and queued runs in [the supervisor log](../progress/setup/supervisor.md), and [Paper 2's record](../progress/setup/paper-2-record.md). Nothing on this page is registered: each item gets its question, bar and prediction written in [the design file](review-experiment-designs.md) before any picture exists.

## Words this uses

- **Joint scene:** a rendered picture with both a red and a blue object, the data the correction learns from.
- **The correction:** the small trained network added to the three frozen experts.
- **The clean-dials paper (Paper 2) and the stacked-dials paper (Paper 4):** the owner's 9 December order. Older files call the stacked-dials paper "Paper 2".
- **GPU hours:** as written in the source entry. A blank means no cost was written, not zero.

## Table of contents

- [1. Already running or queued today](#1-already-running-or-queued-today)
- [2. The owner's choices for Friday](#2-the-owners-choices-for-friday)
- [3. The options list](#3-the-options-list-52-rows)
- [4. Waiting on a yes or a trigger](#4-waiting-on-a-yes-or-a-trigger)
- [5. The clean-dials paper (Paper 2)](#5-the-clean-dials-paper-paper-2)
- [6. The stacked-dials paper (Paper 4, formerly Paper 2)](#6-the-stacked-dials-paper-paper-4-formerly-paper-2)
- [7. The order for Friday](#7-the-order-for-friday)
- [8. What this register could not confirm](#8-what-this-register-could-not-confirm)

## 1. Already running or queued today

Read from `squeue -u mmolefe` on 9 December. The pause on Paper 1 sessions until Friday 00:00 UTC applies to new work; these were launched at your typed "Do them now" or are older queue entries.

| Job | What it is | State | GPU hours |
|---|---|---|---|
| 103102 (b0), 103103 to 103105 (b1 to b3) | D50 stage B: Coloured MNIST sampled with D48's corrector at several step sizes and counts | b0 running, b1 to b3 pending | not written |
| 99109 to 99118 | Ten older Paper 1 runs (names beginning `paper1-p1bd-combined-xs-n7274`, with no-centre and no-boundary arms) | pending | not re-read here |

D50 stage A is read: the experts are biased on Coloured MNIST (supervisor log, 9 December 13:45).

## 2. The owner's choices for Friday

| Item | What | Status | GPU hours |
|---|---|---|---|
| D31k | Each side continues from its own D31 model on the pack plus k nested 3-red-and-3-blue scenes, 13,000 updates; k = 10, 100, 1,000. Target on the 256 cases: counts 241, contact 251 | chosen first, 9 December 12:06; needs your typed yes for the joint-model trainings | about 15 per k, plus 4.9 for the joint-model rival |
| D44k | First stage of the same idea on Coloured MNIST (k = 10, 100, 1,000) | chosen beside D31k; D46k not chosen | not read here |
| D30c blind round | Four second-seed trainings finished or restarted after the 8 December node failure; sheet `paper1-d30c-blind-626`, 39 lists | waits for Friday | reviewers, no GPU |
| D31 blind round | Sheet `paper1-d31-blind-256` | waits for Friday | reviewers, no GPU |
| D44b, D44c, D46, D48 | Reads against their bars. D44, D44b, D44c, D46 and D48 all went against the correction | read 9 December 11:28; the bars-by-bars reading is Friday morning | none |
| D49 | Inclusive-caption LoRA experts (also option E4) | deferred to Friday, already designed | not written |
| J4 | Write the prediction for D31 before D31's sheet is read | first thing Friday | none |

## 3. The options list (52 rows)

Copied row by row from [the Friday options list](friday-options.md), last edited 9 December 11:40. The last column is the step in [section 7](#7-the-order-for-friday). "not costed in the options file" means the list gave no cost.

| # | Option | Cost as written | Status | Step |
|---|---|---|---|---|
| A1 | Stop at the first accepted try. Write it into the method and the compute comparison | none | not started | 1 |
| A2 | Read D8 against its registered bar. Arm 6 passed its quality bar; decide what that means for the shine (F) | none | not started | 1 |
| A3 | Check the pixel rule against reviewers. One blind round on about 120 near-miss tries (gaps of 1, 2, 3 and 4 pixels) | one reviewer round | not started | 2 |
| A4 | A cost and value table for every part of the recipe from runs already made: what each of the layout, the second correction application, the step-14 repair, the step-18 removal, the guidance copies and the extra tries costs in calls and buys in counts and contact | none, if earlier ablations cover each part; otherwise noted as a gap | not started | after step 8, when free |
| A5 | Log, on one small run, the size of each term per step: the correction, the second application, the guidance term, and how often a posterior-mean cap would act | under 1 GPU-hour | not started | 2 |
| B1 | The removal spares objects that touch the other colour when another object of the same colour can go | a rule change in the step-18 planner, no extra calls | not started | 2 |
| B2 | Wider spacing between the layout's other centres, about one object's diameter instead of 3.7 pixels | a constant in the layout rule | not started | 2 |
| B3 | Plan the touching pair slightly closer, 0.85 to 0.95 of the summed median radii instead of 1.0 to 1.15 | a constant in the layout rule | not started | 2 |
| B4 | Close near-miss gaps on purpose. At the step-18 preview, if the touching pair is 1 to 4 pixels apart, shift one object toward the other in the clean guess and keep the noise, as the existing repair edits do; optionally a few settling steps after (C4) | about a day of code, then a 2 GPU-hour screen. Decide after A3 | not started | 3 |
| B5 | Settling steps after the repair and removal edits only (LOGSI's step, not at every step) | a few extra evaluations at two steps | not started | after step 8, when free |
| B6 | Scale the starting noise by 0.95, 1.0, 1.05, 1.10 (the temperature paper's method on our sampler) | one number; a short screen | not started | 2 |
| B7 | TAG centred on the empty-scene guess, on steps 9 to 18, at 1.05 to 1.3 | a short screen | not started | after step 8, when free |
| C1 | Fresh noise late in the run (EDM's stochastic sampler) and restarts | not pursued | not pursued | after step 8, when free |
| C2 | Langevin corrector steps in place of the second application | combined with B1 to B4, it may keep the look and win back contact. The most promising sampler change for the shine | not started | 2 |
| C3 | GAF's refinement loop (keep one estimate of the clean picture, re-noise it with the same starting noise each step) at 8 and 16 steps | per-try cost from 63 evaluations to 8 to 16 | not started | 4 |
| C4 | A multistep solver that reuses past evaluations (DPM-Solver++ 2M or UniPC, one evaluation per step) at 16 to 24 steps | per-try cost from 63 evaluations to about 16 to 24. The repairs at steps 14 and 18 must move to their noise levels (3.83 and 1.17), not their step numbers | not started | 4 |
| C5 | The Langevin corrector on Coloured MNIST (D48, read 9 December, against the correction) | the plain product is closer to right than its deterministic samples show; the correction's field is the worse one | read done 9 December (D48, against the correction) | after step 8, when free |
| D1 | One or two tries instead of four, once B1 to B4 lift a single try | the screen of B plus one run at 1, 2 and 4 tries | not started | 4 |
| D2 | Drop the guidance copies (66 of 424 calls per try) if A4 shows they buy little | one screen | not started | 4 |
| D3 | Drop the second correction application where C2's corrector replaces it | inside C2 | inside C2 | 4 |
| D4 | No layout. Re-measure the layout's value (D13 measured it before the B fixes) on the improved recipe | one screen, no layout against layout | not started | 4 |
| E1 | A correction written as a classifier over the four kinds of scene (both colours, red only, blue only, empty). The exact identity: the ideal correction is σ² times the gradient of the log odds ratio P(both)·P(empty) / (P(red only)·P(blue only)), each judged from the noisy picture | a new training; first a cheap check: does the current correction point the same way as the classifier's gradient, per noise level | not started | 6 |
| E2 | Fine-tune the correction toward contact on single tries: plain fine-tuning on counter-accepted tries, against a preference version (Linear-DPO) on pairs that branch late from the same starting noise | small trainings | not started | 6 |
| E3 | Few-shot fit for the held-out 3 red with 3 blue (Function Projection's idea): per-noise-level weights on the correction and the two expert differences, fitted on 10 to 50 scenes of that combination, reported apart from the zero-shot result | minutes, after D31 reads | after D31 reads | 7 |
| E4 | Inclusive expert fine-tuning (D49, deferred to Friday) | already designed | deferred to Friday (D49) | 7 |
| F1 | Find the step where the metal look is lost. What is already measured on existing pictures (share of colour regions whose inner brightness spans more than 0.3, a metal-like look; [the chart](/datasets/mmolefe/poe_repair_min/paper1/paper1-friday-options/residual-reading/figures/metal-like-objects-by-recipe.png), scripts `shine*.py` beside it): real renders 8.9, 10.3, 12.5 percent for one, two, three of each colour; each expert alone 10.3 (red) and 11.6 (blue) against its training renders' 13.6 and 11.9; the best recipe 3.6, 2.6, 1.6; the older recipe P1-cz 7.3, 6.7, 5.1; adding late guidance and switching the late second application off each lower it; D8's corrector raises it to 10.2, 7.5, 5.9; the joint model overshoots (20.3, 17.8, 18.6). Near-white glints are rare in all real sets (1.8 percent of real pictures) and are not the measure. Still to find: which sampler step (plain sum, first correction application, repair, removal, late guidance) removes the metal look, from per-step clean-picture guesses on matched seeds | under 1 GPU-hour | not started | 2 |
| F2 | The interpretation to test: a metal object's look is set by reflections of its neighbours and the scene, pixels where the two experts' contributions do not simply add, so the correction has to draw them, and a regression fitted on little joint data averages them toward matte. The redraw probe (I10) finds each matte object plausible to the joint model, so the loss is in how often metal is drawn, not in implausible objects | inside F1 | inside F1 | after step 8, when free |
| F3 | C2's corrector as the measured lever: it already brought brightness to the real level | inside C2 | inside C2 | after step 8, when free |
| G1 | D48 is read (9 December): against the correction on its bars (−0.123, interval −0.154 to −0.091; FID 9.28 above the 8.27 bar). The follow-ups are J2 and J3 | none | read done 9 December | 1 |
| G2 | Ask why the correction scores below the plain sum on seen pairs (both right 0.743 against 0.808) | reads of existing runs | not started | after step 8, when free |
| G3 | The classifier-form correction (E1) on Coloured MNIST, where training is cheap | a small training | not started | 6 |
| G4 | Write down the identity's prediction for D31 before D31 reads: the held-out combination's "both" term has no data, so the correction should struggle unless touching transfers from smaller counts | a few lines | not started | 1 |
| H1 | Linear-DPO for the identity dial: first score the old adapter's preference margins on training and held-out pairs, which needs no training, to see whether the old failure was memorisation | not costed in the options file | kept for the stacked-dials paper | after step 8, when free |
| H2 | The posterior-mean cap on stacked SDXL dials at high strength, with the norm anchored on the base model's guess | not costed in the options file | kept for the stacked-dials paper | after step 8, when free |
| H3 | Function Projection with LoRA outputs as the basis and weights fitted by least squares from 30 to 128 examples | not costed in the options file | kept for the stacked-dials paper | after step 8, when free |
| H4 | For medical images: the odds-ratio form of co-occurring pathologies, with a healthy scan as the empty case | not costed in the options file | kept for the medical paper | after step 8, when free |
| I1 | On the old SDXL cache, at steps 0 to 10: how much the two concepts push the same pixels (a·b and per-pixel overlap of the two pushes), against the pairs' compose-or-fail labels; also how often the two animals appear together in training captions | no GPU; the four raw predictions per step are in `poe_repair/experiments/interaction_term/cache.py`'s cache | not started | 1 |
| I2 | Switch the correction off below noise 0.5, 0.2 or 0.05 on CLEVR touching cases | under 1 GPU-hour | not started | 2 |
| I3 | Distance from each plain-sum picture to red + blue − empty of its nearest training scenes | CPU, minutes | not started | 1 |
| I4 | Where the plain sum and the corrected sum settle at each noise level: from noised starts, repeat x ← x + 0.5 (D − x) about 100 times, read the result with the counter, report the share that settles on two objects | GPU, minutes | not started | 8 |
| I5 | How much of the correction a Gaussian or linear model explains, per noise level, with the mean "both minus singles" image | no training, about 16,000 forward passes | not started | 8 |
| I6 | The joint model, the plain sum and the corrected sum run from the same starting noise: the noise level where they part, per seed, against whether the seed fails | small run | not started | 8 |
| I7 | The gradients paper's critic on the plain sum and on the corrected sum against joint scenes: the part of each error that changes the distribution, at 800, 1,300 and 6,546 joint scenes | small training | not started | 8 |
| I8 | Comparative strips: the clean-picture guess at about 12 steps for the joint model, the plain sum and the corrected sum from one starting noise, with a row of per-pixel residual maps under them (taken from I6's run). A one-model version from saved states is [here](/datasets/mmolefe/poe_repair_min/paper1/paper1-friday-options/residual-reading/figures/clean-guess-strips-p1cz-count1.png): the arrangement appears between step 9 (noise 13) and step 13 (noise 5) | inside I6 | inside I6 | after step 8, when free |
| I9 | Plots with fixed or meaningful axes: every step's clean-picture guess projected into one PCA or UMAP map fitted on final pictures, one path per seed coloured by outcome; and per step, the counter's "two objects" probability against the red-to-blue gap in pixels | CPU, after I6 | after I6 | after step 8, when free |
| I10 | Redraw maps (off-manifold probe): re-noise a finished picture to noise 0.3 or 1.0, redraw it with the joint model asked for the same counts (8 draws averaged), and map the per-pixel change. Already run on one picture per set and count ([the sheet](/datasets/mmolefe/poe_repair_min/paper1/paper1-friday-options/residual-reading/figures/off-manifold-redraw-maps.png), 21 s on CPU): mean change at noise 1.0 of 0.012, 0.028, 0.038 for the plain sum against 0.006, 0.009, 0.010 for the best recipe, 0.007, 0.008, 0.011 for the joint model and 0.007, 0.009, 0.010 for real renders. To do: all 626 pictures per set, and the maps' share inside 3 pixels of contact | CPU, minutes | not started | after step 8, when free |
| I11 | Eigen-images of the denoiser's Jacobian in the middle window (noise 13 to 3): for an exact denoiser the Jacobian is the posterior covariance over σ², so its top eigen-images show what the picture can still become; for the plain sum, eigenvalues outside 0 to 1 mark incoherence. Read Manor and Michaeli (2024) first | seconds per state with Jacobian-vector products | not started | after step 8, when free |
| J1 | The plain sum with Langevin steps on CLEVR touching cases, and the correction with the same steps, same seeds, first try only, read by the counter and pixel contact | about 2 GPU-hours | not started | 2 |
| J2 | The plain sum on Coloured MNIST with LOGSI's larger step and more steps (K 20, 50; step 0.05σ² and 0.15σ²) | about 3 GPU-hours | not started | 5 |
| J3 | Why the correction is the worse field on seen MNIST pairs (0.783 against 0.988 for the plain sum, both with Langevin): its size per noise level, and its errors by digit | reads of existing runs | not started | 5 |
| J5 | DCFM's silo setting (parked behind J2): the prep session's proposal to run our method in DCFM's Coloured MNIST setup (arXiv 2606.10153, section 6.1: 10 clients, 100 digit-colour pairs, half on no client, IID and Dirichlet 0.1 splits, FID on seen and unseen pairs; DCFM prints unseen FID 11.41 and 9.29). The arm worth running there is the plain sum with Langevin steps, which needs no joint data and so respects the silos by construction, against a reimplemented DCFM (no public code). The learned-correction arm, and where it trains, only if J2 or J3 show the correction helping on Coloured MNIST, which D44, D44b, D48 say it does not | not costed; ten client trainings plus a reimplementation, only after J2 | parked behind J2 | after step 8, when free |
| J4 | Before D31 reads, write the prediction from D46's pattern: with 3 red and 3 blue held out of all joint training, the correction may pull toward the seen counts (2 + 2, or wrong splits), while the layout still asks for six objects | a few lines | not started | 1 |

## 4. Waiting on a yes or a trigger

| Item | What | Waits for | GPU hours |
|---|---|---|---|
| D16 (frozen-encoder second experiment), D17 (correction as rank-16 adapters), D18 (correction as the gradient of one learned number), D22 (a probe of the experts' inner features) | Train on joint subsets | your direct yes in the supervisor session, now that D14's 500-scene sets are read | not written |
| D27 | A counter trained on overlaid single-colour renders | D20's stage 2 failing (it read inconclusive: contact 613 against 623) | not written |
| D28 | A joint rival pretrained on every single-colour render | the simpler rival losing | not written |
| D29 | The best version at 330 scenes | D14's 500-scene set meeting its target | not written |
| EXP-G-05 | The full minimum-joint-set study | the prep review's steps 1 to 7 | about 230 |
| Joint-data curve, stages B to D | Each registered after D14 and D16 read | D16 | not written |
| D31's layout fine-tune, D46 and D44c retrains | Restarted after the 8 December node failure | their own reads | queued |

## 5. The clean-dials paper (Paper 2)

Its design is not written yet. It waits on D50 stage A, which is now read (bias present), so Coloured MNIST is its first test bed per [the paper order](../the-phd-layout/paper-order.md). If it had not been biased, it would have started on CelebA. What to write and run:

| Item | What | Status | GPU hours |
|---|---|---|---|
| Design file | One clean direction per attribute, a leakage probe, a penalised interaction head; target: beat CoInD on unseen pairs | not written; write it after D50 stage B reads | none |
| D50 stage B | The stage now running (section 1) | running | not written |
| J2, J3 | Plain sum on Coloured MNIST with larger steps; why the correction is worse on seen pairs | in the options list | 3 and reads |
| G3 | The classifier-form correction on Coloured MNIST | in the options list | a small training |

## 6. The stacked-dials paper (Paper 4, formerly Paper 2)

Its own entries are in [Paper 2's record](../progress/setup/paper-2-record.md); the record keeps the old number until the clean-dials paper has a first result.

| Item | What | Status | GPU hours |
|---|---|---|---|
| P2-m, judging the DPO dial | Does the dial draw two clear animals 0.20 more often than CO3 alone on 64 pictures | held-out preference accuracy 0.5 of 10 pairs at the checkpoint the bar reads (bar 0.7, not met); two-clear bar unread; job script `paper2_p2m_samecard.sbatch` is written but untracked and was not submitted | not written |
| Toy rung P2-T01 | Dials trained on exact labels (identity, binding, count, relation) on 200,000 canvases | bars and prediction written 7 December, never run | under 1 |
| Appearance dial | One adapter restoring metal shine, turned up or down at sampling; built first on CLEVR; needs a metal-or-rubber classifier right on at least 0.95 of real held-out objects | recorded as a proposal, not a registered design; open whether it belongs here or with the clean-dials paper | not written |
| Checkpoint pick | Tuning seeds 12,001 to 12,008 and `pick.json` | no command written | not written |
| DreamSync dial | A second dial type | not trained | not written |
| Real-model first runs | The judges, CO3 and the renderer's masks have only met stand-ins so far | first test on the node | not written |

## 7. The order for Friday

1. **Morning, no GPU:** read D48, D44b, D44c, D46 and D8 against their bars (A2, G1); write J4, G4 and A1; I1, I3 (CPU).
2. **Register and launch the cheap screens together:** B1, B2, B3, B6, C2 and their combination, J1, I2, A5 and F1, on 384 cases, first try only; register A3's reviewer round.
3. **Owner's training choices in parallel:** D31k and D44k (section 2), since they hold GPUs longest.
4. **Blind rounds:** D30c and D31 sheets go to reviewers.
5. **J2 and J3** (Coloured MNIST), which also set up the clean-dials design.
6. **Once A3 reads:** B4. **Then cost:** C3, C4, D1 to D4.
7. **Confirm** the winning recipe on the 626 evaluation cases with a blind round, with the joint rival given the same shared changes.
8. **Training and slower reads:** E1, E2, G3, E3, E4 (D49), I4 to I7.
9. **Then the yes-gated items** in section 4, and the clean-dials design, and the stacked-dials items in section 6.

## 8. What this register could not confirm

- Whether every option has a pasteable launch prompt: not checked.
- The purpose and cost of the ten pending `p1bd` jobs: not re-read.
- GPU hours for D44k, D49, D16, D17, D18, D22 and most options: none were written in the source entries.
- Whether `STATE.md` still lists anything not in this page: `STATE.md` was edited 9 December 12:57; items after that time are not included.
