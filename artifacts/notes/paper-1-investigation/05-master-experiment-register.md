# Master experiment register, version 1 (3 December 2026)

Version 1 of the register drafted by the experimental architect (commit 85829943, before any of its results), approved by the supervisor with four rows added (EXP-E-10, EXP-E-11, EXP-D-07 from the owner's method-first direction, and the deferred EXP-D-08) and P1-bi's status set to queued. The prep session's outside review is still to be folded in; any change it causes is recorded in the changelog below, and thresholds of rows already started do not change.

## Rows added in version 1

| Id | Title | Status | Bar |
|---|---|---|---|
| EXP-E-10 | Best of 4 picked by the learned counter on the finished picture | running | +20 counts right on the blob read, contact down at most 10 |
| EXP-E-11 | Layout repair that trusts the learned counter and can remove extras | running | +20 counts right on the learned read, not lower on the blob read, contact down at most 10, too-many failures down by a third on the learned read |
| EXP-D-07 | Correction trained with input perturbation (exposure-bias fix) | running | +20 counts right on both counters, contact down at most 10; a second seed before any claim |
| EXP-D-08 | Bigger experts relaunched on the improved recipe (deferred) | deferred | to be written when relaunched |

## Changelog

- v1 (3 Dec): four rows added, EXP-C-02 queued; prep review pending.


Every experiment the Paper 1 programme registers, drawn from the five records in this folder: the deep dive's coverage (`01-document-coverage.*`, 474 rows after the audit's corrections at commit 06ebadea), the literature register (`02-*`), the mathematical investigation (`03-*`), the history of 133 past and running experiments (`04-*`), the adversarial review, and the supervisor page's entries of 3 December up to 10:41 UTC. Each row's full design (hypotheses, predictions under each, controls, splits, seeds, thresholds, statistics, cost basis, reuse) is in [the register data](05-master-experiment-register.DRAFT.jsonl); this page is the readable view and the ranking. It is a draft: the supervisor approves and owns the final `05-master-experiment-register.*`.

## Words this uses

| Word | What it means here |
|---|---|
| the 626 | the 626 touching evaluation cases on CLEVR (seeds 20,000 to 20,255 at counts 1, 2, 3; 256 distinct starting noises). Four blind rounds and dozens of automatic reads have used them, so in this register they are a development set, not a confirmation set |
| the 384 | the 384 touching tuning cases (128 per count) used for screens |
| the sealed set | seeds 60,000 to 60,255 at counts 1 to 3, touching-filtered and unfiltered, plus the six unequal count pairs; its split file is written and hashed before any recipe is frozen and read once (EXP-F-07) |
| the unfiltered set | seeds 80,000 to 80,255 at counts 1 to 3 with no touching filter (768 cases), a development set for EXP-F-06; 50,000 to 51,023 are taken by the count-steering fit seeds |
| Method A | the learned correction: a 9.9-million-weight convolutional network added to the plain sum of the red, blue and empty experts' predictions |
| the best version, B442 | Method A with the object-centre head, twice per step, layout repair at step 14 held 8 steps: 442 of 626 both counts right, blind, training seed 0 |
| learned counter | the per-colour object counter trained on renders' true positions (P1-ai), 0.9988 agreement with renderer counts on 3,273 held-out renders; the blob counter under-reads three objects by about a third |
| M | the minimum-joint-set metric: share of cases with both counts right (learned counter) and red meeting blue (pixel rule), single try, no repair, no best of N |
| T_main | the target for the efficiency ratio, fixed before any curve exists: 0.9 times M of the joint model trained from scratch on the full 6,546 training scenes (EXP-G-04) |
| eta | N*_joint(T) / N*_correction(T): joint scenes the strongest joint baseline needs to reach T, over those the correction needs |
| spread | the measured run-to-run spread between training seeds of one recipe: up to 49 counts right and 34 to 48 contact on the 626 (P1-am); a difference between single trainings smaller than this is not evidence |

## How many, and of what kind

| Workstream | Experiments | Done | Running | Planned | Can run now | GPU-hours, can run now | GPU-hours, needs approval |
|---|---:|---:|---:|---:|---:|---:|---:|
| A: decomposition | 7 | 2 | 0 | 5 | 5 | 3 | 0 |
| B: sampling gap | 8 | 1 | 2 | 5 | 4 | 12 | 60 |
| C: architecture | 7 | 1 | 0 | 6 | 0 | 0 | 159 |
| D: pretraining | 6 | 1 | 2 | 3 | 1 | 0 | 48 |
| E: counting | 9 | 1 | 0 | 8 | 8 | 11.5 | 0 |
| F: confounds and evaluation | 13 | 1 | 0 | 12 | 10 | 11.5 | 37 |
| G: minimum joint set | 9 | 1 | 2 | 6 | 1 | 0 | 347 |
| H: medical transfer | 5 | 0 | 0 | 5 | 2 | 0 | 173 |
| **all** | **64** | **8** | **6** | **50** | **31** | **38** | **824** |

The last column counts every planned experiment that cannot run now, including the already-approved copy-of-expert correction (EXP-C-02, 15) and the sealed read (EXP-F-07, 3 sampling hours that wait on trainings); the lists at the end separate them.

| Novelty against the project's history | Experiments |
|---|---:|
| already tried successfully | 5 |
| already tried unsuccessfully | 3 |
| running | 6 |
| queued | 2 |
| partial overlap | 23 |
| genuinely new | 25 |

"Partial overlap" rows name, in their `novelty` field, the earlier run and the mechanism that differs.

## A: decomposition

| Id | Title | Question | Novelty | Environment | GPU-h | Priority | Status | Can run now | Depends on |
|---|---|---|---|---|---:|---:|---|---|---|
| EXP-A-01 | Count-right experts and the decomposition read (P1-bh) | When each expert draws its asked count alone, does the composition count right? | already tried successfully | CLEVR full | 0 | 1 | done | no | none |
| EXP-A-02 | Exact split of the correction on the channel-separated squares toy (P1-bg) | On a toy with exact denoisers, how much of the ideal correction is sampling gap and how much interaction? | already tried successfully | coloured-shape toy (exact) | 0 | 2 | done | no | none |
| EXP-A-03 | Expert-only interaction diagnostic C_u on CLEVR | Where and at which noise levels do the red and blue experts' score departures from the empty expert align, and does the trained correction act where they do? | genuinely new | CLEVR screen (sampling only) | 2 | 1 | planned | yes | none |
| EXP-A-04 | Pair alignment of real lone renders against the empty render | Do red and blue objects' departures from the empty scene align when they touch (product prefers merging) or oppose (product avoids it)? | genuinely new | CPU on CLEVR lone renders | 0 | 1 | planned | yes | none |
| EXP-A-05 | Exact split on toys with a known nonzero sampling gap (shared channel, shadows, correlated floor) | When the experts share channels, a floor or shadows, how large is the sampling gap relative to the interaction, and do the two cancel? | partial overlap | coloured-shape toy (exact) and analytic | 0 | 2 | planned | yes | none |
| EXP-A-06 | Are the learned experts' fields gradients? (expert-error term) | Is the antisymmetric part of each expert denoiser's Jacobian small enough that 'the product of the learned experts' has a density Feynman-Kac can target? | genuinely new | CLEVR screen (forward passes only) | 0.5 | 3 | planned | yes | none |
| EXP-A-07 | Oracle-layout counterfactual renders: one scene rendered empty, red only, blue only and joint | With object positions fixed, do the experts preserve their objects, does composition lose an object both experts hold, and does the correction reproduce the joint render's shadows and occlusion? | genuinely new | CLEVR screen (CPU renders plus forward passes) | 0.5 | 2 | planned | yes | none |

## B: sampling gap

| Id | Title | Question | Novelty | Environment | GPU-h | Priority | Status | Can run now | Depends on |
|---|---|---|---|---|---:|---:|---|---|---|
| EXP-B-01 | Feynman-Kac particle weighting toward the product (P1-bj) | Does weighting 8 particles toward the experts' exact product change contact and counts? | running | CLEVR screen | 0 | 1 | running | no | none |
| EXP-B-02 | Classifier log-odds as an extra particle weight (twisted sampling, P1-bk) | Does weighting particles by a joint-versus-composed classifier beat P1-bj (b)? | running | CLEVR screen | 0 | 3 | running | no | EXP-B-01 |
| EXP-B-03 | Feynman-Kac positive control on toys with a known nonzero gap | Does the P1-bj weight recover a known product? | already tried successfully | analytic and CPU toy | 0 | 1 | done | no | none |
| EXP-B-04 | Feynman-Kac done right on CLEVR: weighted draw, reference-level floors, 256-step subset, particle sweep | With a valid pick, a weight floor and enough steps, does sampling the experts' product change contact and counts, and does accuracy rise or fall with more particles? | partial overlap | CLEVR screen (sampling only) | 8 | 1 | planned | yes | EXP-B-01, EXP-B-03, EXP-A-04 |
| EXP-B-05 | Annealed empty-model exponent (ACE) against the plain sum | Does ramping the empty expert's exponent from 0 to -1 over sampling avoid the path collapse and change contact or counts? | genuinely new | CLEVR screen | 1 | 4 | planned | yes | none |
| EXP-B-06 | Numerical solver error: step-count sweep at fixed score | How much of the plain sum's and Method A's failure is discretisation? | partial overlap | CLEVR screen | 3 | 3 | planned | yes | none |
| EXP-B-07 | Two-stage training: sampling-gap correction from product samples, then interaction from joint scenes | Does removing the product's sampling error first make the interaction easier to learn from 50 to 500 joint scenes? | partial overlap | CLEVR full | 60 | 4 | planned | no | EXP-B-04, EXP-G-05 |
| EXP-B-08 | Metropolis-corrected and energy-weighted SMC against Feynman-Kac on the exact toys | At 32 steps, does an energy-based weight with Metropolis correction recover the product where Feynman-Kac does not? | genuinely new | analytic and CPU toy | 0 | 4 | planned | yes | EXP-B-03 |

## C: architecture

| Id | Title | Question | Novelty | Environment | GPU-h | Priority | Status | Can run now | Depends on |
|---|---|---|---|---|---:|---:|---|---|---|
| EXP-C-01 | Slots with the centre-head loss (P1-az) | Do object slots help once the centre head supervises them? | already tried unsuccessfully | CLEVR screen | 0 | 5 | done | no | none |
| EXP-C-02 | Correction as a copy of the red expert's network (P1-bi) | Do pretrained expert weights help the correction where width alone did not? | queued | CLEVR screen then full | 15 | 2 | planned | no | none |
| EXP-C-03 | Frozen multiscale expert-feature fusion adapter (deep dive variant D) | Does a small adapter reading the three frozen experts' intermediate features learn the interaction from fewer joint scenes than Method A, which reads only their final predictions? | partial overlap | CLEVR full | 20 | 2 | planned | no | EXP-G-04, EXP-G-05 |
| EXP-C-04 | Pretraining against size: 124M random-initialised and encoder-only ControlNet copies | If the copied-expert correction (P1-bi) helps, is it the pretrained weights, the size, or the architecture? | genuinely new | CLEVR full | 78 | 3 | planned | no | EXP-C-02, EXP-G-05 |
| EXP-C-05 | Patch-based residual training on contact, non-contact and context patches | Does training a shared local correction on multiscale patches, balanced between contact and non-contact regions, learn from fewer joint scenes? | partial overlap | CLEVR full | 18 | 2 | planned | no | EXP-G-04, EXP-G-05 |
| EXP-C-06 | One learned interaction function per touching pair, shared across pairs | Does a pairwise function on detected object pairs, trained on 1+1 and 2+2 scenes only, transfer to 3+3? | genuinely new | CLEVR full | 12 | 3 | planned | no | EXP-G-05, EXP-F-09 |
| EXP-C-07 | Conservative correction: the gradient of a learned scalar | Does parameterising the correction as sigma^2 times the gradient of a learned scalar (an h-transform) match the free-form correction at low data, while also giving a particle weight? | partial overlap | CLEVR full | 16 | 4 | planned | no | EXP-G-05 |

## D: pretraining

| Id | Title | Question | Novelty | Environment | GPU-h | Priority | Status | Can run now | Depends on |
|---|---|---|---|---|---:|---:|---|---|---|
| EXP-D-01 | Bigger experts (P1-bb) | Do bigger experts count better alone? | running | CLEVR full | 0 | 4 | running | no | none |
| EXP-D-02 | Count adapters retrained (P1-bf) | Do cleaner, longer, high-noise-only adapters lift the experts and the composition? | running | CLEVR full | 0 | 4 | running | no | none |
| EXP-D-03 | Count adapters inside the best version (P1-be) | Do P1-r's adapters help B442? | already tried unsuccessfully | CLEVR screen | 0 | 5 | done | no | none |
| EXP-D-04 | Joint model initialised from an expert's weights (full data) | Is a joint model fine-tuned from the red expert as good as the correction, given the same repair? | genuinely new | CLEVR full | 20 | 1 | planned | no | none |
| EXP-D-05 | Joint model pretrained on the pooled lone renders, then fine-tuned on joint scenes | When all unpaired data are available, is composing separate experts better than one model pretrained on their union? | genuinely new | CLEVR full | 28 | 2 | planned | no | none |
| EXP-D-06 | Why retraining the correction on adapted experts made counts worse (P1-ac) | What explains 169 against 216 counts after retraining Method A with adapted experts? | partial overlap | CPU (W&B and stored outputs) | 0 | 4 | planned | yes | none |

## E: counting

| Id | Title | Question | Novelty | Environment | GPU-h | Priority | Status | Can run now | Depends on |
|---|---|---|---|---|---:|---:|---|---|---|
| EXP-E-01 | Two-count correction with the centre head on unequal counts (P1-ak) | Does the centre head help mixed counts? | already tried unsuccessfully | CLEVR full | 0 | 5 | done | no | none |
| EXP-E-02 | Does layout repair manufacture the over-counts? (repair log joined to blind calls) | Are the best version's 'too many' failures pasted copies made after the blob counter merged two touching objects? | genuinely new | CPU | 0 | 1 | planned | yes | none |
| EXP-E-03 | Repair without the merged-blob over-count: area guard and learned-counter trigger | If repair stops answering 'too few' when a blob is a merged pair, do over-counts fall without losing counts right? | partial overlap | CLEVR screen (sampling only) | 1 | 2 | planned | yes | EXP-E-02 |
| EXP-E-04 | Where the 175 seeds' counts are lost: per-step reads and failure mechanisms | At which step and by which mechanism (merge, occlusion, fragmentation, competition, extra object) does composition lose counts the experts get right alone? | partial overlap | CLEVR screen (sampling only, stored trajectories) | 1 | 1 | planned | yes | none |
| EXP-E-05 | Instance-registry repair: choose which object to remove, keep contact | Does removing the redundant instance chosen by confidence, preview consistency, colour count, contact and fragment checks beat removing the smallest? | partial overlap | CLEVR screen (sampling only) | 3 | 3 | planned | yes | EXP-E-02 |
| EXP-E-06 | Count-aware starting noise on the 3+3 cell | Does injecting a count-aware layout into the starting noise cut 'too many' failures? | genuinely new | CLEVR screen (sampling only) | 1 | 4 | planned | yes | none |
| EXP-E-07 | Sequential composition: red first, then blue with the correction holding the red region | Is over-generation caused by the two experts competing at the same time? | genuinely new | CLEVR screen (sampling only) | 1.5 | 3 | planned | yes | none |
| EXP-E-08 | Counter-free selection signals: trajectory variance and per-expert lift | Can merged objects be flagged, and best-of-4 tries picked, without the colour-blob counter? | genuinely new | CLEVR screen (sampling only) | 2 | 3 | planned | yes | none |
| EXP-E-09 | Best recipe on unequal counts: a two-count layout repair | Does the best version's advantage hold on (1,3), (3,1) and the other unequal pairs? | partial overlap | CLEVR screen (sampling only) | 2 | 3 | planned | yes | none |

## F: confounds and evaluation

| Id | Title | Question | Novelty | Environment | GPU-h | Priority | Status | Can run now | Depends on |
|---|---|---|---|---|---:|---:|---|---|---|
| EXP-F-01 | Empty-model check (P1-bl) | Does the empty expert draw objects or off-distribution floors? | already tried successfully | CLEVR screen | 0 | 5 | done | no | none |
| EXP-F-02 | Blind count of the best version's training seeds 1 and 2, on one sheet with seed 0 | Is 442 a property of the recipe or of the luckiest of three training seeds? | partial overlap | blind reading of existing pictures | 0 | 1 | planned | yes | EXP-F-08 |
| EXP-F-03 | Matched-information factorial: joint model and correction, each with and without centre head and repair | Is the counts advantage composition or the renderer-mask supervision of the centre head? | partial overlap | CLEVR full | 34 | 1 | planned | no | EXP-F-08 |
| EXP-F-04 | Equal-compute rival and full compute accounting | At the best version's sampling cost, does the joint model with repair and best of N still trail? | partial overlap | CLEVR screen and the 626 (sampling only) | 2 | 1 | planned | yes | none |
| EXP-F-05 | A tuning pass for the joint model | Does the rival improve with the tuning the correction had (EMA length, autoguidance, repair step)? | genuinely new | CLEVR screen (sampling only) | 2 | 1 | planned | yes | none |
| EXP-F-06 | Test cases chosen by the experts' collisions: apart and unfiltered seeds | Does the contact lead hold on starting noises not selected for lone-expert overlap? | genuinely new | CLEVR screen (sampling only) | 3 | 1 | planned | yes | none |
| EXP-F-07 | Sealed confirmation set, read once after the recipe is frozen | Does the frozen ordering hold on seeds no choice ever saw? | partial overlap | CLEVR full (sampling only, once) | 3 | 1 | planned | no | EXP-F-02, EXP-F-03, EXP-F-04, EXP-F-05, EXP-F-06, EXP-F-08, EXP-D-04, EXP-D-05 |
| EXP-F-08 | Evaluator validity against renderer ground truth, with hidden controls | Do the blind reviewers, the learned counter and the contact rule call blending, extra objects and contact correctly when the truth is known? | partial overlap | CPU renders plus blind reading | 1 | 1 | planned | yes | none |
| EXP-F-09 | Contact-transfer floor: paste and plain sum on the unseen count pairs | Is regime A's 0.86 contact on unseen pairs above what pasting the lone pictures gives with no learning? | partial overlap | CPU plus minutes of sampling | 1 | 1 | planned | yes | none |
| EXP-F-10 | Layout diversity, coverage and memorisation | Do repair and best of N narrow layouts, and does any method copy training layouts? | partial overlap | CPU | 0 | 2 | planned | yes | none |
| EXP-F-11 | Training states against sampling states: the distribution the correction sees | How different are noised real joint scenes from the composed sampler's states at the same noise level, as the correction reads them? | genuinely new | CLEVR screen (forward passes) | 1 | 3 | planned | yes | none |
| EXP-F-12 | The empty expert at the denoiser level | Is the empty expert's denoising error, which enters the plain sum at every step, comparable to the colour experts'? | partial overlap | CLEVR screen (forward passes) | 0.5 | 4 | planned | yes | none |
| EXP-F-13 | Paste-initialised harmonisation baseline | Is post-composition editing (noise the paste, denoise with experts and correction) enough? | partial overlap | CLEVR screen (sampling only) | 1 | 3 | planned | yes | none |

## G: minimum joint set

| Id | Title | Question | Novelty | Environment | GPU-h | Priority | Status | Can run now | Depends on |
|---|---|---|---|---|---:|---:|---|---|---|
| EXP-G-01 | Combined recipe (P1-bc) | Does stacking centre head, boundary weighting, longer training and averaging beat B442? | running | CLEVR full | 0 | 3 | running | no | none |
| EXP-G-02 | Combined recipe's data curve, seeds and ablations (P1-bd) | How does the combined recipe scale from 1,500 to 7,274 scenes? | running | CLEVR full | 0 | 2 | running | no | none |
| EXP-G-03 | Method A at 1,500, 3,000 and 7,274 joint scenes (P1-ba curve) | How do counts and contact scale with joint data? | already tried successfully | CLEVR full | 0 | 3 | done | no | none |
| EXP-G-04 | Minimum joint set: protocol, target T, subsets and the contact census, written before any training | What exactly will the efficiency ratio be computed against, and how much contact supervision does each subset hold? | genuinely new | CPU | 0 | 1 | planned | yes | none |
| EXP-G-05 | Minimum joint set: the correction against three joint models at 50 to 1,000 scenes | How many independent joint scenes does each method need to reach the prespecified target, and what is the efficiency ratio? | partial overlap | CLEVR full | 230 | 1 | planned | no | EXP-G-04, EXP-D-04, EXP-D-05 |
| EXP-G-06 | Minimum joint set with matched instance supervision: centre head on both sides | Does object-centre supervision change the efficiency ratio when both the correction and the joint model get it? | genuinely new | CLEVR full | 30 | 2 | planned | no | EXP-G-05, EXP-F-03 |
| EXP-G-07 | Interaction-balanced against random joint subsets | Is the number of joint scenes or the diversity of interactions the variable that matters? | genuinely new | CLEVR full | 30 | 2 | planned | no | EXP-G-04, EXP-G-05 |
| EXP-G-08 | Does a correction trained on few scenes amplify useful training data? | Does adding the correction's samples to a joint model's training data improve that joint model? | genuinely new | CLEVR full | 25 | 3 | planned | no | EXP-G-05, EXP-F-10 |
| EXP-G-09 | Transfer to unseen count pairs at low data, with floors and a capped receptive field | Learned from a few hundred scenes of some count pairs, does the contact rule transfer to unseen pairs above the paste floor? | partial overlap | CLEVR full | 32 | 2 | planned | no | EXP-F-09, EXP-G-04 |

## H: medical transfer

| Id | Title | Question | Novelty | Environment | GPU-h | Priority | Status | Can run now | Depends on |
|---|---|---|---|---|---:|---:|---|---|---|
| EXP-H-01 | Attenuation projection toy with exact experts | When two findings add in log-attenuation, is the plain sum near exact, and where does it fail (scatter, saturation)? | genuinely new | analytic and CPU toy | 0 | 2 | planned | yes | EXP-A-05 |
| EXP-H-02 | Projection toy with neural experts: the correction's joint-data curve | Does the CLEVR efficiency result carry over to superimposed (not occluding) findings? | genuinely new | coloured-shape toy (projection variant) | 16 | 4 | planned | no | EXP-H-01, EXP-G-04 |
| EXP-H-03 | Clinical joint-data audit: what joint nodule and TB-consistent films exist, by stratum | How many independently verified joint films exist per relationship, size, conspicuity, severity, location and acquisition stratum? | genuinely new | CPU (metadata) | 0 | 3 | planned | yes | none |
| EXP-H-04 | Medical minimum joint set and downstream utility against paste, RadEdit and RoentMod | Do 50 to 500 real joint films plus a learned correction produce synthetic data that improves a detector on independent real cases more than the alternatives? | genuinely new | medical | 150 | 5 | planned | no | EXP-H-03, EXP-G-05, EXP-H-02 |
| EXP-H-05 | Colored MNIST against DCFM (step 79, a second synthetic setup) | Do both attributes appear on unseen combinations as reliably as on seen ones, against the published DCFM? | queued | Colored MNIST | 7 | 4 | planned | no | EXP-F-07 |

## The top 15, ranked by information gained per GPU-hour

Ranked by what each result would change in what the paper may claim, divided by its cost. The first twelve together cost
about 20 GPU-hours and settle most of the adversarial review's open objections; the last three are the expensive decisive
runs, placed where their information per hour lands.

| Rank | Id | What it settles | GPU-h | Why it ranks here |
|---:|---|---|---:|---|
| 1 | EXP-G-04 | the target T, the subset draws and the contact census for the minimum joint set, committed before any curve | 0 | without it the paper's central number can be manufactured after the fact (AUD-002); free |
| 2 | EXP-F-02 | whether 442 is the recipe or the luckiest of three training seeds | 0 | pictures exist; one blind sheet decides whether the counts lead survives (seed mean 416 automatic against the joint model's 421) |
| 3 | EXP-E-02 | how many of the 101 "too many" failures are layout repair's own pasted copies | 0 | CPU on saved repair logs; decides how much of the counts gain belongs to the method |
| 4 | EXP-A-04 | the sign of the CLEVR product's preference (merge or avoid) from real renders | 0 | CPU; fixes in advance how every Feynman-Kac result is read (MATH-17) |
| 5 | EXP-F-08 | whether blind reviewers, the learned counter and the contact rule are right when the truth is known | 1 | every blind number depends on it; the "blended" field may never fire |
| 6 | EXP-F-05 | whether the rival was weak only for want of tuning (EMA, autoguidance, repair step) | 2 | sampling only, on snapshots already on disk |
| 7 | EXP-F-04 | the contact and counts lead at matched sampling compute (the joint model costs about 0.2 of the best version) | 2 | sampling only; the compute column of the headline table is wrong without it |
| 8 | EXP-F-09 | whether "the contact rule transfers" is above the no-learning paste floor | 1 | contribution 2 stands or falls on it |
| 9 | EXP-F-06 | whether the contact lead is a product of choosing test noises where the experts' objects already overlap | 3 | sampling only on apart and unfiltered seeds |
| 10 | EXP-E-04 | at which step and by which mechanism composition loses the 175 seeds the experts count right alone | 1 | turns P1-bh's finding into a mechanism the paper can show |
| 11 | EXP-A-03 | where in the picture and at which noise levels the experts' product departs from heat flow | 2 | the expert-only diagnostic of priority 02; already half-computed inside P1-bj |
| 12 | EXP-B-04 | whether CLEVR's failure is sampling or interaction, with a valid pick, weight floors, 256 steps and a particle sweep | 8 | the only experiment that can answer the sampling question; P1-bj as running cannot (MATH-09, MATH-11) |
| 13 | EXP-D-04 | whether a joint model fine-tuned from an expert matches the correction (adversarial objection 1, the most damaging) | 20 | one baseline that could reduce the paper to "pretraining helps" |
| 14 | EXP-F-03 | whether the counts lead is composition or the renderer-mask supervision of the centre head | 34 | the matched factorial; adds the joint model's missing training seeds |
| 15 | EXP-G-05 | eta(T_main): how many joint scenes the experts save against three joint baselines | 230 | the paper's central result; ranked last only because of its cost, and it should start as soon as EXP-G-04, EXP-D-04 and EXP-D-05 allow |

Just below the line: EXP-A-05 (free, exact cancellation of the two gap terms on toys), EXP-A-07 (0.5, matched counterfactual
renders), EXP-D-05 (28, the pooled-pretrained joint baseline, needed by EXP-G-05) and EXP-C-05 (18, patch training at low data).

## Can run now (CPU, or sampling only on the batch partition)

31 experiments, about **38 GPU-hours** in all, none needing new training. In priority order; an arrow names a run that must
land first.

| Id | Title | GPU-h | Waits on |
|---|---|---:|---|
| EXP-G-04 | Minimum joint set protocol, T, subsets, contact census | 0 | |
| EXP-F-08 | Evaluator validity with hidden controls (includes about an hour of the owner's hand calls on 100 pictures) | 1 | |
| EXP-F-02 | Blind count of training seeds 1 and 2 | 0 | EXP-F-08's hidden controls go on the same sheet |
| EXP-E-02 | Repair log joined to blind calls | 0 | |
| EXP-A-04 | Pair alignment of real renders | 0 | |
| EXP-F-05 | Rival tuning pass | 2 | |
| EXP-F-04 | Equal-compute rival and compute accounting | 2 | |
| EXP-F-09 | Contact-transfer floor | 1 | |
| EXP-F-06 | Apart and unfiltered seeds | 3 | |
| EXP-E-04 | Where the 175 seeds are lost | 1 | |
| EXP-A-03 | C_u diagnostic on CLEVR | 2 | |
| EXP-B-04 | Feynman-Kac with weighted draw, floors, 256 steps, particle sweep | 8 | EXP-A-04; P1-bj's code changes (sent 10:41) |
| EXP-A-05 | Exact split on nonzero-gap toys | 0 | |
| EXP-A-07 | Oracle-layout counterfactual renders | 0.5 | |
| EXP-E-03 | Repair with an area guard | 1 | EXP-E-02 |
| EXP-F-10 | Layout diversity and memorisation | 0 | |
| EXP-H-01 | Attenuation projection toy, exact | 0 | EXP-A-05's code path |
| EXP-A-06 | Curl of the learned expert fields | 0.5 | |
| EXP-B-06 | Step-count sweep at fixed score | 3 | |
| EXP-E-05 | Instance-registry repair | 3 | EXP-E-02 |
| EXP-E-07 | Sequential composition | 1.5 | |
| EXP-E-08 | Counter-free selection signals | 2 | |
| EXP-E-09 | Two-count layout repair on unequal counts | 2 | |
| EXP-F-11 | Training states against sampling states | 1 | |
| EXP-F-13 | Paste-initialised harmonisation baseline | 1 | |
| EXP-H-03 | Clinical joint-data audit | 0 | |
| EXP-B-05 | Annealed empty exponent (ACE) | 1 | |
| EXP-B-08 | Energy-weighted SMC on the exact toys | 0 | |
| EXP-D-06 | Why P1-ac's counts fell (W&B curves) | 0 | |
| EXP-E-06 | Count-aware starting noise | 1 | |
| EXP-F-12 | The empty expert at the denoiser level | 0.5 | |

The charter's decision of 3 December holds: these may run before the outside review is reconciled; nothing below may.

## Needs approval (new training GPU-hours, or waiting on such training)

**Already approved and queued:** EXP-C-02, the copy-of-expert correction (P1-bi), about 15 GPU-hours, approved 3 December
08:53; its full training needs a 24 GB or larger card. **Sampling only, waiting on trainings:** EXP-F-07, the sealed read,
about 3 GPU-hours, once EXP-D-04, EXP-D-05, EXP-F-03 and the development reads land.

**New approval: 16 experiments, about 806 GPU-hours.**

| Priority | Id | Title | GPU-h | Basis in one line |
|---:|---|---|---:|---|
| 1 | EXP-D-04 | Joint model initialised from an expert, 3 seeds | 20 | 3 × 6 h (joint model training, P1-p) plus sampling |
| 1 | EXP-F-03 | Matched-information factorial (joint with centre head; joint gets seeds 1 and 2) | 34 | 5 × 6.4 h plus sampling |
| 1 | EXP-G-05 | Minimum joint set, correction against three joint baselines, 50 to 1,000 scenes, repeated draws | 230 | 14 corrections × 2 h, 54 joint trainings × 3 to 5 h, a 4-training variance block, reads |
| 2 | EXP-D-05 | Joint model pretrained on the pooled lone renders | 28 | 8 h pretraining plus 3 × 6 h fine-tunes |
| 2 | EXP-C-03 | Frozen multiscale expert-feature fusion at 100, 500 and 7,274 | 20 | 5 × about 4 h |
| 2 | EXP-C-05 | Patch-based residual training at 100, 500 and 7,274 | 18 | 7 × about 2.5 h |
| 2 | EXP-G-06 | Centre head on both sides at low data | 30 | 12 × 2.5 h |
| 2 | EXP-G-07 | Interaction-balanced against random subsets | 30 | 12 × 2.5 h |
| 2 | EXP-G-09 | Low-data transfer to unseen count pairs, capped receptive field | 32 | 16 × 2 h |
| 3 | EXP-C-04 | 124M random-initialised and encoder-only copies | 78 | 2 variants × (4 × 6 h + 15 h) |
| 3 | EXP-C-06 | Pairwise interaction function | 12 | 4 × 3 h |
| 3 | EXP-G-08 | Sample amplifier test | 25 | sampling about 6 h plus 6 joint trainings |
| 4 | EXP-B-07 | Two-stage product-sample pretraining (only if EXP-B-04 reads "sampling contributes") | 60 | 45 h of product sampling plus 12 short trainings |
| 4 | EXP-C-07 | Conservative correction | 16 | 4 × 4 h |
| 4 | EXP-H-02 | Projection toy with neural experts | 16 | small experts and 10 corrections |
| 4 | EXP-H-05 | Colored MNIST against DCFM (queued plan, step 79) | 7 | its plan: 4 to 7 GPU-hours |
| 5 | EXP-H-04 | Medical minimum joint set and downstream utility | 150 | rough; not designed until EXP-H-03 lands |

Priority 1 and 2 together are about 442 GPU-hours; priority 3 about 115; priority 4 and 5 about 249. The cost bases are
estimates from the measured trainings named in each row's `gpu_cost_estimate`; small-data trainings are costed at the
16,000-update cap of EXP-G-04's budget rule.

## Ideas not made experiments, and why

Nothing from the five records is dropped silently. Each idea below is either merged into a registered experiment (named) or
set aside with its reason.

| Idea (source) | Disposition | Reason |
|---|---|---|
| Expert-only total-variation bound on the gap (DOC-032 to DOC-040) | rejected as an experiment | MATH-07: vacuous at image scale unless the reference level is near sigma 10; MATH-08's exact identity is kept as a unit test for any gap estimator (EXP-A-05) |
| Deterministic transport correction by a weighted Poisson equation (DOC-092 to DOC-096) | rejected | MATH-14: correct but not cheap in 12,288 dimensions and ill-conditioned exactly where the CLEVR target is near-singular |
| The deep dive's variant E: LoRA or limited trainable layers on an expert copy (DOC-165) | replaced | by the encoder-only copy in EXP-C-04, the published ControlNet shape (LIT-031); LoRA on the experts was tried as count adapters (P1-r, P1-be, P1-bf) |
| Soft, noise-dependent contact, halo and global masks (DOC-137 to DOC-140) | deferred | the hard gate failed (P1-a) and contact-band loss weighting was null on the toy (TOY-L1); waits on EXP-C-05 showing locality helps at low data |
| Perturbation training to mimic composition errors (DOC-236, DOC-237) | deferred | waits on EXP-F-11 showing a train-versus-sample shift worth closing |
| Physically valid augmentation at 50 to 500 scenes: translation, consistent reflection, red-blue swap (DOC-296 to DOC-305) | deferred | first EXP-G-05 must show a low-data gap worth closing; relit renders would be new joint data (DOC-302, DOC-303) |
| Meta-learning across expert pairs (DOC-306 to DOC-311, DOC-418) | deferred | needs several genuinely distinct expert pairs (DOC-310); one red-blue task cannot support it |
| Data-free amortised product sampler (LIT-024, LIT-025) | merged | into EXP-B-07 as an alternative stage-one sampler, behind EXP-B-04 |
| Occlusion-balanced amodal loss (LIT-046) | deferred | two boundary reweightings already ran (P1-as fails, P1-at contact only); revisit if EXP-C-05 shows contact supervision is the low-data bottleneck |
| Conditional-dependence gap from Logical Guidance (LIT-007) | deferred | needs noisy classifiers per level and overlaps P1-bk's classifier |
| More generic attention, transformer branch, cross-attention, width, extra losses, Langevin, classifier guidance (DOC-109, DOC-110, DOC-407, DOC-408) | not reopened | each ran cleanly and showed nothing (history workstreams B and C; owner's 08:41 list) |
| Object-conditioned diffusion and spatial grounding (DOC-133, DOC-134) | not reopened | slots failed twice (P1-y screen only, P1-az); the centre head plus repair is the grounding in use |
| Unseen shapes, lighting and camera (DOC-260, DOC-437 in part) | deferred, stated limitation | the experts never drew them, so testing needs new expert training; EXP-G-09 covers the count-pair shift |
| A second empty model trained with another seed (DOC-263) | deferred | EXP-F-12 reads the empty denoiser first |
| Removing "ceiling" and rewriting the summary's first source of count error (DOC-185, DOC-187, adversarial objection 11) | a writing correction | evidence already in EXP-A-01 and AUD-005; no experiment needed |
| Owed reads of P1-w and P1-y on the 626; blind counts of the paste and the joint model alone (history) | merged | P1-w joins the sealed read only if it enters the recipe; the paste and the joint model alone go on EXP-F-03's single sheet |
| Unadjusted against Metropolis-adjusted Langevin (history) | not reopened | Langevin correctors were null or failed on CLEVR at every setting tried |
| Projection-aware lesion insertion (DOC-363, DOC-364) | merged | into EXP-H-01 and EXP-H-04 |
| Dual-interrelated diffusion precedent (DOC-328) | literature only | cite and compare in writing; no run |
| Progressive Distillation as the origin of product distillation (DOC-101, DOC-315) | corrected | the literature register finds it the wrong precedent; EXP-B-07 cites LIT-009, LIT-073 and LIT-030 instead |
| Reproducibility across card types (history, numbers that disagree, item 11) | stated limitation | the card is recorded in every new read; EXP-B-06's negative control measures the floor once |
| Medical privacy and memorisation checks (DOC-401) | merged | into EXP-H-04 |

