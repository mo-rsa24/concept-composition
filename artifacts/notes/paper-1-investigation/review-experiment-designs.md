# Paper 1: experiment designs from the outside review of the dynamics summary

An outside assistant (ChatGPT) read the [dynamics and shortcomings summary](dynamics-and-shortcomings-summary.md) and
answered with a 90-page discussion and a 44-experiment programme (E01 to E44). This file gives every proposal a verdict
against what the project has already measured, and holds the full design of each experiment worth running. It is a
design file: it carries no run state. The supervisor session builds and runs; results land on the
[supervisor record](../progress/setup/supervisor.md).

Sections are dated in UTC, newest at the bottom.

## Words this uses

| Word | Meaning |
|---|---|
| Plain sum, S | The red expert's guess plus the blue expert's guess minus the empty expert's guess, at one noisy picture |
| First application, δ1 | What the correction network returns when it reads the noisy picture and the three experts' guesses. The one-application guess is D1 = S + δ1 |
| Second application, g2 | What the correction returns when called again at the same noisy picture, with the red and blue guesses each shifted by half of δ1. The two-application guess is D2 = D1 + g2 |
| Late steps | Sampler steps 16 to 31 of 32, noise level σ from about 2.2 down to 0.002 |
| Late weight | The number that multiplies g2 on the late steps. P1-ct uses 1, P1-cz uses 0.5, P1-ck's first arm used 0 |
| 384 screen | The 384 tuning cases. A screen decides whether an idea goes on; it is read with the learned counter and the pixel contact rule |
| 626 | The 626 evaluation cases. A claim needs a blind read here, with the strict contact rule (a visible grey gap means not touching) |
| KID | Kernel inception distance on DINOv2 features, times 1,000, lower is closer to real pictures. Only comparisons inside this project mean anything |
| Verdict words | **holds**: sound and not yet run here. **already done**: an existing experiment answers it. **already registered**: on the master register, not yet run. **running**: a job is answering it. **wrong as stated**: rests on a false premise, with the repair given. **untestable here**: no valid target or data exists. **defer**: sound, waits on a named result |

## 2026-12-05 05:20 UTC: what was checked before any verdict

Seven facts from the code and the records. Each changes at least one verdict below.

**1. The second application never re-runs an expert.** `2-classifier-guidance/scripts/paper1/paper1_interaction.py`,
lines 515 to 527:

```python
d_r, d_b, d_e = expert_guesses(nets, x, sv, labels, labels_blue)        # the experts run once, at x
d = combined(d_r, d_b, d_e, delta(x, sv, step, d_r, d_b, d_e), scale)    # D1 = S + δ1
...
half = (d - plain) / 2
d = d + scale * delta(x, sv, step, d_r + half, d_b + half, d_e)          # D2 = D1 + g2
```

The noisy picture `x` is the same in both calls. What is shifted is the pair of expert guesses handed to the correction,
so that their plain sum equals D1. The review assumed the experts are evaluated again at a shifted picture, and built
three things on that: "re-anchoring" the shifted expert outputs, the idea that the shift leaks through the experts'
near-identity behaviour at low noise, and a compute saving from skipping "expensive expert re-evaluation". None of the
three applies. The second application costs one call of the 9.9-million-weight correction, against three calls of
124-million-weight experts for the first.

**2. The fidelity that late-step control can reach is already known.** P1-ck switched the second application off on the
late steps (late weight 0) under B442 on the 384 screen: KID 429 against 888, a real-against-ours classifier at 0.580
against 0.9975, ghosts 0.8 percent against 9.1 percent, isolated red objects at real's saturation and value, counts
268 against 275, contact (pixel rule) 341 against 356. It failed only its contact limit, by 5 pictures. The untuned
joint model's KID is 416. So any scheme that only reshapes the late second application (by weight, direction, frequency
or place) lands between 429 and 647. The review's "initial target 400" is that ceiling; its "ambitious 250" cannot come
from this family.

**3. The joint model's best of 5 is the default model without autoguidance.** P1-da: 332.7 network calls per picture
against P1-ct's 356.7, counts right 607, strict contact 507. The compute match is in calls, and a call to the correction
is far cheaper than a call to an expert, so the paper should report GPU-seconds beside calls.

**4. 520 and 521 are two blind rounds of the same pictures.** P1-dd (against the tuned joint model) read 520 and 548;
P1-dc (against P1-ct) read 521 and 546. 431 and 442 for B442 are likewise two reads. Nothing needs reconciling beyond
naming the round.

**5. P1-bz's training target is justified.** Each rollout state starts from a real joint scene noised to a level on the
sampler's schedule, runs 1 to 4 Heun steps of the composed sampler without gradient, and the correction is trained to
predict that same scene. The review's worry (an unrelated clean picture assigned to a generated state) does not apply.
It does not differentiate through the steps, so a multi-step loss would be a different experiment.

**6. Three finished trainings have no verdict on the supervisor record.** P1-bo (input perturbation after Ning et al.
2023), P1-bi (the correction as a copy of an expert) and P1-bq (low-rank adapters on a frozen copy) each have a
`done.json` under `/datasets/mmolefe/poe_repair_min/paper1/`. P1-bo's screen exists
(`paper1-p1bo-input-perturb/screen-both-counters/both-counters.md`): on the 384 against B442, counts right 285 against
275 (learned counter) and 276 against 277 (blob counter), a colour with too many objects 65 against 90, contact 359
against 356. Its bar asked +20 counts on both counters, so the judgement is the supervisor's to record. It matters here
because it is the one training change that did not cost contact, which the summary says never happened.

**7. Costs.** P1-cz takes 2.1 seconds per picture on an RTX 3060 (`paper1-p1cz-screen/rows/summary.json`), so one arm
on the 384 screen is about 0.23 GPU-hours and one arm on the 626 about 0.37. The correction in use kept only its best
checkpoint (update 21,750); no earlier snapshot exists, so any design needing "an earlier checkpoint of the same
correction" needs a retrain. P1-bi and P1-bq kept snapshots at 12,000, 24,000, 36,000 and 48,000 updates.

## 2026-12-05 05:20 UTC: verdicts on E01 to E44

Cost is GPU-hours on the batch partition unless marked CPU. "Left to do" names only the part no existing experiment
covers.

### Phase I: measurement

| ID | The proposal in plain words | Verdict | What the project already has | Left to do and cost |
|---|---|---|---|---|
| E01 | Re-run every baseline and reconcile conflicting numbers | already done | Identity checks on every sampler change (384 of 384 rows byte for byte); facts 3 and 4 above answer its open questions | Nothing. Report GPU-seconds beside network calls in the paper |
| E02 | Audit the counter, the contact rule, the KID floor, material and realism reads | already done, one part running | QI1 to QI7, QI12, QI13, the strict blind rule; the KID floor is in P1-dg | One free read: the share of P1-cz pictures with both counts right and contact together, from P1-dd's saved blind calls. CPU |
| E03 | Record every quantity at every sampler evaluation | holds | Nothing on CLEVR; the summary lists it as unknown 8 | Folded into design D1 |

### Phase II: exact toys

| ID | The proposal in plain words | Verdict | What the project already has | Left to do and cost |
|---|---|---|---|---|
| E04 | Gaussian toys with zero and nonzero sampling gap | already done | MATH-03, 04, 05, 16: seven toy families with negative controls to machine precision; P1-bg | Nothing |
| E05 | A toy that shows when count, layout, contact and surface become readable under noise | holds, low value | Nothing equivalent | CPU, about a day of building. It explains; it does not improve a result. Not recommended now |
| E06 | Repeat an exact correction on a toy to see whether even a perfect one overshoots | wrong as stated | The exact correction is a function of the noisy picture alone, so "the exact correction at shifted guesses" is not defined | Repair: design D1 measures the same thing on the trained correction against known clean scenes |
| E07 | Feynman-Kac weighting: step and particle sweeps, then CLEVR | already done on the toys, closed on CLEVR | MATH-10 to 13; every CLEVR particle run collapses to one ancestor by step 18 to 19 (P1-bj, P1-bk); MATH-17 shows exact product sampling can move away from the joint | EXP-B-04 stays on the register. Not a route to better pictures |

### Phase III: measuring the current correction

| ID | The proposal in plain words | Verdict | What the project already has | Left to do and cost |
|---|---|---|---|---|
| E08 | Size of δ1 and g2 against noise level, and how aligned they are | holds | SDXL only | Design D1 |
| E09 | How much of the correction lies outside the span of the experts' guesses | holds, low value | SDXL only; three vectors in 12,288 dimensions make "outside the span" nearly automatic, as the review itself says | Free from D1's cache if wanted. No decision rests on it |
| E10 | Where the correction acts (contact band, bodies, shadow, floor) and at which spatial scale | holds | P1-cm and P1-de acted on the band without measuring energy | Step a of design D3 |
| E11 | Whether the correction is the same across seeds once patches are aligned on the contact | holds, low value now | SDXL only | Defer. It supports a "reusable local rule" claim the paper does not yet make |
| E12 | Same noisy picture, different second-application rules | wrong as stated in two arms, holds in the rest | Fact 1 removes the re-anchor arm and makes "re-evaluate without shifting" identical to doubling | Design D1, with the shift fraction as the one dial |
| E13 | Re-noise finished pictures to see whether the classifier's late jump is damage forming or damage becoming visible | holds, low value | P1-ck answers the causal question directly: switching the late second application off drops the classifier from 0.9975 to 0.580 | About 0.3. Useful only if the paper shows the classifier curve as evidence of timing |
| E14 | Toggle the second application at one step only and follow the picture to the end | holds | QI9 and QI10 tested two wide windows | Design D4 |
| E15 | Inject a small error at one step and watch it grow or shrink | holds, low value now | Nothing | About 1. A general stability study; D4 answers the method question more directly. Defer |
| E16 | Does the picture change with 16, 64 or 128 solver steps at a fixed correction rule? | already registered | EXP-B-06, 3 GPU-hours, not run; MATH-12 shows 32 steps under-correct on a Gaussian toy | Run EXP-B-06 with the schedule written in noise units. Cheap and it removes a reviewer question |
| E17 | Read saved checkpoints of the correction to see whether longer training hurts by drift or by miscalibration | untestable here for the method's correction | Fact 7: one checkpoint was kept | Repair: read P1-cb's later checkpoint at strengths 0.5, 0.75 and 1 (three arms on the 384, 0.7). Tests whether the 21 lost contacts are a strength mismatch |

### Phase IV: changing the sampler without training

| ID | The proposal in plain words | Verdict | What the project already has | Left to do and cost |
|---|---|---|---|---|
| E18 | Is the second application just a stronger first application? | holds in part | Dial probe D1 (30 November) scaled the correction under two applications: contact holds at 1.5, counts fall and colours oversaturate at 2. One application at a raised strength was never run. The compute motive is wrong (fact 1) | Folded into D1 (same picture) and D2 (full sampling) |
| E19 | Sweep the late weight and the step where it starts; try a gate | holds in part | Late weight 1 (P1-ct), 0.5 (P1-cz) and 0 (P1-ck, under B442 and the pixel rule only). Its label-shift and noise-rescaling arms have no evidence behind them here | Design D2 |
| E20 | Split g2 into the part along D1 and the rest; damp only one | holds | Not tried. Bounded by fact 2 | Design D3 |
| E21 | Damp g2 by spatial scale, or damp only its colour part | holds | Not tried. QI8 measured the damage as saturation and brightness in object bodies, which makes the colour split the better-motivated half | Design D3 |
| E22 | Late second application inside a soft halo round the contact | already done | P1-cm's band arm (2 pixels grown by 3) and P1-de (full weight in the band, half elsewhere): contact did not come back, ghosts doubled | Nothing |
| E23 | Keep only the in-span or only the out-of-span part of the correction | holds, low value | Not tried | Defer behind D3; same machinery, weaker motive |
| E24 | Autoguidance for the composed method | running in part | P1-di guides each expert with its own 250-kimg snapshot. The variant that guides the correction with a weaker correction has no weak checkpoint to use (fact 7) | Wait for P1-di |
| E25 | Compose the bigger experts; isolate the empty expert's error | holds, low expected gain | P1-bb: bigger experts do not count measurably better alone. P1-dh: 21 to 29 percent closer to their own training pictures. QI7: the experts are not the colour bottleneck | A swap without retraining is about 0.5, but the correction was trained on the small experts' guesses. EXP-D-08 stays deferred |
| E26 | Make the remove and add edits check contact as well as counts | holds in part | P1-ct's look-ahead checks counts only; P1-db (add with look-ahead) missed its bar by 3 | One arm: P1-cz's look-ahead also refuses an edit that breaks an existing contact. About 0.5. Small expected gain (contact +3 to +8 of 626) |
| E27 | Assemble the winners and ablate each | defer | Nothing to assemble yet | After D2 and D3 |

### Phase V: training

| ID | The proposal in plain words | Verdict | What the project already has | Left to do and cost |
|---|---|---|---|---|
| E28 | On an exact toy, train the correction on the sampler's own states with the exact answer as target | holds, defer | P1-bz is the direct CLEVR test and reads in about three days | Run only if P1-bz comes back unclear. CPU |
| E29 | Train with perturbed inputs | already done for the isotropic kind | P1-bo, finished, verdict not yet recorded (fact 6) | Structured perturbations wait on P1-bo's verdict |
| E30 | Audit what P1-bz trains on | already done | Fact 5 | Nothing |
| E31 | A loss on where the picture is after 2 to 4 sampler steps | defer | P1-bz uses such states without differentiating through them; P1-ca is a different thing | After P1-bz |
| E32 | A small second network trained to predict what the first correction still gets wrong | wrong as stated | On noised real scenes the first correction already minimises that same loss with the same inputs, so the expected remaining error is near zero there. The failures are on sampler states | Repair: train it on P1-bz's rollout states. That is P1-bz with a second head. Defer behind P1-bz |
| E33 | Separate output heads for layout, interaction and surface, mixed by noise level | defer | Attention, transformers, slots, depth and mask heads all failed to beat the small convolutional correction | Only if D4 shows the stages need different signals |
| E34 | A small adapter that reads the frozen experts' internal features | already registered | EXP-C-03 (20 GPU-hours). P1-bi and P1-bq are the nearest evidence and are unread | After P1-bi's verdict and design D5 |
| E35 | An explicit graph over detected objects | defer | Slots and token adapters failed (P1-az, CT7) | Not recommended |
| E36 | Distil the winning sampler into one pass; learn the sampling gap from product samples | defer; second half untestable here | The product cannot be sampled reliably on CLEVR (E07) | First half only if the method becomes too slow to report |

### Phase VI: the paper's central claim

| ID | The proposal in plain words | Verdict | What the project already has | Left to do and cost |
|---|---|---|---|---|
| E37 | Train the correction and the joint model on 100 and on 500 joint scenes | already registered, not run | EXP-G-04 fixed the target, the metric, the budget and the nested subsets on 3 December. EXP-G-05 (230 GPU-hours) waits for the owner. P1-ba has the correction at 1,500 and 3,000 scenes: contact 510 and 534 of 626, counts 213 and 301 | Design D5: the four-run pilot inside that protocol |
| E38 | The full curve from 50 to 6,546 scenes | already registered | EXP-G-05 | After D5 |
| E39 | Choose the scenes for interaction coverage; train on patches | already registered | EXP-G-07, EXP-C-05 | After D5 |
| E40 | Joint models pretrained on the lone pictures or started from an expert | already registered | EXP-D-04, EXP-D-05; both are baselines inside EXP-G-05 | After D5 |
| E41 | Give the joint model the same centre supervision and repair | already registered | EXP-G-06, EXP-F-03 | After D5 |
| E42 | Unequal counts, new layouts, memorisation checks | already registered in part | EXP-G-09; nearest-neighbour checks are not registered | Add a nearest-training-scene read to D5's outputs |
| E43 | A fresh sealed set, read once | already registered | EXP-F-07 | Last |

### Phase VII: the medical bridge

| ID | The proposal in plain words | Verdict | What the project already has | Left to do and cost |
|---|---|---|---|---|
| E44 | A toy where shapes overlap by attenuation, as tissue does on a film | defer | Outside Paper 1's present scope | The owner's call on scope |

### Points the review makes outside its numbered list

| Point | Verdict |
|---|---|
| Counts, contact and fidelity are not interchangeable | holds; the project's tables already report them apart |
| The ideal correction applied once is already the joint denoiser, so a gain from applying it twice means the learned one is too weak, mis-aimed, or being used as guidance | holds, and it is the reason for D1 |
| "Two applications" should not be called a fixed-point iteration | wrong as stated. The code is the iteration c ← c + δ(x; guesses shifted by c), whose fixed point is a shift at which the correction returns zero. Whether the trained correction has such a point is D1's free read at shift fractions 0.5 and 1 |
| A p value of 0.17 does not show the two methods are level on contact | holds; the paper should give a margin and an interval |
| A fresh sealed confirmation set | holds; EXP-F-07 |
| KID alone should not define fidelity | holds; QI4, QI6 and the ghost read already sit beside it |
| The experts may still contribute count errors, because the counter is validated on clean renders only | holds; the claim to keep is "composition adds count errors", as P1-bh shows |

## 2026-12-05 05:20 UTC: designs proposed for the owner's keep

Five designs, in the order they should run. None is approved yet. Each bar is written here, before any result.

### D1: what the second application adds, at the same noisy picture

**Question.** When the correction is called a second time, does it return more of the same (a stronger first
application), or something different, and does it move the guess towards the true scene or away from it?

**Why it exists.** Contact needs the second application and colour is damaged by it. If the second application is only
extra strength, then a strength schedule replaces it and the damage is an overshoot. If it carries a different signal,
D3 has something to separate. Every later design depends on which.

**What is run.** No sampling. 96 held-out real joint scenes from `validation-300.txt` (32 per count), each noised once
at the sampler's 32 noise levels: 3,072 states with the true scene known. At each state compute S, δ1, and g2 at shift
fractions 0, 0.25, 0.5 (the code's value) and 1 of δ1. Then the same reads, without a true scene, on the saved states of
96 P1-cz screen trajectories.

**The comparison.** Only the shift fraction changes. At fraction 0 the second call has the first call's inputs, so
g2 must equal δ1 exactly; that is the identity check.

**Reads, per noise level.** The ratio of the size of g2 to δ1. The cosine between them. The share of g2 that the best
single multiple of δ1 leaves unexplained. The error to the true scene of D1, of D2, and of S + 1.5 δ1 and S + 2 δ1. The
change in median saturation and brightness that g2 makes inside object bodies (renderer masks, at least 3 pixels from
the other colour).

**Decision rule, fixed now.** "More of the same" if the cosine is at least 0.9 and the unexplained share at most 0.3 on
at least 24 of the 32 levels. "A different signal late" if the cosine is at most 0.6 on at least 8 of the 16 late
levels. Anything else is "mixed", reported per level.

**Prediction.** More of the same on the early levels (cosine above 0.9 for σ above 3.8). Mixed late, with cosine 0.6 to
0.85. On real noised scenes D2's error to the true scene is higher than D1's at every level with σ at most 1.2, and
g2 raises body brightness there. A surprise would be D2 closer to the true scene than D1 late, which would mean the
first application is too weak on real states, and the damage in sampling comes from the states, not from the rule.

**Cost.** 3,072 states times 3 expert calls and 5 correction calls, twice: under 0.3 GPU-hours. One file of per-level
numbers and one figure (the four reads against σ).

**Studies.** All three stages; the correction and the summation. Run kind: measurement, changes no claim.
Source: Ahn et al., Correction Training (arXiv 2610.14136), for repeated application; Karras et al., EDM, for the
denoiser form.

### D2: the late weight under P1-ct, read blind

**Question.** How much contact does the late second application really buy, by the strict blind rule the paper now
uses, and is there a late weight below 0.5 that keeps the contact claim and gains most of the fidelity?

**Why it exists.** Fact 2: late weight 0 gave KID 429 and real-looking colour, and was closed for 5 pictures of contact
on the pixel rule under B442. Since then the sampler changed (P1-ct) and the contact read changed (strict blind, after
QI13 showed the pixel rule and reviewers disagree in both directions). Only 0.5 and 1 have been read under P1-ct, and
only 0.5 and 1 have been read blind. This is a sensitivity sweep round the adopted method. It does not reopen P1-ck's
bar, which stays failed as written.

**The comparison.** P1-cz with the late weight at 0, 0.25, 0.5 (the reference, read in the same run) and 0.75. Nothing
else changes. A fifth arm, set by D1: if D1 says "more of the same", one application everywhere with the correction's
strength raised on steps 0 to 15 to match the two-application size measured in D1.

**Identity.** Late weight 0.5 equals P1-cz's 384 screen rows byte for byte.

**Screen, 384 cases.** An arm goes to the blind round if its KID is at least 20 percent below the reference's with 95
percent intervals apart, its ghost share is at most 0.02, and its counts right (learned counter) are not more than 10
below the reference's. Pixel contact is reported and not judged, for the reason above.

**Blind round, 626 cases, the lowest-KID arm that passed.** Strict contact rule, 8 times enlargement, renderer-known
calibration pictures, as P1-cy. **Pass:** counts right at least 510 (P1-cz's 520 minus 10) and contact at least 538
(548 minus 10, which stays above the tuned joint model's 537). **Null:** no arm passes the screen. **Fail:** contact
below 528. **Inconclusive:** contact 528 to 537; the arm is then reported as a trade and P1-cz stays.

**Prediction.** Late weight 0: KID 430 to 480, counts within 10, blind contact 530 to 542, so near the line. Late
weight 0.25: KID 520 to 570, which may miss the 20 percent screen. The blind contact loss is smaller than the pixel rule
suggests, because part of the pixel-rule contact from the late second application is brighter, larger-looking objects.

**Cost.** Three or four new arms on the 384 (0.9 GPU-hours), one blind arm on the 626 (0.4), 16 reviewer lists.

**Studies.** Late stage; the correction's second application. Run kind: robustness and sensitivity (group 8), then a
claim-testing blind round. Source: Kynkäänniemi et al., guidance in a limited interval (NeurIPS 2024).

### D3: which part of the late second application carries the colour damage

**Question.** Can the part of g2 that brightens and saturates object bodies be removed while the rest, at full weight,
keeps contact?

**Why it exists.** P1-cz halves all of g2 late. If the damage sits in one identifiable part, removing that part alone
should give late-weight-0 colour with late-weight-1 contact.

**Step a, a free read on D1's cache.** For the 16 late levels, split g2 inside object bodies three ways: along D1
against across it (the review's projection, after Sadat et al.); brightness (the per-pixel mean over the three colour
channels) against colour; and bodies against a 3-pixel boundary band against floor. **Rule, fixed now:** step b removes
the one component that holds at least 60 percent of g2's energy inside bodies. If no component does, D3 stops there as a
null: the damage is not separable along these directions.

**Step b, sampling on the 384.** Reference: P1-cz. Arm i: late g2 at weight 1 with that component removed. Arm ii, the
control: all of late g2 scaled down to the same size, picture by picture, as arm i's. The control separates "this
direction is the harmful one" from "any smaller g2 is better".

**Bar.** Arm i passes if its KID is at least 20 percent below P1-cz's with intervals apart, its pixel contact is at
least 341 (P1-cz's 346 minus 5), its counts are within 10, and its KID is below arm ii's with intervals apart. **Null
for the mechanism:** arm i and arm ii overlap; only size matters and the answer is D2's. **Fail:** contact below 336.

**Prediction.** Brightness holds most of the body energy. Arm i reaches KID 480 to 540 with contact within 5. An even
chance that it beats the size-matched control.

**Cost.** Step a is free. Step b is two arms, 0.5 GPU-hours. A pass goes to a blind round on the 626 under D2's bar.

**Studies.** Late stage; the correction. Run kind: tries a new idea (group 2). Source: Sadat et al., Eliminating
Oversaturation and Artifacts of High Guidance Scales (ICLR 2025). This is an adaptation to a learned correction, not
their method.

### D4: which single steps make contact and which make the colour damage

**Question.** At which steps does one second application change the finished picture's contact, and at which its colour?

**Why it exists.** Unknown 2 of the summary: contact needs the second application, yet restoring it at the join pixels
late brings nothing back (P1-de). The two wide windows tested so far cannot say whether contact is made by a few steps
or by many small pushes. The answer sets which steps keep weight 1, and it is the paper's figure for "early, middle,
late".

**The comparison.** Two bases, 96 screen cases (32 per count), same starting noise. Base A: one application at every
step; add the second application at one step only. Base B: P1-ct's two applications at every step; remove the second at
one step only. Steps 0, 5, 10, 14, 16, 18, 19, 21, 25, 29, 31. Repair on, as in the method, with the repair's edits
logged so a changed edit is not mistaken for a changed correction.

**Reads.** Per step: the number of the 96 pictures whose contact (pixel rule), counts (learned counter), ghost flag and
body saturation and brightness differ from the base's.

**Prediction.** No single step changes contact in more than 3 of 96 pictures in either direction: contact is the sum of
many early pushes. Body brightness moves only for steps 16 to 25, and by roughly equal amounts per step. A surprise
would be one step (most likely 10 to 14) that alone moves contact in 8 or more pictures.

**Decision use.** If contact is spread over steps 0 to 15 and colour over 16 to 25, the method's schedule is confirmed
and D2 is the remaining lever. If a late step carries contact, D2's sweep gets a second switch point.

**Cost.** 22 arms and 2 bases on 96 pictures at 2.1 seconds: 1.4 GPU-hours.

**Studies.** All three stages; the correction, and training against sampling through base A. Run kind: measurement
feeding a figure. Source: Li and Chen, Critical Windows (ICML 2024).

### D5: the minimum joint set pilot, 100 and 500 scenes

**Question.** With 100 or 500 joint scenes, does the correction on frozen experts reach more of the full-data joint
model's success than a joint model trained on the same scenes?

**Why it exists.** It is the paper's claim and no run has tested it. The review is right that it should not wait for the
fidelity work.

**What is already fixed.** Everything except the go-ahead: the
[minimum joint set protocol](protocols/G-04-minimum-joint-set-protocol.md) fixed the metric (both counts right by the
learned counter and contact by the pixel rule, single try, no repair), the target (0.9 times the full-data joint
model's value), the budget (corrections up to 16,000 updates, joint models up to 2 million images, the checkpoint with
the lowest loss on a fixed 300 validation scenes) and the nested subsets. The pilot uses the protocol's subsets
`d0-n100` and `d0-n500`, which keep the pack's count shares (11, 35 and 54 scenes at 100). The review's 34, 33, 33
split and its 6,000-update budget are not used: the protocol was written first.

**The comparison.** Four trainings: the correction (with its centre head, as the method) and the joint model from
scratch, each at 100 and at 500 scenes. Within a size, only the model differs. The full-data joint model under the same
budget rule is the fifth run the protocol needs for its target.

**Reads.** The protocol's metric on the 384 and the 626, counts and contact apart, KID on the 384, and for every model
the distance from each of 384 generated pictures to its nearest training scene (to tell a learned rule from copied
scenes).

**Bar.** **Supports the claim:** at 100 or at 500 scenes the correction's metric is higher than the joint model's by at
least 0.05 (31 of 626 pictures), paired McNemar p below 0.05. **Null:** the difference is inside 0.05 at both sizes.
**Against the claim:** the joint model leads by 0.05 or more at both sizes. One draw cannot give the efficiency ratio;
that needs EXP-G-05's three draws.

**Prediction.** At 100 scenes the joint model memorises (nearest-scene distances near zero) and scores under 0.15; the
correction scores 0.25 to 0.40, mostly from contact, since contact was already 510 of 626 at 1,500 scenes. At 500 the
gap narrows but stays above 0.05. A surprise would be the joint model level at 500.

**Cost.** Two corrections at up to 16,000 updates (about 2 GPU-hours each at the measured 5.95 hours per 48,000
updates), three joint models at 6.4 GPU-hours each, reads about 1: about 24 GPU-hours, one tenth of EXP-G-05.

**Studies.** The whole system; training. Run kind: tests the hypothesis (group 1). It needs the owner's approval as a
first slice of EXP-G-05.

## 2026-12-05 05:19 UTC: the owner keeps D1, D2 and D5

| Design | Status | Order |
|---|---|---|
| D1: what the second application adds, at the same noisy picture | approved for running | first; D2's fifth arm reads its result |
| D2: the late weight under P1-ct, read blind | approved for running | after D1's decision rule is read |
| D5: the minimum joint set pilot, 100 and 500 scenes | approved for running, as the first slice of EXP-G-05 under the EXP-G-04 protocol | independent of D1 and D2; starts when places free |
| D3: which part of the late second application carries the colour damage | not kept; its step a is a free read on D1's cache | open |
| D4: which single steps make contact and which make the colour damage | not kept | open |

The bars, predictions and identity checks of D1, D2 and D5 are the ones written in their sections above, and are fixed
from this entry on.
