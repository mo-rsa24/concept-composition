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

A third family separates one harmful step from many small ones: base A with the second application switched on for
steps 16 to k, for k = 18, 21, 25 and 31. If body brightness rises in proportion to the number of late steps, the damage
is a small bias added at every step. If most of it arrives between two neighbouring values of k, one stretch of steps
makes it.

**Reads.** Per step: the number of the 96 pictures whose contact (pixel rule), counts (learned counter), ghost flag and
body saturation and brightness differ from the base's.

**Prediction.** No single step changes contact in more than 3 of 96 pictures in either direction: contact is the sum of
many early pushes. Body brightness moves only for steps 16 to 25, and by roughly equal amounts per step. A surprise
would be one step (most likely 10 to 14) that alone moves contact in 8 or more pictures.

**Decision use.** If contact is spread over steps 0 to 15 and colour over 16 to 25, the method's schedule is confirmed
and D2 is the remaining lever. If a late step carries contact, D2's sweep gets a second switch point.

**Cost.** 26 arms and 2 bases on 96 pictures at 2.1 seconds: 1.6 GPU-hours.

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

## 2026-12-05 05:25 UTC: the review's Questions 3, 4 and 5, item by item

The owner asked about three of the review's discussion questions. Each of their experiments is listed with the E row it
became in the review's own programme, its verdict, and what it would take. Two checks made for this section change a
verdict.

**Check 1: the classifier curve the review reads is not built from sampler states.** P1-cj's first classifier was
trained on the sampler's own saved states and memorised its 921 training seeds (held-out balanced accuracy 0.50). By a
rule written before training it was replaced. The curve in the summary (about 0.6 up to step 16, 0.83 at step 19, 0.96
at step 21) comes from the replacement, whose generated example for step i is a later state of the same trajectory
(noise level at most half of step i's) topped up with fresh noise (`paper1_methodc_push.py`, option
`--fake-source renoised`; `paper1-p1cj-cls-renoised/train.json`). A second replacement, built from finished pictures
with fresh noise (`--fake-source final`, saved at `paper1-p1cj-cls-final/`), scored 0.598 over steps 4 to 24. So the
review's "missing control" (re-noise finished pictures) is close to what was already trained, and its worry is right
in a stronger form than it stated: the existing curve cannot date when the damage forms, because it never looked at a
true sampler state at the early steps.

**Check 2: the longer-training control has two saved checkpoints.** `paper1-p1cb-control/` holds `interaction.pt`
(lowest validation loss) and `interaction-final.pt`. On the 384 under B442's sampler it reads counts 272, contact 335
(B442: 275 and 356), a colour with too many objects 52 against 80, too few 56 against 19.

### Question 3: is the late fake look caused by small errors adding up?

| Review item | What it asks | Verdict | What the project has, and what is left |
|---|---|---|---|
| 4.1 Re-noise finished pictures (E13) | Does the classifier's late jump date the damage, or only the moment noise stops hiding it? | already done in part | Check 1. Left: the per-step curve of the saved `final` classifier beside the `renoised` one, a read of two saved networks on saved states, under 0.1 GPU-hours. The causal answer does not need a classifier: P1-ck switched the late second application off and the finished pictures went from 0.9975 to 0.580 |
| 4.2 The linearised error equation | Final error is each step's error carried forward by the later steps | holds as framing | Nothing to run. D4 measures the carried-forward effect directly |
| 4.3 Branch at one step (E14), and ACC-01 | Change one second application and follow the picture to the end | holds | Design D4, drafted above, not yet kept |
| 4.4 ACC-02: second application over growing windows | Bias at every step, or one harmful stretch? | holds | Added to D4 as its third family (steps 16 to k) |
| 4.4 ACC-03: inject a small error and watch it grow (E15) | Do later steps amplify or damp a deviation? | holds, covered | Design D6 below is the same experiment with noise as the injected error, read per property |
| 4.4 ACC-04: 16, 64, 128 solver steps (E16) | Is it the size of the solver's steps? | already registered | EXP-B-06, 3 GPU-hours. The review's two conditions are right and should be added to that row: the schedule in noise units, and the repair switched off for the convergence read |
| 4.5 A loss on the picture several steps later (E31) | Train for the consequence of a guess, by differentiating through 2 to 4 steps | defer | P1-bz uses such states without the gradient and reads in about three days. A teacher from the joint model would spend the data the paper claims to save, so it can only be a diagnostic |

### Question 4: what is decided early and what late?

| Review item | What it asks | Verdict | What the project has, and what is left |
|---|---|---|---|
| Decision time, observability time, refinement time | Three different clocks for one property | holds | The project has only the third (when a property reads correctly on the guess). D6 measures the first |
| 5.1 A: restart a trajectory at step k with fresh noise | When does each property stop changing? | holds, new | Design D6 below |
| 5.1 B: renders that differ in one scene variable, noised alike (E05) | At which noise level can the two be told apart at all? | holds, low value | On the coloured-shape toy it is exact and CPU only. On CLEVR it needs new renders of matched pairs, and whether the renderer runs on this cluster is not written in `environment/`: an open question for the owner. It bounds what any method could decide at a step; it improves no number |
| 5.2 Three corrections for layout, interaction and surface (E33) | A network per stage | defer | The review itself says to test with the current correction first. Only D6 and D4 can show the stages need different signals |
| 5.3 Split the correction by spatial scale (E21) | Is the late damage broad colour, edges or fine detail? | holds | Step a of design D3, a free read on D1's cache |
| 5.4 Autoguidance, three variants (E24) | Guide with a weaker version | one running, one opened by D5, one waits | Guiding each expert: P1-di, running. Guiding the correction with a weaker correction was blocked for want of a weaker checkpoint; D5's corrections trained on 100 and 500 scenes are weaker versions of the same network, so this variant becomes a sampling-only experiment once D5 finishes. Restricting guidance to a noise interval waits on P1-di's first read |

### Question 5: does exposure bias predict the contact lost to extra training, and will rollout training fix it?

The review's own answer to the first half is no, and the record agrees: exposure bias predicts worse behaviour on
sampler states, not specifically objects moving apart. The measured change is specific (too many 80 to 52, too few 19 to
56, contact down 21), which reads as the longer-trained correction removing more than it should.

| Review item | What it asks | Verdict | What the project has, and what is left |
|---|---|---|---|
| 6.3 Six rival explanations for the contact loss | Exposure bias, overfitting, growing strength, averaging, strength mismatch, the centre head | holds in part | Two of the six are cheap to test with what is saved: growing strength and strength mismatch (design D7 below). Overfitting needs a held-out loss per noise level, which `paper1-p1cb-control/updates.jsonl` may already hold |
| 6.4 Read every saved checkpoint (E17) | Loss, strength and contact against training updates | untestable for the method's correction, testable for the control | One checkpoint of the method's correction was kept. The control kept two (check 2); D7 uses them |
| 6.5 A: exact-answer rollout training on a toy (E28) | Does training on visited states work when the target is exactly right? | defer | Only if P1-bz reads unclear |
| 6.5 B: structured perturbations (E29) | Train to recover from ghosts, shifts, colour drift | defer | P1-bo (plain input perturbation) is finished and unjudged; its screen shows contact kept. Structured kinds follow its verdict |
| 6.5 C: the joint model as teacher on sampler states | A target at any state | holds as a diagnostic only | Spends the joint data the claim is about. Not for the method |
| 6.5 D: a second network for what the first leaves wrong (E32) | A dedicated second stage | wrong as stated | On noised real scenes the first correction already minimises that loss; the leftover exists only on sampler states. Becomes P1-bz with a second head |
| 6.6 How to read P1-bz | Five outcomes and what each means | holds | P1-bz's bar is already fixed. The review's third row needs one extra number the launcher should save: the loss on rollout states before and after |

### D6: when each property of the picture is fixed

**Question.** At which sampler step do the counts, the positions, the contact and the surface look stop changing, for
the composed method and for the joint model?

**Why it exists.** Every stage claim in the paper so far is about when a property reads correctly on the guess. None
says when it can still be changed, which is what decides where a fix can act: a count repair at step 14 is too late if
counts are fixed by step 10, and a late colour fix is safe only if contact is fixed before it. This is the forward and
backward experiment of Sclocchi et al. (PNAS 2025), with Li and Chen's critical windows (ICML 2024) as the reading.

**What is run.** 96 screen cases (32 per count). For each fork step k in 5, 10, 14, 18, 21 and 25: take the state at
step k, add fresh Gaussian noise that returns it to the noise level of step k minus 2, and finish the sampler from
there. Four noise draws per case and step. The floor is four fully fresh samples per case (fork at step 0).

**The comparison.** Row 1, P1-cz: only the fork step changes. Row 2, the default joint model under the same forks: the
model differs, the forks are the same. Row 2 says whether composition decides later than a model trained on joint
scenes.

**Identity.** A fork with no added noise from the saved state at step k reproduces the reference picture exactly.

**Reads.** Per fork step, the share of continuations whose property equals the reference picture's: red count, blue
count (learned counter), contact (pixel rule), every object centre within 3 pixels, and median body brightness within
0.02. The repair's edits are logged per continuation.

**Rule, fixed now.** A property counts as fixed at the first fork step where agreement is at least 0.9 and stays there.

**Prediction.** Counts are fixed by step 14, contact by step 18, body brightness not before step 25. The joint model
fixes counts and contact one fork step earlier than P1-cz. A surprise would be contact fixed before counts, or
brightness fixed by step 18, which would mean the late second application changes a surface that is already settled.

**Cost.** 384 continuations per fork step, each a part of a trajectory: about 4.5 full passes of 384 pictures at 2.1
seconds, 1.0 GPU-hours for P1-cz, about 0.3 for the joint model.

**Studies.** All three stages; the sampler, and composition against the joint model. Run kind: measurement feeding the
paper's dynamics figure.

### D7: is the contact lost to longer training a matter of strength?

**Question.** Does the longer-trained correction lose contact because it is stronger or weaker than the sampler's
two-application rule was set for, so that a rescale brings contact back?

**Why it exists.** It separates two of the review's six explanations from the other four at almost no cost. If a
rescale restores contact, longer training is usable and the paper's training-length story changes. If it does not, the
loss is in what was learned, and P1-bz is the right test.

**Step a, a free read on D1's states.** The size of the first application for `paper1-p1cb-control/interaction.pt`
against the method's correction, per noise level.

**Step b, sampling on the 384 under B442's sampler.** The control's correction at strength 0.75, 1 (the existing
rows, the reference) and 1.25. Only the strength changes.

**Bar.** **Strength explains it:** some strength reaches contact at least 346 (B442's 356 minus 10) with counts at
least 262. **Null:** contact at most 340 at every strength. Between the two is inconclusive.

**Prediction.** Null. The base correction's contact was flat between strength 1 and 1.5 in the dial probe of 30
November, so contact is not sensitive to strength in this range.

**Cost.** Two new arms on the 384, about 0.5 GPU-hours.

**Studies.** Training against sampling; the correction. Run kind: measurement.

### What this section recommends

D4 (with its third family) and D6 together answer Questions 3 and 4 for about 2.9 GPU-hours and give the paper its
early, middle and late figure. D7 answers the testable part of Question 5 for 0.5. The training proposals in Question 5
wait for P1-bz. None of these three designs is approved.

## 2026-12-05 05:29 UTC: the sampler as the thing that changes

The owner asked why every design keeps the one sampler (32 deterministic Heun steps), when a different sampler could
answer the questions directly. It can, and three of the review's questions are sampler questions in disguise.

### What the record holds on samplers

| Sampler | Where it was run | What came back |
|---|---|---|
| Langevin corrector after each Heun step (`paper1_interaction.py`, options `--corrector-steps`, `--corrector-size`) | Squares toy, 27 November | The correction's clean touching pairs rose from 0.895 to 0.996 of 256 at 20 corrector steps per noise level |
| The same corrector | CLEVR, an early correction trained on 1,599 scenes, 626 cases, 27 November | Contact 501 with no corrector, 492 at 5 steps, 483 at 20; mostly-purple pictures 27, 20, 22. Read on contact only: KID, colour and ghosts were never read. A step-size sweep was launched on 28 November and its outcome was not reopened for this section |
| Particles with Feynman-Kac weights | CLEVR | Every run collapses to one ancestor by step 18 to 19 (P1-bj, P1-bk) |
| Fresh noise inside the Heun steps, restarts, other step counts | Nowhere | EXP-B-06 (step counts) is registered and not run |

So the corrector has never been run on the method in use, and no stochastic sampler has been read on picture quality.

### Which sampler answers which question

| Question | Sampler change | What each outcome means |
|---|---|---|
| Question 3: do small errors add up? | Fresh noise added at each late step and removed again by the next step (the stochastic sampler of Karras et al., EDM, 2022), and restarts that jump back up in noise and descend again (Xu et al., Restart Sampling, NeurIPS 2023). Both are known to wash out error carried in the state | The fake look fades: it was carried in the state. It stays: the composed guess itself is biased at those steps, and only changing the guess (D2, D3) can help |
| Question 2: is the second application a crude repeat of something principled? | One application everywhere, plus corrector steps at the same noise level. A corrector step re-runs the experts at the moved picture, which is what the review wrongly assumed the second application does | Contact returns without the colour damage: the second application was standing in for a corrector. Contact does not return: it does something a corrector does not |
| Question 4: when is a property fixed? | D6's forks are single restarts. A stochastic sampler makes the same read at every step at once | Already covered by D6 |
| Numerical error | 16, 64 and 128 steps | EXP-B-06 |

### D8: fresh noise late, and a corrector in place of the second application

**Question.** Does the late fake look survive a sampler that washes out carried error, and can corrector steps give
contact without the second application?

**The comparison.** Reference: P1-cz, read in the same run. Each arm changes the sampler only.

| Arm | Change |
|---|---|
| 1 | Fresh noise at steps 16 to 31, raising the noise level by 10 percent before each step |
| 2 | The same at 30 percent |
| 3 | One restart: from step 25 back up to the noise level of step 21 (0.4), then down again |
| 4 | Three such restarts |
| 5 | One application at every step, plus 2 corrector steps per noise level on steps 0 to 15, step size 0.05 of the noise variance (the toy's value) |
| 6 | Arm 5 with step size 0.01 |

Restarts sit after step 18 so the remove edit is not triggered twice. Arms 5 and 6 are also compared with one
application and no corrector, taken from D4's base A.

**Identity.** Noise 0, zero restarts and zero corrector steps each reproduce P1-cz's 384 rows byte for byte.

**Screen, 384 cases, the bar of D2.** An arm passes if its KID is at least 20 percent below the reference's with 95
percent intervals apart, ghosts at most 0.02, counts (learned counter) not more than 10 below. Pixel contact is
reported. **For Question 3, fixed now:** "carried in the state" if arm 2 or arm 4 passes; "in the guess" if neither
lowers KID by 10 percent. **For Question 2:** "a corrector can replace it" if arm 5 or 6 has pixel contact at least 341
and body brightness within 0.02 of real pictures; "it cannot" if contact is below 320 in both.

**Prediction.** In the guess: arms 1 to 4 lower KID by under 10 percent, because P1-ck showed the damage follows the
late second application step by step. Arms 5 and 6 do not reach 341; the early CLEVR read lost contact under the
corrector. A pass on either question would be a surprise and would change the method: a restart costs under 20 percent
more calls, while a corrector step costs three expert calls.

**Cost.** Six arms on the 384. Arms 1 to 3 cost one pass each, arm 4 about 1.6, arms 5 and 6 about 1.9 each:
about 8.4 passes at 0.23 GPU-hours, 1.9 GPU-hours.

**Studies.** Late stage for arms 1 to 4, early and middle for arms 5 and 6; the sampler, and training against sampling.
Run kind: tries a new idea (group 2).

**What it does not cover.** A corrector that samples the product of the experts exactly is not a goal: on CLEVR the
exact product can move away from the joint scenes (MATH-17). Here the corrector runs on the composed guess with the
learned correction in it.

This design is proposed, not approved.

## 2026-12-05 05:33 UTC: the owner keeps D4, D6 and D8

| Design | Status | Order |
|---|---|---|
| D4: which single steps make contact and which make the colour damage, with its third family (second application on steps 16 to k) | approved for running | its base A also serves D8's arms 5 and 6, so it runs before or with D8 |
| D6: when each property of the picture is fixed | approved for running | independent |
| D8: fresh noise late, and a corrector in place of the second application | approved for running | after D4's base A exists |
| D3: which part of the late second application carries the colour damage | open | step a is a free read on D1's cache |
| D7: is the contact lost to longer training a matter of strength? | open | |

The bars, rules, predictions and identity checks of D4, D6 and D8 are the ones written in their sections above, and are
fixed from this entry on.

## 2026-12-05 05:34 UTC: the overall prediction for the six approved designs, written before any of them has run

The owner asked what the six approved designs (D1, D2, D4, D5, D6, D8) are likely to do to the results. Each design
carries its own prediction; this is the sum of them, with a rough chance on each line.

| Result | Now (P1-cz) | Predicted after the six designs | Chance | Where it comes from |
|---|---|---|---|---|
| Picture quality, KID times 1,000 on the 384 | 647 | 430 to 480 | 0.7 | D2 at late weight 0; P1-ck measured 429 under the older sampler |
| KID below 400 | | not from these designs | 0.15 | The untuned joint model is at 416 and the tuned one at 113; closing that needs autoguidance (P1-di) |
| Counts right of 626, blind | 520 | 510 to 525, no gain | 0.85 | No approved design acts on counts |
| Contact of 626, strict blind rule | 548 | 530 to 545, held or slightly lower | 0.55 that it stays at 538 or above | D2 trades a little contact for quality |
| Oversaturated and too-bright object bodies | present | gone, if late weight 0 passes | 0.8 | P1-ck brought isolated red objects to real pictures' saturation and brightness |
| Flat, matte-looking surfaces where metal should shine | present | improved | 0.6 | P1-ck's real-against-ours classifier fell from 0.9975 to 0.580; the material read alone was not separated out |
| Ghost objects | 0.5 percent | unchanged | 0.9 | Already at the floor |
| The correction beats a joint model trained on the same 100 scenes | untested | yes | 0.75 | D5 |
| The same at 500 scenes | untested | yes, by a smaller margin | 0.55 | D5 |
| Fresh noise or restarts remove the fake look | untested | no | 0.7 | D8; the damage follows the late second application step by step |
| Corrector steps replace the second application | untested | no | 0.75 | D8; the early CLEVR read lost contact under the corrector |

D1, D4 and D6 are measurements. They change no headline number; they supply the paper's account of the early, middle
and late stages and decide what is tried next.

## 2026-12-05 05:40 UTC: the owner's target, and the route to it from the literature

**The target, in the owner's words.** Counts right and contact each between 600 and 610 of the 626 evaluation cases,
oversaturated and too-bright colour gone, metal that shines clearly more often, and the correction ahead of a joint
model trained on the same 100 scenes.

### Where the method already stands against that target

| Version | Counts right of 626, blind | Contact of 626, blind | Colour | Network calls per picture |
|---|---|---|---|---|
| P1-cz, one try (the paper's method) | 520 | 548 (strict rule) | half of the late damage removed, KID 647 | about 356 |
| P1-ct, best of 3 by the learned counter (P1-cw) | 587 | 572 (the rule before the strict one) | full late damage (late weight 1) | 214 by the record's count |
| P1-ct, best of 4 (P1-cv) | 592, with 27 too few | 571 (the rule before the strict one) | full late damage | about 285 |
| Default joint model, best of 5 (P1-da) | 607 | 507 (strict rule) | real-looking | 333 |

Counts are 8 to 18 pictures from the target once several tries are allowed. Contact is about 30 away, and the tries
were picked on counts alone. No version with several tries has the colour fix, and none has been read under the strict
contact rule. One try reaching 600 would need 80 more pictures right, and nothing on the record or in the review moves
counts by that much; the route below therefore uses several tries at a call budget matched to the joint model's.

### The levers, each from published work, in the order they stack

| Lever | Source (cited from memory, to be checked before the paper cites them) | What the record holds | What it should buy | Cost |
|---|---|---|---|---|
| 1. Pick among tries on counts and contact together, not counts alone | Karthik et al., If at First You Don't Succeed, Try, Try Again (ICCV 2023); Ma et al., Inference-Time Scaling for Diffusion Models beyond Scaling Denoising Steps (2025) | The pick uses the learned counter only. P1-cv's four tries per case are saved | Contact up without new sampling. The ceiling (cases where at least one of four tries has both right) is a CPU read of saved rows | none |
| 2. Stop a failing try early and spend the calls on a new one | Ma et al. (search with a verifier); the dial probe of 30 November picked among 8 tries at the step where counts settle | D6 measures the step at which counts and contact are fixed | 6 to 8 tries at the calls of 3 to 4, which is where the last 10 to 20 count cases come from | sampling only, about 1 GPU-hour to screen |
| 3. Restart a failed try from the middle with fresh noise, keeping its good layout | Xu et al., Restart Sampling (NeurIPS 2023) | D8 arms 3 and 4 run restarts; D6's forks are single restarts | Fixes "too few" cases (27 of the 34 count failures at best of 4) without paying for a whole new try | sampling only |
| 4. Late second application off, or its harmful part removed | Kynkäänniemi et al., guidance in a limited interval (NeurIPS 2024); Sadat et al., adaptive projected guidance (ICLR 2025) | D1's first half: two applications are worse than one on real scenes from step 15 and brighten bodies. D2 running, D3 open | Colour and brightness at real pictures' level; costs some contact per try, which levers 1 to 3 buy back | D2, D3 |
| 5. Autoguidance on the experts | Karras et al., Guiding a Diffusion Model with a Bad Version of Itself (NeurIPS 2024) | P1-di running. It took the joint model's KID from 416 to 113 | Metal and surface detail | running |
| 6. Autoguidance on the correction, with a weaker correction as the guide | the same paper | No weaker correction existed; D5's 100-scene and 500-scene corrections are weaker versions | Sharper contact and counts per try, if the weak correction errs the same way more strongly | sampling only, after D5 |
| 7. Condition the correction on an object layout drawn first | Li et al., GLIGEN (CVPR 2023); Binyamin et al., Make It Count (2024) | The correction has a centre head and a repair that uses it; a layout given as an input was not found on the record | Counts right by construction in one try. It is a retraining, and the joint model must be given the same input (EXP-G-06) | about 6 GPU-hours to train, plus reads |
| 8. Train on the sampler's own states | Ning et al., Input Perturbation (ICML 2023); Ross et al., DAgger (AISTATS 2011) | P1-bz running; P1-bo finished and unjudged, with contact kept | Contact and counts per try | running |

### What can be claimed if each stage lands

| Stage | What is stacked | Counts | Contact | Colour |
|---|---|---|---|---|
| A | Levers 1 and 4: colour-fixed sampler, best of 4, pick on counts and contact | 585 to 595 | 575 to 590 | fixed |
| B | A plus levers 2 and 3: early stopping and restarts at matched calls | 595 to 608 | 585 to 600 | fixed |
| C | B plus levers 5 and 6 | as B, or slightly higher | 590 to 605 | fixed, metal improved |
| D | Lever 7 in place of the repair | 600 or more in fewer tries | unknown | unknown |

Rough chances, written before any of this has run: counts at 600 or more, 0.5; contact at 600 or more under the strict
rule, 0.25; both together with the colour fixed, 0.15 to 0.2. The joint model at the same calls reads 607 and 507, so
stage B at its lower end already leads on contact by about 80 pictures and trails on counts by about 12.

### Three designs this needs, proposed in outline

**D9: the pick.** A CPU read of P1-cv's saved tries: the ceiling, and a pick on counts and contact together, with a
blind round on the 626 under the strict rule if the learned read gains at least 10 on contact without losing 5 on
counts. No sampling.

**D10: tries on the colour-fixed sampler, with early stopping and restarts.** Waits for D2 (which late weight), D6
(which step fixes counts and contact) and D8 (whether restarts hold up). Call budget fixed at the joint model's best of
5, 333 calls.

**D11: a layout as an input to the correction.** A retraining with its matched joint-model baseline.

Full registrations follow for whichever the owner keeps.

## 2026-12-05 05:51 UTC: the owner keeps D9 and D11, and D10 for when D2, D6 and D8 have read

| Design | Status |
|---|---|
| D9: pick among saved tries on counts and contact together | approved for running; registration below |
| D11: an object layout as an input to the correction | approved for running; registration below |
| D10: tries on the colour-fixed sampler with early stopping and restarts | approved in outline; its registration is written when D2 (which late weight), D6 (which step fixes counts and contact) and D8 (whether restarts hold) have read, because its settings are their answers |

### D9: pick among saved tries on counts and contact together

**Question.** Of P1-ct's four saved tries per case, how often does at least one have both counts right and contact, and
does picking on both raise contact without lowering counts?

**What is run.** No sampling. `paper1_d9_pick.py pick` reads P1-cv's saved tries
(`paper1-p1cv-626/tries/try-<j>`) with the learned counter and the pixel contact rule.

**The comparison.** Two pick rules over the same tries, for best of 1 to 4. The old rule: the first try whose learned
count is right, else try 0. The new rule: the first try whose learned count is right and whose pixel contact holds, else
the old rule's pick. Only the rule differs. By construction the new rule's pick has the learned count right whenever
the old rule's does.

**Identity.** The old rule recomputed here equals P1-cv's `pick-ct/picks.json` on 626 of 626 cases.

**Reads.** For each number of tries: the ceiling (cases where some try has counts right, some try has contact, some try
has both), and each rule's counts right and contact. The contact gain by the pixel rule is optimistic, because the pick
was made on that same read.

**Gate to the blind round, in code** (`MIN_CONTACT_GAIN`, `MAX_COUNTS_FALL`). The new rule's best of 4 goes to a
blind round if its pixel contact is at least 10 above the old rule's and its learned counts are not more than 5 below.

**Blind round, 626 cases, strict contact rule, old pick and new pick on one sheet.** **Pass:** contact at least 10
above the old pick's, counts right not more than 5 below. **Null:** contact within 9 either way. **Fail:** counts more
than 5 below.

**Prediction.** The ceiling for both at four tries is 595 to 610. The new rule gains 15 to 25 on the pixel rule and 8
to 18 blind, so the blind bar is an even chance. A surprise would be a ceiling under 585, which would put the 600
target out of reach of selection alone.

**Cost.** CPU minutes, then 16 reviewer lists.

**Studies.** The whole sampler, through selection. Run kind: tries a new idea (group 2), no training.

### D11: an object layout as an input to the correction

**Question.** If the correction is told where each red and each blue object's centre should be, does one try get the
counts right far more often, with contact kept?

**What is trained.** `paper1_d11_layout.py train` fine-tunes the method's correction exactly as the P1-cb control was
fine-tuned (same start, same 6,546 scenes, same draws, same number of updates, same loss), with one addition: a
two-channel input holding the scene's red and blue centre maps (the maps the centre head is trained on), entering
through a new convolution that starts at zero. For 3 scenes in 10 of each batch the layout is left out, so the network
still works without one.

**The comparison.** D11 against P1-cb. Only the layout input differs. P1-cb's screen exists: on the 384 under B442's
sampler, counts right 272, contact 335, too many 52, too few 56.

**Identity, three checks.** With no layout given, the new network returns the starting correction's output exactly.
At update 0 the validation loss is 0.025149, the start's. With the layout left out of every scene the first update
equals P1-cb's.

**Screen, 384 cases, B442's sampler, one try, the layout given at every step.** The layout for a case is the centre
map of a training scene of the same count, chosen by the case's seed. **Pass:** counts right (learned counter) at
least 302 (P1-cb's 272 plus 30) and contact at least 325 (P1-cb's 335 minus 10). **Null:** counts within 15 of 272.
**Fail:** contact below 315. A second arm gives no layout: it must stay within 10 of P1-cb on both, or the fine-tune
damaged the unconditional path.

**Also read.** For each generated picture, the distance to the training scene whose layout it was given, against the
distance to its nearest other training scene, to tell an obeyed layout from a copied scene.

**Prediction.** Counts right 300 to 330, with too few falling from 56 to under 25; contact 325 to 345. An even chance
of a pass. A surprise would be counts right above 350, which would make layout the main count lever of the paper.

**What a pass does not yet show.** Nothing against the joint model: it must be given the same layout input first
(EXP-G-06). And the layouts come from joint scenes, which is joint data the method then uses at sampling time.

**Cost.** The fine-tune at P1-cb's budget (up to 12 GPU-hours on an RTX 3090), two screen arms at 0.25 each.

**Studies.** Early and middle stages, where layout is set; the correction; training. Run kind: tries a new idea
(group 2). Sources: Li et al., GLIGEN (CVPR 2023); Binyamin et al., Make It Count (2024), both to be checked before the
paper cites them.

**Code state.** The network, the trainer and the layout chooser are written. Passing the layout through the method's
own sampler (the repair at step 14 and the look-ahead call the denoiser on changing subsets of a batch) is not written,
and is the supervisor's to wire: on every call the layout handed to the network must be the one belonging to each
picture in that call.

## 2026-12-05 07:09 UTC: D10, first part, approved by the owner: four tries at late weight 0, picked on counts and contact

The owner approved this part on the two blind results the supervisor reported: D9's pick on counts and contact passed,
and D2's late weight 0 fixed the colour in one try at a small cost in contact. The two have not been combined. The
second part of D10 (early stopping and restarts) still waits for D6 and D8.

**Question.** Do four tries at late weight 0, picked on counts and contact together, keep the contact and counts of the
same pick on P1-ct's tries while removing the colour damage?

**What is run.** P1-cz's sampler with the late weight at 0 (D2's setting) on the 626 evaluation cases, tries 1 to 3
with P1-cv's seeds (the case's seed plus 1,000,000 times the try number); try 0 is D2's existing 626 pictures. Then
`paper1_d9_pick.py pick` over the four tries, rule and code unchanged.

**The comparison.** The same pick rule over four tries from two samplers: late weight 0 (new) against P1-ct's late
weight 1 (D9's picked pictures, the reference). Only the late weight differs.

**Identity.** Try 0 re-sampled on the first 32 cases of each count equals D2's saved pictures byte for byte.

**Blind round, 626 cases, strict contact rule, both sets on one sheet.** **Pass:** counts right not more than 10 below
the reference's, contact at least 600 and not more than 12 below the reference's, and KID on the 626 picked pictures at
least 20 percent below the reference's with 95 percent intervals apart. **Fail:** contact below 590, or counts more
than 15 below. **Null on quality:** KID less than 10 percent below. Anything else is inconclusive and reported as a
trade.

**Also read, deciding nothing.** Best of 1, 2 and 3 by the automatic reads; network calls per picture for each, beside
the joint model's 333 for its best of 5, because four tries here cost more calls than that; body saturation and
brightness against real pictures; ghost share.

**Prediction.** Counts right 585 to 595 (reference 592), contact 605 to 618 (reference 622), KID 30 to 45 percent
below the reference's, body colour at real pictures' level. A pass is likely (0.6). A surprise would be contact below
600, which would mean the late second application makes contacts that no try without it makes.

**Cost.** Three tries on the 626 at about 0.37 GPU-hours each, 1.1 GPU-hours; 16 reviewer lists.

**Studies.** Late stage and selection together; the sampler. Run kind: tests a claim (the method's best version with
the colour fixed).

## 2026-12-05 12:50 UTC: the owner approves two designs on top of D10's first part

D10's first part passed its blind round: four tries at late weight 0, picked on counts and contact, read counts right
593, strict contact 611 and KID 402 on the 626 evaluation cases. Against the owner's target (counts and contact each 600
to 610, colour fixed, metal improved) counts are 7 short and metal is unread. The two designs below each change one
thing against that passed version and are read against it separately. If both pass, combining them is a new design.

### D10, second part: retry steps 16 to 21 when the half-finished picture fails the check

**Why.** D6 read that object positions, counts and contact are still open at step 16 and fixed by step 21, and that a
fork with fresh noise before step 21 behaves like a fresh try. A retry of those 5 steps costs about a sixth of a full
32-step try, so the method can afford more chances on exactly the cases that fail.

**Question.** Does retrying steps 16 to 21 on the cases that fail a check at step 21 lift counts right to 600 or more
without losing contact or picture quality, at no more network calls than four full tries?

**What is run.** The late-weight-0 sampler, one run per case. At step 21 the sampler's clean-picture estimate is read
by the learned counter and the pixel contact rule. When the count is (k, k) and contact holds, the run finishes steps
21 to 31. Otherwise fresh noise is added to the step-21 picture to bring it back to step 16's noise level and steps 16
to 21 are run again (the removal with look-ahead at step 18 included), up to 8 retries. When no retry passes, the first
attempt that had the count right is finished, else the first attempt. The repair stays at step 14.

**Stage 1, the check itself, decided on automatic reads before any retry.** One try on the 626 with the step-21
estimate saved. **Go:** the step-21 check agrees with the same two reads on the finished picture on at least 564 of the
626 cases (90 percent), and it flags at least 70 percent of the finished pictures that fail. **Stop:** anything less;
the result is then that a check at step 21 does not predict the finished picture, and no retry is run. Then, on 96
cases, the share of failing cases a single retry turns into passing ones is read and reported, deciding nothing.

**The comparison.** The retry method against D10's first part (best of 4 full tries). Two things differ, the number of
chances and where a new chance starts, so each side is read on its own and the calls per picture are reported beside
both.

**Identity.** With retries set to 0 the first 32 cases of each count equal D10's try 0 byte for byte.

**Blind round, 626 cases, strict contact rule, both sets on one sheet.** **Pass:** counts right at least 600 and at
least 5 above the reference's on the same sheet, contact at least 600, KID not more than 10 percent above the
reference's, and mean network calls per picture not above the reference's. **Fail:** counts more than 5 below the
reference's, or contact below 590. **Null:** counts within 4 of the reference's with contact at least 590: retries buy
what four tries already buy. Anything else is inconclusive and reported as a trade.

**Prediction.** Stage 1 goes. Counts right 596 to 606, contact 605 to 615, calls per picture about half the
reference's. A pass has a 0.4 chance. A surprise would be counts below 590, which would mean noise added to a step-21
picture keeps its wrong layout, unlike D6's forks.

**Not run here.** Moving the repair from step 14 to step 21, and retrying from the saved step-16 state in place of
re-noising step 21's picture. Each is its own comparison.

**Cost.** Stage 1 about 0.4 GPU-hours, the full run about 0.6, one blind round of 16 reviewer lists.

**Studies.** Middle stage, where layout is fixed; the sampler. Run kind: tries a new idea (group 2). Sources: Xu et
al., Restart sampling (2023); Ma et al., inference-time search (2025), both to be checked before the paper cites them.

### D12: late autoguidance inside the four-try pick at late weight 0

**Why.** In one try under P1-cz, autoguidance at weight 1.5 on steps 23 to 31 cut KID on the 626 from 695 to 341 and
cost 12 counts and 7 contacts, which failed its bar by 2 counts (P1-dm). That question, whether autoguidance is free in
one try, is closed. This asks a different one under its own bar: whether the pick over four tries absorbs that cost.
Part of that KID gain may have been autoguidance undoing the damage of the late second application, which late weight 0
already removes, so the gain here is not known.

**Question.** With autoguidance added on steps 23 to 31, do four tries at late weight 0 picked on counts and contact
keep counts and contact and lower KID?

**What is run.** D10's first part with P1-dk's autoguidance, settings unchanged (weight 1.5, steps 23 to 31), on the
626 cases, four tries with the same seeds, then `paper1_d9_pick.py pick`, rule and code unchanged.

**The comparison.** The picked set here against D10's first part's picked set. Only autoguidance differs.

**Identity.** With the autoguidance weight at 1 (off) the first 32 cases of each count equal D10's try 0 byte for byte.

**Blind round, 626 cases, strict contact rule, both sets on one sheet.** **Pass:** counts right not more than 5 below
the reference's, contact at least 600 and not more than 8 below the reference's, and KID at least 25 percent below the
reference's with 95 percent intervals apart. **Fail:** counts more than 10 below, or contact below 595. **Null on
quality:** KID less than 10 percent below. Anything else is inconclusive and reported as a trade.

**Also read, deciding nothing.** Per picture, the reviewers answer whether any object looks like shiny metal; the share
is set beside the same answer on 626 real scenes. This is the first read of the owner's metal target and has no bar
because the question has not been checked against scenes whose materials are known. Body saturation and brightness
against real pictures; best of 1, 2 and 3 by the automatic reads.

**Prediction.** Counts right 586 to 594, contact 603 to 612, KID 250 to 320 against 402 (20 to 38 percent below). A
pass has a 0.45 chance. A surprise would be no fall in KID, which would mean the earlier gain was repair of the late
second application's damage and nothing more.

**Cost.** Four tries on the 626 at about 0.37 GPU-hours each, 1.5 GPU-hours; one blind round of 16 reviewer lists.

**Studies.** Late stage and selection together; the sampler. Run kind: tests a claim. Source: Karras et al.,
autoguidance (2024), to be checked before the paper cites it.

## 2026-12-06 00:42 UTC: the owner approves layout inside the best version (D13) and the joint model given the same layout (EXP-G-06)

D12 is the best version: four tries at late weight 0 with autoguidance on steps 23 to 31, picked on counts and contact,
read blind on the 626 at counts right 601, strict contact 620 and KID 240. D11's layout input passed its screen in one
try under B442's sampler (counts right 305 against P1-cb's 272, contact 335 against 335, too few 0, too many 79), with
two limits: without a layout its network loses 18 contacts against P1-cb, and 141 of 384 pictures are nearest to the
scene their layout came from. EXP-G-06, the joint model fine-tuned with the same layout input, is owner-reserved and
runs from the supervisor session on the owner's yes there; its registration is the supervisor's.

### D13: the layout input inside the best version

**Question.** Does giving the correction a layout lift counts right clearly above 601 in the best version, with
contact and quality kept?

**What is run.** D12's sampler and pick, unchanged in every setting (P1-ct's repair at step 14 and removal with
look-ahead at step 18, late weight 0, autoguidance at weight 1.5 on steps 23 to 31, four tries with P1-cv's seeds,
`paper1_d9_pick.py pick`), on the 626 evaluation cases, as two sets:

- **D13:** the correction is D11's trained network with a layout given on every call. A try's layout comes from
  `layouts_for(k, seeds)` with that try's seed (the case's seed plus 1,000,000 times the try number), so the four
  tries get four different training scenes' layouts. The rule is D11's, unchanged.
- **P1-cb in the same pipeline:** the correction is P1-cb's network, the start D11 was fine-tuned beside, with no
  layout.

**The comparisons.** D13 against P1-cb in the same pipeline: only the layout differs, and this is the clean read of
what the layout does. D13 against D12: the network differs by P1-cb's extra training as well as by the layout, so this
is a mixed comparison. It answers only whether D13 is the new best version, and the bar below is on it.

**Identities.** The D12 pipeline with D12's own correction loaded as a layout network (layout input at zero) equals
D12's try 0 byte for byte on the first 32 cases of each count. On every network call the layout row handed to each
picture belongs to that picture's case; the sampler logs the number of mismatches, which must be 0, because the repair
and the look-ahead call the network on changing subsets of a batch.

**Blind round, 626 cases, strict contact rule, D13, P1-cb in the same pipeline and D12 on one sheet.** **Pass:**
counts right at least 606 and at least 5 above D12's on the same sheet, contact at least 600 and not more than 8 below
D12's, and KID not more than 15 percent above D12's. **Fail:** counts below D12's on the same sheet, or contact below
595. **Null:** counts within 4 of D12's. Anything else is inconclusive and reported as a trade. **Copying limit:** if
more than half of D13's picked pictures are nearest to the training scene their layout came from (D11's distance read),
the result is reported as copying and not claimed as an improvement whatever the counts. A fall in KID is not claimed
either way, because copied training scenes would lower KID without better pictures.

**Also read, deciding nothing.** Counts paired between D13 and P1-cb in the same pipeline; too many, too few and wrong
split for all three sets; best of 1, 2 and 3 by the automatic reads; network calls per picture.

**Prediction.** D13: counts right 603 to 612, with too many the main remaining error, contact 605 to 618, KID 220 to
280, copying share 0.25 to 0.4. P1-cb in the same pipeline: counts 595 to 602, contact 600 to 612. A pass has a 0.4
chance. A surprise would be D13's counts below D12's, which would mean the removal at step 18 and the layout work
against each other.

**Not run here.** Choosing layouts from training scenes whose objects touch, for touching cases; giving each try the
same layout; using D11 with no layout. Each is its own comparison.

**Cost.** Two sets of four tries on the 626 with autoguidance, about 1.7 GPU-hours each, 3.4 GPU-hours; wiring the
layout through P1-ct's sampler; one blind round of 16 reviewer lists with three sets on the sheet.

**Studies.** Early and middle stages, where layout is set, inside the full method with selection. Run kind: tries a
new idea (group 2). Sources: Li et al., GLIGEN (CVPR 2023); Binyamin et al., Make It Count (2024), both to be checked
before the paper cites them. The layouts are joint data used at sampling time, and the paper says so.

## 2026-12-06 05:10 UTC: the owner's data target: the method guided by 10 to 20 percent of the joint scenes

The owner's target for the data claim: the method needs only 10 or 20 percent of the joint scenes, 655 or 1,309 of the
6,546 training scenes, to reach the full-data result. Every version so far, D13 included, trains the correction on all
6,546, and D13 also draws its layouts from them at sampling time.

**What the registered work covers.** D5 trains the correction and the joint model at 100 and 500 scenes (1.5 and 7.6
percent), one try with no repair, pick, autoguidance or layout. It can show the correction beats a joint model at small
sizes, but neither size is in the target range, and it does not read the best version. The protocol's nested subsets
include 1,000 scenes (15 percent), inside the range. EXP-G-05's full curve (50 to 1,000 scenes, three draws) gives the
smallest size that reaches 0.9 of the full-data joint model, by the protocol's single-try metric.

**What reading the target needs, proposed in outline and not registered.** (a) D5 with a third size, the protocol's
1,000-scene subset, for both models, about 8.4 GPU-hours more. (b) The best version (D13's pipeline) with the correction
trained on the 1,000-scene subset and layouts drawn only from those scenes, read blind on the 626 against full-data
D13 and against the full-data joint model's best of 5. The target is met if it keeps counts and contact at least 600
each, or at least 0.9 of full-data D13's.

## 2026-12-06 05:27 UTC: the owner approves D15 (layouts made by a rule) and D14 (the best version at 500 and 1,000 joint scenes, with and without augmentation)

The owner's target: D13's blind result (counts right 617, strict contact 615 of 626) from 5 to 15 percent of the 6,546
joint scenes. D15 runs first, because its result decides where D14's layouts come from.

### D15: layouts made by a rule in place of training scenes

**Question.** Does the best version keep its result when the layouts it is given are made by a rule, so that sampling
uses no joint scene and nothing can be copied?

**The rule.** For count k, k red and k blue centres placed uniformly at random, drawn by the try's seed, inside the
region where objects' centres fall in the single-colour training renders, with no two centres closer than the smallest
same-colour centre distance in those renders. For touching cases, one red and one blue centre are placed at touching
distance: the red radius plus the blue radius, each measured from the single-colour renders' object areas, times a
factor drawn between 1.0 and 1.15. The maps are drawn exactly as `paper1_interaction.centre_maps` draws training
maps. The rule reads only single-colour renders, which the experts already use. Its constants are fixed in code before
any D15 picture exists.

**What is run.** D13 unchanged (D11's network, P1-ct's repair at step 14 and removal at step 18, late weight 0,
autoguidance at weight 1.5 on steps 23 to 31, four tries, `paper1_d9_pick.py pick`) on the 626, with the rule's
layouts in place of `layouts_for`'s.

**The comparison.** D15 against D13 on one sheet: only the layout's source differs.

**Identities.** With `layouts_for` restored, the first 32 cases of each count equal D13's try 0 byte for byte; the
per-call layout mismatch count is 0. Before any sampling, a sheet of 30 rule layouts beside 30 training layouts is
saved for the owner to look at.

**Blind round, 626 cases, strict contact rule, D15 and D13 on one sheet.** **Pass:** counts right not more than 5
below D13's on the same sheet, contact not more than 8 below, and the copying share (picked pictures nearest to any one
training scene by D11's distance read, against the same read on D13) at most 0.10. **Fail:** counts more than 15 below
D13's, or contact below 595. Anything else is inconclusive and reported as a trade.

**Prediction.** Counts right 605 to 615, contact 605 to 618, copying share under 0.05. A pass has a 0.55 chance. A
surprise would be counts more than 15 below, meaning the network depends on layouts that look like real scenes
(spacing, depth order) and not only on where centres are.

**Cost.** Four tries on the 626 with autoguidance, about 1.7 GPU-hours; one blind round.

**Studies.** Early and middle stages, conditioning. Run kind: tests a claim (sampling needs no joint data).

### D14: the best version trained on 500 and 1,000 joint scenes, with and without augmentation

**Question.** How far does the best version fall when its correction and layout fine-tune see only 1,000 or 500 joint
scenes (15 and 7.6 percent), and how much of that fall do flips and shifts of those same scenes recover?

**Subsets.** The G-04 protocol's nested `d0-n500` and `d0-n1000`, with its 300 held-out validation scenes.

**What is trained, per subset, with and without augmentation (four networks).** (1) The correction with its centre
head from scratch, under the protocol's budget (up to 16,000 updates, the checkpoint with the lowest validation loss);
D5's 500-scene correction is this network for the 500, no-augmentation cell and is reused if its recipe matches. (2) D11's
layout fine-tune on top of it, recipe and update count unchanged, scenes and layouts from the same subset only.

**Augmentation.** Each training scene, with probability 0.5, is flipped left to right and shifted by a whole number of
pixels drawn from minus 3 to plus 3 on each axis, the edges filled by repeating the border; the centre maps are moved
identically. The correction gets three extra numbers (flipped or not, the two shifts divided by 3) through a new input
that starts at zero, as D11 added the layout. At sampling all three are 0. Nothing else is augmented, and no new scene is
rendered: every training picture comes from the subset. Red and blue swapping is excluded until its colour gap is
measured.

**What is sampled.** D13's pipeline unchanged except the network, on the 626. Layouts: the rule's if D15 passed;
otherwise drawn from the same subset by `layouts_for`.

**The comparisons.** Within a size, augmentation on against off: only augmentation differs. Across sizes, each
no-augmentation set against D13 (full data): only the data differs, provided the layout source matches; if D15 passed
and D13 used training layouts, the comparison against D13 is mixed and D15 is the full-data reference.

**Identities.** With augmentation off, the training's first update equals a plain run's on the same subset. The
counter, the autoguidance's weaker model and every other part not listed above are D13's unchanged; the builder states
what data each was trained on, and any joint scenes among them are counted in the data the claim reports.

**Blind round, 626 cases, strict contact rule, the four sets and the full-data reference on one sheet.** Per set:
**target met:** counts right at least 607 and contact at least 605 (within 10 of D13, the spread seen between sheets).
**Near:** both at least 600. **Short:** either below 600. For augmentation at each size: **helps:** counts or contact
up by at least 10, neither down by more than 5; **null:** both within 5; anything else is a trade. Also read, deciding
nothing: the distance from each picture to its nearest training scene in the subset, and each correction's best
validation loss, to show whether it memorised.

**Prediction.** 1,000 without augmentation: counts 590 to 605, contact 595 to 610 (near). 1,000 with: plus 5 to 10.
500 without: counts 570 to 595, contact 580 to 605. 500 with: plus 10 to 20. Augmentation helps more at 500. The target
is met at 1,000 with augmentation with a 0.35 chance. A surprise would be 500 without augmentation within 10 of D13, which
would mean data is not what limits the method; or augmentation helping nothing at 500, which would mean the gap is not
memorising and the sampler side has to carry it.

**Cost.** Three new corrections at about 2 GPU-hours each and four layout fine-tunes at about 2 each, about 14 GPU-hours
of training; four sets of four tries at about 1.7 each, 6.8; about 21 GPU-hours and one blind round with five sets on the
sheet.

**Studies.** Training and the whole system. Run kind: tests the hypothesis (the data claim, group 1). Source for
augmentation with an augmentation input: Karras et al., EDM (2022), to be checked before the paper cites it.

## 2026-12-06 05:47 UTC: D14's counter fixed before any build, and D16 approved

**D14's counter.** The learned counter (`paper1-p1ai-counter/counter.pt`) was trained on rendered joint scenes from
several packs, so D13's pick and removal at step 18 use joint data beyond the correction's. The owner chose, before any
D14 build: each subset retrains its own counter with `paper1-p1ai`'s recipe unchanged, on the true object positions of
that subset's scenes only, and D14's pick and removal use it. Its agreement with true counts on the 300 held-out
validation scenes is reported beside the full counter's 0.9988, deciding nothing. The autoguidance's weaker models were
trained on single-colour and empty renders only and stay. Every other part of D14's registration, bar included, is
unchanged. Cost: about 1 GPU-hour more per subset.

### D16: a correction started from a copy of the expert, at 500 joint scenes

**Question.** At 500 joint scenes, does a correction started from a trainable copy of an expert's encoder keep more of
the best version's result than D14's correction trained from scratch?

**What is trained.** A ControlNet-style correction: a trainable copy of the red expert's encoder (its weights from
single-colour training), taking the same inputs as the current correction, joined to the output through convolutions
that start at zero, with the centre head and D11's layout input as in D14. Trained on `d0-n500` with D14's
no-augmentation recipe and budget (up to 16,000 updates, lowest validation loss on the 300 held-out scenes), then the
layout fine-tune on the same subset, and D14's 500-scene counter.

**The comparison.** D16 against D14's 500-scene, no-augmentation set: only the network's start differs (the network's
size differs with it, and this is stated as part of the change).

**When it runs.** After D14's 500-scene sets have read. If D14's 500-scene set without augmentation already meets the
target (counts right at least 607 and contact at least 605), D16 is not run.

**Identity.** At update 0 the network's output equals the plain sum's (the zero joins pass nothing).

**Blind round, 626 cases, strict contact rule, D16, D14's 500-scene set and D13 on one sheet.** **Supports:** counts or
contact at least 10 above D14's 500-scene set, neither more than 5 below. **Null:** both within 5. **Against:** either
more than 10 below. **Target met:** counts at least 607 and contact at least 605.

**Prediction.** Plus 5 to 20 on counts and plus 5 to 15 on contact against the from-scratch set; target met with a
0.3 chance. A surprise would be no gain, meaning expert features do not carry the interaction at small data.

**Cost.** About 6 to 10 GPU-hours of training, 1.7 of sampling, one blind round.

**Studies.** Training and the correction's architecture. Run kind: tries a new idea (group 2). Source: Zhang et al.,
ControlNet (ICCV 2023), to be checked before the paper cites it.

## 2026-12-06 06:33 UTC: the owner approves two more forms of the correction beside D16, at 500 joint scenes

Both run with D16, on its blind sheet, under D16's rule: after D14's 500-scene sets have read, and not at all if D14's
500-scene set without augmentation already meets the target (counts right at least 607 and contact at least 605).
Each is trained on `d0-n500` with D14's no-augmentation budget (up to 16,000 updates, the lowest loss on the 300
held-out scenes), uses D14's 500-scene counter, and is sampled in D13's pipeline with layouts from D14's source. The
builder states, before training, which of the correction's other parts (the centre head, the layout input, the second
application) each form carries and how. A part a form cannot carry makes its comparison mixed, and it is reported so.

### D17: the correction as low-rank adapters on both experts

**What is trained.** Low-rank adapters, rank 16, on every convolution and attention projection of the red and the blue
expert; the empty expert stays frozen. The correction is the adapted red and blue guesses minus the frozen red and blue
guesses. The adapters are switched on only when composing. The layout enters each adapted expert through two extra input
channels joined by a convolution that starts at zero. At update 0 the output equals the plain sum's.

**What it gives up.** Each adapted expert sees only the noisy picture and its own label, never the other expert's guess.
The record prices that: giving the correction only the sum of the experts' guesses cost 14 counts and 43 contacts on the
626 (P1-z).

**Prediction.** Against D14's 500-scene set: counts plus 0 to 15, contact minus 10 to plus 5.

### D18: the correction as the gradient of one learned number

**What is trained.** P1-cf's form: a head reads the three experts' inner features and outputs one number per picture;
the correction is a learned scale times that number's gradient with respect to the picture, trained through the ordinary
denoising loss on the composed guess. P1-cf's cheaper variant (the head reads the picture through its own small path
beside detached expert features), which matched Method A at full data, is used unchanged.

**Why.** The form can only produce directions that are a gradient, which rules out many wrong answers. It matched the
correction trained from scratch at full data, and it has not been tried with little data.

**Prediction.** Against D14's 500-scene set: counts and contact each within 10.

### Comparisons and pass marks for D16, D17 and D18

Each form against D14's 500-scene set without augmentation, on one blind sheet with D13: only the network's form
differs. **Supports:** counts or contact at least 10 above, neither more than 5 below. **Null:** both within 5.
**Against:** either more than 10 below. **Target met:** counts at least 607 and contact at least 605. A surprise would be
D18 ahead of D16, which would mean the gradient-only constraint matters more than starting from the expert.

**Cost.** D17 about 4 to 6 GPU-hours of training (back-propagation through two 124-million-weight experts). D18 up to
about 23 GPU-hours on an RTX 3060 at P1-cf's measured rate (43.4 hours for 30,000 updates), fewer on a faster card. Each
about 1.7 GPU-hours of sampling. The three forms share one blind round.

**Studies.** Training and the correction's form. Run kind: tries a new idea (group 2). Sources: Hu et al., LoRA (ICLR
2022), to be checked before the paper cites it.

## 2026-12-06 07:08 UTC: the owner approves D19 (rule layouts placed where objects sit in single-colour renders)

D15 passed blind: rule-made layouts read counts right 614 and contact 621 against D13's 619 and 613 on one sheet, with
the copying share down from 0.40 to 0.042. Outside its pass mark, KID rose from 176 to 286: the rule spreads centres
evenly over the region, while objects in real scenes sit higher in the frame.

### D19: rule layouts with centres drawn from where objects sit in single-colour renders

**Question.** Does drawing the rule's centres from where objects actually sit recover picture quality, with counts,
contact and the absence of copying kept, and still no joint scene used?

**The rule.** D15's rule with one change. Each red centre is drawn from the distribution of object centres in the red
single-colour renders, and each blue centre from the blue renders' distribution, both read as a two-dimensional
histogram on the 64 by 64 grid and smoothed by a Gaussian of 1 pixel. For touching cases, the touching pair's red centre
is drawn this way and the blue centre placed at D15's touching distance in a direction drawn uniformly, redrawn until it
lies inside the region. D15's minimum spacing and map drawing are unchanged. The histograms and constants are fixed in
code before any D19 picture exists, and a sheet of 30 D19 layouts beside 30 D15 layouts and 30 training layouts is saved
for the owner to look at.

**What is run.** D15 unchanged except the layout rule, on the 626.

**The comparison.** D19 against D15 on one sheet: only where the centres are drawn from differs.

**Identity.** With D15's rule restored, the first 32 cases of each count equal D15's try 0 byte for byte.

**Blind round, 626 cases, strict contact rule, D19 and D15 on one sheet.** **Pass:** KID on the 626 at least 20 percent
below D15's with 95 percent intervals apart, counts right not more than 5 below D15's on the same sheet, contact not
more than 8 below, copying share at most 0.10. **Null on quality:** KID less than 10 percent below D15's. **Fail:**
counts more than 15 below D15's, or contact below 595. Anything else is inconclusive and reported as a trade.

**Prediction.** KID 200 to 250 against 286; counts and contact within 5 of D15's; copying share under 0.05. A pass has a
0.5 chance. A surprise would be no fall in KID, meaning the quality gap comes from how objects are arranged relative to
each other (depth order, spacing) and not from where they sit in the frame.

**Its effect on D14.** If D19 passes before D14's blind round has started, D14's four sets are sampled again with D19's
layouts and read with D19 as their full-data reference; D14's pass marks are unchanged. Otherwise D14 is read as it
stands, with D15 as its reference.

**Cost.** About 1.7 GPU-hours and one blind round; 6.8 GPU-hours more if D14 is sampled again.

**Studies.** Early and middle stages, conditioning. Run kind: tests a claim (sampling needs no joint data, at full
quality).

## 2026-12-06 08:01 UTC: the outside small-data assessment, item by item

The owner sent an outside assistant's answer to `small-data-brief.md` (`Paper_1_Small_Data_Research_Assessment.pdf`,
32 pages, 6 December 2026). Its main idea: make the learned part responsible for less, so that scarce joint scenes teach
only how red and blue objects interact, while appearance, counting and layout come from the experts and the
single-colour renders. Each proposal is checked below against what this project has measured. Its own codes (SD01 to
SD15) are kept so the two documents can be read side by side.

**Facts checked for this section.** The 30,000 single-colour training renders have saved scene files, and their object
masks were rebuilt from them (EXP-A-04, commit cc546895), so object centres, sizes and same-colour contact can be read
without joint data. The experts' decoder features are reachable at 8, 16, 32 and 64 pixels (P1-cf read them: 512, 384,
256 and 128 channels). D13's blind read records counts and contact right together: 607 of 626. The G-04 protocol picks
each checkpoint by its loss on 300 of the 728 held-out joint scenes, which lie outside every subset.

| Proposal | Verdict | Why, against the record |
|---|---|---|
| SD01: finish the 500 and 1,000-scene runs | already running | D14 |
| SD02: layouts made without joint scenes | already done | D15 passed: counts 614, contact 621, copying 0.042; D19 aims at its picture-quality cost |
| SD03: joint model given the same layout | already running | EXP-G-06 |
| SD04: a counter trained only on single-colour renders, predicting object centres (CenterNet style) | holds; new | The scene files give centre maps for all 30,000 renders. It removes the last joint data from the pick and the step-18 removal. D14 retrains the counter on each subset, which keeps the joint data inside the budget but does not remove it |
| SD05: compare at matched inference compute | holds; a reviewer will ask | The best version uses about 1,700 network calls per picture against the joint model's 333 for best of five. Needs measured GPU time, since a call to the 9.9M correction costs less than a call to a 124M expert |
| SD06 and SD07: a small adapter that reads the experts' inner features and predicts the residual directly, against a parameter-matched small network trained from scratch | holds; new | Differs from P1-cf and D18, which use the gradient of one number. The parameter-matched control is needed to tell "small" from "reads pretrained features" |
| SD08: the copied encoder frozen, only new joins trained | holds | A cheap extra experiment inside D16 |
| SD09: pretrain that adapter on single-colour renders (centres, sizes, boundaries), then adapt on 500 joint scenes | holds after SD07 | Needs SD07's adapter first. The earlier mask and depth losses added supervision during joint training; this uses single-colour data before it |
| SD10: pretrain on same-colour interactions | needs a measurement first | How often same-colour objects touch or hide each other in the single-colour renders is unknown. It can be counted from the scene files with no GPU |
| SD11: learn from patches at 16, 32 and 64 pixels | holds; run only if contact is the gap | The boundary-weighted loss raised contact 14 and lost 11 counts; a shared local function is a different contrast |
| SD12: pasted single-colour objects as extra training scenes, with a loss masked away from the seams | holds as a separate regime; the owner decides | It builds joint-looking scenes from single-colour data. It is not new rendering, but the paper must report it as its own regime |
| SD13: layouts proposed by the experts themselves, and local resampling of one object | defer | D6 found layout committed at steps 18 to 25. Retrying steps 16 to 21 failed against four full tries. D19 runs first |
| SD14: scale the winner across 100 to 6,546 scenes | holds, last | This is EXP-G-05 with the winning method |
| SD15: replicated, compute-matched confirmation | holds, last | |
| Report single tries at every data size | holds | Four picked tries can hide a weaker model: at a 65 percent single-try success rate, four independent tries succeed 98.5 percent of the time. D14 reads single tries only by the automatic reads |
| Report counts and contact right together | already done | The blind read has it (D13: 607). The paper reports it |
| Count every use of joint data, validation included | holds, and finds a leak | D14 picks its checkpoints on 300 held-out joint scenes, so a 500-scene run touches 800 joint scenes. The final claim needs validation carved from the subset itself, or a checkpoint chosen by a fixed rule |
| Stronger joint rivals: started from an expert, and pretrained on the pooled single-colour renders then trained on the same 500 | holds; new | Needed for the claim that keeping the experts separate beats ordinary transfer learning. Only a rival from scratch exists |
| Spatially masked composition (MultiDiffusion) | defer | Related to spatial gating and the repairs already in the method |

**Decision rule after D14's blind read, written before it exists.** Read D14's best 500-scene set:

- counts at least 607 and contact at least 605: verify and go lower. Close the validation leak, replace the counter
  (SD04), report single tries, then run 330 scenes.
- counts below 580 and contact at least 590: counting is the gap. SD04's counter and layout reliability come first.
- contact below 580 and counts at least 590: interaction is the gap. SD07's adapter and SD11's patches come first.
- anything else: SD07's adapter with its control, then SD09's pretraining.

None of the proposals above is registered. Registration waits for the owner's choice.

## 2026-12-06 08:03 UTC: the outside assessment's figures, tables and citations, checked

**Arithmetic that holds.** Figure 1's percentages match the blind counts (520, 546; 593, 611; 601, 620; 617, 615; the
joint model's 607, 507). The data-reduction table holds (500 scenes is 7.6 percent, a 92.4 percent reduction; 1,000 is
15.3 percent). The selection table holds: with a 75 percent single-try success, four independent tries succeed 99.61
percent of the time, and at 65 percent, 98.5 percent. Matching about 1,700 calls per picture lets the joint model draw
about 25 tries, since its 333 calls cover five.

**Figures that need correcting before anything is built on them.**

| Where | What it shows | The correction |
|---|---|---|
| Figure 1 | the method's steps as one ladder | The rows come from different blind sheets. On D12's sheet the four-try version read 600 and 621, not 593 and 611. Sheets differ by about 10 counts, so a ladder for the paper must be read on one sheet |
| Figure 2 and page 3 | KID 176 for the best version | 176 used layouts from training scenes. With layouts that use no joint scene (D15), KID is 286. For the data claim, 286 is the honest number until D19 reads |
| Page 3 | "the layout cut contact from 620 to 615, so it controls counts rather than interaction" | On one sheet the change is 619 to 615, 4 pictures, inside the roughly 10-picture spread between sheets. It is not evidence either way |
| Page 4 | "an earlier synthetic experiment showed a contact rule trained on one red and one blue object transfers to more objects" | Not found in this project's record or in the brief. The toy result on record (P1-bg) says the whole correction is interaction and the sampling gap is exactly zero on the squares toy, which is a different finding. Treat it as unverified |
| Page 27 | joint success somewhere from 606 to 615 | The blind read has it: 607 of 626 have both counts and contact right (0.970). The paired target within 10 of that is 597 |
| Figure 4 | expert features at 32, 16 and 8 pixels | A 64-pixel level also exists (128 channels, read by P1-cf) |
| Figure 10 | a full expert copy at 124M weights | A trainable copy of the encoder alone, as ControlNet copies, is about 60M. That is large for 500 scenes, which favours SD08's frozen-encoder version of D16 |
| Figure 16 | a scaling curve with a point at 3,000 scenes | A 3,000-scene correction was trained earlier and its result was never copied back. It may give a point at no GPU cost |

**Citations, checked against the papers (arXiv pages and proceedings).**

| Paper | Holds? | What it actually supports here |
|---|---|---|
| T2I-Adapter (AAAI 2024, 2302.08453) | yes | A frozen model with a trained adapter, but about 77M weights (5M in its smallest variant) trained on about 164,000 images. It shows adapters work, not that they work on 500 scenes |
| DiffFit (ICCV 2023, 2304.06648) | yes | Trains only biases, norms and new scale factors, about 0.12 percent of weights, on a transformer. On EDM2 that means changing the experts, so it applies only to a copy |
| Be Decisive (SIGGRAPH 2025, 2505.21488) | yes | Small heads on frozen features predict a layout, trained on about 1,500 images. Here a render's colour gives object masks for free |
| Liang et al. (NeurIPS 2024, 2408.13256) | yes, with a caveat | A model trained from scratch on 32 by 32 toy images. It gives no absolute count of how few compositional examples suffice, only fractions and a trend: with the factors known, data needed grows linearly with image size rather than quadratically. It motivates the small budget and does not license it |
| Patch Diffusion (NeurIPS 2023, 2304.12526) | yes | The smallest sets are about 5,000 images; nothing below is tested. 500 scenes is ten times smaller |
| CenterNet (arXiv 1904.07850) | no CVPR paper exists | Cite as an arXiv 2019 preprint. The idea (count objects as centre peaks) is sound for a counter |
| MultiDiffusion (ICML 2023, 2302.08113) | yes | Training-free fusion of predictions by region masks. It needs a layout |
| Make It Count (CVPR 2025, 2406.10210) | yes | Trains a small network to add one object mask, on about 10,000 image pairs. Its table and text disagree on the headline (50 against 28 percent, or 54 against 26) |
| Simple Copy-Paste (CVPR 2021, 2012.07177) | yes | Pasting helps segmentation at 10 percent of COCO (up to 10 AP). It says nothing about pasted scenes as targets for a generative model |
| ControlNet (ICCV 2023, 2302.05543) | yes | Reported robust from under 50,000 pairs, far above 500 |
| EDM augmentation (NeurIPS 2022, 2206.00364) | yes | Augmentation with its settings given to the network and set to zero at sampling, used on 64-pixel sets. This is D14's augmentation, as registered |

**What this changes.** No published result shows any of these methods working on 500 scenes; each was shown at
thousands or more. The assessment says so itself. The proposals stay as designs to test, ranked by what this project has
measured, and the 3,000-scene result should be found before any scaling figure is drawn.

## 2026-12-06 08:33 UTC: the owner approves the recommendations from the outside assessment, and the joint-data curve as the paper's main result

### What already exists for the curve

P1-ba read the earlier method (one try, correction applied twice per step, no repairs, automatic reads) trained on 1,500,
3,000 and 7,274 joint scenes, all at 48,000 updates (`paper1-p1ba-scaling/read/count-read.json`):

| Joint scenes | Counts right | Contact | Both right |
|---|---|---|---|
| 1,500 | 213 | 510 | 159 |
| 3,000 | 301 | 534 | 251 |
| 7,274 | 299 | 572 | 266 |

Counts stopped rising by 3,000 scenes; contact kept rising. These are one-try automatic reads of an older method, so they
place the curve's shape, not its height for the best version. The 7,274 run trained on the held-out scenes as well,
which the current correction (6,546) does not.

### D16, a second experiment: the copied encoder kept frozen

Beside D16's trainable copy, a version in which the copied encoder stays frozen and only the zero-initialised joins,
new per-layer scale factors and the output layers train (about 1 to 3 million weights, against about 60 million for a
trainable encoder copy). Same subset, budget, counter and pipeline as D16; read on D16's sheet under D16's pass marks,
against D14's 500-scene set and against D16's trainable copy. Prediction: within 10 of the trainable copy on both,
because 500 scenes cannot fit 60 million weights well. Cost about 2 to 4 GPU-hours. Source: DiffFit (Xie et al., ICCV 2023,
2304.06648) for training only scales and biases.

### D20: a counter trained only on single-colour renders

**Question.** Can a counter that never saw a joint scene count red and blue objects in composed pictures well enough to
run the pick and the step-18 removal?

**What is trained.** A small network (100,000 to 500,000 weights) that takes a picture and a colour (red or blue) and
predicts a map of that colour's object centres, counted as its local peaks (the CenterNet idea, Zhou et al., arXiv
1904.07850). Trained on 3,000 red, 3,000 blue and 500 empty single-colour renders with centre maps from their saved scene
files; the other colour's renders serve as examples with no objects of the asked colour; Gaussian noise at the preview
noise levels is added during training. No joint scene is used in training or in choosing its checkpoint.

**Stage 1, decided before it enters any pipeline.** Agreement with true counts on 3,273 held-out joint renders (used
only to evaluate): **go** at 0.95 or above per colour (the joint-trained counter reads 0.9988); also reported, deciding
nothing, on generated pictures from D13 against the blind reviewers' counts.

**Stage 2, inside the best version.** D14's best 500-scene set sampled again with this counter in the pick and the
removal, read blind on one sheet with D14's set. **Pass:** counts not more than 5 below and contact not more than 8 below.
**Fail:** counts more than 15 below.

**Prediction.** Stage 1 about 0.97 per colour, with errors where a red and a blue object overlap, which no single-colour
render shows. Stage 2 passes with a 0.6 chance.

**Cost.** 1 to 4 GPU-hours to train, about 1.7 to sample, one blind round. Run kind: removes joint data from the method.

### D21: how often objects of one colour touch or hide each other in the single-colour renders

**Question.** Do the single-colour renders contain the interactions (contact and one object hiding part of another) that
same-colour pretraining (the assessment's SD10) would need?

**What is measured.** From the saved scene files and rebuilt masks of all 30,000 single-colour renders, with 2 or 3
objects: the share in which two objects' masks are within 1 pixel (contact), and the share in which one object hides at
least 5 percent of another (occlusion), by count; the same two shares on the 6,546 joint training scenes for red with
blue. CPU only.

**Decision, written now.** Same-colour pretraining is designed only if the single-colour share of contact is at least
half the joint scenes' red-blue share. Otherwise it is dropped and the reason recorded.

### D22: a small network that reads the experts' inner features, against a same-size network that does not

**Question.** At 500 joint scenes, does reading the frozen experts' inner features let a small correction learn the
interaction better than a network of the same size that sees only the experts' final guesses?

**What is trained, on `d0-n500`.** Two networks of about 1 million weights each, both given the noisy picture, the
three experts' final guesses, the noise level, the counts and the layout from the first update, with the centre head:
(a) the feature network, which also reads the three experts' decoder features at 8, 16, 32 and 64 pixels, each projected
to 32 channels per expert by a trainable 1 by 1 convolution, and predicts the residual directly; (b) the same-size
control without the features. Same budget as D14 (up to 16,000 updates, lowest loss on the 300 validation scenes), D14's
500-scene counter.

**The comparisons.** (a) against (b): only the features differ, the clean read. Each against D14's 500-scene set (the
9.9-million-weight correction): mixed, since size and the order of training with the layout differ, and reported so.

**Sampled and read.** D13's pipeline with D14's layout source, on D16's blind sheet. **Supports:** (a) at least 10 above
(b) on counts or contact, neither more than 5 below. **Null:** both within 5. Also reported: (a) against D14's 500 set.

**Prediction.** (a) above (b) by 10 to 25 on contact and 5 to 15 on counts; (a) within 10 of D14's 500 set. A surprise
would be (b) matching (a), which would mean the final guesses already carry what the features add.

**Cost.** Two trainings of about 3 to 10 GPU-hours each, about 3.4 to sample, on D16's blind round. Run kind: tries a new
idea. Sources: T2I-Adapter (Mou et al., AAAI 2024, 2302.08453) and ControlNet (Zhang et al., ICCV 2023, 2302.05543), both
shown on far more data than 500.

### The joint-data curve: the paper's main result, in stages

**The figure.** Joint success (counts and contact both right, read blind, as a share of the 626) against the number of
real joint training scenes on a log scale: 100, 330, 500, 1,000, 3,000 and 6,546. Three lines: the joint model with its
fair controls, the current correction, and the best small-data correction. Each point at one try and at four tries
picked, since four tries can hide a weaker model. Every joint-data use counted, validation included. The target line is
D13's 607 minus 10: 597 of 626 (0.954).

**Stage A, from runs already approved.** D5 (correction and joint model at 100 and 500, one try), D14 (current
correction at 500 and 1,000, four tries), D15 (current correction at 6,546 with joint-free layouts), EXP-G-06 (joint model
with layouts at 6,546). Gives the first points of two lines.

**Stage B, the winner.** The best of D14 with augmentation, D16, D17, D18 and D22 at 500 becomes the third line, trained
at 330, 1,000 and 3,000 too.

**Stage C, the fair rival.** At each size, a joint model pretrained on the pooled single-colour renders, then trained on
the same joint scenes, given the same layouts, the same four tries and the same pick.

**Stage D, confirmation.** Three draws of the subset at 330, 500 and 1,000 (EXP-G-05's draws), validation carved from
inside each subset, and the matched-compute comparison (joint success against measured GPU time per picture).

**What would make the figure say what the screenshot draws.** The best small-data line at or above 597 by 1,000 scenes,
with the rival line below it at every size by more than the spread between draws. **What would sink it.** The rival
line within that spread of ours at 500 and above once it has pretraining, layouts and the same tries.

**Cost, before measured rates replace it.** About 290 GPU-hours for one draw of all three lines at six sizes, about 550
with three draws at three sizes, and one blind round per size. Stage A is already paid for.

## 2026-12-06 09:24 UTC: the prep session's adversarial review, steps 1 to 5, and three designs that wait on a result

The supervisor accepts the review's four critical findings
(`artifacts/decks/paper-1-supervisor-prep/review/adversarial-review-prep-session.md`): the 626 has become a development
set; touching-distance layouts give part of the contact; the 622 against 507 contact gap compares different pick
rules; G-04 needs a second anchor, validation inside the budget, a refutation line and a copying gate. This section
registers the review's cheap steps 1 to 5 as D23 to D26 and the G-04 revision, then three designs that run only when
a named result arrives (D27 to D29). Every bar below is written before any of these runs exists. Reviewer spread on
identical pictures is about 5 (the rule-layout pictures read 614 and 621 on their own sheet, 609 and 616 on another).

### D23: the frozen recipe, read once on the sealed set (review step 1)

**Question.** Do the best version's shares of counts right and contact survive on starting noises it was never
tuned or judged on?

**What is frozen.** A file committed before sampling, `paper1-sealed-recipe.json`, listing the SHA-256 of every
checkpoint (three experts, the weaker experts used by autoguidance, the correction with its layout fine-tune, the
counter), every sampler setting (32 Heun steps, late weight 0, autoguidance on steps 23 to 31 at weight 1.5, step-14
repair, step-18 removal with look-ahead, four tries with D9's pick), and the layout source. Two recipes are frozen:
**the paper's recipe**, with rule layouts (D15), which uses no joint scene at sampling; and **the training-layout
recipe** (D13), for the record. The sealed set is EXP-F-07's cases (seeds 60,000 to 60,255). The joint model's five
tries, picked with D9's rule (D24), are sampled on the same cases. All three go into **one** blind round on one sheet;
the set is then spent, and a second sealed set is drawn for the paper's final number if this one decides anything.

**Pass marks, on the share of cases, per recipe.** **Survives:** counts right and contact each no more than 3
percentage points below the same recipe's share on the 626 (the paper's recipe: 0.981 counts, 0.992 contact on its
own sheet; the training-layout recipe: 0.986 and 0.982). **Measurable selection:** either share more than 5 points
below. **Inconclusive:** between 3 and 5. With about 256 cases and a share near 0.98, the 95 percent sampling
interval is about ±1.7 points, so a fall past 3 points is more than chance.

**Prediction.** Both recipes fall 1 to 3 points: survives. A surprise would be a fall past 5 points, since the
recipe's choices were each a few cases wide.

**Cost.** About 3 sampling hours, one blind round. Run kind: test of the evaluation itself.

### D24: the joint model's own five tries, picked with our rule (review step 2)

**Question.** How much of the best version's contact lead over the joint model comes from the pick rule?

**What changes.** Only the pick. The joint model's five saved tries per case at full data (the best-of-five rows
behind counts 607, contact 507) are re-picked with D9's rule: the first try whose counts are right and in which a red
and a blue object touch, read by the same counter and contact check our tries use. No sampling. The new picks are
read blind on one sheet with the paper's recipe's pictures for the same 626 cases.

**Identity check.** Re-picking with the old counts-only rule reproduces the saved picks exactly (626 of 626).

**Decision, for the paper's sentence.** **The lead stands:** ours at least 20 cases ahead on contact on the shared
sheet. **No lead:** within 10. **Inconclusive:** 10 to 20. From now on, the paper quotes no contact comparison in
which the two sides use different pick rules. Calls are reported beside it (the joint model's five tries cost 333
calls, the best version's four about 1,700), and a matched-call comparison is a later run, since only five joint
tries were saved.

**Prediction.** The joint model's contact rises from 507 to between 560 and 600, and our lead falls from about 110
to 15 to 55 cases. A surprise would be the joint model at or above us, which would make contact a pick effect.

**Cost.** CPU and one blind round. Run kind: fairness check.

### D25: layouts moved 2 to 3 pixels apart (review step 3)

**Question.** Does the correction draw contact itself, or does it draw what the layout tells it?

**What changes.** Only the layout. With the paper's recipe's rule layouts, for each case the touching red-blue pair is
moved apart along the line joining their centres until the gap between their rims is 2.5 pixels (the rule's touching
distance plus 2.5 pixels); every other centre is unchanged. **One try, no pick and no removal step**, since the pick
selects touching tries and would hide the effect. Against the same seeds with unmoved layouts, also one try with no
pick. 626 cases, read automatically for contact, with a blind read of 150 cases drawn at random (75 per layout) to
check the automatic read.

**Read.** The ratio of contact shares, moved over unmoved. **Learned:** 0.90 or above (the pictures keep touching).
**Follows the layout:** below 0.50. **Partly:** between. The same probe runs on the joint model given layouts
(EXP-G-06) when it exists, so that the paper can say whether ours learned contact more than the rival did.

**Prediction.** About 0.6 to 0.75: partly. The correction was trained on scenes whose centres touch, so it has some
pull towards contact, but the layout input dominates where objects go.

**Cost.** Two one-try runs of 626 cases, about 1 GPU-hour together, and a small blind round. Run kind: tests what the
result means.

### D26: accuracy of the reviewers by method, and the two other training seeds (review step 4)

**F-08 split by method.** EXP-F-08's agreement with the anchors (renders of known answer and the owner's hand calls)
is reported separately for the best version's pictures and the joint model's, and for each kind of call (too few, too
many, contact). **Rule, set now:** no comparison between two methods is quoted in the paper where the reviewers'
accuracy on those two methods differs by more than 0.03 on that kind of call. If fewer than 50 hand-called anchors
exist for either method, the owner hand-calls up to 50 more per method (about 40 minutes), and that is an instruction
for the owner, not a task for a session.

**F-02, the other two training seeds.** The correction's training seeds 1 and 2 (automatic counts 430 and 384 against
seed 0's 433) are each sampled with the paper's recipe and read blind on one sheet with seed 0. **Rule, set now:** a
gain between two versions is quoted only if it exceeds the spread between these three seeds; the paper reports the
mean and the range across seeds.

**Prediction.** Reviewer accuracy within 0.03 between methods on counts, but not on contact, where the joint model's
1-to-2-pixel gaps were read as contact 19 times against 5 for ours (QI13). Seed range on the best version 5 to 20
counts, smaller than the automatic one-try spread of 49, because the pick and repair absorb part of it.

**Cost.** About 7 sampling hours for the two seeds, reviewer time, and up to 40 owner minutes.

### The G-04 revision: what the joint-data curve must show (review step 5)

These replace or add to G-04's rules for every cell of the joint-data curve (EXP-G-05 and D29). D14 keeps the bars it
was registered with; its verdict stands as registered, and its "target met" line (within 10 of the full-data result)
is noted here as inside the spread between sheets, so the curve reads both sides on one sheet.

1. **Two targets.** T_main is 0.9 times the joint model's full-data score, as G-04 says. T_self is 0.9 times the
   correction's own full-data score. Where a method already exceeds a target at the smallest size, its needed size is
   reported as a lower bound, not a number.
2. **Validation counts as joint data.** At each size N, the checkpoint is chosen on 10 percent of the N scenes (at
   least 10), held out from training and counted inside N. The 300-scene validation set is not used for any cell of
   the curve.
3. **Copying gate.** A cell meets a target only if the share of pictures whose nearest training scene is closer than
   the nearest held-out joint scene is at most 0.10.
4. **Counter inside the budget.** The counter used for the pick and the removal is trained on single-colour renders
   only (D20 or D27), or on at most the cell's N joint scenes, and the caption says which.
5. **The curve, not a crossing.** Both-right share against N, with bootstrap intervals over three draws of the subset
   and over cases.
6. **The refutation, written now.** The data claim fails if the lower 95 percent bound of the efficiency ratio is at
   or below 1 at every size up to 500, or if the strongest joint rival (given the same layouts, augmentation, tuning
   budget and pick) reaches the target with no more than twice the correction's N. Correction and rival within the
   spread between seeds at every N is inconclusive, and the curve is reported as it stands.

### D27: a counter trained on single-colour renders laid over each other (runs only if D20's in-method test fails)

**Trigger.** D20's stage 2 counts more than 5 below D14's 500-scene set on their shared sheet.

**What changes from D20.** The training pictures. Each composite is built from one red and one blue single-colour
render: the blue render's object pixels (from its rebuilt masks) are pasted onto the red render, the nearer object
drawn on top using the scene files' camera depths. In half the composites one blue object is first moved so its rim
meets a red object's rim (from the masks); in a quarter, so the two overlap by 5 to 20 percent of the smaller object's
area. 6,000 composites, plus D20's 3,000 red, 3,000 blue and 500 empty renders; centre maps from the scene files;
same network, noise levels and checkpoint rule as D20. No joint scene is used in training or in choosing the
checkpoint.

**Stage 1.** On the 3,273 held-out joint renders: **go** at 0.95 or above per colour and 0.96 or above on the
renders where a red and a blue object touch (D20 read 0.913 there).

**Stage 2.** D20's stage-2 bars, unchanged: inside the best version, against D14's 500-scene set on one sheet, counts
no more than 5 below and contact no more than 8 below.

**Prediction.** Stage 1 at about 0.96 on touching renders; stage 2 passes with a 0.5 chance, since pasted objects
lack the shadows and reflections real contact makes.

**Cost.** 2 to 5 GPU-hours to train, about 1.7 to sample, one blind round.

### D28: a joint rival pretrained on every single-colour render (runs only if the simpler rival loses)

**Trigger.** EXP-D-04 (a joint model initialised from an expert) trails the correction by more than the spread
between seeds at 500 scenes, with both given the same layouts, augmentation and pick. If D-04 matches the correction,
the data claim is already refuted at that size and D28 is not needed.

**What is trained.** A joint model of the experts' size (EDM2-xs), first trained on all 30,000 single-colour and
empty renders with two count inputs (red count, blue count; the absent colour's count is 0), then fine-tuned on the
same joint subsets as the correction (500 and 1,000 scenes, the same draws), with D14's augmentation, the layout
input from the first fine-tuning update, the G-04 revision's validation inside N, and a hyperparameter search of the
same budget the correction had (three learning rates). Sampled with four tries and D9's pick, with the same counter.

**The comparison.** Against the correction at the same N, both read blind on one sheet, under the G-04 revision.
**Our claim holds at this N:** the correction ahead on both-right share by more than the spread between seeds and
outside the bootstrap interval. **Refuted at this N:** the rival within that spread or ahead. Reported at both sizes.

**Prediction.** The pretrained rival closes half or more of the gap D-04 left at 500 scenes, and trails by less than
the seed spread at 1,000. A surprise would be the rival ahead at 500: that would mean single-colour pretraining, not
frozen experts with a correction, is what carries the small-data result.

**Cost.** About 20 to 40 GPU-hours for the pretraining once (to be replaced by the full-data joint model's measured
training rate), about 5 to 10 per fine-tune, and one blind round per size.

### D29: the best version at 330 joint scenes (runs only if D14's 500-scene set meets its target)

**Trigger.** D14's better 500-scene set (with or without augmentation) reads counts at least 607 and contact at least
605.

**What changes from D14's winning 500-scene set.** Only the size and the rules of the G-04 revision: 330 scenes drawn
from inside D14's 500 (so the sizes nest), of which 33 are held out to choose the checkpoint, so 297 train and 330 are
counted; the counter is D20's or D27's if either passed its stage 2, otherwise one trained on these 330 only; rule
layouts; the winning set's augmentation choice.

**Pass marks, against D14's 500-scene set on one shared sheet.** **Target met:** counts at least 607 and contact at
least 605, and copying share at most 0.10. **Near:** both at least 600. **Fails:** either below 590.

**Prediction.** Near: counts 600 to 610, contact 600 to 612. The fall from 500 to 330 is smaller than from 6,546 to
500, because counts stopped rising with data by 3,000 scenes in the earlier scaling read.

**Cost.** About 19 GPU-hours (a quarter of D14's measured 75 for four sets), about 1.7 to sample, one blind round.

### Order

D24, D25 and the G-04 revision cost almost nothing and run first. D23 waits only for the recipe file. D26's seeds run
beside D23. D27 waits on D20's stage 2, D29 on D14's 500-scene read, D28 on EXP-D-04. EXP-G-05 stays held until the
review's steps 1 to 7 are done, as the supervisor set.

## 2026-12-06 09:27 UTC: what D21's result means for the waiting designs

D21 drops same-colour pretraining: in single-colour renders with 2 or 3 objects, two objects lie within 1 pixel of
each other in 0.23 of renders (0.15 over all), against the line of 0.50 (half the joint red-blue share); one object
hides part of another in 0.12, against 0.68 for red and blue in the joint scenes. Single-colour adjacency is never
physical contact, because the generator keeps same-colour objects at least 0.25 apart. Three facts it adds:

- **Every joint training scene touches.** The joint pack kept only scenes in which a red and a blue object touch, so
  the red-blue contact share is 1.000 by construction. The correction has never seen a joint scene without contact,
  at any N. D25's layout-shift probe reads against this: a correction that keeps touching when the layout says apart
  may be drawing its training prior rather than a learned interaction, and D25's write-up says so.
- **D27 can start from the rebuilt outlines.** Full object outlines for all 26,546 scenes are at
  `/datasets/mmolefe/poe_repair_min/paper1/paper1-d21-contact/rebuild`, which is what D27's pasted composites need.
- **D28 is kept.** Its pretraining was meant to teach objects and counts, not contact; D21 says single-colour renders
  cannot teach contact, so D28's rival learns contact only from the same joint subset as the correction. That makes it
  a fair rival on contact, and its prediction is unchanged.

## 2026-12-06 12:04 UTC: D30, the joint model given layouts at 500 and 1,000 scenes

### What EXP-G-06 showed

At full data, a joint model given the same layout input, four tries with D9's pick, read blind on one sheet with
D13: contact 624 against D13's 614 (paired 12 against 2, p 0.0065), counts 612 against 617 (13 against 8, not
significant). Its "against" line needed more than 10 and contact is exactly +10, so it reads inconclusive by its rule;
our claim of a lead does not hold. Beside it, deciding nothing: 530 against about 1,681 network calls per picture;
KID 219 against 176 and copying share 0.65 against 0.40, both favouring D13. **At full data the layout, not the
correction, carried D13's contact lead.** The review's finding 2 is measured. Every small-data result (D5, D14, D29,
the curve) is now read against a joint model given layouts at the same N.

### D30: the rival that D14 is read against

**Question.** At 500 and 1,000 joint scenes, does the best version beat a joint model given the same layouts, tries,
pick and counter?

**What is trained.** For each of D14's own subsets (`d0-n500` and `d0-n1000`), a joint model trained from scratch on
that subset by D5's recipe (D5's 500-scene joint model is reused where its recipe matches), then EXP-G-06's layout
fine-tune on the same subset. The base is never EXP-G-06's starting model, which saw all 6,546 scenes and would carry
them into the rival through its weights. Each is trained with and without D14's augmentation (left-right flips and shifts of up to 3
pixels, with the augmentation given to the network and set to none at sampling), so each of D14's four sets has a
rival trained on exactly the same scenes the same way. D14's checkpoint rule (lowest loss on the 300 validation
scenes) is used for both sides, so the pair differs in one thing, the model; the G-04 revision's rules apply to the
curve proper. Sampled with D15's rule layouts, four tries, D9's pick and the same counter as the D14 set it is paired
with.

**The comparison.** Each D14 set against its rival, read blind on one sheet. **Supports the correction at this N:**
ahead by more than 10 on counts or contact, neither more than 5 behind, paired test p below 0.05. **Against:** the
rival ahead by more than 10 on either. **Inconclusive:** otherwise. Reported beside it, deciding nothing: calls per
picture, KID, copying share.

**Prediction.** At 500 scenes the correction leads on counts by 10 to 40, because a 124-million-weight joint model
trained on 500 scenes overfits while the frozen experts already draw objects, and the two are within 10 on contact,
because the layout supplies it. At 1,000 they are within 10 on both. A surprise would be the rival ahead on counts at
500: then frozen experts give no data advantage at all on this task.

**What follows.** If D30 supports the correction at 500, the paper's claim becomes data efficiency at small N, with
lower copying and better KID at full data. If it is against or inconclusive at both sizes, the claim left is about
composing separately trained models at all (the joint model needs joint scenes from the start), and the paper is
rewritten around that, with the layout input credited as the source of contact.

**Cost.** About 70 GPU-hours for the four base trainings and their layout fine-tunes (the supervisor's estimate), about 0.6
sampling hours per set, and one blind round shared with D14's sheet. Run kind: the fair rival for the data claim.

## 2026-12-06 12:56 UTC: D23's sealed seeds, replaced

EXP-F-07's sealed range (60,000 to 60,255) is not sealed: P1-cj sampled seeds 60,000 to 60,341 at count 1, saved every
step's state and trained a classifier on them, and P1-dg read the pictures. The starting noise depends on the seed
alone, so every one of those noises has been seen at every count.

**The new sealed ranges.** Seeds 90,000 to 90,255 for D23's read, and 91,000 to 91,255 for the paper's final number
(the second sealed set D23 names). A search of the paper's scripts and the supervisor record finds no seed in the
90,000s used (ranges in use: the 10,000s for tuning, 20,000 to 20,255 for the 626, the 30,000s for the check set,
50,000 to 51,023, 60,000 to 61,023, 80,000 to 80,255, and the separate 8,090,000 base). **No run, probe, classifier or
reading may sample a seed in 90,000 to 91,999 except D23 and the final read.** The cases are chosen from these seeds
by the same rule that chose the 626 from 20,000 to 20,255, and their number per count is written into the recipe file
before any picture of the method is sampled.

**Nothing else in D23 changes.** Its pass marks are shares (counts right and contact each no more than 3 percentage
points below the recipe's share on the 626), so they hold for whatever number of cases the rule selects.

**D24, automatic read beside it (the blind round decides).** The joint model's five tries re-picked with D9's rule
reach contact 612 against our 613, against a lead of about 110 under its counts-only pick. The prediction was a rise
to 560 to 600 with our lead falling to 15 to 55; the automatic read says the pick rule carried nearly all of it.

## 2026-12-06 18:10 UTC: four designs from the compositional diffusion survey, the guided-search paper and Okawa et al.

The owner asked for these four after reading four papers: the compositional diffusion survey (TMLR submission, under
review, 2026), Compositional Diffusion with Guided Search (Mishra et al., ICLR 2026), Compositional Abilities Emerge
Multiplicatively (Okawa et al., ICML 2023 workshop) and the diffusion survey of Yang et al. (ACM Computing Surveys).
The sampling methods those papers list that this project has already run are not repeated: SuperDiff's adaptive
weights (P1-d, red meets blue 0 of 626), Langevin correctors (contact 501 to 492 to 483), and gating the correction to
fixed masks (HIST-P1-a, 225 against 295).

### D31: the pair no joint scene shows (3 red with 3 blue held out)

**Question.** When no joint training scene shows 3 red and 3 blue together, does the correction draw them better than a
joint model trained on the same scenes? The survey's opening claim (a single model trained on everything generalises
poorly to configurations absent at training) and Okawa et al.'s finding (a single model's ability on an unseen
combination arrives late and needs every concept learned) both predict that composition wins here, and every
comparison so far was made on pairs the joint model trained on.

**What is trained.** One training pack, used by both sides: every touching joint scene of the eight count pairs other
than (3, 3), that is the equal pack's (1, 1) and (2, 2) scenes and the six unequal touching render sets of P1-s, with
no new renders. On it: (a) the correction with the two-count input (`--two-count`, P1-s) and the layout input's
fine-tune, by D13's recipe otherwise; (b) a joint model given layouts and both counts, trained from scratch by D5's
recipe with EXP-G-06's layout fine-tune, as D30 trains its rivals. If the joint model's code has no two-count input, it
is added in the same way as the correction's (two one-hots joined) before anything trains. (c) A counter retrained by
the learned counter's recipe on the same pack, used by both sides for the step-14 repair, the step-18 removal and the
pick; the existing counter has seen 3-and-3 scenes and would carry them into both sides.

**Identity check, before any training.** A per-pair count of the pack's scenes is printed and committed: zero scenes at
(3, 3) and the same file list (one SHA-256 over the sorted paths) for all three trainings.

**Sampled.** The 256 cases of the 626 that ask for 3 red and 3 blue, D15's rule layouts, four tries, D9's pick with the
retrained counter and the pixel contact rule. Both sides on one blind sheet.

**The comparison.** The correction against the joint model on the 256 cases, read blind. **Composition generalises
better:** the correction ahead by more than 10 on counts right or on contact, neither more than 5 behind, paired test
p below 0.05. **Against:** the joint model ahead by more than 10 on either. **Inconclusive:** otherwise. Reported beside
it, deciding nothing: D13 and EXP-G-06 on the same 256 cases (trained with 3 and 3 in their data, a mixed comparison
that shows what holding the pair out cost each side), calls per picture, KID.

**Prediction.** The correction leads on counts right by 20 to 60 of 256, because the experts have drawn 3 objects of
each colour alone, while the joint model must combine "3 red" from (3, 1) and (3, 2) scenes with "3 blue" from (1, 3)
and (2, 3) scenes. The two are within 10 on contact, because P1-aa showed contact transfers to unseen pairs (0.946 of
the all-pairs correction's). A surprise would be the joint model ahead on counts: then the experts give no advantage
even on a pair absent from the joint data, and the paper's composition claim has no support in this setup.

**Cost.** Three trainings: the joint model about 17 GPU-hours (D30's rate), the correction and its fine-tune about 8,
the counter about 2: about 27 GPU-hours, plus about 0.5 sampling hours and one blind round of 512 pictures. It trains a
rival, so it needs the owner's yes typed in the supervisor session. Run kind: the test the paper's claim is built on.

### D32: the pick with no trained counter (CompLift's per-expert lift)

**Question.** Can the pick read counts from the frozen experts themselves, so that it needs no counter trained on joint
scenes? CompLift (Yu and Gao, ICML 2025, arXiv 2505.13740) scores a sample by how much a condition lowers a diffusion
model's denoising error. Here the red expert's error on a finished picture, told 1, 2 or 3, gives a red count: the count
that lowers its error most. The blue expert gives the blue count the same way. D32 supersedes EXP-E-08's lift arm.

**Stage 1, no sampling.** On the 3,273 held-out joint renders with known counts that the learned counter scores 0.9988
on, the lift count is computed for each colour: the error averaged over 8 noise levels spread from 0.2 to 5 and 4 noise
draws at each, with the same draws for every count. **Go:** agreement with the true count at least 0.95 for red and for
blue. **Stop:** below 0.85 for either, and D32 ends there. **Between:** the noise levels are not re-tuned; D32 reports
the agreement and ends. The red expert never saw a blue object, so the blue objects are what this stage measures.

**Stage 2, sampling only, if stage 1 goes.** D13's saved four tries on the 626, picked two ways: D9's rule as it stands,
and D9's rule with the counter's count read replaced by the lift count (the pixel contact rule unchanged). Only the pick
differs; the step-14 repair and step-18 removal keep the learned counter, and the write-up says so. **Pass:** the lift
pick within 5 of D9's pick on counts right and on contact, read blind on one sheet. **Fail:** more than 10 below on
either. **Inconclusive:** between.

**Prediction.** Stage 1 goes for 1 and 2 objects and is weakest at 3 with objects touching: overall about 0.93, just
under the line. A surprise would be agreement above 0.98, which would make the counter unnecessary in the pick.

**Cost.** Stage 1: 3,273 renders × 2 colours × 3 counts × 32 expert calls, about 630,000 calls of a 124-million-weight
network at 64 × 64, about 2 GPU-hours. Stage 2: 626 × 4 tries × 192 calls, under 1 GPU-hour, and one blind round. Run
kind: removes a joint-data part from the paper's recipe.

### D33: each expert weighted by place (region-wise weights, after Divide-and-Denoise)

**Question.** With no correction and no joint scene, does letting each colour expert's region adapt during sampling,
starting from the rule layout, draw better pictures than holding the same regions fixed? Divide-and-Denoise (Gupta,
Barabanshchikova, Garg, Kaski and Jaakkola, ICML 2026, arXiv 2606.14756) reallocates every pixel among the experts at
each step. If it works here, it is the curve's point at zero joint scenes. The rule as the paper states it, with page
numbers, is in `/datasets/mmolefe/poe_repair_min/paper1/paper1-d33-rule/rule.md`.

**What is taken from the paper, and what is substituted.** The composition is the region sampler's formula with soft
weights, D_empty + Σ_i Q_i ⊙ (D_i − D_empty) for i in red and blue, with Q_red + Q_blue at most 1 at every pixel and the
empty-scene expert taking the remainder (it stands where the paper's fictitious player stands). The update is the
paper's Theorem 3.1, equation 4 (page 4): Q^t_ij ∝ exp(−⟨λ*, φ_ij⟩ + u_ij/β_t) · Q^{t+1}_ij, normalised over the three
players at each pixel, with proportional fairness (each colour at least 1/2 of its total utility, Example 1), λ* from
the dual of equation 5, and β_t = 0.01. Three substitutions, each stated in the write-up:
- **Utilities from the empty-scene expert.** u_ij is the share of ||D_i − D_empty||² that sits at pixel j, in place of
  the paper's same-model conditional minus unconditional score. The colour experts were trained with the count label
  always present, so they have no unconditional output; the empty-scene expert is the shared unconditional the plain sum
  already subtracts. The utilities are blurred with the paper's Gaussian of kernel 5 and clipped at their 99th
  percentile before normalising (the paper does not state its clip value).
- **The allocation starts from the layout.** Q at the first step is each colour's disks (the measured object radius
  around D15's rule-layout centres) with a Gaussian edge of 1 pixel and a floor of 0.01 everywhere, in place of the
  paper's uniform start. A floor is needed because the update multiplies, so a weight of exactly 0 could never grow.
- **No guidance term.** γ = 0: the sampler is the deterministic 32-step Heun, so the paper's DDIM noise scale (to which
  it ties γ) is 0 here, and Appendix A.3 (page 17) allows the term to be dropped.

**The comparison.** Both with D15's rule layouts, one try, no pick, no repair, no removal, no correction, the same seeds:
(a) the starting weights above held fixed for all 32 steps (a soft-edged region sampler built from the layout; the
existing `region_denoiser` reads lone pictures' outlines and is not used); (b) the same starting weights updated at each
step by the rule above. Only whether the weights adapt differs. **Identity:** with the utilities set to zero, (b)
reproduces (a)'s pictures exactly at seeds 0 to 7; with every weight one and no floor, (a) reproduces the plain sum's
pictures to within 1 grey level at seeds 0 to 7. **Read:** the 626, automatic, and a blind round of 150 cases (75 per
side). **Better:** (b) ahead by more than 10 on counts right or contact, neither more than 5 behind. **No better:**
within 10 on both. **Worse:** (a) ahead by more than 10 on either. Reported beside it, deciding nothing: the paste of
lone pictures on the same cases, the zero-joint-data line every method must beat.

**Prediction.** No better: the layout's regions already put each colour in its place, and adapting them moves only the
borders, where contact is decided, by a few pixels. A surprise would be (b) above the paste on contact, since no
correction-free composition here has reached it.

**Cost.** Two one-try runs of 626, about 1 GPU-hour (the update adds three small per-pixel solves per step, no network
calls), one small blind round. Run kind: the zero-joint-data point.

### D34: tries pruned at step 14 (after Compositional Diffusion with Guided Search)

**Question.** Can the paper's recipe keep its counts and contact at a fraction of its calls by dropping weak tries
partway, as CDGS prunes candidates during denoising? Calls per picture (about 1,700 against the joint model's 333) are
the recipe's weakest number.

**The comparison.** The paper's recipe (D15's rule layouts, four tries, D9's pick) against the same recipe that runs
the four tries to step 14, reads each try's clean prediction there with the learned counter (the read the step-14
repair already makes), keeps the one try with both counts right, or the first try if none, applies the repair to it
and finishes only that one. Only the pruning differs. CDGS ranks by a likelihood score from inverted trajectories;
the counter's read is used here because the recipe already makes it, and the write-up says so. **Identity:** with
pruning off, the pictures equal the paper's recipe's at seeds 0 to 7 exactly. **Read:** the 626, blind, one sheet.
**Pass:** calls per picture at most 0.6 of the recipe's, and counts right and contact each within 5 of it. **Fail:**
either more than 10 below. **Inconclusive:** between.

**Prediction.** Calls fall to about 0.45 of the recipe's, counts within 5, contact 5 to 15 below, because contact is
decided after step 14 and four finished tries give the pick four chances at it: inconclusive or fail on contact. A
surprise would be contact within 5, which would make the four full tries unnecessary.

**Cost.** One run of 626 at about half the recipe's calls, about 1 GPU-hour, one blind round. Run kind: cost of the
method.

**Order.** D31 first: it answers whether the paper's composition claim holds at all, and its trainings can run beside
D30's. D32, D33 and D34 need no training and run on any free card.

## 2026-12-06 19:30 UTC: D35, where and when the correction acts

### D35: where and when the correction acts

**Question.** At each step, is the correction spread over the picture or concentrated near the places where red meets
blue? Finished pictures already show half the answer: on the plain sum, every object becomes a dark red-and-blue blend at
one place (both experts, given the same starting noise, put their objects at the same places), while the best version
draws separate red and blue objects elsewhere (sheet of seeds 20,001 to 20,004 at counts 1 to 3, plain sum from
`paper1-first-row-plainsum` against D13's first try from `paper1-d13-tries-626`). So the correction must at some point
decide which place belongs to which colour, a decision over the whole picture. What is not known is whether, after that,
its work narrows to the seams. If it does, the interaction splits into two parts with different data needs: deciding
places (given by the layout, which needs no joint scene) and drawing contact (local, and learnable from patches around
contacts, of which a few hundred scenes hold a few thousand).

**What is run.** D13's recipe, one try, on 96 touching cases of the 626 (the first 32 seeds of each count), recording at
every one of the 32 steps the plain sum's guess, the corrected guess and their difference (the correction), and the
correction network's last hidden layer. **Identity:** with recording on, the finished pictures equal D13's first try at
seeds 0 to 7 exactly.

**Three readings.**
1. A sheet: the plain sum's guess, the corrected guess and the correction as a heat map, at steps 0, 8, 14, 22 and 31,
   for 6 cases (2 per count), each beside its finished picture.
2. One curve per step: the share of the correction's energy (its squared size summed over pixels) within d pixels of
   the nearest red-blue contact in the finished picture (the pixel contact rule), for d from 1 to 10, beside the share of
   picture area within d pixels (what a correction spread evenly would give).
3. The hidden layer at pixels within 2 pixels of a contact and at pixels more than 8 away, projected with UMAP, coloured
   by near or far and by step. Distances in the projection are not to scale; it shows grouping only.

**Read, on reading 2, at d = 3.** **Local late:** at steps 22 to 31 the energy share at least 3 times the area share.
**Global early:** at steps 0 to 8 at most 1.5 times the area share. Each is judged on its own; neither is a pass or fail
of the method. **Both hold:** a correction that works only on the late steps, with a view capped at about 7 pixels and
trained on patches around contacts, is designed next, and the layout carries the early steps. **Local late fails:**
contact drawing is not a seam rule here, the patch idea is dropped, and the write-up says so.

**Prediction.** Global early (about 1.0 to 1.3 times the area share at steps 0 to 8) and local late (about 4 to 8 times at
steps 22 to 31), with the switch between steps 12 and 18, where counts settle and the step-14 repair acts.

**Cost.** 96 cases at one try with recording, under 0.5 GPU-hours, and CPU for the readings. No training, no blind round.
Run kind: tells the next design what to build.

## 2026-12-06 20:05 UTC: D36, what the correction holds, found before it is named

### D36: open discovery in the correction's hidden layer, then perturbation

**Question.** What parts has the trained correction learned on its own, and what does each part do to the picture? The
method borrows the order used to understand language models: find the parts in the hidden layer without naming them in
advance, name them afterwards by looking, and only then push on each one to see what it changes. No part is assumed:
not a count part, not a touching part.

**Stage A, discovery (no prediction about what is found).** Input: D35's recordings of the correction's last hidden layer
(every pixel, every step, 96 touching cases). Two views of the same activations:
1. A sparse dictionary: a sparse autoencoder with 64 features, trained on all recorded pixel activations to reconstruct
   them with few features on at once (the method used to find interpretable features in language models). Kept only if it
   reconstructs at least 90 percent of the activations' variance; otherwise the feature count is doubled once.
2. The 16 leading principal components, as a plain check that the dictionary is not inventing structure.
For each feature: a gallery of the 12 picture patches (9 by 9 pixels, from the finished picture and the step's guess)
where it fires most, a map of where it fires over 4 whole pictures, and the steps at which it fires. **Naming is done
blind:** reviewer agents shown only a feature's gallery write a short description of what the patches share, before any
renderer truth is attached. **Then** each feature's activation is compared with the renderer's truths at each pixel (on a
contact, on an object's edge, inside an object, on floor, in a shadow, which object is in front, the case's count, the
step), and the blind description is marked as matching the truth it correlates with most, or not.

**Stage B, perturbation.** The 8 features carrying the most of the correction's output (each feature's share, through
the network's output layer) and one random direction of the same size are each, in turn, set to zero and doubled in the
hidden layer at every step, on 64 cases (the first 64 of D35's 96), one try, D13's recipe otherwise. **Identity:** with
no perturbation, pictures equal D35's at seeds 0 to 7 exactly. For each perturbation: the same seed's picture before and
after, the map of changed pixels, and counts right and contact by the automatic read. **A feature counts as doing
something** when its change in counts right or contact over the 64 cases is at least 5 cases and at least 3 times the
random direction's change; otherwise it is recorded as having no measurable effect. That is the only bar. Every feature's
pictures are kept, whatever its effect.

**Expectation, written so a surprise is visible.** Not a prediction about the parts: at least one feature fires mostly
within 2 pixels of contacts after step 14. A surprise would be no feature tied to contact at all, which would mean the
correction draws contact through parts spread over the whole picture.

**Cost.** Stage A: the dictionary on one card, under 1 GPU-hour, and one blind naming round of 64 small galleries. Stage
B: 18 one-try runs of 64 cases, about 1.5 GPU-hours. Waits for D35's recordings. Run kind: understanding what was learned.

## 2026-12-06 20:40 UTC: D32 stops, and what its saved errors show about the experts

**D32 stops at stage 1 by its rule** (supervisor's read): the lift count agrees with the true count on 0.349 of the 3,273
renders for red and 0.316 for blue, against a stop line of 0.85; the learned counter scores 0.998 and 1.0 on the same
renders. The prediction was about 0.93.

**Why, from `paper1-d32-lift/errors.npz`** (no new run; the denoising errors already saved, averaged over the 8 noise
levels and 4 draws, the count with the lowest error taken as the call). Each expert's call follows the total number of
objects in the scene, red and blue together, capped at 3, far better than its own colour's count:

| Expert | Agreement with its own colour's count | Agreement with the total number of objects, capped at 3 |
|---|---|---|
| red | 0.443 | 0.762 |
| blue | 0.369 | 0.872 |

With one red object, the red expert calls 3 on 0.07 of renders when there is one blue object, 0.42 when there are two
and 0.72 when there are three. Each expert was trained on scenes holding only its own colour, so nothing in its training
separated "how many objects" from "how many objects of my colour": its count label means the number of objects.

**What this explains.** In the plain sum both experts are told k, and each pulls the scene towards k objects of any
colour; the two pulls agree on one set of k places, so the sum draws k objects, each a red-and-blue blend, where 2k
separate objects were asked. The finished plain-sum pictures look exactly like that (seeds 20,001 to 20,004: one blend
at counts 1 and 1, two at 2 and 2, three at 3 and 3; `paper1-first-row-plainsum`). The correction's first job is
therefore to split k shared objects into k red and k blue at separate places, which is the job the layout input does
with no joint scene. A count of the blobs in all 626 plain-sum pictures, by colour-blind object count, would test the
k-objects reading on every case; it is not yet run.

## 2026-12-06 21:15 UTC: D35's read, D33's read, and one more reading of D35's recordings

**D35 (supervisor's read).** The correction's energy within 3 pixels of contact is 8.1 times the area share at steps 0
to 8 and 13.8 times at steps 22 to 31; per step the ratio rises from 7.1 to a peak of 16.6 at step 19. **Global early
fails** (line: at most 1.5) and **local late holds** (line: at least 3). The design named a next build only for both
holding or for local late failing, so neither follows: the late-only correction on contact patches is not supported by
D35 and is not designed. The prediction (1.0 to 1.3 early, 4 to 8 late) was wrong early and low late. The reading is
confounded early: then the correction reshapes whole objects, and the touching objects' edges are where contact pixels
sit, so the ratio measures "on the touching objects" as much as "at the seam".

**D35b, written before it is computed: the seam against other object edges.** On the same recordings, the energy within
3 pixels of contact (per pixel of that band) divided by the energy within 3 pixels of object edges more than 6 pixels from
any contact (per pixel of that band), per step. This compares two kinds of object edge, so whole-object reshaping cancels.
Object outlines and contact come from the finished picture by the pixel rules D35 used. **Seam-specific late:** the ratio
at least 3 at steps 22 to 31. **Edge-wide late:** at most 1.5 there. Between: inconclusive. The same lines are reported at
steps 0 to 8, deciding nothing. **If seam-specific late holds,** a correction with a view capped at about 7 pixels on the
steps after the step-14 repair, beside the existing correction on the steps before it, is designed next. **If edge-wide,**
the correction's late work is about object edges in general (outline sharpening that a joint model also learns), and the
patch idea is dropped. Prediction: about 3 to 5 late, about 1 to 2 early. Cost: CPU minutes on saved recordings, no run.

**D33 (supervisor's read).** Better than fixed by its lines: blind contact 60 against 9 of 75, with 13 of the adapted
pictures called blended. The fixed arm is close to broken (automatic contact 0 of 626), so the win says little about
region weighting, and the paste of lone pictures (counts 207 to 236, contact 517 to 546 of 626) beats both: the paste
stays the zero-joint-data line. The prediction, no better, was wrong.

**D35b (supervisor's read): inconclusive.** Energy per pixel at the seam against energy per pixel on object edges more
than 6 pixels from contact: 2.01 at steps 22 to 31 (lines: at least 3 seam-specific, at most 1.5 edge-wide) and 1.94 at
steps 0 to 8. Per step it holds near 1.8 to 2.0, peaks at 2.76 at step 19 and falls to 1.39 at step 31; no step reaches 3.
57 cases, a seam band of 83 pixels and an edge band of 470 pixels per case. The correction works about twice as hard at
the seam as on other edges, at every step, so neither named outcome holds: the patch-only correction is not designed. The
prediction (3 to 5 late) was too high.

**D34 (supervisor's read, blind): fails.** Pruning at step 14 brings calls to 0.544 of the recipe's, but counts right fall
to 555 against 609 and contact to 499 against 621 on one sheet; paired, contact is 0 cases only pruned against 122 only
the recipe. The prediction (contact 5 to 15 below) was far too mild: contact is decided after step 14, and four finished
tries are what reach it. The step-14 choice read the step-14 preview with the learned counter, as the design says; the
design's aside that the repair makes the same read was wrong (the repair reads that preview with the blob counter), and
the choice of counter changes nothing in the verdict. The recipe's call count is a cost of reaching contact, not waste.

**D36 (supervisor's read): the expectation fails.** No feature fires mostly near contact (largest near-contact share
0.145, median 0.041, against 0.5); contact is no feature's best truth (largest correlation +0.21). Blind names matched the
renderer's truths for 57 of 128 features, and features named "red-blue contact" are object features. Zeroing the top 4
features meets the bar (counts and contact change, in cases of 64: feature 18 −38 and −31, 125 −5 and −27, 107 −9 and −5,
12 −11 and −21); features 5 to 8, every doubling and the random direction do nothing.

**Unregistered look at D36's saved pictures: the strong features are colour owners.** Red and blue pixel areas (red: R
exceeds G and B by 40 grey levels; blue: B exceeds R by 30 and G by 15) in each of the 256 finished pictures of
`paper1-d36-perturb/none/c*/count-*/`, against the same picture with a feature zeroed. Feature 18 off: blue area kept at a
median 0.12 of its normal size and mostly gone (under 20 percent) in 142 of 256 pictures, red kept at 0.97 and gone in 8.
Feature 125 off: red kept at 0.06 and gone in 186, blue kept at 1.48 and gone in 2. Feature 12 off: blue gone in 95, red in
1. Feature 107 off: red kept at 0.69, gone in 14, blue untouched. Random direction: both at 1.00, none gone. This is a
reading made after the result with thresholds chosen on the spot, so it decides nothing; it says the correction's
strongest parts each carry one colour's objects, which matches the experts' colour-blind counting (2026-12-06 20:40 UTC
section): the correction's main work is deciding which objects are red and which are blue.

## 2026-12-07 08:30 UTC: the outside review of the interpretability brief, the count finding re-read, and four designs

**Source.** An outside assistant's 38-page answer to `language-model-ideas-brief.md`, uploaded as
`Paper_1_Mechanistic_Interpretability_Verbatim_1.pdf`. Its three main citations were checked: Bradley, "Local Mechanisms of
Compositional Generalization in Conditional Diffusion", ICML 2026 spotlight, PMLR 306:9531 to 9565, arXiv 2509.16447 (a
CLEVR model trained on 1 to 3 objects generalises to 6 or 9 only when its conditional score is local, and enforcing locality
in the architecture restores it); Tinaz, Fabian and Soltanolkotabi, "Emergence and Evolution of Interpretable Concepts in
Diffusion Models", NeurIPS 2025, arXiv 2504.15473; Dahary et al., "Be Decisive: Noise-Induced Layouts for Multi-Subject
Generation", SIGGRAPH 2025, arXiv 2505.21488. The two 2026 preprints it cites (arXiv 2605.27813 and 2606.31699) are not
checked.

**The count finding, re-read against the review's first control.** On D32's saved errors (`paper1-d32-lift/errors.npz`,
3,273 renders, call = the count label with the lowest error averaged over 8 noise levels and 4 draws), a constant call of
3 agrees with the total count capped at 3 on 0.842 of renders, above the red expert's 0.762 and below the blue expert's
0.872. The agreement with the capped total therefore does not by itself show that the experts count all objects. What does
show it is the slice where the own colour is held fixed: the red expert's mean call with exactly 1 red object is 1.69,
2.29 and 2.70 as 1, 2 or 3 blue objects are present (518, 380 and 279 renders), and with exactly 2 red objects it is 2.57,
2.88 and 2.96. The blue expert's mean call with 1 blue object is 1.91, 2.66 and 2.96 as red goes from 1 to 3. The other
colour's objects raise the call, so the experts' count condition responds to objects of both colours, but these are
whole-picture errors on renders whose geometry also changes with the count, so the mechanism (counting the other colour
as one's own, or reacting to the extra geometry) is not separated. Agreement by noise level, own colour against capped
total, red: 0.36 against 0.56 at noise 0.2, 0.39 against 0.83 at 0.79, 0.49 against 0.59 at 5.0; the gap is largest at
middle noise.

**What the review proposes that this project has already run.** Routing each expert's difference from the empty-scene
expert through soft layout regions with a shared input is D33's arm (a): counts right 10 and contact 0 of 626. Object slots
are P1-y (+22 counts, passed). A named auxiliary head that does not steer generation is P1-az (failed). Sparse features of
the correction are D36, whose strong features each carry one colour's objects.

### D37: the count condition, with geometry held fixed

**Question.** When only the colours of a scene's objects change, does an expert's preferred count follow its own colour's
count or the total? And which pixels does the extra count explain?

**What is made.** 200 scenes of 3 objects each, every scene rendered four times with only the colours changed: 3 red, 2 red
and 1 blue, 1 red and 2 blue, 3 blue (shape, size, material, position, light and camera fixed), with per-object masks. The
supervisor first checks that the renderer that made the 3,273 can re-render a scene with colours changed and emit masks;
if it cannot, the design waits and says so (recolouring pixels of existing renders is not a substitute, since metal and
shadow do not recolour cleanly).

**The comparison.** The red expert told 1, 2 and 3 at D32's 8 noise levels and 4 draws on each of the four versions of each
scene; the blue expert the same. **Read 1, the call:** the red expert's mean call on the 1-red-and-2-blue version. **Own
colour:** at most 1.6. **Total:** at least 2.4. **Mixed:** between. The blue expert is read the same way on its 1-blue
version. Reported beside it, deciding nothing: the constant call of 3. **Read 2, where the count is spent:** the error per
pixel inside the other colour's object masks, at label 3 against label 1, at noise 0.79 to 2.0. **Explains the other
colour's objects as its own:** at least 20 percent lower at label 3 while the error inside its own masks changes by less
than 10 percent. **Identity:** the 3-red version's red-expert errors match D32's pipeline on the same image to within
floating-point rounding when that image is passed through both.

**Prediction.** Mixed, about 2.2 for red, and read 2 holds: the expert treats the other colour's objects as extra objects
of its own colour. A surprise would be own-colour counting, which would mean the blends come from shared places, not
shared counts.

**Cost.** 800 renders (CPU) and 2 experts × 3 labels × 8 noise levels × 4 draws × 800 images = 153,600 network calls,
about 1 GPU-hour. Run kind: mechanism evidence for the paper.

### D38: each expert sees only its own objects (scoped inputs)

**Question.** D33's arm (a) routed each expert's output to its layout regions while both experts looked at the same noisy
picture, and it drew almost nothing right (counts 10, contact 0 of 626). If each expert is also shown a version of the
noisy picture with the other colour's objects removed, does it stop fighting over them?

**How the view is made, with no new network.** At each step the three experts run on the shared state x as now. The red
expert's view is x_R = x − M_B ⊙ (D_B(x) − D_E(x)): inside the blue layout regions M_B (D15's blue disks dilated by 3
pixels, Gaussian edge 1 pixel), the blue expert's predicted object is subtracted, leaving the empty floor with the same
noise. The blue view is the mirror. The red and blue experts then run again on their views, and the output is D33 (a)'s
fixed routing of those second predictions: D_E(x) + W_R ⊙ (D_R(x_R) − D_E(x)) + W_B ⊙ (D_B(x_B) − D_E(x)). Five calls a step
in place of three.

**The comparison.** D33's arm (a) (shared input, routed output) against this (scoped input, the same routed output), D15's
rule layouts, one try, no pick, no repair, no removal, no correction, the same seeds. Only the experts' input differs.
**Identity:** with M_R and M_B set to zero, the scoped run reproduces D33 (a)'s pictures exactly at seeds 0 to 7. **Read:**
the 626, automatic, and a blind round of 150 cases. **Scoping helps:** ahead by more than 10 on counts right or contact,
neither more than 5 behind. **No help:** within 10 on both. **Second reading, deciding whether the zero-joint-data line
rises:** the scoped run against the paste of lone pictures (counts 207 to 236, contact 517 to 546 of 626 in its earlier
reads): **raised** if counts right exceed 246 with contact at least 507.

**Prediction.** Scoping helps (counts about 100 to 200) but stays below the paste: the views hide the other colour's
objects only where the layout put them, and an expert that starts an object elsewhere is not hidden from.

**Cost.** One one-try run of 626 at five calls a step, about 1 GPU-hour, plus D33 (a)'s pictures reused if its code and seeds
match (rerun otherwise). Run kind: the zero-joint-data point, and the first conditioning that acts on the experts' inputs.

### D39: ownership that steers, at 500 joint scenes (waits for D38 and D30)

**Question.** With 500 joint scenes, does a correction trained on top of routed experts beat the ordinary correction, and
does a learned router beat the rule's regions? This is the review's test of an ownership map that is used to compose, as
against one that is only predicted (P1-az).

**What is trained, three corrections on D30's 500-scene subset, D30's correction recipe and seed otherwise.** (A) D30's
existing 500-scene correction (layout input, outputs added to the plain sum), reused. (C) The same correction architecture
trained with its base changed to the routed composition D_E + W_R ⊙ (D_R − D_E) + W_B ⊙ (D_B − D_E), W from the rule
layout's disks as in D38. (D) As C, with W from a small router (a convolutional network of about 200,000 weights reading
the noisy picture, the layout maps and the noise level), trained with the denoising loss plus a cross-entropy on the
renderer's object masks over red, blue and floor, first on 2,000 red-only and 2,000 blue-only renders, then with the 500
joint scenes. A against C changes only the base; C against D changes only where W comes from. **Identity:** one SHA-256 of
the scene list for all three; with W set to one everywhere, C's base equals the plain sum to within 1 grey level at seeds 0
to 7. **Read:** the 626 with the paper's recipe (four tries, D9's pick). **Routing helps:** C ahead of A by more than 10 on
counts or contact, neither more than 5 behind. **The router helps:** D ahead of C by the same margin. Within 10: no
difference. Reported beside it: the correction's energy inside object interiors, against A's.

**Prediction.** C within 10 of A on counts and ahead on contact by 0 to 15; D within 10 of C. The 500-scene correction
already places objects with the layout's help, so routing mostly moves work, not results. A surprise would be C or D
reaching D13's counts (617) at 500 scenes.

**Cost.** Two correction trainings at 500 scenes and a router pretraining, about 10 GPU-hours (to be checked against D30's
logged times), and two reads of 626 at four tries. Needs the joint scenes' object masks; the supervisor checks they exist.
Owner's yes needed. Run kind: a method for the joint-data curve.

### D40: does an expert know which objects are its own (linear probes)

**Question.** The review separates two failures: the experts cannot tell their colour's objects from the other's, or they
can and their count condition ignores it. A linear reader on frozen features answers which.

**What is read.** On D37's renders (if made) or else the 3,273, at noise 0.5, 1.26 and 3.16: the red expert's hidden
features at the end of its encoder, its bottleneck and the start of its decoder (label 1, so the label adds no count), and
the correction's last hidden layer. Linear probes, trained on 80 percent of scenes and read on the other 20 (split by
scene, never by pixel or noise level), for the red count (1 to 3), the total capped at 3, and a per-pixel red, blue or
floor map. **Controls:** the same probe on the noisy picture itself (downsampled to the feature map's size) and on the
same network with random weights. **Knows but does not use:** the red-count probe on the red expert's bottleneck reaches
at least 0.80 held-out accuracy at noise 1.26 and beats the better control by at least 0.15. **Does not represent it:**
within 0.05 of the better control. Between: inconclusive.

**Prediction.** Knows but does not use: colour is visible in the input, and the expert's count condition, trained only on
scenes where its count was the total, has no reason to read it.

**Cost.** Feature extraction on about 1,000 images at 3 noise levels and small linear fits, under 1 GPU-hour. Run kind:
mechanism evidence.

**Noted, not registered.** Matched activation patching (copy features 18 and 125 from a try that separated the colours into
a try of the same case that blended them); an SAE with 192 and 384 features, and one per denoising stage (D36 kept 64
because 64 held at least 90 percent of the variance); object tokens with a shared relation function (Battaglia et al.,
Interaction Networks, NeurIPS 2016), which would follow only if D39's routing helps.

## 2026-12-07 09:10 UTC: the review's interpretability tools, two more designs

D37 and D38 are approved by the owner (typed in the design session, 2026-12-07). The review ranks eight tools (its section
4.3). Where each stands here: linear probes, D40; activation patching, D41 below; sparse features, D36; correspondence
between experts, added to D40; sensitivity of the output to the condition, D42 below; steering along a chosen direction,
P1-v (null) and D36's doublings (no effect); attention maps, P1-k and P1-ae (no gain); low-dimensional maps, D35's UMAP.

**D40, one more read: do the two experts see objects alike.** On the same images and noise levels, the linear centred
kernel alignment (CKA, 0 to 1) between the red and blue experts' bottleneck features, against the red expert with random
weights. Reported, deciding nothing; it says whether one shared object-reader could serve both experts.

### D41: put a colour owner back in one place only (activation patching)

**Question.** D36's feature 125 off removes red objects. Is it an owner of each object where it sits, or a scene-wide
switch? If the feature is restored inside one red object's layout region only, does that object alone come back?

**The comparison.** Count 2 cases of D36's 64 (32 cases, two red objects each), D13's recipe, one try. (a) Feature 125 zeroed
everywhere, as D36. (b) Feature 125 zeroed everywhere except inside the first red object's layout disk (dilated 3 pixels),
where it keeps its normal value. Only the patched region differs. **Identity:** a patch region covering the whole picture
reproduces D36's unperturbed pictures exactly; an empty region reproduces D36's feature-125-off pictures exactly. **Read**
(red pixel area, D36's rule, inside each red object's disk, against the unperturbed picture): **local owner:** the patched
object keeps at least 50 percent of its red area in at least 22 of 32 cases while the unpatched red object keeps at most 20
percent in at least 22 of 32. **Scene-wide:** both red objects keep at least 50 percent in at least 22 of 32. **No
restore:** the patched object keeps at most 20 percent in at least 22 of 32. Otherwise inconclusive.

**Prediction.** Local owner. A surprise would be scene-wide restoration from one region, which would mean the feature
carries "there are red objects" through the network's wide view, not "this object is red".

**Cost.** Two one-try runs of 32 cases, minutes of GPU. Run kind: mechanism evidence.

### D42: where the count label acts in an expert's output (condition sensitivity)

**Question.** Bradley (ICML 2026, arXiv 2509.16447) finds that CLEVR diffusion models generalise to more objects only when
each region's score depends on the conditions that concern it. Here the question is whether changing the red expert's
count label changes its output on red objects only, or on blue objects and floor as well.

**What is read.** On D37's renders and masks, at D32's noise levels 0.5 to 2.0, the change in the red expert's clean guess
when its label goes from 1 to 3, D_R(x, σ, 3) − D_R(x, σ, 1), squared and averaged per pixel inside red masks, inside blue
masks and on the floor; the blue expert mirrored. **Global:** the per-pixel change inside the other colour's masks is at
least 0.5 times the change inside the expert's own masks. **Local to its own objects:** at most 0.2 times. Between:
inconclusive. Reported with it: the 3-red scenes, where every object is the expert's own, as the reference for how much a
label changes an object.

**Prediction.** Global, about 0.7: the label was never local in training. If it holds, the case for D38 (hiding the other
colour's objects) and for object-level conditioning in place of one scene-wide count is direct.

**Cost.** Two extra label values on D37's images, about 0.5 GPU-hour. Waits for D37's renders. Run kind: mechanism evidence.

D40, D41 and D42 are approved by the owner (typed in the design session, 2026-12-07). D39 is not approved.

**D26 part 2 (supervisor's read, blind, one sheet).** The paper's recipe with the correction trained at seeds 0, 1 and 2:
counts right 612, 609 and 614 of 626 (range 5), contact 619, 612 and 618 (range 7), both right 602 on average (range 11).
From here no gain smaller than this spread is quoted as a gain. Bars of "more than 10" in D37 to D42 sit at the edge of it:
a result that clears such a bar by under 5 cases is reported as at the edge of training-seed spread, and D39, which
compares trainings, is read with both of its compared corrections trained at two seeds if it is approved.

**D41 (supervisor's read): inconclusive.** Restoring feature 125 inside the first red object's region brings that object's
red back in 32 of 32 cases, but the second red object also keeps at least half its red in 14 of 32 and keeps at most 0.2
in only 7 (each line needed 22). Both identities pass byte for byte. The patch covers 4.1 percent of the hidden layer's
pixels and its effect reaches 30.9 percent. The sheet (`paper1-d41-patch/d41-sheet.png`) shows why: with feature 125 off,
the red objects mostly stay where they were and turn a near-black red, which the colour rule counts as not red; the patch
returns the first object to its normal red, and the second stays dark. In some cases (seed 20003) the second red object
is lost, and in others (seed 20004) the rest of the scene is redrawn. On counts of 2, feature 125 sets how red the red
objects are more than whether they exist. This qualifies D36's unregistered colour look: its "mostly gone" counts used the
same colour thresholds, so part of what they counted as lost objects is darkened objects. Feature 125 is better described
as the correction's red colouring than as an owner of red objects.

**D38 (supervisor's read): no help.** Blind on 150 cases (75 per side): scoped inputs 2 counts right and 0 contact, fixed
routing (D33 a) 2 and 5. Automatic on the 626: 14 and 0 against 10 and 0; the paste of lone pictures 207 to 236 and 517 to
546. The masks act (pictures differ by up to 101 grey levels). Side by side on seeds 20003, 20000 and 20001
(`paper1-first-row-plainsum`, `paper1-d33-626/fixed`, `paper1-d38-626/scoped`, `paper1-first-row-paste`), both routed arms
draw one or a few tiny objects, or none, where the layout asked for 2 to 6, while the plain sum draws large dark blends and
the paste draws full-size red and blue objects. Routing each expert's output to disks of the measured object radius removes
most of what the experts draw, wherever they draw it, so the failure is the routing, and what each expert sees makes no
difference under it. The prediction (counts 100 to 200) was wrong.

**What this does to D39 (not approved).** Its arms C and D train a correction on top of this routed composition, whose
pictures are close to empty; the correction would have to draw the objects itself, which tests a different thing from
"ownership removes the blending". D39 is withdrawn as designed. A routing that keeps the experts' objects would need regions
that follow where each expert actually draws (the paste's lone outlines, as `region_denoiser` reads them), which the paste
already is in effect.

## 2026-12-07 04:35 UTC: D37's read

**D37 (supervisor's read, `paper1-d37-reads/read.md` and `read.json`): read 1 "total", read 2 not met.** 200 scenes of 3
objects, each rendered four times with only the colours changed (renderer check passed on geometry, masks and bit-identical
reproduction; 5.1 percent of floor pixels differ by more than 2 grey levels through coloured bounce light).

Read 1, the mean best-fitting count (1 to 3) on the version with one object of the expert's colour: red expert 2.72 (calls
of 1, 2, 3: 8, 40, 152 of 200), blue expert 2.955 (0, 9, 191). Both clear the "total" line of 2.4. Across all four versions
the red expert's mean call goes 2.975, 2.82, 2.72, 2.555 as its own colour's objects go 3, 2, 1, 0; on the all-blue version
it still calls 3 on 138 of 200 scenes. The blue expert's goes 2.99, 2.965, 2.955, 2.88 as blue objects go 3, 2, 1, 0. In
this design every scene holds 3 objects, so "follows the total" and "prefers 3" cannot be told apart here; the evidence that
the call rises with the other colour's objects remains the fixed-own-colour slice of D32's 3,273 renders (red expert with
one red object: 1.69, 2.29, 2.70 as blue goes 1 to 3). What D37 adds is that colour moves the call only a little (0.42 for
red, 0.11 for blue, from all-own to all-other) when the shapes stay put.

Read 2, the epsilon-prediction error per pixel at noise 0.79 to 2.0, label 3 against label 1, on the one-own-object
version: inside the other colour's objects it falls 13.4 percent (red expert) and 13.9 percent (blue); inside its own
object it falls 52.8 and 58.2 percent. The line needed a fall of at least 20 percent in the other colour's objects with
the own-object change under 10 percent; neither part holds. Floor error is tiny at every label (0.00066 to 0.00085 against
0.044 to 0.14 inside objects). So told 3, an expert mostly fits its own object better and fits the other colour's objects
only slightly better: it does not explain them as objects of its own colour. A reading consistent with both reads, not
tested separately: the count is a number of places, and told 1 at high noise the expert often puts its one object at
another place, so telling it 3 lets it cover the place where its own object sits. The prediction (mixed, about 2.2, and
read 2 holds) was wrong on both reads.

Identity: failed as written, largest relative difference 3.11e-3 against the 1e-3 tolerance, which stays. The supervisor's
check (`identity-diag.json`) traces it to batch size: D32's pipeline run twice on the same input agrees exactly, the same
pipeline given all four versions in one batch agrees with D37's to 2.8e-7, and no red call on the 3-red version changes
(0 of 200). The reads above stand with that recorded beside them.

**What this does to the mechanism story.** The plain sum's blends come from both experts pulling towards objects at the
same places, with the count set by how many shapes are present; neither expert recolours the other's objects as its own.
This points at place assignment, which the layout and the paste supply, rather than at the count label. D42 (the per-pixel
difference of the red expert's clean guess between labels 3 and 1) is now running on these renders and reads where that
difference sits.

## 2026-12-07 05:00 UTC: D42's read, D37 re-read beside it, and D43 registered

**D42 (supervisor's read, `paper1-d42-label/read.md`): global, for both experts.** On the two mixed versions of D37's 200
scenes, at noise 0.5 to 2.0, the per-pixel squared change of the clean guess when the label goes from 1 to 3 is, inside the
other colour's objects against inside the expert's own objects: red expert 4.22e-2 against 1.57e-2 (26 against 16 grey
levels RMS on 0 to 255), a ratio of 2.68; blue expert 2.96e-2 against 1.84e-2, a ratio of 1.61. The line for "global" was
0.5. On the floor the change is 2.3 and 1.6 percent of the own-object change. The ratio is largest at low noise (red 15.4 at
0.50, 1.30 at 1.99), where the own-object change is small and inflates it, but it stays above 1 at every read level, so
the verdict does not rest on the low-noise end. Identity: errors bitwise equal to D37's. The prediction (global, about 0.7)
was right in kind and low by a factor of 2 to 4. The sheet (`paper1-d42-label/sheet.png`) shows the change maps bright on
the other colour's objects (scene d37_001: the red expert's map is brightest on the blue cube; the blue expert's on the two
red objects).

**D37 and D42 together.** Told 3 instead of 1, an expert's guess changes most at the other colour's objects (D42), yet its
error there falls only 13 to 14 percent (D37 read 2). Both hold if the label makes the expert draw something at those
places that is the right shape and the wrong colour. D37's section above says the expert "does not explain them as objects
of its own colour"; that is too strong. D37 shows only that whatever it draws there fits poorly. D42 saved the squared
change, not its colour, so what the expert draws at the other colour's places is not yet read. D43 reads it.

### D43: what colour the count label draws at the other colour's objects

**Question.** When the red expert's label goes from 1 to 3, the change in its guess sits mostly on the blue objects (D42).
Is that change towards red (the expert redraws the blue objects in its own colour, the plain sum's blend made directly
visible) or towards blue (it reproduces them as they are)?

**What is read.** On D37's 1-red-2-blue renders and blue masks, the red expert at noise 0.79, 1.26 and 1.99 with D37's 4
draws: the change D_R(x, σ, 3) − D_R(x, σ, 1), per channel, averaged over the blue masks' pixels, levels and draws, one
value per scene for the red channel minus the blue channel. The blue expert mirrored on the 2-red-1-blue version (blue minus
red, inside red masks). **Own colour:** the change points towards the expert's own colour in at least 150 of 200 scenes.
**The object's true colour:** in at most 50 of 200. Between: mixed. Reported beside it, deciding nothing: the same value on
the expert's own object, and the mean RGB of the guess inside the other colour's masks at labels 1 and 3, with the render's
own mean RGB there and on the floor.

**Identity.** The per-pixel squared change, averaged over channels, reproduces D42's `change_maps_read_levels` bitwise for
scenes 0 to 9.

**Prediction.** Own colour, in about 170 of 200 scenes for each expert. A surprise would be the true colour: the expert would
then reproduce the other colour's objects faithfully, and the blends would have to come from the sum and not from either
expert.

**Cost.** 200 scenes × 2 experts × 2 labels × 3 noise levels × 4 draws = 9,600 network calls on existing renders, under 10
GPU-minutes. Run kind: mechanism evidence for the paper.

## 2026-12-07 05:30 UTC: D40's read, why its probe could not pass, and D40b registered

**D40 (supervisor's read, `paper1-d40-probes/read.md`): inconclusive as written.** The red-count probe (1 to 3 red objects
in a 3-object scene) on the red expert's bottleneck at noise 1.26 scores 0.458 held-out accuracy on 120 images from 40
held-out scenes (chance 0.333). The noisy picture scores 0.567 and the same network with random weights 0.558, so the margin
is −0.108: neither "knows" (at least 0.80 and 0.15 above the better control) nor "does not represent it" (within 0.05)
holds. Every expert layer reads at or below its controls at every noise level. The correction with its layout reads the red
count at 0.99 to 1.00, which is expected, since the layout has one bump per red object; with the layout withheld it reads
0.958 at noise 0.50 (control 0.617) and 0.667 at 1.26 (control 0.567). The probe for the total capped at 3 could not be
run: every D37 image holds 3 objects.

**Why no probe here could reach 0.80.** The probe is a ridge regression onto one-hot class targets, scored by the largest
output. For an ordered target this hides the middle class: the confusion tables in `read.json` show the picture control
calling the true count of 2 correctly on 1 of 40 held-out images at the bottleneck read (random weights 2 of 40, the trained
expert 6 of 40). A probe that never names the middle class is capped near 0.67, below the 0.80 line, so the "knows" outcome
was out of reach for the controls as much as for the expert. The pixel-map probe has the same form plus a floor class
covering most pixels, and its picture control sits at 0.333 balanced accuracy, chance, even at noise 0.50, where colour is
plain to see; those rows say nothing about the networks. What D40 does show: no expert layer beats its controls on the
red count with this probe, and the correction without its layout does at low noise.

### D40b: the same read with a probe that can name every class

**Question.** D40's, unchanged.

**What changes.** Only the probe: multinomial logistic regression (softmax over the classes), with the same z-scoring, the
same split (seed 40001, 160 scenes to fit, 40 held out, all versions of a scene on one side), the same regularisation grid
chosen by the same cross-validation inside the fitting scenes, on the features D40 saved
(`paper1-d40-probes/features/`). The pixel-map probe also weights each class by the inverse of its share of the fitting
pixels. No new features are extracted.

**Probe check, before any read counts.** On the noisy-picture control at noise 0.50, the red-count probe must reach at least
0.90 held-out accuracy, and the pixel-map probe at least 0.80 balanced accuracy. Colour is plainly visible there, so a probe
that misses these is still unable to read it, and D40b then reports nothing beyond the check.

**Bars.** D40's, unchanged: **knows but does not use** if the red-count probe on the red expert's bottleneck at noise 1.26
reaches at least 0.80 and beats the better control by at least 0.15; **does not represent it** if within 0.05 of the better
control; between, inconclusive. Reported beside it, deciding nothing: every other layer and noise level, the blue expert
mirrored, the correction with and without its layout, and the confusion tables.

**Prediction.** Does not represent it: the expert's bottleneck reads the red count about as well as the noisy picture does
(within 0.05), because D37 and D42 show the expert's count responding to shapes regardless of colour. A surprise would be
the expert's features beating the picture by 0.15 or more.

**Cost.** CPU fits on 16 GB of saved features, under an hour; no GPU. Run kind: mechanism evidence.

## 2026-12-07 06:10 UTC: D5's read, what the joint models were stopped at, and D5b registered

**D5 (supervisor's read, `paper1-d5-read/table.md`): supports the claim, at 100 scenes only.** Protocol metric M (both
counts right by the learned counter and red meeting blue by the pixel rule, single try, no repair, no layout on either
side), on the 626:

| Scenes | Correction M | Joint model M | Difference | Paired p (correction better) | Counts right | Contact |
|---|---:|---:|---:|---:|---|---|
| 100 | 0.244 (153) | 0.027 (17) | 136 pictures | 1e-30 | 196 against 30 | 497 against 427 |
| 500 | 0.155 (97) | 0.166 (104) | −7 pictures | 0.74 | 119 against 125 | 561 against 443 (p 4e-23) |

The bar (the correction ahead by at least 0.05, 31 of 626, with p below 0.05, at 100 or at 500) is met at 100. At 500 M is
level; the correction's contact lead of 118 pictures does not enter M. The full-data joint model scores M 0.465, so the
protocol's target (0.9 times that) is 0.418, which neither size reaches. KID ×1000 on the 384: correction 849 and 866;
joint model 3,564 at 100, 2,209 at 500, 426 at full data. No model copies its training scenes (0 of 384 generated pictures
sit closer to a training scene than every validation scene does; 2 of 384 for the full-data joint model).

**What the joint models were stopped at.** The protocol keeps the checkpoint with the lowest validation loss on 300 fixed
scenes. For the joint model at 100 scenes that is the first saved snapshot, 64 thousand images (250 updates) of a 2
million budget: its validation loss is 0.048 there and rises at every later snapshot, to 0.32 by the twelfth. At 500 scenes
it is the second snapshot (128 thousand images, 0.034). The full-data joint model's is 896 thousand images. The sheet
(`paper1-d5-read/d5-sheet-design.png`, built from `rows-626/count-2`, seeds 20000 to 20005) shows the 100-scene
joint model drawing smudged, half-formed objects, which matches its KID. The rule was fixed in advance and applied to both
sides (the corrections were kept at updates 2,250 and 2,750 of about 10,000), so the verdict stands as written. What it
means: at 100 scenes, a joint model selected by its denoising loss is stopped before it can draw, while the correction
draws with the frozen experts from its first update. Whether a later joint snapshot would have drawn and composed better is
not read, and D5b reads it.

**Also unexplained.** The correction is worse at 500 scenes than at 100 on counts right (119 against 196). P1-ba had it at
213 and 301 at 1,500 and 3,000. With one draw per size this could be draw-to-draw spread, which D26 measured only at full
data (range 5 on counts). EXP-G-05's three draws would settle it; D5b reports the correction's final checkpoints beside it.

**Prediction check.** I predicted the 100-scene joint model would memorise (it does not; it was stopped at 64 thousand
images) and score under 0.15 (it scored 0.027), the correction 0.25 to 0.40 (0.244), and a gap above 0.05 at 500 (level:
the surprise I named happened).

### D5b: does D5's 100-scene result survive the joint model's best snapshot

**Question.** At 100 and at 500 scenes, is the correction still ahead when the joint model is scored at the snapshot that
composes best, not the one with the lowest denoising loss?

**What is read.** The protocol metric M on the 626, single try, no layout, the same seeds as D5, for the joint models at 100
and 500 scenes at snapshots of 64, 128, 256, 512, 1,024 and 1,984 thousand images (all saved under `paper1-d5-joint-n*/edm2/`).
Choosing the best of six on the scoring set itself favours the joint model, so this is a check against the claim, not a fair
selection. Beside it, deciding nothing: the corrections' final checkpoints (`interaction-final.pt`) on the same 626, KID on the
384 for each snapshot, and the nearest-training-scene distances.

**Bars.** **The 100-scene result holds:** the correction's M (0.244) exceeds the best joint snapshot's M at 100 scenes by at
least 0.05, paired p below 0.05. **It does not hold:** the best joint snapshot is within 0.05 of 0.244, or ahead. The same
two lines are reported at 500 scenes, where D5 was already level.

**Prediction.** Holds: the 100-scene joint model's validation loss climbs from 0.048 to 0.32 as it memorises its 100 scenes,
so later snapshots copy training scenes rather than compose new ones; its best M is about 0.10. A surprise would be a later
snapshot at 0.20 or more.

**Identity.** The 64-thousand-image snapshot at 100 scenes and the 128-thousand-image snapshot at 500 reproduce D5's rows
on the 626 picture for picture.

**Cost.** 10 new snapshot reads plus 2 correction reads, about 3 GPU-hours on existing checkpoints; no training. Run kind:
tests the hypothesis (a robustness read of D5).

## 2026-12-07 07:20 UTC: D5b's read, and how copying enters D14, D30 and D31

**D5b (supervisor's read, `paper1-d5b-snapshots/table.md`; owner's yes recorded in commit e632a953): D5's 100-scene result
does not hold.** Scored at every saved snapshot, the joint model trained on 100 scenes reaches M 0.960 at 1,024 thousand
images (601 of 626) and the one on 500 scenes 0.850 at 1,984 thousand (532), against the correction's 0.244 and 0.155.
Paired p for the joint model being better: 2e-127 and 7e-113. Identity: the kept snapshots reproduce D5's 626 pictures 626
of 626. The prediction (best joint M about 0.10, because later snapshots copy) was wrong on the number and right on the
copying, and the copying is the reason the number is high: a copied training scene of the asked counts scores as both right
and touching, so M cannot tell copying from composing on cases whose combinations appear in training. D5 and D5b had no
copying gate; that is a gap in my design, and both verdicts stand as written.

**What the snapshots copy.** A generated picture is counted as a near-copy when its distance to the nearest training scene
(root-mean-square over pixels, 0 to 1 scale) is below the smallest such distance among 300 real held-out scenes. Out of 384:

| Model | Thousand images | Near-copies | M on the 626 |
|---|---:|---:|---:|
| joint, 100 scenes | 64 / 128 / 256 / 512 / 1,024 / 1,984 | 0 / 128 / 337 / 371 / 377 / 375 | 0.027 / 0.284 / 0.839 / 0.915 / 0.960 / 0.954 |
| joint, 500 scenes | 64 / 128 / 256 / 512 / 1,024 / 1,984 | 1 / 0 / 47 / 183 / 289 / 333 | 0.030 / 0.166 / 0.233 / 0.449 / 0.725 / 0.850 |
| correction, 100 scenes | kept / final | 0 / 24 | 0.244 / 0.233 |
| correction, 500 scenes | kept / final | 0 / 0 | 0.155 / 0.358 |

The copies are exact to the eye (`paper1-d5b-snapshots/d5b-copies.png`: four pictures from the 1,024-thousand-image snapshot
at distance 0.003 beside their training scenes, and the correction's pictures for the same noise at 0.070 to 0.078). The
joint model's M rises only as its copying rises (`d5b-copy.png`). Read descriptively, chosen after seeing the table and so
deciding nothing: among snapshots that copy at most 10 percent of the time, the joint model's best M is 0.027 at 100 scenes
and 0.166 at 500, against the correction's 0.244 (kept) and 0.358 (final, 500 scenes). The correction's own keep rule also
stopped it early at 500 scenes: its final checkpoint has 268 counts right against the kept one's 119, with no copying.

**The copying measure for everything below.** D5b's measure above, computed on the 384 against the set's own training
scenes. The G-04 revision's rule 3 (a picture's nearest training scene closer than its nearest held-out joint scene) is not
used: with 500 or 1,000 training scenes against 300 held-out ones, a new picture is more often nearer a training scene by
chance alone, so that rule would count novel pictures as copies. **Copying share** is near-copies divided by 384.

**How copying enters D14 and D30 (decided before either sheet is read).** Their bars and verdicts are read exactly as
registered and reported first. Then: (1) every set on both sides reports its copying share, its M and its counts and contact
beside the verdict; (2) a set with copying share above 0.10 cannot carry the paper's data claim in either direction: if it
wins, the read says it wins by copying, and if the correction's set is the one above 0.10, its result is not used for the
claim either; (3) because D5 and D5b show the lowest-validation-loss rule stopping a joint model trained from scratch before
it draws, a D30 rival kept by that rule that loses is reported as "kept before it could draw" when its KID on the 384 is
more than twice the full-data joint model's (426), and its loss is not counted as a win for the correction. D30b below reads
the comparison that can carry the claim.

### D30b: D14 against its rival, each at its best checkpoint that does not copy

**Question.** At 500 and 1,000 joint scenes, with layouts, tries, pick and counter matched as in D30, does the correction beat
the joint model when each side is taken at its best checkpoint that copies at most 10 percent of the time?

**What is read.** For each of D14's four sets and its D30 rival, every saved checkpoint (the correction's and its layout
fine-tune's every 1,000 updates; the joint model's layout fine-tune at every saved snapshot) is scored on the 384 by the
protocol's automatic M with D13's recipe, and its copying share is measured. Each side's checkpoint is the one with the
highest M on the 384 among those with copying share at most 0.10 (ties to the earlier checkpoint). The pair is then read on
the 626, automatic first, and blind on one sheet. Selecting on the 384 and reading on the 626 keeps the choice off the
scoring set.

**Bars.** D30's, unchanged: **supports the correction at this N** if ahead by more than 10 on counts right or contact,
neither more than 5 behind, paired p below 0.05; **against** if the rival is ahead by more than 10 on either;
**inconclusive** otherwise. A side with no checkpoint at or under 0.10 copying is reported as having none, and the pair is
not read.

**Prediction.** At 500 the correction leads on counts by 20 to 60 and the two are within 10 on contact; at 1,000 the lead on
counts is 0 to 30. A surprise would be the rival ahead on counts at 500 while copying at most 10 percent of the time: then the
data advantage is gone, and the paper's claim is the one D31 tests.

**What it needs from the trainings now running.** Checkpoints kept at the cadence above, not only the lowest-loss one. If
D14 and D30 keep only one checkpoint, D30b needs those trainings re-run with saving on, and its cost is theirs again (about 90
GPU-hours); if they keep them, it is reads only, about 1 GPU-hour per checkpoint scored on the 384.

**D31 is where copying cannot score.** It holds out every scene with 3 red and 3 blue, so a model that copies training
scenes cannot produce one with the right counts. D31's read stays as registered, with copying share reported beside it; it is
the cleanest test of the paper's claim that remains.

## 2026-12-07 07:45 UTC: D30b made symmetric before approval

The supervisor reports what the running trainings keep. D30's rival keeps every 64-thousand-image snapshot of its base and
a layout fine-tune checkpoint every 1,000 updates. D14's correction and layout fine-tune keep only two each: the
lowest-validation-loss checkpoint and the last update. As registered, D30b would let the rival choose among about a dozen
checkpoints and the correction between two. D30b is not yet approved or run, so its reads are set here, with its bars
unchanged.

**Deciding read: two choices each.** Each side chooses from its last stage's lowest-validation-loss checkpoint and its final
checkpoint only (for the rival, the layout fine-tune's lowest-loss checkpoint and its last saved one, on the base D30 used).
The choice is the one with the higher automatic M on the 384 among those with copying share at most 0.10. The pair is read
on the 626 against D30's bars, automatic and then blind.

**Beside it, one direction only: the rival chooses from everything it saved.** The correction keeps its two choices and the
rival picks from every saved layout fine-tune checkpoint under the same gate. This favours the rival. If the correction is
still ahead by D30's bar, that is reported as holding against a rival given more choices. If it is behind here but ahead in
the deciding read, both are reported, and the question of whether more checkpoints would help the correction too goes to the
owner as a retraining with snapshots saved (about 11 GPU-hours per layout fine-tune, four of them).

**Cost.** Reads only: 4 checkpoints per pair for the deciding read and about 12 more per rival for the second, at about 1
GPU-hour per checkpoint on the 384 plus the 626 reads of the chosen pairs. Roughly 30 to 50 GPU-hours for all four D14
sets if every snapshot is read; the deciding read alone is about 16.

## 2026-12-07 08:20 UTC: two comparisons against DCFM, written for the owner (no runs asked)

The owner asked, through the supervisor, for written designs of two comparisons with DCFM (Morshed and Boddeti,
"Compositional Generative Modeling from Decentralized Data", ICML 2026, arXiv 2606.10153; read from
`artifacts/notes/progress/targets/pdfs/2606.10153.pdf`, 13 pages, page numbers as printed), to run beside D31. Each joint-model
baseline below is a rival training and needs the owner's yes typed in the supervisor session.

**What DCFM prints, with pages.**

- Colored MNIST (section 6.1, pp. 6 to 7): 28 × 28 × 3 images, 10 digits × 10 colours, spread over n = 10 data holders with
  coverage 1/2 (half the 100 combinations unseen by every holder); IID and non-IID splits, non-IID by a Dirichlet draw with
  α = 0.1. Metrics: FID on seen combinations (FIDo) and on unseen ones (FID*), with novel precision and recall in Figure 6
  (p. 7, plotted, no numbers). Table 1 (p. 7), FIDo / FID*, IID then non-IID:

  | Method | IID FIDo | IID FID* | Non-IID FIDo | Non-IID FID* |
  |---|---:|---:|---:|---:|
  | FedFlow | 9.41 | 20.83 | 15.02 | 20.02 |
  | FedFlow+L | 12.37 | 18.65 | 15.81 | 17.12 |
  | DDM | 8.19 | 25.19 | 7.46 | 17.98 |
  | DDM+L | 9.03 | 16.38 | 7.99 | 18.84 |
  | DFD | 8.81 | 29.71 | 7.02 | 38.27 |
  | DFD+L | 9.58 | 19.13 | 8.17 | 31.36 |
  | DCFM-A | 8.53 | 11.41 | 7.33 | 9.29 |
  | DCFM-B | 9.32 | 12.24 | 8.49 | 9.15 |

  Not printed: which 50 combinations are seen, the random draw of the splits, the FID feature network, and the number of
  images FID is computed on. Table 4 (p. 9) averages FID* over methods: 25.33 for the plain baselines, 10.35 for DCFM-A.
- Chest X-ray (section 6.3, pp. 8 to 9): NIH ChestX-ray14 at 256 × 256, n = 4 holders, IID and non-IID; a latent flow
  matching model on a pretrained autoencoder's latents; the 54 label combinations with at least 0.1 percent frequency are
  the targets. Metrics: one FID (not split into seen and unseen, "as we lack sufficient ground truth data for the rare
  combinations", p. 8), and utility U, the macro-average over the 54 combinations of a compositional recall (Eq. 18, p. 8):
  among real test films whose labels equal exactly the combination A, the share a ResNet-18 trained only on generated films
  calls exactly A. Figure 9 (p. 8) plots FID against U and prints no numbers; read from the plot, every method's U is under
  0.25 (as the gaps page reads it). DCFM's code is not public (`gaps/04-exploiting-dcfm.md`, checked 2026-11-25).

### D44: Colored MNIST, the correction against a joint model on the same seen half, DCFM's number beside

**Question.** With half of the 100 digit-and-colour combinations seen, does a correction on frozen experts draw the unseen
combinations better than a joint model trained on the same seen half?

**Data.** MNIST's 60,000 training digits, each coloured by one of DCFM's ten colour names. DCFM does not print its RGB
values or how a digit is coloured, so this design fixes them in the generator script before anything trains: the stroke
(pixels above 0.5) takes the colour's RGB, the background stays black. **The seen half:** a fixed 10 × 10 table with each
digit seen in exactly 5 colours and each colour on exactly 5 digits (a cyclic Latin pattern, rows shifted by a seeded
permutation), written to `seen-combinations.json` before training. It meets DCFM's minimum share (0.19, Eq. 2, p. 3). DCFM's
own draw is not published, so the match is to the description only. Training images: every training digit coloured with
one of its digit's 5 seen colours, uniformly. Real reference for the unseen half: MNIST's 10,000 test digits, each coloured
with one of its digit's 5 unseen colours.

**The systems, all trained on the seen half only, on pooled data.**

1. **Experts:** a digit expert (told the digit), a colour expert (told the colour), and an unconditioned model, the EDM2-xs
   recipe at 28 × 28 (padded to 32). The plain sum is D_digit + D_colour − D_uncond.
2. **The correction** on those frozen experts, told the digit and the colour, trained on the seen half's joint images
   (Paper 1's recipe, no layout: a digit has no second object to place).
3. **The joint model:** one EDM2-xs network told digit and colour through two separate embeddings added together, so it can
   in principle reach unseen pairs. This is the standard baseline, and a rival training.

Holders: DCFM spreads the data over 10 holders that never pool it. Here every system trains on pooled data. DCFM's setting is
harder in that respect, so a comparison with DCFM's printed rows differs in two things at once, the method and the data
access, and is mixed. The comparisons that carry the paper are between the three systems above.

**Reads, on the 50 unseen combinations, 100 pictures each (5,000), seeds fixed before sampling.**

- **Both attributes right (the decision read).** A digit classifier trained on grayscale MNIST training digits only (colour
  removed, so it never sees an unseen pair), and the colour by a pixel rule: the mean RGB of the stroke pixels mapped to the
  nearest of the ten colours. **Scorer check, before any generated picture is read:** on the 10,000 real coloured test
  digits of unseen pairs, both right on at least 0.97. A scorer below that is fixed before the read.
- FID on the unseen half: Inception features (pictures upscaled to 299 by bilinear resampling), 5,000 generated against
  5,000 of the real unseen-pair test images, with the floor (FID between two disjoint real halves of 5,000) beside it. FID on
  the seen half the same way.
- Copying share by D5b's measure against the seen-half training images.

**Comparison and bars.** The correction against the joint model, on the share of the 5,000 with both attributes right, with
a bootstrap over the 50 combinations. **Supports the correction:** ahead by at least 0.05 with the 95 percent interval
above 0, and its unseen FID no more than 10 percent above the joint model's. **Against:** the joint model ahead by at least
0.05. **Null:** otherwise. Beside it, deciding nothing: the plain sum on the same reads (what the correction adds), and the
copying share of each system, with the D14 and D30 rule (above 0.10, a system's result cannot carry the claim).

**DCFM's row.** The table prints DCFM-A's 11.41 and the plain baselines' 16 to 30 beside our unseen FID, marked as a
different split draw, an unstated FID pipeline and decentralised data. The paper may say the numbers sit on a scale with
DCFM's, not that one beats the other. A claim of "better than DCFM" would need DCFM's split and FID settings, which only the
authors can give; asking them is the owner's call.

**Identity.** With the correction's output set to zero, the sampler reproduces the plain sum's pictures exactly at 8 seeds.

**Prediction.** Colour is a global attribute of one object, where a plain product already works well (CoInD's setting), so
the plain sum gets both right on about 0.7 of the unseen pictures, the correction about 0.85, and the joint model with
separate embeddings about 0.8: the correction leads by about 0.05, at the edge of the bar. Unseen FID about 10 to 20 on this
pipeline for all three. A surprise would be the plain sum at 0.95 or above: then this benchmark cannot show what a
correction adds, and it serves only as a check that the method works where products already do.

**Cost (inferred, scaled from the 64-pixel CLEVR expert's 77 minutes for 2 million images).** Three experts and the joint
model at most 1.3 GPU-hours each, the correction about 2, the classifier and sampling under 1: about 6 to 8 GPU-hours, of
which the joint model (about 1.3) is the rival training. Run kind: tests the hypothesis on a second domain.

### D45: NIH chest X-rays, cardiomegaly with effusion, the correction on Paper 3's experts

**What exists already (checked on 2026-12-07).**

- **The data is on the cluster:** `/datasets/mmolefe/data/nih`, 43 GB, 112,120 films with `Data_Entry_2017.csv`,
  `train_val_list.txt` and `test_list.txt` (25,596 films). This repo's storage map does not list it; the supervisor may add
  it to `environment/storage.md`.
- **Counts, computed from `Data_Entry_2017.csv` and the official lists:** cardiomegaly with effusion, 611 films (479
  patients) on the train-and-validation list and 452 on the test list (1,063 in all); cardiomegaly without effusion 1,096
  and 617; effusion without cardiomegaly 8,048 and 4,206; no finding 50,500 and 9,861. Of the 611, 361 are PA views and 250
  AP.
- **Paper 3 has already built the parts** (`/datasets/mmolefe/paper3-hippocampus`, read from its `MASTER_PLAN.md`,
  `EXPERIMENTS.md` and `RESULTS_MANIFEST.md`, not rerun): a VAE at 512 pixels, single-finding latent diffusion experts
  trained on deconfounded splits (cardiomegaly without effusion, effusion without cardiomegaly), the final cardiomegaly
  expert `ckpts_arm1_cleancardio/model_step0100000`, a plain product of the two, and a "both present" gate (Gate 3: heart
  to chest width ratio above 0.5 and a blunted costophrenic angle). Its master plan reports the cardiomegaly expert under
  drawing an enlarged heart (mean ratio 0.499 against 0.535 on real films) and a plain-product Gate 3 rate of 0.125. Its
  monolithic joint model (its D12) is listed as active; whether a trained checkpoint exists is not checked.

So "can the X-ray generator train on about 611 films" does not arise for our method: the experts train on single-finding
films (thousands), and only the correction sees joint films. It does arise for the joint-model rival.

**Gate 3 cannot score this comparison.** On Paper 3's own per-film table of the 1,063 real films labelled with both
findings (`results/exp01_dynamics/per_film_ctr_cp.csv`), Gate 3 passes 159 of 1,061 scored (0.15; PA 51 of 525, AP 108 of
536): the angle rule finds blunting on 197 of them. A plain product at 0.125 is then level with real films, and a scorer
that passes 15 percent of true cases cannot tell a method that draws both findings from one that does not.

**The scorer, fixed and checked before any generated film is read.** Two binary classifiers (cardiomegaly present,
effusion present), DenseNet-121 from ImageNet weights at 512 pixels, trained on the train-and-validation list only, by
patient. Real films labelled with both are allowed in their training (as the CLEVR counter saw joint scenes), and the
caption says so. On the official test list the thresholds are set so each single-finding group is called "both" on at most
0.15 of films, and **the scorer is usable only if** real films labelled with both are then called "both" on at least 0.60
and no-finding films on at most 0.05. If it falls short, D45 reports the check and stops. Paper 3's
`presence_classifier_finetuned.pt` is checked against the same lines first; it is used instead if it passes and its
training films are known to exclude the test list.

**The comparison.** On Paper 3's frozen experts and VAE, the plain product against the plain product with a correction
trained on the 611 joint films of the train-and-validation list (latents, Paper 1's recipe without layout), sampled from
the same 1,000 seeds. Only the correction differs. Read by the scorer on all 1,000, with the real test films' "both" rate
as the reference.

**Bars.** **Supports:** the correction raises the "both" rate by at least 0.10, with the Newcombe 95 percent interval of
the difference above 0, and reaches at least 0.8 times the real films' rate. **Null:** within 0.05. **Inconclusive:**
otherwise. Reported beside it, deciding nothing: the heart-to-chest ratio and angle per film (Paper 3's instruments), the
copying share against the 611 by D5b's measure, an anatomy check (lung segmentation succeeds, as in Paper 3's tooling), and
a single-combination utility in DCFM's form (Eq. 18): a ResNet-18 trained only on generated films of the four groups,
tested on the real test list, its recall on cardiomegaly with effusion. That number is not DCFM's U, which averages 54
combinations, and the table says so.

**The joint-model rival (owner's yes).** Paper 3's D12 checkpoint if it exists and was trained without the test list;
otherwise a joint latent model told both labels, trained on the 611 plus the single-finding films, kept by D30b's
two-choice rule under the copying gate. It is read on the same lines against the correction.

**Prerequisites, before any run.** (1) Which patients Paper 3's experts and VAE trained on: its Gate 0 verdict reports 235
of its 317 reserved test patients present in its training latents, so the experts may have seen official test-list
patients, and any test-list film whose patient appears in their training is dropped from every read. (2) Paper 3's sampler
and plain-product settings, taken from its `scripts/generate.py`, unchanged.

**Prediction.** Plain product "both" rate about 0.2 by the new scorer, correction about 0.35, real test films about 0.65:
the correction helps but stays short of 0.8 of real, because the cardiomegaly expert under draws the heart and a
correction trained on 611 films cannot fully make that up. A surprise would be the correction reaching 0.8 of real: then
611 joint films are enough for the X-ray claim.

**Cost (inferred: no X-ray throughput is recorded in this repo's environment).** Scorer about 2 GPU-hours; correction
about 4 (the latent grid at 512 pixels is 64 × 64, as CLEVR's correction works at 64); 2,000 latent samples about 1 to 2;
the rival, if it must be trained, a latent model at about 10 to 20. Without the rival about 8 GPU-hours. Run kind: tests the
hypothesis in a second domain, and gives the paper its DCFM-facing X-ray row.

**What neither design gives.** A like-for-like "better than DCFM": both of DCFM's settings are decentralised, its splits
and FID settings are unpublished, and its X-ray utility averages 54 combinations where D45 reads one.

## 2026-12-07 08:50 UTC: CoInD's held-out CelebA and Shapes3D splits, beside D44 and D45

The owner asked, through the supervisor, to add CoInD's two held-out settings to the DCFM write-up. CoInD is Gaudi et al.,
"Compositional generation with conditionally independent marginals", ICLR 2025, arXiv 2503.01145, read from
`artifacts/notes/progress/targets/pdfs/2503.01145.pdf` (33 pages, page numbers as printed). Its code is public
(`github.com/sachit3022/compositional-generation`), so unlike DCFM its splits and scorer can be matched, and CoInD itself can
be rerun as a rival.

**The claim these two can carry, and its limit.** Both are pictures of one thing with several attributes: a face that is
smiling and male, one scene whose floor, wall and object each take a colour, size, shape and angle. There is nothing to
place, so the correction runs without a layout and without the region repair. The claim is that a correction trained on
the seen combinations of frozen attribute experts carries over to unseen combinations of attributes of one thing. That is a
different claim from Paper 1's touching objects, and the paper says so wherever these rows appear. A second difference: an
attribute expert here is trained on every seen image labelled by its attribute, so it inherits the seen data's correlations
(on CelebA, every smiling face it sees is female). Paper 1's CLEVR experts each saw their own colour alone. These two settings
therefore also test the correction when the experts carry a confound.

**What CoInD prints, with pages.**

- Metrics (pp. 2 to 3, p. 7, appendix D.6 and D.7 pp. 23 to 24). Conformity score CS (percent): a single ResNet-18 with one
  head per attribute, trained on all combinations (full support), reads each generated image; an image scores 1 when every
  attribute matches the request; CS averages this over the test requests. Its classifier accuracies (Figure 10, p. 24):
  CelebA male 98.2 and smiling 92.1 percent, every Shapes3D attribute 100. JSD (appendix D.7, Eq. 35, p. 24) measures how far
  a model's own implied joint over two attributes departs from the product of its marginals; it needs a model that gives
  class probabilities from its scores, and is not defined for our composed system as it stands. R² (p. 7): the
  variance-weighted coefficient of determination between a generated Shapes3D image and the one real image with the
  requested attributes.
- **CelebA, smiling male held out** (Table 2, p. 9; settings appendix D.5 p. 23, models p. 22): trained on every
  smiling-by-male combination except smiling and male; 128 × 128 images in Stable Diffusion 3's latent space, 500,000 steps;
  FID on the smiling-male subset from 10,000 samples (p. 22).

  | Method | JSD | Joint "smiling male": CS | FID | "smiling" ∧ "male": CS | FID |
  |---|---:|---:|---:|---:|---:|
  | LACE | | | | 24.20 | 80.40 |
  | Composed GLIDE | 2.44 | 2.51 | 61.21 | 10.55 | 95.41 |
  | CoInD (λ = 100) | 1.82 | 8.63 | 43.97 | 8.79 | 43.76 |

  The caption says CoInD outperforms the baselines on CS and FID in every task. On the ∧ composition's CS, LACE's 24.20 is
  above CoInD's 8.79, and every method gets both attributes right on under a quarter of its samples.
- **Shapes3D, orthogonal partial support** (Figure 6a, p. 9; split from Schott et al.'s public code, appendix D.5 p. 23):
  six attributes (floor hue 10 values, wall hue 10, object hue 10, scale 8, shape 4, orientation 15; Figure 10c, p. 24),
  evaluated on unseen combinations only:

  | Support | Method | JSD | ∧: R² | ∧: CS | ¬: R² | ¬: CS |
  |---|---|---:|---:|---:|---:|---:|
  | Uniform | LACE | | 0.97 | 91.19 | 0.85 | 50.00 |
  | Uniform | Composed GLIDE | 0.302 | 0.94 | 83.75 | 0.91 | 48.43 |
  | Uniform | CoInD (λ = 1.0) | 0.215 | 0.98 | 95.31 | 0.92 | 55.46 |
  | Orthogonal | LACE | | 0.88 | 62.07 | 0.70 | 30.10 |
  | Orthogonal | Composed GLIDE | 0.503 | 0.86 | 51.56 | 0.61 | 34.63 |
  | Orthogonal | CoInD (λ = 1.0) | 0.287 | 0.97 | 91.10 | 0.92 | 53.90 |

  The number of test requests and the sampler (DDIM, 100 steps, p. 22) are stated; the number of samples per request is not.
  The ¬ (negation) rows have no counterpart in our method and are not compared.

### D46: CelebA, smiling male held out

**Data (checked 2026-12-07).** CelebA is on the cluster under `/datasets/mmolefe/celeba` (`flwrlabs-celeba` parquet shards
with the 40 attributes; 64-pixel arrays in `arrays64/` carrying male and blond only, from another study). A rerun of its
`code/prep.py` with `Smiling` in place of `Blond_Hair` gives the arrays this needs. Seen: the official training split minus
every smiling male. Real reference for the held-out pair: the smiling males of the validation and test splits (count
printed by the prep script).

**Resolution.** 64 pixels in pixel space, the project's EDM2-xs recipe. CoInD works at 128 in a latent space, so FID is not
comparable with its printed column and is reported for our own systems only. CS is read beside CoInD's, marked as a
different resolution and a re-trained classifier.

**The systems, trained on the seen combinations only.** (1) A smiling expert (told smiling or not), a male expert (told male
or not) and an unconditioned model; the plain sum is D_smile + D_male − D_uncond. (2) The correction on them, told both
attributes, no layout, no region repair. (3) The joint model, one EDM2-xs network told both attributes through separate
embeddings (the standard baseline and a rival training). (4) Offered, not part of the bars: CoInD itself from its public
code at 64 pixels, the matched rival (also a rival training).

**Reads, 10,000 samples asked for smiling male, fixed seeds.** **CS (decision read):** a ResNet-18 with a male head and a
smiling head trained on the full training split, as CoInD's is (p. 23 to 24). **Scorer check, before any generated image is
read:** on the real held-out smiling males, both heads right on at least 0.85. FID against the real smiling males. Copying
share by D5b's measure against the seen training images. The plain sum on the same reads, deciding nothing.

**Bars.** The correction against the joint model on CS, with a 95 percent bootstrap interval over samples. **Supports the
correction:** ahead by at least 0.05 with the interval above 0, and FID no more than 10 percent above the joint model's.
**Against:** the joint model ahead by at least 0.05. **Null:** otherwise. A system with copying share above 0.10 cannot
carry the claim (the D14 and D30 rule).

**Identity.** The correction's output at zero reproduces the plain sum's samples exactly at 8 seeds.

**Prediction.** Low numbers all round, as in CoInD's table: the smiling expert has seen only smiling women, so the plain sum
draws smiling women or unsmiling men; CS about 0.10 for the plain sum, about 0.15 for the correction, about 0.08 for the joint
model. The correction leads by about 0.05, at the edge of the bar, because nothing in its training shows a smiling male. A
surprise would be the correction above 0.30: then the correction undoes a confound it never saw broken.

**Cost (inferred, faces need more training images than CLEVR scenes).** Three experts and the joint model at 64 pixels,
about 3 to 6 GPU-hours each; the correction about 2; prep, classifier and reads about 2. About 16 to 28 GPU-hours, of which
the joint model (3 to 6) is the rival training, and CoInD's rerun another 3 to 6 if chosen. Run kind: tests the hypothesis on
attribute composition with confounded experts.

### D47: Shapes3D, orthogonal partial support

**Data.** Shapes3D (480,000 images at 64 pixels, one image for each combination of the six attributes) is not on the
cluster; it is a public download (`3dshapes.h5`, DeepMind) that the supervisor would fetch to `/datasets/mmolefe/shapes3d`.
The split is Schott et al.'s composition split from its public code (`bethgelab/InDomainGeneralizationBenchmark`), the one
CoInD uses, taken unchanged; its training and test sizes are printed by the split script before anything trains, and the
test requests are its held-out combinations, 5,000 of them drawn by a fixed seed if there are more.

**The systems, trained on the split's training images only.** (1) Six attribute experts (each told its own attribute) and an
unconditioned model; the plain sum is the six experts minus five times the unconditioned one. (2) The correction told all
six attributes, no layout and no region repair. (3) The joint model told all six through separate embeddings (rival
training). (4) Offered: CoInD from its public code on the same split (rival training).

**Reads, one sample per test request.** **CS (decision read):** a six-head ResNet-18 trained on all 480,000 images, as CoInD's
(p. 23 to 24), checked first at 0.99 or above on 10,000 real images. R² against each request's unique real image. Copying
share by D5b's measure against the training images. The plain sum on the same reads, deciding nothing.

**Bars.** As D46: the correction against the joint model on CS, **supports** if ahead by at least 0.05 with the interval
above 0 and R² no more than 0.02 lower; **against** if the joint model leads by 0.05; **null** otherwise; the copying rule
applies. CoInD's printed orthogonal row (CS 91.10, R² 0.97) is printed beside ours, marked as the same split and classifier
design but a different network and sampler.

**Identity.** As D46, plus the split check: the training and test sets' attribute combinations do not overlap, counted.

**Prediction.** Each attribute lives in its own part of the picture (floor, wall, object), so a plain sum already composes
well: CS about 0.65 (between LACE's 62.07 and Composed GLIDE's 51.56, which are both plain products), the correction about
0.90, the joint model about 0.55. A surprise would be the plain sum at 0.90 or above, which would leave the correction
nothing to add here.

**Cost (inferred).** Seven experts and the joint model at 64 pixels, at most 1.3 GPU-hours each, the correction about 2, the
classifier and reads about 1: about 12 GPU-hours, of which the joint model (about 1.3) is the rival training. Download and
split under 1 CPU-hour. Run kind: tests the hypothesis on attribute composition.

**Order among D44 to D47 (recommended).** D47 first (cheapest, matched split and scorer, a printed rival row on the same
split), then D44, then D46, then D45 (its scorer check may stop it).

## 2026-12-07 10:25 UTC: D44b (D44 with the parts of the best recipe that transfer) and D44c (CoInD's 19-of-100 split)

Two designs the owner asked for through the supervisor, to be approved side by side. Both are written for D44's code
(`2-classifier-guidance/scripts/paper1/paper1_d44.py`, the design at commit dbeffc68, the owner's yes for D44 at 497c21d7).
Neither has the owner's yes yet. Both wait for D44's read, so D44's verdict is fixed before either is sampled.

**What D44 runs, and what it leaves out.** D44's correction is D5's recipe without the centre head, applied twice per step
at full weight on every step, one try, no pick, no autoguidance. Of D13's best recipe, the layout, the repair at step 14
and the removal at step 18 cannot transfer, since a Colored MNIST picture holds one object and there is nothing to place.
Three parts can transfer: late weight 0 (D10's first part), autoguidance by weaker experts (P1-dk's settings, as D12 read
them), and four tries with a pick (D9's rule). D44b adds those three. D24's rule says no comparison may give the two sides
different tries or picks, so the joint model in D44b gets the same four tries, the same pick and its own autoguidance.

### D44b: D44 with late weight 0, autoguidance and four tries with a pick, on both sides

**Question.** On D44's split (50 of 100 combinations seen), does the correction with the three parts that transfer draw
the 50 unseen combinations better than the joint model given the same tries, pick and autoguidance?

**What is reused.** D44's five trained networks (digit, colour and unconditioned experts, the correction, the joint model),
its seeds, scorer, FID pipeline, references and copying measure, all unchanged. Nothing in D44 is retrained.

**What is added.**

1. **Late weight 0.** The correction's second application g2 is multiplied by 0 on steps 16 to 31 of 32 (the "late
   steps" in this file's table of words); the first application δ1 stays on every step. The joint model has no second
   application, so this part is the correction's only.
2. **Autoguidance (Karras et al., NeurIPS 2024).** Each network is guided by a weaker copy of itself: its guess becomes
   weak + 1.5 × (strong − weak) on steps 23 to 31, P1-dk's weight and window, settings unchanged. The weaker copy is the
   same network at 250,880 training images, an eighth of its 2,000,896 (P1-di's guides were 250-kimg snapshots of the same
   recipe). D44 does not keep that snapshot, so each guide is a rerun of its network's D44 training, same seed, same
   length setting (so the learning-rate ramp is identical), stopped at 250,880 images. On the correction's side the three
   experts are guided (P1-dk's placement a); on the other side the joint model is guided by its own 250,880-image copy.
3. **Four tries and a pick.** Each of the 5,000 unseen pictures (and 5,000 seen) is drawn four times; try j of picture i
   uses D44's seed plus 1,000,000 × j, so try 0 is D44's seed. The pick takes the first try that the pick classifier calls
   right on both digit and colour, else try 0 (D9's rule shape: first try that passes, else the first).

**The pick classifier.** A two-head CNN (digit, colour) that reads the colour picture, trained only on D44's seen-half
training pictures (the nine tenths not held out), so it never sees an unseen combination. It is a different network
from the scorer and reads different inputs: the scorer reads the stroke as black and white and takes the colour by a
pixel rule. It does share source digits with the scorer. The scorer trained on all 60,000 MNIST training digits in
grayscale, and the only MNIST digits outside that set are the 10,000 test digits, which are the read's references, so a
pick on digits the scorer never saw is not possible inside MNIST. **Pick check, deciding nothing:** its both-right rate
on the 10,000 real unseen-pair test digits, written before sampling. On D44's split each digit was seen in 5 colours,
so its digit head can lean on colour only weakly. The same pick serves both sides, so any bias it has applies to both.

**Identity.** (a) Late weight 1, autoguidance weight 1 and try 0 only reproduce D44's correction pictures byte for byte
at D44's 8 identity seeds; the same for the joint model at weight 1. (b) Each guide's first 250,880 images match D44's
training-state file at 250,880 images on network weights to within 1e-6 if that file still exists; if it does not,
this check is reported as not possible.

**Reads.** As D44 on the picked set: both right on the 5,000 unseen pictures (the decision read), unseen and seen FID
with the real floor, copying share. Network calls per picture for each side, beside it.

**Comparison and bar (in code before sampling).** The correction's picked set against the joint model's picked set, on
the share of the 5,000 unseen pictures with both right, bootstrap over the 50 combinations. **Supports the
correction:** ahead by at least 0.05 with the 95 percent interval above 0, and its unseen FID no more than 10 percent
above the joint model's. **Against:** the joint model ahead by at least 0.05. **Null:** otherwise. The copying rule as in
D14 and D30: a side above 0.10 cannot carry the claim. Beside it, deciding nothing: each side's try 0 alone (what the
pick adds), the plain sum with the same tries, pick and autoguidance (what the correction adds), and each side's
D44 number (what the three parts add).

**Prediction.** The pick lifts both sides, and lifts the weaker side more, so the gap narrows. Correction about 0.93,
joint model about 0.90, plain sum about 0.85: a null. A surprise would be the correction ahead by 0.10 or more, which
would say the transferable parts help the composed system more than the joint one.

**Cost (inferred from D44's estimate).** Four guide runs at an eighth of a training each, about 0.7 GPU-hours; the pick
classifier under 0.2; four tries of three systems on 10,000 pictures at 32 × 32, about 2. About 3 GPU-hours. The joint
model's guide is a short rival training and is part of what the owner approves here. Run kind: fairness check of the
best recipe on a second domain.

### D44c: CoInD's diagonal split, 19 of 100 combinations seen

**Question.** When only 19 of 100 digit-and-colour combinations are seen, so each colour has been seen on at most two
digits, does the correction draw the 81 unseen combinations better than a joint model trained on the same 19?

**Why this split is harder.** On D44's split each colour was seen on 5 digits, so the colour expert learns colour fairly
apart from shape. Here colour c is seen only on digits c − 1 and c, so the colour expert learns that colour c means
those two shapes, and in the plain sum it pulls toward the wrong digit. This is the split where CoInD (Gaudi et al.,
ICLR 2025, arXiv 2503.01145) shows plain composition failing.

**What CoInD prints (read from `artifacts/notes/progress/targets/pdfs/2503.01145.pdf`).**

| Source | Method | Unseen combinations with digit and colour both right (percent) |
|---|---|---:|
| Figure 4a, p. 8 (also Table 3, p. 19) | LACE (separate models per attribute) | 10.85 |
| same | Composed GLIDE (a product of conditionals) | 7.40 |
| same | CoInD, λ = 1.0 | 52.38 |
| Table 3, p. 19 | CoInD's upper bound minimised directly | 23.44 |
| Table 7a, p. 32 | A plain conditional model told both (the joint model's equivalent) | 33.14 |
| same | CoInD as a conditional model, λ = 0.5 | 68.82 |

Their scorer is a classifier trained on all 100 combinations (digit 98.93 and colour 100 percent, Table 10, p. 24),
their palette is their own and unprinted, and their split (appendix D.5, p. 23) is digit d with colours d and d + 1,
digit 9 with colour 9 only. Figure 17 (p. 31) shows unseen success varies strongly by colour. So CoInD's numbers sit
beside ours as a scale only: palette, scorer and networks all differ, and the comparison is mixed.

**What changes from D44.** Only the seen table. Digit d is seen with D44's palette colours d and d + 1 (red, green,
blue, yellow, magenta, cyan, orange, rose, violet, grey in index order), digit 9 with grey only: 19 seen, 81 unseen.
Training pictures: each training digit coloured with one of its digit's seen colours, uniformly, as D44 does (so the
digit-9-grey combination has about twice the pictures of the others; CoInD's appendix formula, p. 22, gives every seen
combination equal mass and its dataset text, p. 23, describes per-digit colouring; this design follows the text).
Real unseen reference: each test digit coloured with one of its digit's unseen colours. Everything else is D44's:
networks, recipe, lengths, sampler (two applications, one try), seeds formula, scorer, FID, copying measure. All five
networks are retrained on this split.

**Checks before training.** 19 seen, 81 unseen, overlap 0, every digit and colour seen at least once, colour red seen on
digit 0 only; the scorer check on the new real unseen reference, both right on at least 0.97.

**Identity.** With the correction's output at zero the sampler reproduces the plain sum's pictures at 8 seeds.

**Reads.** As D44, on the 81 unseen combinations, 100 pictures each (8,100), and on the 19 seen.

**Comparison and bar.** As D44's, bootstrap over the 81 combinations. **Supports the correction:** ahead of the joint
model by at least 0.05 with the 95 percent interval above 0, unseen FID no more than 10 percent above. **Against:** the
joint model ahead by at least 0.05. **Null:** otherwise. Copying rule as D14 and D30. Beside it, deciding nothing: the
plain sum, and CoInD's printed rows. If D44b is approved, its three parts are also run on D44c's networks as a second
comparison under D44b's bar, read separately.

**Prediction.** The plain sum both right on about 0.10, near LACE and Composed GLIDE. The correction, trained only on
the 19 seen combinations where the experts already agree, learns little that bears on unseen ones: about 0.20. The joint
model with separate embeddings about 0.30, near CoInD's plain conditional model. So **Against**, with about 0.6
chance. A surprise would be the correction at 0.45 or more, near CoInD's 52.38, which would mean the correction learns
a rule for separating colour from shape rather than a fix for the pairs it saw.

**Cost (inferred, as D44).** About 6 to 8 GPU-hours, of which the joint model (about 1.3) is the rival training. The
code change is the seen table and the folder names, behind a split option, so D44's own run is untouched. Run kind:
tests the hypothesis on a split built to break composition.

## 2026-12-07 11:10 UTC: D14's read

**Source.** `paper1-d14-blind-626/blind-read.json` (blind round, 626 cases, strict contact rule, five sets on one
sheet), `paper1-d14-quality/d14-quality.json`, `paper1-d14-copying/distances.json`. Layouts came from the rule, since
D15 passed, so the full-data reference on the sheet is D15's picked set. Every set was sampled from its layout
fine-tune's final checkpoint (`interaction-final-sampling.pt`), D13's recipe. In all four cells the fine-tune's
lowest validation loss on the 300 held-out scenes was at update 0, so that loss rose during the fine-tune while the
blind calls held.

**Verdicts as registered.**

| Set (training scenes) | Counts right (of 626) | Contact (of 626) | Both | Verdict |
|---|---:|---:|---:|---|
| 1,000, flips and shifts | 609 | 618 | 602 | target met |
| 1,000 | 603 | 619 | 597 | near |
| 500 | 602 | 623 | 599 | near |
| 500, flips and shifts | 590 | 618 | 582 | short |
| All 6,546 (D15, same sheet) | 613 | 620 | 607 | reference |

Flips and shifts: a trade at 1,000 (counts up 6, contact down 1) and a trade at 500 (counts down 12, contact down 5).
At 500 the registered word is "trade", but both numbers fell, so in plain terms flips and shifts hurt there. The loss is
in count 3 (226 right against 235 without), with 32 pictures holding too many objects against 18.

**Copying, by the rule set before the sheet was read.** D5b's measure: a picked picture is a near-copy when its nearest
training scene in its own subset is closer than the closest of the 300 held-out scenes is to that subset (0.02637
root-mean-square on the 0 to 1 scale, the same at every size, from one held-out scene's near twin). Near-copies: 0 of
626 at 1,000 with and without flips and shifts, 1 of 626 at 500, 0 at 500 with flips and shifts, 1 of 626 at full
data. Every share is at most 0.0016, far under 0.10, so every set can carry the data claim. The 0.050 to 0.059 relayed
with the read is a different measure: D11's share of pictures nearest to the scene whose layout they were given. File:
`paper1-d14-copying/d5b-measure-design.json`, code beside it.

**Fidelity, deciding nothing.** KID × 1,000 on the 626 against 728 held-out real renders: full data 286 [254, 321];
1,000 with flips and shifts 447 [410, 487]; 1,000 546 [507, 589]; 500 598 [560, 638]; 500 with flips and shifts 595
[552, 641]. Less joint data costs realism far more than it costs counts or contact; on the sheet below the reduced sets
draw fewer shiny metal objects. Flips and shifts help realism at 1,000 (546 to 447, intervals apart) and not at 500.

**Automatic counts beside the blind ones.** The learned counter in the quality file reads 604, 607, 597, 588 and 626
against blind 603, 609, 602, 590 and 613: within 5 for the four subsets and 13 over for the reference. The relayed
"overstated by 17 to 36" is not what this file shows; it may come from the per-subset counters, which this read did not
open.

**Predictions against results.** 1,000 without flips and shifts: predicted counts 590 to 605 and contact 595 to 610;
counts fell inside, contact above. 500 without: predicted 570 to 595 and 580 to 605; both came in above. Flips and shifts
predicted to help more at 500: wrong, they hurt at 500. Target met at 1,000 with flips and shifts, given a 0.35 chance:
it happened, by 2 counts above the line.

**The named surprise.** "500 without augmentation within 10 of D13". Against the reference on the same sheet, contact is
3 above and counts are 11 below; against D13's 617 and 615, counts are 15 below and contact 8 above. So half of it
happened: at 500 scenes contact is as good as full data, and counts carry the whole gap, mostly as too many objects
at count 3.

**What the data claim may say.** At 1,000 joint scenes (15.3 percent of 6,546) the method reaches the target with
flips and shifts, and both 1,000 sets are within 10 of full data on contact. The count margin is 2, inside the spread
between sheets, so the sentence should say "within the spread of full data" and not "matches". Two things count as joint
data beside the subset. The 300 held-out scenes chose the correction's checkpoint, so at the strict counting of the G-04
revision (rule 2), the 1,000 cell touched 1,300 joint scenes (19.9 percent) and the 500 cell 800 (12.2 percent). The
counter for the pick and removal was retrained on each subset only, and so needs no extra count. D14 keeps its
registered bars, as the revision says, so the verdicts above stand, and the paper reports both counts of joint data.

**What follows by the registered triggers.** D16, D17 and D18 (and D22 with them) run after D14's 500-scene sets have
read unless the 500 set without flips and shifts meets the target. It reads near (602 and 623), so they are triggered;
they train correction forms and need the owner's yes. D29 (330 scenes) needs the better 500-scene set to meet the
target: it does not, so D29 does not run. Given that counts are the whole gap at 500 and contact is not, the triggered
designs should be read for counts at count 3 first.

![The same six cases asked for 3 red and 3 blue, from full data down to 500 scenes, and the nearest training scene to each 500-scene picture](/datasets/mmolefe/poe_repair_min/paper1/paper1-d14-copying/d14-sheet-design.png)

## 2026-12-07 11:30 UTC: where D14's automatic counts came from, and what it suggests about the count gap

The supervisor confirms the source of the "17 to 36" overstatement: `paper1-d14-pick-<cell>/summary.json`,
`by_tries["4"]["both"]["counts_right"]`, where each subset's own counter reads its own picks at 625 to 626 of 626.
The full-data counter in the quality file agrees with the blind calls within 5. So the counter retrained on 500 or
1,000 scenes (both counts right on 0.953 and 0.973 of the 300 held-out scenes) approves wrong-count tries that the
full-data counter would reject. Part of D14's count gap at 500 may therefore be the pick's counter rather than the
correction. Not yet tested: re-picking D14's saved tries with the full-data counter would separate the two at no
sampling cost, but that counter was trained on joint scenes outside the subset, so the result could only explain the
gap and could not carry the data claim. A counter trained without joint scenes (D20 or D27) is the one that could.

## 2026-12-07 11:50 UTC: the shininess dial, answers to the two open questions (a recommendation, not a registered design)

The owner's decision, relayed by the supervisor: Paper 1 reports its matte pictures as a limit; Paper 2 builds an
adapter trained once that restores shininess and is turned up or down at sampling. No Paper 1 design targets appearance.

**What is already measured.** D12's blind round asked reviewers whether any object looks like shiny metal
(`paper1-d12-blind-626/blind-read.json`, deciding nothing there). Real scenes: the scene files hold a metal object in 575
of 626, reviewers called 319 of them metal and never called metal where there was none, so the eye read at 64 × 64
pixels catches about 0.55 of true metal. Called metal: real scenes 0.51, the best version 0.34 to 0.36, with the gap
widest at count 1 (0.29 real against 0.16 to 0.19).

**Question 1: CLEVR experts or SDXL.** Recommended: Paper 1's CLEVR experts first. The renderer records every object's
material, so shininess has a true answer there, and the defect was measured there. On SDXL no picture has a material
label and the pictures are not matte to begin with, so a dial there has nothing to restore and nothing to be scored
against. SDXL can follow as a demonstration once the dial works on CLEVR. To keep Paper 1's data claim clean, the
adapter trains on single-colour renders only (each object's material known), never on joint scenes.

**Question 2: how shininess is measured.** A per-object material classifier (metal or rubber) on crops of real CLEVR
objects, the crop taken from the scene file's object position. **Usable only if**, before any generated picture is read,
it is right on at least 0.95 of held-out real objects at 64 × 64 pixels; the reviewers' eye at 0.55 recall is too weak
to carry a bar. The read: the share of generated objects called metal, against the real share at the same counts.

**A bar to register with the dial (proposed).** Over at least four dial strengths, including 0: **works** if the metal
share rises with strength (Spearman at least 0.9), at one strength sits within 0.05 of the real share, and at that
strength counts right and contact fall by no more than 5 and 8 cases on the 626 against strength 0. **Null:** the share
moves by less than 0.05 across the whole range. **Fails:** the real share is reached only where counts or contact fall
further. KID beside it, deciding nothing.

## 2026-12-07 15:35 UTC: D30's read, and D30c (each side's better recipe, at two training seeds)

**Source.** `paper1-d30-blind-626/blind-read.json` (blind round, 626 cases, eight sets on one sheet, first reviewer's call
per picture), copying by D5b's measure in `paper1-d30-blind-reads/copying/copying.json`, KID and the automatic count in
`paper1-d30-blind-reads/quality/quality.json`. The sheet and the extra comparisons below are in
`paper1-d30-blind-reads/design-read/` (`sheet.py`, `bestvbest.txt`). Recounting counts right per set from the call files
gives the file's eight numbers exactly.

**Verdicts as registered.** Each D14 set against the joint model trained on the same scenes the same way.

| Training scenes | Correction: counts right, contact (of 626) | Joint model: counts right, contact | Cases only one side got the counts right (correction, joint) | Verdict |
|---|---:|---:|---:|---|
| 500 | 603, 623 | 584, 620 | 35, 16 (p 0.0055) | supports the correction |
| 1,000, flips and shifts | 605, 616 | 587, 620 | 37, 19 (p 0.011) | supports the correction |
| 1,000 | 599, 619 | 591, 620 | 33, 25 (p 0.18) | inconclusive |
| 500, flips and shifts | 593, 618 | 597, 621 | 26, 30 | inconclusive |

No pair reads against. Both p values stay under 0.05 after Holm's adjustment over the four pairs (0.0055 against 0.0125,
0.011 against 0.0167). Contact is within 4 cases in every pair: the whole difference is in counts, and mostly at count 3
(at 500, 235 against 224 right), where the joint model draws too many objects (30 pictures against 19) and too few (11
against 4).

**The copying rule, applied as set before the sheet.** By D5b's measure every set copies on at most 1 of its 384 picked
pictures (share at most 0.0026), so every set can carry the data claim. The joint model's KID × 1,000 on the 384 is 195 to
409, under the 852 line, so no rival was "kept before it could draw", and both wins count for the correction.

**Beside the verdict, deciding nothing.** KID × 1,000 on the 626 against held-out real renders: correction 447 to 598,
joint model 182 to 429, better for the joint model in every pair. On the sheet the joint model draws shiny metal objects
and large cubes as the real scenes do, while the correction draws mostly matte cylinders and spheres. Network calls per
picture: about 1,693 for the correction against 531 for the joint model (four tries each), so the correction costs about
3.2 times as much. Reviewer check: 51 of 60 real renders called right on everything (0.85, as D14's 0.83), 57 of 60 on
counts; on the 507 pictures a second reviewer also called, the two agree on counts right for 491 (0.97).

![500 joint scenes: cases where only one side drew the counts right, correction above and joint model below](/datasets/mmolefe/poe_repair_min/paper1/paper1-d30-blind-reads/design-read/d30-sheet-n500.png)

**Predictions against results.** At 500 without flips and shifts the correction was predicted to lead on counts by 10 to
40 and be within 10 on contact: it led by 19, contact +3. At 1,000 both were predicted within 10: true without flips and
shifts (+8), false with them (+18). The named surprise (the joint model ahead on counts at 500) did not happen in the
registered pair, but at 500 with flips and shifts it is 4 ahead, inside the inconclusive band.

**What the verdict does not settle.** The two supporting pairs are the two where the joint model had its weaker recipe and
the correction its stronger one. Switching flips and shifts on alone moves the joint model by +13 counts at 500 (p 0.046)
and −4 at 1,000, and the correction by −10 at 500 and +6 at 1,000. The leads (18 and 19) are not much larger than these
swings. Each side's better recipe against the other's, a mixed comparison since the recipes differ: at 500 the correction
603 against the joint model's 597 (+6, 23 cases against 17, p 0.21); at 1,000, 605 against 591 (+14, 33 against 19, p 0.035;
contact −4). D26's spread (counts 609 to 614 over three correction seeds, range 5) covers the correction only; the joint
model has one training seed per cell and its seed spread is unmeasured. The same D14 pictures read on D14's sheet and on
this one give 609 and 605 (1,000 with flips and shifts), 603 and 599, 602 and 603, 590 and 593: up to 4 apart, so D14's
"target met" (at least 607) holds on D14's sheet and not on this one. D14's verdict stands as registered; the paper reports
both reads.

**What the paper may say now.** At 500 and 1,000 joint scenes, with layouts, tries, pick and counter matched, the correction
draws the right counts in 18 to 19 more of 626 cases than a joint model trained on the same scenes in two of four recipes,
and is never behind by more than 4; contact is tied; the joint model's pictures are closer to real ones and cost about a
third as much to draw. It may not yet say the correction is more data-efficient at 500 scenes, because the joint model's
better recipe at 500 is within 6.

### D30c: each side's better recipe, at a second training seed

**Question.** At 500 and 1,000 joint scenes, with each side trained by the recipe that did better for it on D30's sheet,
does the correction's count lead exceed the spread between training seeds on both sides?

**What is trained.** Four new trainings, each a second seed of a D30 set, by that set's recipe unchanged: the joint model at
500 with flips and shifts and at 1,000 without (base and layout fine-tune, D30's recipe); the correction at 500 without
and at 1,000 with (D14's recipe). The seed-0 sets already on D30's sheet are reused, so each cell has two seeds per side.

**Identity check, before training.** Each new training prints the SHA-256 of its sorted scene list and its augmentation
flag, and both match its seed-0 set; the seed is the only setting that differs.

**Sampled and read.** D15's rule layouts, four tries, D9's pick and the cell's subset counter, as D30. The four new sets and
the four seed-0 sets are read blind on one new sheet (8 × 626 pictures), so all eight share one round of reviewers.

**Bars.** Per cell. **Supports the correction at this N:** the correction's lower seed is above the joint model's higher
seed on counts right, the mean lead is more than 10, and the correction's mean contact is no more than 5 behind.
**Against:** the joint model's mean ahead by more than 10 on counts right or contact. **Inconclusive:** otherwise. Reported
beside it, deciding nothing: the seed-0 sets' numbers on this sheet against D30's sheet, KID, copying by D5b's measure,
calls per picture, and per-seed paired tests.

**Prediction.** At 1,000: supports, about 0.5 chance (mean lead about 12). At 500: inconclusive, about 0.6 chance (mean lead
about 6). A surprise would be the joint model's mean ahead by more than 5 at 1,000: then D30's support there came from
one lucky seed.

**What follows.** If it supports at 1,000 only, the data claim is stated at 1,000 scenes (15.3 percent of 6,546, or 19.9
percent counting the 300 held-out scenes that chose the checkpoint) and not at 500. If it supports at neither, the claim
left is D31's (a pair no joint scene shows) and the compute and realism costs above are reported against the correction.
D16, D17, D18 and D22 keep their purpose, a correction form that raises counts at 500, and their bars against D14's
500-scene set are unchanged; a form that passes them is the way to make the 500 claim hold.

**Cost.** About 35 GPU-hours for the two joint-model trainings (D30's rate) and about 38 for the two corrections (D14's
measured 75 for four sets), about 2.4 hours of sampling, one blind round of 5,008 pictures. It trains joint models, so it
needs the owner's yes typed in the supervisor session. Run kind: the fair rival for the data claim, repeated.

## 2026-12-07 16:05 UTC: D20 stage 2's read, and whether D27 runs

**Source.** `paper1-d20-blind-626/blind-read.json` (blind round, 626 cases, one sheet with D14's 500-scene set), and the
automatic reads in `paper1-d20-pick/summary.json` and `paper1-d14-pick-n500/summary.json`.

**Verdict as registered: inconclusive, a trade.** With the single-colour counter in the step-18 removal and the pick,
counts right 604 against 602 and contact 613 against 623 of 626. Pass needs counts no more than 5 below and contact no
more than 8 below: counts pass, contact is 10 below. Fail needs counts more than 15 below: they are 2 above. Paired, contact
is right only for the single-colour counter's set in 1 case and only for D14's in 11. The loss is at 2 and 3 objects
per colour (231 against 235, 248 against 254). Reviewer check: 53 of 60 real renders right. Prediction (pass, 0.6
chance): did not happen.

**Where the contact goes, automatic and deciding nothing.** Pixel contact on try 0 alone, before any pick, is 441 with the
single-colour counter against 460 with D14's, so the loss starts at the step-18 removal. Four tries and the pick raise
both to 609 and 619, halving the gap. This matches stage 1, where the counter read 0.913 on renders with a red and a blue
object touching: a touching pair miscounted at step 18 sends the removal to an object that was part of the contact.

**D27 is not triggered as written.** Its trigger is counts more than 5 below, and counts are 2 above. The trigger was
written on counts while the shortfall came on contact, which is the error D27's composites and its touching bar (0.96 on
touching renders) aim at. Running it now is a new choice made after D20's read, recorded as such, with D27's bars
unchanged. It is not needed for the data claim: G-04 rule 4 allows a counter trained on the cell's own N scenes, which
D14's is. It is needed only for a method whose counter has seen no joint scene. Recommendation: hold D27 unless the owner
wants that stronger statement, at about 4 to 7 GPU-hours and one blind round.

## 2026-12-08 01:15 UTC: D48, a Langevin corrector on Coloured MNIST (D44's networks, sampling only)

The owner asked for this design, relayed by the supervisor. Nothing trains.

**What it starts from.** D44's read (`paper1-d44-read/d44-read.md`). Share of the 5,000 unseen-combination pictures with
both digit and colour right: plain sum 0.380, correction 0.596, joint model 0.987. The correction's misses are digits (digit
0.596, colour 0.999). On the seen half the correction is below the plain sum (0.743 against 0.808), so it is weak on pairs it
trained on as well. The corrector has helped once and failed once. On the squares toy, at step size 0.05 σ² after every Heun
step above σ 0, it lifted the correction from 0.895 to 0.996 at 20 steps and left the plain sum at 0. On CLEVR it took contact
from 501 to 492 at 5 steps and 483 at 20, with no better size among four.

**Question.** Are the correction's digit misses on unseen combinations sampling error that more steps at each noise level
remove, or does the corrected score itself point at the wrong digit?

**The single comparison.** The correction with 20 and with 5 corrector steps against the correction with none, on the same
networks, starting noises and scorer. Only the number of corrector steps differs.

**The corrector, fixed now.** `paper1_sample.push_corrector` as it stands. After Heun step i lands at σ_{i+1} above 0, K
steps x ← x + η (D(x, σ) − x) / σ² + √(2η) z with η = 0.05 σ², where D is the system's own denoiser at that σ (for the
correction, the plain sum plus the correction applied twice, as D44 samples). z comes from a CPU generator seeded 200,000
plus the picture's seed. That function draws noise at 64 by 64; D44's pictures are 32 by 32, so the noise takes x's shape. K
is 0, 5 or 20, with one step size (the toy's), and no sweep, since CLEVR's sweep found nothing.

**Arms.** Plain sum, correction and joint model, each at K = 5 and K = 20. K = 0 is D44's own pictures, not sampled again.
Unseen half: D44's 50 combinations × 100 seeds (5,000 per arm). Seen half: D44's 50 combinations × the first 20 seeds each
(1,000 per arm), as a check for damage.

**Identity check, before any arm.** With K = 0, the new sampling path reproduces D44's saved pictures exactly at 8 seeds for
each of the three systems.

**Reads.** D44's scorer (digit classifier on grayscale MNIST, colour by the stroke's nearest palette colour), D44's unseen FID
(5,000 against half A of the real unseen reference, floor 1.801), and copying share by D5b's measure. Each picture is paired
with D44's picture from the same seed.

**Bars, for the correction.** Each K against K = 0 on the unseen both-right share, bootstrap over the 50 combinations,
intervals at 97.5 percent since two K values are read. **Supports the corrector:** at some K, ahead by at least 0.05 with the
interval above 0, unseen FID no more than 10 percent above 7.517 (at most 8.27), and seen both-right no more than 0.05 below
the same 1,000 seeds at K = 0. **Against:** at some K, behind by at least 0.05 with the interval below 0. **Null:** otherwise.
Beside it, deciding nothing: the plain sum's and the joint model's shares at each K; digit and colour separately; the
correction at its better K against the joint model at K = 0; copying share (D14 and D30's rule: above 0.10 cannot carry a
claim); network calls per picture.

**Prediction.** Null, about 0.6 chance, with the correction within 0.03 of 0.596 at both K values. The squares toy's gain came
where the correction's score was already right and the sampler lagged; here the correction is weak even on seen pairs, which
looks like an error in the score, not in the sampling. Supports about 0.25; against about 0.15 (at low σ an inaccurate score
plus added noise can smear strokes). Plain sum within 0.03 of 0.380, as on the toy. Joint model within 0.01 of 0.987. A
surprise is the correction at 0.75 or more at K = 20: then most of its unseen gap is sampling error, and the paper's method
gains a sampler step on this benchmark that CLEVR did not show.

**What follows.** If it supports the corrector, D44b and D44c's correction arms are read again with the corrector added, as
a separate design with its own bars. If null or against, the unseen-digit gap is in the correction's score, and the work goes
to training (the correction's weakness on seen pairs first).

**Cost.** D44 drew 10,000 pictures per system in 1,720 to 2,623 seconds per half on an RTX 3060 (63 evaluations per picture);
each corrector step adds one evaluation at each of 31 landings, so K = 5 costs about 3.5 times D44 and K = 20 about 10.8
times. D44's unseen half took 1.46 hours for the three systems together, so the unseen arms take about 21 GPU-hours and the
seen checks about 3: about 24 GPU-hours on an RTX 3060, less on a faster card,
splittable across jobs by system and K. It does not touch D44b's running sampling (job 102154). Run kind: sampling-only
check of a published sampler step on a benchmark it has not met. Needs the owner's yes.

## 2026-12-08 01:40 UTC: D48 trimmed by the owner before any picture was drawn

Relayed by the supervisor. Two arms remain, both at K = 20: the correction, and the plain sum as the control. The K = 5 arms
and the joint model's corrector arms are dropped. The owner's reason: the corrector only improves sampling of the product
the system defines, so it cannot help where that product lacks the joint picture, and the joint model already sits at 0.987.

**What stays as registered.** The comparison (the correction at K = 20 against K = 0 on the unseen both-right share), the
identity check, the reads, the FID and seen-half limits, and the 97.5 percent bootstrap interval. That interval was set for
two K values; with one left it is kept, not loosened. The prediction stands: null, about 0.6 chance.

**Cost, from D44's measured times on an RTX 3060 (20 corrector steps make 10.84 times D44's evaluations).** The correction's
unseen arm takes about 7.9 GPU-hours, the plain sum's about 6.1, and the two 1,000-picture seen checks about 2.1: about 16
GPU-hours in all, not 8. The correction alone with its seen check is about 9; the plain sum's control can run after it if time
is short, since it decides nothing.

## 2026-12-09 11:52 UTC: D44k and D46k, the held-out combination kept rare instead of absent

The owner's yes (relayed by the supervisor, 9 December): rewrite the outside benchmarks so they test Paper 1's own claim,
that a correction reaches a joint model's level on less joint data. D44 and D46 hold the tested combination at zero
examples, where a correction can only learn that the combination never occurs: D46's correction drew smiling women in 35.0
percent and serious men in 28.4 percent of its pictures, against 9.8 and 15.7 for the plain sum (`paper1-d46-read/d46-read.json`).
The paper keeps D44 and D46 as the zero-example regime, outside the claim. Written now; launched only after the owner's yes
on Friday 11 December.

### D44k: Coloured MNIST with each held-out combination at k examples

**Question.** As the number k of training images of each held-out digit-and-colour combination grows, does the correction
reach the joint model's level on those combinations at a smaller k than the joint model does?

**Data.** D44's data, seen table and test reference unchanged (`seen-combinations.json`, 50 seen and 50 held-out
combinations, 60,000 training digits). For each held-out combination (digit d, colour c), k of digit d's training images
are coloured c in place of their seen colour, so the training set stays 60,000 images. The k images are a fixed seeded
choice and nested: the 10 are among the 30, the 30 among the 100, and so on. Each k's image list (file, digit, colour) is
written with its SHA-256 before training, and the count per combination is printed and checked.

**The grid, k = 10, 30, 100, 300, 1,000 per combination, with D44's zero as the left end.** Half-decade steps across
three decades. At 10 the combination is a handful, where copying is the main risk. A seen combination holds about 1,200
images (60,000 over 50), so at 1,000 the held-out combinations are nearly as common as the seen ones and the curve ends at
near-balanced data. **Staged:** 10, 100 and 1,000 first; 30 and 300 only if the two curves cross the target between those
points, so the crossing k is known to a half-decade.

**The systems at each k, all on identical data; the experts stay D44's.** (1) The plain sum of D44's frozen digit, colour
and unconditioned experts (they keep their zero-example training: the owner's choice, so only the parts that see joint
data change with k). (2) The correction on those experts, D44's recipe, trained on that k's 60,000 images. (3) The joint
model, D44's recipe, trained twice on the same images, with and without augmentation (shifts of up to 2 pixels; no
left-right flips, which change digits), as D30 gives the rival both its recipes. Each joint training keeps the checkpoint
with the lowest loss on D44's validation images; the better of the two by that loss is the rival's point at that k. The
correction runs one recipe (its own, as D44 trained it), so the comparison favours the rival if anything.

**Reads at each k.** On the 50 held-out combinations, 100 pictures each (5,000, D44's seeds): both attributes right by
D44's scorer (its check stands). Beside it, deciding nothing: both right on 1,000 pictures of seen combinations (D48's
seeds), so a gain on the rare combinations cannot hide a loss elsewhere; unseen FID against D44's real reference with its
floor; and the copying share against that k's rare training images by D5b's measure. The zero-k points are D44's own
numbers (correction 0.596, joint 0.987, plain sum 0.380), not retrained. D48's plain sum with 20 Langevin steps (0.637
held out, 0.988 seen) is drawn as a flat line: it uses no joint data, so it does not change with k.

**The target and the bar, in D14 and D30's shape.** The target is the joint model's own both-right on the held-out
combinations at k = 1,000, minus 0.03 (0.03 is about the half-width of D48's 97.5 percent intervals over the 50
combinations). For each system, its **k at target** is the smallest grid k whose both-right is at or above the target.
**Supports the correction:** its k at target is at least one grid step below the joint model's, and at its own k at target
it leads the joint model by at least 0.05 with the bootstrap interval over the 50 combinations above 0, its unseen FID no
more than 10 percent above the joint model's, and its seen-combination both-right no more than 0.05 below the joint
model's. **Against:** the joint model reaches the target at the same or a smaller k, or leads by at least 0.05 at every k.
**Null:** otherwise. A system whose copying share is above 0.10 at a k cannot carry the claim at that k (the D14 and D30
rule).

**Identity.** At k = 0 the data script reproduces D44's training list byte for byte (its SHA-256 equals D44's). The
correction's output at zero reproduces the plain sum's pictures at 8 seeds, as in D44.

**Prediction.** Against, at about 0.7. On D44's seen combinations, where data is plentiful, the correction reaches 0.758
both right against the joint model's 0.988 (D48's seen check at no corrector steps), so it is unlikely to reach a target
near 0.96 at any k. The joint model, at 0.987 already with no examples, sits at the target from the start. A surprise
would be the correction above 0.95 by k = 100: then its weakness at zero is the missing combination, not its fit.

**Cost, from D44's measured times (RTX 3060).** Per k: two joint trainings 7.6 GPU-hours (3.8 each, the rival trainings),
one correction 5.9, sampling and reads about 1.5: about 15 GPU-hours. Stage one (three k) about 45; the two fill points
about 30 more. Run kind: tests the data claim on attribute composition.

### D46k: CelebA with smiling men at k examples

**Question.** As the number k of smiling-male training images grows, does the correction reach the joint model's level on
smiling men at a smaller k than the joint model does?

**Data.** D46's arrays and seen split. k smiling males from the official training split are added back to it: a fixed
seeded choice, nested across k, with the list and its SHA-256 written before training. The prep script prints how many
smiling males the training split holds, so the top of the grid is checked against what exists.

**The grid, k = 10, 30, 100, 300, 1,000, with D46's zero as the left end; staged as D44k (10, 100, 1,000 first).** The same
half-decades. A seen cell of CelebA holds tens of thousands of faces, so at 1,000 smiling men are still rare; the curve
covers the rare regime, which is the claim, and the target is set at its top end.

**The systems at each k.** As D44k: D46's frozen smiling, male and unconditioned experts (zero-example training kept); the
correction trained on that k's data; the joint model trained twice, with and without augmentation (left-right flips and
shifts of up to 3 pixels, as D30's), checkpoint by D46's validation loss, the better one as the rival's point.

**Reads at each k.** 5,000 pictures asked for smiling male (D46's first 5,000 seeds), read by D46's two-head classifier
(its check stands): both right (CS), with the shares of smiling women and serious men beside it (D46's pull shows there).
FID against the real held-out smiling males, and copying against that k's smiling-male training images. The zero-k points
are D46's own (correction 0.189, joint 0.814, plain sum 0.692).

**The target and the bar.** As D44k: the target is the joint model's CS at k = 1,000 minus 0.03, with the bootstrap over
the 5,000 pictures. **Supports**, **against** and **null** as D44k's, without the seen-combination line (D46 reads one
cell); the copying rule applies.

**Identity.** At k = 0 the data script reproduces D46's training list (SHA-256 equal). The correction's output at zero
reproduces the plain sum at 8 seeds.

**Prediction.** Against, at about 0.7: the joint model is at 0.814 with no examples, and the correction starts at 0.189
and must learn against tens of thousands of faces that say smiling men are rare. A surprise would be the correction above
the joint model by k = 100.

**Cost, from D46's measured times (RTX 3060).** Per k: two joint trainings 11.4 GPU-hours (5.7 each, the rival trainings),
one correction 12.0, 5,000 pictures per system about 3 (correction 2.0, joint 0.5 each): about 26 GPU-hours. Stage one
about 79; the two fill points about 53 more.

### What these two can and cannot carry

Both are attribute composition of one object, where the 9 December reads show the plain product close to right once
sampled properly (D48: the plain sum with 20 Langevin steps at 0.988 on seen pairs, the joint model's level) and where the
joint model already reaches unseen combinations (D44 0.987, D46 0.814). The prediction for both is therefore against. The
claim Paper 1 makes, a correction for pixels where two experts interact, lives on CLEVR touching objects, where D14 and D30
already measure the same curve with the number of joint scenes in place of k. **The same design on CLEVR, D31k,** would add
k scenes of 3 red with 3 blue back to D31's pack (k = 10, 30, 100, 300); it is the version most likely to show the data
claim on a rare combination, and its cost (D30's scale: about 70 GPU-hours for four rival trainings, plus corrections) is
for the owner to weigh against D44k and D46k.

## 2026-12-09 12:05 UTC: the owner's choice for Friday, and D31k

The owner, in this session on 9 December: **D31k first, with D44k's first stage (k = 10, 100, 1,000) beside it, on
Friday.** D46k is not chosen. Both D31k and D44k train joint-model rivals, so each launch needs the owner's yes typed in the
supervisor session on Friday.

### D31k: 3 red with 3 blue at k joint scenes

**Question.** As the number k of touching 3-red-with-3-blue scenes in the joint training pack grows, does the correction
reach the joint model's level on those scenes at a smaller k than the joint model does? D31 is the zero point.

**Data.** D31's pack (`paper1-d31-pack`, 9,578 training scenes of the eight count pairs other than 3 and 3) plus k scenes of
3 red with 3 blue, drawn from the 3,526 such training scenes of the equal pack (`paper1-pack-joint4-touching/s1/count-3`, 3,909
minus the 383 held out for validation), a fixed seeded choice, nested across k. Each k's file list and its SHA-256 are
written before training, with the per-pair counts printed.

**The grid: k = 10, 30, 100, 300, 1,000, staged 10, 100, 1,000 first;** 30 and 300 only if the curves cross the target
between those points. At 1,000 the pair is about as common as each other count pair in the pack (9,578 over eight pairs is
about 1,200 each).

**What is trained at each k: each side continues from its own D31 model.** The correction starts from D31's correction
(after its layout fine-tune) and the joint model from D31's joint model (after its layout fine-tune); both saw no 3-and-3
scene. Each trains on for 13,000 updates on D31's pack plus the k scenes, by the recipe of its own layout fine-tune (same
batch, learning rate and checkpoint rule), so the pair differs in one thing, the model. This is the realistic use (a few
examples of a rare combination added to a trained system) and costs about a quarter of training from scratch. The counter
stays D31's, which saw no 3-and-3 scene, so the repair, removal and pick are the same at every k and for both sides.

**Sampled.** D31's 256 cases asking for 3 red and 3 blue, D15's rule layouts, four tries, D9's pick with D31's counter.
Both sides at each k on one blind sheet (512 pictures per k), read with D30's brief.

**The target and the bar, in D14 and D30's shape.** The target is the full-data joint model's level on the same 256 cases
(EXP-G-06, which trained on all 6,546 scenes including 3 and 3), minus 5 on counts right and on contact (D14's 10 of 626,
scaled to 256 cases). Its two numbers are read from EXP-G-06's blind round on those cases and written into this file
before any D31k picture is sampled. **EXP-G-06's joint model, blind, on the 256 cases at 3 and 3: counts right 246, contact 256, so the target is counts right 241 and contact 251** (`/datasets/mmolefe/poe_repair_min/paper1/paper1-g06-blind-626/blind-read.json`, set `joint_layout_given_four_tries`, third entry of `counts_right_by_count` and `contact_by_count`; the correction on the same sheet read 249 and 251). For each side, its **k at target** is the smallest grid k at which both its counts
right and its contact reach the target. **Supports the correction:** its k at target is at least one grid step below the
joint model's, and at its own k at target it is ahead by more than 10 on counts or contact, neither more than 5 behind,
paired test p below 0.05 (D30's bar). **Against:** the joint model reaches the target at the same or a smaller k, or is
more than 10 ahead at every k. **Null:** otherwise. A side whose copying share against the k added scenes is above 0.10 at
a k cannot carry the claim at that k (the D14 and D30 rule). Beside it, deciding nothing: D13 on the same 256 cases (ours
with all the data), calls per picture, KID.

**Identity.** The k = 0 pack's SHA-256 equals D31's. Before training at each k, the starting checkpoints are D31's by
SHA-256, and 8 cases sampled from them reproduce D31's pictures byte for byte.

**Prediction.** Supports at about 0.45, null 0.35, against 0.2: the correction reaches the target by k = 10 to 30 because
its experts already draw three objects of each colour, while the joint model needs about 100 to 300 to learn the pair's
layout of six objects. A surprise would be the joint model at target by k = 10: then a handful of examples is all a joint
model needs, and the data claim on rare combinations fails.

**Cost, from D31's measured times (RTX 3060).** Per k: the correction's 13,000 updates about 8.6 GPU-hours (2.38 s an
update), the joint model's about 4.9 (1.34 s an update, the rival training), sampling about 1: about 15 GPU-hours, plus
one blind round of 512 pictures. Stage one about 45 GPU-hours and three blind rounds; the two fill points about 30 more.
Run kind: the test of the data claim on a rare combination.

**Order on Friday.** D31's own read (k = 0) comes first; D31k's stage one launches after it with D44k's stage one beside it.

## 2026-12-09 12:07 UTC: D31k's bar, contact read as a guard (before any D31k picture)

The supervisor wrote D31k's target from EXP-G-06's blind round on the 256 three-and-three cases: the joint model 246
counts right and 256 contact, so the target is 241 and 251. On the same sheet the correction with all the data scores 249
and 251: its full-data contact equals the target exactly. An absolute contact target would then decide D31k on one or two
pictures near the ceiling, whichever side happens to clear 251, and could keep the correction off target at every k while
it leads on counts. No D31k picture exists, so the bar is set now, once:

- **k at target is read on counts alone:** the smallest grid k at which a side's counts right reach 241.
- **Contact is a guard at each k, as in D30:** a side is not credited at a k where its contact is more than 5 below the
  other side's at the same k.
- **Supports the correction:** its k at target at least one grid step below the joint model's, the guard holding there, and
  at that k ahead by more than 10 on counts with the paired test p below 0.05. **Against:** the joint model reaches 241 at
  the same or a smaller k with the guard holding, or is more than 10 ahead on counts at every k. **Null:** otherwise.
- The copying rule, identity, prediction and cost are unchanged.

## 2026-12-09 12:24 UTC: D44d (why the correction loses on seen pairs), D44s (scarce joint data on Coloured MNIST), and the diagnostic reading written first

The owner's yes (relayed by the supervisor, 9 December): design the Coloured MNIST diagnosis for Friday, then a
scarce-joint-data version that mirrors CLEVR, inside the frame of
[when composition needs a learned term](when-composition-needs-a-learned-term.md). Nothing launches before Friday.

### A check of the frame

The identity is right as written (Bayes' rule three times; the priors are constant in x). Three precisions:

1. **Which reference.** The note's form divides by the unconditioned p_σ(x), which fits Coloured MNIST and CelebA. On CLEVR
   the third model is the empty-scene expert and the experts model "red only" and "blue only", so the exact form there is
   the four-cell odds ratio of [the residual reading](reading-the-residual.md): δ = σ² ∇ log [P(both)P(empty) /
   (P(red only)P(blue only))], every probability judged from the noisy picture. Both are the same identity with a different
   fourth cell.
2. **Errors 2 and 3 are one term in the formula.** δ is a single log ratio; how much of it is "interaction" and how much
   "marginal bias" depends on which marginal one calls the target. They separate only operationally, as the note's second
   read says: what debiasing the experts without the target cell fixes is marginal bias, what only joint examples fix is
   interaction. The paper should define them that way.
3. **A correction learns error 1 too.** Trained on joint data at every noise level, it estimates the whole δ, including the
   part a corrector would fix with no data. On Coloured MNIST it is therefore not the wrong tool in principle but a costly
   one, and there badly fitted: it scores 0.758 on seen pairs it trained on, against the plain sum's 0.805 (D48, no
   corrector steps), and 0.709 against 0.922 on D44c's split. D44d asks why.

### The diagnostic reading, written before each method result

The cheapest form, for every benchmark: the plain sum with D48's corrector settings (20 Langevin steps after each Heun
step, step 0.05σ², noise from a generator seeded 200,000 + seed), on the benchmark's own evaluation cases or a fixed subset
of them, read by the benchmark's own scorer, beside the joint model's existing number. Written as two lines before the
method runs: the reading ("reaches the joint model": within 0.03 on a 0-to-1 score, or within 10 cases of 626 on CLEVR;
"well below": more than 0.10, or more than 30 cases), and the prediction it implies for the correction (reaches: the
correction can at best tie, at a cost in joint data; well below: the correction should help where joint examples exist).

| Benchmark | Diagnostic run | Status |
|---|---|---|
| CLEVR touching (D14, D30, D31, D31k) | J1: the plain sum with the corrector on the 626 touching cases, which include D31's 256 three-and-three cases; about 2 GPU-hours | to run first on Friday |
| Coloured MNIST, D44's split (D44k) | D48's plain-sum arm: 0.988 seen, 0.637 unseen, joint 0.988 and 0.987 | done: reaches on seen pairs, well below on unseen |
| Coloured MNIST, scarce joint data (D44s) | the plain sum of D44s's experts with the corrector, after the experts train and before any correction or rival | inside D44s, step 2 |
| CelebA (D46, D46k if ever run) | the plain sum with the corrector on D46's networks, 2,000 samples asked for smiling male (about 7 GPU-hours) | offered, not chosen |

### D44d: why the correction scores below the plain sum on seen pairs

**Question.** On the seen combinations it trained on, why does the correction draw the right digit less often than the plain
sum (D48 with no corrector steps: 0.758 against 0.805; D44c's split: 0.709 against 0.922)? Four candidate reasons, one arm
each: it is applied twice and overshoots; it is too strong at every noise level; it is wrong in one band of noise levels;
or it is a poor fit to its own data.

**Networks.** D44's experts and correction, unchanged; D44c's for the second split in arms 1 and 2. No training. Sampling
is D44's: 32-step Heun from each seed's own starting noise, single try, no repair.

**Arms, each on D48's 1,000 seen-pair seeds (20 per seen combination), read by D44's scorer.**

0. **Fit, no sampling.** On D44's validation images of seen combinations, the denoising error of the plain sum, the plain
   sum plus one application and plus two, at each of the 32 sampler noise levels, 8 noise draws per image, shared across
   the three. If the correction lowers the error at every level, it fits its data and the harm comes from sampling; where
   it raises it, it is a poor fit there.
1. **Applications:** 0 (the plain sum), 1 and 2 (D44's), at full strength. Also on D44c's networks.
2. **Strength of one application:** 0.25, 0.5 and 0.75 (0 and 1 are in arm 1). Also 0.5 on D44c's networks.
3. **Noise band:** one application on steps 0 to 10 only, 11 to 20 only, 21 to 31 only (σ above 8.3, 8.3 to 0.6, below 0.6).
4. **Where the digit flips.** For every seed where the plain sum's digit is right and D44's correction's is wrong, both are
   rerun from the same noise with every step's state saved; the scorer reads the digit of each step's clean-picture guess
   (D = x minus σ times the step's slope); the flip step is the first step after which the two reads differ and stay
   different. Reported as a histogram over those seeds.
5. **D44b's transferable parts** (late weight 0, autoguidance on steps 23 to 31, four tries with D44b's pick) on the same
   seen seeds, as a separate arm: what the CLEVR recipe's sampler parts do here.

**Bars, on the seen-pair both-right share, bootstrap over the 50 seen combinations, 95 percent.**
- **Overshoot (the fix is in the sampler):** some arm of 1 to 3 reaches at least the plain sum's share plus 0.03 with the
  interval of its lead over the plain sum above 0. Then Paper 1's recipe is re-tuned per benchmark before any Coloured MNIST
  method result is reported.
- **Poor fit (the fix is in training):** no arm of 1 to 3 beats the plain sum by 0.03, and arm 0 shows the correction raising
  the denoising error at some noise level by more than 5 percent. Arm 3 and arm 4 name the band.
- **Neither:** otherwise, reported as found.

**Identity.** At strength 0 and at 0 applications the sampler reproduces the plain sum's pictures byte for byte at 8 seeds;
at 2 applications and strength 1 it reproduces D48's no-corrector correction pictures at 8 seeds.

**Prediction.** Overshoot at about 0.5: one application at full strength reaches 0.80 to 0.83, and the strength sweep peaks
between 0.5 and 0.75. Poor fit at about 0.35, with the harm in the middle band (steps 11 to 20) where the digit's shape is
settled, and the flip step between 9 and 15. A surprise would be the correction raising the denoising error at high noise
(steps 0 to 10), where it should help most.

**Cost, from D44's measured times (RTX 3060; 1,000 pictures with two applications about 0.15 GPU-hours).** Arms 1 to 3 and 5
about 1.6 GPU-hours, arm 4 about 0.2, arm 0 about 0.2: about 2 GPU-hours. No rival training. Run kind: diagnosis.

### D44s: Coloured MNIST with scarce joint data, built like CLEVR

**Question.** With each concept learned from data that does not contain the other, and only N coloured digits as joint
data, does the correction reach the full-data joint model's level at a smaller N than a joint model does?

**The experts, each trained without the other concept, as CLEVR's.**
- **Digit expert:** EDM2-xs at 28 × 28 (padded to 32), told the digit, trained on MNIST's 60,000 training digits in grey
  (white strokes on black).
- **Colour expert:** told the colour, trained on EMNIST's letters (not digits, so it never sees a digit's shape), each
  letter's stroke (pixels above 0.5) coloured with one of D44's ten colours, uniformly. EMNIST is a public download
  (torchvision) the supervisor fetches to `/datasets/mmolefe/emnist`.
- **Reference (the empty-scene model's counterpart):** trained on the same letters in grey, told nothing. It holds neither
  concept, so the plain sum D_digit + D_colour − D_reference is CLEVR's red + blue − empty with the four-cell identity exact,
  and the interaction is visible in the pixels: the colour has to land exactly on the digit's strokes.

**Joint data.** N coloured digits: MNIST training digits not used elsewhere in D44s's reads, each coloured with one of the
ten colours, a fixed seeded choice, nested across N. **The grid: N = 50, 150, 500, 1,500, 5,000; staged 50, 500, 5,000
first.** At 50 most of the 100 combinations have no example, so the read splits combinations with and without an example in
that N. At 5,000 each combination has about 50.

**Systems at each N.** (1) The plain sum (constant in N). (2) The correction on the frozen experts, D44's recipe, trained on
the N joint images. (3) Rival A: a joint model told digit and colour, trained from scratch on the N images. (4) Rival B: the
same network started from the digit expert, a colour embedding added at zero, fine-tuned on the N images. Each rival keeps
its lowest-validation-loss checkpoint; the better rival at each N is the comparison.

**The full-data level.** A joint model trained on all 60,000 training digits, each coloured uniformly with one of the ten
colours (one more rival training). Its both-right share on the read is the level; the target is that share minus 0.03.

**Step 2, the diagnostic reading, before any correction or rival trains:** the plain sum with D48's corrector on the read's
first 1,000 pictures, written into this file with its prediction (as above).

**Reads at each N.** 50 pictures for each of the 100 combinations (5,000), fixed seeds: both right by D44's scorer (a digit
classifier on grey MNIST and the colour pixel rule; its check on real coloured test digits, at least 0.97, before any
read). FID against coloured test digits. Copying share against the N joint images by D5b's measure.

**Bar, in D14 and D30's shape.** Each system's N at target is the smallest grid N with both-right at or above the target.
**Supports the correction:** its N at target is at least one grid step below the better rival's, and there it leads that
rival by at least 0.05 with the interval over the 100 combinations above 0, FID no more than 10 percent above the rival's.
**Against:** a rival reaches the target at the same or a smaller N, or leads by 0.05 at every N. **Null:** otherwise. The
copying rule (above 0.10, a system cannot carry the claim at that N) applies; at N = 50 it is expected to bind on the
rivals.

**Identity.** The correction's output at zero reproduces the plain sum's pictures at 8 seeds. Rival B at update 0 equals the
digit expert's output for every colour label.

**Prediction.** Supports at about 0.5. The plain sum with the corrector reaches about 0.6 to 0.8 (the colour must follow the
strokes, an interaction the experts cannot supply), so the correction has something to learn; it reaches the target by
N = 500, rival B by 1,500 to 5,000, rival A not below 5,000. A surprise would be the corrected plain sum within 0.03 of the
full-data joint model: then this benchmark has no interaction either, and the correction can only tie.

**Cost, from D44's measured times (RTX 3060).** Once: three experts and the full-data joint model about 15.6 GPU-hours (3.8
to 4.2 each; the joint model is a rival training), the diagnostic about 1.2. Per N: the correction about 5.9, rival A about
3.8, rival B about 2, sampling about 1.5: about 13. Stage one (three N) about 39; all five about 65. In all, stage one about
56 GPU-hours. Run kind: tests the data claim on a benchmark built like CLEVR, with the diagnostic written first.

**Order on Friday.** D31's read, J1 (CLEVR's diagnostic), D44d, then D31k and D44k's stage one as chosen; D44s after D44d
reads, since D44d says whether the correction's recipe needs re-tuning on Coloured MNIST first.

## 2026-12-09 12:56 UTC: D50, is the unseen Coloured MNIST gap the experts' marginal bias? (stages A, B, C)

The owner, typed in the supervisor session on 9 December: "Do them now." Written for launch as soon as it is committed; the
bars and predictions below are fixed before any picture. The learned correction is not part of D50.

**The owner's hypothesis.** On seen pairs D48's corrector removes the sampler error (the plain sum 0.805 to 0.988, the joint
model 0.988). The unseen gap that remains (0.637 against 0.987) is marginal bias in D44's experts: each digit expert was
trained on each digit in only its 5 seen colours. D48's own read points the same way: on unseen pairs the colour is right on
0.996 and every error is the digit, so the colour expert wins and the digit expert cannot draw its digit in a colour it never
saw. Debiasing the experts and keeping the corrector should raise unseen pairs.

**Networks and data.** D44's experts and data (`paper1-d44-train/{digit,colour,uncond}`, `paper1-d44-data`,
`seen-combinations.json`), D44's scorer (its check stands), D48's corrector (`paper1_sample.push_corrector`, noise from a
generator seeded 200,000 + seed).

### Stage A: how biased each expert is (sampling only)

**Run.** The digit expert alone, told digit d, 200 pictures for each of the 10 digits; the colour expert alone, told colour c,
200 for each of the 10 colours; D44's 32-step Heun, no corrector, fixed seeds. The colour of each digit-expert picture by
D44's pixel rule; the digit of each colour-expert picture by D44's grey digit classifier.

**Read.** For the digit expert, the share of its pictures of digit d whose colour is one of d's 5 seen colours, averaged over
the 10 digits; for the colour expert, the share of its pictures of colour c whose digit is one of c's 5 seen digits. A
digit expert that has no colour preference beyond its data's would give 0.5 under the full 10 × 10 world; one faithful to its
training data gives 1.0. **Bias present:** either share at least 0.80. The full 10 × 10 histograms are drawn beside it.

**Prediction.** Both shares above 0.95: a faithful expert reproduces its data, and its data has no unseen pair. A surprise
would be the digit expert below 0.80: then it already spreads its digits across colours, and the gap is not its bias.

**Cost.** 4,000 pictures from one network each at 63 evaluations: under 0.2 GPU-hours.

### Stage B: more corrector on the plain sum (this is J2)

**Arms, on D44's unseen pairs, D48's first 20 seeds of each of the 50 combinations (1,000 pictures), read by D44's scorer.**
The step size η is in D48's form, a fraction of σ².

| Arm | Steps K | Step size | Source |
|---|---|---|---|
| B0 | 20 | 0.05 σ² | D48's plain-k20 pictures at those seeds (no new run) |
| B1 | 20 | 0.15 σ² (LOGSI's default, translated) | new |
| B2 | 50 | 0.05 σ² | new |
| B3 | 50 | 0.15 σ² | new |

**Guard, before an arm counts:** colour right on at least 0.98 and pictures with no stroke at most 0.01 (D48's plain-k20:
0.996 and 0.001). A larger step can wipe pictures out, which the scorer alone would not show.

**Bar.** **B closes the gap:** an arm passing the guard reaches unseen both-right of at least 0.957 (the joint model's 0.987
minus 0.03). **B leaves a gap:** every arm passing the guard is below 0.957. The bootstrap interval over the 50 combinations
(97.5 percent) is printed beside each.

**Identity.** B0's numbers are recomputed from D48's saved pictures; a new run of B0's settings at 8 seeds reproduces them
byte for byte (the identity for the new step-size flag).

**Prediction.** Leaves a gap, at about 0.8: the best arm reaches 0.68 to 0.75, because more sampling cannot put mass where
the digit expert has none. A surprise would be an arm at 0.90 or above.

**Cost, from D48's measured times (RTX 3060; 20 steps cost 10.84 times D44's evaluations).** B1 about 1.2 GPU-hours, B2 and
B3 about 2.9 each: about 7 GPU-hours.

### Stage C: debiased experts (CoInD), sampled with the corrector

**Runs only if A shows bias and B leaves a gap.** The rule is fixed here; the supervisor checks both lines before launching.

**Code.** CoInD's public code (`github.com/sachit3022/compositional-generation`, MIT licence, about 5.7 MB as GitHub reports it,
last pushed 26 March 2025). Its one submodule (`subpopulation_methods/group_DRO`) is a baseline C does not use and is not
fetched. CoInD trains one network told the digit and the colour, each label hidden with probability 0.2 per picture
(`p_null_mask`), so the one network gives the digit model, the colour model and the unconditioned model. Its penalty
(`coind/score/trainer.py`, lines 104 to 110) is the squared difference between the joint noise guess plus the unconditioned
one and the two single-label guesses, weighted by λ (`lambda_coind`). Its Coloured MNIST setting is a diffusers DDPM
predicting noise (1,000 steps, linear schedule), its UNet of widths 56, 112, 168, 50,000 steps at batch 256
(`configs/diffusion/cmnist_dm.yaml`).

**Data.** D44's seen half exactly: D44's training images and labels, D44's colours and seen table, loaded by a small dataset
class added beside CoInD's (CoInD's own Coloured MNIST uses its own palette and splits, which are not used).

**Two trainings, the only difference λ.** **C0:** λ = 0 (the same code with no debiasing). **C1:** λ = 1, the value CoInD
uses for its Shapes3D setting; its config leaves Coloured MNIST's λ at 0. C0 is the control that makes C clean: any gain of C1
over C0 is the debiasing, not the code or the network.

**Sampling.** Each network as an EDM denoiser through EDM's VP wrapper (D(x; σ) = x − σ ε at the DDPM step whose noise level is
nearest σ), composed as the plain sum (digit model plus colour model minus unconditioned model, weight 1 each), with D48's
corrector settings and D44's 32-step Heun. **Check of the wrapper:** on 1,000 seen-pair pictures with no corrector, both
right within 0.03 of CoInD's own sampler at weight 1 on the same network; a larger difference stops C before the unseen read.

**Read.** D44's unseen pairs, 40 seeds per combination (2,000 pictures), and 1,000 seen-pair pictures, D44's scorer.

**Bar.** **Debiasing helps:** C1 leads C0 on unseen both-right by at least 0.05 with the bootstrap interval over the 50
combinations (95 percent) above 0, and C1's seen both-right is no more than 0.05 below C0's. **Debiasing closes the gap:** in
addition, C1 reaches 0.957. **Against:** C0 leads C1 by at least 0.05. **Null:** otherwise. Printed beside it, deciding
nothing: C1 against D48's plain-k20 (0.637, D44's networks) and the joint model (0.987), mixed comparisons since the networks
differ.

**Prediction.** Helps, at about 0.5: C0 reaches about 0.6 to 0.7 on unseen pairs, as D44's experts do, and C1 about 0.75 to
0.85. Closes at about 0.15. A surprise would be C1 no better than C0: then CoInD's penalty, applied to the seen half alone,
does not reach the unseen pairs.

**Cost (inferred; CoInD's UNet is smaller than EDM2-xs).** Two trainings of 50,000 steps at batch 256, about 3 to 5
GPU-hours each on an RTX 3060; sampling with the corrector about 3. About 9 to 13 GPU-hours. No joint-model rival is trained.

### Stage D (noted, not registered)

The owner's alternative to CoInD: each attribute's direction learned as an average over the other attribute's seen values, a
backdoor adjustment, then composed with the corrector. At the score level this targets the same quantity as CoInD's penalty
(the single-attribute direction made the same whatever the other attribute is) by averaging instead of a penalty. It fits
Paper 2's dials, where each dial is a direction, and is held for there.

**Order.** A and B together (sampling only, about 7 GPU-hours), then the C rule, then C. Run kind: diagnosis of the unseen
gap, the frame's second read (marginal bias against interaction).

**What A and B need built.** A: a subcommand that samples one expert alone with a given label (D44's sampler, no composition),
and its read. B: `paper1_d48.py sample` gains `--size` (the corrector step as a fraction of σ², default 0.05, D48's) and
`--per-combination 20` (the first 20 seeds of each combination); with `--k 20 --size 0.05 --per-combination 20` it must
reproduce D48's plain-k20 pictures at those seeds byte for byte.

## 2026-12-10 02:54 UTC: D51 (does SDXL's single-concept score carry "one subject filling the frame"?) and D52 (where the two concepts push, against the hybrid)

The owner's yes, typed in the supervisor session on 10 December: an SDXL counterpart of D50's stage A, for Friday, sampling
only, about 1 GPU-hour, inside the frame of [when composition needs a learned term](when-composition-needs-a-learned-term.md).
The question is the marginal-bias reading of the cat-dog hybrid: if SDXL's "a cat" means one cat filling the frame, the
product of "a cat" and "a dog" favours one animal that is both, a hybrid, whatever the interaction term does.

### D51: one subject filling the frame

**Runs.** SDXL base 1.0 with the settings the cat-dog cache records (`outputs/training_cache/heldout/a_cat__x__a_dog/seed_*/meta.json`:
1,024 × 1,024, 50 steps, classifier-free guidance 7.5, the same scheduler), the prompts "a cat" and "a dog" exactly as the
cache's pair strings, 100 pictures each from seeds 100,000 to 100,099 (outside 90,000 to 91,999 and outside the cache's
seeds 1 to 45). Optional, deciding nothing: "a cat, with other things in the scene" and "a dog, with other things in the
scene", 50 pictures each from seeds 100,000 to 100,049, as a preview of what D49's inclusive captions target.

**Reads, by the validated instance-count scorer** (`poe_repair/experiments/compose_scorer_validation/detection_scorer.py`:
GroundingDINO queried with "animal", distinct boxes after NMS, a box counted only if it spans at least 0.25 of the image's
longer side). Per picture: the animal count, and the largest box's area over the image's area. Reported both with the size
filter (the validated read) and without it, since the filter removes small second animals, which is exactly what this
question asks about. The detector cannot tell a cat from a dog, so the read is counts and size only.

**Bars, on the two main prompts pooled (200 pictures), with Wilson 95 percent intervals.**
- **A single-subject prior is present:** exactly one animal (filtered count) in at least 0.90 of pictures, and the largest
  box covering at least half the frame in at least 0.50 of pictures.
- **Absent:** exactly one animal in under 0.70 of pictures, or the largest box covering half the frame in under 0.20.
- **Partial:** otherwise.
Beside it, deciding nothing: the unfiltered count, the area histogram, and the inclusive prompts' shares. If the inclusive
prompts lower the exactly-one share by at least 0.20, the wording reaches the marginal, which is D49's premise.

**What it can and cannot show.** A present prior is the premise of the marginal-bias reading, not its proof: the hybrid could
still come from the interaction term. An absent prior removes that reading for cat and dog.

**Prediction.** Present, at about 0.8: exactly one animal in 0.95 or more of pictures, the largest box covering half the frame
in 0.55 to 0.75. A surprise would be more than 0.10 of pictures with two or more animals for a one-animal prompt.

**Cost.** 200 SDXL pictures at 1,024 with guidance (two network calls per step, 50 steps), about 20 seconds each on an RTX
3060 (inferred; no SDXL throughput for that card is recorded here): about 1.1 GPU-hours; detection about 0.1. The optional
inclusive prompts about 0.6 more.

### D52: where the two concepts push, against the hybrid (the residual reading's I1)

**Whether it fits D51's hour.** The cat-dog-only version does: 19 cached seeds read on the CPU. But 19 seeds of one pair cannot
test anything, so it decides nothing. The version that can test Bradley's disjoint-features prediction reads every cached
animal pair, and it is this design: about 110 animal pairs in the training cache with about 2 seeds each, plus the held-out
cat-dog's 19 (about 240 trajectories), with no new sampling.

**The quantities, per cached trajectory, at steps 0 to 10 of its 50.** From the four raw predictions the cache stores
(`eps_a_raw`, `eps_b_raw`, `eps_uncond`, fp16, upcast to fp32): the two pushes a = ε_a − ε_∅ and b = ε_b − ε_∅. Each push's
per-pixel energy map over the 128 × 128 latent (squared norm over channels, normalised to sum to 1), and their **overlap**
O = Σ_pixels min(E_a, E_b), from 0 (disjoint) to 1 (identical). Also the cosine of a and b, and the old residual norm (the
joint prompt's ε minus the plain sum's, as `cache.py` computes it) as the baseline that already failed.

**The outcome.** Each trajectory's own final picture, counted by the same scorer: two or more animals is a composition, one
is a hybrid. The cache's metadata records a difference between regenerated and curated pictures (for cat-dog seed 1, a mean
of 62 grey levels), so the picture must be the one this trajectory produced: the stored `poe.png` if the metadata marks it as
the regenerated picture, otherwise the final latent decoded with SDXL's VAE. Which one is used is printed per seed.

**Bars.** Overlap averaged over steps 0 to 10 as a predictor of the hybrid, read by the area under the ROC curve, with a
bootstrap that resamples pairs (so a pair's seeds stay together), 95 percent. **Supports Bradley's condition:** AUC at least
0.65 with the interval above 0.5, and above the residual norm's AUC by at least 0.05. **Null:** the interval includes 0.5.
**Inconclusive:** otherwise. The cosine is printed beside it, deciding nothing.

**Prediction.** Null at about 0.5: the overlap is probably high for every animal pair (two animals of similar shape push the
same central region early), so it does not separate the seeds that end as hybrids. Supports at about 0.3. A surprise would be
an AUC above 0.75.

**Cost.** Reading steps 0 to 10 of about 240 trajectories, about 9 GB on the CPU, under 1 hour; detection on about 240
pictures, about 0.1 GPU-hours. No sampling.

**Order on Friday.** D51 and D52 together, after the Paper 1 runs already ordered.

## 2026-12-10 03:08 UTC: D53, separating marginal bias from interaction (studies 1 to 4; 5 and 6 noted)

The owner's yes, typed in the supervisor session on 10 December. Studies from
[separating bias from interaction](separating-bias-from-interaction.md); runs once D50 stage C's networks (C0, C1) exist.
Studies 1 to 3 are forward passes only.

**One correction to the note's prediction.** CoInD's penalty (`coind/score/trainer.py`, lines 104 to 110) is the squared
size of the whole of δ on training cells, additive and non-additive parts alike. C1 should shrink both. So the bars compare
absolute sums of squares, C1 against C0, not only shares.

**Common to studies 1 to 3.** Pictures x: 200 real D44 training images of seen pairs, noised at 6 levels σ = 0.2, 0.5, 1,
2, 5, 10, the same noise for every network. A push is ε(x | label) − ε(x). Bootstrap over the 200 pictures, 95 percent.

### Study 1: grid analysis

At each x and σ, δ(x; a, b) = ε(x | a, b) − ε(x | a) − ε(x | b) + ε(x), summed over pixels as a vector per cell, over the
label grid; a two-way analysis of variance per pixel, pooled: additive (row plus column) and non-additive sums of squares.

- **Coloured MNIST, C0 and C1:** CoInD's one network gives all four terms. Read on the 50 seen cells (data behind the joint
  guess) and on all 100 (the network's implied grid), reported separately. Optional beside it, deciding nothing: D44's
  networks (experts plus its joint model).
- **CLEVR:** D31's joint model (trained on 8 of the 9 count pairs) against D44-era experts, red count × blue count (3 × 3),
  x drawn from touching scenes and from scenes where no red touches blue, 100 each.

**Bars.** Coloured MNIST: **C1 removes bias more than interaction** if C1's additive sum of squares is at most 0.5 of C0's
and its non-additive ratio (C1 over C0) exceeds the additive ratio by at least 0.2, at 4 or more of the 6 levels. **Null:**
the two ratios within 0.1 at 4 or more levels. **Inconclusive:** otherwise. CLEVR: **interaction sits at contact** if the
non-additive share for touching x exceeds that for apart x by at least 0.10 at the levels from 0.5 to 5, interval above 0.

**Limit, in the bar's words.** The additive part of a true interaction counts as bias, so the non-additive share is a lower
bound on interaction.

**Predictions.** C1 removes bias more than interaction at about 0.55 (additive ratio about 0.3, non-additive about 0.7).
CLEVR interaction sits at contact at about 0.7.

**Exact split (optional).** Balanced reference experts on Coloured MNIST: a digit expert and a colour expert trained on all
60,000 digits, each coloured uniformly over the ten colours (D44's recipe, 3.8 GPU-hours each). Their pushes subtracted from
D44's give each expert's bias B_a exactly; the remainder against D44s's full-data joint model (if D44s has run) is the
interaction. About 8 GPU-hours.

### Study 2: linear probe

For each expert, one number per σ. **Digit push:** multinomial logistic regression predicts the digit label d from the
push's colour content (its pixel-weighted mean projected on the ten colour RGBs: 10 numbers), five-fold over pictures; clean
is chance, 0.10. **Colour push:** predicts the colour c from the push's grey magnitude (784 pixels reduced to 50 principal
components); chance 0.10. **Bar:** debiased if C1's accuracy is at least 0.15 lower than C0's at 4 or more levels.
**Prediction:** C0 0.4 to 0.8 at middle levels; C1 at least 0.15 lower, at about 0.6.

### Study 3: subspace angles

Digit pushes and colour pushes over the 200 pictures and their labels; each set's top 9 principal directions (ten labels give
nine contrasts); the principal angles between the two subspaces, mean in degrees per σ. Pushes share stroke pixels even when
clean, so 90 degrees is not the clean value; only C1 against C0 is read. **Bar:** widens if C1's mean angle exceeds C0's by
at least 10 degrees at 4 or more levels. **Prediction:** widens, at about 0.5.

**Cost of studies 1 to 3.** Coloured MNIST: about 145,000 forward passes of CoInD's small UNet at 28 pixels, under 0.5
GPU-hours for both networks. CLEVR: about 15,000 passes at 64, about 0.3. No training.

### Study 4: a latent where each label owns its coordinates

**Built.** A VAE on D44's seen-half training images whose latent has two groups: 16 numbers for shape, 4 for colour. Each
group is trained to predict its own label (a linear head) and not the other's (a gradient-reversed head), plus
reconstruction. Experts trained in that latent with D44's recipe adapted to a 20-number input (a small network): a digit
expert, a colour expert, an unconditioned model. Composed in the latent (plain sum, D48's corrector), decoded, read on D44's
unseen pairs by D44's scorer.

**Gate, before the experts train.** Swap decoding: the shape code of a digit-d picture with the colour code of a colour-c
picture, decoded, on all 50 unseen pairs, 20 each. If both are right on under 0.80, the decoder cannot draw unseen pairs and
the study stops there, since composition in the latent cannot beat its decoder.

**Bar.** **Supports Bradley's condition:** the latent plain sum with the corrector beats the pixel plain sum with the
corrector (D48: 0.637) by at least 0.10 on unseen both-right, interval over the 50 combinations above 0. **Null:** within
0.05. Beside it, deciding nothing, free: the **oracle split**, a grey digit from D44s's grey-digit expert painted with colour
c's RGB, which composes unseen pairs exactly by construction and marks the ceiling.

**Prediction.** The gate passes at about 0.6 (the decoder has seen each colour and each digit, never together); if it
passes, supports at about 0.6.

**Cost, honestly.** VAE about 1 to 2 GPU-hours; three latent experts about 0.5 (20 numbers are cheap); sampling with the
corrector and decoding about 0.5: about 2 to 3 GPU-hours, all new training. The oracle needs D44s's grey-digit expert.

### Noted, not registered

**Study 5, counterfactual pairs** (recolour one digit; the difference is the colour effect with the digit held fixed): the
clean-dials paper's training signal, not a measurement here.

**Study 6, Du's unsupervised decomposition on SDXL "a cat" pictures:** needs the authors' code, a download the owner has not
approved. Pairs with D51: if a discovered component is "one subject, centred", D51's prior appears without being named.

**Order.** After D50 stage C. Studies 1 to 3 first (no training); study 4's gate next; the exact split if D44s runs.

## 2026-12-10 03:18 UTC: D53 study 4 amended before any of it runs (disentanglement scores, a leakage probe, independence, unsupervised arms)

The owner, through the supervisor on 10 December: build and launch study 4 now, ahead of D50 stage C, which it does not need.
Its registered bars stay: the swap gate at 0.80, and supports if the latent plain sum with D48's corrector beats the pixel
plain sum's 0.637 by at least 0.10 on D44's unseen pairs. Added now, before any part of it runs:

**Images for every score below.** D44's validation images of seen pairs, never trained on (10,000, or all there are if fewer).
Scores are on the encoder's mean code. The true factors are the digit and the colour.

1. **Disentanglement scores (Locatello et al. 2019).** DCI (disentanglement, completeness, informativeness; gradient-boosted
   trees per factor, as Locatello's code) and MIG (20-bin discretisation). Reported, deciding nothing on their own.
2. **Leakage probe the training never saw.** A fresh two-layer MLP (128 units), trained on the codes of the seen-half
   training images and tested on the validation images: colour from the 16-number shape code, digit from the 4-number colour
   code. Chance is 0.10. **Bar:** at most 0.20 on each, or the latent is **not separated**, whatever the swap gate says. A
   latent that is not separated still has its composition read reported, labelled so, and cannot support Bradley's condition.
3. **Independence between the two groups.** Mutual information between shape code and colour code by the kNN estimator of
   Kraskov et al. (k = 5, 5,000 images), beside 20 shuffled pairings (each image's shape code with another image's colour
   code); and the same with a discriminator between true and shuffled pairs (FactorVAE's total-correlation trick on two
   groups). **Independent:** the estimate inside the shuffled 95th percentile. Reported, deciding nothing.
4. **Qualitative pair.** PCA of the shape code coloured by colour label, and of the colour code coloured by digit, beside the
   probe numbers. t-SNE optional, deciding nothing.
5. **Unsupervised arms, deciding nothing** (Locatello: unsupervised disentanglement is not identifiable without labels). A
   β-VAE (β = 4) and a FactorVAE (γ = 10), the same 20-number latent and the same encoder and decoder, no labels. Each code
   dimension is assigned to digit or colour by its DCI importance; the two groups so formed go through scores 1 to 4 and the
   same swap gate. One seed each, so a single number per arm.
6. **The oracle without D44s.** D50 stage A's digit-expert pictures (200 per digit, told the digit), turned grey (the maximum
   over channels) and repainted with colour c's RGB on the stroke pixels, for each unseen pair. If stage A has not run, D44's
   validation pictures of seen pairs, greyed and repainted the same way, labelled a data ceiling rather than a model one. The
   read states which source.

**Predictions, added.** The supervised latent: leakage 0.12 to 0.18 on each (separated, at about 0.6), DCI disentanglement
above 0.8, MIG above 0.5, mutual information near the shuffled baseline. The unsupervised arms: leakage above 0.3 and the
swap gate failing, at about 0.7.

**Compute: the batch partition** (one RTX 3060 per node, outside the biggpu and bigbatch caps, approved on 29 November for
Paper 1's toy models; submit with `--export=ALL,FREE_MIN_MIB=9000`, exclude `mscluster171`). The three VAEs train as three
parallel jobs.

**Cost, inferred for 28-pixel models on an RTX 3060.** Supervised VAE about 1 GPU-hour; β-VAE about 1; FactorVAE about 1.3 (its
discriminator); scores 1 to 4 for three latents about 0.5 (mostly CPU, the trees); swap gates about 0.1; three latent experts on
20 numbers about 0.5; 5,000 latent samples with the corrector and decoding about 0.2: about 4.6 GPU-hours.

**Total time, build to read.** Building the VAE, the scores and the latent experts: about 4 to 6 hours of the supervisor's
work (inferred). Then the three VAEs in parallel, about 1.3 hours; scores and gates, about 0.7; experts and sampling, about
0.8; the read, about 0.3: about 3 hours of running. About 7 to 9 hours from the start of the build to the read.

## 2026-12-10 03:25 UTC: D53 studies 4 and 2 amended for the seen half's label correlation (before anything runs)

The study 4 builder stopped before building, with a sound finding computed from D44's `data.npz` (54,000 training and
6,000 validation images, seen pairs only). On the seen half each digit appears in only 5 colours, so the labels are
correlated: the best rule using only the other label gets colour from digit right 0.1975 of the time and digit from colour
0.2072. The registered 128-unit MLP on an ideal code (16 numbers carrying only the digit, 4 only the colour) scores 0.1892,
0.1982 and 0.1910 for colour from the shape code, and 0.1995, 0.2007 and 0.2018 for digit from the colour code, at probe
seeds 0, 1 and 2. So the 03:18 bar ("at most 0.20") fails a perfectly separated latent on 2 of 3 seeds, and chance there is
about 0.20, not 0.10. The labels' mutual information on the seen half is 0.69 nats, so the unconditional independence check
cannot reach its shuffled baseline either. And the gradient-reversed head reaches about 0.20 through the digit alone, so its
reversed gradient pushes the encoder to remove digit information from the shape code. Nothing has run; study 4 is amended:

1. **Leakage is measured beyond the code's own label.** For colour from the shape code: probe A takes (shape code, true
   digit), probe B the true digit alone; the **gain** is A's accuracy minus B's, mean over probe seeds 0, 1, 2. The same for
   digit from the colour code, with the true colour. **Bar:** gain at most 0.03 on each, or the latent is **not separated**.
   The ideal code is run through the same probes first as the reference; its gain must be at most 0.01, or the probe is
   fixed before any VAE is read.
2. **The gradient-reversed head takes the code's own true label as an extra input** (the digit for the shape code's colour
   head, the colour for the colour code's digit head), with the reversed gradient reaching the code only. It then removes
   only what the code carries beyond its own label.
3. **Independence is tested given the labels.** Mutual information between shape code and colour code (Kraskov, k = 5)
   against 20 shufflings of the colour codes **within each (digit, colour) cell**, which keeps the labels' own dependence.
   **Independent given the labels:** the estimate inside the within-cell shuffles' 95th percentile. Reported, deciding nothing.
4. **DCI and MIG assume independent factors**, which the seen half's labels are not, so an ideal code scores below 1. The
   ideal code's DCI and MIG are reported beside each VAE's as the reference.
5. **Predictions against the floor.** The supervised latent: gain 0.00 to 0.02 on each (separated, at about 0.6), mutual
   information inside the within-cell baseline, DCI within 0.1 of the ideal code's. The unsupervised arms: gain above 0.10
   and the swap gate failing, at about 0.7.
6. **What a probe failure does.** The 03:18 amendment governs: if the swap gate passes, the latent experts train and the
   composition is read whatever the probe says, and a latent whose gain bar fails is reported as **not separated** and
   cannot support Bradley's condition. A swap gate below 0.80 stops the study, as registered.

**Study 2 checked: it has no such floor, and its bar stands, made explicit.** Study 2 does not predict a picture's own
labels. At every picture x it computes the push for **every** digit label d (all 10) and every colour label c (all 10), and
the probe predicts the label used for the push. That label is set by the design and independent of x's own digit and
colour, so chance is exactly 0.10, and the five-fold split over pictures stops the probe from learning x. Added: a
permutation check (the same probe with the push labels shuffled within each picture) must score within 0.02 of 0.10, or
study 2's probe is fixed before it is read.

## 2026-12-10 03:49 UTC: D53 rulings after study 4 and study 1's CLEVR read, a contact read, and study 4b

Read before this entry: `paper1-d53v/d53v-read.md` (study 4) and `paper1-d53g/clevr-read.md` (study 1, CLEVR). Written
before job 105022 (C0 and C1) is read.

**Ruling on the constant (study 1, all parts).** Confirmed as the builder did it. The share is the non-additive sum of
squares over row plus column plus non-additive; the part common to every cell is set aside, as the registered text's
"additive (row plus column)" already implies. For C1 against C0, "additive sum of squares" means row plus column. The
constant mixes bias and interaction (anything present in every cell lands there), so its sum of squares and its C1-over-C0
ratio are reported beside, deciding nothing.

**A limit of study 1, stated in its own words.** The label grid sees only interaction that changes with the label
combination. CLEVR's contact interaction is present at every (red count, blue count) cell, so it lands in the constant
(77 to 99 percent of the sum of squares in the read), not in the non-additive part. Study 1 therefore cannot see contact,
and its CLEVR "not shown" says nothing about where the interaction sits or about Bradley's condition. A label grid cannot
test contact, because neither the experts nor the joint model have a contact label.

### Study 1c: where the constant sits in the picture (CLEVR, a re-read of saved parts)

Written after study 1's CLEVR read and before this read. **Read:** for each touching picture, the constant's per-pixel
energy (squared norm over channels) averaged within 3 pixels of the contact points (red within 1 pixel of blue), over its
average across the picture; for each apart picture, the same ratio within 3 pixels of the segment joining the nearest red
and blue pixels. **Bar:** contact holds the interaction if touching's ratio is at least twice apart's at noise levels 0.5,
1, 2 and 5, with the bootstrap interval over pictures of the ratio of ratios above 1. **Null:** the interval includes 1 at
3 or more of those levels. Reported beside it: the touching pictures in and out of D31's training pack (54 and 46).
**Prediction:** holds at about 0.7, as D35 found the correction's energy 8 to 14 times its even share near contact.
**Cost:** a CPU re-read, minutes, if the per-pixel constant was saved; otherwise the forward passes again, about 0.3
GPU-hours.

### Study 4's result, read against the frame

The latent is not separated (gains 0.075 and 0.080 against 0.03; given the labels, the KSG estimate 0.476 sits above the
within-cell 95th percentile of 0.428), so by the 03:25 rule it cannot support Bradley's condition. Its composition is
0.4116 against the pixel sum's 0.637 (difference −0.225, interval −0.295 to −0.153), below the registered null band; the
bars have no "against" line, so it is reported as the latent composing worse. The builder's reading fits the frame and
is the likely cause: each latent expert models all 20 numbers, so the digit expert keeps its digit's 5 seen colours on the
colour numbers, and the marginal bias moved into the latent with it. Bradley's condition needs each expert to depend on
its own block only, which study 4 did not build.

### Study 4b: block-restricted latent experts (awaiting the owner's yes)

**Built.** On study 4's VAE, unchanged: a digit expert modelling only the 16 shape numbers, told the digit; a colour expert
modelling only the 4 colour numbers, told the colour. A request (d, c) samples each block from its own expert and decodes
the joined code. This is Bradley's condition taken literally: the product of experts on disjoint blocks is exact, so no
corrector is needed (it would change nothing between independent blocks). **Read:** D44's 5,000 unseen requests and
1,000 seen, D44's scorer, beside study 4's swap gate (0.855, the same decoder fed encoded codes) as the expected ceiling.
**Bar:** as study 4's: at least 0.10 above the pixel sum's 0.637 with the interval over the 50 combinations above 0. The
latent is still not separated, so under the 03:25 rule a pass is reported as "composes in a leaky latent" and cannot
support Bradley's condition; it shows the mechanism, not the condition. **Prediction:** 0.75 to 0.85 on unseen pairs,
above the pixel sum at about 0.7. **Cost:** two experts on 16 and 4 numbers and the sampling, under 0.5 GPU-hours on
`batch`.

**What would let 4b test the condition itself (offered).** A VAE that reaches the gain bar: the adversary trained 5 steps
per encoder step, two layers of 256, given its own label as now. About 1 GPU-hour, then studies 4 and 4b re-run on it.

## 2026-12-10 03:53 UTC: study 1c amended before its read (object pixels only, like against like)

The study 1c builder's three-scene CPU test (before job 105046's verdict was opened by anyone) showed the constant sits on
object pixels, and the registered apart band's two ends overlap the red and blue objects, so both ratios come out large
(about 15 to 20 at σ 0.5 to 2) against a mostly empty background. As registered, the read measures "near the objects" more
than "at contact", and the apart band also includes background between the objects, which lowers apart's ratio and biases
the comparison toward "holds". Amended, using the saved per-picture maps (a CPU re-read):

- **Bands are object pixels only, at the edges that face the other colour.** Touching: red or blue pixels within 3 pixels
  of a contact point (a red pixel within 1 pixel of a blue one). Apart: red or blue pixels within 3 pixels of the two
  closest points (the red pixel nearest any blue pixel and the blue pixel nearest any red pixel). The only difference
  between the two bands is whether the facing edges touch.
- **Each ratio is normalised by the mean energy over that picture's object pixels** (red or blue), not the whole picture.
- **Bar:** contact holds the interaction if touching's ratio is at least **1.5** times apart's at noise levels 0.5, 1, 2
  and 5, with the bootstrap interval over pictures of the ratio of ratios above 1 at each. **Null:** the interval
  includes 1 at 3 or more of those levels. The threshold is lowered from 2 because the registered 2 was set against a
  whole-picture baseline; against facing edges, which the correction also favours (D35b: seams about twice other object
  edges), 1.5 is the size of effect worth reporting.
- The registered whole-picture version is printed beside it, deciding nothing.
- **Prediction:** holds at about 0.55.

## 2026-12-10 04:26 UTC: D53 study 4c, a leakage dose (does independence itself matter?)

The owner's yes, typed in the supervisor session on 10 December. Study 4b's read (`paper1-d53v2/d53v2-read.md`): block experts
0.861 (study 4's latent) and 0.863 (the stronger adversary's), at the swap gate's 0.855; experts on all 20 numbers 0.412 and
0.471; neither latent separated (gains 0.075/0.080 and 0.086/0.104). Leakage never varied, so this varies it on purpose.

**Question.** Does composition in the latent depend on how much each code group leaks the other label, for each expert design?

**Two things the curves can confuse, stated first.** Leakage is code-level: the shape code predicting colour beyond the
digit. Marginal bias is data-level: digit d's pictures come in only 5 colours, so an expert told d that models the colour
numbers learns those 5 colours whatever the codes leak. Erasing leakage cannot remove that bias from experts on all 20
numbers; only block restriction does. The prediction below follows from this.

**The latent.** Study 4's split VAE, encoder and decoder frozen (no VAE training). Codes of D44's seen-half training images.

**Doses, five, each a transform of the codes applied before the experts train.**
- **Erased:** conditional mean erasure, the mean form of LEACE that keeps every dimension (the 4-number colour code cannot
  lose a subspace without losing colour): shape code z_s ← z_s − μ_s(d, c) + μ_s(d), colour code z_c ← z_c − μ_c(d, c) + μ_c(c),
  with μ the training codes' cell and label means. It removes what the code's mean says about the other label beyond its own.
- **As is:** the codes unchanged (gains 0.075 and 0.080).
- **Added, three doses:** z_c ← z_c + α · s_c · v(d) and z_s ← z_s + α · s_s · u(c), with v(d) and u(c) fixed seeded unit
  vectors per digit and per colour, s the code group's standard deviation, and α set on validation codes, before any expert
  trains, so that the measured gain (03:25's definition, mean of the two directions) is about 0.15, 0.25 and 0.40. The
  chosen α are written into the run's record first.
- **Every dose's x-axis is its measured gain**, by 03:25's probe, not the intended one.

**The decoder at each dose.** The decoder is frozen, and an erased or shifted code is not what it was trained on. So **each
dose has its own swap gate** (03:18's, on that dose's codes): the shape block of a digit-d picture with the colour block of
a colour-c picture, dosed, decoded, both right on the 50 unseen pairs. A dose whose gate is at least 0.80 is read with the
frozen decoder. A dose below 0.80 gets a decoder fine-tuned on that dose's codes (seen-half images, 5 epochs) and its gate
re-measured, and is labelled so; if it is still below 0.80 it is reported and left off the curves. Each dose's gate is the
ceiling its compositions are read against.

**At each dose, both designs, on that dose's codes.** **Full:** digit, colour and unconditioned experts on all 20 numbers
(study 4's recipe), plain sum with D48's corrector at K 20. **Block:** a digit expert on the 16 shape numbers and a colour
expert on the 4 colour numbers (study 4b's recipe), each block sampled from its own expert. D44's 5,000 unseen requests,
D44's scorer; seen pairs, 1,000, beside.

**Readings, by the slope of unseen both-right against measured gain** (a least-squares line through the five doses,
bootstrap over the 50 combinations, 95 percent):
- **Independence alone fixes composition:** the full design at the erased dose within 0.05 of the block design at the same
  dose, and the full design's slope at or below −1.0 (both-right falls at least 0.1 for each 0.1 of gain), interval below 0.
- **Restriction is the lever:** the block design's slope interval includes 0, with the slope between −0.3 and 0.3, and the
  full design at least 0.15 below the block design at every dose.
- **Independence matters on top of restriction:** the block design's slope at or below −0.3, interval below 0.
- Otherwise reported as found. More than one can hold: the first and third together would mean independence matters for
  both.

**Predictions.** Restriction is the lever, at about 0.6: the block design stays near its gate at each dose, and the full design
stays between 0.4 and 0.5 even when erased, because its bias is marginal, not leakage. Independence matters on top of
restriction, at about 0.35: at the largest dose the block design loses about 0.1, since a colour block carrying a digit
offset steers the decoder. Independence alone fixes composition, at about 0.1. Erasure brings the gain under 0.03, at about
0.6 (mean erasure leaves nonlinear leakage).

**Cost, on `batch`.** Calibrating α and the probes about 0.2 GPU-hours; experts at five doses (five small networks on at
most 20 numbers each) about 0.8; 10 compositions of 5,000 with decoding about 0.4; fine-tuned decoders, if any dose needs one,
about 0.1 each: about 1.5 GPU-hours.

## 2026-12-10 07:10 UTC: D54, identity plus effect: does a learned combiner compose held-out identity-effect pairs from a few joint examples?

The owner's request, typed in the supervisor session on 10 December: "design all the experiments". Nothing launches from
this entry. D54 is built like D44s (experts that never see the other concept, N joint examples, rivals at the same N),
with three differences: the colour expert learns from generated colour splats instead of EMNIST letters, so nothing is
downloaded; the held-out pairs are named and never enter any training; and the arms add the learned combiners from
[the identity-plus-effect literature check](identity-plus-effect-literature.md). D44s stays registered as written.

**Question.** With an identity expert that has only seen grey digits and an effect expert that has only seen colour splats,
does a combiner trained on N coloured digits draw 20 held-out (digit, colour) pairs with both right, how does it compare
with a merger that never sees a joint picture (LoRA.rar, arXiv 2412.05148) and with joint models trained on the same N, and
at what N does it reach a joint model trained on all the data?

**Why this benchmark has an interaction.** In D44 both experts trained on coloured digits, so the colour expert already put
colour on strokes. Here neither expert has seen a coloured digit. The joint picture puts the colour exactly on the digit's
strokes and nowhere else, which neither expert carries alone: the frame's interaction (error 2 in
[when composition needs a learned term](when-composition-needs-a-learned-term.md)) by construction. Marginal bias (error 3)
is kept out, since neither expert's data contains the other concept to be skewed by.

### What is reused

- D44's palette (`paper1_d44.PALETTE`, palette order red, green, blue, yellow, magenta, cyan, orange, rose, violet, grey),
  its colouring rule (MNIST pixels above 0.5 take the colour's RGB, the rest black), padding to 32 × 32 with every read on
  the 28 × 28 centre, the EDM2-xs recipe (batch 256, 2,000,896 images, seed 20261124, the final 0.100 EMA snapshot) and
  the 32-step Heun sampler from each seed's own starting noise.
- D44's scorer (`paper1-d44-data/scorer`: the digit classifier on grey MNIST strokes and the stroke-colour rule), with one
  change below.
- D48's corrector settings: 20 Langevin steps after each Heun step that lands above σ 0, step 0.05 σ², noise from a CPU
  generator seeded 200,000 + seed.
- Our correction as D44 trains it (`paper1_d44.build_delta` and `d44_loss`: D5's recipe without the centre head, width 192,
  batch 64, Adam 2e-4 with betas (0.9, 0.99), seed 0, up to 16,000 updates, validation every 250, lowest validation loss
  kept, patience 8,000; applied twice per sampler step).
- D5b's copying measure and D44's FID pipeline (5,000 generated against 5,000 real, the floor beside).

### What is added

**The held-out pairs, 20 of 100, fixed now.** Digit d is held out in colours d + 1 and d + 6 (palette indices mod 10). Each
digit is held out in 2 colours and seen in 8; each colour is held out on 2 digits and seen on 8, so every digit and every
colour stays in the joint data.

| Digit | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| Held out in | green, orange | blue, rose | yellow, violet | magenta, grey | cyan, red | orange, green | rose, blue | violet, yellow | grey, magenta | red, cyan |

Cyan 4 is among them, and so are four pairs in yellow and magenta, the two colours the split VAE draws worst on unseen pairs
(`paper1-d53diag/diag.md`). The table is written to `paper1-d54-heldout.json` beside the script before anything trains. No
held-out pair enters any training set, validation set or merger batch, and the data step exits if one does.

**The identity expert.** EDM2-xs told the digit, trained on all 60,000 MNIST training digits in white: D44's colouring rule
with (255, 255, 255) as the colour. White is outside the palette, so an uncoloured stroke is distinguishable from the
palette's grey (128, 128, 128).

**The effect expert, and the splat generator.** EDM2-xs told the colour, trained on 60,000 splat canvases, 6,000 per colour
(canvas i takes colour i mod 10). The generator is `paper1_d54.py splats`, on CPU, numpy `default_rng(5401)`, no download.
Each canvas is 28 × 28 black with 1, 2 or 3 marks (uniform); each mark is a blob or a brush stroke with probability 0.5 each.
- **Blob:** a filled ellipse, centre uniform in [4, 23] on each axis, semi-axes uniform in [1.5, 5] pixels, rotation uniform
  in [0, π).
- **Brush stroke:** a quadratic Bézier curve from a start point uniform in [3, 24] on each axis, chord length uniform in
  [5, 12] pixels at a uniform angle, the control point offset perpendicular to the chord by a uniform [−4, 4] pixels, drawn
  as a round brush of radius uniform in [0.8, 1.6] pixels at 32 points along the curve. A 12-pixel chord is about half a
  digit's height.
- Every covered pixel takes the colour's RGB exactly; the rest stay black, as D44 colours a stroke.
- **Never digit-shaped, by a fixed filter:** a canvas is redrawn (from the same generator) if it covers fewer than 8 pixels,
  or if its covered mask has intersection over union of 0.5 or more with any of 10,000 MNIST training masks (pixels above
  0.5; the first 10,000 in `default_rng(5402)` order). Reported beside, deciding nothing: the share of splats the grey digit
  classifier calls some digit at softmax 0.99 or more (it has no "not a digit" answer, so this is a weak check), and a sheet
  of 100 splats.

**The reference: the empty canvas, exact, with no network.** The two experts' data are the two one-concept cells (digit and
no colour; colour and no digit), so the matching fourth cell is "neither": a black canvas. This is CLEVR's structure (red
only, blue only, empty), where the four-cell form of the identity is exact:
δ = σ² ∇ log [p(both) p(neither) / (p(digit only) p(colour only))]. The black canvas is a single picture, so its denoiser is
known exactly: D_empty(x, σ) is the black picture (−1 on the −1 to 1 scale) at every x and σ. The plain sum is
D_digit + D_colour − D_empty. An unconditioned model trained on the union of grey digits and splats was the alternative; it is
not chosen, because its density is a mixture of the two one-concept cells rather than the "neither" cell, so the identity
would carry the mixture weights inside r_σ, and it would add a training (3.8 GPU-hours) with its own fitting error. In the
correction's twelve input channels, the D_empty channel is that constant picture.

**Joint data.** N coloured digits from MNIST's training split, each coloured with one of its digit's 8 seen colours,
N = 50, 500 and 5,000, nested (the 50 inside the 500 inside the 5,000). Every digit appears N/10 times and every colour
N/10 times, by a seeded balanced assignment over the 80 seen pairs (`default_rng(5403)`); at N = 50 at most one picture per
pair, so 50 of the 80 seen pairs have an example; at 5,000 each seen pair has 62 or 63. The lists are written to
`paper1-d54-joint.json` before anything trains, with the check that the counts are exact and no held-out pair appears.

**One shared validation set for choosing checkpoints.** 1,000 coloured digits of seen pairs (100 per digit, colours
balanced), from MNIST training digits outside every N list, never trained on; every arm that keeps its lowest-validation
checkpoint (1, 2, 4 and 5) chooses on it. The limit, stated: checkpoint choice sees 1,000 joint pictures, more than N at 50
and 500. Every arm chooses on the same set, so no arm gains over another, and each arm's final checkpoint is read beside on
1,000 held-out pictures so the reader sees how much the choice did.

**The scorer, one change.** D44's colour rule maps a stroke's mean RGB to the nearest palette colour, and white (255, 255,
255) lands nearest grey (220 away, against 255 for yellow, magenta and cyan), so an uncoloured stroke would read as grey and
score right on the held-out pairs 3 grey and 8 grey. White is added as an eleventh answer meaning "no colour", never right.
**Scorer check before any generated picture is read:** on the 10,000 MNIST test digits each coloured with one of its digit's
2 held-out colours (`default_rng(5404)`), both right on at least 0.97; and 1,000 white identity training digits read as
white on at least 0.99. These 10,000 test pictures are also the real reference for FID (halves of 5,000, `default_rng(5405)`).

**Seeds.** Picture i of pair (d, c) is seed 540,000 + 1,000 (10 d + c) + i: i from 0 to 249 for the 20 held-out pairs (5,000
pictures) and 0 to 19 for the 80 seen pairs (1,600). The range is 540,000 to 639,249, outside the sealed 90,000 to 91,999.

### Step 1, the diagnostic, written before any combiner trains

The plain sum with D48's corrector on the first 20 seeds of each held-out pair (400 pictures), read by the scorer above, after
the two experts train and before any correction, merger or rival trains. Its reading goes into this file as a dated entry, in
the form of the 12:24 UTC entry of 9 December: "reaches" within 0.03 of the level, "well below" more than 0.10 under it. The
level is the full-data joint model's held-out both-right if arm 5 has run, and the real held-out test digits' both-right from
the scorer check until then.

**Prediction for the diagnostic.** Well below, at about 0.9: held-out both-right 0.00 to 0.10. In the denoised-picture form,
D_digit + D_colour − D_empty adds a white digit and a coloured mark on black, so a stroke pixel under no mark stays white, a
mark pixel off the stroke takes the colour, and the picture is white strokes beside or across a coloured blob. The scorer
then reads white (no colour) or a mask that is no digit. The corrector samples that product more faithfully and the product
holds no coloured digit, so the corrector should not lift it. A surprise is 0.3 or more. The implied prediction for the
combiners: joint examples are needed here, and every arm that sees them should beat the plain sum.

### The arms

1. **Our correction, labels as input.** D44's network and recipe as listed above, on the frozen identity and effect experts
   and the empty canvas, told the 20 label numbers (digit one-hot, colour one-hot) through its conditioning layer, trained on
   the N joint pictures. 9,940,291 trained weights (computed for this entry from `paper1_interaction.InteractionNet(192)` with
   D44's 20-number conditioning layer, as `paper1_d44.build_delta` builds it). One run per N.
2. **A hypernetwork correction at equal parameter count.** The labels enter as the weights of a small nudge network instead
   of as an input.
   - **Nudge network:** the same twelve input channels and noise features as arm 1, no label input; a 3 × 3 convolution to 32
     channels, two residual blocks at 32 × 32, a 2 × 2 average pool, two residual blocks at 16 × 16, a nearest upsample joined
     with the earlier map, one residual block, and a 3 × 3 convolution to 3 channels; output times c_out(σ), as arm 1. The
     noise level enters every block by a scale and shift from a shared two-layer network on the 32 noise features.
   - **Generated:** every convolution's weights and biases in the nudge network, G numbers. The noise network and the
     norms' scale and shift are shared, not generated.
   - **Hypernetwork:** a digit embedding (10 × 128) and a colour embedding (10 × 128), joined to 256 numbers, two layers of
     width H with SiLU, and a linear layer to G. H is set so the whole trained count (embeddings, hypernetwork, shared
     parts) is within 1 percent of arm 1's 9,940,291; the builder writes G, H, the count and the nudge network's measured
     receptive field (as `paper1_interaction` measures its own) into the run record before training.
   - The rows of the last layer that generate the nudge network's final convolution start at zero, so the untrained arm is
     the plain sum exactly.
   - Training and sampling exactly as arm 1 (loss, batch, optimiser, updates, validation, two applications).
3. **A scaled-down LoRA.rar, with no joint picture.**
   - **Base:** EDM2-xs told nothing, trained on the 60,000 white digits and the 60,000 splats together.
   - **LoRAs:** rank 8 on every convolution and linear layer of the base; for EDM2's magnitude-preserving layers the LoRA adds
     B A to the normalised weight. Ten identity LoRAs (digit d's white training digits) and ten effect LoRAs (colour c's
     splats), 2,000 updates each at batch 64, Adam 1e-4, seed 0. **Gate before merging:** each LoRA alone, 100 pictures, reads
     as its digit (the grey classifier) or its colour (the colour rule) on at least 0.90; a LoRA below that is trained once
     more at 4,000 updates and reported.
   - **Merger:** LoRA.rar's hypernetwork, which reads a pair of LoRAs and predicts the coefficients that merge them (the
     literature check). Its exact input layout, the coefficient shape and the weight of its penalty are read from the paper's
     arXiv HTML by the builder and written into the run record before the merger trains; where the paper leaves one open,
     ZipLoRA's (arXiv 2311.13600) column-wise coefficients are used.
   - **Loss, LoRA.rar's only:** for a pair (d, c), the merged model's denoised picture on noised white digits of d matches the
     digit LoRA's, and on noised splats of c matches the colour LoRA's (squared error, EDM2's weighting), plus the penalty on
     the overlap of the two coefficient sets. No joint picture is ever used.
   - Trained on the 80 seen (digit LoRA, colour LoRA) pairs, 8 pairs and 8 pictures per side per update, 4,000 updates,
     Adam 1e-4, seed 0, the lowest keep-loss on held-out pictures of the same LoRAs' training sets kept. A difference from
     LoRA.rar's own test, stated: LoRA.rar holds out whole subjects and styles, here the held-out pairs are new pairings of
     LoRAs the merger has seen in other pairs.
   - Sampling: the merged model alone, one network call per evaluation. Arm 3 does not depend on N; it is read once and
     compared at every N.
4. **The same merger plus our joint-example loss.** Arm 3 exactly (same LoRAs, initialisation, seed, keep-loss batches from
   the same generator, updates), plus at every update the EDM2 denoising loss of the merged model for (d, c) on N's joint
   pictures of (d, c): 8 pairs drawn from the pairs present in N and 8 pictures each (with replacement), from a second
   generator so the keep-loss batches match arm 3's, weight 1 against the keep-loss. Only the joint term differs from arm 3.
   One run per N.
5. **Rivals (needs the owner's typed yes; rival trainings always do).**
   - **Rival A:** a joint model from scratch on N: EDM2-xs told digit and colour through two embeddings added together
     (D44's joint model), 2,000,896 images, the lowest-validation quarter snapshot.
   - **Rival B:** the identity expert's network with a colour embedding added at zero, fine-tuned on N for 1,000,448 images,
     the lowest-validation quarter snapshot (D44s's rival B).
   - **The full-data level:** D44's joint recipe on the 59,000 MNIST training digits outside the validation set, each
     coloured uniformly with one of its digit's 8 seen colours. Its held-out both-right is the level; the target is the level
     minus 0.03.
6. **Optional, cheap, deciding nothing: the label-only latent version.** Study 4's split VAE recipe (16 shape numbers,
   4 colour numbers, own-label heads and gradient-reversed heads) trained on the white digits (colour label "white"), the
   splats (digit label "none") and the 5,000 joint pictures. For each held-out pair, the mean shape code over digit d's white
   digits joined to the mean colour code over colour c's splats, decoded once; and the variety read, 100 per pair from random
   training codes of each block. N = 5,000 only. On D44's split the mean codes gave 50 of 50 (`paper1-d53diag/diag.md`); here
   the decoder has met a coloured digit only through the 5,000.

### Reads

At each N, for every arm: 5,000 held-out pictures (250 per pair) and 1,600 seen pictures (20 per pair), D44's 32-step Heun,
single try, no corrector, read by the scorer above. Arm 1 is also read at one application on the 5,000, beside. The plain sum
is read at K 0 (6,600 pictures) and with D48's corrector at K 20 (the 5,000 held-out); the K 20 row is the plain sum in the
bars, as the stronger of the two. FID on the held-out 5,000 against real half A, floor beside. Copying share by D5b's measure
against the N joint pictures (its 300 real held-out pictures are the first 300 of the shared validation set). A sheet per arm
and N: the 20 held-out pairs by 5 seeds.

### Identity checks, before any read

- The splat generator run twice gives the same 60,000 canvases (digest in the run record).
- Arm 1 with its output set to zero reproduces the plain sum's pictures byte for byte at 8 seeds (the first seed of the first
  8 held-out pairs); arm 2 untrained does the same.
- Arm 3 with every merge coefficient at zero reproduces the base model's pictures at 8 seeds; with the digit LoRA's
  coefficients at 1 and the colour LoRA's at 0, the digit LoRA model's pictures.
- Arm 4 with the joint term's weight at 0 reproduces arm 3's merger weights after 3 updates.
- Rival B at update 0 gives the identity expert's output for every colour label.
- The scorer check above.

### Bars

On held-out both-right, each a difference on the same seeds with a bootstrap over the 20 held-out pairs, 95 percent, read
separately at N = 50, 500 and 5,000. Twenty pairs give wide intervals; the bars keep D44's lead of 0.05 and accept that.

1. **Ours against the plain sum** (with the corrector at K 20). **Supports:** ahead by at least 0.05 with the interval above
   0. **Against:** behind by at least 0.05. **Null:** otherwise.
2. **Ours against arm 3** (no joint picture). **Supports joint examples:** ahead by at least 0.05 with the interval above 0.
   **Against:** arm 3 ahead by at least 0.05. **Null:** otherwise.
3. **Ours against the rivals at the same N** (when arm 5 has run): the better of rivals A and B at that N, by held-out
   both-right. **Supports:** ahead by at least 0.05 with the interval above 0, and held-out FID no more than 10 percent above
   that rival's. **Against:** the rival ahead by at least 0.05. **Null:** otherwise.
4. **N at target** (when arm 5 has run). A system's N at target is the smallest grid N with held-out both-right at or above
   the target. **Supports the data claim:** ours reaches the target at least one grid step below the better rival (a system
   that never reaches it counts as beyond 5,000), and there leads it by at least 0.05 with the interval above 0. **Against:**
   a rival reaches the target at the same or a smaller N. **Null:** otherwise, including neither reaching it.
5. **Arm 2 against arm 1.** A mixed comparison: the weight count is equal, but the labels enter differently and the network
   shapes differ (32 channels with generated weights against 192 with labels as a scale and shift), and it is labelled so.
   **Hypernetwork ahead:** at least 0.05 with the interval above 0. **Correction ahead:** arm 1 ahead by at least 0.05.
   **Null:** otherwise.
6. **Arm 4 against arm 3.** Clean: only the joint term differs. **Joint supervision helps:** ahead by at least 0.05 with the
   interval above 0. **Hurts:** behind by at least 0.05. **Null:** otherwise.

**Copying rule (D14 and D30's):** a system with copying share above 0.10 at an N cannot carry a claim at that N. **Beside,
deciding nothing:** digit right and colour right separately; the share read as white (strokes left uncoloured); the seen read
split by whether the pair has an example in N; arm 4 against arm 1 (mixed); arm 1 at one application; each arm's final
checkpoint on 1,000 held-out pictures; arm 6.

### Predictions

- **Arm 1 (ours):** held-out both-right 0.30 to 0.60 at N = 50, 0.70 to 0.90 at 500, 0.85 to 0.97 at 5,000. Bar 1 supports
  at every N at about 0.85. The operation it has to learn, "colour this stroke with the colour the effect expert shows", does
  not depend on the digit, so held-out pairs should follow seen ones.
- **Arm 3 (LoRA.rar):** 0.05 to 0.25, at about 0.7. Its loss asks the merged model to keep each LoRA's own output, white
  digits and coloured marks, so the pictures should be white strokes with colour smudges along them, or a digit fused with a
  blob. Bar 2 supports at N = 500 and 5,000 at about 0.85, at N = 50 at about 0.6. A surprise is arm 3 above 0.5: merging
  alone would then colour strokes.
- **Arm 4:** learns "colour this stroke" from the joint term. Bar 6 supports at N = 500 and 5,000 at about 0.8, at N = 50 at
  about 0.5.
- **Arm 2 against arm 1:** null at about 0.5; hypernetwork ahead at about 0.35; correction ahead at about 0.15. The reason it
  may reach held-out pairs better: a held-out pair's nudge network is built only from its two embeddings, each trained on
  8 seen pairs, with no path through which the picture's own content can stand in for a label the network has not seen in
  that combination.
- **Arm 5:** rival A copies at N = 50 (copying share above 0.10) at about 0.6, and is 0.4 to 0.7 at 500 and 0.90 or more at
  5,000. Rival B is 0.30 to 0.60 at 50, 0.80 to 0.95 at 500 and 0.95 or more at 5,000. The full-data level is 0.97 to 0.99
  (D44's joint model reached 0.987 on its unseen half with 5 colours per digit, `paper1-d44-read/d44-read.md`; here each digit
  has 8). Bar 3 supports at N = 50 at about 0.5, since our correction reads the colour's RGB from the effect expert's guess
  while rival B must learn it from 5 pictures per colour; null at 500 and 5,000 at about 0.6. Bar 4 supports at about 0.3; the
  likeliest outcome is that no system reaches the target below 5,000 and the bar reads null.
- **Arm 6:** mean codes right on at least 18 of the 20 held-out pairs at about 0.6.

### A second split, deciding nothing: GZS-Net Fonts

GZS-Net's Fonts dataset (arXiv 2009.06586; letters as identity, font colour, size and background as effects) is not on the
cluster, so it needs a download from the authors' release and the owner's approval first. Its size and image resolution are
unknown here (not read from any file). It cannot be rendered locally instead: the cluster holds three font families
(DejaVu Sans, Sans Mono and Serif, by `fc-list`). It is not cheap either: letters by font colour would need its own two
experts (about 7.6 GPU-hours at 32 pixels, more at the dataset's own size) and its own scorer. Held until D54's Coloured MNIST
read, and written as its own design if wanted.

### Cost, in GPU-hours on a `batch` RTX 3060

| Part | What runs | GPU-hours | From |
|---|---|---|---|
| Shared | the identity and effect experts | 7.6 | D44's digit and colour experts, 13,618 s and 13,784 s (`paper1-d44-train/{digit,colour}/parts.jsonl`) |
| Shared | splats and their filter, the tables, the scorer check | CPU, under 0.5 hours (inferred) | |
| Step 1 | the diagnostic, 400 pictures with the corrector | 0.3 | D48's plain sum at K 20, 18,101.8 s for 5,000 pictures with three networks per evaluation (`paper1-d48-samples/plain-k20/unseen-timing.json`), times 2/3 for two |
| Plain sum | K 0 on 6,600, K 20 on 5,000 | 3.8 | D44's plain sum, 1,718.5 s per 5,000 (`paper1-d44-samples/plain/unseen-timing.json`), and D48's above, both times 2/3 |
| 1 | per N: training up to 5.9, sampling 7,600 pictures 1.1 | 7.0 per N, 21 for three | D44's correction, 16,000 updates in 5.935 GPU-hours (`paper1-d44-train/corr/train.json`), sampling 2,622.5 s per 5,000 (`paper1-d44-samples/corr/unseen-timing.json`) |
| 2 | as arm 1 | about 7 per N, 21 for three (inferred; the builder's timing run fixes it) | equal weights and updates to arm 1 |
| 3 | base 3.8 to 4.2; 20 LoRAs about 5; merger about 2; sampling 0.3 | about 11 | the base at the experts' rate (D44's unconditioned model, 15,087 s); each LoRA 128,000 images at that rate (inferred); the merger inferred; sampling at D44's joint model's 597.4 s per 5,000 |
| 4 | per N: the merger with the joint term about 3, sampling 0.3 | about 3.3 per N, 10 for three (inferred) | |
| 5 (owner's typed yes) | rival A 4.1 per N, rival B 2.2 per N, the full-data level 4.1 | about 23 | D44's joint model, 13,695.5 s (`paper1-d44-train/joint/parts.jsonl`); rival B at half the images, as D44s |
| 6 (optional) | split VAE and its decodes | under 0.1 | study 4's split VAE trained 40 epochs in 41.0 s (`paper1-d53v/vae-split/train.json`) |

About 75 GPU-hours without arm 5, about 98 with it. On `batch` as D53 study 4's compute line says (one RTX 3060 per node,
outside the biggpu and bigbatch caps, `--export=ALL,FREE_MIN_MIB=9000`, `mscluster171` excluded), jobs in parallel. Wall time,
inferred, with six nodes free: about 4 hours for the experts and the LoRA.rar base together, about 7 for arms 1 and 2 at the
three N in six jobs with arm 3's LoRAs and merger beside, about 3.5 for arm 4: about 15 hours from the first training to the
read without arm 5. Run kind: tests the hypothesis on a benchmark built to need the learned term, with the diagnostic written
first.

### Order

1. CPU: the held-out table, the joint lists, the validation set, the splats and their filter, the scorer check; the json files
   committed before any training.
2. Three EDM2 trainings in parallel: the identity expert, the effect expert, arm 3's base.
3. Step 1: the diagnostic, written into this file with its reading before any combiner trains.
4. Arms 1 and 2 at N = 500, 50 and 5,000 (six jobs); arm 3's LoRAs and merger beside; the plain-sum reads.
5. Arm 4 at the three N, once arm 3's LoRAs exist.
6. The read against bars 1, 2, 5 and 6.
7. Arm 5 on the owner's typed yes; bars 3 and 4 wait for it.
8. Arm 6 if wanted. The Fonts split only after this read and only with the download approved.

## 2026-12-10 07:12 UTC: D55, an improved split VAE and the decoder ceiling (after Montero et al.)

The owner's request, typed in the supervisor session on 10 December. Nothing trains from this entry. Montero et al.
(arXiv 2204.02283, in [the literature check](identity-plus-effect-literature.md), family 5) found that the decoder, not the
encoder, fails on unseen factor combinations. Any latent composition is capped by its decoder: a sampler that puts exactly
the right shape block beside exactly the right colour block still gets only what the decoder draws from that pair. D55 asks
whether that cap can be raised on D44's split.

**Words this uses.** **Swap decoding:** the shape block (code numbers 0 to 15) of a digit-d picture joined to the colour block
(numbers 16 to 19) of a colour-c picture, decoded, for an unseen pair (d, c); it is what a perfect latent sampler would get.
**Label-only:** no model in the latent at all; mean codes join digit d's mean shape block to colour c's mean colour block over
the training pictures (one picture per pair), and variety joins a random digit-d training picture's shape block to a random
colour-c picture's colour block.

### The ladder so far, on D44's split

Both right by D44's scorer, on the 50 unseen pairs unless named; study 4's split VAE unless named.

| Rung | Both right | Source |
|---|---|---|
| Real validation pictures of seen pairs | 0.989 | `paper1-d53v/d53v-read.md` (0.98917) |
| Reconstruction of seen validation pictures | 0.934 | `paper1-d53diag/diag.md` |
| Swap decoding, the registered gate (20 per pair) | 0.855 (0.854 at 100 per pair) | same |
| Label-only, mean codes | 1.000 (50 of 50 pairs) | same |
| Label-only, variety (100 per pair) | 0.877 | same |
| Block experts (study 4b), no corrector | 0.861 | `paper1-d53v2/d53v2-read.md` |
| Block experts with D48's corrector at K 20 | 0.884 | same |
| Pixel plain sum with D48's corrector, beside | 0.637 | `paper1-d48-read/d48-read.md` |
| Joint model, beside | 0.987 | `paper1-d44-read/d44-read.md` |

The block experts sit at the swap read (0.861 against 0.855; 0.884 with the corrector), so the experts are already about as
good as the decoder lets them be, and they sit beside the label-only variety read (0.877), which uses no model at all. The gap that matters is between seen
reconstruction (0.934) and unseen swap (0.855): 0.08 lost only because the pair is new to the decoder.

### Where the decoder fails

The diagnostics (`paper1-d53diag/diag.md` and `diag.json`) place it in two colours. Swap colour right is 0.598 in yellow and
0.574 in magenta on study 4's VAE (0.532 and 0.542 on the stronger-adversary VAE); every other colour is at least 0.956 on
study 4's. The worst cell is digit 3 in magenta at 0.23 (`diag.json`, study 4's VAE, `errors.cells`). Moving only the shape
block keeps the colour along the path on 0.748 of steps for yellow and 0.708 for magenta, against at least 0.958 for every
other colour, so in those two colours the decoder ties colour to shape. Seen reconstruction is weakest in the same two
(magenta 0.803, yellow 0.878).

**Why yellow and magenta, as far as the numbers go.** Both drive two channels at full: yellow (255, 255, 0), magenta (255, 0,
255). Cyan (0, 255, 255) does too and swaps at 0.956, so two channels alone do not explain it. What yellow and magenta share
and cyan lacks is a palette neighbour that differs only in the second channel's level: orange (255, 128, 0) for yellow and
rose (255, 0, 128) for magenta, each 127 away, the two closest pairs in the palette. A decoder that draws the second channel at
about half strength turns yellow into orange and magenta into rose, while a half-strength cyan channel still lands nearest
cyan (its nearest palette colours, green and blue, are 255 away). Which colours the wrong yellows and magentas read as is not
in the saved diagnostics, so this is unknown until step 0 reads it.

### Step 0, before any candidate trains (CPU, minutes)

From the saved swap pictures of study 4's VAE (the registered gate's `swap.npz` and the diagnostics' 100 per pair, re-decoded
with seed 5313 as `diag.md` fixes it): the colour confusion table of the swap read, and the mean stroke RGB of the wrong
yellows and magentas. **Prediction:** wrong yellows read as orange and wrong magentas as rose on at least 0.7 of them, at
about 0.7. If that fails, the account above is wrong and candidate V4's reason with it; V4 still runs, reported with that
note.

### The candidates, each one change to study 4's recipe

Study 4's split VAE as `paper1_d53v.py` (branch `exec/paper1-d53v`) trains it: encoder from 3 to 32 to 64 channels (4 × 4
convolutions, stride 2) to 256 to a 20-number mean and log variance, a mirrored decoder with a sigmoid output, Bernoulli reconstruction over
the 2,352 values, own-label heads and gradient-reversed heads at weight 10 each, Adam 1e-3, batch 256, 40 epochs, on D44's
54,000 seen-half training pictures. Every candidate trains at seeds 0, 1 and 2.

- **V0, control:** the recipe unchanged. Seed 0 must reproduce study 4's stored codes (`codes.npz`) to within 1e-3, or the
  control is study 4's own VAE plus seeds 1 and 2, and the read says so.
- **V1, cycle consistency on swapped codes:** in each batch the colour blocks are permuted (a seeded permutation), the
  swapped codes decoded, the decoded pictures encoded again, and the squared difference between the re-encoded mean code and
  the swapped code (held fixed) is added, summed over the 20 numbers, weight 10. About half of the permuted pairs are unseen
  pairs, since each digit is seen in 5 of the 10 colours, so the decoder gets a training signal on exactly the pairs it never
  sees in pictures.
- **V2, more decoder capacity:** the decoder's widths doubled (256 to 512, 64 to 128 and 32 to 64 channels) and one more
  3 × 3 convolution at 14 × 14. The builder writes both decoders' weight counts in the run record.
- **V3, a traversal penalty:** in each batch, pairs of pictures (a, b); the shape block moved from a's to b's at a third,
  two thirds and all the way, with a's colour block fixed; at each step the decoded picture's stroke colour (the mean RGB
  weighted by each pixel's largest channel) against a's own decode, squared difference summed over channels and steps,
  weight 10. It penalises the colour drift the diagnostics measured (18.4 on the 0 to 255 scale at the last step). It acts in
  pixels and on colour only; V1 acts on codes and on both blocks. Its stroke-colour readout is close to the scorer's colour
  rule, a limit stated beside the read; it has no target colour, only "stay the same".
- **V4, a colour code that represents two-channel colours:** the colour block's own head changes from a 10-way classifier to
  a linear regression of 3 of its 4 numbers onto the picture's palette RGB (scaled to −1 to 1), squared error, weight 10; the
  fourth number is free; the gradient-reversed head is unchanged. **The reason:** with a 10-way head the ten colours are ten
  unrelated points in the code, and the decoder learns each colour's drawing from the 5 digits it was seen on. Tied to RGB,
  each channel's level is one direction in the code, so the decoder's handling of the green channel is learned from every
  colour that has green in it (green, yellow, cyan, orange, grey), and yellow's unseen digits borrow from them. A colour whose
  failure is a half-strength second channel is where that sharing should show.

### Reads, per candidate and seed

All on the encoder's mean codes, D44's scorer, the diagnostics' fixed seeds (`diag.md`, "The fixed choices").
- **Swap decoding, unseen pairs, 100 per pair (5,000, seed 5313):** both right, the decision read; per colour, per cell, and
  the colour confusion table.
- Reconstruction of the 6,000 seen validation pictures; label-only mean codes (50) and variety (5,000, seed 5312); shape
  traversals (600 paths, seed 5310), colour kept per source colour; the registered swap gate (20 per pair, seed 5303); the
  leakage gain by the 03:25 probe (mean of the two directions).

### Bars

Each candidate's swap both-right, mean over its three seeds, minus V0's, bootstrap over the 50 unseen pairs at 98.75 percent
(four candidates against one control).
- **Raises unseen swap:** ahead by at least 0.05 with the interval above 0, while seen reconstruction is no more than 0.02
  below V0's and the leakage gain no more than 0.03 above V0's.
- **Closes the gap:** in addition, swap both-right at least the candidate's own seen reconstruction minus 0.03.
- **Lowers it:** V0 ahead by at least 0.05.
- **Null:** otherwise.
- **Yellow and magenta, a second bar:** on the 10 unseen pairs in those two colours (1,000 pictures per seed), swap colour
  right at least 0.80 in each colour, with the interval of the difference from V0 above 0.

**The floor every expert-based latent arm must beat: the label-only variety read on the same VAE** (0.877 on study 4's). It
samples real training codes of each block with no model, so a latent expert that does not beat it has added nothing over
picking codes. From this entry on, any latent composition read (study 4b's block experts, study 4c's doses, D54's arm 6 if
it grows experts) counts as adding something only when ahead of its own VAE's variety read with the 95 percent interval over
the 50 pairs above 0. Study 4b's 0.861 is below it; its 0.884 with the corrector is 0.007 above it,
and whether that difference's interval clears 0 is unknown until it is computed from the saved pictures. The mean-code read (1.000) gives one picture per pair and no
variety, so it is printed beside as the ceiling on correctness without variety, never as the floor.

**After the bars: the experts on the best VAE.** On the candidate with the largest swap gain that passes "raises" (seed 0),
study 4b's block experts are trained and read on D44's 5,000 unseen requests, against that VAE's swap read (its ceiling) and
its variety read (the floor). If no candidate passes, this step does not run.

### Predictions

- **V1:** raises at about 0.5 (swap 0.88 to 0.92); closes the gap at about 0.2.
- **V2:** null at about 0.6, with reconstruction up 0.01 to 0.03 and swap within 0.03 of V0. A surprise is V2 closing the gap:
  then the decoder was too small, and the failure Montero et al. report is a matter of capacity here.
- **V3:** raises at about 0.35.
- **V4:** raises at about 0.45; fixes yellow and magenta at about 0.5.
- **Any candidate closes the gap:** about 0.3.
- **The experts on the best VAE beat its variety floor:** about 0.4. They track the swap read (within 0.03), as study 4b's did,
  so they beat the floor only if the swap read itself rises past the variety read.

### Cost

Study 4's split VAE trained 40 epochs in 41.0 seconds on an RTX 3060 (`paper1-d53v/vae-split/train.json`). V1 and V3 add a
decode and an encode per batch and V2 widens the decoder: about 2 to 3 times that, inferred, so every VAE trains in under
3 minutes and the 15 (five candidates at three seeds) in under 0.5 GPU-hours. The diagnostics read two VAEs in 19.5 seconds on
CPU (`diag.json`); the reads here add the probes and the traversals, minutes per VAE on CPU. The experts on the best VAE: under
0.5 GPU-hours (study 4b's line). About 1 GPU-hour in all, on `batch`. No rival training. Run kind: diagnosis of the decoder
ceiling.

### Order

Step 0 (CPU), then the 15 VAEs in one `batch` job, the reads, the bars, then the experts on the best VAE. D55 is about 1
GPU-hour against D54's 75, so it runs first: if a candidate raises the ceiling, D54's arm 6 uses that recipe in place of
study 4's.

## 2026-12-10 08:30 UTC: D55 build, the choices fixed before anything trains

Written by the builder before any D55 VAE trains, beside [the D55 design](#2026-12-10-0712-utc-d55-an-improved-split-vae-and-the-decoder-ceiling-after-montero-et-al)
above. Nothing in the design's bars, predictions, seeds or reads changes here. Every item below is either a choice the design
leaves open or a statement of how a line of it is built; none is a deviation from what it registers. The code is
`2-classifier-guidance/scripts/paper1/paper1_d55.py` on branch `exec/paper1-d55` (from `exec/paper1-d53diag`, which holds both
study 4's VAE in `paper1_d53v.py` and the diagnostics' row builders in `paper1_d53diag.py`), and the bars sit there as constants.

**The candidates as built.**
- **V0.** `paper1_d53v.cmd_vae_train`'s loop, arm split, with the random numbers drawn in the same order (seed, VAE, heads,
  optimiser, the epoch-order generator). The reproduction check is the largest absolute difference over both the 54,000 training
  and the 6,000 validation mean codes against `paper1-d53v/vae-split/codes.npz`, at 1e-3. Study 4 ran without deterministic
  GPU kernels, so a miss is likely; the design's fallback then applies (study 4's own VAE plus V0 seeds 1 and 2).
- **V1.** The swapped code is built from the batch's mean codes (shape block kept, colour block taken from the batch under a
  permutation drawn from a device generator seeded 5500 plus the VAE seed) and held fixed. It is decoded through the sigmoid,
  the pictures are encoded again, and the term is 10 times the squared difference of the re-encoded mean code from the swapped
  code, summed over the 20 numbers and averaged over the batch. Its gradient reaches the decoder and, through the second encode,
  the encoder.
- **V2.** Decoder: 20 to 512 to 128 by 7 by 7, a 4 by 4 transposed convolution (stride 2) to 64 channels at 14 by 14, the
  added 3 by 3 convolution 64 to 64 with a ReLU, then a 4 by 4 transposed convolution to 3 channels at 28 by 28. The encoder
  is study 4's.
- **V3.** Pairs (a, b) are the batch and the batch under a permutation from the same seeded device generator as V1. Codes are
  the batch's mean codes, held fixed, and a's own decode's stroke colour is held fixed, so the penalty reaches the decoder only,
  as V1's swapped code is held. Stroke colour is the RGB averaged with each pixel weighted by its largest channel, **on the 0
  to 1 scale the VAE draws in**: the 18.4 drift the diagnostics measured on the 0 to 255 scale is about 0.072 here, so a
  typical penalty is about 10 times 3 steps times 0.072 squared per picture, small beside the reconstruction term (about 112).
  The design names no scale; this one is fixed now and stated beside the read.
- **V4.** The colour head is a linear map with a bias from code numbers 16, 17 and 18 to the palette RGB scaled to −1 to 1
  (each channel's 0 to 255 value divided by 255, times 2, minus 1), squared error summed over the three channels, averaged over
  the batch, weight 10. Number 19 enters no head of its own. The digit head and both reversed heads are study 4's.

**Reads.** Each VAE's reads run in a `batch` GPU job after the training job (the design expected CPU minutes; on the GPU the
same reads take less time, and a decode there can differ from a CPU decode by one grey level in a pixel, which is why every
candidate is read on the same kind of device). Step 0 runs on the CPU, as the diagnostics did. The swap decoding read keeps
its pictures (`swap-100.npz` per VAE). Every VAE's `read.json` carries its candidate and seed beside every number.

**Bars, the parts the design leaves open.**
- Seen reconstruction and the leakage gain enter the bars as their means over the three seeds, the same averaging the design
  names for swap both-right.
- The 98.75 percent interval is the percentile interval of 10,000 bootstrap resamples of the 50 unseen pairs, seed 5501, on
  the per-pair difference (each pair's both-right share averaged over the three seeds, minus V0's).
- **Lowers it** is read as written, V0 ahead by at least 0.05, with no interval condition.
- **Yellow and magenta.** For each colour on its own: colour right averaged over the three seeds at least 0.80, and the 98.75
  percent interval of the difference from V0, resampling that colour's 5 unseen pairs (seed 5502 plus the colour's palette
  index), above 0. The bar passes when both colours pass.
- **The variety floor.** An expert read clears it when its mean per-pair difference from the same VAE's variety read is above
  0 and the 95 percent interval (10,000 resamples of the 50 pairs, seed 5501) is above 0.

**Step 0.** The prediction counts as held when, on both picture sets the design names (the registered gate's `swap.npz`, 1,000
pictures, and the diagnostics' 100 per pair re-decoded with seed 5313, 5,000 pictures), at least 0.7 of the wrong yellows read
as orange and at least 0.7 of the wrong magentas read as rose. Wrong means the scorer's colour is not the asked colour,
including pictures with no stroke. Step 0 also scores study 4b's saved pictures (`paper1-d53v2/leaky-block/unseen-k0.npz` and
`unseen-k20.npz`) against study 4's variety read recomputed with seed 5312, which answers whether the 0.884 clears the floor.

**The experts on the best VAE.** Study 4b's block experts (`paper1_d53v.train_expert` on the 16 and 4 numbers, scaled as study
4b scaled them) on the passing candidate with the largest swap gain, seed 0, read on D44's 5,000 unseen requests at K 0 (study
4b's registered read) and at K 20 beside, each against that VAE's swap read (the ceiling) and its variety read (the floor).

**Not logged to W&B.** None of the D53 scripts this builds on logs to W&B, so D55 writes its numbers to `/datasets` only.
