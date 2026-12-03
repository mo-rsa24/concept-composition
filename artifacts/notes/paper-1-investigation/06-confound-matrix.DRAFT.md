# Paper 1 confound matrix (draft for the supervisor)

Every confound the programme knows of, from the deep dive's section 6 and its scattered caveats, the adversarial review's
thirteen objections, the history register's inconsistencies, the mathematical investigation, and this draft's own reading.
For each: how it is handled, by which registered experiment
([the register](05-master-experiment-register.DRAFT.md)), and what is still left after that experiment runs. It is a draft:
the supervisor approves and owns the final `06-confound-matrix.md`.

## Words this uses

| Word | What it means here |
|---|---|
| removed | the experiment's design makes the confound impossible (for example both sides get the same supervision) |
| controlled | the confound is held fixed or varied deliberately, so its effect is read off a control row |
| quantified | the confound stays, but its size is measured and reported beside the result |
| stated limitation | nothing registered removes or measures it; the paper says so in plain words |
| the 626, the 384, the sealed set, the spread | as defined in [the register's word list](05-master-experiment-register.DRAFT.md#words-this-uses) |

## How many, by treatment

| Main treatment once the registered experiments run | Confounds |
|---|---:|
| removed | 16 |
| controlled | 11 |
| quantified | 18 |
| stated limitation | 3 |
| **all** | **48** |

Many rows also leave a remainder that the paper must state; those remainders are gathered at the end of this page.

## 1. The comparison with the joint model

| # | Confound | Source | Treatment | By | What remains |
|---:|---|---|---|---|---|
| 1 | The rival is trained from scratch on joint scenes only, while the correction sits on experts that saw about 6 million lone images | adversarial 1; DOC-224 to DOC-227, DOC-322 | removed | EXP-D-04 (expert-initialised joint), EXP-D-05 (pooled-pretrained joint), both again inside EXP-G-05 at every size | Scenario A (experts exist) and Scenario B (all unpaired data exist) support different claims and must be reported apart (DOC-231) |
| 2 | Access to the experts' unpaired training data: composing separate models against one model pretrained on their union | DOC-228, DOC-230, DOC-321 | removed | EXP-D-05, EXP-G-05 | pooled pretraining uses one label scheme chosen by us (6-way counts) |
| 3 | The counts lead rests on the object-centre head, whose targets come from renderer per-object masks the joint model never saw (405 against 407 blind without it, p 0.58) | adversarial 3; DOC-217 to DOC-221, DOC-414, DOC-427 | removed | EXP-F-03 (2x2x2 factorial with a centre head on the joint model), EXP-G-06 (both sides at low data) | renderer masks do not exist for real medical films: the counts lever does not transfer as built (stated in EXP-H-04) |
| 4 | Sampling compute: the joint model costs about 0.2 of the best version (66.5 against 332.6 network calls per picture); the summary's "about 1" was wrong | adversarial 2; history numbers item 13; DOC-241 to DOC-249, DOC-431 | controlled | EXP-F-04 (joint with repair at best of N up to the best version's calls, plus the full compute breakdown) | FLOPs against calls: the 9.9-million-weight correction counted as a full call overstates Method A's cost; both reported |
| 5 | Training compute and expert pretraining cost differ by method | DOC-248 | quantified | EXP-F-04 compute table; every G row reports its trainings' GPU-hours | not matched, by design: the setting assumes the experts exist |
| 6 | The rival got one untuned configuration (one EMA, no autoguidance, repair settings tuned on Method A) while dozens of correction variants were read | adversarial 5; history bars item 9 | controlled | EXP-F-05 (EMA 0.050, validation-best snapshot, autoguidance, repair step), whose best setting becomes the rival everywhere after | joint training recipe itself (augmentation, dropout) untuned: stated limitation |
| 7 | The joint model has one training seed against the best version's three | adversarial 3 part two; DOC-262, DOC-271 | removed | EXP-F-03 adds joint seeds 1 and 2; EXP-D-04 and EXP-D-05 train 3 seeds | three seeds is a small sample of the training-seed distribution |
| 8 | Layout repair, tuned on Method A, cost the joint model contact (522 to 505) and its "no room" and "no template" outcomes were never examined | adversarial 5 | quantified | EXP-F-05 reads the 58 and 16 outcomes and the repair step for the joint model | repair stays a hand-built edit on both sides (row 15) |

## 2. Selection, test-set use and seed luck

| # | Confound | Source | Treatment | By | What remains |
|---:|---|---|---|---|---|
| 9 | The headline 442 is training seed 0, the best of three (433, 430, 384 automatic; mean 416 against the joint model's 421) | adversarial 3; DOC-010; P1-am | removed | EXP-F-02 (blind count of seeds 1 and 2 on one sheet with seed 0); every later single-try number is a seed mean | none beyond three seeds |
| 10 | The best version was chosen as the maximum of several noisy estimates on the 626 across four blind rounds | adversarial 7; DOC-266; history bars item 10 | removed | EXP-F-07 (sealed set 60,000 to 60,255, split hashed before freezing, read once) | the sealed set can be read once; a second question needs a second sealed set |
| 11 | P1-m and P1-n failed their automatic bar and were judged by a bar written after their numbers; the best version builds on P1-n | history bars item 1; supervisor 10:27 | controlled | their passes are labelled exploratory; EXP-F-07 is the confirmatory read for the centre-head recipe | none once EXP-F-07 reads |
| 12 | The 626 are noises where the lone experts' pictures already overlap (48 percent of count-1 noises dropped), which favours a method that follows the experts' layout | adversarial 4 | quantified | EXP-F-06 (142 apart seeds, 768 unfiltered seeds 80,000 to 80,255); EXP-F-07 reads filtered and unfiltered | the touching filter stays the headline population; reported beside the unfiltered result |
| 13 | The 626 are only 256 distinct noises reused across counts, so cases are not independent | adversarial 4 | controlled | sign-flip test clustered by starting noise in every comparison's statistics | none (already gives p 0.008 and 0.00002 on the current headline) |
| 14 | Run-to-run spread underestimated: bars assumed about 12, measured up to 49 counts and 48 contact between training seeds | history numbers item 6; supervisor 10:27 | quantified | the spread is written into every inconclusive criterion; EXP-G-05's variance block separates draw spread from seed spread at 200 scenes | spread at other sizes is inferred from that one block |
| 15 | Screens and repairs triggered and scored by the same blob counter | history bars item 9; DOC-265 | removed | every register row scores with an evaluator other than its selector (learned counter or blind when the blob counter selects); EXP-E-08 tests counter-free selectors | the learned counter both filters P1-bf's adapter data and could score it: EXP-D-02 reads blob and learned side by side |

## 3. What the counts gain is made of

| # | Confound | Source | Treatment | By | What remains |
|---:|---|---|---|---|---|
| 16 | Layout repair's blob counter merges touching objects and repair then pastes a copy, manufacturing "too many" failures (half of 101 follow an added copy) | adversarial 8 | quantified, then removed if it holds | EXP-E-02 (repair log joined to blind calls), EXP-E-03 (area guard) | repair remains a pixel edit, not learned interaction: reported separately from the correction (DOC-214) |
| 17 | Repair artefacts: copied objects keep their size whatever their depth, and shadows may be wrong | DOC-268; adversarial 8 | quantified | EXP-E-02's contact sheet records size against depth and shadow consistency | the blind rubric ignores shadows: stated limitation |
| 18 | The correction can absorb expert error, sampling gap and interaction together, so its success does not show it learned interaction | DOC-017, DOC-018; MATH-06 | quantified | EXP-A-01 (expert error removed, done), EXP-B-04 (sampling gap on CLEVR), EXP-A-05 (exact split on toys), EXP-A-07 (error by region at matched layout) | on CLEVR the split stays indirect: no exact joint denoiser exists there |
| 19 | The 411 experts-alone figure is a blob read; the learned counter gives 569; 411, 442, 514 and 527 come from different counters and budgets | AUD-005; history numbers item 10; adversarial 11 | removed | every experts-alone read reports both counters (decided 09:41); EXP-D-01 and EXP-D-02 read the learned counter beside their blob bars | the registered bars of P1-bb (470) and P1-bf (560) stay blob reads, as written |
| 20 | Seed-matched lone and composed pictures do not share a layout, so "the experts were right on this seed" does not mean the composition saw those objects | DOC-189; P1-bh caveat | removed | EXP-A-07 (oracle-layout renders of one scene graph four ways) | one-step denoising is not a full trajectory |
| 21 | An exact product can only merge objects, never add one, so extra objects must come from the sampling gap, the correction or repair | MATH-18 | controlled | EXP-E-04 attributes each lost seed to a step and mechanism | mechanism labels on 60 cases are agent calls |

## 4. The evaluators

| # | Confound | Source | Treatment | By | What remains |
|---:|---|---|---|---|---|
| 22 | Blind reviewers are agents of one model: agreement (0.95 to 0.985 by round) is consistency, not correctness | adversarial 6; DOC-270; history numbers item 1 | quantified | EXP-F-08 (hidden positive controls with known truth; the owner's hand calls on 100 stratified pictures, with kappa against the agents) | 100 human calls bound the agents' error loosely; stated with its interval |
| 23 | The "blended band" field fired on 0 of 2,504 and 11 of 2,630; occlusion "no" at most 12 per 626, so "all three right" is counts plus contact | adversarial 6 | quantified | EXP-F-08 plants 40 plain-sum blends and 40 automatic "mostly purple" pictures; a field under 0.7 hit rate is dropped from claims | stricter occlusion (which object is in front) never asked: stated limitation |
| 24 | Rounds were bridged by anchors drawn from one method only | adversarial 6 | removed | EXP-F-03 and EXP-F-07 put every compared method on one sheet | none |
| 25 | The counter's direction of error changes with the set (flatters repair on one set, under-reads every version on another) | history numbers item 9 | removed | the blob counter is no longer a scorer in any register row | none |
| 26 | Contact is a 1-pixel rule: it cannot tell contact from blending at the overlap, and paste with no learning reaches 517 of 626 | adversarial 10; DOC-256 | quantified | EXP-F-09 reports contact as (rate minus paste) over (regime C minus paste), and on count-right cases only; EXP-F-08 checks the rule on renders with known contact | the rule stays the automatic contact read |
| 27 | Score-space directions are not pixel regions: per-pixel C_u maps are diagnostics, not a regional density ratio | AUD-001; DOC-042, DOC-052 | stated limitation | written into EXP-A-03's read | as stated |
| 28 | Count accuracy can be bought by narrowing layouts (repair places copies near the mean centre; best of N picks) | adversarial 13; DOC-252, DOC-253, DOC-258 | quantified | EXP-F-10 (centre-distance spread, grid occupancy, precision and recall against 728 held-out real scenes) | CLEVR layouts are low-dimensional, so coverage measures are coarse |
| 29 | Memorisation at the layout level (pixel nearest neighbour already checked: no copies) | adversarial, claims that survived; DOC-259, DOC-344 | quantified | EXP-F-10 layout-level nearest neighbour | none beyond the measure |
| 30 | Data reuse: later training reused 72 of each blind sheet's 76 real scenes; the first pack's "64 touching" were 36 touching | history records item 2 (Codex audit) | removed | EXP-F-08 renders its real controls at a new seed base (8,600,000); EXP-G-04 holds 300 validation scenes out of every subset | earlier rounds' real-scene checks stay contaminated: stated for history |

## 5. The sampling question

| # | Confound | Source | Treatment | By | What remains |
|---:|---|---|---|---|---|
| 31 | The CLEVR product is near-singular, so 8-particle Feynman-Kac collapses to one ancestor: P1-bj is best of 8 by a product-alignment score, not a product sample | MATH-09, MATH-11; DOC-089, DOC-091 | controlled | EXP-B-04 (weight floors at sigma 0.05, 0.2, 0.5; ESS and ancestors logged) | the target becomes the reference-level product q_tau, not the clean product |
| 32 | The highest-weight pick is biased (overlap 0.874 against the exact 0.653) | MATH-11 | removed | EXP-B-04 and P1-bj's changed pick (weighted draw, highest weight kept beside it) | none |
| 33 | 32 steps under-correct even on toys; churn 0 gives infinite-variance weights | MATH-12, MATH-13 | controlled | EXP-B-04's 256-step subset with churn 40; EXP-B-03 toy control at the same settings | the full 384 stays at 32 steps |
| 34 | Closing the sampling gap can move pictures away from the joint (the product may prefer blends), so a Feynman-Kac change is not evidence about interaction without its sign | MATH-17 | controlled | EXP-A-04 predicts the sign from real renders before EXP-B-04 is read | the alignment formula is approximate on CLEVR (empty expert not one atom) |
| 35 | Learned expert fields need not be gradients, so "the product of the learned experts" may have no density | MATH-06 | quantified | EXP-A-06 (curl ratio per noise level) | if large, Feynman-Kac on CLEVR has no exact target: stated |
| 36 | Learned-score estimation noise dominates the weight when experts nearly factorise (LIT-010 Theorem 3) | literature 1 | controlled | EXP-B-04 particle sweep (accuracy against 1 to 64 particles) | none beyond the sweep |
| 37 | Numerical solver error | DOC-269 | quantified | EXP-B-06 (32 to 256 steps at fixed score) | schedule shape fixed |
| 38 | A shared background cancels only when uncorrelated across the pixels the concepts touch; CLEVR's floor and lighting are correlated | MATH-04; DOC-031 | quantified | EXP-A-05 (correlated-floor and shadow toys); EXP-A-03 (C_u on apart cases) | toys bound, but do not size, CLEVR's gap |
| 39 | The empty expert enters every step; P1-bl checked only its samples | DOC-263; P1-bl | quantified | EXP-F-12 (held-out denoising loss per level) | a second empty model trained with another seed: deferred |
| 40 | The correction is trained on noised real scenes but applied to sampler states | DOC-232 to DOC-235; P1-ac | quantified | EXP-F-11 (state statistics and a train-versus-sampler classifier); EXP-D-06 (P1-ac's curves) | perturbation training deferred until a shift is shown |

## 6. Joint-data efficiency

| # | Confound | Source | Treatment | By | What remains |
|---:|---|---|---|---|---|
| 41 | A target T chosen after the curves can manufacture any efficiency ratio | AUD-002; DOC-335 to DOC-339 | removed | EXP-G-04 commits T_main and T_low, the metric M, the monotone fit and the bootstrap before any training | T_main is relative to the scratch joint model at full data, which must itself be measured (it is, once) |
| 42 | Data size confounded with training length (197 scenes overfit by update 2,750) | history H1; adversarial 9 | removed | EXP-G-04's budget rule: same cap and validation-picked checkpoint for every method and size | the cap may be short for the largest joint models: their validation curves are reported |
| 43 | A single subset per size: 50 informative scenes can differ from 50 random ones | DOC-329; adversarial 9 | controlled | 3 independent draws at 50 to 500, 2 at 1,000 (EXP-G-04, EXP-G-05) | three draws estimate the draw spread loosely |
| 44 | Pairs within one scene counted as independent interaction supervision | AUD-003; DOC-281 to DOC-284 | quantified | EXP-G-04's contact census per scene and per pair; EXP-G-07 regresses M on scenes, N_contact and diversity | correlation within scenes is reported, not modelled |
| 45 | Augmented or re-rendered copies counted as joint data | DOC-302, DOC-303 | removed | EXP-G-04: independent scenes only | none |
| 46 | Counts and contact may move at different data sizes; a combined metric could hide one falling | DOC-339; LIT-044, LIT-066 | controlled | EXP-G-05 reports M, counts and contact as separate curves | none |
| 47 | "Sample amplifier" with no test that the samples carry information | adversarial 12; DOC-340 | stated limitation until EXP-G-08 reads | EXP-G-08 | the word is dropped if EXP-G-08 fails |
| 48 | Generality: equal counts only in the headline, one renderer, no shift in shapes, lighting or camera; transfer read without a floor and on one seed per regime | adversarial 10, 13; DOC-260, DOC-267, DOC-437 | stated limitation, partly quantified | EXP-E-09 (unequal counts with a two-count repair), EXP-F-09 (floors), EXP-G-09 (low-data transfer, 2 draws), EXP-H-05 (a second setup) | shapes, lighting and camera stay untested: the experts never drew them |

## Stated limitations the paper carries even after every registered experiment

These remain after the programme, and the paper says them in plain words:

1. The object-centre head and layout repair need renderer masks or a reliable detector; neither exists for medical films as
   built (rows 3, 16).
2. Blind calls are made by agents of one model, checked against 100 human calls and planted controls only (row 22).
3. Occlusion correctness (which object is in front) is never measured, and the rubric ignores shadows (rows 17, 23).
4. Score-space diagnostics are not pixel regions (row 27).
5. On CLEVR the sampling-gap and interaction split is indirect: no exact joint denoiser exists there, and Feynman-Kac targets
   the reference-level product, not the clean product (rows 18, 31).
6. The joint model's training recipe is not tuned beyond sampling-time settings (row 6).
7. Shapes, lighting and camera never shift (row 48).
8. "Amplifier" is unproven until EXP-G-08 reads (row 47).
