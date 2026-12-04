# Unattended report: 4 December 2026, Paper 1

The stretch ran from the loop rule's adoption (about 04:00 UTC) to 14:00 UTC. Every verdict below was judged against a bar written before its result existed. The full entries, with commits, job ids and files, are on [the supervisor record](supervisor.md); the decisions are also in [the investigation state](../../paper-1-investigation/STATE.md).

## The headline: a count fix that holds blind on unseen cases

**P1-ct** keeps the single try's step-14 repair unchanged. At step 18 it then removes the counter's smallest extra objects, keeping each removal only if a 4-step look-ahead reads both colours at their targets. It costs 1.07 times the single try's evaluations. It was found by diagnosis, not tuning. The step-18 removal took real objects (P1-cn), and the undo checked only the removed colour. Fixing that (P1-cs) passed the screen but failed blind on too few, and a case-by-case read showed most short pictures came from an inherited step-14 rule. P1-ct drops that rule.

All of these are blind reads on the 626 evaluation cases, which P1-ct was never tuned on:

| Comparison | Counts right | Touching | Verdict |
|---|---|---|---|
| P1-ct single try against the old single try (P1-cu) | 500 against 431 (p 2.5e-12) | 557 against 565 (within the limit of −16) | passes |
| P1-ct tries inside best of 4 against the old best of 4 (P1-cv) | 592 against 587 | 571 against 574 | passes; the best version is now built on P1-ct tries |
| P1-ct best of 3 against the old best of 4 (P1-cw) | 587 against 584 | 572 against 574 | passes: same result at 0.81 times the evaluations |
| P1-ct single try against the joint model's tuned single try (P1-cx, P1-cy) | 499 against 450 (p 0.00017) | strict rule: 557 against 538 (p 0.038) | both claims hold |

**Cost against the joint model.** P1-ct uses about 357 network calls per picture; the tuned joint model uses 133.

## The touching measure, settled with your yes

Under the first blind brief, touching against the tuned rival came out level (558 against 554). QI13 found two causes:
- reviewers counted 1 to 2 pixel gaps as touching, 19 times on the rival's pictures and 5 times on ours;
- the pixel rule misses real touches at metal objects' dark rims.

The stricter read you approved (P1-cy) showed every picture enlarged 8 times. Its rule was that any visible grey gap means not touching. Renders with known contact were mixed in as a calibration check, and reviewers called them correctly 95 percent of the time. Under that read the lead is +19 of 626, which is what the labelling predicted. One limit remains: the rival's objects are metallic and ours are not, so reviewers could tell the two sets apart, though not which set came from which method.

## Quality: a trade the bars rejected

Applying the correction a second time per step causes the colour shift, the matte look and the ghosts (QI8). The halved late second pass:

| | Old best of 4 | Halved pass, best of 4 |
|---|---|---|
| KID (lower is better) | 855 | 640 |
| Ghosts | 6.9 percent | 1.1 percent |
| Touching (pixel) | 576 | 555 |

It failed its touching limit on the 626 (P1-cq). It also lost 11 blind counts as a single try. Every schedule tried makes touching and damages colour together. The idea is closed and reported as a trade.

## Closed today, each with its reason

| Idea | Why it closed |
|---|---|
| Removal with a confidence threshold (P1-cl) | No threshold met its own selection rule; confidence does not separate true extras |
| Twice early, once late (P1-ck) | Touching −15 against a limit of −10 |
| The experts' own count push (P1-co, P1-cp) | Count labels stop at 3, so count-3 cases cannot be pushed; +5 elsewhere |
| Fair Method C push (P1-cj) | The classifier reads half-drawn states only after step 19; failed every condition |
| Per-colour count swap (CT5) | Did not act |

**Measurement finding (QI12).** The learned counter catches only 0.54 of the too-few cases that blind reviewers find on removal methods. From here, a removal method's too-few figure counts only once read blind.

## Still running, and when each lands

| Experiment | Finishes (UTC) |
|---|---|
| Plain retraining control (P1-cb, CT2 to CT4) | about 19:00 today |
| Training with two applications (P1-ca) | about 00:00, 5 December |
| Rollout training (P1-bz) | about 14:00, 5 December; screened numbers about 16:00 |
| Token adapters, revised with a stable optimiser (CT7) | about a day |
| Adversarial fine-tune (P1-ci, CT9) | 3 to 4 days |
| G1 guidance head on CLEVR (CT10) | about 43 hours from 05:10 UTC today |

CT7's first run went unstable: red failed with an invalid loss, and blue degraded. Even before the collapse, token IoU peaked at 0.27 against its bar of 0.5, so the revision may still fail on that measure.

## What needs you

| Item | What it asks |
|---|---|
| The halved late pass | Whether better colour and far fewer ghosts are worth 21 touching cases at best of 4 (the bar says no) |
| P1-ct's cost | Whether to report the comparison with the joint model at equal tries (as now), at equal network calls, or both |
| One empty checkout to remove | `.worktrees/p1cs-build` inside the repo, left by a stood-down builder; remove with `git worktree remove .worktrees/p1cs-build` |
