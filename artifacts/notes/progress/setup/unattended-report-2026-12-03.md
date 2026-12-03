# Paper 1: the unattended afternoon of 3 December 2026 (12:08 to 18:00 UTC)

Every verdict below was judged against a bar written on `supervisor.md` before its run. The full entries, with commits, job ids and folders, are on [the supervisor record](supervisor.md); the picture is [the experiment map](../maps/paper1-experiments-2026-12-03.png).

## What Paper 1 can claim tonight

The correction that reads the frozen experts makes touching objects that do not merge more often than a joint model trained on the same joint scenes. With both sides picking the same way among 4 tries, contact (pixel rule, of 626 test cases) is 576 / 540 / 533 at our three training seeds against the joint model's 502 (one-sided paired p 2.6e-12, 9.0e-4, 0.0089). Counts are level: 616 / 612 / 610 against 606. Paper 1 does not beat the joint model on counts.

## Verdicts

| Question | Bar | Result | Verdict |
|---|---|---|---|
| Learned-counter pick of the same 4 tries (P1-bt), blind | above 514 with p below 0.05 | 585 of 626 counts right (86 fixed, 16 broken, p 4.6e-13) | pass |
| Removal moved to step 18 (P1-bs) | +20 counts, too-few up by at most 5 | +46 counts, too-few +10 | fail |
| Particle weighting toward the product (P1-bj) | +20 over best of 8 | 174 against 363; every case collapses to one ancestor | fail, route closed |
| Classifier as an extra weight (P1-bk) | +20 over P1-bj | +13 | fail |
| Empty-scene expert (P1-bl) | no objects, no extra difference | 0 objects; 0.06 grey levels above true-vs-true | flagged, recorded as a limitation |
| CFGComposer-style mix (P1-bp) | Method A level on counts and contact | the joint model alone wins counts (p 0.03); Method A wins contact 572 against 522 (p 4.9e-7) | fail on counts |
| Bigger experts alone (P1-bb) | 470 both right | 424 (old counter); 581 against 569 by the learned counter, p 0.08 | fail |
| Contact lead on unfiltered seeds (F-06) | lead at least 0.05, p below 0.05 | 0.09 to 0.14, p at most 2e-8 | pass |
| Tuning the joint model without training (F-05) | gains under 20 | +53 counts | fail: the tuned joint model is now part of every comparison |
| Counts across our training seeds (F-02), blind | seed mean above 420 | 442 / 451 / 415, mean 436 | pass |
| Contact against the joint model at equal compute (F-04), blind, old pick | p below 0.05 | seed 0 passes at every N; seeds 1 and 2 level with its best of 2 to 5 | seed-dependent |
| Best version at seeds 1 and 2, same pick on both sides (P1-bw) | p below 0.05 per seed | p 9.0e-4 and 0.0089 | pass |
| Does repair paste the extra object (E-02), blind | 30 or more of 51 | 38 of 51 | pass |
| Which mechanism loses counts (E-04), blind | one mechanism above 0.5 | top share 0.35 | inconclusive |
| Sampling gap concentrated on contact pixels (A-03) | ratio above 3 | about 1 | fail |
| Experts already aligned where objects overlap (A-04) | gap above 2 spreads | 1.0 to 1.6 | not aligned |
| Transfer floor (F-09) | normalised transfer | undefined: positive control below the paste floor | uninformative |
| Reviewer agents as instrument (F-08) | 0.9 on hidden controls | counts 0.90, contact 0.975; purple 12 of 40 and 0 of 23 | counts and contact usable; purple dropped |

## Decisions taken without you

- The blob counter is retired as a scorer for new bars: the blind count matched the learned counter on 0.94 of pictures against 0.79. Bars already written stand as written.
- Blind "no purple" figures are withdrawn as evidence; purple comes from the pixel rule only.
- The rival gets every advantage we take: the tuned setting and the same learned-counter pick.
- The particle-weighting route is closed on CLEVR.
- EXP-A-04 was unblocked by rebuilding the renderer masks from the saved scene files (CPU), not by changing its definition.
- P1-bw (the seed check) was registered and run on free batch-partition compute.
- The two ablation chains (99109 to 99111, 99114 to 99116) stay held: only the expert-copy training (P1-bi) has started; input perturbation (P1-bo) and LoRA on a frozen copy (P1-bq) wait for bigbatch places.

## What is running

| Run | Where | When it lands |
|---|---|---|
| Combined runs at 7,274, 3,000 and 1,500 scenes, and at seeds 1 and 2 (P1-bc, P1-bd) | bigbatch | part 1 ends overnight; screens follow |
| Expert-copy correction (P1-bi) | bigbatch, started about 16:20 UTC | about 20 hours |
| Input perturbation (P1-bo), LoRA on a frozen copy (P1-bq) | waiting for bigbatch places | start about 03:40 to 04:30 UTC, about 20 hours each |
| Count adapters retrained (P1-bf) | batch | screens follow |

## What needs you

| Decision | Recommended | What it costs |
|---|---|---|
| Accept the narrowed claim: contact, with counts level against the joint model | yes | nothing; changes the paper's headline |
| Train the joint model at two more seeds, so its own spread is measured (rival training, which you reserved) | yes, it is what a reviewer will ask | two joint-model trainings on bigbatch |
| Report compute honestly: our best of 4 costs about 1,331 network calls per picture against the joint model's 266 | yes, alongside the equal-tries comparison | nothing |
| Release the held ablation chains now rather than after P1-bo and P1-bq start | keep held until morning | none tonight |
| Call the 100 pictures in `paper1-exp-f08-evaluator/owner/` (instructions in `INSTRUCTIONS.md`) | when you have 30 minutes | your time; gives the last agreement figure |

The cluster has no Mermaid renderer, so the board's `map.png` has not redrawn since 28 November; today's map is drawn with matplotlib in `artifacts/notes/progress/maps/`.
