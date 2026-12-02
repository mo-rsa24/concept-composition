# Paper 1: questions the supervisor is likely to ask

Each answer is short and names its source. `supervisor.md` means
`artifacts/notes/progress/setup/supervisor.md`; "blind" means reviewer agents counting shuffled, unlabelled
pictures; the 626 are the touching test cases. The full briefing is [the README](README.md).

## The method

**1. What exactly is trained, and what is frozen?**
Frozen: the red expert, the blue expert and the empty-scene model (EDM2 xs, 64 by 64). Trained: one correction
network of about 9.9 million weights, plus an object-centre head used only in training, on 7,274 joint touching
scenes for 48,000 updates. Source: supervisor.md; `2-classifier-guidance/scripts/paper1/paper1_interaction.py`.

**2. Isn't this just training a joint model with extra steps?**
No, and it was tested. A joint model trained on the same 7,274 scenes, given the same layout repair, gets 407 counts
right and 511 red meets blue against the best version's 442 and 562 (blind; p 0.009 and 0.000002). The same
correction network with the experts hidden (a small joint model of the same size) gets 161 both-right against
Method A's 266 (automatic). Source: supervisor.md, P1-aq and P1-z.

**3. Does the correction need each expert's output, or just their sum?**
Each one. Seeing only the sum gives 230 both-right and contact 529, against 266 and 572 when it reads each expert
(automatic, 626 cases). Source: supervisor.md, 2 December 14:12.

**4. Why does a correction that is told the count still get counts wrong?**
Counts are decided early and globally (readable from step 12, 92 percent settled by step 22) while the correction
sees a 38 by 38 pixel window and acts locally; nudges to the score did not fix counts, explicit object-level steps
did (centre head +47, layout repair +51, blind). Source: supervisor.md, 1 December 12:30 and 2 December 01:23;
`paper1_interaction.py` docstring.

**5. What is layout repair, and is it cheating?**
At step 14 a quick preview is counted by colour; a missing object is copied into free floor space, an extra one
removed, and sampling continues. It uses no label beyond the asked count, costs about 5.5 percent more calls, and
was given to the joint model too. It was confirmed blind (131 against 117 of 192, p 0.017), because the automatic
counter both triggers and scores it. Source: supervisor.md, P1-x.

**6. Why report best of 4?**
Because Method A with 4 tries (474) beats the best 1-try version (442, p 0.014), so a fair table must show compute.
At equal compute the best version with 4 tries wins, 514 against 474 (p 0.0017). Source: supervisor.md, P1-aq.

## The evidence

**7. Why trust agent reviewers?**
Second reviewers agree on 259 of 263 pictures, and 123 of 126 anchor pictures got the same call as the round before.
They are Claude agents, so a human check is still owed before publication. Source: supervisor.md, P1-aq.

**8. Why not the automatic counter?**
It under-reads every version (Method A 299 automatic against 354 blind) and flatters repairs (repair twice +59
automatic, +14 blind, p 0.09). Only blind numbers are claimed. Source: supervisor.md, P1-ad and P1-aq.

**9. How stable is the best version across training seeds?**
Unknown yet. Seed 1 without repair reads 332 counts right and 545 contact against seed 0's 336 and 582 (automatic);
blind reads of seeds 1 and 2 are still running. Source: supervisor.md, 2 December 14:12.

**10. Does it generalise beyond the counts it was trained on?**
The contact rule does (0.946 of full training on 8 unseen count pairs, bar 0.9); counting does not (0 of 256 right
at 3 and 3 when trained on 1 and 1 only). Source: supervisor.md, P1-aa.

**11. How many joint scenes does it need?**
Unknown. The 1,500 and 3,000 scene runs are drawn but not counted. Source: supervisor.md, 2 December 14:12.

## The rivals

**12. How is this different from DCFM?**
DCFM composes attributes of one object across data silos, sees no example of its test combinations, retrains its
experts, and penalises the interaction to zero. Paper 1 composes separate objects that touch, trains on joint
examples, keeps experts frozen, and learns the interaction. A neighbour, not an extension or a fix. Source: DCFM
pages 2 to 9 (read); README section 4.

**13. Can you beat DCFM?**
Not compared. DCFM runs no CLEVR and its code is not public. The wider plan's first step puts our correction on
Colored MNIST beside DCFM-A's printed novel FID 11.41, as a mixed comparison. Source:
`plans/paper-1-clevr-touching/plans/02-widen-to-four-setups-and-dcfm.md`.

**14. Why not Composable Diffusion, SuperDiff or MCMC correctors?**
All were run on the 626: the plain sum (Composable Diffusion's rule) and SuperDiff meet on 0 of 626 (purple
blends); Langevin correctors were nulls or lowered counts (-41 and -62 of 384). Source: supervisor.md, P1-d, P1-ap.

**15. What about Bradley et al.'s CLEVR numbers?**
They test position-conditioned models on one colour at 128 by 128 (all 6 objects right in 97 of 100; Kmax 5 trained
on one object); our task is two colours that must touch at 64 by 64, so their numbers do not sit beside ours.
Projective composition explains our failure: exact composition needs disjoint factors, and touching objects are
not disjoint. Source: Bradley 2502.04549 p17, 2509.16447 Table 1 p3 (read).

**16. Is the novelty real given Correction Training (arXiv 2610.14136)?**
It trains a corrector over one frozen model. Paper 1's correction reads several separately trained experts, and
the two controls show reading them separately matters (161 and 230 against 266). Source: supervisor.md, P1-z;
`setup/paper-1-literature-review.md`.

## Limits and next

**17. What still fails?**
3-object counts (142 of 256 right), dropped or merged objects, faint ghost specks, 64 of 626 pairs drawn apart; strict
occlusion and shadows not measured; one 64 by 64 synthetic world. Source: README section 7.

**18. Will it work on real images or X-rays?**
Not shown. The X-ray step waits on a scorer reaching AUC 0.75 (the nodule detector reached 0.693). Source:
supervisor.md, X-ray entries; the wider plan, step 4.

## Questions for the owner

These would have been asked during the walk; the owner answers them before the meeting.

1. Which claim leads: "beats a joint model trained on the same joint data" (shown, blind) or "the contact rule
   transfers to unseen counts" (shown, automatic), which is closer to DCFM's question?
2. Should B442 best of 4 (514, 4.2 times compute) or B442 single try (442, 1.06 times) be the headline row?
3. Should the briefing present the Colored MNIST step as attacking DCFM's need to retrain experts, given the
   comparison is mixed in method, split and access?

## Numbers marked unknown, for the supervisor session ("🧭 PhD: Setup supervisor")

1. Compute multiple of the joint model with layout repair (an earlier figure prints 1.1x; no supervisor.md entry
   states it).
2. Blind counts right and red meets blue for the joint model alone, the paste, and the plain sum on the 626
   (only automatic reads exist: 311, 199 and 0 counts right).
3. Red meets blue by blind call for Method A single try, layout repair, centre head and preference fine-tune (the
   P1-ad round's contact calls were not used).
4. Compute multiple of the paste and of SuperDiff.
5. Blind counts of B442 training seeds 1 and 2 (P1-am).
6. Counts right at 1,500 and 3,000 joint scenes (scaling curve, drawn, not counted).
7. The share of pictures with faint ghost objects, and with merged objects, as separate categories.
8. The strict blind occlusion call (which object is in front) and any shadow measure.
9. Any FID for Paper 1 (no FID package in the project environment).
10. DCFM's FID sample count (not printed, p7) and its X-ray utility values (plot points only, Figure 9).
11. Diffusion-DPO's headline number (not in its abstract; the paper is not on the shelf).
