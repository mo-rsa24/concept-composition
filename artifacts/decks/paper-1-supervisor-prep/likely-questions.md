# Paper 1: questions the supervisor is likely to ask

Each answer is short and names its source. `supervisor.md` means
`artifacts/notes/progress/setup/supervisor.md`; "blind" means reviewer agents counting shuffled, unlabelled
pictures; the 626 are the touching test cases. The full briefing is [the README](README.md).

## The current answers (7 to 8 December)

**A. How does it compare with the joint model?**
Close. On 626 unseen requests, read blind on one sheet with the same layout and picking rule: exact counts 617 against
612, red touches blue 614 against 624, both right 606 against 610. The joint model is slightly better at touching.
Source: supervisor.md, G-06 (paper1-g06-blind-626).

**B. Where do we win?**
On joint scenes needed. With 800 of 6,546 scenes (12 percent) ours gets 603 exact counts against 597 (+6, not
significant, p 0.21). With 1,300 (20 percent) 605 against 591 (+14, p 0.035). Those are each side's better recipe. Against the joint model's weaker recipe the gaps are +19 (603 against 584, p 0.006) and +18 (605 against 587, p 0.011). Every p is an exact one-sided McNemar test on paired requests. A second training seed is due Friday 11 December. Source: supervisor.md, 7 December 14:00 and 15:37; D30 reader line 81.

**C. What does it cost?**
About three times the network calls per picture: 1,681 against 530. Source: supervisor.md, G-06.

**D. Where does it fail?**
20 of 626 requests: 7 with too many objects, 2 with too few, 11 with right counts that do not touch (606 + 20 = 626).
On Coloured MNIST it loses: digit and colour both right 0.596 against 0.987 for the joint model and 0.380 for the plain
sum. The same comparison on CoInD's harder split (0.280 against 0.848) and on CelebA (0.189 against 0.814) was also lost. X-ray is not run. Source: supervisor.md, G-06, D44 to D46, 9 December 11:28.

**E. How does it differ from DCFM and CoInD?**
They combine attributes of one object (DCFM retrains its experts together; CoInD uses one model with an independence
term). Ours combines separate objects that touch, with frozen experts and a learned correction. Their printed numbers use
other settings and are not charted beside ours. DCFM (arXiv 2606.10153) has no public code, and its publication status
has no source yet. Source: field-table.md.

The answers below were written on 2 December for earlier versions of the method (best 442 of 626 in one try); read them as
the history, and use A to E for the current numbers.

## The eight questions of 9 December, with the figure that answers each

Each answer is short; the picture and the facts are linked. Facts and sources: [the facts sheet](facts-new-work.md).

**1. What happened to the LoRA idea?** It stopped on 26 November because composition on cats and dogs could not be measured, and moved to CLEVR where counts are exact. It lives on in Paper 2's dials and D49. Picture: [the before and after](figures/q1-lora-before-after.png).

**2. How is the correction trained?** The three experts are frozen; only the correction learns, so that sum plus correction recovers the clean scene. Picture: [the training card](figures/q2-training-overview.png).

**3. What is different?** Others push the interaction to zero or add back a whole joint model; we keep the experts frozen and learn only the interaction. Picture: [the five methods](figures/q3-what-is-different.png).

**4. Other papers, and who do we compare against?** On our task we run the rivals; on theirs we run our method in their setup. The like-for-like comparisons were run and lost (Coloured MNIST, CoInD's split, CelebA). Pictures: [the map](figures/q4-prior-work.png) and [the outside results](figures/outside-benchmarks.png).

**5. What is the significance?** With scarce joint data ours counts better than the joint model; with all the data it ties; outside CLEVR it loses. A second seed lands Friday. Picture: [the bars](figures/q5-significance.png).

**6. The split, the source and the size?** We render the scenes; 7,274 joint scenes (6,546 train, 728 held out); requests 384 tuning, 626 test, 647 sealed, 256 reserved. Picture: [the data split](figures/q6-data-split.png).

**7. Where does this leave X-rays?** Not in Paper 1's claim; the both-findings scorer passes 159 of 1,061 real films, so it blocks. Picture: [the path](figures/q7-xray-status.png).

**8. The objective and the loss?** The squared error of sum plus correction against the clean scene, weighted by the noise level, with EDM2's learned uncertainty. Picture: [the build-up](figures/q8-loss-derivation.png).

**Questions about DCFM and CFGComposer.** DCFM: [the one-page picture](figures/dcfm-overview.png), [what goes in and out](figures/dcfm-shapes.png), [how labels reach the network](figures/label-to-network.png). CFGComposer: [the overview](figures/cfgcomposer-regime.png). The slides are in [the DCFM section](slides/backup-dcfm.md) and [the CFGComposer section](slides/backup-cfgcomposer.md).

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

**3a. The plain sum does not sample from the product. Do you use a Langevin sampler?**
No. The method samples with the deterministic Heun sampler (32 steps). Adding the denoisers at each noise level is
not the denoiser of the noised product (Du et al., Reduce, Reuse, Recycle). The correction's training target is the
clean joint scene minus the plain sum, so a perfectly trained correction applied once would give the joint data's
denoiser at every noise level: the sampling gap and the missing interaction are folded into one learned term
(applying it twice goes beyond that argument). Langevin steps were tried and did not help on CLEVR: on the plain sum
(20 steps) 0 of the first 66 touching seeds meet; Method A on 1,599 scenes with 5 steps 492 of 626 meet against 501
without (automatic); on B442's corrected score 236 and 215 counts right of 384 tuning cases against 277 (automatic).
On the squares toy the corrector did help the learned term (0.895 to 0.996 clean touching pairs) and not the plain
sum (0.000). Source: supervisor.md, 27 November 21:35, 22:50, 28 November 06:15, 2 December 05:27.

**3b. Is the Langevin corrector used in training? Is the learned term the interaction alone?**
No and no. Training never runs a sampler: it noises a clean joint scene directly and applies the correction once
(`paper1_interaction.py`, `training_loss`), so every Langevin result above is at sampling only. The correction's
target is the joint guess minus the plain sum, which holds the sampling gap and the missing interaction together;
no run separates them. On the squares toy the exact plain sum stays at 0.141, 0.121, 0.113 clean touching pairs at
0, 5, 20 corrector steps while the exact joint reads 1.000, which points at the interaction there (unadjusted
Langevin, toy only). Source: supervisor.md, 27 November 21:35.

The split has since been computed exactly on the 16 by 16 squares toy (P1-bg, [figure](figures/zoom-3c-exact-toy-split.png)):
the sampling gap is zero (at most 8e-13 per pixel) and the whole correction is interaction, because red lives only in
the R channel and blue only in B on a black canvas, and with the empty model set to the experts' own width. At twice
that width the split changes strongly. It does not size the gap on CLEVR, where the experts share channels, floor,
light and shadows. Source: supervisor.md, 3 December 08:48.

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
4. The briefing calls the learned term "the interaction" (section 4 table). It also holds the sampling gap. Say
   "the missing part" instead, or run something that separates the two?

5. Can the sampling gap be fixed on its own (CO3 or another corrector) so the correction learns only the
   interaction? Sent to the supervisor session, 3 December.
6. What is the smallest joint training set that teaches the interaction (50, 100, 1,000 diverse scenes)? So far,
   automatic counter, Method A twice per step: 1,500 / 3,000 / 7,274 scenes give 213 / 301 / 299 counts right and
   510 / 534 / 572 red meets blue of 626 (supervisor.md, 3 December 06:58). Sent to the supervisor session.
7. Counts are the open problem: publish with best of 4, or improve them (e.g. a count adapter)? Sent to the
   supervisor session.

Supervisor session's answers, 3 December (proposals; nothing launched, each waits for the owner's yes and a bar):
- 5: preferred control is an exact toy (experts as Gaussian mixtures over object templates, empty model a single
  Gaussian), where sampling gap and interaction are computed in closed form with no training, on CPU. The CLEVR run
  on apart scenes is read one-sidedly: apart data teaches sampling gap plus exclusion, so "touching cases stay
  purple" is informative and "purple gone" is not; read contact and the correction's size inside against outside the
  overlap pixels per noise level.
- 6: extend the curve to 50, 100, 200, 500 and 1,000 touching scenes, correction against a joint model at each size.
- 7: count adapters raised the experts' own count (411 to 527 of 626 both right alone, automatic) but gave +13 to
  +18 of 384 inside the composition (P1-ab, inconclusive). Next: bigger experts, else report best of 4 with compute.
- Seeds: 442 is seed 0 of three; seeds 1 and 2 read 430 and 384 automatic with repair, blind count not run.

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
