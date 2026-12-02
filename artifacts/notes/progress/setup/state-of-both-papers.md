# State of Paper 1 and Paper 2: the handoff for a new session

Read this first when starting a session about either paper or the chest X-ray version of Paper 1. It states what is
known as of 2026-12-02 (South Africa time), where every number lives, and what is still running. The running record
with every entry, bar and prediction is [the supervisor page](supervisor.md); the plain overviews are
[the Paper 1 summary](paper-1-executive-summary.md), [the Paper 2 summary](paper-2-executive-summary.md) and
[the X-ray version of Paper 1](xray-paper1-executive-summary.md). Pictures referred to below sit in
`artifacts/notes/progress/`.

## Paper 1: composing two separately trained image models (synthetic CLEVR scenes)

Two frozen EDM2 models at 64 by 64 pixels, one drawing only red objects and one only blue, each told how many
objects to draw (1 to 3), plus an empty-scene model subtracted. Method A adds a learned correction that reads all
three models' outputs. Test set: 626 scenes where a red and a blue object touch.

**Settled results** (blind count = reviewer agents counting shuffled, unlabelled pictures; second reviewers agree on
0.95 of calls):

| Result | Number | Source |
|---|---|---|
| Contact (red meets blue cleanly) | Method A 572 of 626; pasting 517; one model trained on the same joint scenes 522 | automatic read |
| Both counts right, blind | Method A 354; **layout repair 405**; **object-centre head 401**; preference training on counts 376; all beat Method A (paired p 0.00006, 0.0006, 0.012) | `/datasets/mmolefe/poe_repair_min/paper1/paper1-p1ad-blind-626/blind-read.json` |
| The automatic counter | under-reads every version (Method A 299 against 354 blind) and distorts gaps between versions; never let it pick and score the same thing | same |
| Reading the experts matters | the same network without the experts' outputs: both right 161 against 266 | P1-z, supervisor page |
| Contact transfers, counting does not | trained only on 1 red and 1 blue: contact 0.95 of full training on unseen count pairs; counts right 0 of 256 at 3 and 3 | P1-aa, `paper1-reuse-grid.png` |
| Composing loses objects | 178 of 327 count misses are cases where both models alone were right | failure split |
| Experts' data decides composition | experts trained on one centred object blend into one shape every time | centred-experts toy |
| Count adapters | the two models alone count right on 527 of 626 (from 411); inside the composition only +13 to +18 of 384; retraining the correction on adapted models made counts worse | P1-r, P1-ab, P1-ac |
| Nulls | classifier and discriminator guidance, Langevin correctors, count steering, where the correction's extra passes go | supervisor page |
| Self-attention in the correction | counts 323 (automatic), contact 560; no weight averaging; validation loss bottoms at update 23,000 | P1-k |

**Running or waiting (2 Dec):** object-centre head plus layout repair together on the 626 (automatic read: counts
433, contact 572; blind count still to do); object slots (one per asked object, ready about 01:30 on 3 Dec);
two-count correction and count guidance (screens on 2 Dec); "sees only the sum" control; scaling curve at 1,500
and 3,000 scenes; three times longer training with weight averaging (3 Dec). Not started: a global branch beside
the frozen correction (being built), depth and amodal supervision, scaling below 1,500 scenes, a blind call of which
object is in front. Every idea from the outside reviews by state: `paper1-ideas-by-state.png`.

**The pattern:** nudges and reweightings do not fix counts; explicit object-level steps do (layout repair, the
centre head).

## Paper 2: restoring two clear animals in one model (SDXL with CO3)

CO3, a training-free composition method (ICLR 2026), draws two clear animals on 26 of 48 test pictures. A rank-4
LoRA "dial" on sampling steps 6 to 16 is trained to fix identity. All verdicts are blind calls by reviewer agents
under a fixed rubric (rules version 4); the owner's own 60-picture human check is not yet called.

**Settled results:**

| Result | Number | Source |
|---|---|---|
| Fast automatic judges | none agrees with reviewers well enough (best disagrees on 0.20 of pictures) | Paper 2 summary |
| Oracle test | the dial learns identity on pairs it trained on (16 of 16) but not on new animals (9 to 10 of 16) | Paper 2 summary |
| SDXL drawing each species alone | 66 of 74 species drawable; not drawable: shrew, mole (rats), porpoise (beaked dolphin), buffalo (American bison), tapir, okapi, grouse, warthog | `/datasets/mmolefe/poe_repair_min/paper2/paper2-species-alone/drawable.json` |
| Varied animal pairs, blind kind calls | 263 of 456 two clear; reviewer agreement 0.88 on two clear or not | `paper2-varied-pairs/kind-sheet/calls/` |

**Running or waiting (2 Dec):** the DPO dial trained and drew its 64 held-out pictures; the DreamSync dial's pod
stopped before finishing (only an early checkpoint came back) and needs a rerun with a longer stop timer; Bounded
Attention, alone and on CO3, drew all 48 test pictures in three versions and its blind sheet of 144 pages is built
and waiting for reviewers. Every Paper 2 result is reported on drawable pairs and on the rest.

## The chest X-ray version of Paper 1

The plan is in [the X-ray summary](xray-paper1-executive-summary.md): compose a tuberculosis expert and a nodule
expert (LoRAs on RoentGen-v2, "no finding" subtracted) so a nodule does not go missing beside a second finding,
using Paper 1's correction plus its two working object-level steps (a nodule-location head, and mid-sampling layout
repair with a nodule detector). Open question raised there: tuberculosis can itself appear as nodules, so "nodule
with tuberculosis" may partly be one thing labelled twice; three alternatives are listed. The earlier X-ray plan is
in the X-ray project's own executive summary; the mapping picture is `paper1-applied-to-xray.png`.

## Compute and accounts

Cluster: biggpu job 98040 holds mscluster106 (two Quadro RTX 8000) until 4 Dec; bigbatch RTX 3090s (six jobs per
user) are full; the batch partition's RTX 3060s take sampling and reads. RunPod balance about $9.79; every pod stops
itself on a timer; launches go through `/datasets/mmolefe/poe_repair_min/runpod-batch2/relaunch.sh`. W&B project
`prime_lab/poe-repair-animals-compose`, runs grouped "count fixes", "novelty controls", "scaling curve",
"interaction reuse".
