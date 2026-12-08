# Paper 1: where the results stand, 8 December 2026

A plain overview for an outside reviewer who has read the earlier "dynamics and shortcomings" summary. It covers what
the experiments since then found, what Paper 1 can now claim, what it cannot, and what is still running. Every number is
from a blind round (reviewer agents calling pictures without knowing which method drew them) unless it says otherwise.

## The setup, in one paragraph

CLEVR scenes at 64 by 64 pixels with k red and k blue objects (k from 1 to 3) and at least one red object touching a blue
one. Two diffusion experts (EDM2, about 124 million weights each), one trained only on red scenes and one only on blue,
are composed by adding their predictions (the "plain sum", a product of experts). A small network, **the correction**,
is trained on joint scenes to add what the plain sum misses. The **best recipe** adds a layout (where each object's
centre goes, now drawn by a simple rule from single-colour scenes, so no joint scene is needed at drawing time), four
tries per case picked by a learned counter, a repair at step 14, removal of extra objects at step 18, and guidance from
weaker copies of the experts. The rival is **a single joint model** trained on joint scenes. Scores are counts right
and contact (a red object touching a blue one) out of 626 test cases.

## The headline

**With 12 to 20 percent of the joint data, the composed experts plus the correction count objects more accurately than
a joint model trained on the same data, draw contact as well, and copy no training scenes. With all the joint data, they
do not beat the joint model.**

## What holds

| Finding | Numbers | Run |
|---|---|---|
| The best recipe scores about 98 percent | counts 614, contact 621 of 626 | D15 |
| It holds on fresh cases never used for tuning | within about 1 point on 647 sealed cases | D23 |
| It is stable across training seeds | counts vary by 5, contact by 7 across three seeds | D26 |
| No joint scene is needed at drawing time | rule-made layouts score the same as layouts copied from real scenes | D15 |
| **About 20 percent of the joint data reaches the full-data result** | 1,300 joint scenes: counts 609, contact 618 (full data: 613, 620). 800 scenes: 602, 623 | D14 |
| **It counts better than a joint model on the same scenes** | counts +19 at 800 scenes (p 0.006), +18 at 1,300 (p 0.011); contact level | D30 |
| Neither method copies training scenes at these sizes | at most 1 near-copy per 626 pictures | D14, D30 |

Two caveats on the D30 result. The two wins are the pairings where the joint model used its weaker training recipe;
each side's best recipe against the other's gives +14 at 1,300 scenes (p 0.035) and +6 at 800 (not significant). And the
joint model's variation across training seeds is not yet measured. A second training seed for both sides (D30c) is
running to settle this.

## What did not hold

| Claim | What happened | Run |
|---|---|---|
| Beating the joint model with all the joint data | given the same layout and pick, the joint model ties or wins (contact 624 against 614) at a fifth of the compute | EXP-G-06, D24 |
| The earlier small-data win (100 scenes) | it came from scoring the joint model at its earliest checkpoint; trained longer it scores far higher, **but by copying its training scenes** (375 of 384 pictures) | D5, D5b |
| Coloured MNIST, unseen digit-colour pairs | joint model 98.7 percent both right, correction 59.6, plain sum 38.0. A joint model generalises colour almost perfectly, so this benchmark does not reward composition | D44 |
| Picture quality | the joint model's pictures are closer to real ones (KID 182 to 429 against our 447 to 599 at small data). Our pictures look matte and lose specular highlights. This is reported as a limit and moved to Paper 2, which adds an "appearance dial" | D30, owner's decision |
| A counter that saw no joint scene | keeps counts but loses 10 contacts | D20 |
| The frozen experts counting by themselves | they call nearly every picture "3" | D32 |
| Composition with no correction (region weights, scoped inputs) | draws almost nothing; pasting single-colour pictures together does better | D33, D38 |

## Why plain composition fails: what we measured

1. **Each expert's count label is scene-wide.** Telling the red expert "3" instead of "1" changes its output on blue
   objects 2.7 times as much as on red ones (the blue expert: 1.6 times). The label reshapes every object in the
   picture, not only its own colour's (D42).
2. **The experts' count guess sits near 3** for any mix of colours (D37).
3. **The correction acts near the touching objects** at every step: its energy within 3 pixels of contact is 8 times
   the even-spread share early and 14 times late (D35). It favours seams over other object edges about twofold (D35b).
4. **The correction's strongest internal features each own a colour.** Switching off one removes blue objects in 142 of
   256 pictures; another removes red in 186. No feature sits at the seam (D36). Restoring one feature in a single
   object's region brings that object back, but the effect spreads (D41).
5. **The correction draws contact partly by itself.** Moving the touching pair 2.5 pixels apart keeps 88 percent of its
   contact; the joint model given layouts keeps 93 percent. The layout carries most of the contact for both (D25).

## Still running (results by Friday 11 December)

| Run | Question | Why it matters |
|---|---|---|
| D30c | do the counting leads at 800 and 1,300 scenes survive a second training seed on both sides? | decides whether the headline is robust |
| D31 | 3 red with 3 blue held out of all joint training: does composition beat the joint model on a pair it never saw? | the case composition is built for |
| D46 | CelebA with "smiling man" held out, against CoInD's published split | a real-image unseen-combination benchmark |
| D44b, D44c | Coloured MNIST with our recipe's transferable parts, and on CoInD's harder 19-of-100 split | fair comparison with CoInD's printed 52.4 percent |
| D48 | does a Langevin corrector rescue the correction's digit errors on Coloured MNIST? | separates "the corrected product is wrong" from "it is under-sampled" |

A node failure on the cluster at 09:43 UTC on 8 December stopped these mid-run; all were restarted from saved state.

## Questions for the outside reviewer

1. Is "composed experts count better than a joint model at 12 to 20 percent of the joint data, without copying" a
   publishable claim on CLEVR alone, and what would a reviewer demand beyond D30c's second seed?
2. The count label being scene-wide (finding 1) suggests conditioning each object separately instead of one count per
   scene. Next on the list: fine-tuning each expert with a small adapter on the same few joint scenes, labelled
   inclusively (the red expert sees "2 red" scenes that also contain blue objects), then running the best recipe. Does
   that design keep the data claim clean, and what is its strongest objection?
3. Given that the joint model wins at full data and on Coloured MNIST, which framing is most honest: a data-efficiency
   paper, a mechanism paper on why products of count-conditioned experts fail, or both?
