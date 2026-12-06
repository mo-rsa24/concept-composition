# Paper 1: getting the full result from 5 to 15 percent of the joint data

A brief for discussion with another assistant. It stands alone: it describes the system, the best
result so far, which parts of that result use joint data, what has already been tried and failed,
and the experiments now running. It ends with the questions we want answered.

Numbers come from the project's supervisor record (`artifacts/notes/progress/setup/supervisor.md`)
and the experiment designs (`review-experiment-designs.md` beside this file). The earlier brief,
`dynamics-and-shortcomings-summary.md`, covers what goes wrong at each sampling step.

## How to read the numbers

- **626 cases** is the evaluation set: scenes asking for k red and k blue objects (k = 1, 2 or 3)
  that touch. It is never used for tuning. **384 cases** is the tuning set.
- **Blind** means counted by reviewer agents on shuffled, unlabelled pictures, with renders of known
  answer mixed in as a check. Every claim below is blind unless it says otherwise.
- **Counts right**: both colours have the asked number of objects. **Contact**: a red and a blue
  object meet with no floor between them, by a strict rule.
- **KID** (kernel inception distance, times 1,000) is computed on DINOv2 features. Lower is closer to
  real pictures. Only comparisons inside this project mean anything.
- **Network calls per picture** counts every forward pass of every network, summed over all tries.
- Every verdict was judged against a pass mark written before its result existed.

## The system

Three frozen diffusion models (EDM2-xs, 64 by 64 pixels, about 124 million weights each) were each
trained on one concept alone, from about 30,000 single-colour renders: red objects, blue objects,
and an empty scene. Red and blue take a count label of 1, 2 or 3.

Composing them by adding their guesses of the clean picture (the plain sum, D_red + D_blue − D_empty,
which is Composable Diffusion's "AND") gets contact and counts badly wrong. A small learned network,
**the correction** (about 9.9 million weights, a convolutional network trained from scratch), reads
the noisy picture, the three experts' guesses, the noise level and the counts, and outputs what to
add to the plain sum. It has a second output, an object-centre map, trained beside it. It is trained
with the ordinary denoising loss on **6,546 rendered joint scenes** (728 more held out), with the
experts frozen.

The sampler runs 32 Heun steps from noise level 80 down to 0.002. At step 14 (noise level 3.8) a
counter reads the half-finished picture and pastes in or removes an object if a colour is wrong. At
step 18 (noise level 1.2) the smallest extra objects are removed, each kept out only if a four-step
look-ahead shows both colours at their asked counts.

The paper's claim: given two separately trained experts, a correction learned from **few** joint
pictures matches or beats a joint model trained on the same pictures. The motivating case is a
hospital with one model trained on disease A, another on disease B, and too few films showing both.
CLEVR is the controlled stand-in because the renderer gives exact counts, masks and contact.

## The best result so far, and how it was reached

Each row adds one change to the row above and was read blind on the 626.

| Version | What it adds | Counts right | Contact | KID | Calls per picture |
|---|---|---|---|---|---|
| One try, the paper's earlier method | correction applied twice per step, repairs at steps 14 and 18 | 520 | 546 | 695 | 356 |
| Four tries, picked | the late second application switched off, which removed oversaturated colour; four tries, keeping the first whose counts are right and objects touch | 593 | 611 | 402 | 1,424 |
| Plus autoguidance | on steps 23 to 31, guidance by weaker versions of the experts (weight 1.5) | 601 | 620 | 240 | 1,678 |
| **Plus a layout input (best version)** | the correction also receives two maps of where each red and blue object's centre should be, taken from a training scene | **617** | **615** | 176 | about 1,700 |

A joint model of the same size trained from scratch on the same 6,546 scenes, best of five tries:
counts right 607, contact 507, 333 calls per picture.

**Two limits on the best version.** In 250 of the 626 picked pictures, the nearest training scene
is the one the layout came from, so part of its gain may be copying. And it uses about five times
the joint model's network calls.

## Where joint data enters the best version

| Part | Trained or drawn from |
|---|---|
| The three experts | single-colour and empty renders only |
| The weaker models behind autoguidance | single-colour and empty renders only |
| The correction and its centre head | all 6,546 joint scenes |
| The layout input's fine-tune | all 6,546 joint scenes |
| The layouts given at sampling time | the training scenes' object centres |
| The learned counter used in the pick and the step-18 removal | rendered joint scenes from several packs (agreement with true counts 0.9988 on 3,273 held-out renders) |

**Our target:** counts right about 617 and contact about 615 of 626, with every joint-data part
above trained on only 5 to 15 percent of the scenes (about 330 to 980). Rendering new scenes is not
allowed, because that would be new joint data. The one small-data point we have: a correction
trained on 1,500 scenes reached contact 510 of 626 in one try.

## What has already been tried

| Tried | What happened |
|---|---|
| Object slots in the correction | counts +15 on the tuning set; its pass mark was +20 |
| A loss on object masks and depth order | counts +10, contact −13: failed |
| A loss weighted at object boundaries | counts −11, contact +14: failed on counts |
| Training three times longer with weight averaging | counts 281, contact 543 against a pass mark of 340 and 517: failed |
| Training on the sampler's own states (rollout training) | far below its control: counts 183, contact 205 |
| Input perturbation during training (Ning et al.) | failed its pass mark |
| A fine-tune with a discriminator | the discriminator never learned: held-out accuracy 0.50 |
| A head reading the experts' inner features, whose output gradient is the push | matched the correction trained from scratch, at full data |
| Langevin corrector steps | contact fell from 501 to 492 to 483 |
| Retrying steps 16 to 21 when a check at step 21 fails | counts 574 against four full tries' 594: failed |
| Applying the correction twice at one step on real noised scenes | worse than once from step 15 onwards |
| In an earlier project on Stable Diffusion XL: CLIP as a guide or shared space | CLIP ranked fused objects below real pairs but could not steer; its pushes were about 44,000 times too large |

## What is running now

| Experiment | Question |
|---|---|
| Layouts made by a rule | Do rule-placed centres (k red, k blue, one pair at touching distance, sizes measured from single-colour renders) keep the best version's result, so that sampling uses no joint scene? |
| The best version at 500 and 1,000 joint scenes | How far does it fall when the correction, the layout fine-tune and the counter see only that subset? |
| The same with augmentation | Do left–right flips and shifts of up to 3 pixels, with an input telling the network which was applied (set to none at sampling), recover the fall? |
| A correction started from a copy of the expert | At 500 scenes, does a trainable copy of the red expert's encoder joined by zero-initialised convolutions (ControlNet style) beat the correction trained from scratch? |
| The correction against a joint model at 100 and 500 scenes | One try each, no repairs: does the correction lead at small data? |
| The joint model given the same layout input | The fair rival for the layout gain |

## Limits on any proposal

- The experts stay frozen. Pictures are 64 by 64.
- No new rendered scenes. Transforms of the subset's own pictures are allowed.
- One experiment is a few to about 25 GPU-hours on an RTX 3090 or an RTX PRO 6000.
- Every comparison changes one thing and is judged blind against a pass mark set in advance.

## What we ask

1. Rank the methods from recent work (NeurIPS, ICML, ICLR, CVPR, ECCV, ICCV and the like) that let a
   conditional or corrective diffusion network learn from a few hundred examples, for this system.
2. Say which correction architecture should do best at 500 to 1,000 joint scenes, with its reason:
   from scratch, a copy of the expert (ControlNet style), low-rank adapters on the experts, a head on
   the experts' features, a transformer, or something else.
3. Say how the 30,000 single-colour renders or the experts themselves could stand in for joint data
   when training the correction, and why pasting single-colour objects into one scene would or would
   not help.
4. Name sampling-time methods that need no joint data and could make up a fall in counts or contact.
5. Name a way to count objects without joint data, to replace the learned counter.
6. Say what a reviewer would need to see before believing the small-data claim, including how the
   joint model should be set up as a fair rival at the same data size.

For each proposal give: the paper (title, venue, year, arXiv number), what it changes in the system
above, the effect you expect on counts right and contact, the cost in GPU-hours, the main risk, and
one experiment with a pass mark that would show it wrong. Mark any citation you are not sure of.
Say which proposals overlap with what has already been tried, and why yours would differ. A ranked
table of five to ten proposals, with the top three explained, is the answer we want.
