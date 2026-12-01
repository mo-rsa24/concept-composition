# Paper 2 in brief: restoring plurality in one model

Numbers are from the project's own reads up to 2026-12-01; each names its source file.

A self-contained summary for discussing Paper 2 with other people or assistants. It says what the paper is after, what has been tried, what worked, what did not, who the rivals are, and what might be new. The questions at the end are the ones worth an outside opinion.

**How sources are cited.** "Supervisor, 2026-11-29 18:35" means the entry with that date and time (UTC, cluster clock) in `artifacts/notes/progress/setup/supervisor.md`, the running record of every run. Paths starting `/datasets/` are output files on the cluster's data disk. Paths starting with a project folder (`1-lora-correction/`, `2-classifier-guidance/`, `3-understanding-compositionality/`) are finding files in this repository.

## Words this uses

| Word | What it means here |
|---|---|
| Two clear | a picture showing one clear, whole animal of each asked kind and nothing else that breaks the rules (the success call) |
| CO3 | a published training-free way to compose two prompts on SDXL (arXiv 2509.25940, ICLR 2026); the base Paper 2 builds on |
| Plain product | the standard product of experts: SDXL's prediction for "a cat" combined with its prediction for "a dog", step by step |
| Joint prompt | one sentence naming both, "a cat and a dog", given to SDXL directly |
| The dial | a small low-rank adapter (rank-4 LoRA) added to SDXL, with a strength knob; at strength 0 the picture is exactly CO3's |
| Blind calls | each picture shown alone on a page under a random letter name, with no hint of which method drew it, and called against a fixed written rubric |
| Reviewers | fresh Claude agents, each opening only the rubric and its own pages; two reviewers call every picture and a third settles disagreements. The owner's own 60-picture sheet is the human check |
| Rules version 4 | the current rubric; earlier versions were tightened where reviewers disagreed (below) |
| Look-alike pair | two animals from the same taxonomic order (lion and tiger, hawk and osprey); "unlike" pairs are from different orders |
| Test pairs, ceiling pairs | in the dial's blind tests, 16 look-alike pairs the dial never trained on (test), and 16 look-alike pairs it did train on (ceiling, the best case) |
| Repairs and breaks | on the same pair and seed, a picture wrong under CO3 and right with the dial is a repair; right under CO3 and wrong with the dial is a break |

## The bigger picture: two papers, one question

The PhD asks one question from two sides: **when two concepts are composed in a diffusion model, what is missing, and can it be learned?**

- **Paper 1** composes two models trained apart (a red-object model and a blue-object model). Neither ever saw the other, so the interaction between them has to be learned from scratch.
- **Paper 2** works inside one large model, Stable Diffusion XL (SDXL), which has seen both concepts together in its training data. Yet when the two concepts are composed, it still fuses them. Paper 2 asks how to restore the *plurality* (two separate things) that the model already knows how to draw.

Both rest on the same earlier finding: composition drops a specific correction, and adding it back is what makes two things appear.

## Objective

Make SDXL reliably draw two different subjects in one picture, each clearly itself, when asked for both. Start with animals, because the failures are easy to see and hard to fix, with look-alike pairs on purpose. Then extend to animal and object pairs, object pairs, and colour binding ("a red cup and a blue bench"). The longer plan is several dials (identity, binding, count, relation) that can be stacked; identity is the first.

## The problem

Ask for two animals and the plain product usually draws **one**. CO3 does much better, but still fails on about half the pictures, and the failures come in kinds. These are the kinds of rules version 4 (counts from `/datasets/mmolefe/poe_repair_min/paper2/paper2-label-set/counts.txt`, 1,552 blind-settled pictures pooled from many methods, so the counts show which failures occur across all of them):

| Kind | What the picture shows | Settled pictures | Reviewers agree |
|---|---|---:|---:|
| Two clear | one clear animal of each kind | 552 | 0.95 |
| Hybrid | one body mixing both animals | 302 | 0.91 |
| Extra subject | a third animal appears | 293 | 0.94 |
| Borrowed part | each body is one animal, but one carries the other's ears, coat, stripes or beak | 135 | 0.88 |
| Two of one kind | two cats, no dog | 102 | 0.87 |
| Wrong species | a close relative instead (a coyote for a fox, an eagle for a condor) | 82 | 0.84 |
| Other | mostly a single animal | 86 | 0.90 |

**Baseline numbers.** Rows on the same pairs are a fair comparison; rows on different pairs are not, and are marked.

| Method | Pairs and seeds | Two clear | Source |
|---|---|---|---|
| Plain product | 8 new look-alike pairs, 8 seeds each | **0 of 64** (52 a single animal, 12 hybrid) | `labelled-set.csv`, source `new-plain`; supervisor, 2026-11-29 11:50 |
| CO3 | the same 8 pairs | **37 of 68** | `labelled-set.csv`, source `new-co3` |
| CO3 | 16 look-alike test pairs, 3 seeds | 26 of 48 | supervisor, 2026-11-29 18:35 |
| CO3 | 16 look-alike ceiling pairs, 3 seeds | 22 of 48 (14 hybrids) | supervisor, 2026-11-29 18:35 |
| CO3 | the labelled set's fully called sources, 497 pictures over 20 pairs | 55%; look-alike pairs 56%, unlike pairs 54% | supervisor, 2026-11-29 11:50 |
| Joint prompt | 11 other pairs (different pairs, not matched) | 42 of 161, with 47 drawing an extra animal | `labelled-set.csv`, source `joint` |
| Cat and dog only, 128 seeds, an automatic animal counter then by eye | plain product 0 and 0; joint prompt 57 and 69; CO3 89 and 101 | | `2-classifier-guidance/report/classifier-guided-poe/how-close-the-kept-push-comes-to-the-joint-prompt.md` |

CO3 fails differently by pair type: on look-alike pairs mostly by borrowed coats and one species drawn twice, on unlike pairs mostly by hybrids and extra animals (supervisor, 2026-11-29 11:50).

## Where Paper 2 comes from: the LoRA-correction work (the ICLR paper)

| Finding | The number | File |
|---|---|---|
| The missing piece is a measurable correction. Subtract the plain product's prediction from the joint prompt's, step by step; adding the difference back makes the pair compose | compose rate (share of renders an animal counter calls two animals) from 3% to 94% as the correction is added, while two controls of the same size pointing elsewhere stay at or below 6% | `1-lora-correction/artifacts/plans/completed/03-does-the-correction-cause-composition/review/03-more-correction-more-composition.md` |
| It acts early | added only in steps 0 to 10 of 50 it composes, although the correction is about 2.7 times larger later (steps 20 to 40) | `.../review/05-when-in-the-run-it-matters.md` (same folder) |
| The same story holds read other ways | two image-side checks agree; two language-side checks come back null | `1-lora-correction/plans/03-does-the-correction-cause-composition/review/06-the-same-story-from-three-sides.md` |
| A small adapter can learn it | a pooled LoRA composes the held-out pair cat and dog on 7 of 8 seeds (plain product 0 of 8); limiting it to steps 0 to 9 never reaches the full count | `3-understanding-compositionality/report/does-training-longer-help-the-pooled-lora/which-checkpoint-composes-best-and-does-more-correction-help.md` |
| Training longer does not help | past the best checkpoint the held-out renders go grey and soft while the adapter's weights keep growing (rank 8: weight norm 35.9 at 10,000 steps, 73.2 at 200,000) | `.../does-training-longer-keep-improving-the-held-out-fix.md` (same folder) |
| It carries to new pairs by the animal counter, less well by eye | 58 of 64 held-out pictures (0.906) against 80 of 88 on training pairs; by eye only 3 of cat and dog's 8 show a clear cat beside a clear dog, because the counter cannot tell a cat from a dog | `1-lora-correction/plans/04-does-the-fix-reach-unseen-pairs/review/03-does-one-pooled-fix-transfer-at-all.md` |
| The held-out gap is a property of the pair | fit to the target 0.97 (cosine) on training pairs and 0.80 on new ones; on its own trajectory 0.82, so drift is ruled out; pairs of two seen words in a new pairing fit 0.84, no better than unseen words | `1-lora-correction/report/does-the-fix-reach-unseen-pairs/is-the-held-out-gap-a-fit-a-drift-or-a-pair-problem.md` |
| Cheaper fixes do not replace it | twelve alternatives (correctors, a model with no CLIP, SuperDiff, selection and search over noise): ten null or inconclusive; the two that worked spent 16 or more draws per seed and did not pass the correction | `report/00-INDEX.md`, rung 7, and the files it lists |
| It costs picture quality | eight render-time fixes tried; an edge measure passes two, the pictures do not improve | `1-lora-correction/report/is-the-gap-the-samplers-or-the-models/does-any-render-time-fix-recover-picture-quality.md` |

Paper 2 carries these forward. The fix should act early, be a small adapter, be judged by careful calls (the animal counter overstates success), and be tested on pairs it never trained on.

## Hypothesis

A rank-4 dial added to SDXL with CO3, acting only on the early steps where identity is decided, can be trained to turn fused failures into two clear subjects, including for pairs it never saw, if it is given a training signal that actually tells good pictures from bad ones.

## Method

- **Base:** SDXL 1.0 with the fp16-fix VAE, sampled with CO3's own 50-step sampler and its corrector on steps 0 to 5. Frozen.
- **The dial:** rank 4 on all 560 attention projections, up-projection starting at zero, active on steps 6 to 16 of 50 (the first dial used steps 40 to 50; see below). A **closeness term** pulls the dial's predictions toward the frozen model's on 8 single-animal and 8 unlike-pair prompts, so it does not repaint the whole picture.
- **Training signals tried, in order:**
  1. **Reward gradient:** a judge's score of the finished picture, back-propagated into the dial.
  2. **A distilled judge:** a fast judge fitted to reviewer labels, to stand in for the reviewers. Never got good enough to train on.
  3. **Preference learning (Diffusion-DPO):** reviewers pick the better of two pictures of the same pair and seed, and the dial learns to prefer the picked one. No judge needed. Settings: β 5,000 (the paper's SDXL value), learning rate 1e-4, 1,000 updates.
- **A random dial** of the same weight size and window is always drawn beside the real one, to rule out "any change helps".

## Data

- **Animal pairs:** the dial's training pool is 42 animal pairs (17 look-alike, 25 unlike) for the preference route; the blind tests use 16 look-alike test pairs never trained on and 16 look-alike ceiling pairs that were (supervisor, 2026-11-29 17:55; `2-classifier-guidance/scripts/paper2/paper2_first_checks.py`).
- **The labelled set:** 1,552 blind-settled pictures over ten batches, split by pair into 11 choosing pairs and 19 test pairs, every kind with 40 test pictures and 10 sealed (`counts.txt` above; supervisor, 2026-11-27 07:26).
- **The rubric, tightened where reviewers split:** version 2 narrowed borrowed part to "a named part of the other species clearly visible"; version 3 added "a coat never makes a body mixed, only its shape does"; version 4 set that bodies a reviewer can name at a glance count, and a close relative is a different species (supervisor, 2026-11-27 02:53 to 05:14). The bars never moved.
- **Reviewer agreement:** 0.84 to 0.95 per kind on the labelled set; 207 of 240 (0.86) and 203 of 240 (0.85) on the two dial tests; 86 of 112 (0.77) on the identity-lock branches (supervisor, 2026-11-28 07:45, 2026-11-29 18:35 and 13:20). This is the ceiling any fast judge could reach. Cost: about 3,500 tokens per picture per reviewer (supervisor, 2026-11-27 02:53).
- **A broadened pool** of 2,020 pages mixing animal pairs, animal and object, object and object, and colour pairs, with a fifth of animals, a fifth of objects and two colours held out; 300 labelled (supervisor, 2026-11-29 12:20 and 22:45).
- **The owner's 60:** a sheet of 60 labelled pictures, 10 per kind, built for the owner to call as the human check (supervisor, 2026-11-27 07:26). No owner calls on it are recorded on the supervisor page.

## How results are read

- **Two clear:** the share of 48 test pictures (16 test pairs, 3 seeds) that blind reviewers call two clear. The bar, fixed before any dial ran: a lead over CO3 of at least 0.20 is yes, 0.05 or less is no, between is inconclusive, with a one-sided McNemar test at p 0.05 (supervisor, 2026-11-27 13:35).
- **Repairs against breaks** on identical seeds.
- **The random dial** must not match the real one.
- **Pixel change** against CO3 at the same seed (mean absolute difference in grey levels of 255) checks only that the dial acts at all. For scale, two different CO3 seeds differ by 58.9.
- **Preference accuracy:** the share of good-against-failed pairs where the dial gives the good picture the higher implicit reward.

## Everything we tried

**Before the dial: a checker's push on SDXL** (the classifier-guidance work in `2-classifier-guidance/report/`)

| Experiment | What it changed | Result | What it taught |
|---|---|---|---|
| Early checker push | a small checker's gradient added to the plain product on steps 0 to 15 of 50 | two separate animals on 28 of 32 cat and dog seeds, against 1 of 32 for the plain product and for a random push (`classifier-guided-poe/does-an-early-push-separate-the-cat-and-dog.md`) | an early push makes two bodies |
| A second push to name each body | four designs to decide which body becomes the cat | none raised the clean cat-and-dog count past the early push; the usual miss is a borrowed face or two of one kind (`.../can-a-second-push-name-each-animal.md`) | making two bodies is easier than making them the right animals |
| The push on other pairs | the cat and dog checker on new pairs | typewriter and cactus 14 of 16; lion and meerkat 6 of 16 (`.../does-the-early-push-carry-to-other-pairs.md`) | carries partly |
| The kept push on 128 cat and dog seeds | the best push against the joint prompt and CO3 | push 35 by the counter, 54 by eye; joint prompt 57 and 69; CO3 89 and 101 (`.../how-close-the-kept-push-comes-to-the-joint-prompt.md`) | CO3 is the stronger base |
| The kept push added to CO3 | 12 pairs, 8 seeds | 7 faithful of 96 against CO3's 11 and a random push's 12: null (`the-method-search/does-adding-the-kept-push-to-co3-beat-co3-alone.md`) | the push adds nothing on top of CO3 |
| Each subject its own region | the right box per animal, drawn alone for 15 of 50 steps | a clear cat beside a clear dog on 8 of 8, all damaged cut-outs on flat grey; the region's prompt decides the species (`the-method-search/does-giving-each-subject-its-own-region-fix-identity.md`) | layout fixes plurality; names still have to come from the prompt |

**Judges: can a fast scorer stand in for the reviewers?** The first bar: agree with the settled kind on 216 of the 240 test-pair pictures (supervisor, 2026-11-27 08:27 to 11:10).

| Judge | Result | Source |
|---|---|---|
| Qwen3-VL-8B, a vision-language model asked about each body | 102 of 240 | supervisor, 2026-11-27 08:27 |
| CLIP, naming each body crop | 90 of 240 | same |
| The project's older species judge | 63 of 240 | same |
| An ImageNet classifier | 57 of 240 | same |
| Detect-and-Compare (DINOv2 against Wikimedia reference photos, after MuDI) | failed its wiring check: named 8 of 64 single cats as cats (bar 62) | supervisor, 2026-11-27 18:59 |
| DreamSim against SDXL's own single-species pictures | 96 of 240 (exploratory) | supervisor, 2026-11-27 10:06 |
| BioCLIP | 70 of 240 (exploratory) | same |
| A trained head on frozen CLIP features (136,102 weights) | 75 of 240; 121 when trained on a wider pool that saw other seeds of the test pairs (exploratory) | supervisor, 2026-11-27 11:10 |
| VQAScore (CLIP-FlanT5-XL) and atomic questions ("is there a hawk") | 125 to 137 of 240 against a bar of 200; calling everything "not two clear" also gets 125 | supervisor, 2026-11-29 14:00 |
| Nine steering candidates, bar: disagree with blind calls on two clear or not on at most 1 in 10 of 1,828 pictures from held-out pairs | Qwen3-VL-8B given rules version 4: 0.248; eight feature-based judges 0.20 to 0.43, best 0.198 (boosted trees on per-body species-name scores from three CLIP-family models); calling everything "not two clear": 0.387 | supervisor, 2026-11-29 12:10; `/datasets/mmolefe/poe_repair_min/paper2/paper2-judge-steer/fit/report.json` |
| A judge distilled from 300 reviewer labels (CLIP ViT-L/14 and DINOv2-large features) | two-clear disagreement about 0.30 at 75, 150, 225 and 300 labels: flat; extrapolates to 0.26 to 0.29 at all 2,020 | supervisor, 2026-11-29 23:18 |
| Best of a pair's pictures, picked by the trained head | two clear in 0.556 of 27 unseen pairs against 0.407 for a random pick: a gain of 0.148 against a bar of 0.10 (95% interval 0.049 to 0.252) | supervisor, 2026-11-29 12:15 |

What the trained head gets wrong, seen on the pictures: it counts two bodies but cannot name the species. It calls a lynx beside a second lynx (ocelot asked) two clear, and calls clean hawk and osprey, lion and tiger "hybrid" or "borrowed part". Its hard calls are no better than calling everything two clear (113 against 115 of 240), but its score ranks pictures usefully (AUC 0.82) (supervisor, 2026-11-29 11:30 and 11:50).

**The dial**

| Experiment | What it changed | Result | What it taught |
|---|---|---|---|
| First identity dial | reward gradient from the trained head, window steps 40 to 50 (where the head's half-drawn calls best match its finished calls), 1,000 steps | blind lead over CO3 +0.0625 (3 repairs, 0 breaks, p 0.125): inconclusive. Median pixel change 0.75 grey levels; the random dial changed the kind on 5 of 48, the dial on 6 (supervisor, 2026-11-28 07:45; 2026-11-29 11:50 and 12:15) | the window chose steps where nothing changes any more |
| Early window, pixel read | the same dial at steps 6 to 16 | median pixel change 3.3 at 250 updates, 7.1 at 500, 10.8 at 1,000 (bar above 10) against 0.75 for the late window (supervisor, 2026-11-29 13:30) | early, the dial moves pictures |
| Early window, blind test | the same blind test as the first dial | **two clear 22 of 48 against CO3's 26 and the random dial's 27; 3 repairs, 7 breaks; p 0.945: no.** The judge it climbed disagrees with blind calls on 0.556 of pictures (supervisor, 2026-11-29 18:35) | the dial learned what the judge likes; the reward-gradient route is closed until a judge agrees with the reviewers |
| Preference pilot | Diffusion-DPO on 128 settled picks (from 202 pages of two branches of one picture split at step 6) | picks informative (128 of 202 non-ties; a second reviewer matched 33 of 40, opposite on none); pixel change 50.8, but **the dial repainted pictures as saturated flat poster art**, and on camel and llama turned the llama into a second camel (supervisor, 2026-11-29 21:20; 2026-11-30 05:00) | picks that differ in style as well as identity teach style |
| **Oracle test** | 32 hand-checked pairs, same pair, seed and branch step, one two clear and one a failure kind (34 kept of 49 checked by eye); 16 train from 8 animal pairs, 16 held out from 14 others; closeness weight ten times higher (13,874) | **preference accuracy 1.0 on training pairs (bar 0.9: met); 0.625, 0.625 and 0.5625 on held-out pairs at 250, 500 and 1,000 updates (bar 0.7: not met)**; the frozen model alone 0.375. Style held: composition, poses and colours stay CO3's (median change 35.5) (supervisor, 2026-11-30 09:10 and 09:20) | the dial and objective can learn identity; 16 pairs from 8 animal pairs do not carry to new animals |
| Dial probe D5, which turned the oracle dial's strength to 0, 0.5, 1, 2 and 3 | no training, sampling only | CO3 already drew two clear on 11 of 15 training drawings, so only 4 could show a move; 2 moved toward the good picture (a langur-faced bird became a clear monkey at 0.5; a badger-faced bird became a woodpecker by 1). On held-out pairs none of 16 improved before style broke, and 5 of 16 moved toward a failed kind (bear and heron lost the heron to a second bear). Style holds at 0.5, paintings flatten to vector art at 0.5 to 1, line drawings at 2, blank or scribbles at 3 (supervisor, 2026-11-30 13:44; sheets in `/datasets/mmolefe/poe_repair_min/dial-probes/d5/sheets/`) | the dial carries an identity push only on pairs it saw |

**Measurements that shaped the design**

| Measurement | Result | Source |
|---|---|---|
| When identity locks during CO3 sampling: restart from step 0, 5, 10, 15, 20, 30, 40 twice with fresh noise, on 20 pairs and 2 seeds, blind-called | the two restarts get the same kind 0.40, 0.60, 0.75, 0.725, 0.725, 0.775, 0.80 of the time; median pixel difference between them 59, 45, 29, 20, 16, 10, 8. Reviewers themselves agree only 0.77, so the pre-set bar of 0.8 places the lock at step 40, while agreement reaches the reviewers' ceiling by step 10. The step 10 reading was put to the owner as board question 128; no answer is recorded | supervisor, 2026-11-29 13:20 |
| Does SDXL know each species alone? | not measured: 42 of the 61 test species had no single render; 336 were drawn and never blind-called. Reviewers wrote "no ocelot", "no porpoise", "not a baboon" on every seed of those pairs | supervisor, 2026-11-29 11:50 and 13:30 |
| Dial miniature: 16 by 16 squares and diamonds, four dial kinds (identity, binding, count, relation) each trained alone | none steers: success at strength 1 against a bar of 0.85 was identity 0.16 and 0.30, binding 0.60 and 0.00, count 0.45 and 0.17, relation 0.51 and 0.22 (plain toy model, then a toy CO3); interference 0.04 or less, so stacking could not be tested. The toy CO3 base itself drew one colour twice on 287 of its 293 misses, the toy version of two cats and no dog | supervisor, 2026-11-28 06:15; 2026-11-29 09:50 and 12:10 |

## Where things look good

- **Blind calling works.** After four rubric versions, every failure kind has reviewer agreement of 0.84 or more, and two clear against borrowed part 0.98.
- **The dial and preference loss can learn identity.** On 16 verified pairs it prefers the good picture every time, and with the stronger closeness term it keeps CO3's style.
- **The early window acts.** Moving the dial from steps 40 to 50 to steps 6 to 16 raised its pixel effect from 0.75 to 10.8 grey levels, and restarts show the kind is mostly settled by step 10.
- **Pairwise picks are informative and consistent:** two thirds of pages get a non-tie pick, and two reviewers never picked opposite sides.
- **A weak judge can still choose.** The trained head's ranking picks a two-clear picture from a pair's set 0.148 more often than chance.
- **D5 shows the push exists** on two training drawings at strengths where style holds.

## Where they do not

- **No dial has beaten CO3 on a blind test:** +0.0625 (inconclusive) and −0.083 (no).
- **No fast judge comes near the reviewers.** The best disagrees on 0.20 of pictures against a bar of 0.10, and more labels do not move a judge built on frozen image features.
- **Generalisation:** 0.56 to 0.63 held-out preference accuracy, and on new animals the dial pushes toward merged or same-kind animals.
- **Style leaks** whenever preference pairs differ in anything but identity.
- **Dials alone do not steer on the toy**, so the stacking story has no evidence yet.
- **Some pairs may be beyond SDXL:** whether it can draw an ocelot or a porpoise alone is not measured.

## Blockers

1. **Supervision.** The only judge that agrees with careful calls (the reviewers) is too slow for a training loop that needs thousands of calls, and every fast judge is wrong on close identities. A score-only route using an API judge inside training would need an Anthropic API key usable from cluster jobs, which the owner has to arrange (supervisor, 2026-11-29 12:20).
2. **Generalisation.** The dial learns the animals it was shown and not new ones yet.
3. **Style leakage.** Preference pairs must differ only in identity.
4. **Compute.** The preference trainer needs more than a 24 GB card. Two cluster outages on 2026-11-30 and a RunPod account run dry (−$0.18, past a $22 cap) slowed the queue (supervisor, 2026-11-29 17:55; 2026-11-30 14:45; 2026-12-01 11:20).

## What is running or next, with predictions written before results

| Experiment | Change | Prediction or bar, written before any result | Result now |
|---|---|---|---|
| Dial probe D5 (strength sweep) | the oracle dial at strength 0 to 3 | prediction (supervisor, 2026-11-30 13:15): identity moves toward the good picture at strength 1 to 2 on at least 10 of 16 training pairs, and on at most 4 of 16 new pairs before style breaks (around strength 2 to 3) | **has a result.** The training half could not be read (only 4 drawings could move; 2 did). New pairs: 0 of 16 improved, consistent with "at most 4" |
| Varied animal pairs | style-matched good-against-failed pairs across 41 training animal pairs, 16 held-out pairs of 32 animals in no earlier set, seeds 16,001 to 16,004; the dial retrained as in the oracle test | bar: held-out preference accuracy at least 0.7 on new animals (supervisor, 2026-11-30 13:35; `/datasets/mmolefe/poe_repair_min/paper2/paper2-varied-pairs/design.json`). No numeric prediction was written | not yet drawn: no draw output in that folder |
| Repeat calls of CO3's 48 test pictures | the same pictures called again | measures the reviewers' own noise (supervisor, 2026-11-29 11:50) | not recorded |
| Rival baselines (a Concept Sliders style dial, Bounded Attention) | run as baseline rows | wait, by the owner's rule, until a method has shown it works (supervisor, 2026-11-30 12:55) | not run |

## Rivals

A fair paper compares against the methods below. The owner's rule is evidence before comparisons, so most have not been run.

| Rival | What it is | Run here? | Number |
|---|---|---|---|
| Plain product | the composition being repaired | yes | 0 of 64 on 8 look-alike pairs |
| CO3 | the base, and the strongest training-free method | yes | 26 of 48 on the test pairs; 37 of 68 on 8 look-alike pairs |
| Joint prompt | what SDXL draws from one sentence | yes, on other pairs | 42 of 161 (11 pairs); on cat and dog 57 to 69 of 128 against CO3's 89 to 101 |
| A random dial of the same size | the "any change helps" control | yes | 27 of 48 |
| Best of several pictures chosen by a judge | selection at sampling time | partly: best of a pair's already-called CO3 pictures | 0.556 against 0.407 random |
| An early checker push, alone and on CO3 | classifier guidance | yes | 28 of 32 two bodies on cat and dog; on CO3, 7 of 96 against CO3's 11 (null) |
| Regions with one prompt each | layout control | yes, cat and dog | 8 of 8 two animals, all damaged |
| SuperDiff | training-free AND of two prompts | yes, in the LoRA-correction work | null at its own defaults on cat and dog (`1-lora-correction/report/is-the-gap-the-samplers-or-the-models/does-superdiff-compose-at-its-own-defaults.md`) |
| Bounded Attention | training-free; limits leakage between similar subjects on SDXL | no | not measured |
| Attend-and-Excite, SynGen, Divide & Bind | training-free attention fixes | no | not measured |
| Concept Sliders style dial | one LoRA per attribute | no | not measured |
| DreamSync style filter then fine-tune | judge-filtered pictures, then a LoRA | no | not measured |
| CAST | per-property rewards with a measured training window | no | not measured |
| TokenCompose, ToMe | light binding fixes | no | not measured |
| The similar-subject benchmark (2411.18301) | an outside test set for look-alike pairs | no | not measured |

## Our novelty in plain words

Stated carefully, from what the [Paper 2 literature review](paper-2-literature-review.md) (72 arXiv ids) found:

- **No benchmark found measures fine-grained identity inside a two-subject picture.** Every benchmark there checks "a bird", not "a hawk and not an osprey". The project holds 1,552 blind-settled pictures in seven kinds with per-kind reviewer agreement of 0.84 to 0.95, a fixed rubric, and blind tests of 240 pictures each. This set is a contribution even if the dial falls short.
- **A measured negative about judges.** Every automatic judge tried, including two purpose-built compositional judges (VQAScore with atomic questions), stays far from the reviewers on close species. "When Identities Collapse" (2603.26078) reports the same blindness for global scores; this project measures it per failure kind.
- **When identity settles on SDXL with CO3,** measured by blind-called restarts: by about step 10 of 50, at the reviewers' own agreement ceiling.
- **The method.** No paper in the review trains a dial on top of CO3, in the early window where identity settles, from pairwise picks of style-matched pictures, to separate two look-alike subjects. Concept Sliders (one LoRA per attribute) and CAST (per-property rewards with a measured window) are the closest. This part is unproven: no dial has yet beaten CO3 blind.

## Related work

Marks: [A] abstract or paper read; [R] recalled, or summarised in the literature review without a re-read, to be re-read before citing. arXiv ids were checked against the arXiv API by the literature review.

| Paper | arXiv id, venue | What it does | Relation to Paper 2 |
|---|---|---|---|
| CO3, Steer Away From Mode Collisions | 2509.25940, ICLR 2026 [A] | training-free; samples from the joint prompt divided by each concept alone, steering away from pictures one concept explains | the base Paper 2 builds on; about half the test pictures still fail |
| Diffusion-DPO | 2311.12908, CVPR 2024 [R] | aligns SDXL with offline pairwise preferences, no reward model | the preference route the dial uses |
| D3PO | 2311.13231 [R] | preference pairs with no reward model | an alternative preference loss |
| Concept Sliders | 2311.12092, ECCV 2024 [A] | one rank-4 LoRA per attribute, composable on SDXL | the closest precedent for a dial |
| CAST | 2609.39441, 2026 [A] | per-property rewards with the training window set where each model fixes objects | matches the early-window, per-property dial idea |
| DreamSync | 2311.17946 [A] | generate, filter with a judge, fine-tune a LoRA, repeat | a no-gradient alternative using filtered pictures |
| DDPO; DPOK | 2305.13301; 2305.16381 [R] | policy-gradient training from a black-box reward | need many more reward calls than reviewers can give |
| ReFL; DRaFT; AlignProp | 2304.05977; 2309.17400; 2310.03739 [R] | back-propagate a differentiable reward into the model | the reward-gradient route the first two dials used |
| Bounded Attention | 2403.16990, ECCV 2024 [A] | training-free, limits leakage between similar subjects on SDXL | the most relevant rival for look-alike pairs |
| Attend-and-Excite; SynGen | 2301.13826; 2306.08877 [R] | training-free attention fixes for neglected subjects and wrong binding | rivals that act early or mid-sampling |
| Similar-subject MMDiT | 2411.18301 [A] | early-step losses and a similar-subject benchmark | an outside test set for look-alike pairs |
| MuDI | 2404.04243 [R] | compares each subject's features with reference pictures | the idea behind the Detect-and-Compare judge, which failed here |
| Be Decisive | 2505.21488 [A] | the layout is decided by the initial noise | supports acting early |
| Make It Count | 2406.10210, CVPR 2025 | detects a missing instance early and corrects it | counts and presence are early decisions |
| TokenCompose, ToMe | 2312.03626, 2411.07132 [A] | light trained or training-free binding fixes | binding rivals |
| VQAScore, GenAI-Bench | 2404.01291, 2406.13743, ECCV 2024 [A] | judges composition by a vision-language model's yes probability | tested as a judge here; failed on close species |
| GenEval 2 / Soft-TIFA | 2512.16853 [R] | soft scores on atomic questions track humans better than one holistic score | the atomic-question shape tried with VQAScore |
| TIFA, DSG, GenEval | 2303.11897, 2310.18235, 2310.11513 [A] | question-based and detector-based composition scores | they check "a bird", not "a hawk and not an osprey" |
| DreamBench++ | 2406.16855 [R] | a prompted GPT-4o judge reaches human-level agreement on subject fidelity | supports a frontier vision-language model as the judge |
| When Identities Collapse | 2603.26078, CVPRW 2026 [A] | global image scores rate identity-collapsed clones highly | why fast judges miss "two of one kind" |
| IterComp | 2410.07171, ICLR 2025 [R] | one reward model per composition property | supports a reward per dial |
| Orthogonal Adaptation | 2312.02432 [R] | trains adapters in orthogonal subspaces so they stack | how several dials could be combined |
| Multi-LoRA composition | 2402.16843, 2606.03792 [A] | switching adapters by timestep beats merging them | how several dials could be combined later |

## Questions worth asking

1. A rank-4 dial trained by Diffusion-DPO on 16 verified pairs from 8 animal pairs prefers the good picture on all 16, but only 0.56 to 0.63 of the time on new animals. How many distinct concept pairs does preference tuning usually need before it carries to unseen ones, and does anything besides more pairs help?
2. What training signal works when no fast judge can tell close species apart, other than careful pairwise picks? Is a frontier vision-language judge plausible for "hawk, not osprey", or is naming each body from frozen image features a dead end?
3. How should preference pairs be built so they differ only in identity? Branching one picture at step 6 still lets style differ; is there a cleaner construction (repainting one body, swapping one animal)?
4. Identity is mostly settled by step 10 of 50, and an early checker push gives two bodies but not the right two animals. Is a dial in steps 6 to 16 the right place to fix identity, or does it belong in the starting noise or in the layout?
5. Which rivals and benchmarks would a reviewer insist on for a method built on CO3, and is Bounded Attention, alone or on CO3, the strongest one?
6. Could the blind-called fine-grained identity set stand as a contribution on its own, and what would make it credible: how many human calls beside the Claude reviewers' calls, and on how many pairs?
7. Should the next attempt scale preference pairs across many more animals, or switch to filter-then-fine-tune rounds (DreamSync style) that use the reviewers' calls directly?
