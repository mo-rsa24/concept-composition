# Paper 2 in brief: restoring plurality in one model

A self-contained summary for discussing Paper 2 with other people or assistants. Numbers are from the project's own reads up to 2026-11-30; each comes from a named file on the cluster (`artifacts/notes/progress/setup/supervisor.md` holds the record, and `report/00-INDEX.md` the findings of the earlier LoRA-correction work).

## The bigger picture

The PhD asks one question from two sides: **when two concepts are composed in a diffusion model, what is missing, and can it be learned?**

- **Paper 1** composes two models that were trained apart (a red-object model and a blue-object model). Neither ever saw the other, so the interaction between them has to be learned from scratch.
- **Paper 2** works inside one large model (Stable Diffusion XL) that has seen both concepts, together, in its training data. Yet when the two concepts are composed, it still fuses them. Paper 2 asks how to restore the *plurality*, two separate things, that the model already knows how to draw from a joint prompt.

Both rest on the same finding from the earlier work: composition drops a specific correction, and adding it back is what makes two things appear.

## Objective

Make SDXL reliably draw two different subjects in one picture, each clearly itself, when asked for both. Start with animals ("a cat and a dog"), because the failures are easy to see and hard to fix, then extend to animal-object and object-object pairs. The longer goal is that identity and attribute binding work in general, not only for animals.

## The problem in one picture

Ask SDXL's composition (a product of the single-concept predictions, "a cat" times "a dog") for two animals and it usually draws **one** animal: a cat's face on a dog's body. Even CO3, a strong 2026 training-free method (ICLR 2026, arXiv 2509.25940), gets two clear animals on only about half the test pictures (26 of 48). The failures come in kinds:

| Failure | What the picture shows |
|---|---|
| Hybrid | one body mixing both animals |
| Two of one kind | two cats, no dog |
| Borrowed part | a cat carrying the dog's ears, stripes or beak |
| Wrong species | a close relative instead (a coyote for a fox) |
| Extra subject | a third animal appears |

Look-alike pairs (mole and shrew, dolphin and porpoise, leopard and jaguar) are hardest.

## Where Paper 2 comes from: the LoRA-correction work (the ICLR paper)

The earlier project, in `1-lora-correction/`, established the ground Paper 2 stands on:

1. **The missing piece is a measurable correction.** Subtract the product's prediction from the joint prompt's ("a cat and a dog"), step by step: what remains is the correction the product drops. Add it back and the pair composes. Four checks say it is the correction itself and not any perturbation: more of it composes more, substitutes of the same size pointing elsewhere do nothing, it only works in an early window of the sampling steps, and the same holds read three different ways.
2. **It acts early.** The correction matters in the first steps of sampling, when layout and identity are decided; it does nothing late.
3. **A small adapter can learn it.** A low-rank adapter (LoRA) trained to predict the correction makes the product compose on 7 of 8 seeds of its best checkpoint for the trained pair; training longer does not keep helping (picture quality decays while the weights grow).
4. **It carries to some unseen pairs and not others,** and the gap is a property of the pair, not of fitting or drift.
5. **Cheaper fixes do not replace it.** Twelve alternatives (correctors, a model without CLIP, SuperDiff, selection and search over noise) were tried; ten were nulls or inconclusive, and the two that worked spent 16 or more draws per picture without going past what the correction gives.
6. **It costs picture quality,** and no render-time fix tried recovered it.

Paper 2 carries these forward: the fix should act early, should be a small adapter, must be judged by careful blind calls rather than automatic scores, and must be tested on pairs it never trained on.

## Hypothesis

A small adapter (a rank-4 LoRA "dial") added to SDXL with CO3, acting only on the early steps where identity is decided, can be trained to turn the fused failures into two clear subjects, and can do so for pairs and subjects it never saw, if it is given a training signal that actually tells good pictures from bad ones.

## Method

- **Base:** SDXL with CO3 composition, frozen.
- **The dial:** a rank-4 LoRA, active on sampling steps 6 to 16 of 50 (the window where identity is decided, measured below).
- **Training signals tried, in order:**
  1. A differentiable judge (an image-model score) whose gradient trains the dial.
  2. A judge distilled from careful labels.
  3. Preference learning (Diffusion-DPO): reviewers pick the better of two pictures, and the dial learns to prefer the picked one. No judge needed.
- **A pull toward the plain model's own predictions** (a closeness term) keeps the dial from repainting the whole picture.

## Data

- **Animal pairs:** about 40 pairs across mammals and birds, with look-alike pairs on purpose; test pairs and seeds kept apart from training.
- **Blind-called pictures:** every judgement uses careful reviewers under a fixed written rubric (version 4), on shuffled pages with no labels. Two reviewers agree on 77 to 85 percent of pictures, which sets the ceiling any automatic judge could reach.
- **A broadened pool** of 2,020 pictures mixing animal-animal, animal-object and object-object pairs (300 labelled so far).
- **The owner's own blind set** of 60 pictures as the human check.

## How results are read

- **Two clear:** the share of test pictures that blind reviewers call one clear subject of each kind.
- **Repairs against breaks:** on identical seeds, how many pictures the dial fixes and how many it breaks.
- **A random dial of the same size** is always tested beside the real one, to rule out "any change helps".
- **Pixel change** against CO3 is a sanity check only (does the dial act at all), never a success measure.

## Findings so far

| Step | Result | What it taught |
|---|---|---|
| When identity is decided | Restarting sampling from step 0, 5, 10, 20, 30, 40: the two restarts agree on the kind of picture 0.40, 0.60, 0.75 and then about 0.75 to 0.80 | identity is mostly settled by about step 10, so the dial acts early |
| Fast judges (CLIP-style heads, BioCLIP, DreamSim, Qwen3-VL, VQAScore) | all disagree with the blind calls on 25 percent or more of pictures | no fast judge can tell close identities apart |
| Dial trained through a judge, early window | changed pictures, but two clear 22 of 48 against CO3's 26 (3 repairs, 7 breaks) | the judge pointed the dial at what the judge likes |
| A judge distilled from 300 careful labels | stuck at 30 percent disagreement however many labels | frozen image features are the limit |
| Preference learning, first pilot (128 picks) | repainted pictures as saturated poster art | the picks differed in style as well as identity, so it learned style |
| **Oracle test: 16 hand-checked pairs, same drawing, one good and one failed** | **prefers the good picture on 16 of 16 training pairs; 9 to 10 of 16 on new animals (bar 0.7)**; with a stronger pull toward the plain model, style held | the dial and training method **can** learn identity; what is missing is variety across animals |

## Blockers

1. **Supervision:** the only reliable judge (careful reviewers) is too slow for training loops that need thousands of calls; every fast judge is wrong too often on close identities.
2. **Generalisation:** the dial learns the animals it was shown, but not new ones yet.
3. **Style leakage:** preferences that differ in style teach style; pairs must differ only in identity.

## What is running now, with predictions written before results

| Experiment | Change | Prediction (supervisor, 2026-11-30, before any result) |
|---|---|---|
| Oracle dial strength sweep (RunPod) | the trained dial at strength 0, 0.5, 1, 2, 3 on its 16 training pairs and 16 new pairs | on training pairs, identity moves toward the good picture at strength 1 to 2 on at least 10 of 16; on new pairs, at most 4 of 16 move before style breaks (around strength 2 to 3) |
| Varied animal pairs (next, after a top-up) | style-matched good-against-failed pairs across about 40 animal pairs, retrain, re-test on new animals | held-out preference accuracy rises from about 0.6 toward 0.7 |

## Related work

Marks: [A] abstract or paper read; [R] recalled, to be re-read before citing. arXiv ids were checked against the arXiv API.

| Paper | arXiv id, venue | What it does | Relation to Paper 2 |
|---|---|---|---|
| CO3, Steer Away From Mode Collisions | 2509.25940, ICLR 2026 [A] | training-free; samples from the joint prompt divided by each concept alone, steering away from pictures one concept explains | the base Paper 2 builds on; about half the test pictures still fail |
| Diffusion-DPO | 2311.12908, CVPR 2024 [R] | aligns SDXL with offline pairwise preferences, no reward model | the preference route the dial uses |
| Concept Sliders | 2311.12092, ECCV 2024 [A] | one rank-4 LoRA per attribute, composable on SDXL | the closest precedent for a dial |
| CAST | 2609.39441, 2026 [A] | per-property rewards with the training window set where each model fixes objects | matches the early-window, per-property dial idea |
| DreamSync | 2311.17946 [A] | generate, filter with a judge, fine-tune a LoRA, repeat | a no-gradient alternative using filtered pictures |
| Bounded Attention | 2403.16990, ECCV 2024 [A] | training-free, limits leakage between similar subjects on SDXL | the most relevant rival for look-alike pairs |
| Similar-subject MMDiT | 2411.18301 [A] | early-step losses and a similar-subject benchmark | an outside test set for look-alike pairs |
| Be Decisive | 2505.21488 [A] | the layout is decided by the initial noise | supports acting early |
| Make It Count | 2406.10210, CVPR 2025 | detects a missing instance early and corrects it | counts and presence are early decisions |
| TokenCompose, ToMe | 2312.03626, 2411.07132 [A] | light trained or training-free binding fixes | binding rivals |
| VQAScore, GenAI-Bench | 2404.01291, 2406.13743, ECCV 2024 [A] | judges composition by a vision-language model's yes probability | tested as a judge here; failed on close species |
| TIFA, DSG, GenEval | 2303.11897, 2310.18235, 2310.11513 [A] | question-based and detector-based composition scores | they check "a bird", not "a hawk and not an osprey" |
| When Identities Collapse | 2603.26078, CVPRW 2026 [A] | global image scores rate identity-collapsed clones highly | why fast judges miss "two of one kind" |
| Multi-LoRA composition | 2402.16843, 2606.03792 [A] | switching adapters by timestep beats merging them | how several dials could be combined later |

No benchmark found reports human agreement on fine-grained identity inside a two-subject picture; the project's blind-called set may itself be a contribution.

## Questions worth asking

1. Why is separating two similar concepts hard to learn, even when each is drawn well alone and the joint prompt draws both?
2. What training signal works when no fast judge can tell close identities apart, other than careful pairwise preferences?
3. How many distinct concept pairs does preference tuning need before it generalises to unseen pairs?
4. How do you keep a preference-trained adapter from learning style instead of the intended property?
5. How would one adapter extend from animals to animal-object and object-object pairs, and to attribute binding ("a red cup and a blue bench")?
