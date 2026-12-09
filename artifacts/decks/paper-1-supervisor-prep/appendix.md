# Paper 1: appendix

Details kept out of the main talk, one short page each, for questions. The main talk shows one method (ours) and one comparison (the joint model). This file says how the versions behind them differ. Numbers are copied from the supervisor results log and the blind sheets named below; where a number was not re-read here, the page says so.

## A1. The versions of our method

All versions share the same three frozen experts, the plain sum and the small trained correction. They differ in what is added around the correction. Network calls are per picture.

| Version | What it adds | Network calls | Realism score (KID x 1000, lower is closer to real) |
|---|---|---|---|
| One try | the correction alone, one starting noise | 356 | 695 |
| Four tries | four starting noises, best picked by a learned counter on counts and touching | 1,424 | 402 |
| Plus weaker-copy guidance | steps 23 to 31 push each expert away from a weaker copy of itself, weight 1.5 | 1,678 | 240 |
| Plus layout input (the final version) | the correction also sees where the objects should sit | 1,681 | 176 |

The KID values 695, 402 and 240 are copied from the supervisor log, not recomputed. Repair at step 14 and removal at step 18 belong to the final version and are described in [the script](script.md) for slide 6. The final version is the "ours" in every main figure.

## A2. How each addition works, in plain words

- **Four tries.** Draw the same request from four starting noises. A small learned counter looks at each picture and picks the one with the right counts and touching.
- **Weaker-copy guidance.** On the last steps, compare the expert with a deliberately weakened copy of itself and move away from the weak guess. This sharpens detail.
- **Layout input.** The correction receives a 2-channel map of where the red and blue objects should be, so it does not have to guess positions.
- **Repair (step 14) and removal (step 18).** If the picture is missing objects at step 14, add them; if it has extra objects at step 18, take them out.

## A3. The joint-model baselines

The joint model is one network trained on the same joint scenes (red touching blue) instead of three frozen experts plus a correction.

| Baseline | How the final picture is chosen | Network calls |
|---|---|---|
| Trained from scratch, best of 5 | a learned counter picks | 333 |
| Same, picked by our rule (counts and touching) | our rule picks | 333 |
| Given the layout as input, four tries picked (the main comparison) | same layout and same picking as ours | 530 |

The main talk uses the last row. Each row was read on its own blind sheet, so counts differ by about 5 to 10 between sheets. The 1,681 against 530 call comparison in the main talk is the final version of ours against the last row.

## A4. The outside papers, as printed

- **DCFM** (arXiv 2606.10153, ICML 2026 per its first page): combines attributes of one image. Each client retrains its own expert against frozen peers (A), or one student copies them (B). Every image carries all its labels; a silo lacks combinations, not labels. The penalty uses the same network's own both-labels output; there is no joint model or joint teacher. Its X-ray test holds out no combination. The sampler, the guidance and the MNIST architecture are not stated. No public code, so only its printed numbers are known. Whether it is published is not yet sourced.
- **CoInD**, "Enabling Logical Compositions in Diffusion Models" (arXiv 2503.01145, ICLR 2025): one classifier-free network asked four ways (both labels, each alone, none). Penalty: the squared gap between the both-labels noise prediction and the sum of the one-label ones minus the unconditional, applied only at seen combinations; weight λ from 0.2 to 100. Restricted to attributes that each write their own part of the image; interacting objects are never discussed. On CelebA "smiling and male" it has the best FID but the lowest conformity score of the three (8.79, against 10.55 and 24.20).
- Their printed numbers use different data and settings from ours, so they are never placed in a chart beside ours. No source is held for CFGComposer, which the story mentions only in passing.

## A5. The evaluation protocol

- 626 test requests: 134 asking for 1 red and 1 blue, 236 for 2 and 2, 256 for 3 and 3. Never used in training or tuning.
- 384 tuning requests, where settings were chosen.
- Blind reviewers count shuffled pictures without knowing the method. Same requests, same layout and same picking rule for ours and the joint model.
- A request is right when each colour has exactly the requested count; right on touching when red meets blue; right on both when both hold.
- Main sheet: paper1-g06-blind-626.

## A6. The backup figures

| Figure | File | What it shows |
|---|---|---|
| Story line | [story line](diagrams/story-line.png) | the six steps of the talk |
| Figure 1, dense | [figure 1](figures/ladder-0p5-overview.png) | one request through every stage, with real sizes |
| Figure 2 | [figure 2](figures/ladder-0p5-expert-u.png) | inside one frozen expert |
| Figure 3 | [figure 3](figures/ladder-0p5-correction-net.png) | the correction network |
| Figure 4, dense | [figure 4](figures/ladder-0p5-plain-sum.png) | the plain sum in full |
| Figure 5, dense | [figure 5](figures/ladder-0p5-sampler.png) | the sampler in full |
| Limits tiles | [limits tiles script](make-figures/results_fall_short_tiles.py) | the older tile version of the failure figure |

## A7. The eight questions of 9 December

| Question | Figure | Slide |
|---|---|---|
| 1. The LoRA idea | [q1](figures/q1-lora-before-after.png) | [backup questions](slides/backup-questions.md) |
| 2. How the correction is trained | [q2](figures/q2-training-overview.png) | [backup questions](slides/backup-questions.md) |
| 3. What is different | [q3](figures/q3-what-is-different.png) | [backup questions](slides/backup-questions.md) |
| 4. Other papers | [q4](figures/q4-prior-work.png), [outside](figures/outside-benchmarks.png) | [backup questions](slides/backup-questions.md) |
| 5. Significance | [q5](figures/q5-significance.png) | [backup questions](slides/backup-questions.md) |
| 6. The split | [q6](figures/q6-data-split.png) | [backup questions](slides/backup-questions.md) |
| 7. X-rays | [q7](figures/q7-xray-status.png) | [backup questions](slides/backup-questions.md) |
| 8. The loss | [q8](figures/q8-loss-derivation.png) | [backup questions](slides/backup-questions.md) |

## A8. DCFM and CFGComposer

The DCFM figures, in order of the core path: [at a glance](figures/dcfm-overview.png), [what goes in and out](figures/dcfm-shapes.png), [the problem](figures/dcfm-regime-overview.png), [digit and colour composed](figures/dcfm-digit-colour.png), [how labels reach the network](figures/label-to-network.png), [what it reports](figures/dcfm-results.png), [the outside results](figures/outside-benchmarks.png). Backups: [Stage I](figures/dcfm-stage1.png), [DCFM-A](figures/dcfm-a.png), [DCFM-B](figures/dcfm-b.png), [sampling](figures/dcfm-sampling.png), [the dense card](figures/dcfm-training-card.png), [against ours](figures/dcfm-vs-ours.png), [four methods, one term](figures/four-methods-one-term.png), [our method on Coloured MNIST](figures/ours-coloured-mnist.png), [the proposed experiment](figures/replicate-dcfm-with-ours.png). CFGComposer: [overview](figures/cfgcomposer-regime.png), [training](figures/cfgcomposer-training.png), [sampling and our rebuild](figures/cfgcomposer-sampling.png), [results](figures/cfgcomposer-results.png). Sources: [the DCFM coverage map](coverage-dcfm.md) and [the CFGComposer coverage map](coverage-cfgcomposer.md).

## A9. How our best method works

[The 32 steps](figures/method-timeline.png), [the layout input](figures/method-layout-input.png), [the repair](figures/method-repair.png) and [autoguidance](figures/method-autoguidance.png). Slides: [the method backup](slides/backup-method.md).
