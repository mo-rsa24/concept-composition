# Paper 1 in brief: learning the interaction between two separately trained diffusion models

A self-contained summary for discussing Paper 1 with other people or assistants. Numbers are from the project's own reads on 2026-11-30; each comes from a named file on the cluster (`artifacts/notes/progress/setup/supervisor.md` holds the record).

## Objective

Make two diffusion models that were trained separately work together in one picture, correctly, including where their objects touch. One model draws only red objects, the other only blue objects. The goal is a picture with the asked number of red and blue objects, where touching objects sit cleanly one in front of the other instead of melting together.

## The problem in one picture

Adding two models' outputs (a "product of experts", the standard way to compose diffusion models) only works when each model's training data already left room for the other. A model trained on pictures that contain its own concept says nothing about what else may share the frame, where it may sit, or how many of each there should be; that information, the interaction, is what the sum is missing.

- **Stable Diffusion, "a cat" times "a dog":** each single-concept model learned whole pictures centred on its one animal, so both claim the same region and the product draws one cat-dog hybrid. The joint prompt "a cat and a dog" draws two animals because co-occurrence, spatial separation, binding and counting were in its training pictures, implicitly. Two separately trained animal models (one trained only on dogs, one only on cats) would be expected to hybridise for the same reason.
- **This project's CLEVR experts:** each was trained on scenes of its own colour with one to three objects at varied positions on a shared empty background, and the composition subtracts an empty-scene model. Where the objects land apart, the two experts claim different pixels and the sum is close to right; where they touch, both claim the same pixels and the sum draws a purple blend. The success when apart is a property of how these experts were trained, not of the product itself.
- **A prediction this framing makes:** experts trained only on a single object in the centre of the frame would collide even when asked for separate objects, drawing hybrids (purple shapes) on most seeds, because nothing in their data says another object may exist elsewhere. This is a cheap test on the toy and would show the missing term is about the experts' data, not only about contact.

The interaction term the method learns therefore stands for everything the separate training never showed: respecting space (who occupies which pixels), co-occurrence, binding (which properties belong to which object) and counting.

## Hypothesis

The missing interaction can be learned as a small correction network, trained on a modest number of joint scenes, that reads both models' outputs and the noisy picture and adds what the sum is missing. This should beat (a) simple tricks that compose without learning, and (b) training one big model on the same joint scenes.

## Method (Method A)

- **Experts:** two EDM2 diffusion models (edm2-img64-xs, 64 by 64 pixels), one for red objects and one for blue, plus an empty-scene model. Each expert is told how many objects to draw (1, 2 or 3). All three are frozen.
- **Composition:** denoiser = red + blue minus empty (the plain sum) + **delta**, where delta is the learned correction.
- **Delta's network:** a convolutional network (width 192, no attention) that takes the noisy picture, the three experts' predictions, the noise level and the asked count, and outputs a correction picture. About 3 to 11 million weights.
- **Training:** the standard EDM2 denoising loss on joint touching scenes (7,274 at the current best), 48,000 updates, about 6 GPU hours on an RTX 3090.
- **Sampling:** the correction applied twice per step (the best setting so far).

## Data

- **Lone scenes** for each expert: CLEVR-style renders of red-only or blue-only objects, counts 1 to 3.
- **Joint scenes** for the correction: renders with both colours where at least one red and one blue object touch (7,274 equal-count scenes; 7,278 unequal-count scenes rendering now).
- **Test set:** 626 touching evaluation cases (134 with 1 object per colour, 236 with 2, 256 with 3), never used in training or tuning. A separate tuning set is used for choices and progress checks.
- **Two toy worlds** for fast tests: 16 by 16 squares, and 32 by 32 scenes with occlusion and depth order (118,551 scenes).

## How results are read

- **Contact right:** a red object and a blue object meet without purple. Read automatically on all 626 cases.
- **Counts right:** both colours have the asked number of objects. Read by an automatic counter that is only trusted for comparing versions of the method, because it disagrees with careful human-style calls more than one time in ten.
- **Blind test:** pictures from two methods, shuffled and unlabelled, called by independent reviewers under a fixed rubric; a one-sided exact McNemar test, p below 0.05.

## Findings so far (626 touching test cases)

| Version | Contact right | Both counts right |
|---|---|---|
| **Method A, correction twice per step** | **572** | 299 |
| Method A, correction once per step | 539 | 295 |
| One big model trained on the same joint scenes (same compute) | 522 | 311 |
| Paste (draw each colour alone, put the lower object on top) | 517 | 199 |
| Plain sum, and every training-free method tried | 0 to 68 | (purple blends) |
| **Ceiling: both experts alone draw their own count right** | (n/a) | **411** |

- **Contact is close to solved,** and composing the separate experts with a learned correction beats training one joint model on the same data at contact (572 against 522), with counts level (299 against 311, inside run-to-run noise of about 12).
- **Toy result:** with all the training choices stacked (width, all data, three times longer training, weight averaging, a small adversarial term), the 32 by 32 toy reaches 0.898 clean touching pictures (0.957 with an extra Langevin corrector), from 0.547. Longer training with weight averaging carried most of the gain.
- **A first blind test against the paste was inconclusive** (96 against 87 of 192, p 0.18); reviewers mostly judged by whether counts were right.

## Blockers

1. **Counts.** Asked for 3, it often draws 2 (or merges two into one). Method A gets both counts right on 299 of 626; the experts alone manage 411, so part of the error is in the experts themselves.
2. **Unequal counts** (for example 2 red and 3 blue) are worse than the paste (385 against 611 of 1,536 counts right), because the correction was trained only on equal counts and is given one averaged count.
3. **Measurement:** the automatic counter is not trusted enough for a final claim, so every final claim needs a blind test.

## What has been tried for counts and failed

Langevin and MCMC correctors at sampling time; classifier and discriminator guidance (pushing the sampler along a learned score); SuperDiff's training-free AND; an object-presence penalty in training (worse at every strength); a spatial gate on the correction; widening the network (width 384 was no better); a density-ratio teacher (failed badly on the toy).

## What is running now, with predictions written before results

| Experiment | One change from the best version | Prediction (supervisor, 2026-11-30, before any result) |
|---|---|---|
| Self-attention block | the correction sees the whole picture (16 by 16 attention) instead of a 38 by 38 window | counts 300 to 330, contact 560 to 580 |
| More high-noise training | half the training at the noise levels where counts are decided | counts 280 to 320, contact 540 to 575 |
| Three times longer, weight averaging | 144,000 updates with an exponential moving average | counts 300 to 340, contact 575 to 595 |
| Two-count correction | told red and blue counts separately; trained on unequal scenes too | unequal counts right 550 to 750 of 1,536 (bar: 611); equal counts unchanged |

Bar for a count fix: counts right at least 340 of 626 with contact at least 517, then a blind hand count before any blind test against the paste.

## Queued next

Best of 8 tries per case chosen by the count at the step where counts settle; a count adapter (small LoRA) on each expert trained on its own count-correct drawings, to raise the 411 ceiling; preference fine-tuning on count-right against count-wrong pictures; an object-centre prediction head; a scaling curve over 1,500, 3,000 and 7,274 joint scenes; a count-capable toy for fast screening.

## Related work

Marks: [A] the abstract or paper was read; [R] recalled, to be re-read before citing. arXiv ids were checked against the arXiv API.

| Paper | arXiv id, venue | What it does | Relation to Paper 1 |
|---|---|---|---|
| Compositional Visual Generation with Composable Diffusion Models | 2206.01714, ECCV 2022 [R] | sums diffusion scores for AND, on CLEVR positions | the plain-sum baseline and the origin of the CLEVR setup |
| Reduce, Reuse, Recycle | 2302.11552, ICML 2023 [R] | shows score sums are not the product's score; MCMC correctors help | tried as Langevin correctors; why the missing term is learned instead |
| SuperDiff | 2412.17762, ICLR 2025 | training-free per-step weights for AND and OR | run as a baseline: 0 of 626 contact on touching scenes |
| Feynman-Kac Correctors | 2503.02819, ICML 2025 [R] | particle reweighting for products | fixes sampling error only, not the missing term |
| Catastrophic Compositional Generation | 2606.23920, 2026 [A] | when the composed target lies outside the experts' data, no inference-time fix repairs it | the strongest argument for a trained correction: contact was never in the experts' data |
| Correction Training for Diffusion Models | 2610.14136, 2026 [A] | a corrector on the base prediction, applied repeatedly per step | closest method; repeated application is what gave 572 |
| Compositional Sculpting | 2309.16115, NeurIPS 2023 [A] | a learned classifier for harmonic-mean compositions | classifier-shaped; the guidance family that failed here |
| Mechanisms of Projective Composition | 2502.04549, 2025 [R] | exact composition needs independent, disjoint factors | touching objects break disjointness: why the plain sum fails |
| Local Mechanisms of Compositional Generalization | 2509.16447, ICML 2026 [A] | count-generalising models on CLEVR have local scores | argues for locality; the self-attention run tests the opposite |
| How Diffusion Models Learn to Factorize and Compose | 2408.13256, NeurIPS 2024 [A] | a few compositional examples suffice; need grows linearly | motivates the scaling curve |
| Make It Count | 2406.10210, CVPR 2025 | detects a missing instance mid-sampling and corrects it | counts are decided early and need a global view |
| MOSAIC | 2605.00273, 2026 | counting is hard with little data; held-out combinations degrade | warns about unequal counts |
| Counting in text-to-image scaling | 2510.11117, 2025 [A] | scaling model and data alone does not fix counting; a rank-16 LoRA stayed under 23 percent | widening alone is not the lever |
| OcclusionFormer | 2605.21343, ICML 2026 | per-instance alignment loss and depth-ordered compositing | occlusion is solved there with explicit per-object identity |
| SlotDiffusion | 2305.11281, NeurIPS 2023 [R] | one slot per object in a diffusion decoder | one identity per object, which helps counts |

No paper found trains an additive correction on a product of separately trained experts from joint data with a network that reads the experts' outputs.

## Questions worth asking

1. Why would a learned correction fix contact but not counts, when it is told the count?
2. What architecture, loss or sampler fixes counts in composition, without retraining the experts?
3. How few joint scenes should such a correction need, and how should the number scale with the number of objects?
4. Has anyone composed separately trained experts with occlusion and correct counts? If so, how does it compare?
5. What is the fairest set of rivals for the paper, beyond the paste and a joint model?
