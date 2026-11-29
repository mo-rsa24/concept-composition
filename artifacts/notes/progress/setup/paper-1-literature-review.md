# Paper 1: what the literature offers for learned corrections, occlusion and counts

A review run on 2026-11-29 for the question "which methods, networks and losses from NeurIPS, ICML, ICLR, CVPR, ECCV, ICCV and arXiv should Paper 1 use". Every arXiv id was checked against the arXiv API. Rows marked [A] were read as abstract or summary; rows marked [R] are recalled and must be re-read before they reach the paper. VODiff's arXiv id is unverified.

## Composing diffusion models and correcting the product

| Paper | Id | Finding | For Paper 1 |
|---|---|---|---|
| Composable Diffusion | 2206.01714 (ECCV 2022) [R] | sums scores for AND on CLEVR positions | the plain-sum baseline and the origin of the CLEVR setup |
| Reduce, Reuse, Recycle | 2302.11552 (ICML 2023) [R] | score sums are not the product's score; MCMC correctors help | tried as Langevin and closed on CLEVR; cite for why the missing term is learned |
| SuperDiff | 2412.17762 (ICLR 2025) | per-step weights for AND and OR without training | a training-free baseline to run against Method A |
| Feynman-Kac Correctors | 2503.02819 (ICML 2025) [R] | SMC reweighting for products | fixes sampling error only |
| Catastrophic Compositional Generation | 2606.23920 (2026) [A] | when the composed target is outside the experts' data, score error dominates and no inference-time fix repairs it | the strongest motivation for a trained correction: contact was never in the experts' data |
| Correction Training for Diffusion Models | 2610.14136 (2026) [A] | a corrector reads the base clean prediction, trained on the same target, applied repeatedly per step | the closest method to Method A; compare repeated application |
| Compositional Sculpting | 2309.16115 (NeurIPS 2023) [A] | a learned classifier for harmonic-mean compositions | classifier-shaped, matching the closed guidance results |
| Mechanisms of Projective Composition | 2502.04549 (2025) [R] | exact composition needs independent, disjoint factors | touching objects break disjointness: why the plain sum fails |
| Local Mechanisms of Compositional Generalization | 2509.16447 (ICML 2026) [A] | on location-conditioned CLEVR, count-generalizing models have local scores; a local architecture restores it | supports a spatially local or gated correction |
| How Diffusion Models Learn to Factorize and Compose | 2408.13256 (NeurIPS 2024) [A] | a few compositional examples suffice; need grows linearly | a scaling curve over joint scenes is worth running |
| CompLift | 2505.13740 (2025) [A] | per-condition lift from the model itself, on CLEVR | a cheap object-presence check |

None trains an additive correction on a product of experts from joint data with a network that reads the experts' outputs.

## Object-centric generation and occlusion

Slot-conditioned decoders (SlotDiffusion 2305.11281, LSD 2303.10834, SlotAdapt 2501.15878) give one identity per object, which addresses counts. Layered and depth-ordered generation: LayerDiffuse 2402.17113 [R], SceneDiffusion 2404.07178 (CVPR 2024), OcclusionFormer 2605.21343 (ICML 2026: per-instance alignment loss plus z-order compositing), DepthArb 2603.23924 (training-free arbitration in overlaps), VODiff (CVPR 2025; overlap, visible and background regions; id unverified), CObL 2508.08498, pix2gestalt 2401.14398 [R], Neural Assets 2406.09292 [R]. The architectures that handle occlusion keep an explicit identity per object and resolve overlaps by depth order; score summation has neither.

## Keeping the count right

MOSAIC 2605.00273 (2026): counting is uniquely hard with little data. Make It Count 2406.10210 (CVPR 2025): detect a missing instance mid-sampling and guide with a mask. Detection-driven count optimisation 2408.11721, Counting Guidance 2306.17567, Detector Guidance 2306.02236: guidance, a family that failed here. Attend-and-Excite 2301.13826, Divide & Bind 2307.10864, Bounded Attention 2403.16990: presence and leakage losses. None handles separately trained experts directly; the usable idea is a presence term from each expert's own prediction.

## Architecture and loss for the correction

Zero-initialised residual branch (ControlNet 2302.05543 [R]); corrector on the base prediction trained on the clean target and applied repeatedly (2610.14136); locality (2509.16447, 2412.20292); per-instance supervision (2605.21343); autoguidance 2406.02507 [R]. No paper compares a transformer against a U-Net for such a correction. Sample need: 2408.13256 and 2605.00273 disagree for counts.

## Evaluation

GenEval 2310.11513 (detector per object: count, colour, position), T2I-CompBench++ 2307.06350, TIFA 2303.11897, VQAScore 2404.01291, ConceptMix 2408.14339, CountBench 2302.12066; occlusion order only in VODiff and OcclusionFormer's SA-Z. Count accuracy is reported as its own column.

## What to use first, ranked by payoff against cost

1. Score count and contact separately (count against the asked count; contact only where both counts are right), in the GenEval style.
2. Add an object-presence term from the experts' own predictions: penalise the correction for shrinking or recolouring an expert's object.
3. Gate the correction spatially with a zero-initialised gate.
4. Run a scaling curve over joint scenes with count accuracy as its own line.
5. Add SuperDiff AND as a training-free baseline and try applying the correction repeatedly per step.
