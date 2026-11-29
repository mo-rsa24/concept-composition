# Paper 1: what the literature offers for getting object counts right

A review run on 2026-11-29 for one question: which published methods could fix the object count problem in Method A (the learned interaction term added to the summed red, blue and empty-scene EDM2 experts on 64 by 64 CLEVR), and improve touching-object composition generally. It covers December 2023 to November 2026 and extends the [earlier Paper 1 review](paper-1-literature-review.md), whose rows are not repeated here unless this one deepens them.

Every arXiv id below was checked against the arXiv API (export.arxiv.org) on 2026-11-29 and its title matched. Rows marked [A] were read as an abstract; rows marked [R] are recalled and must be re-read before they reach the paper. A venue marked [R] was not in the arXiv record and is recalled. No number in this file is invented: each one is copied from the abstract named beside it.

**The numbers this review is judged against.** All are counts out of the 626 touching test seeds, with 1, 2 or 3 objects asked per colour. "Red meets blue" is whether a red object touches a blue one. "Counts right" is whether both colours show the asked count on the automatic counter. Method A at width 192: red meets blue 539, counts right 295 to 299. The correction applied twice per sampler step: red meets blue 572. Paste the lower object on top: red meets blue 517, counts right 199. At a rate near one half, the binomial standard deviation over 626 seeds is about 12.5 seeds, so a change under about 25 seeds is within noise on an unpaired read.

**What Method A's network is, because several rows turn on it** (from the docstring of `2-classifier-guidance/scripts/paper1/paper1_interaction.py`). Delta is a small convolutional U-Net with one 2 by 2 downsample and no attention. Each output pixel sees a window of about 38 by 38 of the 64 by 64 input. The count enters as a one-hot of 3 through scale-and-shift conditioning. Training noise levels are drawn as sigma = exp(-0.8 + 1.6 n) with n standard normal, the experts' own preset, and the checkpoint kept is the one with the lowest validation denoising loss.

## Why compositional models get counts wrong

The literature gives three reasons, and all three apply to a summed product of experts. First, a count is a global property: Make It Count (2406.10210) states that a count-correct generator must keep a separate identity for every instance, even when instances look identical or overlap, and then carry out a global computation over them, while the plain sum of two experts carries no identity across experts and Method A's delta sees only a 38 by 38 window. Second, the count is settled early in sampling, at high noise: CountCluster (2508.10710) finds the number of instances is largely fixed in the early timesteps, the statistical-physics papers (2402.18491, 2402.16991) place the decision about gross structure at a sharp transition early in the reverse process, and Demystifying Numerosity (2510.11117) finds the count follows the starting noise more than the asked number, so a correction trained mostly at low noise cannot move it. Third, smooth learned scores interpolate between nearby modes, which produces merged and duplicated objects that never occur in the training data (2406.09358, 2510.13080); two touching objects of different colours are exactly two nearby modes, and a merge is what interpolation between them looks like. NumBench (2608.28206) adds a mechanism that fits independently placed experts closely: when requested instances compete for a finite set of image regions, collisions cost objects, and coordinated placement reduces the loss. Against these, scale alone does not help: Demystifying Numerosity finds larger models and datasets fail to improve counting accuracy on its benchmark.

## Counting and numeracy in diffusion

| Paper | Id and venue | Finding | What it would mean for Method A |
|---|---|---|---|
| Make It Count (CountGen) | 2406.10210, CVPR 2025 [venue R] [A] | count needs per-instance identity plus a global computation; self-attention features separate instances mid-sampling, and a trained model adds a missing object's shape and location | the mechanism paragraph above; a mid-sampling count read on the x0-prediction is possible on CLEVR at low cost |
| Demystifying Numerosity in Diffusion Models | 2510.11117, arXiv [A] | scaling model and data does not fix counts; models follow biases in the noise prior; injecting count-aware layout into the noise prior raised accuracy on GrayCount250 from 20.0% to 85.3% | width 384 is unlikely to close the count gap; the starting noise and the high-noise regime are where counts are set |
| CountCluster | 2508.10710, arXiv (under review) [A] | the instance count is largely determined at early timesteps; clusters of the early cross-attention map are pushed to match the asked count | train and test where the count is decided; the cross-attention mechanism itself does not transfer (no text tokens in EDM2 experts) |
| NumBench | 2608.28206, arXiv [A] | instances compete for finite resolvable regions, predicting a near-quadratic collision deficit; grid-guided layouts are strongest | merges between two independently placing experts are collisions; a correction that coordinates placement early is what this predicts helps |
| Counting Hallucinations in Diffusion Models | 2510.13080, arXiv [A] | wrong instance counts measured on ToyShape, SimObject and RealHand; solver type, order, steps and starting noise change the rate; FID does not track it | a loss or FID-like number will not track counts; select checkpoints and samplers on the count read |
| Understanding Hallucinations through Mode Interpolation | 2406.09358, NeurIPS 2024 [venue R] [A] | smooth scores interpolate between nearby modes and create shape combinations absent from data; high trajectory variance in the last steps flags them, removing over 95% of hallucinations while keeping 96% of in-support samples | a merged red-blue object is mode interpolation; trajectory variance is a free second opinion beside the untrusted counter |
| Laplacian Score Sharpening | 2511.07496, arXiv [A] | an inference-time score adjustment using the score's Laplacian reduces mode-interpolation hallucinations on toy and image data | a cheap sampler-side probe against merges; low prior, since sampler-side fixes have failed here |
| Local Intrinsic Dimension Unveils Hallucinations | 2605.05026, NeurIPS 2026 [A] | structural hallucinations are instabilities on the model's manifold; deflating local intrinsic dimension during sampling reduces them | same family as the row above |
| Text-to-Image Diffusion Models Cannot Count | 2503.06884, arXiv [A] | T2ICountBench: state-of-the-art models fail numeric constraints and prompt refinement does not help | background only |
| YOLO-Count | 2508.00728, ICCV 2025 [A] | a differentiable counter regressing a "cardinality map" that accounts for object size and spread, used for gradient guidance | the cardinality map is a usable auxiliary training target for delta; its guidance use is the closed family |
| D2D | 2510.19278, NeurIPS 2026 [A] | turns non-differentiable detectors into differentiable critics for count guidance | guidance family, closed here |
| CountDiffusion | 2505.04347, arXiv [A] | one-step x0-prediction, count it, then correct by attention guidance | the count-then-correct loop; its correction step needs cross-attention |
| ATHENA | 2603.19676, arXiv [A] | estimates counts from intermediate representations and applies count-aware noise corrections early, before structural errors set | supports acting early; test-time only |
| NUMINA | 2604.08546, CVPR 2026 [A] | identify-then-guide count alignment for text-to-video from attention-derived layouts | attention steering; does not transfer |
| CountSteer | 2511.11253, AAAI 2026 workshop [A] | attention steering for counts | does not transfer |

## Composition of separately trained models and the missing interaction

| Paper | Id and venue | Finding | What it would mean for Method A |
|---|---|---|---|
| Unsupervised Decomposition and Recombination with Discriminator-Driven Diffusion | 2601.22057, arXiv [A] | a discriminator trained to tell single-source samples from recombined ones, with the generator trained to fool it, improves recombination on CLEVR among others (FID, MIG, MCC) | the nearest published use of an adversarial signal for recombination on CLEVR; it reports FID and disentanglement, not counts, and the adversarial run here with R1 landed at 471 |
| Test-Time Compositional Generalization via Concept Discovery | 2605.07078, arXiv [A] | recovers density modes from a pretrained score, combines them into an analytic product-of-experts teacher, and distils it into a low-rank adapter | a product-of-experts teacher distilled into an adapter: the same shape as Method A, without contact data |
| A Diffusive Classification Loss for Energy-based Models | 2601.21025, ICML 2026 [A] | a classification objective across noise levels trains energies without the mode blindness of score matching, and helps model composition | mode blindness is relevant if counts are a mode-weighting error; a larger change than any experiment below |
| Compositional Image Decomposition (Decomp Diffusion) | 2406.19298, ICML 2024 [A] | each inferred component is its own diffusion model and components recombine | background for per-object experts |
| Learning to Be Different | 2610.27194, arXiv [title only] | component specialization in compositional diffusion policies | not read; listed so it is not missed |
| Local Mechanisms of Compositional Generalization (deepened) | 2509.16447, ICML 2026 [A in earlier review] | on location-conditioned CLEVR, models that generalize in count have local scores | pulls against adding global attention to delta; experiment 4 below tests the two against each other |

## Object-centric and instance-level generation

| Paper | Id and venue | Finding | What it would mean for Method A |
|---|---|---|---|
| CODA | 2601.01224, ICLR 2026 [A] | register slots absorb residual attention and reduce slot interference; a contrastive slot-to-image alignment loss improves object discovery and compositional generation | a contrastive per-object alignment term is a training-side way to keep two objects separate |
| GLASS | 2407.17929, CVPR 2025 [A] | slot attention with semantic and instance guidance applied to compositional generation of real scenes | per-object identity as a learned latent |
| SlotDiT | 2609.17414, BMVC 2026 [A] | a diffusion transformer operating in a slot latent space | per-object tokens inside a DiT; a larger architecture change |
| EC-Diffuser | 2412.18907, ICLR 2025 [venue R] [A] | an entity-centric transformer with object-level attention generalizes zero-shot to more objects than seen in training | attention over per-object tokens is one route to counting |
| InstanceDiffusion | 2402.03290, CVPR 2024 [venue R] [A] | per-instance conditions (points, boxes, masks) with a multi-instance sampler | layout given as input; changes the task |
| MIGC | 2402.05408, CVPR 2024 [A] | each instance shaded separately with instance-enhancement attention, then aggregated | divide-and-conquer per instance; needs layouts |
| ISAC | 2505.20935, ECCV 2026 [A] | training-free instance-to-semantic attention control for multi-instance generation | attention steering; does not transfer |

## Architecture for the correction

| Paper | Id and venue | Finding | What it would mean for Method A |
|---|---|---|---|
| An Analytic Theory of Creativity in Convolutional Diffusion Models | 2412.20292, ICML 2025 [venue R] [A] | locality and equivariance make convolutional models produce patch mosaics; self-attention U-Nets are predicted less well (median r squared about 0.77 on CIFAR10), with attention carving semantic coherence out of the mosaic | a purely local delta assembles patches and cannot enforce a whole-image count; attention is what adds coherence |
| EDM2 | 2312.02696, CVPR 2024 [venue R] [A] | magnitude-preserving layers and post-hoc EMA | the experts' own training rules; post-hoc EMA gives several effective checkpoints from one run for experiment 2 |
| Scaling Rectified Flow Transformers (SD3) | 2403.03206, ICML 2024 [venue R] [A] | biasing training noise levels toward perceptually relevant scales improves results | the noise-level distribution is a lever, behind experiment 3 |
| REPA | 2410.06940, ICLR 2025 [A] | aligning internal features with a pretrained encoder speeds diffusion transformer training over 17.5 times | an auxiliary feature target speeds learning; the toy's lever was training longer |
| Diffusion Model with Perceptual Loss | 2401.00110, arXiv [A] | the MSE objective shapes the learned distribution badly; a self-perceptual loss gives realistic samples without guidance | a loss change, not a count fix; low priority |

## Learning dynamics: why training longer worked on the toy

| Paper | Id and venue | Finding | What it would mean for Method A |
|---|---|---|---|
| Emergence of Hidden Capabilities | 2406.19370, NeurIPS 2024 [A] | concepts are learned in an order set by their signal in the data, and capabilities emerge suddenly during training | the count may be a late-learned concept; the toy's threefold training result fits |
| Swing-by Dynamics | 2410.08309, arXiv [A] | theory of the same sequential learning of compositional concepts | same |
| A Phase Transition in Diffusion Models | 2402.16991, arXiv [A] | high-level features are reconstructed or lost at a sharp threshold time; low-level features change smoothly | counts are a high-level feature set near one threshold |
| Dynamical Regimes of Diffusion Models | 2402.18491, arXiv [A] | a "speciation" transition early in the reverse process fixes gross structure | same |

## Losses, reward and preference fine-tuning

| Paper | Id and venue | Finding | What it would mean for Method A |
|---|---|---|---|
| Flow-GRPO | 2505.05470, NeurIPS 2025 [venue R] [A] | online policy-gradient RL on a flow model raised GenEval from 63% to 95% with nearly perfect object counts, with little reward hacking reported | the strongest published evidence that a reward on counts moves counts; needs a sampler with noise and a reward |
| Verifiable Visual Rewards | 2609.35641, arXiv [A] | rewards from a deterministic verifier on generated scenes of geometric objects; RL raised SD3.5 Medium on VVRBench from 2.8% to 28.3% and transferred to other benchmarks | CLEVR is a scene of geometric objects; a deterministic count verifier is the clean reward, avoiding detector rewards |
| CAST | 2609.39441, arXiv [A] | rewards each checkable atom (object, count, relation) separately, sets the RL window at the step where each model fixes object layout, and weights the loss spatially | reward counts separately from contact, and only over the steps where counts are set |
| DanceGRPO | 2505.07818, arXiv [A] | stable GRPO across diffusion and rectified flows | alternative to Flow-GRPO |
| Diffusion-DPO | 2311.12908, CVPR 2024 [venue R] [A] | preference optimization on image pairs through the denoising objective | the repo already holds a Diffusion-DPO objective for Paper 2's identity dial (commit 4c773f74); count-right against count-wrong pairs from the same seed is a direct reuse |
| RAFT | 2304.06767, TMLR [A] (before the window, kept as the plain baseline) | sample, keep the high-reward samples, fine-tune on them | the cheapest reward method: keep the count-right samples and continue denoising training on them |
| DRaFT | 2309.17400, ICLR 2024 [A] | backpropagate a differentiable reward through the last K sampling steps | needs a differentiable count; the cardinality map of YOLO-Count would serve |
| Adjoint Matching | 2409.08861, ICLR 2025 [venue R] [A] | reward fine-tuning as stochastic optimal control, needing a memoryless noise schedule | principled version of the row above |
| DDPO and DPOK | 2305.13301 and 2305.16381, NeurIPS 2023 for DPOK [A] (before the window) | policy-gradient reward fine-tuning, DPOK with a KL term | the earlier versions of Flow-GRPO |
| Pixel-wise RL (PXPO) | 2404.04356, arXiv [A] | per-pixel reward feedback in place of one scalar | a per-region count error as reward |

## Guidance and sampling

| Paper | Id and venue | Finding | What it would mean for Method A |
|---|---|---|---|
| Feynman-Kac steering | 2501.06848, ICML 2025 [venue R] [A] | particles resampled at intermediate steps by potentials from intermediate rewards | resample on the count read at the steps where counts are set; reported as a test-time-compute row |
| Inference-Time Scaling beyond Denoising Steps | 2501.09732, arXiv [A] | search over starting noises with verifiers | best-of-N over starting noise, which Demystifying Numerosity says is where counts come from |
| DAS | 2501.05803, ICLR 2025 [A] | SMC with tempering reaches fine-tuning-level reward without over-optimization | same family |
| ReNO | 2406.04312, NeurIPS 2024 [A] | optimizing the starting noise against rewards improves GenEval and T2I-CompBench for one-step models | noise optimization needs a differentiable reward and a one-step path |
| Twisted Diffusion Sampler | 2306.17775, NeurIPS 2023 [venue R] [A] (before the window) | asymptotically exact SMC for conditionals | background for the SMC rows |
| Restart Sampling | 2306.14878, NeurIPS 2023 [venue R] [A] (before the window) | alternating large forward noise and backward ODE contracts accumulated error | a sampler-error fix; the earlier review places counts in model error |
| Guidance in a Limited Interval | 2404.07724, NeurIPS 2024 [A] | guidance is harmful at high noise, unneeded at low noise, useful in the middle | timing matters for any added term; consistent with the push results |
| Autoguidance (deepened) | 2406.02507, NeurIPS 2024 [A] | guiding with a weaker version of the same model improves quality without losing variation | guide Method A with an early checkpoint of itself; cheap if checkpoints exist |
| CFG is a Predictor-Corrector | 2408.09000, arXiv [A] | classifier-free guidance does not sample the gamma-powered distribution; it is a denoise-and-sharpen corrector | why guidance-style pushes sharpen without counting |
| Discriminator Guidance | 2211.17091, ICML 2023 [A] (before the window) | a post-hoc discriminator corrects the score toward the data score | the closed push family |

## Parameter-efficient branches

| Paper | Id and venue | Finding | What it would mean for Method A |
|---|---|---|---|
| DoRA | 2402.09353, ICML 2024 [A] | splitting weights into magnitude and direction narrows LoRA's gap to full fine-tuning | relevant only if delta becomes an adapter on the experts in place of a separate network |
| Multi-LoRA Composition | 2402.16843, TMLR 2024 [A] | alternating or jointly applying several LoRAs per step composes them without training | a training-free composition baseline in the SuperDiff family |

## What to try first, ranked by payoff against cost

Each experiment changes one thing against Method A at width 192, uses the same 626 touching seeds, and is read on both numbers. The bar is the same for every training change unless stated: **counts right at least 340 of 626 (about 3.4 standard deviations above 297) while red meets blue stays at least 517 (the paste's level)**. A run that raises counts right but drops red meets blue below 517 is a trade, not a fix. Because the automatic counter is not fully trusted, any run that passes is confirmed by a blind hand count of 96 seeds drawn at random, scored alongside the same 96 seeds from Method A at width 192. GPU costs are given as multiples of the width-192 training run, because its hours are not in the files this review read.

1. **Find the sampler step where the count is set.** At each of the 32 Heun steps, run the counter on the x0-prediction D_new for 128 seeds, for the plain sum and for Method A, and plot the share of seeds whose step count equals the final count against the step. Nothing is trained; cost about 0.1 GPU-hours. Reason: CountCluster, ATHENA and the speciation papers place the count early, and Make It Count reads counts mid-sampling. Result: the step by which 90% of seeds hold their final count, which sets the noise band for experiments 3, 5 and 6. This is a measurement with no pass or fail.

2. **Pick the checkpoint by count, then train three times longer.** Save a checkpoint every tenth of training and read counts right on 256 tuning seeds (not the 626) at each; then continue the same run to three times its length. Cost about 2 times the width-192 run beyond the current one, plus 0.2 GPU-hours of reads. Reason: the toy's lever was training longer; capabilities emerge suddenly late in training (2406.19370); validation loss is the current selection rule and loss-like numbers do not track counting errors (2510.13080). Bar: the stated bar, on the checkpoint chosen on tuning seeds.

3. **Move training noise toward where counts are set.** Draw half of each batch from the current distribution (P_mean -0.8, P_std 1.6) and half from a log-uniform band over the sigmas experiment 1 finds (if it is not yet run, sigma 2 to 80). Same width, same length. Cost 1 times the width-192 run. Reason: counts are decided at high noise (2508.10710, 2402.18491, 2510.11117), and the current draw places only about 7% of samples above sigma 4.5. SD3 (2403.03206) shows the noise-level distribution is a real lever. Bar: the stated bar.

4. **Give delta a view of the whole picture.** Add a second downsample to 16 by 16 with one self-attention block there, matched in weight count to width 192 by lowering width. Cost about 1.2 times the width-192 run. Reason: a count is a global computation (2406.10210); purely local convolutional models assemble patch mosaics and attention adds coherence (2412.20292); object-level attention counts beyond training (2412.18907). Against it, 2509.16447 finds local scores generalize in count on CLEVR, so this is a real test with either answer informative. Bar: the stated bar, and report the 38-pixel delta and the attention delta on the same seeds.

5. **Preference fine-tune on count-right against count-wrong pairs.** From Method A at width 192, sample 4 draws per training-set count and starting noise, pair a count-right draw with a count-wrong draw of the same count, and fine-tune delta with the Diffusion-DPO objective already in the repo, plus the denoising loss on real scenes as the anchor. A cheaper variant is RAFT: keep the count-right draws and continue denoising training on them mixed with real scenes. Cost about 0.5 to 1 times the width-192 run including sampling. Reason: rewards on counts moved GenEval to near-perfect counts (2505.05470); verifier rewards on synthetic geometric scenes transfer (2609.35641); rewarding counts separately helps (2609.39441). Risk: the reward is the untrusted counter, so the hand count of 96 seeds is required here before any claim. Bar: the stated bar, and red meets blue may not fall more than 25 seeds below 539.

6. **Add an auxiliary per-colour centre map.** A small head on delta's 32 by 32 features predicts, for red and for blue, a heatmap with a Gaussian at each object's centre, supervised from the joint pack's masks, trained beside the unchanged denoising loss with weight 0.1. The head is discarded at sampling. Cost 1 times the width-192 run plus mask preprocessing. Reason: YOLO-Count's cardinality map is a count-shaped training target; CODA's per-object alignment keeps objects apart; REPA shows an auxiliary feature target speeds learning. It differs from the closed presence penalty because it shapes delta's features and never pushes pixels. Bar: the stated bar.

7. **Resample particles on the count at the steps where it is set.** Run 8 particles per seed, read counts on the x0-prediction at the steps experiment 1 finds, and resample by count agreement (Feynman-Kac steering, 2501.06848). Cost about 8 times sampling, roughly 0.5 GPU-hours on the 626 seeds. Reason: counts follow the starting noise (2510.11117) and noise search with a verifier scales (2501.09732). It is reported as a test-time-compute row beside the paste given the same best of 8, because without that the comparison is mixed. Bar: counts right above the paste's best of 8 by at least 25 seeds.

## What not to try

**Gradient count guidance in any form** (Counting Guidance 2306.17567, CountDiffusion 2505.04347, D2D 2510.19278, YOLO-Count's guidance mode 2508.00728). These add a critic's gradient to the score, the family closed here at 56 to 68 of 626 with purple; a better critic does not change that guidance at high noise is harmful (2404.07724) and that guidance sharpens without counting (2408.09000).

**Cross-attention and attention-map steering** (CountCluster 2508.10710, CountSteer 2511.11253, NUMINA 2604.08546, ISAC 2505.20935, and Attend-and-Excite from the earlier review). They edit text-token attention maps, and the EDM2 experts are class-conditioned with no text tokens. Their timing finding is kept, their mechanism is not.

**Width or data alone as the count fix.** Demystifying Numerosity (2510.11117) finds scaling model and data does not improve counting; widths 96 to 192 moved red meets blue from 510 to 539, and width 384 should be read for counts right before any further widening.

**More MCMC, Langevin or Feynman-Kac correctors as a fix for model error.** Catastrophic Compositional Generation (2606.23920, in the earlier review) shows score error dominates when the composed target lies outside the experts' data, and these correctors fix sampling error only; the Langevin run here is closed. Laplacian sharpening (2511.07496) and intrinsic quenching (2605.05026) are the same kind of sampler-side fix and carry the same low prior.

**A second adversarial run as the count fix.** 2601.22057 makes a recombination discriminator work on CLEVR, but measures FID and disentanglement, not counts, and the run here with R1 reached 471.

**Layout-first generation with given boxes or masks** (InstanceDiffusion 2402.03290, MIGC 2402.05408, LLM-grounded Diffusion 2305.13655). They fix counts by supplying the layout, which changes the task from composing experts to rendering a given layout; a comparison against Method A would differ on two axes at once.
