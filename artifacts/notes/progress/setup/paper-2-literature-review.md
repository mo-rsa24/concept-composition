# Paper 2: what the literature offers for judges, reward training and dials

A review run on 2026-11-29 for the question "what is Paper 2 missing that published work already solves". All 72 arXiv ids were checked against the arXiv API and returned their expected titles; one item without an arXiv id (a NeurIPS 2026 poster on verifier choice) is unverified. Figures marked *(memory)* were recalled, not re-read, and must be checked before they reach the paper.

## The one gap no paper covers

No benchmark reports human agreement for fine-grained species identity inside a two-subject picture: every benchmark checks "a bird", not "a hawk and not an osprey". Paper 2's blind-called set of 240 test pictures (and the labelled set behind it) is a contribution in itself.

## Judges for multi-subject composition

| Paper | Id | What it checks and finds | For Paper 2 |
|---|---|---|---|
| TIFA | 2303.11897 (ICCV 2023) | LLM-written questions answered by a VQA model; weak on counting | atomic questions are the right shape; the VQA backbone cannot tell close species apart |
| DSG | 2310.18235 (ICLR 2024) | TIFA with dependency-ordered questions | same idea, fewer invalid questions |
| GenEval | 2310.11513 (NeurIPS 2023) | detector checks presence, count, colour, position | cheap; COCO classes only, so no fine-grained identity |
| GenEval 2 / Soft-TIFA | 2512.16853 (2025) | GenEval has drifted from humans; soft scores on atomic primitives track humans better than holistic VQAScore | score "two birds", "one hawk", "one osprey" separately |
| T2I-CompBench(++) | 2307.06350 | a different judge per category; GORS fine-tunes a LoRA on reward-selected samples | early precedent for a LoRA trained on a judge's selections |
| VQAScore / GenAI-Bench | 2404.01291, 2406.13743 (ECCV 2024) | P("Yes") from CLIP-FlanT5 (about 3B, open weights); beats TIFA and DSG on compositional prompts; differentiable in principle | the cheapest judge to test first; unproven on look-alike species |
| Gecko | 2404.16820 | metric rankings change with prompt category and rating template | measure agreement on our own pairs |
| Evaluating the Evaluators | 2509.21227 | 12 metrics compared; no metric wins every category | pick a judge per property |
| CompAlign | 2505.11178 | VQA models give poor feedback on complex compositions | do not rely on a VQA reward alone |
| DreamBench++ | 2406.16855 | a prompted GPT-4o judge reaches human-level agreement on subject fidelity | supports a frontier vision-language model as the judge |
| When Identities Collapse | 2603.26078 (CVPRW 2026) | global CLIP metrics score identity-collapsed clones highly | our "drawn twice" failure; CLIP-style judges are blind to it |
| T2ICountBench; NumBench | 2503.06884; 2608.28206 | models cannot count; calibrated detectors judge counts | judge counts with detectors |
| UnifiedReward; VisionReward | 2503.05236; 2412.21059 | open 7B-class reward models | candidates to fine-tune as the distilled judge |

## Reward training with slow or non-differentiable rewards

| Paper | Id | Finding | For Paper 2 |
|---|---|---|---|
| DDPO | 2305.13301 (ICLR 2024) | policy gradient with a black-box reward; tens of thousands of calls *(memory)* | about 10 times our call budget |
| DPOK | 2305.16381 (NeurIPS 2023) | online RL with KL, on LoRA; about 20k calls *(memory)* | LoRA-only precedent |
| D3PO; Diffusion-DPO | 2311.13231; 2311.12908 (CVPR 2024) | preference pairs, no reward model; Diffusion-DPO trains SDXL | best fit for Claude's pairwise picks; a few thousand pairs is normal |
| SPO | 2406.04314 | step-aware preference optimisation | credit on early steps |
| ReFL | 2304.05977 | backpropagates the reward from one late step | the same lateness as the first identity dial |
| DRaFT; AlignProp | 2309.17400; 2310.03739 | backpropagate through the sampler into LoRA; need a differentiable reward | the current design; needs an accurate distilled judge |
| DreamSync | 2311.17946 | generate, filter with a VQA judge, fine-tune a LoRA on SDXL, repeat | closest recipe to Claude as the reward without gradients |
| IterComp | 2410.07171 (ICLR 2025) | one reward model per composition property | supports a reward per dial |
| LOOP | 2503.00897 (TMLR 2026) | sample-efficient PPO when reward calls are expensive | read before choosing an RL method |
| Flow-GRPO; DanceGRPO; DiffusionNFT | 2505.05470; 2505.07818; 2509.16117 | GRPO family; strong counting gains; hundreds of thousands of calls | too many calls for Claude |
| CAST | 2609.39441 (2026) | per-atom rewards (object, count, attribute, relation), training window set at the measured step where each model fixes objects | directly matches the dials |
| Rethinking RL for diffusion | 2602.04663 (ICML 2026) | the likelihood estimate matters more than the loss | design note for an RL route |

Preference pairs (Diffusion-DPO, D3PO) and filter-then-fine-tune (DreamSync, GORS) fit a budget of a few thousand calls; online policy gradient does not.

## Multi-subject separation and binding

Training-free attention methods (Structured Diffusion 2212.05032, Attend-and-Excite 2301.13826, A-STAR 2306.14544, Divide & Bind 2307.10864, SynGen 2306.08877) act mostly early and are baselines. Bounded Attention (2403.16990, ECCV 2024) targets leakage between semantically similar subjects on SDXL and is the most relevant baseline. Be Decisive (2505.21488) shows the layout is decided by the initial noise. MuDI (2404.04243) was already tried as a judge. Similar-subject MMDiT (2411.18301) adds early-step losses and a similar-subject benchmark usable as an outside test set. MultiCrafter (2509.21953) trains an identity reward by Hungarian matching of subjects. Make It Count (2406.10210) corrects counts at an early step. TokenCompose (2312.03626) and ToMe (2411.07132) are light trained or training-free binding fixes. **Concept Sliders (2311.12092, ECCV 2024): one rank-4 LoRA per attribute, composable on SDXL, the closest precedent for the dials.** Layout routes: RPG 2401.11708, MIGC 2402.05408, InitNO 2404.04650.

## Composing several adapters

Interference is reported almost everywhere: Mix-of-Show 2305.18292 and Orthogonal Adaptation 2312.02432 (fixed by fusion or orthogonal subspaces), ZipLoRA 2311.13600, K-LoRA 2502.18461, LoRA.rar 2412.05148 (learned merge weights), Multi-LoRA Composition 2402.16843 and 2606.03792 (switching per timestep beats merging weights), LoRA Soups 2410.13025, LoRAtorio 2508.11624, TARA 2508.08812, MultLFG 2505.20525. Concept Sliders reports 50 or more sliders composing with little loss. Expect interference between dials; train them in orthogonal subspaces or switch them by timestep window.

## When layout, count and identity are decided

Coarse content at high noise (2204.00227); semantic edits work early (Asyrp 2210.10960); class identity is fixed at a critical early time (2402.16991, 2402.18491); shape is reconstructed early (2405.15330); cross-attention converges in the first steps (T-GATE 2404.02747); guidance helps most in the middle steps (2404.07724); layout and count fixed very early (2505.21488, 2406.10210, 2603.05769). The last 10 of 50 steps come after identity is fixed; the dial window belongs at roughly steps 5 to 20, measured per model as CAST does.

## What to use first, ranked by payoff against cost

1. Score the 240 blind-called test pictures with VQAScore and Soft-TIFA-style atomic questions; if agreement with the blind calls reaches 200 of 240 on a property, use that score as the reward for it.
2. Measure when identity locks on SDXL with CO3: branch from steps 0, 5, 10, 15, 20, 30 and 40 with fresh noise on about 20 pairs, have Claude call each branch, and set the window from the step where the call stops changing.
3. Move identity training to preference pairs (Diffusion-DPO or D3PO on a rank-4 LoRA, 2,000 to 4,000 Claude pairwise picks) or DreamSync-style filter-then-fine-tune rounds.
4. Use Bounded Attention and the similar-subject test set (2411.18301) as baselines and an outside test set.
5. Plan for interference between dials (Concept Sliders, Orthogonal Adaptation): test dials in pairs before stacking.
