# Paper 1 literature register: every paper the deep dive cites, checked, and what it missed

This register checks each paper the 49-page external assessment cites (`sources/paper-1-deep-dive-verbatim.pdf`,
35 numbered references, 2 unnumbered ones, and "CountGen", which it cites four times without a reference), and the
papers Paper 1 needs that the assessment does not cite. One row per paper lives in `02-literature-register.jsonl`
(fields: what the paper does, its assumptions, its findings with numbers, how it differs from Paper 1, whether it was
tried here, what would be new for us, the experiment that would decide it, whether the PDF cites it and whether the
PDF describes it correctly). This page is the readable index of that file.

**How each paper was checked.** Every arXiv id was opened through the arXiv API (title, authors, abstract and the
author-supplied comment or journal reference) and its title matched. Papers without an arXiv record were resolved by
DOI through Crossref. Venues come from the arXiv comment or journal reference, from the proceedings page the PDF
links (each of its 13 proceedings links was opened and resolved to the right paper), or from the conference page
found by web search; where none of these was checked, the venue column says so and `peer_reviewed` is `unknown`.
Where a claim depended on a method's details, the paper itself was read: Feynman-Kac Correctors (Table 1,
Propositions 3.3 and D.4), Mechanisms of Projective Composition (section 5, Appendix F), Local Mechanisms (the
intervention), Catastrophic Compositional Generation (Theorem 3, sections 5.2 and 5.3), On the Collapse of Generative
Paths (section 2, Theorem 2.1), Logical Guidance (section 3.1), SuperDiff (the AND operator) and ControlNet
(section 4.5 and the architecture), from the shelf PDFs under the learning tree's
`papers/deep-learning/diffusion-models/` or the arXiv HTML. Every cited paper exists; no citation in the PDF is
invented. Numbers in this register are copied from the abstract or section named in the row.

**Counts.** 91 papers: 37 the PDF cites (all verified to exist) and 54 it does not. By topic: composition and
product of experts 17, product sampling and distillation 13, object-centric and relational 13, counting and object
preservation 12, sample efficiency and compositional learning 12, adaptation and pretraining 9, evaluation and
methodology 7, medical 6, meta-learning across pairs 2. Of the 37 cited papers, 28 are described correctly, and 9 are
described partly correctly; none is described wholly wrongly.

## Words this uses

- **The product** is the distribution p_R p_B / p_E that the red, blue and empty experts define together. **The
  sampling gap** is the difference between the plain sum of the experts' predictions and the denoiser of that
  product; **the interaction gap** is the difference between the product and the real joint distribution of
  touching scenes (the PDF's section 1.1).
- **The 626** are the 626 touching evaluation seeds every Paper 1 read uses; **the best version** is the correction
  with the centre head and layout repair (442 of 626 both counts right, blind).
- **Run ids** such as P1-bj are the project's own, defined in `artifacts/notes/progress/setup/supervisor.md`.

## Contents

- [The register by topic](#the-register-by-topic)
- [Where the PDF misdescribes a paper](#where-the-pdf-misdescribes-a-paper)
- [Where the PDF presents published work as new](#where-the-pdf-presents-published-work-as-new)
- [Overlooked methods worth testing](#overlooked-methods-worth-testing)
- [What could not be verified](#what-could-not-be-verified)

## The register by topic

Columns: the year beside each paper is its first public posting (arXiv or journal); **Cited** gives the PDF pages that cite the paper (blank when it does not); **PDF accurate** is the verdict
on how the PDF describes it; **Tried here** points at the project's run or note. The full row, with the deciding
experiment, is in the JSONL under the same id.

### Composition and product of experts (17)

| Id | Paper | Venue | Cited | PDF accurate | Tried here |
|---|---|---|---|---|---|
| LIT-001 | [Compositional Visual Generation with Composable Diffusion Models](https://arxiv.org/abs/2206.01714) (Liu et al., 2022) | ECCV 2022 |  | not cited | yes |
| LIT-002 | [Reduce, Reuse, Recycle: Compositional Generation with Energy-Based Diffusion Models and MCMC](https://arxiv.org/abs/2302.11552) (Du et al., 2023) | ICML 2023 (PMLR 202) | 5, 6, 10, 12, 32, 44, 46 | partly | partly |
| LIT-003 | [Mechanisms of Projective Composition of Diffusion Models](https://arxiv.org/abs/2502.04549) (Bradley et al., 2025) | ICML 2025 (PMLR 267) | 5, 9, 10, 23, 24, 25, 31, 42 | partly | partly (P1-bl) |
| LIT-004 | [Local Mechanisms of Compositional Generalization in Conditional Diffusion](https://arxiv.org/abs/2509.16447) (Bradley, 2025) | ICML 2026 (PMLR 306, spotlight) | 16, 18, 19, 31, 32, 46 | partly | partly (P1-k) |
| LIT-005 | [The Superposition of Diffusion Models Using the Itô Density Estimator](https://arxiv.org/abs/2412.17762) (Skreta et al., 2024) | ICLR 2025 (spotlight) |  | not cited | partly (P1-d) |
| LIT-006 | [Feynman-Kac Correctors in Diffusion: Annealing, Guidance, and Product of Experts](https://arxiv.org/abs/2503.02819) (Skreta et al., 2025) | ICML 2025 (PMLR 267, spotlight) | 6, 9, 10, 12, 13, 14, 37, 44, 46 | partly | yes, running (P1-bj, P1-bk, P1-bl) |
| LIT-007 | [Logical Guidance for the Exact Composition of Diffusion Models](https://arxiv.org/abs/2602.05549) (Alesiani et al., 2026) | ICML 2026 (PMLR 306) |  | not cited | no |
| LIT-008 | [CoInD: Enabling Logical Compositions in Diffusion Models](https://arxiv.org/abs/2503.01145) (Gaudi et al., 2025) | ICLR 2025 |  | not cited | no |
| LIT-009 | [Compositional Generative Modeling from Decentralized Data](https://arxiv.org/abs/2606.10153) (Morshed and Boddeti, 2026) | ICML 2026 |  | not cited | no run |
| LIT-010 | [Catastrophic Compositional Generation: Why Vanilla Diffusion Models Fail to Extrapolate](https://arxiv.org/abs/2606.23920) (Soiffer et al., 2026) | arXiv preprint |  | not cited | no run |
| LIT-011 | [On the Collapse of Generative Paths: A Criterion and Correction for Diffusion Steering](https://arxiv.org/abs/2512.10339) (Lee et al., 2025) | ICML 2026 |  | not cited | no |
| LIT-012 | [Compositional Sculpting of Iterative Generative Processes](https://arxiv.org/abs/2309.16115) (Garipov et al., 2023) | NeurIPS 2023 |  | not cited | partly |
| LIT-013 | [Product of Experts for Visual Generation](https://arxiv.org/abs/2506.08894) (Zhang et al., 2025) | arXiv preprint (no venue in its record) |  | not cited | no |
| LIT-014 | [MCMC-Correction of Score-Based Diffusion Models for Model Composition](https://arxiv.org/abs/2307.14012) (Sjöberg et al., 2023) | Entropy 28(3):351, 2026 |  | not cited | no |
| LIT-015 | [Unsupervised Decomposition and Recombination with Discriminator-Driven Diffusion Models](https://arxiv.org/abs/2601.22057) (Wang et al., 2026) | arXiv preprint |  | not cited | yes |
| LIT-016 | [From Global to Factor-Wise Expert Composition in Discrete Diffusion Models](https://arxiv.org/abs/2607.11758) (Huang et al., 2026) | arXiv preprint |  | not cited | partly (P1-a) |
| LIT-017 | [Improving Compositional Generation with Diffusion Models Using Lift Scores](https://arxiv.org/abs/2505.13740) (Yu and Gao, 2025) | ICML 2025 |  | not cited | no |

### Product sampling and distillation (13)

| Id | Paper | Venue | Cited | PDF accurate | Tried here |
|---|---|---|---|---|---|
| LIT-018 | [Practical and Asymptotically Exact Conditional Sampling in Diffusion Models](https://arxiv.org/abs/2306.17775) (Wu et al., 2023) | NeurIPS 2023 | 15, 44 | true | yes, running (P1-bk) |
| LIT-019 | [Diffusion probabilistic modeling of protein backbones in 3D for the motif-scaffolding problem](https://arxiv.org/abs/2206.04119) (Trippe et al., 2022) | ICLR 2023 |  | not cited | no |
| LIT-020 | [A General Framework for Inference-time Scaling and Steering of Diffusion Models](https://arxiv.org/abs/2501.06848) (Singhal et al., 2025) | ICML 2025 (PMLR 267) |  | not cited | yes (P1-o) |
| LIT-021 | [Annealed Flow Transport Monte Carlo](https://arxiv.org/abs/2102.07501) (Arbel et al., 2021) | ICML 2021 (PMLR 139) | 13 | true | no |
| LIT-022 | [Particle Denoising Diffusion Sampler](https://arxiv.org/abs/2402.06320) (Phillips et al., 2024) | ICML 2024 |  | not cited | no |
| LIT-023 | [Composition and Control with Distilled Energy Diffusion Models and Sequential Monte Carlo](https://arxiv.org/abs/2502.12786) (Thornton et al., 2025) | arXiv preprint |  | not cited | no |
| LIT-024 | [Amortizing intractable inference in diffusion models for vision, language, and control](https://arxiv.org/abs/2405.20971) (Venkatraman et al., 2024) | NeurIPS 2024 |  | not cited | no |
| LIT-025 | [Iterative Importance Fine-tuning of Diffusion Models](https://arxiv.org/abs/2502.04468) (Denker et al., 2025) | arXiv preprint |  | not cited | no |
| LIT-026 | [Progressive Distillation for Fast Sampling of Diffusion Models](https://arxiv.org/abs/2202.00512) (Salimans and Ho, 2022) | ICLR 2022 | 14, 37, 44 | partly | no |
| LIT-027 | [DEFT: Efficient Fine-Tuning of Diffusion Models by Learning the Generalised $h$-transform](https://arxiv.org/abs/2406.01781) (Denker et al., 2024) | NeurIPS 2024 |  | not cited | partly |
| LIT-028 | [Diffusion-free Score Matching for Exact Conditional Sampling](https://arxiv.org/abs/2611.09758) (Wedenig and Peharz, 2026) | arXiv preprint |  | not cited | no |
| LIT-029 | [Refining Generative Process with Discriminator Guidance in Score-based Diffusion Models](https://arxiv.org/abs/2211.17091) (Kim et al., 2022) | ICML 2023 |  | not cited | yes |
| LIT-030 | [Correction Training for Diffusion Models](https://arxiv.org/abs/2610.14136) (Ahn et al., 2026) | arXiv preprint (October 2026) | 30, 47 | true | yes (P1-e, P1-u) |

### Adaptation and pretraining (9)

| Id | Paper | Venue | Cited | PDF accurate | Tried here |
|---|---|---|---|---|---|
| LIT-031 | [Adding Conditional Control to Text-to-Image Diffusion Models](https://arxiv.org/abs/2302.05543) (Zhang et al., 2023) | ICCV 2023 | 19, 20, 22, 29, 32, 33, 38, 44, 46 | partly | yes, running (P1-bi) |
| LIT-032 | [T2I-Adapter: Learning Adapters to Dig out More Controllable Ability for Text-to-Image Diffusion Models](https://arxiv.org/abs/2302.08453) (Mou et al., 2023) | AAAI 2024 | 21, 22, 44, 46 | true | no |
| LIT-033 | [DiffFit: Unlocking Transferability of Large Diffusion Models via Simple Parameter-Efficient Fine-Tuning](https://arxiv.org/abs/2304.06648) (Xie et al., 2023) | ICCV 2023 | 21, 22, 29, 38, 44, 46 | true | no (P1-be, P1-bf, P1-r) |
| LIT-034 | [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685) (Hu et al., 2021) | not stated in its arXiv record |  | not cited | yes (P1-be, P1-bf, P1-r) |
| LIT-035 | [DreamBooth: Fine Tuning Text-to-Image Diffusion Models for Subject-Driven Generation](https://arxiv.org/abs/2208.12242) (Ruiz et al., 2022) | CVPR 2023 | 33 | true | no |
| LIT-036 | [Multi-Concept Customization of Text-to-Image Diffusion](https://arxiv.org/abs/2212.04488) (Kumari et al., 2022) | not stated in its arXiv record |  | not cited | no |
| LIT-037 | [Conditional Distribution Modelling for Few-Shot Image Synthesis with Diffusion Models](https://arxiv.org/abs/2404.16556) (Gupta et al., 2024) | ACCV 2024 | 33 | true | no |
| LIT-038 | [Readout Guidance: Learning Control from Diffusion Features](https://arxiv.org/abs/2312.02150) (Luo et al., 2023) | CVPR 2024 |  | not cited | partly |
| LIT-039 | [All Seeds Are Not Equal: Enhancing Compositional Text-to-Image Generation with Reliable Random Seeds](https://arxiv.org/abs/2411.18810) (Li et al., 2024) | not stated in its arXiv record (project notes recall ICLR 2025, unchecked) |  | not cited | yes (P1-be, P1-bf, P1-r) |

### Counting and object preservation (12)

| Id | Paper | Venue | Cited | PDF accurate | Tried here |
|---|---|---|---|---|---|
| LIT-040 | [Make It Count: Text-to-Image Generation with an Accurate Number of Objects](https://arxiv.org/abs/2406.10210) (Binyamin et al., 2024) | CVPR 2025 | 16, 23 | partly | yes (P1-x) |
| LIT-041 | [Demystifying Numerosity in Diffusion Models -- Limitations and Remedies](https://arxiv.org/abs/2510.11117) (Zhao et al., 2025) | arXiv preprint |  | not cited | partly (P1-i) |
| LIT-042 | [CountCluster: Training-Free Object Quantity Guidance with Cross-Attention Map Clustering for Text-to-Image Generation](https://arxiv.org/abs/2508.10710) (Lee et al., 2025) | arXiv preprint (under review per its record) |  | not cited | partly (P1-i, P1-j) |
| LIT-043 | [Counting Guidance for High Fidelity Text-to-Image Synthesis](https://arxiv.org/abs/2306.17567) (Kang et al., 2023) | WACV 2025 |  | not cited | yes as a family |
| LIT-044 | [When Do Diffusion Models learn to Generate Multiple Objects?](https://arxiv.org/abs/2605.00273) (Jeong et al., 2026) | ICML 2026 |  | not cited | no run |
| LIT-045 | [Understanding Hallucinations in Diffusion Models through Mode Interpolation](https://arxiv.org/abs/2406.09358) (Aithal et al., 2024) | not stated in its arXiv record (project notes recall NeurIPS 2024, unchecked) |  | not cited | no |
| LIT-046 | [Occlusion-Aware Text-To-Image Generation](https://arxiv.org/abs/2607.03488) (Ngo et al., 2026) | arXiv preprint |  | not cited | partly |
| LIT-047 | [ComposeAnything: Composite Object Priors for Text-to-Image Generation](https://arxiv.org/abs/2505.24086) (Khan et al., 2025) | WACV 2027 (accepted, per its comment) |  | not cited | no |
| LIT-048 | [Training-free Conditional Object Composition for Multi-object Image Generation with Diffusion Models](https://arxiv.org/abs/2611.00804) (Wang and Lin, 2026) | TAAI 2026 (per its comment) |  | not cited | no |
| LIT-049 | [Steer Away From Mode Collisions: Improving Composition In Diffusion Models](https://arxiv.org/abs/2509.25940) (Dutta et al., 2025) | ICLR 2026 |  | not cited | partly |
| LIT-050 | [Keystone: Judging Previews at Key Steps for Test-Time Search in Diffusion Models](https://arxiv.org/abs/2611.25530) (Fan et al., 2026) | arXiv preprint |  | not cited | partly (P1-aj) |
| LIT-051 | [ATHENA: Adaptive Test-Time Steering for Improving Count Fidelity in Diffusion Models](https://arxiv.org/abs/2603.19676) (Sepehri et al., 2026) | arXiv preprint |  | not cited | partly (P1-ah, P1-x) |

### Object-centric and relational (13)

| Id | Paper | Venue | Cited | PDF accurate | Tried here |
|---|---|---|---|---|---|
| LIT-052 | [Object-Centric Learning with Slot Attention](https://arxiv.org/abs/2006.15055) (Locatello et al., 2020) | NeurIPS 2020 |  | not cited | yes (P1-az, P1-y) |
| LIT-053 | [SlotDiffusion: Object-Centric Generative Modeling with Diffusion Models](https://arxiv.org/abs/2305.11281) (Wu et al., 2023) | NeurIPS 2023 (spotlight) | 18, 44 | true | partly |
| LIT-054 | [Object-Centric Slot Diffusion](https://arxiv.org/abs/2303.10834) (Jiang et al., 2023) | NeurIPS 2023 (spotlight) |  | not cited | partly |
| LIT-055 | [Interaction Networks for Learning about Objects, Relations and Physics](https://arxiv.org/abs/1612.00222) (Battaglia et al., 2016) | NeurIPS 2016 | 16, 18, 34, 44 | true | no |
| LIT-056 | [Relational inductive biases, deep learning, and graph networks](https://arxiv.org/abs/1806.01261) (Battaglia et al., 2018) | arXiv preprint (position and review paper) |  | not cited | no |
| LIT-057 | [Bottom-up Object Detection by Grouping Extreme and Center Points](https://arxiv.org/abs/1901.08043) (Zhou et al., 2019) | not stated in its arXiv record | 18 | partly | yes as a concept (P1-n) |
| LIT-058 | [Objects as Points](https://arxiv.org/abs/1904.07850) (Zhou et al., 2019) | arXiv record only (no venue stated) |  | not cited | yes as a concept (P1-n) |
| LIT-059 | [GLIGEN: Open-Set Grounded Text-to-Image Generation](https://arxiv.org/abs/2301.07093) (Li et al., 2023) | not stated in its arXiv record | 18, 19, 25 | true | partly |
| LIT-060 | [OcclusionFormer: Arranging Z-Order for Layout-Grounded Image Generation](https://arxiv.org/abs/2605.21343) (Li and Ding, 2026) | ICML 2026 |  | not cited | partly (P1-y) |
| LIT-061 | [Image Generation from Scene Graphs](https://arxiv.org/abs/1804.01622) (Johnson et al., 2018) | CVPR 2018 |  | not cited | no |
| LIT-062 | [Learning to Compose Visual Relations](https://arxiv.org/abs/2111.09297) (Liu et al., 2021) | NeurIPS 2021 (spotlight) |  | not cited | no |
| LIT-063 | [Compositional Image Decomposition with Diffusion Models](https://arxiv.org/abs/2406.19298) (Su et al., 2024) | ICML 2024 |  | not cited | no |
| LIT-064 | [An analytic theory of creativity in convolutional diffusion models](https://arxiv.org/abs/2412.20292) (Kamb and Ganguli, 2024) | not stated in its arXiv record (project notes recall ICML 2025, unchecked) |  | not cited | partly (P1-k) |

### Sample efficiency and compositional learning (12)

| Id | Paper | Venue | Cited | PDF accurate | Tried here |
|---|---|---|---|---|---|
| LIT-065 | [How Diffusion Models Learn to Factorize and Compose](https://arxiv.org/abs/2408.13256) (Liang et al., 2024) | NeurIPS 2024 | 29, 32, 38, 44, 46 | true | no run (P1-bc, P1-bd, P1-f) |
| LIT-066 | [How Compositional Generalization and Creativity Improve as Diffusion Models are Trained](https://arxiv.org/abs/2502.12089) (Favero et al., 2025) | ICML 2025 (PMLR 267) | 32, 34, 38, 44, 46 | true | no |
| LIT-067 | [Compositional Abilities Emerge Multiplicatively: Exploring Diffusion Models on a Synthetic Task](https://arxiv.org/abs/2310.09336) (Okawa et al., 2023) | NeurIPS 2023 |  | not cited | no |
| LIT-068 | [Patch Diffusion: Faster and More Data-Efficient Training of Diffusion Models](https://arxiv.org/abs/2304.12526) (Wang et al., 2023) | NeurIPS 2023 | 18, 19, 32, 34, 35, 38, 44, 46 | true | no |
| LIT-069 | [Training Generative Adversarial Networks with Limited Data](https://arxiv.org/abs/2006.06676) (Karras et al., 2020) | not stated in its arXiv record | 35 | true | no |
| LIT-070 | [Dual-Interrelated Diffusion Model for Few-Shot Anomaly Image Generation](https://arxiv.org/abs/2408.13509) (Jin et al., 2024) | CVPR 2025 | 38 | true | no |
| LIT-071 | [Training Data Protection with Compositional Diffusion Models](https://arxiv.org/abs/2308.01937) (Golatkar et al., 2023) | not stated in its arXiv record |  | not cited | no |
| LIT-072 | [Decentralized Diffusion Models](https://arxiv.org/abs/2501.05450) (McAllister et al., 2025) | not stated in its arXiv record |  | not cited | no |
| LIT-073 | [Test-Time Compositional Generalization in Diffusion Models via Concept Discovery](https://arxiv.org/abs/2605.07078) (Wang et al., 2026) | arXiv preprint |  | not cited | no |
| LIT-074 | [CFGComposer: Compositional Audio-Text-to-Motion Generation via Copula Score Correction](https://arxiv.org/abs/2611.15101) (Shi et al., 2026) | arXiv preprint |  | not cited | no |
| LIT-075 | [Factored Diffusion Policies:Compositionally Generalized Robot Control with a Single Score Network](https://arxiv.org/abs/2605.22596) (Mitra et al., 2026) | arXiv preprint |  | not cited | no |
| LIT-076 | [Discrete Copula Diffusion](https://arxiv.org/abs/2410.01949) (Liu et al., 2024) | ICLR 2025 |  | not cited | no |

### Meta-learning across pairs (2)

| Id | Paper | Venue | Cited | PDF accurate | Tried here |
|---|---|---|---|---|---|
| LIT-077 | [Model-Agnostic Meta-Learning for Fast Adaptation of Deep Networks](https://arxiv.org/abs/1703.03400) (Finn et al., 2017) | ICML 2017 (PMLR 70) | 35, 44 | true | no |
| LIT-078 | [HyperDreamBooth: HyperNetworks for Fast Personalization of Text-to-Image Models](https://arxiv.org/abs/2307.06949) (Ruiz et al., 2023) | not stated in its arXiv record |  | not cited | no |

### Evaluation and methodology (7)

| Id | Paper | Venue | Cited | PDF accurate | Tried here |
|---|---|---|---|---|---|
| LIT-079 | [GenEval: An Object-Focused Framework for Evaluating Text-to-Image Alignment](https://arxiv.org/abs/2310.11513) (Ghosh et al., 2023) | not stated in its arXiv record | 31, 32 | true | yes as a template |
| LIT-080 | [Improved Precision and Recall Metric for Assessing Generative Models](https://arxiv.org/abs/1904.06991) (Kynkäänniemi et al., 2019) | NeurIPS 2019 | 31, 39 | true | no |
| LIT-081 | [Extracting Training Data from Diffusion Models](https://arxiv.org/abs/2301.13188) (Carlini et al., 2023) | not stated in its arXiv record | 31, 39 | true | no |
| LIT-082 | [Accounting for Variance in Machine Learning Benchmarks](https://arxiv.org/abs/2103.03098) (Bouthillier et al., 2021) | MLSys 2021 | 28, 31, 32, 38, 46 | true | partly (P1-am) |
| LIT-083 | [CLEVR: A Diagnostic Dataset for Compositional Language and Elementary Visual Reasoning](https://arxiv.org/abs/1612.06890) (Johnson et al., 2016) | not stated in its arXiv record | 25, 31 | true | yes |
| LIT-084 | [Analyzing and Improving the Training Dynamics of Diffusion Models](https://arxiv.org/abs/2312.02696) (Karras et al., 2023) | not stated in its arXiv record | 30  | partly | yes |
| LIT-085 | [RePaint: Inpainting using Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2201.09865) (Lugmayr et al., 2022) | CVPR 2022 | 27, 32, 38 | true | partly |

### Medical (6)

| Id | Paper | Venue | Cited | PDF accurate | Tried here |
|---|---|---|---|---|---|
| LIT-086 | [Coexisting Bronchogenic Carcinoma and Pulmonary Tuberculosis in the Same Lobe: Radiologic Findings and Clinical Significance](https://doi.org/10.3348/kjr.2001.2.3.138) (Kim et al., 2001) | Korean Journal of Radiology 2(3):138 | 40 | true | not applicable |
| LIT-087 | [RadEdit: stress-testing biomedical vision models via diffusion image editing](https://arxiv.org/abs/2312.12865) (Pérez-García et al., 2023) | ECCV 2024 | 40, 43 | true | no |
| LIT-088 | [Lung nodule detection in chest X-rays using synthetic ground-truth data comparing CNN-based diagnosis to human performance](https://doi.org/10.1038/s41598-021-94750-z) (Schultheiss et al., 2021) | Scientific Reports 11, 15857 | 41, 42 | true | no |
| LIT-089 | [Medical diffusion on a budget: Textual Inversion for medical image generation](https://arxiv.org/abs/2303.13430) (Wilde et al., 2023) | MIDL 2024 (PMLR 250) | 42 | true | no |
| LIT-090 | [Nodule detection and generation on chest X-rays: NODE21 Challenge](https://arxiv.org/abs/2401.02192) (Sogancioglu et al., 2024) | IEEE Transactions on Medical Imaging, 2024 | 39, 43 | true | no |
| LIT-091 | [RoentMod: A Synthetic Chest X-Ray Modification Model to Identify and Correct Image Interpretation Model Shortcuts](https://arxiv.org/abs/2509.08640) (Cooke et al., 2025) | npj Digital Medicine, 2026 | 43 | true | no |

## Where the PDF misdescribes a paper

Nine of the 37 cited papers are described partly correctly. In order of how much the error matters to Paper 1:

1. **Make It Count and "CountGen" (LIT-040).** The PDF cites "CountGen, CVPR 2025" on pages 27, 28, 38, 44 and 46
   as the origin of instance detection and count repair, including the removal of redundant objects (page 27), and
   separately cites Make It Count (reference 7). They are one paper: CountGen is the method's name inside Make It
   Count. Its abstract says it detects over- and under-generation but repairs only under-generation, by predicting
   the shape and location of a missing object. Since 101 of the 184 remaining failures are too many objects, the
   removal mechanism the PDF proposes has no published origin in that paper and should be described as new work.
2. **Feynman-Kac Correctors (LIT-006).** The PDF calls the interaction term C_u = (s_R - s_E).(s_B - s_E) and its
   particle weight "my derivation" (pages 6, 12). FKC's Proposition 3.3 already gives the product-of-experts weight,
   which for exponent 1 is sigma_t^2 times the inner product of the two experts' scores, and its Table 1 conversion
   rules give the three-model signed case in a few lines (the product of noised densities with exponents 1, 1, -1
   differs from heat evolution by -sigma^2 a.b, matching the PDF's equation). The PDF's other FKC statement, that FKC
   tracks the product of the noised distributions rather than the noised clean product (page 10), is correct and is
   the most useful sentence about FKC in the document.
3. **Mechanisms of Projective Composition (LIT-003).** Correctly cited for the conditions of exact composition, but
   the PDF does not say that the paper's own CLEVR Experiment A is Paper 1's construction (single-object
   distributions composed over an empty-scene background), that its section 5.3 already names shadows and occlusion
   as what breaks the factorised condition, that its Remark 5.5 and Appendix F already relate the condition to
   orthogonal score differences (the PDF's section 1.3), or that its Lemma 5.7 is a published bound for approximate
   factorisation (the PDF's section 1.4 asks whether such a bound exists). This project showed Lemma 5.7 is false as
   printed (a counterexample with KL 2.88 against a printed bound of 0.89; the repaired form adds log Z).
4. **ControlNet (LIT-031).** Correct that it freezes the backbone, reuses pretrained blocks and joins through
   zero-initialised convolutions, and that training is robust from small (it reports no collapse at 1k images) to
   large datasets. The PDF's advice about the "124M copied expert" treats ControlNet as a whole-network copy;
   ControlNet copies only the 12 encoding blocks and the middle block and feeds the frozen decoder. The running
   copy-of-expert correction (P1-bi) is therefore ControlNet-inspired, not ControlNet's architecture, and an
   encoder-only copy is a cheaper variant missing from the PDF's variants A to E.
5. **Progressive Distillation (LIT-026).** Cited as the published origin of distilling the product correction
   (pages 14, 37). It distils a deterministic sampler into fewer steps of the same distribution; it does not learn a
   distribution from weighted particle samples. Closer precedents are listed in the next section.
6. **Reduce, Reuse, Recycle (LIT-002).** Correct for why summed noised scores are not the noised product's score.
   The confound table (page 32) cites it for "compare more integration steps without changing the score"; RRR adds
   MCMC corrector steps and does not study ODE step count. Its abstract also concludes that the sampler, not the
   model, causes composition failures, which the PDF does not weigh against Catastrophic Compositional Generation
   (LIT-010), the paper that argues the opposite for targets outside the experts' data.
7. **EDM2, Karras et al. CVPR 2024 (LIT-084).** Cited "for the effects of intermediate prediction errors" in the
   train-on-real, sample-on-composed discussion (page 30). EDM2 is about training dynamics (magnitude-preserving
   layers, post-hoc EMA); the relevant source there is Correction Training (LIT-030). Its second use, quality against
   model complexity, is correct.
8. **Bottom-up detection by extreme and centre points (LIT-057).** Cited as the origin of the object-centre head
   (page 18). It groups four extreme points with a centre; the same group's Objects as Points (CenterNet, LIT-058)
   is the paper that represents each object by its centre alone.
9. **Local Mechanisms of Compositional Generalization (LIT-004).** Correct on substance and venue (ICML 2026,
   spotlight); the reference list drops "in Conditional Diffusion" from the title, and the confound table (page 32)
   cites it for unequal-count tests, which it does not run (it tests more objects than trained, not unequal counts
   per colour).

Smaller reference-list slips that do not change any claim: Favero et al. is given as a "scholarly search" link
although its PMLR page exists (LIT-066); RadEdit's title is given as "RadEdit" only (LIT-087); the Scientific Reports
nodule paper is given without authors (Schultheiss et al., LIT-088); Patch Diffusion's smallest dataset (5,000
images) is still 10 to 100 times the 50 to 500 joint scenes the PDF proposes, which the PDF does not say (LIT-068).

## Where the PDF presents published work as new

The PDF labels these "new" or "my derivation". Each has a published precedent it does not cite, which changes how
Paper 1 may claim them.

| PDF item (page) | Published precedent | What it changes |
|---|---|---|
| Signed interaction term C_u and its particle weight (6, 12) | FKC Proposition 3.3 and Table 1 (LIT-006) | The diagnostic is an application of FKC, not a new result; the new part is measuring it on CLEVR |
| Orthogonal score differences as a sufficient condition (7) | Bradley et al. Remark 5.5 and Appendix F (LIT-003) | Cite Bradley; the PDF's constant-inner-product condition is the part that may be new, and the mathematical investigator should check it |
| An expert-only bound on the gap (7 to 8) | Bradley et al. Lemma 5.7 (LIT-003), false as printed; Catastrophic Compositional Generation Theorem 3 (LIT-010) | Start from the repaired Lemma 5.7 |
| The clean product may be undefined or non-normalisable (9 to 10) | On the Collapse of Generative Paths, Theorem 2.1 (LIT-011) | For exponents 1, 1, -1 on one shared schedule the criterion is 1 / alpha^2 > 0, so the product of the noised experts exists at every positive noise level for bounded images; only the clean endpoint remains open, which narrows the PDF's tau-regularised control to one question |
| Pretrain on product samples, adapt on joint samples (36, "a new idea") | DCFM-B distils composed experts into a student on expert-generated samples (LIT-009); a product-of-experts teacher distilled into a LoRA adapter (LIT-073); Correction Training distils refined predictions into the base model (LIT-030) | Still untested for touching objects, but not new as a training scheme |
| A learned correction for what the product omits (47, "avoid claiming novelty solely on a learned residual") | CFGComposer learns the "copula score" a product of two experts omits and adds it as an epsilon correction (LIT-074, November 2026) | Agrees with the PDF: Paper 1's distinct claim has to be joint-data efficiency and transfer, and CFGComposer should be cited beside Correction Training |
| Frozen multiscale expert-feature fusion (21, "new") | Readout Guidance trains small heads on a frozen diffusion model's features with few samples (LIT-038) | A closer precedent than T2I-Adapter, which writes into one frozen model rather than reading out of three |

## Overlooked methods worth testing

Ranked by what they would decide for Paper 1 against their cost. Each names the experiment that decides it; the
JSONL row holds the method details. Items 1 and 2 cost no new training.

1. **Read P1-bj as a test of Catastrophic Compositional Generation (LIT-010).** Its Theorem 3 shows that when the
   experts nearly factorise, the FKC weight is close to zero and, with learned scores, made mostly of estimation
   noise, so resampling drifts away from the target, worse out of distribution; its couch-and-coffee-table case
   (two objects competing for the floor) is the touching case. *Deciding experiment:* read the running FKC run at
   1, 4, 8 and 16 particles and plot count-and-contact accuracy against particle count, beside the effective sample
   size per step. A fall with more particles reproduces the paper on CLEVR and says the gap is score error, not
   sampling; a rise says sampling contributes.
2. **Settle the PDF's normalisability worry with the Path Existence Criterion, and try ACE (LIT-011).** The
   criterion is already satisfied at every positive noise level. *Deciding experiment:* on the coupled Gaussian toy,
   test clean-endpoint integrability with the tau-regularised product; on CLEVR, compare the plain sum with ACE
   ramping the empty model's exponent from 0 to -1 over sampling, on the 626, counts and contact.
3. **Exact product weights from distilled energies (LIT-023, with LIT-014 and LIT-022).** Distil a scalar energy
   head for each frozen expert; the product's importance weight at any noise level is then a difference of energies,
   and Metropolis-corrected MCMC becomes possible. *Deciding experiment:* on the coupled Gaussian toy with a known
   nonzero gap, energy-weighted SMC against FKC at equal particles, error to the exact product; move to CLEVR only if
   it wins.
4. **A data-free amortised product sampler (LIT-024, LIT-025).** Relative trajectory balance fine-tunes a copy of
   the red expert to sample p_R times r with r = p_B / p_E, without joint data and without FKC samples; iterative
   importance fine-tuning is the self-supervised alternative. Either gives the denoiser of the product directly,
   which is what the sampling gap needs. *Deciding experiment:* exact r on the Gaussian toy, then ODE-likelihood r on
   64 by 64 CLEVR; compare its samples with the plain sum before using it for the product-sample pretraining test
   written under LIT-026.
5. **One learned factor per touching pair (LIT-062, with LIT-055).** Learning to Compose Visual Relations models
   each relation as its own energy and sums them; the Paper 1 analogue is a small score term conditioned on a pair
   of detected centres, summed over touching pairs and added to the experts. This is the most direct published shape
   for "learning the product's missing interaction term" with weight sharing across pairs. *Deciding experiment:*
   train on 1+1 and 2+2 joint scenes only, test on 3+3, at 100 and 500 joint scenes, against Method A trained on the
   same scenes.
6. **A conservative correction (LIT-027).** DEFT's h-transform reading makes the ideal correction sigma^2 times the
   gradient of log h_t, where h_t is the expected joint-to-product likelihood ratio. Parameterising Method A as the
   gradient of a learned scalar gives the interaction a likelihood reading and lets the same network weight particles.
   *Deciding experiment:* conservative against free-form correction at 100 and 500 joint scenes on the 626.
7. **Count-aware starting noise for over-generation (LIT-041).** Counts follow the starting noise; injecting a
   count-aware layout into it raised count accuracy from 20.0 to 85.3 percent on GrayCount250. *Deciding experiment:*
   on the 3-red, 3-blue cell (114 of the 184 remaining failures), plain against count-aware starting noise with
   disjoint regions for red and blue; the share of too-many failures should fall.
8. **An occlusion-balanced loss from the renderer's amodal masks (LIT-046).** Overlapping instances merge partly
   because occluded objects get weak gradients. *Deciding experiment:* amodal-balanced loss against the existing
   boundary weighting at equal training budget, read on the 3+3 cell.
9. **Sequential composition (LIT-048 with RePaint, LIT-085).** Sample the red scene first, then the blue objects with
   the blue expert and the correction while holding the red region. *Deciding experiment:* sequential against
   simultaneous on the 626, counts per colour; it isolates whether competition between experts causes
   over-generation.
10. **A counter-free hybrid detector (LIT-045).** Merged objects are mode interpolation, flagged by high trajectory
    variance in the last steps (over 95 percent of hallucinations removed while keeping 96 percent of good samples
    in the paper). *Deciding experiment:* correlate last-five-step variance with blind calls of merged objects on the
    626; an AUC above 0.75 makes it a selection signal independent of the colour-blob counter, which answers the
    PDF's counter confound.
11. **Paste-initialised harmonisation (LIT-047).** The PDF lists "paste with learned harmonisation" as undocumented.
    *Deciding experiment:* noise the paste to sigma 2, 5 and 10 and denoise with the experts plus correction; compare
    with the paste and the best version.
12. **Two missing architecture variants.** An encoder-only ControlNet copy (LIT-031) and readout heads on the three
    frozen experts' features (LIT-038, the PDF's variant D). *Deciding experiment:* add both to the PDF's
    pretraining-versus-size table at 100 and 500 joint scenes.
13. **Diagnostics that need no new model.** The conditional-dependence gap from Logical Guidance's exactness
    condition (LIT-007), measured with noisy classifiers per noise level, and CompLift's per-expert lift as a
    detector-free best-of-4 selector (LIT-017).

**Predictions the literature makes for runs already planned.** MOSAIC (LIT-044) and Favero et al. (LIT-066) both
predict that, as joint data shrinks from 500 to 50, count accuracy falls before contact accuracy; report the two as
separate lines on the joint-data curve. Bradley's Local Mechanisms (LIT-004) predicts that a correction with a capped
receptive field transfers better from equal to unequal counts.

## What could not be verified

Every paper exists and its title, authors and abstract were read. The venue was not checked in this pass for 18
papers whose arXiv record names none: LoRA, Custom Diffusion, HyperDreamBooth, All Seeds Are Not Equal, the analytic
theory of creativity, mode interpolation, GLIGEN, ExtremeNet, Objects as Points, ADA, GenEval, Carlini et al., CLEVR,
EDM2, Compartmentalized Diffusion Models, Decentralized Diffusion Models, Product of Experts for Visual Generation,
and Thornton et al. (whose comment says it was submitted to OpenReview in October 2024, decision not stated). The PDF
gives venues for seven of them; those are reported as the PDF's and marked `unknown`. For abstract-only rows,
findings without numbers say so; no number was taken from memory.
