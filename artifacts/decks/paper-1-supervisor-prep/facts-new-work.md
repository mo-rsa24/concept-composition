# Facts for the eight questions, DCFM and CFGComposer

Every line is one fact with its source. Sources: Q = [the eight questions](../../notes/paper-1-investigation/supervisor-questions-2026-12-09.md), C = [the closest-methods comparison](../../notes/paper-1-investigation/02b-closest-methods-comparison.md), D = [the DCFM note](../../notes/progress/targets/dcfm-compositional-flow-matching-from-separate-silos.md). A fact taken from Q whose own source is `supervisor.md` is marked "via Q" because that entry was not reopened here.

## Words this uses

**Plain sum:** the red expert's guess plus the blue expert's guess minus the empty-floor model's guess, for the clean picture at one noise level. **Correction:** the small trained network added to the plain sum. **Joint model:** one network of the same size as an expert, trained from scratch on the joint scenes. **Counts right:** of 626 test requests, how many pictures show exactly the asked number of red and of blue objects. **Contact:** how many show red touching blue.

## The eight questions

| Q | Fact | Source |
|---|---|---|
| 1 | The SDXL work (a pooled rank-32 LoRA on cat and dog pairs) stopped on 26 November. | Q 1 |
| 1 | Reasons: the detector counts animals but cannot tell a cat from a dog; training targets were joint-prompt pictures admitted by eye; the same seed and settings gave different pictures in three runs. | Q 1 |
| 1 | The idea moved to CLEVR, where the renderer gives exact ground truth. The LoRA survives in Paper 2's dials and in D49 (a LoRA on each CLEVR expert, to be written Friday). | Q 1 |
| 2 | Frozen: red, blue and empty-floor experts. Trained: the correction, about 9.9 million weights, 48,000 updates. No sampler runs in training. | Q 2 |
| 2 | Correction inputs: the noisy picture, the three guesses, the noise level, the asked counts, and in the final recipe the layout. Its output is added to the plain sum. | Q 2 |
| 3 | Training-free composition draws touching objects on 0 of 626 requests. | Q 3 |
| 3 | Seeing each expert's guess: 266 both right; seeing only their sum: 230; no experts: 161 (automatic count, 626 requests). | Q 3 |
| 4 | Neighbours: Composable Diffusion, Reduce Reuse Recycle, SuperDiff, Bradley, DCFM, CoInD, CFGComposer, Correction Training. | Q 4 |
| 4 | Coloured MNIST D44 lost: both right 0.596 against 0.987 (joint) and 0.380 (plain sum). D44b (best of four tries) 0.853 against 0.994 and 0.508; D44c (CoInD's harder split) 0.280 against 0.848 and 0.201; D46 CelebA 0.189 against 0.814 and 0.692 (the correction is below the plain sum); D48 Langevin corrector: correction 0.596 to 0.473, plain sum 0.380 to 0.637, 2,049 calls against 315. Shapes3D D47 waiting on the owner's yes, X-ray D45 written but not approved. Source: supervisor.md 9 December 11:28. | Q 4 (D44 also in the earlier summary) |
| 5 | At 1,300 joint scenes (20 percent) ours reaches the full-data result: counts 609 and contact 618 against 613 and 620 (D14). | Q 5 |
| 5 | D30: +19 at 800 (603 against 584, p 0.006, our 500 scenes without augmentation against the joint model's plain recipe) and +18 at 1,300 (605 against 587, p 0.011, our 1,000 with augmentation against its augmented recipe); both survive a Holm correction over four pairs. Each side's better recipe: +6 at 800 (603 against 597, p 0.21) and +14 at 1,300 (605 against 591, p 0.035). Every p is an exact one-sided McNemar test on paired requests. | Q 5 |
| 5 | With all data the joint model ties (contact 624 against 614). A second training seed D30c lands Friday 11 December. | Q 5 |
| 6 | Scenes rendered with the CLEVR generator: Blender 2.78c, Cycles 512 samples, 64 by 64 pixels. | Q 6 |
| 6 | Experts: 15,000 red-only and 15,000 blue-only scenes (5,000 at each count of 1, 2, 3) and 5,000 empty floors. Each expert (EDM2-xs, 124 million weights) sees 2 million images. | Q 6 |
| 6 | Joint: 7,274 touching scenes; 6,546 train, 728 held out for realism and copying. | Q 6 |
| 6 | Requests: 384 tuning, 626 test, 647 sealed, 256 reserved for the final read. Data-size runs use 500 or 1,000 of the 6,546 plus 300 validation, counted as 800 and 1,300. | Q 6 |
| 7 | X-rays are not in Paper 1's claim. NIH ChestX-ray14 is on the cluster. The nodule detector reached AUC 0.693 against a bar of 0.75; the both-findings scorer passes 159 of 1,061 real films. | Q 7 |
| 8 | Loss: EDM2 denoising loss on the plain sum plus correction against the clean scene, weight (sigma squared + 0.25) over (0.5 sigma) squared, plus EDM2's learned per-noise term; the object-centre version adds a centre term of weight 10. | Q 8 |

## DCFM

| Topic | Fact | Source |
|---|---|---|
| Who | Morshed and Boddeti, arXiv 2606.10153, ICML 2026 (its own first page), from the group behind CoInD. | D |
| Problem | Several clients each hold their own data and may not share images. Sample attribute combinations no client saw. | D |
| What the literature said | Plain composition fails: on a two-Gaussian toy with one combination missing, a federated model, Decentralized Diffusion Models and Diffusion Federated Dataset all fail to place the missing mode. | D, Figure 3 |
| Method | Flow-matching composition of per-attribute velocities (Eq. 5). Stage I: each client trains its own flow model with a local independence penalty. DCFM-A: each client retrains its expert against its peers' frozen ones (Eqs. 12 to 14). DCFM-B: distil all experts into one student on a server (Eqs. 15 to 17). | D |
| Datasets | Coloured MNIST (10 digits by 10 colours over 10 clients, half the combinations on no client); OGBench cube-single-play robot planning (2 clients); NIH Chest X-ray 14 at 256 by 256 (4 clients, 54 combinations kept at 0.1 percent or more of the data; none is held out). Every image carries all its labels; a silo lacks combinations, not labels. | D, dcfm-read-from-pdf.md |
| Printed results | Coloured MNIST FID on novel combinations (lower is better): DCFM-A 11.41 IID and 9.29 non-IID; baselines 20.02 to 38.27. Robot success on held-out moves, non-IID: 53.0 and 54.67 against 29.67. | D |
| Cost | About 4 forward and 2 backward passes per DCFM-A training step against 1 each for the baselines. | D |
| X-ray | FID and a utility score appear only as plot points. | D |
| Where we differ | DCFM composes attributes of one image and pushes the interaction toward zero; ours composes separate touching objects and learns the interaction. Their penalty may remove it (inferred from Eqs. 7 and 12, not tested). | D, C |
| Code | No public code, so we compare against printed numbers. | Q 4 |
| Apples to apples | Run and lost: D44, D44b, D44c on Coloured MNIST variants and D46 on CelebA (supervisor.md 9 December 11:28). D45 (X-ray) is written but not approved. | Q 4 |
| Unknown | Number of samples behind each FID; whether their 54 X-ray combinations include effusion with cardiomegaly. | D |

## CFGComposer

| Topic | Fact | Source |
|---|---|---|
| Who | arXiv 2611.15101. Composes speech audio and a gesture caption into one 300-frame motion sequence. | C |
| Method | Two frozen motion experts plus a whole joint model trained on 775 joint clips. Sampling: eps = eps_PoE + lambda (eps_joint - eps_PoE), lambda 0.7. | Q 4, C |
| Results | SRGR 0.9916 against 0.8018 for the best fine-tuned baseline; FID 27.18 against 62.31. One run, no seeds. lambda 0.7 beats lambda 1 in its Figure 4, read off a plot. | C |
| What collides | Learning the missing term from joint data and adding it to frozen experts. | Q 4, C |
| What is ours | A small correction that reads each expert's output; touching objects; the data-size curve (they report one size). | C |
| Our rebuild | On 384 tuning cases lambda 0.5, 0.7, 0.9, 1.0 give 79, 188, 244, 245 counts right, so the rule picked 1.0, the joint model alone. On the 626 our early version lost on counts (351 against 382, p 0.028) and won on contact (572 against 522, p 4.9e-7). | Q 4 via Q (supervisor.md 3 December) |

## From the two reports read from the PDFs (9 December, `artifacts/notes/paper-1-investigation/`)

| Topic | Fact | Source |
|---|---|---|
| DCFM penalty | The full-label velocity in the penalty comes from the same network that is being trained. There is no joint model and no joint teacher; DCFM-B's student is supervised by the Stage I experts' full-label velocities. | dcfm-read-from-pdf.md, 2c and 3b |
| DCFM seen pairs | DCFM is not best on seen combinations: best baseline FID 8.19 against 8.53 (IID) and 7.02 against 7.33 (non-IID). Robot, known combinations: a tie or a loss. | dcfm-read-from-pdf.md, 5a and 5b |
| DCFM robot | Non-IID: 53.0 and 54.67 against 29.67; IID: 56.33 and 53.33 against 40.0. Every baseline in that table carries the local penalty. | Table 2 |
| DCFM not stated | The test-time sampler, the guidance weights, whether the variants sample through Eq. 5, the MNIST and robot architectures, lambda, the mask weights, training length. | dcfm-read-from-pdf.md, 2e and 4 |
| CoInD title and penalty | "CoInD: Enabling Logical Compositions in Diffusion Models", ICLR 2025. The squared gap between the both-labels noise prediction and the sum of the one-label predictions minus the unconditional one, only at seen combinations; lambda 0.2 to 100 (1.0 in the main results, 100 on CelebA). | coind-read-from-pdf.md, 3a and 3b |
| CoInD CelebA | "smiling and male": best FID, but the lowest conformity score of three: 8.79 against 10.55 (Composed GLIDE) and 24.20 (LACE). | coind-read-from-pdf.md, 6c |
| CoInD scope | Attributes that each write their own part of the image; interacting objects are never discussed. | coind-read-from-pdf.md |
| Words | Neither paper uses the word "interaction term"; it is our word for the gap the penalty pushes to zero. | both reports |
