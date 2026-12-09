# Paper 1: eight questions the supervisors may ask, with the supervisor session's answers

Each answer names its source. `supervisor.md` is `artifacts/notes/progress/setup/supervisor.md`. The data picture is
[the data, models and evaluation split](supervisor-questions-data-split.png), drawn by
[its script](supervisor-questions-data-split.py).

## 1. What happened to the LoRA idea?

The SDXL work (a pooled rank-32 LoRA correction on cat and dog pairs) stopped on 26 November because composition could
not be measured reliably there: the detector counts animals but cannot tell a cat from a dog, the training targets were
joint-prompt pictures admitted by eye, and pushed renders were not reproducible from the same seed and settings. The same
idea (learn what the sum of separately trained models misses) moved to CLEVR, where the renderer gives exact ground
truth. The LoRA survives in two places: Paper 2's dials on SDXL (including the appearance dial for the shine Paper 1
loses), and D49, a LoRA on each CLEVR expert trained on the few joint scenes with inclusive labels (to be written on
Friday). Sources: `artifacts/notes/ranking-the-ideas/the-two-arenas.md`; supervisor.md, 8 December.

## 2. How is the correction trained?

The red, blue and empty-floor experts are trained apart and frozen. Each training step takes a joint scene, adds noise,
asks the three frozen experts for their guesses (no gradients), and gives the correction the noisy picture, the three
guesses, the noise level and the asked counts (and, in the final recipe, the layout). The correction outputs a picture
that is added to the plain sum (red plus blue minus empty), and the loss asks that total to recover the clean scene. Only
the correction learns (about 9.9 million weights, 48,000 updates). No sampler runs during training. Source:
`2-classifier-guidance/scripts/paper1/paper1_interaction.py`, `training_loss` and `combined`;
`dynamics-and-shortcomings-summary.md`, "How everything was built".

## 3. What is different with this approach?

Training-free composition (Composable Diffusion's sum, SuperDiff) draws touching objects on 0 of 626 requests (they
blend into purple), and Langevin samplers (Du et al.) did not fix it. DCFM and CoInD combine attributes of one object and
retrain their experts or use one model. CFGComposer is the closest: it also adds a learned missing term to frozen
experts, but its term is a whole joint model as large as an expert, mixed in with a fixed weight (see question 4).
Ours keeps the experts frozen and trained apart, and learns only the interaction between separate objects from a few
joint scenes, with a small network that reads each expert's output. Reading each expert matters: 266 both right against
230 when it sees only their sum and 161 with no experts (automatic, 626). Sources: supervisor.md P1-d, P1-ap, P1-z, 2
December 14:12; `02b-closest-methods-comparison.md`.

## 4. Have other papers written about this? What are we comparing against?

Neighbours: Composable Diffusion, Reduce Reuse Recycle, SuperDiff, Bradley's projective composition, DCFM, CoInD,
CFGComposer, Correction Training. On our own benchmark we run the rivals ourselves: the joint model (main rival), the
plain sum, SuperDiff, pasting, Langevin correctors, and a CFGComposer-style mixture (P1-bp). On their benchmarks we put
our method into their setup and compare with printed numbers (DCFM has no public code, so these are mixed comparisons):
Coloured MNIST (D44, lost: 0.596 both right against the joint model's 0.987), D44b and D44c running, CelebA (D46)
running, Shapes3D (D47) waiting on the owner's download yes, X-ray (D45) written but not approved.

**CFGComposer (arXiv 2611.15101).** Two frozen motion experts plus a whole joint model trained on 775 joint clips, run
at sampling as eps = eps_PoE + lambda (eps_joint - eps_PoE) with lambda 0.7, one run, no seeds. Our rebuild on CLEVR
(P1-bp): on the 384 tuning cases, lambda 0.5, 0.7, 0.9 and 1.0 give 79, 188, 244 and 245 counts right, so the rule
picked lambda 1.0, the joint model alone; against it on the 626, our early version lost on counts (351 against 382,
p 0.028) and won on contact (572 against 522, p 4.9e-7). Collision: learning the missing term from joint data and adding
it to frozen experts collides with CFGComposer; distinct to us are the small correction that reads each expert, the
touching-objects setting, and the data-size result. Sources: supervisor.md 3 December 10:31, 11:30, 13:57.

## 5. What is the significance of this result?

When joint examples are scarce but single-concept models exist, reusing the frozen experts with a small correction counts
objects better than training a joint model on the same few examples, and does not copy them. At 1,300 joint scenes (20
percent) we reach the full-data result (D14: counts 609, contact 618 against 613 and 620). At 800 and 1,300 we count
right on about 18 more requests than the joint model (D30: +19, p 0.006; +18, p 0.011); each side's best recipe against
the other's gives +14 at 1,300 (p 0.035) and +6 at 800 (not significant). Limits: with all the data the joint model ties
(EXP-G-06, contact 624 against 614); on Coloured MNIST it wins; a second training seed (D30c) lands Friday 11 December.

## 6. What is the split, where is the data from, how big is it?

See the picture. We render our own scenes with the CLEVR generator (Blender 2.78c, Cycles 512 samples, 64 by 64 pixels,
fixed lights and camera). Experts: 15,000 red-only and 15,000 blue-only scenes (5,000 at each count of 1, 2 and 3), 5,000
empty floors; each expert (EDM2-xs, 124 million weights) sees 2 million images. Joint: 7,274 touching scenes, 6,546 for
training and 728 held out to measure realism (KID) and copying. Evaluation is on requests (asked counts plus a starting
noise), not images: 384 tuning, 626 test, 647 sealed (seeds 90,000 to 90,255 for D23), 256 reserved for the paper's final
read (seeds 91,000 to 91,255). The data-size runs train on 500 or 1,000 of the 6,546 plus 300 validation scenes, counted
as 800 and 1,300. Blind reviewer agents score every claim. Source: `dynamics-and-shortcomings-summary.md`; STATE.md.

## 7. Where does this put us with X-rays?

X-rays are not in Paper 1's claim (the owner judged CLEVR enough). NIH ChestX-ray14 with its official lists is on the
cluster (`/datasets/mmolefe/data/nih`). The blocker is measurement: the nodule detector reached AUC 0.693 against a bar of
0.75, so the effusion gap was not read, and the existing both-findings scorer passes only 159 of 1,061 real films labelled
with both. D45 (cardiomegaly with effusion, against DCFM) has to start with a scorer it can trust. The CLEVR data result is
the argument for X-rays, where films with both findings are scarce. Sources: supervisor.md 2 December 03:58 and 06:51, 7
December 08:52.

## 8. What are the objective and loss functions?

Every model uses EDM2's denoising loss. The correction's:

$$\mathcal L(\theta)=\mathbb E\Big[\tfrac{\lambda(\sigma)}{e^{u(\sigma)}}\big\|D_r+D_b-D_e+\Delta_\theta-x_0\big\|^2+u(\sigma)\Big],\quad x_\sigma=x_0+\sigma n$$

$D_r + D_b - D_e$ is the plain sum of the frozen red, blue and empty experts; $\Delta_\theta$ is the correction, the only
part that learns; $\lambda(\sigma)=(\sigma^2+0.5^2)/(0.5\sigma)^2$ weights the noise levels (8 at σ = 0.5, about 4 at
σ = 5); $u(\sigma)$ is EDM2's learned per-noise uncertainty. The object-centre version adds a centre-prediction term
with weight 10. The experts and the joint model use the same loss with their own network as the whole denoiser, on their
own scenes. Source: `paper1_interaction.py`, `training_loss`, `loss_weight`, `combined`.
