# Paper 1 supervisor briefing: composing two separately trained image models where their objects touch

This folder prepares the owner to explain Paper 1 to their supervisors: what it does, how it differs from its nearest
rivals (DCFM above all), what it found, and where it can go next.

**Start with the talk.** [The slides](slides/slides.md) hold 13 slides with one picture each. [The script](script.md) is
one plain paragraph per slide and explains the method. [The appendix](appendix.md) holds the versions of the method, the
joint-model baselines, the outside papers as printed and the evaluation protocol. [The likely questions](likely-questions.md)
hold short answers with sources, and the five-minute version is the [one-page brief](one-page-brief.md).
[The status page](STATUS.md) and [the open questions](open-questions.md) list what is confirmed and what is not.

**The current main result** is the final version of our method against the joint model given the same layout and the same
picking rule, both read blind on the same 626 unseen requests: exact counts 617 against 612, red touches blue 614
against 624, both right 606 against 610, at 1,681 against 530 network calls per picture. The sections below were written
on 2 December and describe earlier versions (best counts 442 of 626 in one try, 514 with four tries); they are the
history behind that result, and every number in them names its file.

Every claim about another paper is marked **[read]** (the page was opened for this briefing), **[table]** (taken from the
project's rival-numbers table `artifacts/notes/progress/targets/numbers.csv`, whose cells an earlier session read from the
cited page) or **[recalled]** (not checked; re-read before citing).

## Outline

1. [The summary, current to 2 December](#1-the-summary-current-to-2-december): the 30 November executive summary, kept
   as it was in [its own file](executive-summary-as-of-30-nov.md), and what is true now.
2. [The problem and the method, rung by rung](#2-the-problem-and-the-method-rung-by-rung): the whole system, the two
   experts and their plain sum, the correction network's inputs and outputs, one denoising step in small numbers,
   the code.
3. [DCFM, read end to end](#3-dcfm-read-end-to-end): its problem, method, benchmarks, numbers and limits, with its
   figures cropped from the PDF.
4. [Extension, fix or neighbour of DCFM](#4-extension-fix-or-neighbour-of-dcfm): the answer, and what each method is
   allowed to see and train, side by side.
5. [The related-work map](#5-the-related-work-map): ten counterparts, each with problem, method, benchmark, best
   number, limit and relation to Paper 1.
6. [The benchmarks the rivals use](#6-the-benchmarks-the-rivals-use): CLEVR, Colored MNIST, CelebA, chest X-rays:
   who uses each, with what number, and whether Paper 1 can be compared there now, later or never.
7. [What Paper 1 found](#7-what-paper-1-found): positives first with labelled grids beside their numbers, then the
   limits, then one comparison table.
8. [Where the method can go](#8-where-the-method-can-go): other interactions, the wider Paper 1 plan, Paper 2,
   Paper 3.
9. [The brief and the questions](#9-the-brief-and-the-questions).

[Files in this folder](#files-in-this-folder) lists every file and figure with where it came from.

## Words this uses

**Expert.** One of the separately trained image models (EDM2 `edm2-img64-xs`, 64 by 64 pixels): the red expert saw
only scenes of red objects, the blue expert only blue, the empty-scene model only the empty floor. The red and blue
experts are told how many objects to draw (1, 2 or 3). All three are frozen.

**Plain sum.** At every sampler step, the red expert's guess of the clean picture plus the blue expert's minus the
empty-scene model's: `D_red + D_blue - D_empty`. It is the standard product-of-experts rule written in the
models' clean-picture form.

**Method A.** The plain sum plus a learned correction network, applied twice per sampler step.

**Layout repair.** At sampler step 14 (noise level sigma 3.83 of 80), a quick preview of the finished picture is
counted; a colour short of objects gets a copy of one of its objects in free floor space, a colour with too many
loses its smallest, and the noisy picture is held to that edit for 8 steps. About 5.5 percent more network calls.

**Object-centre head.** A one-by-one convolution trained alongside the correction to predict a map of where each
red and each blue object's centre is. It is used only in training (loss weight 10) and never when sampling.

**B442.** The best single-try version: the correction trained with the object-centre head, applied twice per
step, with layout repair at step 14. It is named after its blind count, 442 of 626 with both counts right.

**Best of 4.** Draw the same case from 4 starting noises and keep the one whose count, read at step 22 by the
automatic colour-blob counter, matches the ask. Costs about 4 times the compute.

**Compute multiple.** Network calls per picture divided by Method A's 315 calls (supervisor.md, 2 December 05:51).

**Test cases.** 626 cases where a red object must touch a blue one: 134 asking 1 red and 1 blue, 236 asking 2 and 2,
256 asking 3 and 3. Never used in training or tuning. A separate 384 **tuning cases** decide settings ("screens").

**Blind count.** Fresh reviewer agents look at shuffled pictures under neutral names, never seeing which method drew
them, and call red count, blue count, whether a red meets a blue, and whether a purple band shows. Second reviewers
agree on 0.95 to 0.985 of calls (supervisor.md, P1-ad and P1-aq).

**Counts right.** Both the red count and the blue count equal the asked count, by blind count.
**Red meets blue.** The reviewer saw a red object touching a blue one (the contact field filled in).
**All three together.** Counts right, red meets blue, and no purple band.

## 1. The summary, current to 2 December

The 30 November executive summary is kept unchanged in [its own file](executive-summary-as-of-30-nov.md). Its
objective, problem framing, hypothesis, method and data still hold. Its findings table, blockers and "running now"
table are out of date: every number there was read by the automatic counter, which under-reads every version and
flatters repairs. What is true on 2 December, by blind count on the 626 test cases (supervisor.md, 2 December
entries):

| Version | Both counts right | Red meets blue | All three together | Compute multiple |
|---|---:|---:|---:|---:|
| Plain sum, no correction | not blind-counted: every touching picture is a dark merged blob (automatic: 0 of 626 meet, 619 mostly one dark colour) | 0 (automatic) | 0 | 1.0 (no correction calls) |
| Method A, 1 try | 354 | (not called in that round) | (not called) | 1.0 |
| **B442, 1 try** | **442** | **562** | **407** | **1.056** |
| Method A, best of 4 | 474 | 578 | 433 | 4.0 |
| **B442, best of 4** | **514** | **569** | **472** | **4.22** |
| Joint model trained on the same 7,274 scenes, with the same layout repair | 407 | 511 | 340 | unknown |

The 514 is the owner's provisional main recipe (supervisor.md, 2 December 06:50), with Method A best of 4 as the
equal-compute rival. B442 beats the joint model on counts (paired one-sided exact McNemar p 0.009) and on contact
(p 0.000002); at equal compute B442 best of 4 beats Method A best of 4 (514 against 474, p 0.0017); Method A best of
4 beats B442 single try (474 against 442, p 0.014), so compute is reported beside every count (supervisor.md,
P1-aq, 2 December 06:02).

The hypothesis in the summary ("beat training one big model on the same joint scenes") is now supported on blind
counts, given both methods the same layout repair. The blockers have moved: counts at 3 objects are the main one
(142 of 256 right for B442), and the measurement blocker is settled by blind counting.

## 2. The problem and the method, rung by rung

### Rung 1: the whole system

<a href="figures/zoom-1-whole-system.png"><img src="figures/zoom-1-whole-system.png" width="620" alt="Flow diagram: red-only, blue-only and empty scenes train three frozen experts; 7,274 joint touching scenes train the correction network with its object-centre head; at every sampler step the plain sum plus the correction is used, with layout repair at step 14; the finished picture is judged by blind reviewers on 626 touching test cases."></a>

Three image models are trained apart and frozen. A fourth, small network (about 9.9 million weights) is trained on
7,274 rendered scenes where k red and k blue objects appear and at least one red touches a blue. While drawing, the
three experts' guesses are summed and the correction is added at each of 32 noise levels; at step 14 the layout is
repaired. Blind reviewers judge the result. Sources: supervisor.md (weights 9,935,939; 7,274 scenes; 48,000
updates), `2-classifier-guidance/scripts/paper1/paper1_interaction.py`, `paper1_layout_repair.py`.

### Rung 2: the two experts and their plain sum

<a href="figures/zoom-2-experts-and-plain-sum.png"><img src="figures/zoom-2-experts-and-plain-sum.png" width="520" alt="Four rows of four pictures: red expert alone, blue expert alone, plain sum (dark merged blobs), and plain sum plus correction (separate red and blue objects)."></a>

Each row is one test case drawn four ways from the same starting noise; the rows are the first test seeds in seed
order, not chosen by result. The red and blue experts alone draw their own objects. The plain sum, taken on the
experts' guesses at every step, draws dark purple-black blends where both experts claim the same pixels. The
correction turns those into separate red and blue objects. In the top row Method A drew the two objects apart
rather than touching, which is one of its real failure modes. Why the sum fails: each expert's data never held
the other colour, so neither says who owns the shared pixels; the sum has no term for "both at once"
(30 November summary, "The problem in one picture").

### Rung 3: the correction network

<a href="figures/zoom-3-correction-network.png"><img src="figures/zoom-3-correction-network.png" width="620" alt="Network diagram: inputs are the scaled noisy picture and the three experts' guesses, stacked to 12 channels at 64 by 64; a small U-Net with one downsampling; output F scaled by c_out gives the correction; the noise level and asked count enter every block as a scale and shift; the object-centre head branches off the last 64 by 64 map."></a>

**Inputs:** the noisy picture (scaled by `c_in(sigma)`), the red, blue and empty experts' guesses (each 3 by 64 by
64), the noise level, and the asked count. **Output:** a 3 by 64 by 64 correction, added to the plain sum. It
reads each expert separately; the control that reads only their sum gets 230 both-right against Method A's 266, and
the control with no experts at all gets 161 (automatic counter, supervisor.md, P1-z, 2 December 14:12 and 23:18).
Its last layer starts at zero, so before training the method is exactly the plain sum.

### Rung 4: one denoising step with small numbers

<a href="figures/zoom-4-one-denoising-step.png"><img src="figures/zoom-4-one-denoising-step.png" width="620" alt="Worked arithmetic for one pixel: red guess plus blue guess minus empty guess gives purple; two correction passes give red; the Euler step moves the noisy pixel slightly further toward red; beside it, real finished pixels from the plain sum (near black) and Method A (red) at the same location."></a>

At one pixel where a red cube touches a blue sphere, at step 14 (sigma 3.829) going to step 15 (sigma 2.902): the
red guess (+0.50, -0.60, -0.60) plus the blue guess (-0.60, -0.60, +0.50) minus the empty floor (-0.10, -0.10,
-0.10) gives (0.00, -1.10, 0.00), purple. Two correction passes add (+0.30, +0.30, -0.35) and (+0.20, +0.20, -0.25),
giving red (+0.50, -0.60, -0.60). The step `x_next = x + (sigma_next - sigma)(x - D)/sigma` then moves the noisy pixel
a little toward red instead of staying purple. These guesses are illustrative numbers; the formulas and noise levels
are the code's (`paper1_sample.py` line 85: 32 steps, sigma 80 to 0.002, rho 7). The inset shows real finished
pixels at (45, 29) of test case 1+1 seed 20003: the plain sum ends near black (-0.87, -0.96, -0.84), Method A ends
red (+0.30, -0.53, -0.48).

### Rung 5: the code

The whole method is these lines of `2-classifier-guidance/scripts/paper1/paper1_interaction.py`
(`interaction_denoiser`, the correction applied twice):

```python
d_r, d_b, d_e = expert_guesses(nets, x, sv, labels, labels_blue)      # three frozen experts
d = combined(d_r, d_b, d_e, delta(x, sv, step, d_r, d_b, d_e), scale)  # plain sum + correction
for _ in range(times - 1):                                             # second pass
    half = (d - plain) / 2
    d = d + scale * delta(x, sv, step, d_r + half, d_b + half, d_e)
```

and `InteractionNet.forward`: `c_out(sigma) * raw(c_in(sigma) x, D_red, D_blue, D_empty; sigma, count)`. Layout repair
lives in `paper1_layout_repair.py`; the best sampler that chains them is `paper1_best_sampler.py`.

## 3. DCFM, read end to end

DCFM, "Compositional Generative Modeling from Decentralized Data", Morshed and Boddeti, arXiv 2606.10153, ICML
2026, 13 pages. All 13 pages were opened for this briefing **[read]**; its code is not public
(`artifacts/notes/progress/gaps/04-exploiting-dcfm.md`, checked 25 November).

**The problem it solves [read, p1 to p3].** Data sit in separate silos that may not share raw images. Each image
carries an attribute vector (a digit and its colour; 14 disease labels; a start and end quadrant). The goal is to
sample attribute combinations that no silo ever held, from what all silos hold together. DCFM assumes the attributes
are conditionally independent given the image (Eq. 1) and that enough combinations are seen overall: at least
`(1 + sum(|Y_i| - 1)) / |Y|` of them (Definition 3.1, Eq. 2), which is 19 of 100 on Colored MNIST.

<a href="figures/dcfm-fig3-toy-missing-mode.png"><img src="figures/dcfm-fig3-toy-missing-mode.png" width="300" alt="DCFM Figure 3: two-Gaussian toy with the top-right mode missing from all data; FedFlow, DDM and DFD fail to recover it; DCFM-A and DCFM-B recover it in IID and non-IID splits."></a>

From their paper, not a rerun (Figure 3, p4). Two silos, four Gaussian modes, the circled top-right combination in
no silo's data. Federated training, routing between finished experts (DDM) and energy-weighted routing (DFD) miss
it; a local independence penalty helps only when silos look alike; DCFM recovers it.

**Its method [read, p3 to p6].** Composition is classifier-free composition in flow velocities: the unconditional
velocity plus one weighted difference per attribute (Eq. 5). Stage I: each client trains a flow model on its own
data, sometimes with masked labels so it learns each attribute alone (Eq. 8 and 9), plus a local penalty pushing
its joint velocity toward that sum (Eq. 7, 10, 11). The models are then exchanged. **DCFM-A** retrains each
client's model so its joint velocity matches the sum of its peers' frozen velocities (Eq. 12 to 14), 1 to 3 rounds.
**DCFM-B** distils all experts into one student on a trusted server, trained on the experts' own samples with the
same penalty (Eq. 15 to 17).

<a href="figures/dcfm-fig4-method-overview.png"><img src="figures/dcfm-fig4-method-overview.png" width="620" alt="DCFM Figure 4: local experts trained per client; DCFM-A retrains local experts against frozen peers so the joint velocity equals the sum of marginal velocities; DCFM-B trains one student on a server with the same constraint."></a>

From their paper, not a rerun (Figure 4, p6). The flame marks what trains, the snowflake what is frozen. Both
variants retrain or replace the experts, and both push the joint velocity to equal the sum of single-attribute
velocities.

**Its benchmarks and numbers [read, p6 to p9].**

| Benchmark | Setting | Metric | DCFM's number | Best baseline | Page |
|---|---|---|---|---|---|
| Colored MNIST, 28 by 28 | 10 clients, 50 of 100 digit-colour combinations seen, IID split | FID on unseen combinations (lower is better; sample count not printed) | DCFM-A 11.41, DCFM-B 12.24 | DDM with local penalty 16.38; DDM without 25.19 | Table 1, p7 |
| Colored MNIST, 28 by 28 | non-IID split, Dirichlet alpha 0.1 | same | DCFM-B 9.15, DCFM-A 9.29 | FedFlow with local penalty 17.12 | Table 1, p7 |
| OGBench cube-single-play | 2 clients, 12 of 16 start-end pairs seen, diagonal moves held out | success rate on held-out moves, %, mean over 3 groups | non-IID: DCFM-B 54.67, DCFM-A 53.0 | DDM with local penalty 29.67 | Table 2, p7 |
| NIH chest X-ray 14, 256 by 256 | 4 clients, 54 label combinations kept | utility: recall of each exact disease combination by a ResNet-18 trained only on generated films, macro-averaged, 0 to 1 | about 0.19 to 0.23, read from a plot | about 0.12 | Figure 9, p8 |

<a href="figures/dcfm-table1-colored-mnist-fid.png"><img src="figures/dcfm-table1-colored-mnist-fid.png" width="380" alt="DCFM Table 1: FID on known and novel Colored MNIST combinations for FedFlow, DDM, DFD with and without local penalty, and DCFM-A and DCFM-B."></a>
<a href="figures/dcfm-fig5-novel-digits.png"><img src="figures/dcfm-fig5-novel-digits.png" width="320" alt="DCFM Figure 5: a yellow 0 and a red 4, combinations no client saw, drawn by FedFlow, DDM, DFD, DCFM-A and DCFM-B."></a>

From their paper, not a rerun (Table 1, p7; Figure 5, p6). Each method's one sample of a yellow 0 and a red 4,
combinations no client saw. DFD's red 4 is malformed; DCFM-A's 4 is open at the top.

<a href="figures/dcfm-fig8-generated-xrays.png"><img src="figures/dcfm-fig8-generated-xrays.png" width="380" alt="DCFM Figure 8: generated chest X-rays for Effusion plus Mass and Atelectasis plus Nodule from DCFM-A and DCFM-B."></a>
<a href="figures/dcfm-fig9-xray-fid-vs-utility.png"><img src="figures/dcfm-fig9-xray-fid-vs-utility.png" width="300" alt="DCFM Figure 9: FID against utility on NIH chest X-ray 14; DCFM-A and DCFM-B sit at utility about 0.18 to 0.23, every method below 0.25."></a>

From their paper, not a rerun (Figure 8 and Figure 9, p8). The X-ray numbers exist only as plot points, so no
printed value can be quoted beyond "under 0.25". By eye, the lower DCFM-B Effusion plus Mass film has rib-like
lines below the diaphragm (a reader without radiology training, `targets/dcfm-compositional-flow-matching-from-separate-silos.md`).

**Its limits [read].** (1) It composes attributes of one thing (one digit, one film, one trajectory); nothing has two
separate objects (p6 to p8). (2) The experts never stay finished: DCFM-A retrains them, DCFM-B replaces them (p5,
p6, p9). (3) It needs every attribute value seen and at least the minimum share of combinations (p3); below that it
is untested. (4) Its penalty removes any effect that needs two attributes at once, and what that costs is never
measured (Eq. 7, 12, 16; p9 counts the removal as a gain). (5) No FID sample counts, no seeds or spread on Colored
MNIST, X-ray results only as plot points, no anatomy check (p7, p8). (6) It is not best on seen combinations: DDM
8.19 against DCFM-A 8.53 (IID), DFD 7.02 against 7.33 (non-IID) (Table 1, p7). (7) Training costs about 4 forward
and 2 backward passes per step against 1 and 1 for the baselines, and grows with the number of attributes (Table 4,
p9).

## 4. Extension, fix or neighbour of DCFM

**Paper 1 is a neighbour of DCFM, not an extension and not a fix.** It solves a different problem, under different
access rules, and treats the interaction in the opposite way:

- **Different problem.** DCFM composes attributes of one object (a digit and its colour). Paper 1 composes separate
  objects that must touch in one picture (supervisor.md; DCFM p6 to p8 [read]).
- **Different access.** Paper 1 trains its correction on 7,274 joint scenes of the very kind it is tested on;
  DCFM sees no example of the combinations it is tested on. Paper 1 keeps its experts frozen; DCFM retrains or
  replaces them.
- **Opposite treatment of the interaction.** DCFM's penalty trains the joint velocity to equal the sum of single
  ones, removing whatever needs both attributes (Eq. 7, 12 [read]). Paper 1 learns exactly that missing part and adds
  it, because where objects touch the missing part is the whole point.

It is not an extension because it uses none of DCFM's machinery (no velocity composition rule with an independence
penalty, no model exchange, no distillation). It is not a fix because it has never been run in DCFM's setting, so
it repairs nothing DCFM does there. The two meet only at the wider plan's first step, Colored MNIST with 50 of 100
combinations seen, where our correction would be trained on seen combinations only and scored on unseen ones beside
DCFM-A's printed 11.41 (`plans/paper-1-clevr-touching/plans/02-widen-to-four-setups-and-dcfm.md`, step 1). There it
would be a **competing alternative** that attacks DCFM's limit (2): finished experts, no retraining. That
comparison would still be mixed in method, split draw and what each saw, and is not yet run.

<a href="figures/paper-1-against-dcfm-what-each-sees.png"><img src="figures/paper-1-against-dcfm-what-each-sees.png" width="620" alt="Two columns, Paper 1 and DCFM, nine rows: what is composed, what each data holder sees, joint examples of the target, what crosses between holders, what is trained after the experts, whether the experts change, what happens to the interaction, benchmarks, headline number."></a>

| What it sees or trains | Paper 1 (CLEVR, now) | DCFM-A | DCFM-B |
|---|---|---|---|
| What is composed | separate red and blue objects that touch | a digit and its colour, diseases on one film, a move's start and end | same as DCFM-A |
| Each expert's training data | red expert: red-only scenes; blue: blue-only; empty: floor only | one client's own images with full attribute labels | same |
| Images of the combination it is tested on | yes: 7,274 joint touching scenes train the correction | none | none |
| What crosses between data holders | nothing in training; the finished experts' outputs are read | the models, 1 to 3 rounds | each model uploaded once, a student returned (2 transfers) |
| What trains after the experts | a 9.9-million-weight correction and its centre head | every expert again | one new student, on the experts' samples |
| Experts changed? | no | yes | replaced |
| The interaction term | learned and added | penalised toward zero | penalised toward zero |
| Independence assumed? | no; the plan measures what the objects do to each other | yes (Eq. 1) | yes |

Sources: supervisor.md and `paper1_interaction.py` for Paper 1; DCFM pages 2 to 9 [read].

## 5. The related-work map

"Comparable now" means the method has been run on Paper 1's 626 touching test cases; nothing published has been
compared with Paper 1 on the rival's own benchmark.

| Counterpart | Problem | Method | Benchmark | Best number (unit, source) | Limit | Relation to Paper 1 |
|---|---|---|---|---|---|---|
| **Composable Diffusion**, Liu et al., arXiv 2206.01714, ECCV 2022 | combine concepts (AND, NOT) from conditional diffusion models | sum each concept's score difference from the unconditional score | CLEVR object positions, 128 by 128, 30,000 training images; Relational CLEVR; FFHQ | CLEVR accuracy (share of 5,000 images with every asked position right, by a classifier): 86.42 % at 1 position, 59.20 % at 2, 31.36 % at 3 (Table 1, p11) [read] | assumes the concepts are independent; accuracy falls with each added concept | the plain sum is this rule, with two separately trained experts and an empty-scene model; on touching scenes it draws merged blobs (0 of 626 meet, automatic) |
| **Reduce, Reuse, Recycle**, Du et al., arXiv 2302.11552, ICML 2023 | a sum of scores is not the score of the product, so reverse diffusion samples the wrong thing | energy-based parameterisation and MCMC samplers (Langevin, HMC) during sampling | CLEVR cube positions, a model composed with itself | 72.7 % accuracy at 5 cubes with HMC, against 57.4 % for Liu's sampler (Table 2, p6) [read] | fixes sampling error only; cannot add what the models never learned | **compared now:** Langevin steps on the plain sum (null) and on B442's corrected score (-41 and -62 counts right of 384 tuning cases, automatic; supervisor.md, P1-ap) |
| **Projective composition**, Bradley et al., arXiv 2502.04549, 2025 | when is composing diffusion models exact | theory: exact when factors are independent and occupy disjoint parts ("projective") | CLEVR location-conditioned, single-object models composed | all 6 asked objects in the right place in 97 of 100 images at 6 composed locations, counted by hand (p17) [read]; first clear failure at 7 (benchmark spec) [table] | needs disjoint factors | touching objects break disjointness: it predicts the plain sum's failure on exactly Paper 1's test cases |
| Local mechanisms, Bradley et al., arXiv 2509.16447, ICML 2026 | why location-conditioned models count past their training | locality of the learned score | CLEVR location-conditioned, 128 by 128 | Kmax (the most objects that "sometimes succeed", by a ResNet-18 on 1,024 samples): 5 when trained on 1 object (Exp. 2L), 7 on 1 to 3, 10 on 1 to 5 (Table 1, p3) [read] | one network asked at each location, trained 16 times longer than our runs (benchmark spec) [table] | Paper 1's composition is not location-conditioned; its counts do not transfer to unseen count pairs (0 of 256 at 3 and 3, P1-aa) |
| **Logical Guidance**, arXiv 2602.05549, 2026 | exact score guidance for logical formulas (AND, OR, NOT) | a Boolean calculus that builds the guidance from atomic scores and posterior estimates (abstract, p1) [read] | Colored MNIST (CMNIST), Shapes3D, CelebA, protein design; **not CLEVR** | CMNIST AND conformity score (share of 10,000 samples meeting the formula) 80.4 % (p5) [read]; Liu's rule 26.61 % and SuperDiff 26.20 % on the same task (p26) [read] | needs conditionally independent or mutually exclusive parts; one object per image | not comparable now: no CLEVR; Colored MNIST is the wider plan's step 1 |
| **SuperDiff**, arXiv 2412.17762, ICLR 2025 | combine pretrained diffusion models without retraining | reweight their vector fields each step using an Itô density estimate; AND and OR (abstract, p1) [read] | CIFAR-10 halves (OR), Stable Diffusion concept pairs (AND), molecules | CIFAR-10 OR FID 4.00 (SDE, p8); SD concept pairs min-CLIP 24.79 (p8) [table] | training-free: cannot supply a missing interaction | **compared now:** red meets blue 0 of 626 at both settings, 557 and 560 mostly purple (supervisor.md, P1-d) |
| **Feynman-Kac correctors**, arXiv 2503.02819, ICML 2025 | sample annealed, geometric-averaged or product distributions correctly | weighted particles with SMC resampling (abstract, p1) [read] | GenEval with SDXL, molecules, Lennard-Jones | GenEval two-object score 0.78 on 553 prompts, against 0.80 for plain SDXL (Table A4, p39) [table] | corrects sampling error with many particles; adds no knowledge | not run on Paper 1's experts; training-free, so it could be run now; not yet compared |
| **CoInD**, arXiv 2503.01145, ICLR 2025 | standard conditional diffusion violates attribute independence, worst when only some combinations are seen | penalty on Fisher divergence between joint and marginals (abstract, p1) [read] | Colored MNIST (uniform, non-uniform, partial support), Shapes3D, CelebA | Colored MNIST partial support AND conformity score 52.38 % (p19) [read], against 7.40 % for Liu's rule [table] | one model on pooled data; removes the interaction | DCFM carries its penalty across silos; the opposite aim to Paper 1's |
| **DCFM**, arXiv 2606.10153, ICML 2026 | section 3 | section 3 | Colored MNIST, OGBench, NIH chest X-ray 14 | Colored MNIST novel FID 11.41 (IID), 9.15 to 9.29 (non-IID) (Table 1, p7) [read] | section 3 | section 4: a neighbour; meets Paper 1 only at the wider plan's Colored MNIST step |
| **Diffusion-DPO**, Wallace et al., arXiv 2311.12908 | align a text-to-image model with human preferences | direct preference optimisation adapted to diffusion; SDXL-1.0 fine-tuned on Pick-a-Pic's 851K preference pairs (arXiv abstract page) [read] | human evaluation against SDXL | not printed in the abstract; the paper is not on the shelf, so no number is quoted | needs preference pairs; not a composition method | used **inside** Paper 1 as a preference fine-tune of the correction on count-right against count-wrong pictures: 376 blind against Method A's 354 (p 0.012; supervisor.md, P1-ad) |
| **Energy-based composition**, Du, Li and Mordatch, arXiv 2004.06030, NeurIPS 2020 | compose concepts by adding energies | each concept an energy model; sample the sum by Langevin dynamics | CelebA and synthetic 3D scenes (abstract) [read] | as Liu's CLEVR baseline: 70.54 %, 28.22 %, 7.34 % at 1, 2, 3 positions (Liu Table 1, p11) [read] | slow sampling; accuracy collapses with more concepts | the origin of "sum the experts"; same failure where objects share pixels |

The nearest method in mechanism, from the earlier literature read, is Correction Training (arXiv 2610.14136), a
corrector on a frozen model's prediction applied repeatedly per step (`setup/paper-1-literature-review.md`)
[recalled from that review]. The two novelty controls answer it: the same correction network without the experts
gets 161 both-right, and with only their sum 230, against Method A's 266 (automatic; supervisor.md, P1-z).

## 6. The benchmarks the rivals use

| Benchmark | Who uses it, with what number | Paper 1 comparable? | Why |
|---|---|---|---|
| **CLEVR** | Liu: 86.42 / 59.20 / 31.36 % at 1 / 2 / 3 positions [read]; Du: 72.7 % at 5 cubes [read]; Bradley projective: 6 objects in 97 of 100 [read]; Bradley local: Kmax 5 trained on 1 object [read] | **Now, in Paper 1's own setting; later on theirs** | the plain-sum rule, SuperDiff and Langevin correctors were rerun on Paper 1's 626 cases. Their printed numbers measure position-conditioned single-colour scenes at 128 by 128; ours measure two colours that must touch at 64 by 64, so no printed number sits beside ours |
| **Colored MNIST** | DCFM-A novel FID 11.41 [read]; CoInD partial-support AND 52.38 % [read]; Logical Guidance AND 80.4 % [read] | **Later** | the wider plan's step 1, after the CLEVR core freezes; the project has no FID package yet, DCFM's FID sample count is not printed and its code is not public, so any FID row is "partly matched" |
| **CelebA** | CoInD (smiling male held out); Logical Guidance AND CS 0.63, FID 19.02 (p6) [table]; Liu (CelebA-HQ classifiers) | **Not planned** | attributes of one face, no separate objects; no plan holds it; it could only be context |
| **Chest X-rays (NIH 14)** | DCFM utility under 0.25 for every method, plot only [read] | **Later, and not against DCFM's number** | wider plan step 4 (cardiomegaly with effusion against a model trained on 611 real joint films) waits on a scorer reaching AUC 0.75; the nodule detector reached 0.693 (supervisor.md, X-ray entries); DCFM's numbers exist only as plot points, so no "better than" |

## 7. What Paper 1 found

### Positives

**The correction turns merged blobs into touching objects. The version tested on 2 December counted right on 442 of 626 in
one try and 514 of 626 with four; the final version counts right on 617 of 626.** Every row below is drawn on the same 12 test cases, the first four touching
seeds at each asked count in seed order, not chosen by result:

<a href="figures/findings-same-cases-every-version.png"><img src="figures/findings-same-cases-every-version.png" width="620" alt="Grid of 8 rows by 12 columns: red expert alone, blue expert alone, plain sum (dark merged blobs), Method A, B442, B442 best of 4, Method A best of 4, joint model with repair; each tile labelled with the blind reviewers' red and blue counts and whether they meet."></a>

On these 12 cases, by blind count, both counts right: Method A 11, B442 10, B442 best of 4 11, Method A best of 4
12, joint model with repair 10; red meets blue: 11, 9, 12, 11, 8. Twelve cases are too few to rank versions (here
Method A edges B442, the opposite of the full set); the full 626 decide, below. The plain-sum row shows the failure
the method exists to fix. Calls: blind rounds P1-ad, P1-af and P1-aq under `/datasets/mmolefe/poe_repair_min/paper1/`;
the grid's script is [the main grid script](make-figures/grid_main.py).

<a href="figures/findings-counts-against-compute.png"><img src="figures/findings-counts-against-compute.png" width="560" alt="Scatter: blind counts right of 626 against compute multiple; Method A 354, preference 376, centre head 401, layout repair 405, B442 442, repair twice 456 near compute 1; Method A best of 4 474 at 4; B442 best of 4 514 at 4.22; dashed line for the joint model with repair at 407."></a>

Both counts right by blind count against compute per picture. The two object-level steps each add about 50 cases
over Method A (centre head 401, layout repair 405, against 354; p 0.0006 and 0.00006) and stack to 442 (p 0.006
against repair alone). Best of 4 adds 72 more at 4 times the compute (514, p 9e-13). Sources: supervisor.md
2 December 01:23, 02:00, 06:02.

<a href="figures/findings-blind-round-2-dec.png"><img src="figures/findings-blind-round-2-dec.png" width="560" alt="Bar chart of the 2 December blind round: B442 best of 4 514, Method A best of 4 474, repair twice 456, B442 442, joint model with layout repair 407, each with red-meets-blue and compute."></a>

**The corrected composition beats the joint model trained on the same 7,274 scenes, given the same repair:** 442
against 407 counts right (p 0.009) and 562 against 511 red meets blue (p 0.000002) (supervisor.md, P1-aq). This is
the comparison that says composing separate experts plus a learned correction is better than training one model on
the joint data.

**Reading each expert separately matters.** With the experts' outputs hidden the same network gets 161 both-right
and 474 red meets blue; seeing only their sum it gets 230 and 529; Method A gets 266 and 572 (automatic counter,
626 cases; supervisor.md, P1-z).

<a href="figures/findings-contact-transfers-counts-do-not.png"><img src="figures/findings-contact-transfers-counts-do-not.png" width="560" alt="Four heatmaps over red count by blue count: contact share when trained on 1+1 only is 0.82 to 0.96 everywhere; counts right when trained on 1+1 only is near zero off the trained pair."></a>

**The contact rule is reusable; counting is not.** A two-count correction trained only on 1 red and 1 blue keeps
red meets blue at 0.946 of full training's rate on the 8 count pairs it never saw (bar 0.9), but gets 0 of 256 right
at 3 and 3 (supervisor.md, P1-aa; `paper1-p1aa-reuse-{a,b,c}/summary/summary.md`). The heatmap shares are per count
pair, 0 to 1.

**The measurement is sound.** In the last round 123 of 126 anchor pictures got the same call as the round before,
and second reviewers agreed on 259 of 263 (supervisor.md, P1-aq).

### Limits

<a href="figures/limits-where-b442-still-fails.png"><img src="figures/limits-where-b442-still-fails.png" width="600" alt="Grid of B442 failures in four rows: too few objects, too many objects, red and blue drawn apart, meet but not cleanly in front; each tile labelled with blind counts."></a>

Chosen by failure kind, then in seed order within each kind (up to 3 per asked count). Of B442's 626 pictures, by
blind call (counted from the P1-af calls for this briefing): 184 have a count wrong (68 too few, 101 too many, 15
the right total split wrongly), 64 draw red and blue apart, 10 meet without one cleanly in front.

- **Counts at 3 objects.** Counts right 127 of 134 at 1+1, 173 of 236 at 2+2, 142 of 256 at 3+3 (P1-af). 114 of the
  184 count errors are at 3+3.
- **Dropped and merged objects.** Of the 68 "too few" cases, some simply lack an object (2+2 seed 20014: one red
  sphere where two were asked) and some fuse two into one shape (2+2 seed 20047: a red cube with a second red
  shape grown onto its side), both seen by eye at full size. The two kinds are not counted separately.
- **Faint ghost objects.** Some pictures carry a faint, half-formed speck of a colour (2+2 seed 20047, a pale red
  smear above the cube, by eye). Reviewers were told not to count specks, so ghosts do not show in the counts and
  how often they occur is not measured. The "too many" extras looked at (1+1 seeds 20080 and 20094, 2+2 seed 20006)
  are solid objects, not ghosts.
- **Touching pairs that drift apart.** 64 of 626 B442 pictures have no red touching a blue (7 at 1+1, 34 at 2+2,
  23 at 3+3). Method A best of 4 keeps more pairs touching (578, against B442's 562).
- **Occlusion not measured strictly.** The reviewers' "cleanly in front" call (552 of 626 for B442) is loose; the
  stricter blind call of which object is in front has not been run.
- **Shadows not measured.** No read of whether one object's shadow falls correctly on the other.
- **64 by 64 synthetic scenes only.** One setup, one rendered world, two colours.

<a href="figures/limits-langevin-steps-rearrange-layout.png"><img src="figures/limits-langevin-steps-rearrange-layout.png" width="600" alt="Three rows of twelve pictures: B442, B442 with Langevin step size 0.05, and 0.2; the Langevin rows rearrange the scene, merging, splitting or adding objects."></a>

**Ideas that failed their bars** (supervisor.md): Langevin corrector steps, on the plain sum and on the corrected
score (-41 and -62 counts right of 384 tuning cases; shown above, first four seeds per count); classifier and
discriminator guidance; count steering on each expert (+5 of 384 against a +20 bar); a learned counter inside
repair (-30); a centre-steering dial (+3 and +7 against +20); the two-count correction (helps mixed counts, costs
contact: 1,106 against a 1,191 bar). Object slots with layout repair reached +15 against B442's +20 bar (automatic,
384 tuning cases); count guidance at strength 3 passed against Method A but stays below B442.

**Still running, results due 3 to 4 December:** a global whole-picture branch, a mask and depth-order loss, a
boundary-weighted loss, red-to-blue cross-attention, a count loss on the predicted picture, slots trained with the
centre head, two more training seeds of B442, three times longer training with weight averaging (supervisor.md).

### One comparison table against other methods

Both counts right and red meets blue of 626 touching test cases. "Blind" is the reviewers' count; "automatic" is the
colour-blob counter, which under-reads (Method A 299 automatic against 354 blind).

| Method | Both counts right | Red meets blue | Read by | Compute multiple | Source |
|---|---:|---:|---|---:|---|
| B442, best of 4 | 514 | 569 | blind | 4.22 | P1-aq |
| Method A, best of 4 | 474 | 578 | blind | 4.0 | P1-aq |
| B442, 1 try | 442 | 562 | blind | 1.056 | P1-af |
| Joint model, same 7,274 scenes, with layout repair | 407 | 511 | blind | unknown | P1-aq |
| Layout repair on Method A | 405 | (not called) | blind | about 1.055 | P1-ad |
| Object-centre head, 1 try | 401 | (not called) | blind | 1.0 | P1-ad |
| Preference fine-tune (Diffusion-DPO on counts) | 376 | (not called) | blind | 1.0 | P1-ad |
| Method A, 1 try | 354 | (not called) | blind | 1.0 | P1-ad |
| Joint model alone | 311 | 522 | automatic | unknown | 30 November summary |
| Paste: each colour drawn alone, lower object on top | 199 | 517 | automatic | unknown | 30 November summary |
| SuperDiff AND | (merged blobs) | 0 | automatic | not recorded | P1-d |
| Plain sum (Composable Diffusion's rule) | (merged blobs) | 0 | automatic | 1.0 | P1-an |
| DCFM, CoInD, Logical Guidance, Bradley et al., FKC | not yet compared | not yet compared | | | |

## 8. Where the method can go

<a href="figures/next-where-the-method-can-go.png"><img src="figures/next-where-the-method-can-go.png" width="620" alt="Map: Paper 1 core in the centre; above, five interactions (contact measured, occlusion partly, shadow, colour, overlap not measured); below, the wider plan's four setups; left Paper 3, right Paper 2."></a>

**Other interactions, each as its own experiment.** Contact is measured (562 of 626 meet, 552 cleanly in front,
blind). Occlusion needs the strict blind call of which object is in front (a reviewer round, no GPU). Light and
shadow, colour bleeding between touching objects, and overlap (one object through another) are not measured or
designed. Each would need its own render set, its own read, and a bar written before the run.

**The wider Paper 1 plan** (`plans/paper-1-clevr-touching/plans/02-widen-to-four-setups-and-dcfm.md`, step 79,
approved, not started; every bar in code before any run): (1) Colored MNIST against DCFM, 50 of 100 combinations
seen, both attributes present on unseen combinations at least 0.9 of seen supports the claim, below 0.7 is a null;
FID only if DCFM's protocol can be matched; (2) two-digit MNIST, half of 100 pairs seen; (3) blue squares with red
circles, the combination still to be defined by the owner; (4) chest X-ray, cardiomegaly with effusion, composed
experts against a model trained on 611 real joint films, after a scorer reaches AUC 0.75.

<a href="figures/next-xray-mapping.png"><img src="figures/next-xray-mapping.png" width="520" alt="Mapping of Paper 1's parts onto chest X-rays: red and blue experts become TB and nodule experts, the empty model becomes a no-finding prediction, the centre head becomes a nodule-location head, layout repair uses a nodule detector."></a>

This earlier mapping uses the nodule with tuberculosis pair, which the wider plan has since moved to Paper 3
because the nodule detector missed its bar (0.693 against 0.75); the mapping of parts holds for cardiomegaly with
effusion. Source: `artifacts/notes/progress/paper1-applied-to-xray.png`.

**Paper 2** applies controls for one interaction, identity (two clear animals rather than a hybrid), on SDXL with
CO3; the identity dial's first results were inconclusive or null (`setup/state-of-both-papers.md`). **Paper 3**
takes the ecological and clinical validity of composed X-rays: whether one finding hides another, a reader study,
and the nodule with tuberculosis pair (wider plan, "What moves to Paper 3").

## 9. The brief and the questions

[The one-page brief](one-page-brief.md) is the five-minute read before the meeting. [The likely questions](likely-questions.md)
holds the questions a supervisor is likely to ask with short answers and sources, the questions for the owner, and
the numbers this briefing had to mark unknown.

## Files in this folder

| File | What it is | Where it came from |
|---|---|---|
| `README.md` | this briefing | written for this folder, 2 December |
| `one-page-brief.md` | the five-minute read | condensed from this README |
| `likely-questions.md` | supervisor questions with answers; questions for the owner; unknown numbers | this README and supervisor.md |
| `executive-summary-as-of-30-nov.md` | the 30 November summary, unchanged | copy of `artifacts/notes/progress/setup/paper-1-executive-summary.md` |
| `make-figures/` | the scripts that drew or cropped every new figure | written for this folder; run with `/home-mscluster/mmolefe/miniforge3/envs/co3/bin/python -I <script> ...` |
| `figures/zoom-1-whole-system.png` | rung 1 diagram | `make-figures/ladder.py`, from supervisor.md and the Paper 1 code |
| `figures/zoom-2-experts-and-plain-sum.png` | rung 2: lone experts, plain sum, Method A on 4 test cases | `ladder.py`, pictures from `paper1-first-lone-red`, `paper1-first-lone-blue`, `paper1-first-row-plainsum`, `paper1-methodA-joint4-w192-u48k-twice/rows` |
| `figures/zoom-3-correction-network.png` | rung 3: the correction network's inputs, layers, outputs | `ladder.py`, from `paper1_interaction.py` |
| `figures/zoom-3b-training-against-sampling.png` | training against sampling: where a corrector can act, and what the correction's target holds | `make-figures/train_vs_sample.py`, from `paper1_interaction.py` (`training_loss`, `interaction_denoiser`) |
| `figures/zoom-3c-exact-toy-split.png` | exact split of the correction into sampling gap and interaction on the 16 by 16 squares toy | copy of `artifacts/notes/progress/paper1-exact-toy-split.png`; supervisor.md 3 December 08:48 (P1-bg, commit aa0ee177) |
| `figures/zoom-4-one-denoising-step.png` | rung 4: one step in numbers (illustrative) with real finished pixels | `ladder.py`; sigmas from `paper1_sample.py` |
| `figures/dcfm-fig3-toy-missing-mode.png` | DCFM Figure 3, p4 | cropped from `targets/pdfs/2606.10153.pdf` by `make-figures/crop_dcfm.py` |
| `figures/dcfm-fig4-method-overview.png` | DCFM Figure 4, p6 | same |
| `figures/dcfm-fig5-novel-digits.png` | DCFM Figure 5, p6 | same |
| `figures/dcfm-table1-colored-mnist-fid.png` | DCFM Table 1, p7 | same |
| `figures/dcfm-fig8-generated-xrays.png` | DCFM Figure 8, p8 | same |
| `figures/dcfm-fig9-xray-fid-vs-utility.png` | DCFM Figure 9, p8 | same |
| `figures/paper-1-against-dcfm-what-each-sees.png` | Paper 1 and DCFM side by side, stage by stage | `make-figures/vs_dcfm.py` |
| `figures/findings-same-cases-every-version.png` | 8 versions on the same 12 test cases, blind calls on each tile | `make-figures/grid_main.py`, calls from blind rounds P1-ad, P1-af, P1-aq; the joint-model column's compute label reads 0.2x (measured 0.1694 s against 0.7655 s per picture, supervisor.md); still the 2 December set of versions, to be replaced |
| `review/adversarial-review-prep-session.md` | independent adversarial review of the Paper 1 programme as of 6 December: 17 findings with severity, falsification table, order of work | written by this session from the deep dive, supervisor.md, the register v1, the G-04 protocol and the code; sent to the supervisor |
| `figures/zoom-level-1-whole-system.png` | level 1 of the refreshed ladder: the whole system, four tries, autoguidance, layout input, with the networks drawn as U-Nets | `make-figures/zoom_level1.py`; sizes from `paper1_interaction.py`, `paper1_joint_model.py`; counts from supervisor.md |
| `figures/ladder-0p5-overview.png` | level 0.5, figure 1: one real case (2 red + 2 blue, seed 20000) from noisy input to the kept picture, annotated explainer style | `make-figures/ladder_overview.py`; pictures from `paper1-first-lone-red`, `paper1-first-lone-blue`, `paper1-first-row-plainsum`, `paper1-d13-pick` |
| `figures/ladder-0p5-expert-u.png` | level 0.5, figure 2: one frozen expert drawn as a U, each stage showing the red expert's real feature map for the 2 red scene (seed 20000, noise level 1; all channels reduced to 3 colours by principal components), skip arrows, the noise-level and count lane, one block opened in 3 steps | `make-figures/unet_feature_maps.py` (runs the real red expert, loop-6 r-full EMA 0.100) then `make-figures/ladder_expert_u.py`; sizes from `paper1-joint-rival/edm2/log.txt` |
| `figures/ladder-0p5-correction-net.png` | level 0.5, figure 3 (current): the final version's correction as a network: each CLEVR input as a stack of channel sheets, the layout lane, the U as slabs with the 3 x 3 window and one block opened, the conditioning layers as circles, 3-channel correction and 2-channel centre maps out, and a panel reading the correction as a change to the score, with the measured sizes (plain move 1.00, correction 0.071, root mean square over the latent, noise level 1) | `make-figures/correction_feature_maps.py` then `make-figures/ladder_correction_net.py`; structure from `paper1_interaction.py` and `paper1_d11_layout.py` |
| `figures/ladder-0p5-plain-sum.png` | level 0.5, figure 4: the plain sum drawn three ways: as networks (three frozen U-Nets with feature maps, the sum node, the trained correction U-Net, the add), arrows tip to tail at the measured lengths (red 0.086, blue 0.084, sum 0.137, correction 0.071, angle 73 degrees, root mean square over the latent, noise level 1), and the overlap of two densities (schematic), with the lone red, lone blue, plain sum and final pictures for the 2 + 2 request | `make-figures/correction_feature_maps.py` and `make-figures/unet_feature_maps.py` then `make-figures/ladder_plain_sum.py`; pictures under `paper1-first-lone-red`, `paper1-first-lone-blue`, `paper1-first-row-plainsum`, `paper1-d13-pick` |
| `figures/ladder-0p5-sampler.png` | level 0.5, figure 5: one denoising step on the request's real pictures (plain sum plus correction gives the guess, the move is 28% of the way at step 18's noise levels 1.174 to 0.845), then the 32 steps in a row with the recipe: correction applied twice on steps 0 to 15 and once on 16 to 31, repair at step 14, removal at step 18, autoguidance on 23 to 31 at weight 1.5, four tries, about 1,681 network calls per picture | `make-figures/ladder_sampler.py`; recipe facts from `paper1-d13-tries-626/d13-try0-c2/summary.json` |
| `figures/ladder-0p5-correction-u.png` | earlier version of figure 3 (plain tiles, no network sheets or score panel): the final version's correction (the only trained network) as a small U with real feature maps on the 2 red and 2 blue request (seed 20000, noise level 1): 12 joined input channels, layout input, 64 x 64 and 32 x 32 stages, 3-channel correction and 2-channel centre maps out, added to the plain sum | `make-figures/correction_feature_maps.py` (runs the real experts and `paper1-d11-layout/interaction-final.pt`) then `make-figures/ladder_correction_u.py`; structure from `paper1_interaction.py` and `paper1_d11_layout.py` |
| `figures/results-b1-table.png` | one bar per method for ours and the joint model on counts right, red touches blue and both right, of 626, from the same blind sheet | `make-figures/results_scorecard.py`; blind-read.json of `paper1-g06-blind-626` |
| `figures/results-b2-side-by-side.png` | results: the same request and seed drawn by the joint model given the layout and by our final version given the layout, four tries each on one blind sheet, three blocks (first requests in seed order, joint wrong and ours right, ours wrong and joint right) with blind marks | `make-figures/results_side_by_side.py`; `paper1-g06-blind-626` call files (rows joint_layout_given_four_tries, correction_layout_given_four_tries) |
| `figures/results-b3-counts-against-calls.png` | results: counts right and touching right (of 626, blind) against network calls per picture, one point per measured version, ours joined in the order parts were added (not a fit), three joint baselines | `make-figures/results_cost_graph.py`; same blind-read.json rounds as the results table (one-try point and the four-try and guidance calls copied from supervisor.md) |
| `figures/results-b4-story.png` | results: where we started, what went wrong, what went right: one request (2 red + 2 blue, seed 20000) drawn by each of eight versions in build order with its blind counts and touching, and five dead ends with their numbers | `make-figures/results_story.py`; blind-read.json of `paper1-p1ad`, `p1af`, `p1cu`, `p1dd`, `d10`, `d12`, `d13` rounds; dead-end numbers from supervisor.md |
| `figures/ladder-0p5-overview-simple.png` | main talk figure 1: one request from noise to the kept picture in five stages, with three frozen experts and one trained correction | `make-figures/ladder_overview_simple.py` |
| `figures/ladder-0p5-plain-sum-simple.png` | main talk figure 4: why the plain sum misses touching objects, the overlap picture and four real pictures | `make-figures/ladder_plain_sum_simple.py` |
| `figures/ladder-0p5-sampler-simple.png` | main talk figure 5: one denoising step repeated 32 times, with its five phases | `make-figures/ladder_sampler_simple.py` |
| `figures/results-b5-data-needed.png` | ours against the joint model at 800, 1,300 and 6,546 joint scenes, exact counts of 626 | `make-figures/results_data_need.py` |
| `figures/story-iclr-reviews.png` | from the ICLR reviews to this paper | `make-figures/story_iclr_reviews.py` |
| `figures/story-related-work.png` | how ours differs from the closest papers | `make-figures/story_related_work.py` |
| `figures/story-qualitative.png` | the same requests drawn by both methods, with the 15 and 19 requests only one gets right | `make-figures/story_qualitative.py` |
| `figures/story-evaluation.png` | the 626 unseen requests, the 384 tuning requests and how reviewers score | `make-figures/story_evaluation.py` |
| `diagrams/story-line.png` | the six steps of the talk | `make-figures/story_diagrams.py` |
| `diagrams/claim-map.png` | the five claims and the evidence for each | `make-figures/story_diagrams.py` |
| `figures/results-b5-few-scenes.png` | results: the joint model against our correction trained on 100 and 500 joint scenes, measured points only: M (both counts right and touching) by how long the joint model trained, and the share of pictures copying a training scene beside it; corrections as horizontal lines | `make-figures/results_data_curve.py`; `paper1-d5b-snapshots/table.md` (D5b). D14 and D30 (best version and layout-given joint model at 500 and 1,000 scenes) are not read yet |
| `figures/results-b6-where-we-still-fail.png` | results: where our final version still fails: the first three real failures of each type (too many, too few, not touching) from the final recipe's blind read, and seven measured limits with numbers and sources | `make-figures/results_limits.py`; `paper1-g06-blind-626` (row correction_layout_given_four_tries); limit rows from supervisor.md (G-06, D24, D5b, D26, D44 to D47, P1-q) |
| `figures/ladder-0p5-expert-unet.png` | earlier, denser version of figure 2: the frozen expert U-Net block by block (3 encoder and 4 decoder blocks per stage, attention at 16 x 16 and 8 x 8), one block opened, the noise-level and count conditioning | `make-figures/ladder_expert_unet.py`; structure from EDM2's `networks_edm2.py` (Block, UNet), weights per stage from the layer table in `paper1-joint-rival/edm2/log.txt` (124,202,021 weights) |
| `figures/findings-counts-against-compute.png` | blind counts right against compute | `make-figures/charts.py`, numbers from supervisor.md |
| `figures/findings-blind-round-2-dec.png` | the 2 December blind round | copy of `artifacts/notes/progress/paper1-blind-round-p1aq.png` |
| `figures/findings-contact-transfers-counts-do-not.png` | contact and counts per count pair, trained on 1+1 only against all nine | copy of `artifacts/notes/progress/paper1-reuse-grid.png` |
| `figures/findings-joint-data-curve.png` | counts right and contact at 1,500, 3,000, 7,274 joint scenes (automatic) | `make-figures/joint_data_curve.py`, supervisor.md 3 December 06:58 |
| `figures/limits-where-b442-still-fails.png` | B442's failures by kind, seed order within kind | `make-figures/grid_limits.py`, calls from blind round P1-af |
| `figures/limits-langevin-steps-rearrange-layout.png` | Langevin steps on the corrected score rearrange layouts | copy of `artifacts/notes/progress/paper1-langevin-corrected-score.png` |
| `figures/next-where-the-method-can-go.png` | map of next experiments by state | `make-figures/charts.py` |
| `figures/next-xray-mapping.png` | Paper 1's parts mapped onto chest X-rays | copy of `artifacts/notes/progress/paper1-applied-to-xray.png` |
