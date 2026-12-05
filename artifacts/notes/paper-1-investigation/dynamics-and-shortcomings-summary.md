# Paper 1: what goes wrong when diffusion experts are composed, step by step

An executive summary of Paper 1's shortcomings from its start (26 November 2026) to 5 December 2026,
organised by **when** in sampling each problem appears and **which part** of the system causes it.
It is written to be discussed with another assistant: it stands alone, names every experiment in
plain words, and ends with the literature and textbooks that should ground the next step.

Numbers come from the project's own records: the supervisor record
(`artifacts/notes/progress/setup/supervisor.md`), the investigation state (`STATE.md` beside this
file), the mathematical investigation (`03-mathematical-investigation.md`) and the earlier Paper 1
summary (`artifacts/notes/progress/setup/paper-1-executive-summary.md`).

## How to read the numbers

- **626 cases** is the evaluation set (touching red and blue objects, never used for tuning).
  **384 cases** is the tuning screen. A screen decides whether an idea goes forward; a claim needs
  the 626.
- **Blind** means counted by reviewer agents on shuffled, unlabelled pictures, with renders of known
  answer mixed in as a check (reviewers get 95 percent of those right). **Automatic** means a learned
  counter or a pixel rule; it is used for screens, never for claims.
- **Counts right**: both colours have the asked number of objects. **Contact** (touching): a red and
  a blue object meet, with no grey floor between them.
- **KID** (kernel inception distance) here uses DINOv2 features, not Inception, so its values are on
  a different scale from published CIFAR or CLEVR numbers. Lower is closer to real pictures. Only
  comparisons inside this project are meaningful.
- Every verdict was judged against a bar written before its result existed.

## Words this uses

| Word | Meaning |
|---|---|
| Expert | A frozen diffusion model (EDM2-xs, 64 by 64 pixels) trained on one concept alone: red objects, blue objects, or an empty scene. Red and blue take a count label (1, 2 or 3) |
| Guess, D | At every step, a model's guess of the clean picture from the noisy one |
| Plain sum | Composing by adding guesses: D_sum = D_red + D_blue − D_empty. This is Liu et al.'s Composable Diffusion "AND" |
| Correction, δ | A small learned network (about 9.9 million weights) that reads the noisy picture, the three experts' guesses, the noise level and the counts, and outputs what to add to the plain sum |
| Applied twice per step | The sampler computes the correction, shifts the experts' inputs by half of it, re-evaluates, and adds the correction again. Adopted 29 November because it raised contact |
| Joint model | The rival: one model of the same size trained from scratch on the same joint scenes |
| Step and noise level | 32 sampling steps from noise level σ = 80 (pure noise) down to 0.002 (clean). Step 10 is σ 10.5, step 14 is σ 3.8, step 18 is σ 1.2, step 21 is σ 0.4, step 31 is σ 0.002 |
| Layout repair | At step 14 a counter reads the preview; if a colour is short, a copy of one of its objects is pasted in, and if over, one is removed |
| B442 | The best single try on 3 December: correction (twice per step), an object-centre head, the step-14 repair |
| P1-ct | B442 plus a second object-level step: at step 18 remove the smallest extra objects, keeping each removal only if a 4-step look-ahead shows both colours at their targets |
| P1-cz | P1-ct with the late second application halved (steps 16 to 31). **The paper's method today** |

## The setting

```
noise ──► [ red expert ]──┐
     ├──► [ blue expert ]─┼──► plain sum ──► + correction δ (twice per step) ──► next step ──► ... 32 steps ──► picture
     └──► [ empty expert ]┘        ▲                                    │
                                   └──── step 14: layout repair; step 18: remove extras with look-ahead (P1-ct)
```

The claim the paper wants: given two separately trained experts, a small correction learned from a
few joint pictures matches or beats a joint model trained on the same pictures.

**Why this setting.** A real case motivates it: a hospital holds one model trained on films with
disease A and another trained on disease B, and too few films showing both to train a joint model.
CLEVR is the controlled stand-in, because a renderer gives exact ground truth (counts, masks, contact)
and the experts can be made to see one concept only.

## How everything was built

### The data

| Item | Detail | Why |
|---|---|---|
| Renderer | The CLEVR generator in Blender 2.78c, Cycles at 512 samples, fixed lights and camera; red (173, 35, 35) and blue (42, 75, 215); rubber or metal, about half each | Exact ground truth; the experts and the joint pictures share render settings, so any colour or material gap comes from the models (QI7 confirmed this) |
| Lone pictures | 15,000 per colour (5,000 each at 1, 2 and 3 objects), only that colour in the scene; 5,000 empty scenes | Each expert must never see the other concept |
| Joint pictures | 7,274 scenes where a red and a blue object touch, equal counts per colour; 6,546 for training, 728 held out as the "real" reference | Touching is where composition fails; equal counts keep the label simple |
| Evaluation | 626 touching cases (134 at one of each, 236 at two, 256 at three) never used for tuning; 384 separate tuning cases (128 per count) | Screens on the 384, claims on the 626 |
| Resolution | 64 by 64 pixels | Fast enough to run hundreds of variants |

### The models

| Model | Architecture and size | Training | Why |
|---|---|---|---|
| Red and blue experts | EDM2 U-Net, preset edm2-img64-xs, 124 million weights each, a one-hot count label (1, 2 or 3) | Each on its 15,000 lone pictures, 2 million images seen (2,000 kimg); weights averaged with EMA 0.100 | A standard, strong pixel-space diffusion recipe at 64 pixels; the smallest preset keeps runs cheap |
| Empty expert | Same preset, no label | 5,000 empty scenes | The background term the plain sum subtracts so the floor is not counted twice |
| Bigger experts (measured, never composed) | edm2-img64-s, 192 channels in place of 128 | Same recipe, learning rate 0.010 in place of 0.012, about 9 to 10 hours each | Tests whether capacity matters (P1-bb, P1-dh) |
| The correction (Method A) | A convolutional network, width 192, about 9.9 million weights; inputs: the noisy picture, the three experts' guesses, the noise level and the counts; output: a picture added to the plain sum | EDM2's denoising loss on the joint training scenes: the sum plus the correction must recover the clean joint picture. 48,000 updates; best checkpoint at update 21,750 for the version in use | Small and local because contact and occlusion are local; it reads each expert separately because that was worth 266 against 161 all-right over reading the picture alone |
| Object-centre head | An extra output on the correction that predicts where each colour's object centres are, trained from the renderer's per-object masks (loss weight 10) | Trained with the correction | It gave +47 counts blind. Its targets come from renderer masks the joint model never saw, so the counts lead rests partly on extra supervision (a stated confound) |
| Joint model (the rival) | One EDM2-xs network, same size as one expert, the two counts as its label | From scratch on the same 6,546 joint training scenes, about the correction's training compute (6.4 against 5.95 GPU-hours) | The fair alternative: what you get by training on the joint data directly |
| Tuned joint model | The same joint model, its sampling tuned without retraining | Chosen by a rule fixed beforehand from 52 settings: snapshot 1,003 kimg, EMA 0.100, **autoguidance weight 2**, layout repair at step 10 | Gives the rival the same tuning effort we spent. Its KID of 113 comes with autoguidance, which our method has never used |
| Learned counter | A small network that counts objects per colour from a picture, 99.9 percent right on clean renders | Trained on renders with known counts | Screens and the best-of-N pick; never the claim |

### The sampler

- 32 Heun steps on the EDM2 schedule (ρ = 7), noise level σ from 80 down to 0.002. About 66.5
  network calls per picture for one model; 133 for the tuned joint model with autoguidance; about 356
  for P1-cz, because three experts and two correction applications run at every step plus the
  look-ahead previews.
- **Twice per step** (adopted 29 November): compute the correction, shift the experts' inputs by half
  of it, evaluate again, add the correction again. Why: contact rose from 539 to 572 of 626. Cost,
  found later: the colour shift, the matte look and the ghosts (QI8).
- **Layout repair at step 14** (σ 3.8): a preview of the finished picture is counted; a short colour
  gets a copy of one of its objects pasted in, an over colour loses one, and the next 8 steps are held
  to the repaired layout. Why: by step 14 objects are separate enough to count, and early enough for
  the sampler to blend the edit in.
- **Removal with look-ahead at step 18** (σ 1.2, P1-ct): remove the smallest extra objects, keep each
  removal only if a 4-step preview reads both colours at their targets. Why: removing at step 18 alone
  deleted real objects (P1-cn), and the counter's confidence did not tell them apart.
- **Halved late second application** (steps 16 to 31, P1-cz): the second application runs at half
  weight in the late steps. Why: that is where it over-corrects colour and material.
- **Best of N**: N tries from different starting noises, the learned counter picks one.

### How results are judged

- Every experiment has its bar (what counts as a pass) and a prediction written before it runs, and
  a failed bar closes the idea. A diagnosed failure may be revised at most twice, each revision
  changing one thing with a new bar.
- Claims are blind reads: reviewer agents call counts, contact and blending on shuffled, unlabelled
  pictures enlarged 8 times. A visible grey gap means not touching. Renders with known answers are
  mixed in, and reviewers get 95 percent of them right.
- Paired comparisons on the same cases use a one-sided exact McNemar test.
- Compute is reported beside every count, as network calls per picture.

## Where Paper 1 stands today

| Method | Counts right | Contact | KID (×1000, 384) | Ghosts |
|---|---|---|---|---|
| Plain sum (Liu et al.) | 79 of 384 (automatic) | 1 of 384 | 1,148 | not read |
| Joint model, tuned single try | 460 | 537 | **113** | 0.3% (QI2's joint read) |
| Joint model, best of 5 (about our compute) | **606** | 506 | not read | not read |
| B442 single try | 431 | 565 (older rule) | 888 | 7% |
| **P1-cz single try (ours)** | **520** | **548** | 647 | **0.5%** |
| P1-ct best of 3 | 587 | 572 | not read | not read |

Blind on the 626 unless marked. Against the joint model's single try, P1-cz wins counts (p 9e-6)
and is level on contact (p 0.17). At equal compute it wins contact against the joint model's best
of 5 (p 2e-4) and loses counts. On picture quality it is far behind: KID 647 against 113.

## The shortcomings, in the order they were found

| When | What we believed | What broke it |
|---|---|---|
| 26 Nov | Composing frozen experts plus a learned correction should give touching objects | The plain sum gives 0 of 626 touching: both experts claim the same pixels and melt into purple |
| 27 to 29 Nov | The correction alone fixes contact | It does (572 of 626 with two applications per step), but counts stay low (354) |
| 29 Nov | Two applications per step are simply better | Adopted for contact (539 → 572). On 4 December it was found to cause the colour shift, the matte look and the ghosts (QI8) |
| 1 to 3 Dec | Bigger networks or a global view (attention, transformers) fix counts | None beat the small convolutional correction. Only object-level signals helped: the centre head (+47 blind) and the step-14 repair (+51) |
| 3 Dec | The experts miscount, so the composition miscounts | Wrong: with an accurate counter the experts alone get 569 of 626 right, the composition 394 (P1-bh). Counts are lost in composing |
| 3 Dec | Training-free samplers close the gap | SuperDiff 0 of 626 contact; Langevin steps reshuffle the layout (−41 and −62 counts); Feynman-Kac weights collapse near the end of sampling |
| 4 Dec | Learned steering can fix counts | Counter steering, label swaps and expert-map steering all failed (CT1, CT5, CT1b, CT5c). Object-level edits with a look-ahead worked (P1-ct: 431 → 500 blind) |
| 4 Dec | Our pictures are fine apart from counts | They are easy to tell from real (classifier 0.998 against 0.530 for the joint model), too bright, too saturated, never metallic (QI1 to QI7) |
| 4 to 5 Dec | Training the correction differently fixes quality | Longer training pushes objects apart (−21 contact); training for two applications loses more contact (−18); an adversarial term never trained (its discriminator stayed at chance) |

## The dynamics, stage by stage

This is the core of what the experiments have taught. Each stage names what is decided there, what
goes wrong, and the evidence.

### Early steps (0 to about 10, noise 80 down to 10): the layout is still open

| Observation | Evidence |
|---|---|
| Where objects go is not yet fixed: re-noising the state and continuing with fresh noise moves almost every object, in our method and in the joint model alike | D6: object positions agree with the original on 0.00 to 0.03 of forks from steps 0 to 14, 0.15 from step 18, 0.74 from step 21 and 0.96 from step 25 (96 cases, 4 draws each); counts and contact are fixed by step 21, positions by step 25 |
| Changing the early steps reshuffles the layout | Langevin steps on the plain and the corrected sum lost 41 and 62 counts (3 Dec) |
| Steering towards a count early barely acts | Counter steering (CT1, P1-bx): 270 against 275, bar +40. Expert-map steering at steps 6 to 14 (CT1b, P1-cp): +5 on the cases it reached |
| The state still looks like real half-drawn pictures | A classifier trained to tell the sampler's states from noised real scenes reads about 0.6 up to step 16 (P1-cj) |
| Two applications early are what build contact | Applying once late but twice early loses only 15 touching (P1-ck), while once everywhere loses 33 (539 against 572) |
| In the earlier SDXL animal work, the same window decides whether two animals appear or fuse | The compose rate falls off a cliff over steps 0 to 10 there, and the correction's shared part is largest at steps 0 to 2 and near zero after step 20 (recorded in the SDXL report pages) |

### Middle steps (about 10 to 18, noise 10 down to 1.2): objects become discrete, counts become editable

| Observation | Evidence |
|---|---|
| By step 14 objects are separate enough to count and to copy or remove | The step-14 repair adds +51 counts blind (B442's ancestor) |
| Removing objects at step 18 also removes real ones | P1-cn: too few rose by 10; a counter's confidence does not separate true extras (P1-cl) |
| A short look-ahead makes removal safe | P1-ct: keep a removal only if 4 steps later both colours are right; 431 → 500 blind (P1-cu) |
| Adding an object back with a look-ahead helps a little | P1-db: too few 20 → 12, counts short of the bar by 3 |
| **The transition to "looks fake" happens at the end of this stage** | The same classifier reads 0.83 at step 19 and 0.96 at step 21 (P1-cj). The damage appears between step 16 and step 21 |

### Late steps (about 19 to 31, noise 1 down to 0.002): colour, material, seams and ghosts

| Observation | Evidence |
|---|---|
| The second application per step over-corrects: colours too bright and saturated, metal turns matte, faint ghost objects appear | QI8: once per step matches real colour (red saturation 0.558, value 0.431; real 0.560, 0.435) and draws shiny metal; twice gives 0.662, 0.561, flat and matte. Ghosts 0.5% once, 3.7% plus 2.2% floating twice |
| Halving the late second application fixes most of that and keeps contact | P1-cm: KID 888 → 628, ghosts 9.1% → 1.0%, contact kept. Under P1-ct (P1-cz): blind counts +20, ghosts 7.2% → 0.5% |
| Contact is still partly made late, but not at the join pixels | Once-late loses 15 touching (P1-ck). Restoring the full late pass only where red meets blue brings none of it back and doubles ghosts (P1-de) |
| A one-step guess at low noise looks real; the damage builds up across steps | The same discriminator that stays at chance on the correction's one-step guesses (0.50 under hinge and under plain cross-entropy, P1-ci, P1-df, P1-dg) tells finished B442 pictures from real at 0.95 to 0.99 held out (P1-dg). The discriminator works; the one-step guesses carry no damage it can see |
| Particle weighting breaks down near the end | Feynman-Kac weights collapse on CLEVR because their increments do not shrink as noise goes to zero (MATH-09); 32 steps under-correct even on a Gaussian test that 256 steps pass (MATH-12) |
| The joins-only late correction gave the lowest KID seen | P1-cm's arm with the late correction only at joins: KID 498, contact 346 against 357. Not yet tried under P1-cz |

### State transitions worth naming

| Transition | What happens |
|---|---|
| Layout commits late (steps 18 to 25, noise 1.2 down to 0.1) | Positions, counts and contact lock between steps 18 and 25 under fresh noise (D6), for our method and the joint model alike, so the timing is a property of diffusion on these scenes, not of composition |
| Blobs to objects (around step 14) | Objects become countable and movable; the repair works here |
| Too many becomes too few | Every fix that cuts extra objects risks deleting real ones (P1-cn, P1-cs). Training the correction longer flips extra objects into missing ones (control: too many 80 → 52, too few 19 → 56) |
| Shape to surface (steps 16 to 21) | Colour, material and the fake look appear; this is where over-correction shows |
| Surface to pixels (σ below 1) | One-step guesses may look real while finished pictures do not: the error accumulates rather than appearing in any single step |

## The dynamics, part by part

### The experts

- Alone they are good: counts right 569 of 626 (learned counter), colours and material indistinguishable
  from their training pictures (classifier at chance, QI7).
- They are not the count bottleneck (P1-bh) and not the colour bottleneck (QI7).
- Bigger experts (EDM2-s) sit 21 to 29 percent closer to their own training pictures by KID (red 206 →
  164, blue 288 → 206, P1-dh). They have never been composed.
- The empty-scene expert's own errors enter every step and have never been isolated.

### Summation (the plain sum)

- It blends at contact: 1 of 384 touching, KID 1,148.
- Theory says adding noised experts' scores is not the score of the noised product unless the experts
  own disjoint, independent parts of the picture (Du et al.; Bradley et al.). On a toy of coloured squares
  the gap is exactly zero (P1-bg); on CLEVR the shared floor, light and shadows break that condition.
- On mixture experts the plain sum is a temperature mismatch in pair weights (MATH-05).
- Closing the sampling gap exactly can move samples away from the joint pictures (MATH-17), and an exact
  product of perfect experts can still miscount, only ever merging objects (MATH-18).

### The correction

- What it must learn splits into two parts: the **sampling gap** (what the sum gets wrong about the
  experts' own product) and the **interaction** (what joint pictures have that the product lacks:
  contact without blending, occlusion, shared light, counts that touching breaks).
- It needs to see each expert's guess separately: without them all-right falls from 266 to 161.
- Applied once it keeps the experts' colours and metal; applied twice it builds more contact but
  over-corrects. The second application starts from inputs already shifted by half the first correction,
  so it extrapolates past the target. Correction Training (Ahn et al., 2026) reports the same
  oversaturation for repeated passes over a frozen base model.

### Training against sampling

- The correction is trained on real joint scenes with noise added, but used on states the sampler made.
  Those are different distributions (often called exposure bias).
- Every training change so far cost contact:
  - Training longer in the usual way: −21 contact (P1-cb).
  - Training for the two applications: −18 more (P1-ca).
  - Adding an adversarial term: its discriminator never learned (P1-ci, P1-df).
- **Rollout training** (P1-bz, running) trains the correction on the sampler's own states, the direct
  test of this mismatch.
- The earlier SDXL work saw the same pattern: training the correction longer made pictures worse while
  its weights grew without bound.

### Counting

- Counts are lost in composing, not by the experts.
- What works is object-level and discrete: the centre head, the step-14 repair, removal with a
  look-ahead, best of N.
- What fails is continuous steering: counter gradients, label swaps, expert count pushes (labels stop at
  3, so count-3 cases cannot be pushed up), token adapters (CT7, heading for a fail).
- The automatic counter misses about half of the missing objects that blind reviewers find on removal
  methods (QI12), so any removal method's numbers need a blind read.

### Fidelity (QI1 to QI7)

| | Question | Answer |
|---|---|---|
| QI1 | Do objects hide each other, or does a colour go missing? | No hiding problem shown; we lose a colour less often than the joint model |
| QI2 | Are there ghosts (faint half-objects)? | Yes, 5 to 9 percent of pictures against 0.8 percent in real ones; now 0.5 percent with P1-cz |
| QI3 | Are sizes and positions realistic? | Yes, apart from one seed's spacing |
| QI4 | Are colours right? | No: colour distances 15 to 32 times the joint model's, and no metal |
| QI5 | How far from real overall (KID)? | 845 to 892 then, 647 now, against the joint model's 113 (and 416 untuned) |
| QI6 | Can a classifier tell ours from real? | Yes, at 0.998; the joint model's pictures only at 0.530 |
| QI7 | Is it the experts or the composing? | The composing: alone, each expert matches its training pictures |

## Every experiment, in plain words

### The count programme (CT)

| Step | In plain words | Result |
|---|---|---|
| CT1 (P1-bx) | Push each step's picture towards the right count using a counter's gradient | Failed: 270 against 275 (bar +40) |
| CT1b (P1-cp) | Push only where each expert's own count map points, steps 6 to 14 | Failed: 280 against 295 |
| CT2 (P1-cb) | Control: train the correction longer the usual way | Counts 272, contact 335; contact −21 against B442 |
| CT3 (P1-bz) | Train the correction on the sampler's own half-drawn pictures | Running, about 3 more days |
| CT4 (P1-ca) | Train the correction to be right after two applications | Failed: counts +14, contact −18 against the control |
| CT5 (P1-cc), CT5b (P1-ch) | Where a colour is over or short, swap that expert's count label for one step | Did not act |
| CT5c (P1-co) | Amplify each expert's count signal inside its colour | Failed: count labels stop at 3 |
| CT6 (P1-cd) | Place the step-14 repair where the experts' maps say | +43 counts but too many missing objects |
| CT6b, CT6c (P1-cg, P1-cl) | Remove extras only when two counters agree, or above a confidence | Failed; confidence does not separate true extras |
| CT6d (P1-cn, P1-cs, P1-ct) | Remove, look ahead, undo if wrong | Passed in its third form, P1-ct: 431 → 500 blind |
| CT6f (P1-db) | Add a missing object with a look-ahead | Failed by 3; a small effect worth stacking later |
| CT7 (P1-ce) | Give each expert one learned token per object | First run unstable; revision running, heading for a fail (overlap 0.195 against 0.5) |
| CT8, CT8b to CT8f | Blind rounds: P1-ct and P1-cz against B442 and against the joint model | P1-ct and P1-cz pass; see the table above |
| CT9 (P1-cj, P1-ci, P1-df) | A realism push: a noise-aware classifier's gradient; an adversarial fine-tune | Closed: the classifier sees nothing before step 19; the discriminator never learned |
| CT10 (P1-cf) | A small head learns which way to push towards the right counts | Running; results tonight |

### The quality and interaction pass (QI)

| Step | In plain words | Result |
|---|---|---|
| QI1 to QI7 | Measure occlusion, ghosts, layout, colour, KID, realism and where the colour gap comes from | See the fidelity table above |
| QI8 | Which stage makes the colour shift and the ghosts? | The second application per step |
| QI9 (P1-ck) | Two applications early, one late | Quality much better (KID −52%), contact −15: failed its contact limit |
| QI10 (P1-cm) | Halve the late second application, or keep it only at joins | Both passed; halved went forward (KID 888 → 628) |
| QI11 (P1-cq) | Halved late pass inside best of 4 on the 626 | A trade: KID 855 → 640, contact 576 → 555 |
| QI12 | How often the counter misses what reviewers find | It catches 0.54 of missing objects on removal methods |
| QI13 | Does the pixel contact rule match reviewers? | Reviewers counted 1 to 2 pixel gaps as touching; a stricter blind rule was adopted |
| QI14 (P1-cy) | Strict blind contact against the joint model | Passed: 557 against 538 (p 0.038) |
| QI15 (P1-cz) | Halved late pass under P1-ct | Passed blind: counts 521 against 501, ghosts 7.2% → 0.5%. **The method today** |
| QI16 (P1-de) | Full late pass at joins, half elsewhere | Failed: no contact back, ghosts doubled |
| QI17 (P1-dh) | Bigger experts' own KID | 21 to 29 percent closer to their training pictures |

## What we still do not know

1. **How large the sampling gap is on CLEVR**, and at which steps. The toy says zero for disjoint
   experts; CLEVR shares floor and light.
2. **Why contact needs the second application**, and where in time it is made, since it is not made
   at the join pixels late (P1-de).
3. **How the damage accumulates.** A single guess from a real noised scene looks real (P1-dg), and one application is already the right size there (D1); the damage appears only along the sampler's own trajectory. Which steps add it, and how fast, is open (D1's trajectory half, D4, D6).
4. **Whether training on the sampler's own states removes the training-against-sampling mismatch**
   without costing contact (P1-bz running).
5. **Whether bigger experts carry their gain through composition**, and whether the correction trained
   for the small experts transfers.
6. **The KID floor is zero** (real against real: −1.1 to +1.1, intervals within ±13, P1-dg), so 113 for the rival, 164 to 288 for the experts alone and 647 for P1-cz are all true distances from real.
7. **How few joint pictures the correction needs** against a joint model trained on the same few.
   This is the paper's central claim and is not yet run.
8. **A continuous picture of the correction over time**: its size, its direction and how much of it is
   shared across seeds, per noise level. The SDXL work measured these; CLEVR has not.

## Where to ground it: literature and textbooks

### Papers

| Topic | Read | Why |
|---|---|---|
| Composition by summing scores | Liu et al., Composable Diffusion (arXiv 2206.01714) | Our plain sum; their CLEVR FID uses Inception features on a different task |
| Why sums are not the noised product | Du et al., Reduce, Reuse, Recycle (2302.11552) | Defines the sampling gap; MCMC correctors |
| When composition is exact | Bradley et al., Mechanisms of Projective Composition (2502.04549) | Disjoint, independent factors; explains the toy's zero gap |
| Particle correction of products | Skreta et al., Feynman-Kac Correctors (2503.02819) | Weights for products; why they collapse at low noise here |
| Repeated correction passes | Ahn et al., Correction Training for Diffusion Models (2610.14136) | Oversaturation from repeated passes over a frozen model; matches QI8 |
| When features appear during sampling | Biroli et al., Dynamical Regimes of Diffusion Models (2402.18491); Sclocchi et al., A Phase Transition in Diffusion Models Reveals the Hierarchical Nature of Data (2402.16991); Li and Chen, Critical Windows (2403.01633) | Theory of early "commit" and late detail windows; the frame for our early, middle and late stages |
| Training on real states, sampling on generated ones | The exposure-bias literature for diffusion (Ning et al., Input Perturbation Reduces Exposure Bias, ICML 2023) | The mismatch CT2 to CT4 keep hitting |
| Quality from a weaker guide | Karras et al., Guiding a Diffusion Model with a Bad Version of Itself (autoguidance, 2406.02507) | A quality fix native to EDM2 |
| The backbone and its training | Karras et al., EDM (2206.00364) and EDM2 (2312.02696) | Sampler schedule, post-hoc EMA, network presets |
| Counting | Make It Count (2406.10210); Demystifying Numerosity (2510.11117); Local Mechanisms of Compositional Generalization (2509.16447) | Object-level repair; why scale alone does not fix counts; local scores |
| Closest methods | CFGComposer (2611.15101), SuperDiff (2412.17762), CO3 (2509.25940) | What our correction must be distinguished from |
| Metrics | Stein et al., Exposing Flaws of Generative Model Evaluation Metrics (2306.04675) | Why DINOv2-based distances differ in scale from Inception ones |

### Textbooks and foundations

| Topic | Where | Why |
|---|---|---|
| Forward noising, reverse SDE, probability-flow ODE | Särkkä and Solin, *Applied Stochastic Differential Equations*; Song et al., Score-Based Generative Modeling through SDEs (2011.13456) | The continuum the correction lives on |
| Fokker-Planck and how densities evolve under noise | Särkkä and Solin; Øksendal, *Stochastic Differential Equations* | Why the product does not commute with noising (MATH-03) |
| Langevin dynamics and MCMC | Roberts and Tweedie on Langevin diffusions; any MCMC text | Correctors, and why they reshuffle layout early |
| Sequential Monte Carlo and weight degeneracy | Chopin and Papaspiliopoulos, *An Introduction to Sequential Monte Carlo* | Feynman-Kac weights and their collapse |
| Products of experts | Hinton, Training Products of Experts by Minimizing Contrastive Divergence (2002) | The original product and its normalising problem |
| Diffusion models as a whole | Bishop and Bishop, *Deep Learning: Foundations and Concepts*, diffusion chapter; Murphy, *Probabilistic Machine Learning: Advanced Topics*, diffusion chapter | A grounded reference for every term above |

## Questions to work through

1. Can the correction's behaviour be described as a function of noise level (size, direction,
   locality) with a theory that predicts the three stages seen here?
2. Is "two applications per step" a crude fixed-point iteration? If so, what is the right number
   of iterations per noise level, and does a damped or adaptive schedule follow from the maths?
3. Is the late fake look a sum of small one-step errors (accumulation), and if so, what corrector
   or training objective controls accumulated error rather than per-step error?
4. Which parts of the interaction are decided early (layout, count, who touches whom) and which late
   (seams, shading, material)? Should the correction have different forms in different windows?
5. Does exposure-bias theory predict the contact loss from extra training, and does rollout training
   fix it?
6. What would a continuous measurement programme on CLEVR look like: the correction's norm, its
   share outside the span of the experts' guesses, and its agreement across seeds, per noise level,
   mirroring what the SDXL work measured?
