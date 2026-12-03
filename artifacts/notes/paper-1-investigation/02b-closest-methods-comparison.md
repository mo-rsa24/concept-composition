# Closest methods: what Paper 1 shares with CFGComposer, CoInD and DCFM

Paper 1 adds a small learned correction to the plain sum of two frozen, separately trained experts.
Three published methods work on the same term: CFGComposer learns it and adds it back, CoInD and DCFM
train it to zero. This page compares the four row by row, says which Paper 1 claims would collide with
which paper, and recommends where CoInD's independence penalty could and could not help.

Each paper was read in full. CFGComposer (arXiv 2611.15101, register row LIT-074) and CoInD (arXiv
2503.01145, LIT-008) were read for this page, with section names in their rows of the
[literature register](02-literature-register.jsonl); both reads agree with the project's earlier
[CFGComposer note](../progress/noise-text-critic/01-reading/cfgcomposer.md) and
[CoInD note](../../../3-understanding-compositionality/artifacts/notes/coind-conditional-independence-loss/coind-conditional-independence-loss.md).
DCFM (arXiv 2606.10153, LIT-009) comes from the project's
[DCFM note](../progress/targets/dcfm-compositional-flow-matching-from-separate-silos.md), with its
equations checked against the PDF. Paper 1's facts come from the
[Paper 1 executive summary](../progress/setup/paper-1-executive-summary.md).

## Words this uses

**Plain sum.** $D_\text{sum} = D_\text{red} + D_\text{blue} - D_\text{empty}$, where $D$ is a model's
guess of the clean picture at noise level $\sigma$.

**Correction.** Paper 1's small network $\delta_\phi$, added to the plain sum. "Method A" is the
correction applied at both stages of every sampling step; "the best version" adds an object-centre head
and a layout repair.

**Joint rival.** One EDM2-xs network trained from scratch on the same joint scenes (history row
HIST-P1-p).

**Contact, counts right.** Of the 626 touching test cases, how many show red meeting blue, and how many
have both counts right. "Blind" means counted by reviewers on shuffled unlabelled pictures; "automatic"
means a colour-blob counter that misreads about one picture in seven.

## One term, three uses

All four methods are about the same quantity. Paper 1 writes the joint denoiser as the plain sum plus a
correction, and splits the correction into two parts:

$$
D_\text{joint} = D_\text{sum} + \delta^*, \qquad
\delta^* = \underbrace{(D_\text{prod} - D_\text{sum})}_{\text{sampling gap}} + \underbrace{(D_\text{joint} - D_\text{prod})}_{\text{interaction}}
$$

With $D(x;\sigma) = x + \sigma^2 \nabla_x \log p_\sigma(x)$,

$$
\delta^* = \sigma^2\, \nabla_x \log \frac{p_{\text{joint},\sigma}(x)\; p_{\text{empty},\sigma}(x)}{p_{\text{red},\sigma}(x)\; p_{\text{blue},\sigma}(x)}
$$

which is CFGComposer's copula score $s_I$ (its Eq. 9) with audio and text replaced by red and blue,
times $\sigma^2$. Paper 1 subtracts an empty-scene model where CFGComposer subtracts an unconditional
one; the identity holds for either choice, and the term absorbs the difference.

CoInD's penalty is the squared size of the same term inside one model. In Paper 1's units,
$\epsilon_\text{joint} - \epsilon_\text{sum} = -\delta/\sigma$, so CoInD's
$\mathcal{L}_\text{CI} = \lVert \delta \rVert^2 / \sigma^2$. DCFM's penalty (its Eq. 7) is the same
expression in flow-matching velocities.

So CFGComposer estimates the term and adds it, Paper 1 learns it and adds it, and CoInD and DCFM push it
to zero.

## Row by row

| | Paper 1 (Method A) | CFGComposer | CoInD | DCFM |
|---|---|---|---|---|
| **What is composed** | two objects, red and blue, touching in one 64 by 64 CLEVR picture | two conditions (speech audio, gesture caption) on one 300-frame motion sequence | attributes of one image: digit and colour, six Shapes3D factors, smile and gender | attributes of one image or trajectory: digit and colour, 14 X-ray disease labels, start and end quadrant |
| **Frozen** | three EDM2-xs experts (124M weights each): red only, blue only, empty scene | audio-to-motion and text-to-motion experts (Transformer, d 512, 8 layers) | nothing | DCFM-A: the peers' models while each client retrains its own (Eq. 13); DCFM-B: all experts, as teachers |
| **Trained** | the correction, a convolutional network of about 9.9M weights | a joint audio-text-to-motion model with the experts' backbone; initialisation not stated | one conditional U-Net (8.2M on Colored MNIST, 17.2M on Shapes3D) | DCFM-A: every client's expert again; DCFM-B: one new student |
| **Data for each part** | experts: 15,000 lone renders each (5,000 per count), empty 5,000; correction: the 7,274-scene joint pack, equal counts (the joint rival's training split is 6,546) | experts: the full BEAT audio-motion corpus (A2M, 300k steps) and gesture captions plus the authors' motion-caption set (T2M, 200k steps); joint model: 775 training clips, about 155 annotated gestures each placed at 5 offsets | one labelled dataset, all labels on every image, some combinations missing (diagonal or orthogonal support) | each client's own silo; no image leaves it |
| **Needs a full joint dataset** | needs some joint pictures; how few is the open question | needs a labelled joint set (775 clips) | needs every attribute value seen and every seen combination to have a neighbour differing in one attribute (Definition 1), not every combination | needs every attribute value in some silo and a minimum share of combinations seen (Definition 3.1); runs at a half and three quarters |
| **The term, as written** | $\delta^* = D_\text{joint} - D_\text{sum}$, split into sampling gap and interaction | $s_{ac} = s_a + s_c - s_u + s_I$, $s_I = \nabla_x \log \frac{p_t(x\mid a,c)\,p_t(x)}{p_t(x\mid a)\,p_t(x\mid c)}$ (Eq. 9) | $\mathcal{L}_\text{CI} = \mathbb{E}\lVert \epsilon_\theta(c_i) + \epsilon_\theta(c_j) - \epsilon_\theta(c_{ij}) - \epsilon_\theta(\varnothing) \rVert^2$ (Algorithm 1) | $\mathcal{L}_\text{CI} = \mathbb{E}\lVert v_\theta(x_t, y) - \hat v_\theta(x_t, y) \rVert^2$, $\hat v_\theta = v_\theta(x_t) + \sum_i (v_\theta(x_t, y_i) - v_\theta(x_t))$ (Eqs. 5, 7) |
| **How the term is estimated** | a separate small network reads the noisy picture, all three experts' guesses, $\sigma$ and the count | difference of a jointly trained model and the product, CFG style: $\hat\epsilon_I = \hat\epsilon_\text{AT2M} - \hat\epsilon_\text{PoE}$ (Eq. 11) | not estimated; penalised | not estimated; penalised |
| **Joint model at sampling** | no: experts plus correction | yes: $\hat\epsilon = \hat\epsilon_\text{PoE} + \lambda(\hat\epsilon_\text{AT2M} - \hat\epsilon_\text{PoE})$, $\lambda = 0.7$ (Eq. 12) | the model is itself joint; composition uses its own conditionals | no: composed velocities of the retrained experts, or the student |
| **Training objective** | EDM2 denoising loss on $D_\text{sum} + \delta_\phi$ against the clean joint picture | plain $x_0$ loss on joint clips, condition dropout 0.1 (Eq. 16) | $\mathcal{L}_\text{score} + \lambda \mathcal{L}_\text{CI}$, $\lambda$ 1 (100 on CelebA) (Eq. 11) | $\mathcal{L}_\text{FM} + \lambda \mathcal{L}_\text{peerCI}$ (Eq. 14); $\mathcal{L}_\text{student} + \lambda \mathcal{L}_\text{studentCI}$ (Eq. 17) |
| **Network evaluations** | 4 per denoiser call, correction at both stages of each step: 332.6 per picture for the best version against 66.5 for the joint rival | at least 4 per step; about 30 ms per step, 50 steps on an RTX 4090 | about 5 per training step; 1 plus one per attribute at sampling | about 4 forward and 2 backward per DCFM-A training step |
| **What happens to the interaction** | learned and kept | estimated and kept, scaled by $\lambda$ | removed | removed |
| **Sample-efficiency claim** | the main claim, not yet measured: contact 510, 534 and 572 of 626 at 1,500, 3,000 and 7,274 scenes (automatic); 50 to 1,000 planned | one joint size (775 clips); scarcity is the motivation, never a curve | which combinations are seen, never how many images | no joint data at all; coverage of combinations only |
| **Experiments and baselines** | CLEVR, 626 touching cases; plain sum, training-free methods, joint rival, joint rival with the same repair | BEAT, 50 test clips; DiffSHEG, SemTalk, Semantic Gesticulator, RoboGesture, two of them fine-tuned on the joint clips; $\lambda$ sweep | Colored MNIST, Shapes3D, CelebA, a Stable Diffusion v1.5 fine-tune; LACE (one model per attribute), Composed GLIDE | Colored MNIST over 10 clients, OGBench robot planning over 2, NIH Chest X-ray 14 over 4; federated flow, Decentralized Diffusion Models, Diffusion Federated Dataset |
| **Headline numbers** | Method A counts right 354 (blind), contact 572 (automatic); joint rival 311 and 522 (automatic); best version 442 and 562 (blind); contact against the joint rival with repair 562 to 511, p 0.000002 | SRGR 0.9916 against 0.8018 for the best fine-tuned baseline; FID 27.18 against 62.31; from Fig. 4, SRGR about 0.92 for the product alone and about 0.985 for the joint model alone | Colored MNIST diagonal AND conformity 52.38 percent against 7.40 and 10.85; Shapes3D orthogonal AND 91.10 against 51.56 and 62.07; CelebA AND conformity 8.79, last of three | Colored MNIST non-IID novel FID 9.29 and 9.15 against 17.98 to 38.27 for the three baselines; robot held-out success 53.0 and 54.67 percent against 29.67 |
| **Limitations it states** | compute unmatched; the counts lead depends on the centre head and one training seed; CLEVR at 64 by 64 only | one global caption; two conditions only; needs an RL tracker and lower latency | closed set of labelled attributes; retraining when the set grows; no open-set composition | recorded in the DCFM note: never measures what forcing independence removes; X-ray results only as plot points; cost grows with the number of attributes |

## What is and is not novel in Paper 1

**The plain sum misses a term equal to the joint denoiser minus the sum.**

Collides with CFGComposer, Proposition 1 and Eq. 10, and the same quantity sits inside CoInD's Eq. 9 and
DCFM's Eq. 7. Not novel. Cite CFGComposer for the identity and for its argument that noising creates the
term even when the parts are independent given the clean picture (section IV-C).

**Learning that term from joint data and adding it to frozen, separately trained experts while sampling.**

Collides directly with CFGComposer: frozen audio and text experts, a jointly trained model, the
difference added at every step (Eq. 12). Its related-work paragraph even states the aim as training "a
lightweight residual estimator on a small paired subset" (section II-a), although the network it builds
is a full joint model. Paper 1 cannot claim the idea. It can claim a different estimator and a different
setting, below.

**Experts plus a correction beat a joint model trained on the same joint data.**

Partial collision. CFGComposer's Fig. 4 has $\lambda = 0.7$ beating $\lambda = 1$, which is its joint
model alone, on all four metrics (SRGR 0.9916 against about 0.985). That evidence is one run read off a
plot, with $\lambda$ tuned on the reported metrics, and its experts trained on a corpus that contains the
joint clips' motion. Paper 1's version stays distinct if it is stated with matched joint data, experts
that never saw a joint scene, blind counts with exact tests, seeds, and cost beside each count. On
today's evidence only the contact lead holds (562 against 511 with the same repair); the counts lead
does not (Method A with repair 405 against the joint rival's 407, blind).

**A small correction that reads each expert's output and is trained through the sum.**

No collision with the three. CFGComposer's estimator never sees the experts' predictions, and CoInD and
DCFM do not estimate the term. The project's evidence is the ablation: the same network without the
experts' outputs gets 161 cases all right against 266, and one reading only the sum gets 230 (automatic).
To stand against CFGComposer, the correction has to beat CFGComposer's own construction rebuilt here,
$D_\text{sum} + \lambda (D_\text{rival} - D_\text{sum})$ at its best $\lambda$. That baseline needs no
training, since the joint rival exists; the run is written in the LIT-074 row.

**Splitting the term into sampling gap and interaction, and measuring each.**

Not in the three papers: CFGComposer folds both into its copula score. The split follows from Reduce,
Reuse, Recycle (LIT-002) and projective composition (LIT-003), so the claim is the measurement (a sampling
gap of zero to rounding on the 16 by 16 toy; its size on CLEVR still unknown), and the identity is cited.

**How few joint scenes the correction needs, against a joint model at each size.**

No collision. CFGComposer reports one size (775 clips), CoInD studies which combinations are seen and
never how many images, and DCFM uses no joint data. This is the claim that separates Paper 1 from all
three, and it is not measured yet (HIST-MIN-JOINT, 50 to 1,000 scenes).

**Separately trained experts for two objects that touch.**

No collision with the three, which compose conditions on one motion sequence or attributes of one image.
Composing objects on CLEVR by summing scores is Liu et al. (LIT-001) and Bradley et al. (LIT-003), both
without training.

**Two hospitals, each with a single-disease model.**

Partial collision with DCFM, which splits NIH Chest X-ray 14 over 4 silos and samples disease
combinations. Paper 1 differs by keeping the experts frozen, using a few joint films, and keeping the
finding-on-finding effects that DCFM's penalty removes. The medical framing must cite DCFM.

**The "sample amplifier" motivation.**

Collides with CFGComposer's opening argument (section I): joint data is scarce and strong single-condition
experts exist, so compose them and correct. Cite it; the framing is not new.

## The independence penalty: recommendation

Do not add CoInD's penalty to the correction's loss. In Paper 1's setting it equals
$\lVert\delta\rVert^2/\sigma^2$, which shrinks the correction toward the plain sum, and the plain sum gets
0 of 626 touching cases right on contact. It would fight the interaction directly. CoInD's own Fig. 8
shows the same failure in its setting: with too strong a penalty the model ignores its conditions and
samples the prior.

There is a second reason. CoInD enforces independence at every noise level, and noising makes parts that
share pixels dependent even when they are independent in the clean picture. On CLEVR the floor, the light
and the shadows are shared, so the penalty would push the correction away from the true noised joint
even outside the contact region.

Three narrower uses remain, in this order, because each depends on the one before:

1. **Measure first, with no training.** On held-out joint scenes, compute
   $\mathbb{E}\lVert D_\text{rival} - D_\text{sum}\rVert^2$ binned by noise level and by pixels inside or
   outside a dilated union of the renderer's red and blue masks, and the same split for the trained
   correction's output. This is CoInD's penalty used as a ruler. It says where the target lives, and it
   costs forward passes only.
2. **A masked, low-noise penalty for the smallest joint sets, only if step 1 shows the target is near zero
   outside contact below a stated noise level.** The penalty would act only outside the contact mask and
   only at low noise, as a prior that the correction has nothing to add where the objects do not meet.
   Three risks stay attached to it. Shadows and shared light reach beyond the objects, so a mask can
   suppress real interaction. Counts and layout are decided at high noise and are global, so the penalty
   must stay off there. The masks come from the renderer, which the joint rival never sees, the same
   confound the centre head already carries, so the rival gets the same masks or the confound is
   reported. Test it at 200 and 500 scenes; at 7,274 expect no effect.
3. **Count attributes, only when unequal counts are in scope.** Red count and blue count are the kind of
   attribute CoInD is about. The current joint pack has equal counts in every scene, which is CoInD's
   diagonal support at its extreme, and CoInD's own condition (every seen combination has a neighbour
   differing in one attribute) fails there, so the penalty cannot be posed on it. With unequal scenes
   added (HIST-P1-s, two one-hot counts) and count dropout on the correction, it could be posed as
   $\delta(n_r, n_b) \approx \delta(n_r, \varnothing) + \delta(\varnothing, n_b) - \delta(\varnothing, \varnothing)$.
   That assumes the two counts' effects on the correction add, which merging and hiding at three and
   three break, so it is a low-priority hypothesis to register.

Penalising independence between red and blue themselves is not useful. They are separate frozen
networks, there is no shared conditional model to disentangle, and the only free part is the correction.
