# Separating marginal bias from interaction

At one label pair, marginal bias and interaction are one term. Across a grid of pairs they separate. Six studies
follow, each in a few lines: what it measures, and what it can and cannot settle. The frame is in
[when composition needs a learned term](when-composition-needs-a-learned-term.md); the grid of errors is in
[the composition taxonomy](../the-phd-layout/composition-taxonomy.md).

## Words this uses

**Push.** An expert's guess minus the unconditioned guess, $\epsilon(x \mid a) - \epsilon(x)$: what the label adds.

**Missing term.** $\delta(x; a, b)$, the joint model's guess minus the plain sum, at one noisy picture $x$.

## 1. Grid analysis (the central study)

Fix $x$. Evaluate $\delta$ at every label pair $(a, b)$.

$$\delta(x; a, b) = \underbrace{B_a(x) + B_b(x) - B_\varnothing(x)}_{\text{bias: row + column}} + \underbrace{I(x; a, b)}_{\text{interaction: the rest}}$$

Expert $a$ never sees $b$, so its error $B_a$ depends on $a$ alone. Bias is therefore additive over the grid;
interaction is what is left. A two-way analysis of variance gives both shares per noise level.

Example at one $x$: (4, red) 0.5, (4, blue) 0.7, (7, red) 0.2, (7, blue) 0.4. Rows differ by 0.3 and columns by
0.2 everywhere, so the grid is all bias. Were (7, blue) 0.9, the extra 0.5 would be interaction.

**Limit.** The additive part of a true interaction reads as bias, so the interaction share is a lower bound. An exact
split needs reference experts trained on balanced data (possible on Coloured MNIST, not on SDXL).

**Where.** Coloured MNIST, digit × colour (10 × 10). CLEVR, red count × blue count, apart against touching.

## 2. Linear probe (how dirty is a push)

From the digit push $\epsilon(x \mid 4) - \epsilon(x)$, predict colour with a linear classifier. Clean: chance, 0.10.
Dirty: well above, toward the digit's 5 seen colours. One number per expert per noise level.

## 3. Subspace angles (dirtiness as geometry)

Collect colour pushes and digit pushes over many $x$; take each set's top principal directions; measure the angles
between the two subspaces. Clean: near 90 degrees. Dirty: smaller.

## 4. A disentangled latent (when the sum is exact)

Bradley's condition says the plain sum is exact when each label controls its own coordinates. Train a VAE whose
latent splits digit and colour into separate coordinates; train the experts in that latent; compose there and in
pixels. Prediction: unseen pairs compose better in the split latent. Measures the overlap row of the taxonomy, not
the bias-interaction split.

## 5. Counterfactual pairs (a remedy, not a measurement)

Recolour one digit: $x(4,\text{red}) - x(4,\text{blue})$ is the colour effect with the digit held fixed. Train a
colour dial to reproduce it. Free on Coloured MNIST. The likely training signal for the clean-dials paper.

## 6. Unsupervised decomposition (the hidden concept, unnamed)

Run Du's concept decomposition (COMET, NeurIPS 2021, or Liu, Du and others, ICCV 2023) on SDXL's "a cat" pictures.
If one discovered component is framing or "one subject, centred", the hidden concept appears without our naming
it. Needs the authors' code (a download to approve).

## What stage C gives these studies

Stage C trains CoInD's network twice, identical except the penalty: C0 (off) and C1 (on). CoInD's penalty is the
squared size of all of $\delta$, so C1 shrinks the additive and non-additive parts alike; the question is which
shrinks more. Prediction for C1 against C0: the additive part falls to at most half and falls further than the
non-additive part, the probe falls toward 0.10, and the subspace angles widen. Registered as D53 in the design file,
with studies 1 to 4 (studies 5 and 6 noted only).
