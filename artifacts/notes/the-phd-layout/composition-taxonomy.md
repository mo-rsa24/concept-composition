# Why composing diffusion models fails: a taxonomy

<a href="composition-taxonomy.png"><img src="composition-taxonomy.png" width="600" alt="Five rows, one per error, each with its remedy, others' work and our paper"></a>

Composing separately trained diffusion models (a product of experts, the plain sum of their scores) fails for
separate reasons, each with its own remedy and its own cheap test. The algebra is in
[when composition needs a learned term](../paper-1-investigation/when-composition-needs-a-learned-term.md); the
paper order is in [the four papers](paper-order.md). This page places each paper, ours and others', in one grid.

## The errors, their tests and their remedies

| Error | The test that detects it | Remedy | Others' work | Ours |
|---|---|---|---|---|
| Sampler error | a consistent sampler on the plain sum reaches the joint model | Langevin or HMC correctors, sequential Monte Carlo | Du et al. 2023 (MCMC on composed scores), SuperDiff | none; used as the diagnostic |
| Marginal bias (dirty scores) | each expert asked alone for one label: does it draw the other concept's training partners (D50 stage A, D51) | decompose or clean the scores: each concept's score says nothing about the others | COMET (Du et al., NeurIPS 2021), Liu, Du et al. (ICCV 2023), CoInD | Paper 2, clean dials |
| Interaction | what is left after the sampler and the scores are fixed; closed only by joint examples | learn the missing term from joint examples | CFGComposer, the LoRA correction | Paper 1 |
| Stacking with strengths | dials trained apart, stacked, measured for interference | a correction between dials | Concept Sliders | Paper 4 |
| In the wild | the same tests on real clinical data | the same remedies | | Paper 3 |

Bradley's projective composition says when the plain sum is exact: each condition controls its own features (separate
pixel regions are the clearest case) and agrees with the background elsewhere. Overlapping features break it, and
D52 tests that on SDXL animal pairs.

## Interaction and marginal bias are one term

In the formula both are the part of the missing term that is present even for a clean picture. They are told apart
only by which remedy closes the gap: debiasing with no joint example (marginal bias) or only joint examples
(interaction). D50 stage C is that separating test on Coloured MNIST; D49's inclusive-caption experts are it for
SDXL animals. A taxonomy that cannot run this test cannot place a benchmark in a row.

CoInD's penalty drives the whole gap to zero at seen combinations, so it removes real interaction along with the
bias. That suits attributes that do not affect each other (digit and colour) and harms pairs that do (two animals
sharing a frame). Clean scores plus a kept interaction head is the combination the clean-dials sketch draws.

## The worked example: the cat-dog hybrid

| Row | What it is for cat and dog | Status |
|---|---|---|
| Sampler error | the product holds two animals and the sampler misses them | ruled out as the main cause: noise search and the Langevin corrector on plain PoE were nulls |
| Marginal bias | "a cat" carries "one cat filling the frame"; two such scores multiplied peak on one fused animal | measured by D51 (Friday) |
| Interaction | two bodies, layout, occlusion, relative size | learned by the LoRA correction from joint images |
| Overlap (Bradley) | both scores claim the whole frame | measured by D52 (Friday) |

## What the taxonomy has to do to be a result

How to tell the two middle rows apart is in [separating marginal bias from interaction](../paper-1-investigation/separating-bias-from-interaction.md).

Each benchmark's diagnostic reading is written before its method result, so the taxonomy predicts the remedy rather
than explaining it afterwards. Coloured MNIST, CelebA and CLEVR were run before the frame existed and illustrate it;
D51 is the first case where the prediction comes first.
