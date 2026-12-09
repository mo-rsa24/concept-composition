# The four papers, in order

The order the owner set on 9 December 2026. Each paper removes one kind of error that composing separately
trained diffusion models suffers from, and each later paper builds on the ones before it. The three kinds of
error are defined in [when composition needs a learned term](../paper-1-investigation/when-composition-needs-a-learned-term.md).

| Paper | Subject | What it removes or tests | Builds on |
|---|---|---|---|
| 1 | Learned interaction on CLEVR touching scenes | the interaction the plain sum drops, learned from scarce joint scenes | |
| 2 | Clean dials: one clean single-concept direction per attribute, fitted together, with a leakage probe and a penalised interaction head ([sketch](../paper-1-investigation/clean-dials-sketch.png)) | marginal bias, where an expert carries another concept implicitly; the target is to beat CoInD on unseen pairs | Paper 1's three-error frame |
| 3 | Medical imaging (X-rays) and the classifier ideas | whether Papers 1 and 2 hold on real clinical data | Papers 1 and 2 |
| 4 | Stacked dials (LoRA sliders) on SDXL and CO3 | the interference between dials trained apart, learned with Paper 1's correction | Paper 1's correction and Paper 2's clean dials |

## How older files name the papers

Before 9 December, "Paper 2" meant the stacked-dials paper, now Paper 4. That includes the progress board, the
notes under `artifacts/notes/`, the Paper 2 folder and the session named paper2. Those files keep the old number
until Paper 2 (clean dials) has a first result. New writing names a paper by its subject ("the clean-dials
paper", "the stacked-dials paper") rather than by number.

## What Paper 2 waits on

Stage A of D50 measures whether Coloured MNIST's experts are biased at all (a digit's pictures at least 80
percent in its seen colours). If they are, Coloured MNIST is the clean-dials paper's first test bed. If not,
it starts on CelebA (smiling against gender). Its design is written after that read.
