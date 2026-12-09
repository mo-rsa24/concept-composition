# DCFM coverage map: what the paper claims, and which of our figures covers each part

Paper: Morshed and Boddeti, *Compositional Generative Modeling from Decentralized Data* (DCFM), arXiv 2606.10153, ICML 2026. Read from the PDF text and [the DCFM note](../../notes/progress/targets/dcfm-compositional-flow-matching-from-separate-silos.md). Section, equation and figure numbers are the paper's own. A "cropped original" means the paper's figure is placed in our figure with its caption and credit, because redrawing it would add nothing.

## The paper's three claims

| # | Claim (their contributions, section 1) | Where it is shown | Our figure that covers it | State |
|---|---|---|---|---|
| 1 | Independently trained flow models suffer from spurious correlation of independent attributes and from velocity fields that do not fit together, which limits composition across silos (section 4) | Figures 2 and 3 (the toy) | `dcfm-regime-overview.png`, built on a cropped original of Figure 3 | done |
| 2 | The first framework for compositional generalisation from decentralised data: a training objective that enforces cross-expert compatibility and global conditional independence (section 5) | Figure 4, Eqs. 10 to 17 | `dcfm-stage1.png`, `dcfm-a.png`, `dcfm-b.png`, summary `dcfm-training-card.png` | open |
| 3 | The objective works for a mixture of experts and for one student model, on image generation and robot planning (section 6) | Figures 5 to 9, Tables 1 to 4 | `dcfm-results.png`, `dcfm-cost.png` | open |

## The method, part by part

| Part | Paper | Our figure | State |
|---|---|---|---|
| Composition rule at sampling: unconditional velocity plus a weighted difference per attribute | Eq. 5, proof sketch, Eq. 6, Appendix A | `dcfm-sampling.png` | open |
| Flow matching and its loss (true velocity x1 - x0) | Eqs. 3, 9 | `dcfm-stage1.png` | open |
| Conditional-independence penalty: joint velocity equals the sum of single-attribute velocities | Eqs. 7, 10, 11 | `dcfm-stage1.png` | open |
| Stage I, local training with masked labels | section 5.1 | `dcfm-stage1.png` | open |
| DCFM-A, cross-peer penalty with a routing vector and stop-gradient on peers | Eqs. 12 to 14 | `dcfm-a.png` | open |
| DCFM-B, student distilled from frozen teachers on generated samples, with the penalty | Eqs. 15 to 17 | `dcfm-b.png` | open |

## Figures and tables of the paper

| Paper | What it shows | How we cover it | State |
|---|---|---|---|
| Figure 1 | robots in rain, wind and terrain silos; the goal is novel combinations | idea carried by the regime figure; not redrawn | done (idea only) |
| Figure 2 | the toy's two data partitions (IID and non-IID) | redrawn as the 2 by 2 schematic inside `dcfm-regime-overview.png` | done |
| Figure 3 | toy results: three baselines fail to recover the circled mode, DCFM recovers it | cropped original, centre of `dcfm-regime-overview.png` | done |
| Figure 4 | overview of Stage I, DCFM-A and DCFM-B with trainable and frozen marks | redrawn picture-first as three figures, plus the dense summary | open |
| Figure 5 | novel Coloured MNIST digits against baselines | cropped original `dcfm-fig5-novel-digits.png` in `dcfm-results.png` | open |
| Table 1 | Coloured MNIST FID, known and novel, IID and non-IID | one bar per method, printed numbers, in `dcfm-results.png` | open |
| Figure 6 | precision against recall on novel combinations | not redrawn: printed as points only; named in the results figure's note | skipped, points only |
| Figure 7 | two non-IID robot nodes' trajectories | cropped original if useful; otherwise described | open |
| Table 2 | robot planning success on held-out moves | bars with printed numbers in `dcfm-results.png` | open |
| Figure 8 | generated chest X-rays, Effusion + Mass and Atelectasis + Nodule | cropped original `dcfm-fig8-generated-xrays.png` in `dcfm-results.png` | open |
| Figure 9 | X-ray FID against utility | not redrawn: points only, no table; noted in the results figure | skipped, points only |
| Tables 3 and 4 | communication and per-step training cost | `dcfm-cost.png`, one small figure | open |

## Where we differ and the comparison status

Covered by `dcfm-vs-ours.png` (row 21d): attributes of one image against separate objects, interaction pushed to zero against learned, models retrained against experts frozen, and the status of our own runs in their setups (D44 done and lost, D44b, D44c, D45 as in the facts sheet).

## What this map found

- Every claim and every method equation has one named figure; no claim is left without a figure.
- The supervisor session's report (`dcfm-read-from-pdf.md`) read every figure at high resolution and gives approximate values for Figures 6 and 9; we still do not redraw them. Two of the paper's figures (6 and 9) print only plot points, so no number is available to redraw. Our results figure says so instead of inventing values.
- Figure 7's content was not reread for this map; row 21c decides between a crop and a description after viewing it.
