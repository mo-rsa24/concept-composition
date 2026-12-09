# CFGComposer coverage map: what the paper claims, and which of our figures covers each part

Paper: *CFGComposer: Compositional Audio-Text-to-Motion Generation via Copula Score Correction*, arXiv 2611.15101, 9 pages. **The PDF is not on disk.** This map is built from [the project's reading note](../../notes/progress/noise-text-critic/01-reading/cfgcomposer.md), which was read from the full PDF and gives page, equation and table numbers, and from [the closest-methods comparison](../../notes/paper-1-investigation/02b-closest-methods-comparison.md). Every equation, table and figure number below is taken from those two notes, not from the paper itself. The paper's figures other than its Figure 4 and one robot figure are not listed in either note, so they cannot be mapped here.

## The paper's claims

| # | Claim | Where it is shown | Our figure | State |
|---|---|---|---|---|
| 1 | The joint score of two conditions equals the product-of-experts score plus an interaction term, the copula score: s_ac = s_a + s_c - s_u + s_I | Eq. 9, p. 3 | `cfgcomposer-regime.png` | open |
| 2 | Adding scores is exact only if the two conditions are independent given the noisy motion; independence given the clean data does not survive noising | p. 4, section IV-C | `cfgcomposer-regime.png` | open |
| 3 | The interaction can be estimated as the difference between a jointly trained model and the product of experts, and added back with a strength lambda | Eqs. 11 and 12, p. 4 | `cfgcomposer-sampling.png` | open |
| 4 | The method beats fine-tuned baselines on motion quality and semantic accuracy | Tables I and II, pp. 6 to 7; Figure 4, p. 8 | `cfgcomposer-results.png` | open |

## The method, part by part

| Part | Paper (per the note) | Our figure | State |
|---|---|---|---|
| Two frozen experts: audio to motion and text to motion (Transformers, d 512, 8 layers); one joint audio-text model | p. 3 to 5 | `cfgcomposer-regime.png` | open |
| The product-of-experts baseline as implemented: guidance scale g = 5, weights 1 and 1.6, smoothstep at the window edges | Eqs. 14 and 15, p. 4 | `cfgcomposer-sampling.png`, noted as a caveat | open |
| Training the joint model: 775 clips, 195 validation, 50k steps, x0 loss, condition dropout 0.1 | Eq. 16, Algorithm 1, p. 5 | `cfgcomposer-training.png` | open |
| Sampling: three network calls per step, correction at every step, lambda 0.7 | Eq. 12, Algorithm 2, p. 5 | `cfgcomposer-sampling.png` | open |

## Figures and tables of the paper

| Paper | What it shows | How we cover it | State |
|---|---|---|---|
| Table I | beat alignment and a blind human rating of semantic accuracy (17 raters, 50 clips) | bars in `cfgcomposer-results.png` | open |
| Table II | SRGR, FID, G-MSE against the baselines | bars in `cfgcomposer-results.png` | open |
| Figure 4 | metrics across lambda from 0 (product of experts alone) to 1 (joint model alone); read off a plot | a small line picture in `cfgcomposer-sampling.png`, marked "read from a plot" | open |
| A robot figure, p. 8 | a "counting two" gesture | not needed | skipped |
| Other figures | unknown from the notes | listed in `open-questions.md` | unknown |

## The caveat the note raises, which our figure must keep

The baseline product of experts uses guidance weights of about 1.92 and 3.08 inside the gesture window, where the unit-weight product has 1 and 1, and no guidance is applied to the joint model. So the measured gap between the joint model and the product mixes the interaction with a guidance-scale difference, and is not the clean estimate of Eq. 10 (the note marks this as inferred). The note also says lambda was chosen on the same four metrics that are reported, and that most of the gain is already there at lambda 1: about 0.987 against 0.9916 on SRGR (read from Figure 4).

## Where it meets ours

Covered by `cfgcomposer-regime.png` and `cfgcomposer-sampling.png`: learning the missing term from joint data and adding it to frozen experts collides with our idea; distinct to us are the small correction that reads each expert's output, the touching-objects setting and the data-size curve. Our CLEVR rebuild of its rule (tuning chose lambda 1.0, the joint model alone; counts 351 against 382, p 0.028; contact 572 against 522, p 4.9e-7) sits on the sampling figure.

## What this map found

- Every claim and method part has one planned figure.
- Equation and page numbers are second-hand (from the reading note). Row 23a to 23d carries "per the reading note" on the figures until the PDF is read.
- The paper's qualitative figures are not known, so the results figure has numbers only; the missing PDF is recorded in `open-questions.md`.
