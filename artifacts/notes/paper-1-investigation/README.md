# Paper 1 investigation: what composition misses, and how little joint data teaches it

The persistent record of the Paper 1 research programme the owner set on 2026-12-03. It reads the
external assessment (the 49-page deep dive in `sources/`) against everything this project has already
measured, checks its mathematics and literature independently, and turns what survives into one
registered programme of experiments. A session resuming this work starts at `STATE.md`, never at the
conversation.

## The scientific objective

Independently pretrained diffusion experts hold reusable knowledge, and a small amount of joint data
may be enough to learn what is missing when they are composed. The programme asks what is missing,
why composition fails, how much of the failure comes from the experts' own errors, from the sampling
gap, from genuine interaction and from global properties such as counts and layout, whether the
interaction can be learned apart from the concepts and generalise to unseen configurations, whether a
few joint examples give a useful joint generator, and whether the findings transfer to medical images.
Higher counts on CLEVR matter less than the mechanism, generalisation and joint-data efficiency.

## The records

| File | What it holds | Owner |
|---|---|---|
| `STATE.md` | what is done, running, failed, outstanding; decisions; next steps | supervisor |
| `01-document-coverage.jsonl`, `01-document-coverage.md` | every claim, idea, equation, experiment and caveat in the PDF, one row each, with its disposition | coverage extractor, then an independent auditor |
| `02-literature-register.jsonl`, `02-literature-register.md` | every paper the PDF cites or the work needs, verified | literature researcher |
| `03-mathematical-investigation.md` | independent re-derivations, conditions, counterexamples, numerical checks | mathematical investigator |
| `04-history-reconciliation.jsonl`, `04-history-reconciliation.md` | every Paper 1 experiment already run, running or queued, with its mechanism and outcome | history reconciler |
| `05-master-experiment-register.jsonl`, `05-master-experiment-register.md` | every registered experiment with its question, controls, predictions and thresholds | supervisor |
| `06-confound-matrix.md` | each confound: removed, controlled, quantified or a stated limitation | supervisor, with the adversarial review |
| `dynamics-and-shortcomings-summary.md` | executive summary of Paper 1's shortcomings by sampling stage and by component, every CT and QI experiment in plain words, literature and textbooks to ground it; written to be discussed outside the repo | supervisor |
| `07-dependency-map.mmd`, `.png` | which experiment waits on which | supervisor |
| `08-progress-map.png` | the visual state of every workstream | supervisor |
| `09-results-evidence.jsonl` | each result with the file that proves it | supervisor |
| `10-conclusions-and-open-questions.md` | what is verified, preliminary, plausible, untested, failed, falsified or inconclusive | supervisor |
| `friday-options.md` | the owner's list of options to push Paper 1's results from 11 December: more successes per try, other samplers, a cheaper method, less joint data, the lost shine, Coloured MNIST; nothing on it is registered | design session |
| `reading-the-residual.md` | what the correction is (the log odds-ratio identity), why norms, MSE, CLIP and MDS could not predict composition failure, what can be measured and drawn instead; from fourteen papers read on 8 December | design session |
| `adversarial-review.md` | independent objections, written before seeing the supervisor's conclusions | adversarial reviewer |

Each agent writes only its own files. The supervisor alone edits `05` to `10`, `STATE.md` and the
project's `artifacts/notes/progress/setup/supervisor.md`.

## Identifiers

- `DOC-###`: an item extracted from the PDF (claim, hypothesis, equation, proposed experiment,
  architecture, control, confound, caveat).
- `LIT-###`: a paper.
- `MATH-###`: a mathematical check.
- `HIST-<id>`: a past or running experiment, using the project's own id (for example `HIST-P1-af`).
- `EXP-<workstream letter>-##`: a registered experiment (A decomposition, B sampling gap,
  C architecture, D pretraining, E counting, F confounds, G minimum joint set, H medical transfer).

## Status colours

Grey: planned. Orange: in progress. Green: completed and verified. Red: failed, blocked or needing
investigation. Implementation finished and scientific success are reported separately: a completed
experiment that falsifies a hypothesis is green on implementation and stated plainly as a
falsification.

## Sources

`sources/paper-1-deep-dive-verbatim.pdf` (49 pages), its text with page markers
(`paper-1-deep-dive-verbatim.txt`) and every page rendered (`pages/page-NN.png`), for equations,
tables and diagrams the text loses.

- [Where the results stand, for an outside reviewer](paper-1-update-for-outside-review.md): the headline, what holds, what did not, the mechanism findings, and what is still running.

- [Eight questions the supervisors may ask](supervisor-questions-2026-12-09.md): LoRA, training, difference, prior work and CFGComposer, significance, data split, X-rays, the loss; with [the data split picture](supervisor-questions-data-split.png).
- [Four methods, one term](four-methods-one-term.png): CoInD, DCFM, CFGComposer and Paper 1 on what each does with the term the plain sum misses, checked against [the CoInD PDF read](coind-read-from-pdf.md) and [the DCFM PDF read](dcfm-read-from-pdf.md).
- [Joint against composed on unseen pairs](joint-vs-composed-unseen.png): CoInD Fig. 4a and Table 7a beside our D44c; asking one model for the pair beats composing its one-label predictions.
- [When composition needs a learned term](when-composition-needs-a-learned-term.md): the missing term split into sampler error, interaction and marginal bias, the corrector diagnostic, and where each benchmark sits.
- [Clean dials sketch](clean-dials-sketch.png): an illustrative architecture, not yet run: one dial per concept fitted together, a leakage probe, and a penalised interaction head.
- [Separating marginal bias from interaction](separating-bias-from-interaction.md): six studies (grid analysis, linear probe, subspace angles, a disentangled VAE latent, counterfactual pairs, unsupervised decomposition), each with what it settles.
- [Identity plus effect: literature check](identity-plus-effect-literature.md): 51 papers in five families; the exact combination (identity-only and effect-only experts, a combiner learned from a few joint examples, held-out pairs) is new; closest are LoRA.rar, CFGComposer and MMDisCo.
