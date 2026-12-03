# State of the Paper 1 investigation

Read this first when resuming. Each line says where the evidence is.

## Done

- Charter and records layout written (`README.md`).
- The 49-page deep dive copied into `sources/`, its text extracted with page markers and every page
  rendered as an image.

## Running (agents, started 2026-12-03)

- Coverage extraction of all 49 pages into `01-document-coverage.*` (a second, independent audit
  follows when it lands).
- Reconciliation of every past and running Paper 1 experiment into `04-history-reconciliation.*`,
  from `artifacts/notes/progress/setup/supervisor.md` and the run folders.
- Independent mathematical investigation into `03-mathematical-investigation.md`.
- Literature verification into `02-literature-register.*`.
- Adversarial review into `adversarial-review.md`, written without the supervisor's conclusions.

## Experiments already running before this programme (recorded on supervisor.md)

Bigger experts (P1-bb), the combined recipe and its data curve (P1-bc, P1-bd), slots with the centre
head (P1-az), count-right experts and the decomposition read (P1-bh), the copy-of-expert correction
(P1-bi), count adapters inside the best version (P1-be) and retrained (P1-bf), Feynman-Kac weighting,
the classifier weight and the empty-model check (P1-bj, P1-bk, P1-bl). Their bars were written before
any result. They are reconciled into the master register as `HIST` rows; none is stopped by this
programme without a recorded reason.

## Outstanding

- Master experiment register, confound matrix, dependency map, progress map, results register,
  conclusions: built by the supervisor once the five records above land.

## Decisions

- 2026-12-03: the programme starts with extraction, reconciliation and independent checks, not with
  the PDF's final recommendations, per the owner's instruction.
- 2026-12-03: the owner asked the prep session ("🎓 PhD: Supervisor prep, Paper 1") for a second,
  external adversarial review of the programme, written to
  `artifacts/decks/paper-1-supervisor-prep/review/`. No new substantial run from this programme
  launches until that review has been reconciled; CPU toys and sampling-only checks may run. The
  prep session is told the paths of `05` and the roadmap as soon as they are committed.

## Next steps

1. When the five agents report: launch the independent coverage audit; reconcile into `05` to `10`.
2. Start the highest-value experiments that need no new approval (CPU toys, sampling-only runs on the
   batch partition); prepare and list for the owner anything that needs new GPU-days or money.
