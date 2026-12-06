# Refreshing the Paper 1 supervisor briefing: clear figures first, then slides

The owner presents Paper 1 to their supervisors soon. This folder dates from 2 December and predates the four-try
pick, autoguidance, the layout input and the joint-data question. The job is to bring it up to date so the figures
are clear, simple and easy to follow: show the important things, hide the complex things. Keep the folder's own
uncommitted edits to `README.md` and `likely-questions.md`; build on them, never overwrite them.

## Phase 1: stop and show the owner after each step

1. Read the sources below and list what this folder says that is now out of date.
2. Draw a zoom ladder of the method, one picture per level: the whole system; the three experts and their plain sum;
   the correction network's inputs and outputs with sizes; one denoising step with small worked numbers; the sampler
   around it (four tries, the pick on counts and contact, late weight 0, autoguidance on steps 23 to 31, the layout
   input, the step-14 repair and the step-18 removal).
3. One picture and its number for each question (real run pictures beside the number that backs them, with unit and
   source file):
   - What the paper is about, and the problem (the plain sum's failures on real pictures)
   - Where the literature is limited (rivals and what each can and cannot do)
   - Our solution, simply put
   - Whether we have results (the steps from 520 to 617 counts)
   - How we compare with rivals, and whether the benchmarks are fair (the joint model; what is still missing:
     matched compute, a pretrained rival, the rival given layouts)
   - Where we started, where we went wrong, where we went right (each failure with what it taught)
   - Where we hope to be (the joint-data curve: measured points only, the rest marked as planned)
   - The takeaways, three at most
4. Update `likely-questions.md`: what a supervisor will ask, each with a short sourced answer, including compute cost,
   copying from layouts, the counter's joint data, the 300 validation scenes, CLEVR only, and prior art from
   CFGComposer.

## Phase 2: only after the owner approves the pictures

Turn the approved pairs into slides: one idea per slide, a picture and at most three bullets.

## What to read

- `artifacts/notes/paper-1-investigation/review-experiment-designs.md`: every design since 5 December with its pass
  mark; the 6 December sections check an outside assessment's figures and citations.
- `artifacts/notes/progress/setup/supervisor.md`: every result with its run folder (read only).
- `artifacts/notes/paper-1-investigation/small-data-brief.md`: the current state on one page, with what was tried.
- `artifacts/notes/paper-1-investigation/dynamics-and-shortcomings-summary.md`.
- `artifacts/notes/paper-1-investigation/02b-closest-methods-comparison.md` and `02-literature-register.md`: rivals.
- Everything in this folder, with `make-figures/` for code to reuse.

## Settled facts (source: supervisor.md unless named)

- Blind reads on the 626 evaluation cases (counts right; strict contact; KID times 1,000 on DINOv2 features, lower is
  better; network calls per picture): one try 520, 546, 695, 356; four tries picked at late weight 0: 593, 611, 402,
  1,424; plus autoguidance 601, 620, 240, 1,678; plus the layout input 617, 615, 176, about 1,700, both right 607.
- Blind sheets differ by about 5 to 10: the same rule-layout pictures read 614 and 621 on one sheet and 609 and 616 on
  another; the four-try version read 600 and 621 on the autoguidance sheet. Each ladder figure names its sheet.
- The layout input took layouts from training scenes: in 250 of 626 picked pictures the nearest training scene is
  the layout's donor. Rule-made layouts read 614, 621, copying share 0.042, KID 286. Rule layouts placed where real
  objects sit: 608 and 613 against 609 and 616 on one sheet, KID 246; inconclusive, a trade.
- The joint model trained from scratch on the same 6,546 scenes, best of five: counts 607, contact 507, 333 calls.
- Joint data in the best version: the correction and its layout fine-tune (6,546 scenes), the learned counter, the 300
  validation scenes. The experts and autoguidance's weaker models use single-colour renders only.
- A counter trained only on single-colour renders agrees with true counts 0.953 red and 0.961 blue on 3,273 held-out
  joint renders, 0.913 where objects touch; on the best version's picks it says both counts right on 552 against the
  reviewers' 617. Its test inside the method is still running.
- Earlier scaling read (`/datasets/mmolefe/poe_repair_min/paper1/paper1-p1ba-scaling/read/count-read.json`; older
  method, one try, automatic): both right 159 at 1,500 scenes, 251 at 3,000, 266 at 7,274.
- The owner's headline target: reach 617 and 615 with only 5 to 15 percent of the joint scenes (about 330 to 980).
  The first small-data points (100, 500 and 1,000 scenes) read Monday 7 to Tuesday 8 December; the full curve about
  14 December.
- Run pictures are under `/datasets/mmolefe/poe_repair_min/paper1/<run>/`. Draw with
  `/home-mscluster/mmolefe/miniforge3/envs/co3/bin/python -I` and matplotlib; the cluster has no Mermaid renderer and
  no LaTeX.

## Rules

- A number not in supervisor.md or a named file is a marked gap, never an estimate. A picture never saved is listed
  with the command that would make it; no GPU work is launched.
- Plain language, no dashes between clauses, colons in titles, every number with its unit and meaning, and no
  experiment codes on figures: name each thing by what it does.
- Figures face a reviewer: our method against the others, no process grids, no coloured frames, axes named, at most
  20 pictures per figure. Look at every picture before showing it.
- Never edit supervisor.md, board.json or STATE.md, and never touch cluster jobs.
- Commit by path, fetch and rebase onto origin/exec/classifier-guidance-ladder before pushing, and add no attribution
  lines to commits.

The work is done when every question above has an approved picture and number, and the slides are approved.
