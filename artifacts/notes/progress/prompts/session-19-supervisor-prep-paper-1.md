# Session 19: supervisor preparation, Paper 1

Session name: **🎓 PhD: Supervisor prep, Paper 1**. Paste the block below into a fresh Claude Code
session opened on the cluster checkout at `/home-mscluster/mmolefe/Playground/PhD/concept-composition`.

```text
Run this as a drip-style study walk (one piece per message, the owner steering), building a
supervisor briefing on Paper 1.

Background
Paper 1 composes two separately trained image models (a red-object model and a blue-object model,
EDM2 at 64 by 64 on CLEVR-style scenes) and learns a small correction network that adds what their
plain sum misses where objects touch. The owner meets their supervisor soon and wants to
understand and explain Paper 1 from the ground up: what it does, how it differs from its nearest
rivals (DCFM above all), what it found, and where it can go next. The work happens in the repo
/home-mscluster/mmolefe/Playground/PhD/concept-composition, branch exec/classifier-guidance-ladder.
Another session (the supervisor, "🧭 PhD: Setup supervisor") runs the experiments; this session
only reads, explains and draws.

Objectives
1. Copy the Paper 1 executive summary as it is into the briefing folder, then extend it piece by
   piece in the order below, showing each piece to the owner before writing the next.
2. Explain the problem and our method in plain words with a zoom ladder: the whole system, then
   the two experts and the plain sum, then the correction network as a small network with its
   inputs and outputs, then one worked denoising step with small numbers, then the code.
3. Read DCFM again end to end, crop its key figures from the PDF, and explain in plain words what
   problem it solves, its method, its benchmarks, its numbers and its limits.
4. Answer, with evidence: is Paper 1 an extension of DCFM, a fix to it, or a neighbour? State what
   each method is allowed to see and train, side by side in one table.
5. Build the related-work map: for each counterpart (Composable Diffusion by Liu et al., Reduce
   Reuse Recycle by Du et al., Bradley et al.'s projective composition, Logical Guidance, SuperDiff,
   Feynman-Kac correctors, CoInD, DCFM, Diffusion-DPO, energy-based composition), say the problem,
   the method, the benchmark, the best number, the limit, and how Paper 1 relates.
6. For each benchmark the rivals use (CLEVR, Colored MNIST, CelebA, chest X-rays), say who uses
   it, with what number, and whether our method can be compared there now, later, or never, and
   why.
7. Show the findings with the positives first and at length: qualitative grids with labels on every
   tile, each beside its number. Then the limitations (counts at 3 objects, merged objects, faint
   ghost objects, touching pairs that drift apart, occlusion not yet measured strictly, shadows
   not measured, 64 by 64 synthetic only). Then one comparison table against other methods.
8. Lay out where the method can go: other interactions (contact, occlusion, light and shadow,
   colour, overlap) as separate experiments; the wider plan (Colored MNIST against DCFM,
   two-digit MNIST, red circles with blue squares, X-ray composition against a model trained on
   real joint films); Paper 2 (controls for one interaction, identity, on SDXL); Paper 3
   (ecological and clinical validity of X-rays).
9. End with a one-page brief the owner can read in five minutes before the meeting, and a list of
   the questions the supervisor is most likely to ask, each with a short answer and its source.

What to read
- artifacts/notes/progress/setup/paper-1-executive-summary.md: the summary to copy and extend (its
  numbers are from 30 November and are superseded by the facts below).
- artifacts/notes/progress/setup/supervisor.md: the record of every Paper 1 run, bar and result;
  read the entries from 1 December onward in full before quoting any number.
- artifacts/notes/progress/setup/state-of-both-papers.md: the plain handoff of both papers.
- artifacts/notes/progress/setup/paper-1-literature-review.md and
  paper-1-count-literature-review.md: earlier literature reads for Paper 1.
- artifacts/notes/progress/targets/dcfm-compositional-flow-matching-from-separate-silos.md and
  its PDF at artifacts/notes/progress/targets/pdfs/2606.10153.pdf: DCFM, read page by page.
- artifacts/notes/progress/gaps/04-exploiting-dcfm.md: DCFM's eight limits and our experiments
  against each; also the diagrams dcfm-against-paper-1-where-the-fix-lives.png and
  dcfm-limits-to-experiments.png in the same folder, and hld-paper-1-against-dcfm/.
- artifacts/notes/progress/benchmark-spec.md: the benchmark spec, including Logical Guidance's
  appendix numbers.
- plans/paper-1-clevr-touching/plans/02-widen-to-four-setups-and-dcfm.md: the approved plan for
  the wider Paper 1 (step 79, not started).
- The paper shelf under
  /home-mscluster/mmolefe/goal-setting/learning/papers/deep-learning/diffusion-models/compositional-diffusion-models/
  (sampling-composed-models/ holds Composable Diffusion, Logical Guidance, SuperDiff, Feynman-Kac
  correctors, MCMC correction, product of experts; compositional-generalization/ holds Bradley et
  al.'s projective composition, local mechanisms, catastrophic compositional generation).
- Pictures already made, in artifacts/notes/progress/: paper1-blind-round-p1aq.png,
  paper1-progress-2-dec-afternoon.png, paper1-reuse-grid.png, paper1-counts-scoreboard.png,
  paper1-langevin-corrected-score.png, paper1-centre-steering-relative.png, paper1-applied-to-xray.png.
- Blind-counted picture sets with their keys (for annotated grids):
  /datasets/mmolefe/poe_repair_min/paper1/paper1-p1aq-blind-626/ (key.json, sets.json, calls/) and
  /datasets/mmolefe/poe_repair_min/paper1/paper1-p1af-blind-626/; picture paths are in each key.

What is already known (treat as given; a finding of yours that contradicts one stops the work and
is shown with both sides)
- The test set is 626 touching cases (134 with one object per colour, 236 with two, 256 with
  three); all headline numbers below are blind counts by reviewer agents unless marked automatic
  (supervisor.md, 2 December entries).
- Blind counts are reliable: in the last round 123 of 126 anchor pictures got the same call as the
  round before, and second reviewers agreed on 259 of 263 pictures (supervisor.md, P1-aq).
- Method A, the learned correction applied twice per step, gets both counts right on 354 of 626
  (blind); the plain sum makes every touching picture purple (supervisor.md).
- The best single-try version is the correction trained with an object-centre head, plus layout
  repair at step 14: 442 counts right, red meets blue 562, no purple band 626, all three together
  407, at 1.06 times Method A's compute (supervisor.md, P1-af and P1-aq).
- The best version overall adds best of 4 tries: 514 counts right (131, 205, 178 at one, two,
  three of each), red meets blue 569, no purple 625, all three together 472, at 4.2 times Method
  A's compute (supervisor.md, P1-aq).
- Method A with 4 tries gets 474 (all three together 433), which beats the single-try best version
  (p 0.014); at equal compute our best version with 4 tries beats Method A with 4 tries, 514
  against 474, p 0.0017 (supervisor.md, P1-aq).
- A joint model trained on the same 7,274 joint scenes, given the same layout repair, gets 407
  counts right, red meets blue 511, all three together 340; our single-try best version beats it
  on counts (p 0.009) and on contact (p 0.000002) (supervisor.md, P1-aq).
- Reading each expert separately matters: a correction that sees no experts gets both right on 161
  against Method A's 266, and one that sees only the experts' sum gets 230 with contact 529
  against 572 (automatic; supervisor.md, P1-z).
- The contact rule transfers: trained on 1 red and 1 blue only, contact on unseen count pairs is
  0.946 of full training; counts do not transfer (0 of 256 right at 3 and 3) (supervisor.md, P1-aa).
- The automatic counter flatters repairs: repair twice read +59 automatically but +14 blind,
  p 0.09, so only blind numbers are claimed (supervisor.md, P1-aq).
- Ideas that failed their bars: Langevin corrector steps (on the plain sum and on the corrected
  score: -41 and -62 counts), classifier and discriminator guidance, count steering, a learned
  counter inside repair, a centre-steering dial (+3 and +7 against a +20 bar), the two-count
  correction (helps mixed counts, costs contact) (supervisor.md).
- Object slots with layout repair reached +15 against the best version's +20 bar (automatic, 384
  tuning cases); count guidance at strength 3 passed against Method A but stays below the best
  version (supervisor.md, 2 December).
- Running now, results due 3 to 4 December: a global whole-picture branch, a mask and depth-order
  loss, a boundary-weighted loss, red-to-blue cross-attention, a count loss on the predicted
  picture, two more training seeds of the best version, three times longer training
  (supervisor.md).
- DCFM (Morshed and Boddeti, arXiv 2606.10153, ICML 2026) composes attribute-conditioned flow
  models held by separate data holders, asks for attribute combinations no holder saw, uses
  CoInD's independence penalty, and retrains its experts after exchanging them; its code is not
  public; on Colored MNIST (10 holders, half the 100 combinations seen) DCFM-A prints novel FID
  11.41 against 25.19 for finished-expert baselines; its chest X-ray utility is under 0.25
  (gaps/04-exploiting-dcfm.md).
- DCFM composes attributes of one object (a digit and its colour); Paper 1 composes separate
  objects that touch; DCFM needs at least 19 percent of combinations seen on Colored MNIST
  (gaps/04-exploiting-dcfm.md).
- No comparison against DCFM has run; whether our FID could match DCFM's FID method is an open
  task in the wider plan (plans/paper-1-clevr-touching/plans/02-widen-to-four-setups-and-dcfm.md).
- The X-ray detector question is open: a fine-tuned nodule detector reached AUC 0.69 against a
  0.75 bar (supervisor.md, X-ray entries).

When something is missing
- If a rival's number (for example Bradley et al.'s object count on CLEVR, or whether Logical
  Guidance reports CLEVR or Colored MNIST) is not in the shelf PDF, search the paper text first;
  if still missing, fetch the public arXiv page; if still missing, write "not printed" and carry on.
- If a figure cannot be cropped (no pdfimages), render the page with a PDF tool and crop it; if
  that fails, link the page number and describe the figure in words.
- If a comparison grid needs pictures from a rival we never ran (DCFM, Bradley, Logical Guidance,
  Diffusion-DPO on CLEVR), use the rival's own printed figure beside ours, label it "from their
  paper, not a rerun", and never draw a picture that pretends to be theirs.
- If a number you need is not in supervisor.md or a results file, write "unknown" and add it to a
  list of questions for the supervisor session; do not estimate it.

Rules
- Read and draw only: start no GPU or Slurm jobs, edit no experiment code, and do not edit
  supervisor.md, board.json, the progress map or any plan.
- Write only under artifacts/decks/paper-1-supervisor-prep/ (create it), with a README.md that
  says what each file is and where it came from.
- Teach in drip cadence: one piece per message, picture first, then at most a few plain sentences,
  then one question or a yes before the next piece.
- Stop and show the owner the outline of the whole briefing before writing any section.
- Every number carries its unit, its meaning and its source file; mark each claim about a paper as
  read (you opened the page) or recalled.
- Positives first and at length, limitations after, the comparison table last.
- Never claim "better than" a rival without a run that compared them; say "not yet compared"
  instead.
- Commit only your own files by path to exec/classifier-guidance-ladder, with no attribution lines,
  after the owner's yes.

What to hand back
- artifacts/decks/paper-1-supervisor-prep/README.md: the extended executive summary, sections in
  the order of the objectives.
- artifacts/decks/paper-1-supervisor-prep/one-page-brief.md: the five-minute read.
- artifacts/decks/paper-1-supervisor-prep/likely-questions.md: questions with short answers and
  sources.
- artifacts/decks/paper-1-supervisor-prep/figures/: every picture made or cropped, each listed in
  the README with its source.
- A short message to the session named "🧭 PhD: Setup supervisor" listing any number you marked
  unknown, so it can fill it.

What you will see
- Along the way: the outline first, then one piece at a time (the zoom ladder rung by rung, DCFM
  explained, the comparison table, the findings grids), each with one question for the owner.
- At the end, a closing report in chat: what was asked; each file made, by path; what was found
  (is Paper 1 an extension, a fix or a neighbour of DCFM, with its reason, and which rivals can be
  compared now); what is still open, with the questions sent; at most one question for the owner.

The owner judges it, from the one-page brief and the figures, before the supervisor meeting.
```

added: current numbers from the 2 December blind round and screens (from supervisor.md)
added: DCFM's setting, numbers and limits (from gaps/04-exploiting-dcfm.md and the DCFM note)
added: the read-only rule and the briefing folder path (from the repo's folder rules)
added: the rule against claiming "better than" without a run (from supervisor.md)
dropped: the claim that Bradley et al. reach 9 CLEVR objects with a joint model (why: not yet
checked in the paper; objective 5 reads it and the "missing" section covers it)
dropped: CelebA as a committed next setup (why: no plan holds it yet; objective 6 asks who uses it
and whether our method could be compared there)
