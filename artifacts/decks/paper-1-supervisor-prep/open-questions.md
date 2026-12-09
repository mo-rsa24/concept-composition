# Open questions

Facts the deck is missing. Each line says what is missing and what would fill it. The deck leaves these out until they are filled.

- A source for "DCFM is unpublished". Needed before the related-work slide says it.
- A measured CoInD or DCFM number on Coloured MNIST. Needed before any slide compares us to them there.
- X-ray and CelebA (D46) results. Not yet read; the deck marks them pending.
- D30c (second training seed) and D31 (3 and 3 held out), due Friday 2026-12-11. The deck marks them pending.
- The exact ICLR review points for slide 2 (reviewer PrzE rated 1; asks for baselines, pair lists, a third concept). The story uses the reply plan's wording; the owner confirms before the meeting.
- DCFM and CoInD printed numbers (from supervisor.md, 7 December 23:55): DCFM novel-combination FID 11.41 (IID) and 9.29 (non-IID), CoInD both-right 52.38 percent on its harder 19-of-100 split. Their settings differ from ours in more than one way, so the deck may mention them only as printed, never in a bar chart beside ours. Our D44 FID on unseen combinations is 7.52 (plain sum 16.27, joint model 2.84).
- CFGComposer: no source in the repo, so it is not on the related-work picture. A paper link or notes would add it.

- **Answered: the recipes and the test behind the D30 gaps.** +19 at 800 scenes is 603 against 584 (p 0.006): our 500 scenes without augmentation against the joint model's plain recipe. +18 at 1,300 scenes is 605 against 587 (p 0.011): our 1,000 with augmentation against its augmented recipe. Both are the pairings where the joint model had its weaker recipe, and both survive a Holm correction over the four pairs. The best-against-best gaps are +6 at 800 (603 against 597, p 0.21) and +14 at 1,300 (605 against 591, p 0.035). Every p is an exact one-sided McNemar test on paired requests (`paper1_d30_tries.py` line 81; the best-against-best values reproduce as exact one-sided binomial tests on 23 against 17 and 33 against 19 discordant pairs, commit 3fb0cacb). Source: `supervisor.md`, 7 December 14:00 and 15:37.

- **CFGComposer's PDF (arXiv 2611.15101) is not on disk.** Its equation, page and table numbers in the deck come from the project's reading note, not from the paper. Its figures other than Figure 4 and one robot figure are unknown, so no qualitative picture of its results can be shown. Needs the PDF in `artifacts/notes/progress/targets/pdfs/`.

- **Where our correction is trained in a silo version of Coloured MNIST (DCFM's setup).** Options: pooled (D44's way, breaks their no-sharing rule), one per client with peers frozen, or on samples the frozen networks generate. The owner proposed running our method in DCFM's silo setup; this is the design choice it needs. Not run; belongs to the design session.
- **How DCFM turns a label into numbers for its network (embedding or one-hot).** The text read does not say; the figure marks the learned-table version as typical practice. Needs their code or appendix, if any.

- **Shapes3D (D47) and X-ray (D45) comparisons.** Still waiting on the owner's yes (a download, and the X-ray approval). The three outside reads that landed on 9 December all went against the correction.

- **Arm B of the proposed silo experiment is a reimplementation of DCFM's objective from its equations (Eqs. 8 to 14), because DCFM has no public code.** Fidelity to their results cannot be checked except against their printed FID.
- **Our networks use EDM2's denoising loss, DCFM uses flow matching.** All arms would share ours; whether the difference changes the comparison is unknown.

- **Missing-fact summary for the eight questions.** the ICLR scores; DCFM's publication status and how its network takes a label; CFGComposer's PDF; Shapes3D and X-ray runs awaiting the owner. Each is listed above with its source. The D30 recipes and the paired test are answered above.

- **Design session's ruling on the DCFM silo proposal (9 December): parked as J5 in `artifacts/notes/paper-1-investigation/friday-options.md`, behind J2.** On Coloured MNIST the plain sum with 20 Langevin steps reaches 0.988 on seen pairs and 0.637 on unseen, while the correction is 0.783 seen and 0.473 unseen (`d48-read.json`, checked here). Where the correction trains (options A, B, C) only matters if J2 or J3 show it helping. A single label-masked network gives the digit, colour and unconditioned guesses as three conditionals of one model, the setting where the plain sum's theory is cleanest (`reading-the-residual.md`; not read here).

- **Running our method on DCFM's 2D toy with their three baselines reimplemented (owner's question, 9 December).** Cheap, but our prediction is that the correction cannot fill the missing mode, because it learns only from the seen cells. Whether that boundary demonstration is worth a run is for the design session, next to J5. Their baselines' details come from their section 4; no code.

- **DCFM publication status: answered.** Its first page carries the 2026 International Conference on Machine Learning proceedings line (PMLR 306), so the deck says ICML 2026 per its own first page. The earlier open point about a source for "unpublished" is closed.
- **DCFM and CoInD claims checked against the supervisor session's two reports (9 December).** The deck's DCFM and CoInD figures, slides and script were corrected where they contradicted the reports; what the DCFM paper does not state (its sampler, guidance weights, MNIST and robot architectures, lambda, mask weights, training length, and how its variants sample through Eq. 5) is marked "not stated".
