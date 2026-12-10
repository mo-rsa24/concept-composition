# State of the Paper 1 investigation

Read this first when resuming. Each line says where the evidence is.

## Done

- Charter and records layout written (`README.md`).
- The 49-page deep dive copied into `sources/`, its text extracted with page markers and every page
  rendered as an image.

- Coverage register: 469 items from all 49 pages, every page image checked (`01-document-coverage.*`,
  commit e58b5739). Provisional dispositions: 370 accept, 67 merge, 17 investigate further, 12 defer,
  3 modify; 271 new to the project, 144 partly done, 53 done.
- History register: 133 experiments by mechanism (`04-history-reconciliation.*`, commit ad2dda07);
  it found three unrecorded fails (P1-l, P1-az, P1-be) and a bar moved after its result (P1-m, P1-n,
  now exploratory); recorded on supervisor.md.
- Adversarial review (`adversarial-review.md`, commit a9404954): the contact lead survives; the counts
  lead does not (centre head, seed 0, compute); the joint model's compute is about 0.2 times Method A,
  not about 1 (corrected on supervisor.md and in the executive summary).
- Literature register: 91 papers verified (`02-literature-register.*`, commit f18509dc); CFGComposer
  (2611.15101) is prior art for learning the omitted cross-term; the PDF misdescribes 9 of 37 papers in part.
- Coverage audit (`01-coverage-audit.md`, commit a5e57f61): all 49 pages, nothing missing; 5 caveats
  to add as rows, 2 row distortions, about 25 history statuses out of date; sample error 1.6% (page),
  0% (text, equations, numbers). Verdict: go ahead after the corrections. Note: its H2 (the P1-bg
  toy at v = 2s as a ready nonzero-gap control) is doubtful, since that gap measures a dimmed product,
  not sampling; the maths agent's dedicated toys are the control.
- Mathematical investigation (`03-mathematical-investigation.md`, commit 01d0e963): 20 MATH items; the
  CLEVR product is near-singular (P1-bj collapses to one particle: best of 8, not a product sample);
  the FK pick is biased (fix sent); exact product sampling can only merge objects, so over-generation
  comes from the sampling gap, the correction or repair.
- P1-bh: the experts are not the count bottleneck (learned counter: alone 569 of 626, composed 394).

- Master register drafted (`05-master-experiment-register.DRAFT.*`, 64 experiments; `06-confound-matrix.DRAFT.md`, 48 confounds; `07-dependency-map.DRAFT.mmd`; commit 85829943, before any of its results). Spot-checked by the supervisor; sent to the prep session for its outside review.
- Progress map: `08-progress-map.png`.
- Master register version 1 (`05-master-experiment-register.*`, 68 rows), `06-confound-matrix.md`, `07-dependency-map.mmd`: the drafts approved with EXP-E-10, E-11, D-07 (method improvements, running) and D-08 (bigger experts on the improved recipe, deferred) added. The DRAFT files stay as the pre-registration record.

## Resume here after an outage

The records are in git and the run outputs stay on `/datasets`, so an outage of the cluster costs only the jobs that
were running or queued. To pick up again:

1. **See what survived.** `squeue -u mmolefe` for what is still queued, then
   `sacct -u mmolefe -S <day before the outage> -X -o JobID,JobName%45,State,End` for what ended. A job the outage
   killed shows NODE_FAIL, FAILED or CANCELLED; a queued chain whose first job died shows DependencyNeverSatisfied.
2. **Find the run below.** Each row names its launch log, which lists every job id with what it waits on, its pinned
   worktree, and the command that continues it. The launchers refuse to overwrite a finished folder, so rerunning a
   stage cannot destroy a result.
3. **Check outputs from a batch node,** never from the login host, whose view of `/datasets` lags:
   `sbatch -W --partition=batch --wrap "ls -la <folder>"`.
4. **Blind rounds:** call files already written in a sheet's `calls/` survive; relaunch reviewers only for lists that
   have no `calls-list-NN.csv` yet, then run the reader.
5. **Excluded nodes** for every new job: mscluster135, 171, 121, 141, 129, 123, 128, 137, 139, 142.

## Paused until Friday

The owner paused Paper 1's sessions until Friday 00:00 UTC to manage usage. Everything below runs unattended. On Friday: launch the blind rounds for D30c (sheet `paper1-d30c-blind-626`, 39 lists) and D31 (sheet `paper1-d31-blind-256`, built by a supervisor chain after job 101092), read D44b, D44c, D46 and D48 from their read folders against their bars, take up D49 (inclusive-caption LoRA experts), and work through the owner's options list in [the Friday options](friday-options.md), each given its design section before any picture. Friday order (design session, 9 December): D31's read; J1 (the plain sum with D48's corrector settings on the 626 touching cases, CLEVR's diagnostic reading, written before any new method result); D44d (why the correction falls below the plain sum on Coloured MNIST seen pairs, sampling only, about 2 GPU-hours); then D31k and D44k's first stage; D51 (SDXL asked for "a cat" or "a dog" alone, 100 each: is there a hidden one-animal, frame-filling prior; about 1.2 GPU-hours) and D52 (overlap of the cat and dog pushes against each cached pair's outcome, CPU, Bradley's condition; predicted null), both written at bdd54763 with the owner's yes; D53 (separating marginal bias from interaction: grid analysis, probe and subspace angles on stage C's two networks and CLEVR apart against touching, under 1 GPU-hour; plus a disentangled-VAE study, about 2 to 3 GPU-hours), written at 75ec9423, after stage C; D44s (scarce joint data on Coloured MNIST, about 56 GPU-hours, needs the EMNIST download and the owner's yes) after D44d reads. The frame is in [when composition needs a learned term](when-composition-needs-a-learned-term.md). The owner chose D31k (3 red with 3 blue at k scenes; target counts right 241 and contact 251 of 256) first on Friday, with D44k's first stage (k = 10, 100, 1,000) beside it; both need the owner's yes typed in the supervisor session, after D31's own read. Group J of the Friday options comes from the 9 December reads: J4 (D31's prediction written before its sheet is read) goes before D31's reviewers; J1 (plain sum plus a Langevin corrector on the CLEVR touching cases, the control a reviewer will ask for after D48) and J2 (larger step and more corrector steps on the Coloured MNIST plain sum) are designs, not yet registered. D8 is judged first: its arm 6 (a corrector in place of the second application) read KID x1000 401 against 647, with brightness matching real renders, at a cost in contact of 346 to 313 of 384 (design session's reading of `paper1-d8-samplers`), so it is the main lead on the lost shine.

## Running now (6 December 2026, about 15:00 UTC)

Launch logs are in `/datasets/mmolefe/poe_repair_min/paper1/launch/`, job logs in `.../paper1/logs/`, worktrees under
`/home-mscluster/mmolefe/Playground/PhD/.worktrees/`.

| Run (board step) | Where it is | To continue it | What its result decides |
|---|---|---|---|
| **D30c**, a second training seed of each side's better recipe at 500 and 1,000 scenes (QI62) | restarted after the 8 December node failure: trainings 102065, 102399 to 102405, sampling 102420 to 102423, reads 102424, sheet 102425 (worst case about 12:30 UTC 9 December); log `d30c.submitted.txt` | a resubmitted training part: rerun `launch_d30c.sh sample-all` with the new ids (`L1=`, `L2=`, `L3=`, `J500=`), from worktree `p1d30c-c241148d`; then reviewers and `paper1_d30c_tries.py read --run paper1-d30c-blind-626` | whether the correction's count lead at small data exceeds the spread between training seeds |
| **D31**, 3 red with 3 blue held out of joint training (QI47) | correction finished; its layout fine-tune restarted after the 8 December node failure (102426, 102427), and D31's sampling chained behind it as batch job 102437, joint model 101093 to 101096 (about 14:30 7 December), counter 101097; log `d31.submitted.txt`, worktree `p1d31-9c8b827f` | after all trainings: a worktree pinned at 42becdd0 or later, then `bash launch_d31_tries.sh sample`, `pick`, `quality`, `sheet`, reviewers, `paper1_d31_tries.py read --run paper1-d31-blind-256`; stopped parts resume | whether composition beats a joint model on a pair no joint scene showed |
| **D46**, CelebA with smiling men held out, against CoInD (QI58) | restarted after the 8 December node failure: joint model 102384, 102385, correction 102386, 102387, samples 102388, 102389, read 102390 (late 8 December); log `d46.submitted.txt`, worktree `d46-9aa24fbc` | a failed check: cancel 101916 to 101930, move the empty run folders aside, fix, then `bash launch_d46.sh train <new checks id>` from a new pinned worktree; stopped parts resume | whether the correction composes a pair the training faces never showed, against a joint model and CoInD's printed numbers |
| **D8**, fresh noise late and a corrector in place of the second application (QI25) | noise arms 100293 and quality 100294 finished 5 December 08:19 UTC; **not yet read or judged** | read `paper1-d8-samplers` against D8's bar in the design file | whether a sampler change replaces the late second application |
| **D20** stage 2, the single-colour counter inside the best version (QI38) | waits for D14's 500-scene set | D20's stage 2 in the design file | whether the counter needs any joint data |
| P1-bd ablation chains | jobs 99112 to 99118 queued since 3 December behind dependencies, held so that method trainings run first | leave queued, or cancel with a recorded reason | ablations of the combined recipe |
| RS7, Paper 2's species judge | owned by the Paper 2 session (`artifacts/notes/progress/setup/paper-2-record.md`) | that session | Paper 2 |

## Waiting on the owner

- **Hand calls for D26** (about 40 minutes): `/datasets/mmolefe/poe_repair_min/paper1/paper1-d26-anchors/owner/INSTRUCTIONS.md`,
  and the older 100-picture sheet at `.../paper1-exp-f08-evaluator/owner/`. Without them no comparison between methods
  can pass D26's reviewer-accuracy rule.
- **A direct yes in the supervisor session** for D16, its frozen-encoder experiment, D17, D18 and D22 once D14's
  500-scene sets read; they train on joint subsets.
- **ChatGPT's 90-page response** to the dynamics summary is not in the repo; only the design session's verdict on each
  of its 44 proposals is (`review-experiment-designs.md`). Saving the response into `sources/` keeps it.

## Started only by a trigger

- D27 (a counter trained on overlaid single-colour renders) if D20's stage 2 fails; D28 (a joint rival pretrained on
  every single-colour render) if the simpler rival loses; D29 (the best version at 330 scenes) if D14's 500-scene set
  meets its target.
- EXP-G-05, the full minimum-joint-set study (about 230 GPU-hours), held until the prep review's steps 1 to 7 are done.
- The joint-data curve's stages B to D, each registered after D14 and D16 read.

## Where each kind of thing lives

- Verdicts in time order: `artifacts/notes/progress/setup/supervisor.md`, newest just above `## Final review`; the
  short list is **Decisions** below.
- Designs, bars and predictions: `review-experiment-designs.md` beside this file.
- The step board: `artifacts/notes/progress/board.json`; `python3 scripts/progress_board.py line` prints the status.
- Run outputs: `/datasets/mmolefe/poe_repair_min/paper1/paper1-<run>/`.
- The paper recipe's every checkpoint and setting, by SHA-256: `2-classifier-guidance/scripts/paper1/paper1-sealed-recipe.json`.
- Sealed seeds 90,000 to 91,999: D23 and the paper's final read only.

## Decisions
- 2026-12-07: D44 against: on Coloured MNIST's 50 unseen combinations the joint model gets 0.987 both right, the correction 0.596, the plain sum 0.380; the correction's FID 7.52 and 59.6 percent sit beside DCFM's printed 11.41 and CoInD's 52.38 (different setups). D44b's guides are taken from D44's stored training state.

- 2026-12-07: D20 stage 2 inconclusive, a trade: the single-colour counter keeps counts at 800 scenes (604 vs 602) but costs 10 contacts (613 vs 623).

- 2026-12-07: D30 blind: against a joint model on the same scenes with equal layouts and pick, the correction supports the low-data claim at 800 joint scenes (counts 603 vs 584, p 0.006) and at 1,300 with augmentation (605 vs 587, p 0.011); the other two cells inconclusive; contact level everywhere; the rival's KID lower (182 to 429 vs 447 to 599) at a third of the calls; neither copies. Caveat: both wins pair the rival's weaker recipe; best recipe against best recipe reads +6 (p 0.21) at 800 and +14 (p 0.035) at 1,300; the rival's seed spread is unmeasured (D30c registered).

- 2026-12-07: owner's decision: Paper 1 reports its matte, low-specularity pictures as a limit and future work; Paper 2 extends Paper 1 with a trained appearance dial (adapter or LoRA) for fidelity, shininess and specularity, turned at sampling with no retraining.

- 2026-12-07: D14 blind: 1,000 joint scenes with augmentation meets the target (counts 609, contact 618); 1,000 and 500 without are near (603/619, 602/623); 500 with augmentation short (590/618); full-data reference 613/620. Contact holds at every size; counts carry the loss. D30 decides the rival comparison. With the 300 validation scenes counted, the cells used 1,300 (19.9 percent) and 800 (12.2 percent) joint scenes; copying on D5b's measure at most 0.0016.

- 2026-12-07: D5b: D5's 100-scene result does not hold: the joint model trained longer reaches M 0.960 (100 scenes) and 0.850 (500) against 0.244 and 0.155, while copying its training scenes (375 and 333 of 384 nearer a training scene than any validation scene); the corrections copy almost nothing. The data claim must carry the copying gate.

- 2026-12-07: D5 supports at 100 joint scenes (M 0.244 vs 0.027, p 1e-30) and is level at 500 (0.155 vs 0.166); correction's contact leads at 500 (561 vs 443) while counts are level; automatic reads, no layout on either side. The 100-scene joint model was kept at its first snapshot (64 kimg) by the keep rule, so it is barely trained; D5b would score every snapshot.

- 2026-12-07: D40 inconclusive with no direction: its ridge probe almost never names the middle count (the picture control got count 2 right on 1 of 40), so it cannot say whether the experts represent their colour's count; D40b (softmax probe on the saved features) waits for approval.

- 2026-12-07: D42 global: an expert's count label changes the other colour's objects 2.7 (red) and 1.6 (blue) times as much as its own; the label is scene-wide, not per object.

- 2026-12-07: D37: the experts' count call sits near 3 whatever the colours (red 2.72 on 1-red-2-blue; read 1 line total); read 2 not met (other colour's error -13 percent, own -53 to -58); identity outside tolerance through fp16 batch-size arithmetic, recorded.

- 2026-12-07: D38 no help: scoped expert inputs under fixed routing draw almost nothing, like fixed routing alone (blind counts 2 and 2 of 75); the paste stays the zero-joint-data line.

- 2026-12-07: D41 inconclusive: feature 125 restored in one red region brings that object back (32 of 32) but the second also keeps half its red in 14; the feature darkens red objects more than it removes them on count 2.

- 2026-12-07: D26 seeds: the paper's recipe across three training seeds reads counts 612/609/614 and contact 619/612/618 blind (ranges 5 and 7); gains smaller than that are not quoted.

- 2026-12-06: D36: no contact feature in the correction's hidden layer (largest near-contact share 0.145, line 0.5); four object-level features carry the work (zeroing the top one loses 38 counts and 31 contacts of 64, often deleting an object); doubling does nothing.

- 2026-12-06: D34 fails: tries pruned at step 14 halve the calls but lose 54 counts and 122 contacts blind (555/499 vs 609/621); contact is decided after step 14.

- 2026-12-06: D35b inconclusive: seam against far object edges 2.0 at steps 22 to 31 (lines 3 and 1.5), about 2 at every step, peak 2.76 at step 19; a seam-only patch correction is not supported.

- 2026-12-06: D35: the correction concentrates near contact at every step (13.8 times the area share late, 8.1 early); local late holds, global early does not, so a late-only patch correction is not yet supported.
- 2026-12-06: D33 better by its lines (adapt beats fixed weights, contact 60 vs 9 of 75 blind), but the paste still beats both; the zero-joint-data point stays with the paste.

- 2026-12-06: D32 stops at stage 1: the experts' lift count agrees 0.35 red, 0.32 blue (stop below 0.85); it calls nearly everything 3. The pick keeps its counter.

- 2026-12-06: D23 survives: on 647 sealed cases the paper's recipe counts 0.988 and contact 0.980 (626: 0.981, 0.992), the training-layout recipe 0.989 and 0.981; no selection on the 626. Sealed seeds 90,000 to 90,255 spent.

- 2026-12-06: D25 partly: pair moved 2.5 px apart keeps 0.885 of our contact (blind 150: 0.82); the joint model given layouts keeps 0.932. The layout carries most of both methods' contact.

- 2026-12-06: D24 inconclusive: joint model re-picked with our rule, our contact lead 12 (619 vs 607), down from about 110; no contact comparison with different pick rules is quoted.

- 2026-12-06: EXP-G-06 inconclusive by rule, claim does not hold: joint model with the same layout contact 624 vs D13 614 (paired p 0.0065), counts 612 vs 617, at 530 vs 1,681 calls; KID 219 vs 176 and copying 0.65 vs 0.40 favour D13. The layout carried D13's contact lead; the correction's case rests on low data.

- 2026-12-06: D21: same-colour pretraining dropped (single-colour contact 0.23 against the 0.50 line; occlusion 0.12 against 0.68 in joint scenes).

- 2026-12-06: owner's choice: the paper's final pictures use D19's layouts; D14 keeps D15's as registered.

- 2026-12-06: D19 inconclusive, a trade: counts and contact kept (608, 613 vs D15's 609, 616), KID 246 vs 286 (14 percent, short of 20). D14 keeps D15's layouts.

- 2026-12-06: D15 passes (counts 614 vs 619, contact 621 vs 613, copying 0.04 vs 0.40; KID 286 vs 176). Rule-made layouts replace training-scene layouts; D14 samples with them.


- 2026-12-06: D13 passes blind: layout input inside the best version, counts 617, contact 615, KID 176; uses joint layouts at sampling time, so EXP-G-06 is the fair comparison.

- 2026-12-06: P1-cf (CT10): the G1 head, a push that is the gradient of one learned scalar, matches Method A on counts and contact; supports writing the correction as a learned interaction energy.

- 2026-12-05: P1-bz (rollout training) fails far below its control (counts 183 against 272, contact 205 against 335, too few 160) and closes; CT2 and CT3 closed.

- 2026-12-05: D12 passes blind: late autoguidance inside the four-try pick at late weight 0, counts 601, contact 620 of 626, KID 240 (D10 402); this is the best version.

- 2026-12-05: P1-dm fails by 2 counts (508 against 520, limit 10; KID 695 to 341); autoguidance closes as a trade; P1-cz stays the single try.

- 2026-12-05: D10 first part passes blind: best of 4 at late weight 0 with the counts-and-contact pick, counts 593, contact 611 of 626, KID 884 to 402; this is the best version.

- 2026-12-05: P1-dk (autoguidance on steps 23 to 31 under P1-cz) passes its screen: KID 647 to 298 with counts and contact kept; blind round P1-dm registered.

- 2026-12-05: D2 blind: late weight 0 inconclusive (counts 512, contact 534 against a 538 pass line); reported as a trade (real colour, KID 441 against 647); P1-cz stays.

- 2026-12-05: D9 passes blind: best of 4 picked on counts and contact together, contact 576 to 622 of 626, counts 592; the best version uses this pick.

- 2026-12-05: P1-bo fails (+10 learned, −1 blob), P1-bi fails (−147 counts, −37 contact), P1-bq invalid (training went NaN) and closed: pretrained-copy corrections are not moving towards the bar.

- 2026-12-05: the owner approved D1, D2 and D5 from the design session (review-experiment-designs.md, commit 95dee0cd); D5 is the first slice of EXP-G-05.

- 2026-12-05: P1-di registered: autoguidance for our experts under P1-cz (guides retrained to 250 kimg), because the tuned rival's KID 113 uses autoguidance.

- 2026-12-05: CT9 closes: P1-df's discriminator gate fails (0.50 against 0.80); cause between 'one-step guesses look real' and 'discriminator collapses' not settled.

- 2026-12-05: P1-ca fails (counts +14, contact -18 against its control) and closes; the control itself loses 21 contact against B442.

- 2026-12-04: P1-ci fails at all three weights; its discriminator never learned (0.504). Revision P1-df: the discriminator must reach 0.80 held-out before any fine-tune; bar unchanged.

- 2026-12-04: P1-de fails (contact unchanged at 346, ghosts 0.026); the contact line closes; P1-cz stays the method as it is.

- 2026-12-04: the owner chose P1-cz as the paper's method. P1-de (full late second pass inside the contact band, half elsewhere) registered to recover contact.

- 2026-12-04: P1-dd: P1-cz beats the tuned joint single try on counts (520 against 460, p 9e-6) but not on contact (548 against 537, p 0.17); beats the joint best of 5 on contact (548 against 506, p 2e-4). Which single try the paper reports is the owner's choice.

- 2026-12-04: P1-dc passes: P1-cz beats P1-ct blind on counts (521 against 501) with contact within its limit (546 against 555), KID 695 against 890, ghosts 0.5 against 7.2 percent. P1-cz is the single-try sampler.

- 2026-12-04: P1-cz (P1-ct with the halved late pass) passes its screen: counts 323 against 308, KID 647 against 881, ghosts 0.010 against 0.070, contact 346 against 353. Blind round P1-dc on the 626 set.

- 2026-12-04: P1-da: at equal network calls P1-ct out-touches the joint best of 5 (555 against 507, p 2e-5) and the joint model wins counts (607 against 505). Contact is the claim that survives every comparison; counts lead per try only.

- 2026-12-04: beyond P1-ct: P1-db (add with look-ahead, aimed at too few), P1-cz (halved late pass under P1-ct) and P1-da (equal network calls against the joint model's best of 5) registered.

- 2026-12-04 14:00 UTC: unattended stretch ended; report at `artifacts/notes/progress/setup/unattended-report-2026-12-04.md`; three items wait for the owner.

- 2026-12-04: P1-cy passes: under the strict blind contact rule P1-ct's single try touches more often than the tuned joint single try (557 against 538, p 0.038; control accuracy 0.95). Contact against the tuned rival: +19 blind, +31 pixel.

- 2026-12-04: the owner chose a stricter blind contact read; P1-cy registered (8x enlarged pictures, a visible grey gap means not touching, renderer-known calibration control, McNemar p < 0.05).

- 2026-12-04: QI13: reviewers count 1 to 2 pixel gaps as contact (19 rival, 5 ours) and the pixel rule misses touches at metal rims; contact lead against the tuned rival single try is +31 pixel, +4 blind, about +19 inferred. Contact protocol left to the owner.

- 2026-12-04: P1-cx: P1-ct single try beats the tuned joint single try blind on counts (499 against 450, p 0.00017) but not on contact (558 against 554, p 0.38). The contact claim needs checking against the tuned rival; QI13 diagnoses pixel against blind contact.

- 2026-12-04: P1-cw passes: P1-ct best of 3 matches best of 4 blind (587 against 584 counts, 572 against 574 contact) at 0.81x compute. P1-cx (P1-ct single try against the tuned joint model single try, blind) registered.

- 2026-12-04: P1-cv passes (blind 592 against 587 counts, 571 against 574 contact); the best version is now P1-ct tries, best of 4. P1-cw (P1-ct best of 3 against P1-bt best of 4, blind) registered.

- 2026-12-04: P1-cu passes: P1-ct single try beats B442 blind on the 626 (counts right 500 against 431, p 2.5e-12; too few −2; contact −8). P1-ct is the new single-try sampler. P1-cv (P1-ct inside best of 4, blind against P1-bt) registered.

- 2026-12-04: P1-cu registered unattended: P1-ct's single try on the 626 evaluation cases, read blind against B442 (McNemar p < 0.05, too few at most +8, contact at most −16).

- 2026-12-04: QI12: the learned counter catches 0.54 of blind too-few cases on P1-cs (0.72 to 0.82 on B442); a removal method's too-few is provisional until read blind.

- 2026-12-04: P1-ct fails its screen (308 against 315; too few +1); CT6d closed. QI12 (counter against blind calls) registered as a CPU read.

- 2026-12-04: P1-cq fails on contact (555 against 566 on the 626, best of 4); P1-cr not run; the pass-schedule quality idea is closed and reported as a trade.

- 2026-12-04: P1-cs's extra blind too-few cases come mostly from the inherited step-14 skip rule (10 of 20), not the step-18 removal (about 6); P1-ct registered: B442's step 14 unchanged plus step-18 removal with the both-colour undo.

- 2026-12-04: P1-cs blind: counts right 317 against 286 (p 0.0002), too few 39 against 25 (limit +5): fails as written; the counter under-reads too few after removal; diagnosis requested.

- 2026-12-04: P1-co and P1-cp (the experts' own count push) fail at 280 against 295 and are closed: the count labels stop at 3, so count-3 cases cannot be pushed, and the gain elsewhere is +5.

- 2026-12-04: P1-cs (remove at step 18, look ahead, undo unless both colours read right) passes its screen: counts right 275 to 322, too few 19 to 23, contact 356 to 359. Blind round registered (McNemar p < 0.05, too few at most +5, contact at most −10).

- 2026-12-04: halved late pass fails its blind single-try round by one (275 against 286, limit −10; all extra objects); P1-cr registered: halved schedule only inside best of 4, judged blind on the 626 against P1-bt's 585.

- 2026-12-04: P1-cm passes (both arms); halved late second pass goes forward (KID 888 to 628, ghosts 0.091 to 0.010, contact 357 against 356). P1-cq (626 best of 4) and a blind round registered.

- 2026-12-04: the owner asked for new angles on CT1, CT5 and CT6; P1-cn (remove, look ahead, undo), P1-co (amplified per-expert count) and P1-cp (expert-map steer at steps 6 to 14) registered with bars and run unattended.

- 2026-12-04: P1-cj (fair Method C push) fails on every condition and is closed; P1-ci and CT2 to CT4 moved to the batch partition to escape a two-day bigbatch queue.

- 2026-12-04: P1-cl's rule selected no threshold; CT6 closed after two revisions; step-18 removal reported as a trade (+45 counts, +10 too few).

- 2026-12-04: P1-ck fails on contact only (−15) while halving KID and removing ghosts; late extra passes make contact and damage colour together; P1-cm (late second pass only at the joins) registered.

- 2026-12-04: P1-cg fails (302, +27); P1-ch fails and does not act (257 against 262 without it); CT5 closed; CT6's last revision P1-cl (removal above a counter-confidence threshold) registered.

- 2026-12-04: QI8 finds the colour shift, matte objects and floating ghosts come from applying the correction twice per step (adopted 2026-11-29 for +33 contact); once per step matches real colours as closely as the joint model. P1-ck (twice early, once late) registered.

- 2026-12-04: standing loop rule adopted (diagnose, revise one thing with a new bar, at most two revisions unless moving, passers to blind rounds and CT8). Unattended until 14:00 UTC. P1-cg (CT6b) and P1-ch (CT5b) registered and launched.

- 2026-12-04: QI1 to QI6 read: colour and material (saturated, bright, matte, no metal), edge ghosts and KID (twice the joint model's) need work; layout passes; no occlusion claim; the missing-colour claim holds against the joint single try. QI7 diagnoses the colour gap's source before any fix.

- 2026-12-04: P1-cc fails (272 and 268 against 275); P1-cd fails on too-few (318, +43, but too few +10 against at most +5). The only repeatable one-try count gain is removal at step 18 on the accurate counter (P1-bs, P1-cd). P1-cf (G1 guidance head on CLEVR) registered and building.

- 2026-12-04: P1-bx (counter steer, one try) fails its gate (270 against 275 counts right; contact +10, p 0.066). Count programme CT1 to CT8 and measurement pass QI1 to QI6 on the board.

- 2026-12-04: P1-bf fails (444 against bar 560; learned 562 against the experts' 569). Per try, the best version leads the joint model on blind counts at seeds 0 and 1 (p 0.011, 0.0017), not 2 (p 0.34); at best of 4 with the same pick both reach about 0.98.

- 2026-12-03 18:00 UTC: unattended stretch ended; report at `artifacts/notes/progress/setup/unattended-report-2026-12-03.md`; five items wait for the owner.

- 2026-12-03: P1-bb fails (blob 424 against bar 470); learned extra 581 against 569, p 0.08: bigger experts are not measurably better alone.

- 2026-12-03: P1-bw passes: with the same learned pick on both sides (4 tries), contact leads the joint model at all three training seeds (576 / 540 / 533 against 502; p 2.6e-12, 9.0e-4, 0.0089); counts level (616 / 612 / 610 against 606).

- 2026-12-03: A-04 not aligned (raw gap 1.03 to 1.58 interquartile ranges against 2; weighted inconclusive, its opposed and inconclusive definitions overlap).

- 2026-12-03: blind fairness sheet: the contact lead over the joint model holds at training seed 0 (p at most 1.2e-4 at every N) but not at seeds 1 and 2 against best of 2 to 5 (p 0.21 to 0.80); counts: joint model better from best of 2. Reviewer agents cannot see purple blends (12 of 40, 0 of 23), so blind purple figures are withdrawn. E-02 succeeds: 38 of 51 extras are the pasted copy. F-02 success on counts (seed mean 436).

- 2026-12-03: E-04 blind mechanism labels inconclusive (top share 0.35 and 0.32; losses mixed between extra object, faint object, fragmentation and merge).

- 2026-12-03: P1-bp fails our bar on counts (the joint model alone, chosen lambda 1.0, 382 against Method A's 351, p 0.0275) and confirms contact (572 against 522, p 4.9e-7). Paper 1 claims contact, not counts.

- 2026-12-03: P1-bv: with the same learned-counter pick the joint model reaches 606 (best of 4) to 617 (best of 5) counts against P1-bt's 616, at about a fifth of the compute; contact stays 501 to 505 against ours 576. Paper 1 claims contact, not counts. P1-bs fails (too-few +10 against at most +5).

- 2026-12-03: G-04 protocol written (M needs the reserved G-05 training, waits for the owner); A-03 fails (sampling-gap spread is not concentrated on contact, ratio about 1); E-04 counter proxies: over-generation is 0.74 of the best version's losses; A-04 unblocked by re-rendering masks from scene files.

- 2026-12-03: F-06 passes (contact lead 0.09 to 0.14 on unfiltered seeds). F-05: the tuned rival gains +53 counts on tuning, 454 against 389 on the 626 (learned counter); every rival comparison from here includes the tuned setting and the same learned-counter pick (P1-bv). F-09's primary statistic is undefined (positive control below the paste floor). F-02/F-04/F-08 blind sheet: 26 reviewer lists launched in two waves.

- 2026-12-03: P1-bj (b) fails (174 against best of 8's 363), P1-bk fails (+13 against +20), P1-bl flagged by a tiny margin (0.06 grey levels per pair, no objects). Every particle run collapses to one ancestor by step 18 to 19; plain-sum contact stays 0. The particle route is closed on CLEVR.

- 2026-12-03: P1-bt passes blind: learned-counter pick of 4 tries, 585 of 626 both counts right (blob pick 514; 86 fixed, 16 broken, p 4.6e-13); all three 541 against 472. New best version: B442, best of 4, learned-counter pick.

- 2026-12-03: blind count P1-br sides with the learned counter (0.94 exact agreement against the blob counter's 0.79); the blob counter is retired as a scorer for new bars; the learned-counter pick reads 365 of 384 blind against 316 for the blob pick at the same 4 tries. P1-bt (learned re-pick on the 626) and P1-bs (removal at step 18) registered and started.

- 2026-12-03 12:08 UTC: unattended stretch until 18:00 UTC; ablation chains 99109 to 99111 and 99114 to 99116 held so method trainings start first; release once P1-bi, P1-bo and P1-bq are running.

- 2026-12-03: the owner: our method's performance comes first now; rival trainings later; the cancelled bigger-experts set is deferred to be relaunched on the improved recipe. Improvements P1-bm (learned-counter pick), P1-bn (repair trusting the learned counter, with removal) and P1-bo (input-perturbation training) registered on supervisor.md and started.

- 2026-12-03: the owner chose to cancel the bigger-experts set of the staged big run (31 pending jobs and a waiter); the experts' own read and all current-expert runs kept. Freed bigbatch places go to the register's approved rows.

- 2026-12-03: the programme starts with extraction, reconciliation and independent checks, not with
  the PDF's final recommendations, per the owner's instruction.
- 2026-12-03: the owner asked the prep session ("🎓 PhD: Supervisor prep, Paper 1") for a second,
  external adversarial review of the programme, written to
  `artifacts/decks/paper-1-supervisor-prep/review/`. No new substantial run from this programme
  launches until that review has been reconciled; CPU toys and sampling-only checks may run. The
  prep session is told the paths of `05` and the roadmap as soon as they are committed.
