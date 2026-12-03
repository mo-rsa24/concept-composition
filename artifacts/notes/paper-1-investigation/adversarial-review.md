# Paper 1: adversarial review

An attempt to disprove Paper 1's preferred explanations before a reviewer does. It was written from
the [executive summary](../progress/setup/paper-1-executive-summary.md), the external deep dive
(`artifacts/notes/paper-1-investigation/sources/paper-1-deep-dive-verbatim.txt`, section 6 above
all), the supervisor record (`artifacts/notes/progress/setup/supervisor.md`), the evaluation and
comparison code in `2-classifier-guidance/scripts/paper1/` and the run outputs under
`/datasets/mmolefe/poe_repair_min/paper1/`. It does not use the investigation's state file or the
other agents' notes. Every number below was either reopened in its run file or recomputed from the
raw reviewer calls; the analysis scripts are described where each number appears, and all of them
ran on the CPU.

## Words this uses

| Word | What it means here |
|---|---|
| Method A | the learned correction: a 9.9-million-weight convolutional network that reads the noisy picture, the red, blue and empty experts' predictions, the noise level and the asked count, and adds a correction to the plain sum `D_red + D_blue - D_empty`; applied twice per sampler step |
| the best version | Method A trained with the object-centre head, sampled twice per step with layout repair at step 14 held 8 steps (the record calls it B442, after its 442 blind count) |
| the joint model | the rival: one EDM2-xs network (124 million weights) trained from scratch on the joint scenes, told both counts (`paper1_joint_model.py`, run `paper1-joint-rival`) |
| layout repair | a sampling-time edit: at step 14 a 4-step preview is read by the colour-blob counter; a missing object is added by copying an existing object of that colour to a free spot, an extra one is blanked (`paper1_layout_repair.py`) |
| touching evaluation seed | a starting noise at which the red expert's lone picture and the blue expert's lone picture, drawn from that same noise, have a red pixel within 1 pixel of a blue one (`paper1_sample.py split`, `apart()`) |
| counts right | both the red count and the blue count equal the asked count k (1, 2 or 3), out of 626 cases |
| contact | a red object meets a blue one: for the automatic read, some red pixel within 1 pixel of some blue pixel; for the blind read, the reviewer filled the occlusion field, which the rubric says to leave empty when no red meets blue |
| blind count | counts called by fresh Claude reviewer agents on shuffled pictures under neutral names (`paper1_sheets.py`) |

## The short answer

The **contact** advantage over the joint model survives everything this review could throw at it
from the existing record. The **counts** advantage does not: it disappears when the best version
loses the object-centre head (whose targets come from the renderer's own per-object masks), it
does not hold on the average of the three training seeds, and the compute column that makes the
comparison look matched is wrong by about a factor of five. The missing baseline that would damage
both halves is a joint model that starts from an expert's weights instead of from scratch.

## Objections, ranked by damage to the paper if true

### 1. The rival is the weakest joint model available, not the natural one

**Claim attacked.** "A small learned correction trained on few joint examples matches or beats a
joint model trained on the same joint data."

**Objection.** The correction sits on three frozen experts that together saw about 6 million
training images (15,000 lone renders per colour expert, 2 million images seen each, plus 5,000
empty renders), all from the same renderer, floor, camera and lighting as the joint scenes. The
joint model saw only the 6,546 joint training scenes (the summary's 7,274 includes the 728 held out
for validation; `paper1-joint-rival/pack.json`). In the hospital setting the summary uses as
motivation, the practitioner holds the expert models, and the obvious thing to do with a few
hundred joint films is to fine-tune one of them. That baseline (initialise the joint network from
the red expert, or pretrain it on the pooled lone renders, then train on the joint scenes) has not
been run. If it matches the correction, the paper's result reduces to "pretraining helps", which
is not new.

**What would refute it.** An expert-initialised joint model, given the same repair, landing below
the best version on blind contact and counts by the pre-registered margin.

**Does the record answer it?** No. The deep dive raises it (section 6.2, "Scenario B", and the
table in 7.7 lists "joint model initialised from an expert" and "joint model pretrained on pooled
lone scenes" as new). The running copy-of-the-expert correction (P1-bi) is a correction variant,
not this baseline.

**Cheapest test.** Copy the red expert's EDM2-xs weights, widen its label layer from 3 to 6
inputs (zero-initialise the new 3), train on `paper1-joint-rival/joint-train.zip` with the joint
model's own recipe and validation rule (about 6 GPU-hours on a 3090), sample the 626 cases with and
without repair, automatic read, then one blind sheet.

### 2. The compute column is wrong, and at matched compute the joint model can take about five tries

**Claim attacked.** Summary table: joint model "about 1" and joint model with repair "about 1.1"
times Method A's compute; "at equal compute our method leads".

**Objection.** The record's own accounting says otherwise. `paper1-p1ao-best-of-n/compute.json`
and `paper1-p1ao-joint-repair/rows/summary.json`: the best version costs 332.6 network calls per
picture (63 evaluations, each 3 expert calls and 2 correction calls, plus the repair's preview);
the joint model with repair costs 66.5 calls. Measured on the same RTX 3090
(`timing.jsonl` in each rows folder), the joint model draws a picture in 0.169 seconds and
Method A twice per step in 0.766 seconds, a ratio of 0.22. So the joint model costs about a fifth
of the best version, and at the best version's single-try cost it can run best of 4 or 5. Best of
4 raised blind counts by 120 for Method A (354 to 474) and by 72 for the best version (442 to 514).
The "equal compute" comparisons in the summary are all within the composed family (best version
against Method A); none is against the joint model.

**What would refute it.** The joint model with repair and best of 4 (picked by the same step-22
rule, about 270 calls per picture, still under 332.6) staying below 442 blind counts right and
below 562 blind contact.

**Does the record answer it?** No. The deep dive (6.4) warns that the costs "do not necessarily"
match but does not notice that the table's figure is off by five times. Counting the 9.9-million
weight correction as a full network call also overstates Method A's cost, which makes the error
larger in the joint model's favour if FLOPs are used.

**Cheapest test.** Extend `paper1_rivals.py tries` to the joint model (tries 0 to 4 at seed
`s + j * 1,000,000`, with repair), pick by the existing rule, automatic read, then blind. Under an
hour of sampling on one 3090.

### 3. The counts win comes from renderer annotation and from the best of three training seeds

**Claim attacked.** "The best version beats the joint model given the same repair, on counts
(442 against 407, p 0.009)."

**Objection, part one: privileged supervision.** The object-centre head is trained on maps built
from the renderer's per-object visible masks (`paper1_centre_maps.py`: "built from the renders'
own per-object masks"). The joint model never sees instance masks. Removing that head gives a
clean comparison with matched information, and the raw reviewer calls answer it. Paired on the
same 626 cases (`paper1-p1ad-blind-626` against `paper1-p1aq-blind-626`, exact one-sided
McNemar, recomputed here):

| Correction variant (blind) | Counts right | Joint model with repair | Right only with variant / only with joint | p (variant better) |
|---|---:|---:|---|---:|
| Method A alone | 354 | 407 | 108 / 161 | 0.9995 |
| Method A with repair, no centre head | 405 | 407 | 111 / 113 | 0.58 |
| centre head, no repair | 401 | 407 | 122 / 128 | 0.67 |
| centre head with repair (the best version) | 442 | 407 | 122 / 87 | 0.009 |

With the same repair and no renderer masks, the two are level (405 against 407).

**Objection, part two: seed luck.** The three training seeds of the best version, read with
repair by the automatic counter on the 626 (`paper1-p1am-centre-s{1,2}-repair/read/count-read.json`),
give 433, 430 and 384 counts right: a mean of 416 against the joint model with repair's 421 on the
same counter. Seed 0, the one blind-counted, is the best of the three. The joint model has one
seed. In a hospital deployment the masks and the lucky seed are both unavailable.

**What would refute it.** A joint model trained with an equivalent centre head (and repair) staying
below the best version on blind counts, with all three seeds of each side blind-counted on one
sheet and the seed means compared.

**Does the record answer it?** Partly. The deep dive's factorial (6.1) asks for the joint model
with a centre head; the record owes a blind count of seeds 1 and 2 (P1-am). Neither the 405
against 407 comparison nor the seed-mean reversal is stated anywhere this review found.

**Cheapest test.** First, at no cost: report the table above. Then add the centre-head loss to the
joint model (a 2-channel head on its output layer, the same targets and weight 10), one training,
and blind-count it with repair beside seeds 0, 1 and 2 of the best version on a single sheet.

### 4. The test cases are selected by the experts' own behaviour

**Claim attacked.** Every number "on 626 touching test cases", and the contact lead in particular.

**Objection.** A test case is a starting noise at which the two experts' lone pictures, drawn from
that same noise, already overlap (`paper1_sample.py`, `cmd_split` and `apart`). The composed
sampler starts from that noise and inherits the experts' layout, so its red and blue objects begin
next to each other; the joint model's layout from the same noise has nothing to do with the
experts', so for it these are arbitrary seeds. The selection removes 122 of 256 noises at count 1
(48 percent), 20 of 256 at count 2 and none at count 3 (`paper1-first-lone-red/split.json`). The
population a user samples from is every noise, not the experts' collisions. Also, the 626 cases
are only 256 distinct noises (seeds 20,000 to 20,255) reused across the three counts.

**What would refute it.** The contact lead holding on the 142 apart evaluation seeds and on fresh
unfiltered seeds. A partial answer exists already: the automatic contact gap between Method A and
the joint model is spread over all three counts (count 1: 119 against 102 of 134; count 2: 209
against 190 of 236; count 3: 244 against 230 of 256), and counts 2 and 3 are barely filtered, so
selection cannot be the whole gap. The shared noises do not move the headline p-values either: a
sign-flip test clustered by noise seed gives p 0.008 for counts and 0.00002 for contact (best
version against joint model with repair).

**Does the record answer it?** No. No picture exists on the apart seeds for any method
(checked in `paper1-methodA-joint4-w192-u48k-twice/rows` and `paper1-joint-rival/rows`).

**Cheapest test.** Sample Method A, the best version and the joint model (with and without repair)
on the 142 apart evaluation seeds and on 768 fresh seeds with no filter, automatic contact read.
Minutes of GPU.

### 5. The joint model got one untuned configuration; the correction got dozens

**Claim attacked.** The rival is a fair, competent joint model.

**Objection.** The joint model is EDM2-xs from scratch on 6,546 pictures with the experts' recipe
(`paper1-joint-rival/train.json`, `validation.json`): no augmentation, no dropout, one EMA length
(0.100; the 0.050 snapshots are on disk and were never validated), no guidance or autoguidance, a
time budget measured on a slower card than the correction's. Its held-out loss bottoms at 1.0
million images (0.0242) and rises to 0.0288 by 2.76 million: it is overfitting, which a small-data
recipe would address. Layout repair's settings (step 14, hold 8, allowed centres taken from the
lone experts' object positions) were chosen on Method A and applied to the joint model unchanged;
repair cost the joint model contact (522 to 505 automatic) and the 58 "no room" and 16 "no template"
outcomes in `paper1-p1ao-joint-repair/rows/summary.json` were never examined. Meanwhile at least 64
picture folders of correction variants were read on the evaluation seeds. One fact cuts the other
way and is worth stating in the paper: on the training objective itself the joint model fits the
held-out joint scenes better than Method A (validation loss 0.0242 against 0.025, same scenes, same
noise draws), so the correction's advantage appears only in samples.

**What would refute it.** A short tuning pass on the joint model (EMA 0.050, autoguidance, repair
step chosen on the tuning seeds) that leaves it below the best version.

**Does the record answer it?** No.

**Cheapest test.** Sampling only, under one GPU-hour: validate and sample the 0.050 EMA snapshots;
autoguidance with the 250-kimg snapshot as the guiding network (EDM2's own method, both snapshots
on disk); layout repair at steps 10, 12, 14 and 16 for the joint model on the 384 tuning cases.

### 6. The blind count is a consistency check between agents of one model, and two of its four fields never fire

**Claim attacked.** "Only blind numbers are claims"; "purple blending is essentially gone: 1 picture
of 626"; the "all three right" column.

**Objection.** Raw calls recounted from `calls/` and `key.json` in each round:

| Round and set | Pictures | "Blended band" yes | Occlusion "no" | Occlusion blank (no contact) |
|---|---:|---:|---:|---:|
| P1-ad, Method A | 626 | 0 | 4 | 53 |
| P1-ad, all four sets | 2,504 | 0 | 12 | 243 |
| P1-af, best version | 626 | 0 | 10 | 64 |
| P1-aq, joint model with repair | 626 | 4 | 10 | 115 |
| P1-aq, all five sets | 2,630 | 11 | 40 | 289 |

The automatic read finds 13 to 21 "mostly purple" pictures per set in the same versions, and the
blended field has never been shown to fire on a picture known to be blended (the plain sum, 619 of
626 mostly purple, was not on these sheets). So "1 of 626 purple" is a property of the reviewers,
not of the pictures. Occlusion "no" appears at most 12 times per 626, so "all three right" is
counts right and contact under another name (the record already calls occlusion lenient).
Agreement of 0.985 (259 of 263 overlap pictures) and the anchors (123 of 126) are agreement among
Claude agents, which share their errors; they show the instrument is stable, not that it is right.
The best version (P1-af round, 752 pictures, 7 reviewers) and the joint model with repair (P1-aq
round, 2,630 pictures, 23 reviewers) were called in different rounds, bridged by anchors drawn from
one method only (layout repair on Method A).

**What would refute it.** Hidden positive controls caught (plain-sum pictures called blended,
pictures with a known extra object called wrong); a human call on a stratified subset agreeing at
the agents' rate; the learned counter reproducing the 442 against 407 ordering.

**Does the record answer it?** Partly. The learned counter (0.9988 per-colour agreement with true
counts on 3,273 held-out renders) agrees with the reviewers on 0.956 of per-colour calls on 384
finished pictures (P1-ai entry, 2 Dec 03:56). That is an independent instrument and the best
existing defence of the counts. Blending and occlusion have no such defence.

**Cheapest test.** Run the learned counter over the best version and the joint model with repair
(the P1-bh both-counters script already reads folders) and redo the McNemar; seed the next sheet
with 40 plain-sum pictures and 40 automatic "mostly purple" pictures as hidden controls; put the
best version and the joint model on the same sheet; ask the owner to call 100 stratified pictures
by hand (about an hour).

### 7. The best version was picked on the test set

**Claim attacked.** 442 as an unbiased estimate of the best version's count accuracy.

**Objection.** The best version is the top blind result among variants called on the same 626
cases (Method A 354, preference 376, centre head 401, repair 405, then their stack 442; repair
twice 456 was dropped by its bar). Four blind rounds and 64 automatic reads have used these 256
noises. Choosing the maximum of several noisy estimates on one set inflates the winner; the joint
model got one draw. Screens on the 384 tuning cases reduce but do not remove this, because the
final choices (P1-ad to P1-af) were made on evaluation calls.

**What would refute it.** The same ordering on a fresh confirmation set drawn after the recipe is
frozen.

**Does the record answer it?** No. The deep dive (6.6) lists "test-set overuse" as a new
precaution. The check seed set (30,000 to 30,127) is not fresh either: it carried the P1-x blind
sheet and the best-of-8 blind check.

**Cheapest test.** Freeze the recipe; draw seeds 60,000 to 60,255 at all three counts, both
filtered and unfiltered; one pre-registered blind sheet with the best version (all three seeds),
Method A, the joint model with repair and the joint model at matched compute.

### 8. Layout repair's counter manufactures the over-counting it is meant to fix

**Claim attacked.** That the remaining errors point at crowded scenes and "reliable removal", and
that the count gains belong to the learned interaction.

**Objection.** Repair reads its preview with the colour-blob counter, which joins two touching
same-colour objects into one blob; the record already shows it undercounts expert drawings at 3
objects by about a third (P1-ak entry, 3 Dec 09:41: 966 against 1,339 of 1,500 for red). Repair
answers "too few" by pasting a copy. Joining the best version's repair log
(`paper1-p1af-centre-repair-c{1,2,3}/rows/repairs.jsonl`) to its blind calls:

| Blind outcome | No repair | Repair added a copy | Repair removed an object |
|---|---:|---:|---:|
| counts right | 233 | 104 | 105 |
| too many objects | 29 | 51 | 21 |
| too few objects | 30 | 24 | 14 |
| right total, wrong split | 3 | 12 | 0 |

Half of the 101 "too many" failures follow an added copy, and 12 of the 15 wrong splits do. The
copies keep their size whatever their depth, the rubric ignores shadows, and repair costs contact
(Method A 573 to 541 on blind calls). Much of the count gain is a hand-built pixel edit driven by
a biased counter, not something the correction learned.

**What would refute it.** Contact sheets of the 51 cases showing the extra object is not the pasted
copy; repair driven by a counter that separates touching objects giving fewer over-counts.

**Does the record answer it?** No. The failure split (101, 68, 15) is in the record; its link to
repair actions is not.

**Cheapest test.** CPU only: a contact sheet of the 51 cases with their before, preview, edited and
final pictures (already saved under `repairs/`); report the table above in the paper's failure
analysis. Then one sampling run with the repair's "too few" rule disabled when a blob's area exceeds
1.6 times the median object size.

### 9. "More joint data helps contact, not counts" is inside the seed spread

**Claim attacked.** Counts 213, 301, 299 and contact 510, 534, 572 at 1,500, 3,000 and 7,274 scenes.

**Objection.** One training seed per size, automatic counter, each run stopped at its own best
validation update. Training-seed spread at 7,274 scenes (centre head without repair, three seeds) is
30 counts (336, 332, 306) and 37 contact (582, 545, 547). The 3,000 to 7,274 contact rise (+38) is
the size of that spread, and the flat counts (301 against 299) are inside it. Two 1,500-scene runs
already differ by 16 counts and 19 contact. No joint model was trained at the smaller sizes, so the
curve says nothing about the correction against a joint model, which is what the minimum-joint-set
claim needs.

**What would refute it.** Three seeds per size with non-overlapping ranges, and the joint model's
curve beside it.

**Does the record answer it?** Partly: the summary itself names the 16-count spread.

**Cheapest test.** Fold into the planned minimum-joint-set runs: three seeds at 1,500 and 3,000 for
both the correction and the joint model, seed mean and range per point.

### 10. "The contact rule transfers" has no floor and no shift in anything but counts

**Claim attacked.** Trained on one red and one blue object, contact on unseen count pairs is 0.946
of full training.

**Objection.** Only count pairs were held out; shapes, sizes, materials, floor, camera and lighting
are the training distribution. Regime A draws the asked counts on only 138 of the 1,833 unseen
cases (`paper1-p1aa-reuse-a/summary/summary.md`), so contact is read on the wrong scenes. The
contact read only asks that some red pixel sit within 1 pixel of some blue pixel, and the
evaluation seeds are the ones where the experts' objects already overlap: a paste of the two lone
pictures with no learning at all reaches 517 of 626 (0.83) on the equal cases, and regime A's 0.86
on unseen pairs is barely above that. The 0.946 ratio to regime C has no floor subtracted and one
seed per regime. What transfers may be "do not blend at the overlap" rather than a contact rule.

**What would refute it.** Regime A clearly above the paste and plain-sum floors on the same 1,833
cases, read only on cases where its counts are right, over several seeds.

**Does the record answer it?** Partly. The record itself caveats that contact was read on whatever
regime A drew.

**Cheapest test.** CPU plus minutes of sampling: paste and plain sum on the unequal seeds 40,000 to
40,255; report regime A, B and C contact as (rate minus paste rate) over (regime C minus paste
rate), and on count-right cases only.

### 11. The "experts' errors cap the counts" story is contradicted by the record

**Claim attacked.** "No correction can recover objects an expert does not draw"; source 1 of count
error.

**Objection.** On the 626 touching seeds the experts' errors under the blob counter are almost all
too few (recomputed here from `paper1-first-lone-{red,blue}`: 200 cases with a colour under, 20 with
a colour over), while the best version's blind failures are mostly too many (101 of 184). The blob
counter undercounts the experts at 3 objects by about a third, so the 411 is itself an undercount.
The composition already exceeds it (442 blind), and count adapters that raised the experts from 411
to 527 moved the composition by only 13 to 18.

**Does the record answer it?** Mostly. The record (P1-ak entry; the 1 Dec 13:42 writing points)
and the deep dive (5.3) already say 411 is a reference, not a ceiling. The summary's open-problem
section still uses the ceiling language.

**Cheapest test.** The P1-bh both-counter read of the experts alone, already built; rewrite the
summary's source 1.

### 12. "Sample amplifier" has no experiment behind it yet

**Claim attacked.** "A few joint examples, combined with what the experts already know, produce
many good joint samples."

**Objection.** Nothing measured tests amplification. At 7,274 scenes the joint model is level with
Method A on automatic counts (311 against 299). No run below 1,500 scenes exists for either side,
and no run uses corrected samples as training data.

**Does the record answer it?** No; the summary says the minimum-joint-set experiment is what will
test it.

**Cheapest test.** Beyond the planned 50 to 1,000 scene runs (which need the expert-initialised
baseline of objection 1 at every size): train the joint model on 6,546 real scenes plus 20,000 of
the best version's samples and compare it with the joint model on the real scenes alone. If the
samples help a joint model, "amplifier" is earned; if not, drop the word.

### 13. Only equal counts, one renderer, and no measure of layout diversity

**Claim attacked.** Generality of every headline number.

**Objection.** All headline numbers are equal counts (k red and k blue). Layout repair takes one
count for both colours and has no two-count form, so the best version cannot be run on unequal
counts; the two-count correction with the centre head reaches 747 of 1,536 there. Layout repair
places copies nearest the scene's mean centre, and best of N picks among tries, both of which can
narrow the layouts produced; no diversity measure exists. Nothing tests unseen shapes, lighting or
camera.

**Does the record answer it?** No (the deep dive's 6.5 and 6.6 list these as new).

**Cheapest test.** CPU: per picture, the learned counter's detected centres; compare the spread of
pairwise centre distances and the occupancy of a 4 by 4 grid between the best version, the joint
model and the 728 held-out real scenes.

## Claims this review could not break

**The contact lead over the joint model given the same repair.** It holds for every correction
variant on blind calls against the joint model with repair's 511 (Method A 573, centre head 573,
Method A with repair 541, best version 562; one-sided exact McNemar p at most 0.0034), across the
three training seeds on the automatic read (572, 538 and 524 against 505), across all three counts,
and under a test clustered by starting noise (p 0.00002). Objections 1, 4 and 5 remain open
against it, but nothing in the existing record undoes it.

**No verbatim memorisation.** For each picture, the root-mean-square pixel distance (0 to 1 scale)
to its nearest training scene among the 6,546: median 0.060 for the best version, 0.058 for the
joint model, 0.057 for Method A, against 0.062 for the 728 held-out real scenes; no picture is
nearer than 0.024, and the nearest neighbour is never distinctly nearer than the second (ratio
median 0.97). Pixel distance cannot rule out layout-level copying.

**The empty model is not a hidden confound at the level of its samples.** In P1-bl
(`paper1-p1bl-empty/empty-check.json`) its 256 draws differ from true empty renders by 4.25 grey
levels on average against 4.19 between two true renders, and the learned counter finds no object
in any draw. This checks samples, not the empty model's denoiser at each noise level, which is
what enters the sum.

**Reading each expert separately matters, against a same-size scratch network.** The "no experts"
control (P1-z) loses 98 contact and 105 all-right cases to Method A, and "sum only" loses 43 and
36. This is an internal ablation and does not speak to objection 1.

**The sheets do not leak.** Names are random letters, pictures are re-saved from pixels, the key
sits outside the sheet folder and every round's leak check found no hit (`paper1_sheets.py check`).

**The headline bar was written before the result.** The bar that the best version must beat the
joint model with repair on blind counts and contact (p below 0.05 each) is recorded at 2 Dec 02:20
UTC, before the P1-aq round was called. Shared starting noises across counts do not change its
p-values.
