# Coverage audit of the 49-page deep dive

An independent check that the coverage register (`01-document-coverage.jsonl`, 469 rows `DOC-001`
to `DOC-469`) holds every idea in the external assessment
(`sources/paper-1-deep-dive-verbatim.pdf`), says it faithfully, and records correctly whether the
project has already tried it. The register is the extractor's; this file is the auditor's, and it
edits nothing else.

**The answer in one line.** Nothing in the document is missing from the register; five caveats sit
inside figure rows or merged rows where the experiment register could lose them and are proposed
below as `AUD-001` to `AUD-005`; two rows misstate the page; and the "already investigated" field
is wrong or stale on about forty rows, most importantly on the low-data question, the
known-nonzero-gap toy, the two finished confound runs (P1-bh, P1-bl) and the expert count of 411.

## Words this uses

- **Item**: one actionable idea, claim, equation, proposed experiment, control, confound, caveat,
  metric or literature reference on a page, including small suggestions inside captions and
  asides.
- **Covered faithfully**: a register row states the item with the page's meaning, numbers and
  equations intact.
- **Distorted**: a row covers the item but changes what the page says (meaning, number, page).
- **Merged, distinct idea at risk**: the item is present only inside a row whose kind or
  disposition means the experiment register will not pick it up as the thing it is (for example a
  caveat that exists only in a figure description, or inside a row marked `merge`).
- **History field**: the register's `already_investigated` value, checked against
  `04-history-reconciliation.jsonl` (133 past or running experiments, `HIST-*`).

## Method

1. **Page by page from the source.** Each of the 49 pages was read from
   `sources/paper-1-deep-dive-verbatim.txt` and every item on it listed before looking at the
   register rows for that page. The rows were then matched item by item. Page images were opened
   wherever the text extraction could lose structure: pages 6 and 8 (equations), 11 (particle
   figure), 19 (interaction-region figure), 23 (counterexample figure), 28 (factorial table), 36
   (interaction-prior figure), 40 (radiograph sketches), 43 (amplifier flow and comparison table)
   and 46 (contribution figure). The text extraction matched every image opened, including all
   equations.
2. **The other direction.** A random sample of 62 rows (Python `random.seed(20261203)`,
   `random.sample` over the 469 rows) was checked against its page for text, equations, numbers,
   page number, kind and history field. Because step 1 read every row against its page, the
   sample's error rate can be compared with the full read.
3. **History.** Every row whose history field is `no` (271), `partly` (144) or `unknown` (1) was
   compared, by mechanism, with the 133 `HIST-*` rows. A few `yes` rows were added where the
   history changes what the `yes` means.

## Items per section

| Section of the document | Register rows | Items the audit found | Difference |
|---|---|---|---|
| Executive assessment (pages 2 to 4) | 10 | 10 | 0 |
| 1. The decomposition and the sampling gap | 47 | 48 | +1 (`AUD-001`) |
| 2. Feynman-Kac weighting and cheaper alternatives | 51 | 52 | +1 (`AUD-004`) |
| 3. Architecture for local and global interactions | 35 | 35 | 0 |
| 4. Small from scratch or initialised from an expert | 27 | 27 | 0 |
| 5. Would perfect experts count perfectly | 44 | 45 | +1 (`AUD-005`) |
| 6. Additional confounds | 57 | 57 | 0 |
| 7. Learning from 50 to 500 joint examples | 76 | 78 | +2 (`AUD-002`, `AUD-003`) |
| 8. Medical transfer | 54 | 54 | 0 |
| Consolidated assessment table | 19 | 19 | 0 |
| Implementation roadmap (23 checkboxes plus the tracker note) | 24 | 24 | 0 |
| The five priorities | 5 | 5 | 0 |
| Final assessment and limitations | 19 | 19 | 0 |
| Reference links | 1 | 1 | 0 |
| **Total** | **469** | **474** | **+5** |

The register splits finely (one row per table row, per roadmap checkbox, per metric), so the
audit's own item list lined up with it almost one to one. The five extra items are all caveats the
register does hold, but only inside another row.

## Per-page result

A row spanning two pages is counted on the page where it starts.

| Page | Items found | Covered faithfully | Distorted | Merged, distinct idea at risk | Missing | Register rows starting here |
|---|---|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 | 0 | table of contents, nothing actionable |
| 2 | 2 | 2 | 0 | 0 | 0 | DOC-001 to DOC-002 |
| 3 | 3 | 3 | 0 | 0 | 0 | DOC-003 to DOC-005 |
| 4 | 7 | 7 | 0 | 0 | 0 | DOC-006 to DOC-012 |
| 5 | 8 | 8 | 0 | 0 | 0 | DOC-013 to DOC-020 |
| 6 | 5 | 5 | 0 | 0 | 0 | DOC-021 to DOC-025 |
| 7 | 9 | 8 | 0 | 1 | 0 | DOC-026 to DOC-033; merged: AUD-001 (in DOC-029) |
| 8 | 9 | 9 | 0 | 0 | 0 | DOC-034 to DOC-042 |
| 9 | 11 | 11 | 0 | 0 | 0 | DOC-043 to DOC-053 |
| 10 | 8 | 8 | 0 | 0 | 0 | DOC-054 to DOC-061 |
| 11 | 5 | 5 | 0 | 0 | 0 | DOC-062 to DOC-066 |
| 12 | 12 | 12 | 0 | 0 | 0 | DOC-067 to DOC-078 |
| 13 | 17 | 17 | 0 | 0 | 0 | DOC-079 to DOC-095 |
| 14 | 8 | 8 | 0 | 0 | 0 | DOC-096 to DOC-103 |
| 15 | 13 | 12 | 0 | 1 | 0 | DOC-104 to DOC-115; merged: AUD-004 (in DOC-107) |
| 16 | 8 | 8 | 0 | 0 | 0 | DOC-116 to DOC-123 |
| 17 | 4 | 4 | 0 | 0 | 0 | DOC-124 to DOC-127 |
| 18 | 10 | 10 | 0 | 0 | 0 | DOC-128 to DOC-137 |
| 19 | 7 | 7 | 0 | 0 | 0 | DOC-138 to DOC-144 |
| 20 | 6 | 6 | 0 | 0 | 0 | DOC-145 to DOC-150 |
| 21 | 9 | 9 | 0 | 0 | 0 | DOC-151 to DOC-159 |
| 22 | 12 | 12 | 0 | 0 | 0 | DOC-160 to DOC-171 |
| 23 | 9 | 9 | 0 | 0 | 0 | DOC-172 to DOC-180 |
| 24 | 7 | 6 | 0 | 1 | 0 | DOC-181 to DOC-186; merged: AUD-005 (in DOC-186) |
| 25 | 11 | 11 | 0 | 0 | 0 | DOC-187 to DOC-197 |
| 26 | 7 | 7 | 0 | 0 | 0 | DOC-198 to DOC-204 |
| 27 | 10 | 10 | 0 | 0 | 0 | DOC-205 to DOC-214 |
| 28 | 11 | 11 | 0 | 0 | 0 | DOC-215 to DOC-225 |
| 29 | 8 | 8 | 0 | 0 | 0 | DOC-226 to DOC-233 |
| 30 | 17 | 17 | 0 | 0 | 0 | DOC-234 to DOC-250 |
| 31 | 13 | 13 | 0 | 0 | 0 | DOC-251 to DOC-263 |
| 32 | 12 | 12 | 0 | 0 | 0 | DOC-264 to DOC-275 |
| 33 | 8 | 7 | 0 | 1 | 0 | DOC-276 to DOC-282; merged: AUD-003 (in DOC-282) |
| 34 | 8 | 8 | 0 | 0 | 0 | DOC-283 to DOC-290 |
| 35 | 17 | 17 | 0 | 0 | 0 | DOC-291 to DOC-307 |
| 36 | 5 | 5 | 0 | 0 | 0 | DOC-308 to DOC-312 |
| 37 | 7 | 7 | 0 | 0 | 0 | DOC-313 to DOC-319 |
| 38 | 16 | 16 | 0 | 0 | 0 | DOC-320 to DOC-335 |
| 39 | 14 | 13 | 0 | 1 | 0 | DOC-336 to DOC-348; merged: AUD-002 (in DOC-337) |
| 40 | 9 | 9 | 0 | 0 | 0 | DOC-349 to DOC-357 |
| 41 | 10 | 9 | 1 | 0 | 0 | DOC-358 to DOC-367; distorted: DOC-360 |
| 42 | 23 | 23 | 0 | 0 | 0 | DOC-368 to DOC-390 |
| 43 | 9 | 9 | 0 | 0 | 0 | DOC-391 to DOC-399 |
| 44 | 19 | 19 | 0 | 0 | 0 | DOC-400 to DOC-418 |
| 45 | 27 | 26 | 1 | 0 | 0 | DOC-419 to DOC-445; distorted: DOC-445 |
| 46 | 7 | 7 | 0 | 0 | 0 | DOC-446 to DOC-452 |
| 47 | 14 | 14 | 0 | 0 | 0 | DOC-453 to DOC-466 |
| 48 | 3 | 3 | 0 | 0 | 0 | DOC-467 to DOC-469 |
| 49 | 0 | 0 | 0 | 0 | 0 | (continuation rows only) |
| **All** | **474** | **467** | **2** | **5** | **0** | 469 register rows plus 5 proposed |

## Missing items

None. Every item the audit listed on every page has a register row that holds it.

## Merged items whose distinct idea is at risk, as proposed new rows

Each item below is present in the register, but only inside a figure row or a row marked `merge`.
The experiment register reads kinds and dispositions, so a caveat stored as part of a figure
description is likely to be dropped when the controls and confounds are assembled. The supervisor
can append these rows as they stand.

```json
{"id": "AUD-001", "page": 7, "section": "1.3 When is the gap exactly zero?", "kind": "caveat", "text": "The vectors a and b in the zero-gap conditions (a^T b = 0, or a^T b = c(u)) are score-space directions, not necessarily spatial pixel regions (note under the 'Disjoint concept directions' and 'Shared concept directions' figure).", "hypothesis": "", "math": "a = s_R - s_E,\\ b = s_B - s_E \\text{ are score vectors; } a^\\top b = 0 \\text{ is not a statement about pixel supports}", "experiment": "", "architecture": "", "control": "", "confound": "Objects drawn apart in the image read as evidence that the sampling gap is zero.", "literature": "", "already_investigated": "no", "disposition": "accept", "reason": "Held only inside figure row DOC-029. It governs how the per-pixel C_u maps of DOC-041 and DOC-042 may be read, so it belongs beside that diagnostic as a caveat of its own.", "related_ids": ["DOC-029", "DOC-041", "DOC-042"], "image_checked": true}
{"id": "AUD-002", "page": 39, "section": "7.8 Define the sample-efficiency claim quantitatively", "kind": "control", "text": "The target performance T used in N*_method(T) and eta(T) must be prespecified, and both methods must attain the same prespecified performance and quality requirements (caption of the illustrative joint-data efficiency calculator).", "hypothesis": "", "math": "N^*_{method}(T) = \\min\\{N : M_{method}(N) \\ge T\\},\\ T \\text{ fixed before the scaling results are read}", "experiment": "", "architecture": "", "control": "T and the quality requirements written down before the 50 to 1,000 scene results exist.", "confound": "A target chosen after the curves are seen can manufacture any efficiency ratio.", "literature": "", "already_investigated": "no: HIST-MIN-JOINT (queued) names sizes and baselines but no target T", "disposition": "accept", "reason": "Held only inside figure row DOC-337; DOC-335 defines T without saying it is prespecified. This is the pre-registration requirement on the paper's central number.", "related_ids": ["DOC-335", "DOC-336", "DOC-337", "DOC-339"], "image_checked": true}
{"id": "AUD-003", "page": 33, "section": "7.2 Learn repeated local interactions from every joint image", "kind": "caveat", "text": "Counting candidate pair relationships (for example 100 scenes x 9 pairs = 900, 360 interacting at an assumed 40%) is a supervision-count illustration, not a statistical effective sample size: relationships within the same image are correlated, and the true contact rate must be measured.", "hypothesis": "", "math": "", "experiment": "Measure the per-pair contact rate in the joint training scenes before using N_contact as a predictor.", "architecture": "", "control": "", "confound": "Pairs from one scene treated as independent observations, inflating the apparent amount of interaction supervision.", "literature": "", "already_investigated": "no", "disposition": "accept", "reason": "Held only inside figure row DOC-282. It constrains the analysis in DOC-283 and DOC-284, where N_contact is proposed as the variable that predicts performance.", "related_ids": ["DOC-281", "DOC-282", "DOC-283", "DOC-284"], "image_checked": true}
{"id": "AUD-004", "page": 15, "section": "2.6 What about the classifier-weighted FKC experiment?", "kind": "caveat", "text": "Twisted SMC is materially different from gradient guidance, but it still depends on a useful proposal and a target-ratio estimate.", "hypothesis": "", "math": "", "experiment": "", "architecture": "", "control": "", "confound": "", "literature": "Wu et al., NeurIPS 2023 [6]", "already_investigated": "partly: HIST-P1-bk running on top of HIST-P1-bj's proposal", "disposition": "accept", "reason": "Held only inside DOC-107, a claim row marked merge. It is the reason the earlier guidance failures neither predict nor excuse a P1-bk failure, so it should survive the merge as a caveat on P1-bk.", "related_ids": ["DOC-104", "DOC-106", "DOC-107", "DOC-108"], "image_checked": true}
{"id": "AUD-005", "page": 24, "section": "5.3 I would remove the word 'ceiling' from the independent expert count result", "kind": "caveat", "text": "The counts in 'Independent counting versus corrected composition' (independent experts 411, best composed 442, best composed with 4 tries 514, count-adapted experts 527) come from protocols with different compute budgets and are not all directly comparable.", "hypothesis": "", "math": "", "experiment": "", "architecture": "", "control": "Read the experts alone and the composed versions with the same counter.", "confound": "Different compute budgets and, per the history, different counters: 411 and 527 are blob-counter reads, 442 and 514 are blind reads.", "literature": "", "already_investigated": "yes: HIST-COUNTER-blob-vs-learned shows the blob counter undercounts at three objects; HIST-P1-bh reads the original experts at 569 of 626 by the learned counter (blob 411)", "disposition": "accept", "reason": "Held only inside figure row DOC-186. The history makes the incomparability larger than the document says, and it bears directly on DOC-185 and DOC-187.", "related_ids": ["DOC-185", "DOC-186", "DOC-187"], "image_checked": true}
```

## Distortions, with the correct reading

| Row | What the row says | What the page says |
|---|---|---|
| DOC-445 | page 45 | page 45 to 46. The citation and status line ("Liang et al., NeurIPS 2024; Favero et al., ICML 2025. Already planned, low-data results outstanding.") is at the top of page 46. |
| DOC-360 | hypothesis field: "In log-intensity space, superimposed findings add, so a plain sum of experts may be near-exact for superimposition (Level 2) there." | Page 41 says only that in an ideal log-attenuation representation independent contributions can be approximately additive, and qualifies it at once (scatter, image processing, anatomical distortion, overlapping tissues, biological change). The plain-sum consequence is the extractor's inference; mark it as such or drop it. |

Two kind labels are loose without changing coverage: DOC-300 is labelled a proposed experiment, but
the page says noise resampling is already part of diffusion training and is not a new scene (a
caveat); DOC-024 is labelled a hypothesis, but the page presents it as following from the
derivation. Three history fields cite the wrong run: DOC-008, DOC-009 and DOC-318 credit the
1,500, 3,000 and 7,274 scene measurements to P1-f, which the history records as abandoned ("first
attempt invalid; rerun read as P1-ba"); the measured curve is HIST-P1-ba-curve (counts 213, 301,
299 at the three sizes).

No number, equation or literature citation in the register was found to differ from the page.

## Sample check

62 rows drawn at random: DOC-001, 019, 020, 023, 036, 044, 048, 057, 062, 065, 067, 068, 078,
086, 090, 095, 129, 135, 138, 139, 142, 152, 153, 158, 159, 167, 169, 187, 202, 214, 217, 218, 221,
226, 231, 237, 265, 269, 275, 279, 286, 288, 295, 296, 306, 325, 329, 349, 354, 380, 384, 388, 392,
407, 435, 437, 445, 451, 458, 459, 465, 469.

| What was checked | Errors in 62 | Rate | Rows |
|---|---|---|---|
| Text, equations and numbers against the page | 0 | 0% | |
| Page number | 1 | 1.6% | DOC-445 |
| Figure description against the page image (DOC-138, 349, 392) | 0 | 0% | |
| History field wrong | 2 | 3.2% | DOC-078 (a nonzero exact gap exists, see H2), DOC-139 (P1-a tried a hard band, see H7) |
| History field incomplete but not wrong | 1 | 1.6% | DOC-152 (misses HIST-FR and HIST-TOY-G1, see H8) |

The full read agrees with the sample: across all 469 rows the extraction itself is close to exact
(2 distortions, 0 numeric errors), and the weak field is the history.

## History corrections

Each correction names the rows, the history row that changes them, and what the field should say.
"Status change" means the `no`, `partly` or `yes` value itself should move; "evidence addition"
means the value stands but the evidence list misses a run that bears on it.

**H1. Runs below 1,500 joint scenes exist (status change).** Rows DOC-003, 008, 009, 227, 272,
280, 318, 323, 416, 432, 445, 453, 460 say no run below 1,500 scenes exists. The history has:
HIST-MA-197 (197 touching scenes: 376 of 626 with red meeting blue, automatic read; held-out loss
best at update 2,750, so a few hundred scenes overfit), HIST-MA-384 (384 joint scenes, width 96,
4,000 updates: 303 of 626), HIST-P1-aa (756 scenes per training regime), HIST-TOY-A-curve (squares
toy, 16 to 11,329 joint scenes: 0.145 clean touching pairs at 16, 0.609 at 256, 0.797 at 1,024)
and HIST-HARD-curve (harder toy, 256 to 4,096 scenes). None uses the current recipe, none reads
counts on CLEVR, and none trains a joint model at the same size, so the minimum-joint-set
experiment (HIST-MIN-JOINT, queued) is still the decisive one. The fields should read "partly",
and the overfitting at 197 scenes belongs in the design of HIST-MIN-JOINT (training length per
size).

**H2. An exactly computed nonzero sampling gap exists (status change).** Rows DOC-073, 075, 076,
078, 403, 423 say no nonzero-gap analytical benchmark exists. HIST-P1-bg computes the product and
joint denoisers in closed form on the squares toy; with the empty model's width at twice the
experts' (v = 2s) the sampling gap and the interaction each exceed the correction and cancel, so
the sampling gap there is nonzero and known exactly. HIST-HARD-curve's rung 0 also gives the exact
joint and exact plain sum (clean touching pairs 1.000 against 0.039) on the harder toy. What is
missing is Feynman-Kac run against either target. The fields should read "partly: an exact
nonzero-gap target exists (P1-bg at v = 2s); FKC not validated on it". This makes the
document's very-high-priority positive control cheap to start.

**H3. P1-bh has finished (status change).** Rows DOC-002, 016, 017, 018, 171, 184, 188, 189, 198
treat P1-bh as queued or as an aim. HIST-P1-bh (succeeded): with count-adapted experts and the best
of 8 starting noises picked per expert, the experts alone count both colours right on 574 of 626
(blob counter); composed through the centre-head correction the counts are 336 to 349 (blob) or
394 to 385 (learned counter); the history records "the count problem is in the composition, about
175 seeds lost; the experts-cap-the-counts reading is withdrawn". DOC-171 and DOC-184 should move
to "yes" (perfect experts are not sufficient, measured on CLEVR). DOC-189's confound (seed-matched
reads do not share a layout) now applies to a finished headline result, not a planned one, and
HIST-SPLIT-failure (178 of 327 Method A count misses on seeds where both experts alone are right)
is an earlier read with the same confound.

**H4. P1-bl has finished (status change).** Rows DOC-016, 017, 018, 263, 425 treat P1-bl as
running. HIST-P1-bl (succeeded): the learned counter finds objects in 0 of 256 empty-expert draws;
mean absolute difference draw against true render 4.245 grey levels against 4.19 for true against
true. The empty-model check is done at the level of draws; the analytically controlled background
in DOC-263 is still open.

**H5. The 411 expert count is a blob-counter reading (qualifies `yes` rows).** Rows DOC-171,
179, 185, 186, 187, 192. HIST-COUNTER-blob-vs-learned shows the blob counter undercounts at three
objects (learned counter keeps 1,339 and 1,316 drawings at count 3, blob 966 and 913), and
HIST-P1-bh reads the original experts at 569 of 626 by the learned counter, against 411 by blob;
the adapters move the learned read from 569 to 566. So DOC-179's "independent counting improved
from 411 to 527" is mostly the counter, DOC-185's evidence ("442 and 514 already exceed the
experts' 411") does not hold under the learned counter, and DOC-187's "standalone expert counting
reference" must name its counter. The document's argument (a correction can in principle add an
object; layout repair does) still stands; its numerical illustration does not.

**H6. Compute has been measured for the joint-model rival (status change).** Rows DOC-241, 242,
243, 246, 248, 251, 431. HIST-P1-p records training compute (joint model 6.4 GPU hours against
5.95 for the correction) and network calls per picture (66.5 for the joint model against 332.6
for the best version, about 0.2), and HIST-BESTN-price prices best of N. DOC-242, 243, 246 and
248 should move from "no" to "partly"; the full breakdown the document asks for (counter calls,
preview calls, peak memory, expert pretraining cost) is still missing.

**H7. A hard contact mask with a halo was tried (status change).** DOC-139 (contact, halo and
global masks) says "no". HIST-P1-a gated the correction to the overlap of grown masks plus W = 0, 2
or 5 pixels: counts right 225 at W = 5 against 295 with the correction everywhere, failed; the
history blames the gate's geometry (shared starting noise makes lone objects overlap, so whole
objects fall outside the band). HIST-TOY-L1 weighted the loss on the contact band and occlusion
edge with no effect (0.664 against 0.652). This is the hard-mask failure the document predicts;
the soft, noise-dependent three-part version remains untried. Field: "partly".

**H8. Expert intermediate features were used before, in guidance heads (evidence addition).**
Rows DOC-152, 153, 157, 158, 164, 325, 410, 429, 447 cite only the toy's Method D. HIST-FR trained a
contact head on the frozen experts' decoder features from 64 joint renders on CLEVR (1 of 96
against 2 for the region sampler, failed, diagnosed as upstream of the push); HIST-TOY-G1 trained
a scalar head on the experts' features with the denoising loss (0.766 clean touching pairs, 0.965
with a corrector); HIST-M10-checkers read the experts' denoised maps (failed). None is a multiscale
fusion correction, so "partly" stands.

**H9. Object loss and overlap have been measured (status change for DOC-193).** Rows DOC-171,
174, 176, 193. HIST-SPLIT-failure splits Method A's count misses by whether both experts alone
were right (178 of 327 misses made by composing: 104 too few, 59 too many, 15 one of each);
HIST-SPLIT-overlap shows blind both-right falls by about 0.18 from small to large overlap of the
two lone pictures in every version (overlap and count move together, so not a clean comparison);
HIST-METRICS-extra measures per-object survival (0.882 Method A twice per step, 0.874 joint model,
0.784 paste). DOC-193 (does composition lose an object both experts drew) should move from "no" to
"partly"; DOC-174 (collision) gains SPLIT-overlap as evidence.

**H10. Blind readers have been checked against renders (status change).** DOC-270 says "no".
HIST-FR mixed 76 real renders into the blind sheet and the readers got 68 right; HIST-BT1 included
the same 76 real scenes; HIST-P1-aq used 126 repeated anchors (0.976 agreement, which measures
consistency, not correctness). There is no human validation and no deliberately difficult subset,
so "partly".

**H11. Smaller evidence additions.** DOC-128 (one pairwise function across object counts): add
HIST-P1-q (correction trained on equal counts and asked for unequal ones: 385 against paste 611),
HIST-P1-s and HIST-P1-ak. DOC-136 (constrained beats capacity): add HIST-P1-k, HIST-P1-ae and
HIST-P1-au, three capacity increases with no gain. DOC-266 (fresh confirmation set): add
HIST-D3-blind (192 fresh check-set seeds) and note HIST-P1-h never ran. DOC-107 (guidance
unsuccessful): true on CLEVR (HIST-CLEVR-B, CLEVR-C, FR, the PUSH runs), not on the squares toy,
where HIST-TOY-G1 and TOY-G3 worked. DOC-053 and DOC-055 (product existence, regularised product):
HIST-P1-bg built a normalisable product from Gaussian-mixture experts on the toy only, so "partly
(toy)". DOC-232 and DOC-235 (training against sampling inputs): no direct measurement exists, but
HIST-P1-ab and HIST-P1-ac (the correction run on changed expert inputs; retraining it made counts
worse, 169 against 216, unexplained) are the nearest evidence and belong in the design.

**Rows touched.** About 60 rows gain evidence; the status value itself should change on DOC-003,
008, 073, 075, 076, 078, 139, 171, 184, 193, 242, 243, 246, 248, 270, 272, 280, 403, 416, 423,
425, 432, 445, 453, 460 (from `no` or a stale `partly` to `partly` or `yes`), and the `yes` on
DOC-179 and DOC-185 needs the counter qualification in H5. The summary in STATE.md ("271 new to
the project, 144 partly done, 53 done") therefore overstates what is new by roughly twenty rows.

## Verdict

**Coverage is complete enough to build the experiment register on.** No item in the 49 pages is
missing, and the extraction is faithful: no number, equation or citation differs from the page,
two rows need a page or wording fix, and the 62-row sample has a 1.6% fidelity error rate (one page
range).

Three things should be done first, in this order.

1. Append `AUD-001` to `AUD-005`, so the five caveats reach the confound matrix and the
   pre-registration of the efficiency ratio (above all `AUD-002`, the prespecified target T, and
   `AUD-005`, the counter mismatch behind 411).
2. Correct the history field per H1 to H10 before using the register's new-against-done split to
   rank experiments. The corrections that change priorities are H1 (low-data runs exist and
   overfit at 197 scenes), H2 (the nonzero-gap positive control can start from P1-bg at v = 2s
   without building a new toy), H3 and H5 (the experts are not the count bottleneck, and 411 is a
   blob reading), and H6 (the compute ratio is measured for the rival).
3. Fix DOC-445's page, mark DOC-360's plain-sum sentence as the extractor's inference, and replace
   P1-f with P1-ba-curve in DOC-008, 009 and 318.
