# 🧪 Paper 1 widened: four setups and a comparison with DCFM

**Running order step 79. Status: planned.** Nothing here starts until the CLEVR core is frozen: the
inductive-bias screens land by about midday 3 December 2026, then the seeded runs and their blind count
about 4 to 5 December.

**What this plan does, in one line.** Show that a learned correction trained on a few seen combinations
carries over to unseen ones in four setups, and put a number beside DCFM's printed one on the one setup
where DCFM printed a number (Colored MNIST), then extend the same test to chest X-rays.

## Recommended prompt (after this plan completes)

```
/sync-plan-tree @plans/paper-1-clevr-touching/plans/02-widen-to-four-setups-and-dcfm.md: <one line on which setups ran and what each read>
```

## Position in the plan tree

| Step | Plan | What it does |
|------|------|-------------|
| Before | [Paper 1 setup](01-setup.md), then the CLEVR core runs recorded on [the setup supervisor page](../../../artifacts/notes/progress/setup/supervisor.md#the-first-runs) | The code, then the CLEVR result this plan widens |
| **Current** | **Paper 1 widened (this plan)** | **Colored MNIST against DCFM, three further setups, the margins in code, the X-ray extension** |
| Next | none written yet | The paper's results section; what is left goes to Paper 3, listed [below](#what-moves-to-paper-3) |

The approved sketch this plan was written from is [the Paper 1 widening sketch](../../paper-1-scope-with-dcfm-and-xray.md).

## Table of contents

- [Words this uses](#words-this-uses)
- [Quick context: where you are](#quick-context-where-you-are)
- [Considerations](#considerations)
- [Environment Facts This Plan Depends On](#environment-facts-this-plan-depends-on)
- [The claim](#the-claim)
- [Why this plan exists](#why-this-plan-exists)
- [What happens (visual)](#what-happens-visual)
- [Description: the axes, the four steps and their criteria](#description-the-axes-the-four-steps-and-their-criteria)
- [What each method was allowed to see](#what-each-method-was-allowed-to-see)
- [Purpose and goal](#purpose-and-goal)
- [Tasks](#tasks), steps for Claude
- [Instructions](#instructions), steps for the owner
- [What has to pass before this runs](#what-has-to-pass-before-this-runs)
- [Outputs / Figures / Deliverables](#outputs--figures--deliverables)
- [What moves to Paper 3](#what-moves-to-paper-3)
- [Still open](#still-open)
- [Orchestration](#orchestration-keeping-catalogs-and-plan-files-in-sync)
- [References](#references)
- [Next step](#next-step)
- [Error Matrix](#error-matrix)

## Words this uses

Navigation: 📋 [TOC](#table-of-contents) | [Next](#quick-context-where-you-are) ➡️

**DCFM** is Morshed and Boddeti's method (arXiv 2606.10153, ICML 2026), the published work nearest Paper 1.
It trains models on separate **data holders** (DCFM calls them clients or silos), each holding its own
images, and asks for attribute combinations no holder saw. Its code is not public, so its rows in this plan
are its printed numbers only.

**Colored MNIST** is MNIST digits painted in one of ten colours: 10 digits by 10 colours, 100
combinations. DCFM's version spreads half of them (50) over 10 data holders (p. 6).

**A seen combination** is one the correction or the joint model trained on. **An unseen combination** is
one neither trained on and both are asked for at test time.

**A finished expert** is a model trained once on its own data and then only composed while sampling, never
retrained. Paper 1's experts are finished experts: one model per attribute (for CLEVR, the red-object
expert and the blue-object expert).

**Our correction** is Paper 1's learned correction: a small network that reads the finished experts'
outputs while sampling and adds a term trained on joint images of the seen combinations, with no
distillation. Its exact recipe is whatever the CLEVR core freeze names. The provisional main recipe on
2 December 2026 is the version that scored 442 of 626 blind on CLEVR, run as best of 4 (514 of 626, at 4.2
times the single-try compute).

**The CLEVR core freeze** is the owner naming the recipe after the inductive-bias screens and the seeded
runs' blind count. Every setup here uses that frozen recipe and changes only the data.

**The joint model** is one generator of the same size trained directly on the same joint images our
correction trained on, conditioned on both attributes. In the X-ray step it is trained on real films that
show both findings.

**The plain product** is the finished experts composed with no correction. It is the floor every
correction is read against (on CLEVR it drew red meeting blue on 0 of 626 cases).

**Both attributes present** is the share of generated pictures in which an automatic reader finds both
asked attributes (for Colored MNIST, the asked digit and the asked colour), on a 0 to 1 scale. DCFM prints
no such number.

**Contact** is the share of pictures where the two asked objects touch, read as on CLEVR (red within 1 pixel
of blue).

**Novel FID** is DCFM's Fréchet Inception distance on unseen combinations: a distance between the features
of generated and real images, lower is better. DCFM-A prints 11.41 on the IID split; the finished-expert
baseline Decentralized Diffusion Models prints 25.19 (Table 1, p. 7).

**The transfer ratio** is a method's score on unseen combinations divided by its score on seen ones. The
CLEVR experiment that trained on 1 red and 1 blue only and read the other 8 count pairs reached 0.946 for
contact.

## Quick context: where you are

Navigation: ⬅️ [Words this uses](#words-this-uses) | 📋 [TOC](#table-of-contents) | [Next](#considerations) ➡️

**The experiment.** Train our correction on seen combinations only, score it on unseen ones, in four
setups and then on chest X-rays, beside the joint model and, on Colored MNIST, beside DCFM's printed
numbers.

**The hypothesis.** The correction learns how two attributes meet (contact, both present) as a rule that
carries over to combinations it never saw. If true, the unseen score stays near the seen score in every
setup. If false, the unseen score drops toward the plain product's. The reason to expect it: on CLEVR the
contact rule carried over (ratio 0.946 against a bar of 0.9), while counting did not (counts right on 0 of
256 cases at 3 red and 3 blue for the correction trained on 1 and 1 only), so this plan tests contact and
both-present and claims nothing about counting.

**What is already known.** On CLEVR, the best version scored 442 of 626 blind, and 514 of 626 as best of 4.
The X-ray session's first two results: the nodule detector's score did not measurably drop on films that
also show an effusion (frozen-feature detector, gap +0.008 with interval −0.036 to +0.051, inconclusive),
and the fine-tuned nodule detector missed its bar (overall AUC 0.693 against 0.75), so the nodule pair moves
to Paper 3.

**This plan's job.** Turn "it works on CLEVR" into "it works on four setups, and on Colored MNIST it sits
beside DCFM's printed number", with every bar in code before any run.

**Associated material.** [The DCFM experiment list](../../../artifacts/notes/progress/gaps/04-exploiting-dcfm.md)
(eight DCFM limits and five experiments, cheapest first), [the Paper 1 against DCFM design](../../../artifacts/notes/progress/gaps/hld-paper-1-against-dcfm/README.md),
[Paper 1's evaluation plan](../../../artifacts/notes/progress/targets/paper-1-evaluation-plan.md#chest-x-ray-measures)
(the X-ray measures), and [the two-digit MNIST results](../../../2-classifier-guidance/artifacts/results/can-two-digits-compose-on-mnist/README.md).

## Considerations

Navigation: ⬅️ [Quick context](#quick-context-where-you-are) | 📋 [TOC](#table-of-contents) | [Next](#environment-facts-this-plan-depends-on) ➡️

**Cost and what each step buys.** Every cost is inferred from two measured numbers: one 64-pixel EDM2 xs
expert trained on 2,000,896 images in 77 minutes on one RTX PRO 6000 Blackwell card, and our correction's
smoke at 0.16 seconds an update (48,000 updates is about 2.1 hours).

| Step | Cost | Buys |
|---|---|---|
| 1. Colored MNIST against DCFM | about 4 to 7 GPU-hours: two attribute experts at up to 1.3 each, the correction about 2.1, the joint model up to 1.3, sampling and scoring under 1 | review questions 1 to 3; the paper's one table with a rival number |
| 2. Three further setups | about 8 to 15 GPU-hours in all: CLEVR reuses its experts; two-digit MNIST and the squares-with-circles toy need new ones | review questions 4 to 6; the breadth figure |
| 3. Margins in code | none, session time | every "comparable" and "better than" sentence in the paper |
| 4. X-ray extension | not costed: no X-ray generator has been trained here, and the smoke in task 17 prices it | review questions 7 to 9; the X-ray figure |

Each of steps 1, 2 and 4 is over 3 GPU-hours, so each needs the owner's yes
([instruction 6](#6-settle-the-two-risks-and-the-open-definitions), [instruction 18](#18-say-go-or-stop-on-the-x-ray-training)).

**Run kinds.** Our correction's runs test the hypothesis: they are seen to the end and only their bars may
move this plan. The joint model is a baseline: it is frozen the moment it lands and never tuned after our
number is known. DCFM's rows are printed numbers only.

**Equal compute.** Our correction and the joint model get the same number of tries per picture in every
setup. If the frozen recipe is best of 4, the joint model is also read as best of 4, and single-try numbers
are printed beside both.

**Tracking.** W&B project `prime_lab/poe-repair-animals-compose`, run names starting `paper1-wide-`. Large
outputs under `/datasets/mmolefe/poe_repair_min/paper1/wide/`, small outputs copied to
`outputs/paper1/<run-name>/` for `scripts/cluster.sh pull`.

**Known issues.** See the [Error Matrix](#error-matrix).

## Environment Facts This Plan Depends On

Navigation: ⬅️ [Considerations](#considerations) | 📋 [TOC](#table-of-contents) | [Next](#the-claim) ➡️

<details>
<summary>The facts the runs must respect, and the four the environment folder does not cover</summary>

| Fact | Where it is recorded |
|---|---|
| Every job script uses `/home-mscluster/mmolefe/miniforge3/envs/co3/bin/python` (or `co3_bw` on the Blackwell nodes `mscluster110` to `112`), a disk guard on the `/datasets` folder it writes to, and a GPU-visibility guard | [the environment overview](../../../environment/overview.md#compute--runtime), [the execution protocol](../../../environment/hpc/execution-protocol.md), [CLEVR rendering and EDM2](../../../environment/clevr-and-edm2.md#edm2) |
| GPU work launches through `sbatch` inside the caps of one `biggpu` job and six `bigbatch` jobs; a denied submission waits | [the environment overview](../../../environment/overview.md#execution-model) |
| The `bigbatch` exclude list, passed whole on the `sbatch` line | [the node table](../../../environment/hpc/nodes.md#partitions) |
| Checkpoints and pictures go to `/datasets/mmolefe/poe_repair_min/` only | [the storage page](../../../environment/storage.md) |
| MNIST's four raw files are at `/datasets/mmolefe/raw/mnist/` | [the storage page](../../../environment/storage.md#access-paths) |
| EDM2's checkout, memory limit and training rate (6.82 seconds per thousand images on an RTX 3090) | [CLEVR rendering and EDM2](../../../environment/clevr-and-edm2.md#edm2) |
| The CLEVR red, blue and empty-scene models and their hashes | [CLEVR rendering and EDM2](../../../environment/clevr-and-edm2.md#the-colour-experts-model-files) |
| `scripts/cluster.sh pull <path>` reads the cluster checkout | the repository `CLAUDE.md`, "Two checkouts, one launch path" |
| **Missing: FID tooling.** The `co3` environment has none of `pytorch_fid`, `cleanfid`, `torch_fidelity` or `torchmetrics` (import check, 2 December 2026), and no page says where Inception weights live for an offline node | not recorded; task 3 settles it |
| **Missing: the NIH ChestX-ray14 location.** The files are at `/datasets/mmolefe/data/nih/` (`Data_Entry_2017.csv`, `test_list.txt`, `images_001` onward), named only as a constant in `scripts/xray_detector_gap/score_gap.py` | not recorded; task 15 asks for an environment entry |
| **Missing: any X-ray generator** (architecture, resolution, memory, rate) | not recorded; task 17 measures it |
| **Missing: the squares-with-circles toy's code and where it runs.** The red and blue squares toy ran on the laptop and its results folder is not in this checkout | not recorded; [instruction 6.3](#6-settle-the-two-risks-and-the-open-definitions) |

</details>

## The claim

Navigation: ⬅️ [Environment facts](#environment-facts-this-plan-depends-on) | 📋 [TOC](#table-of-contents) | [Next](#why-this-plan-exists) ➡️

**Two finished image models, composed with a learned correction and no distillation, draw combinations
that neither model's data held together, in four setups; on Colored MNIST the result sits beside DCFM's
printed novel-combination FID of 11.41 under a stated match of protocol and of what each method saw.** The
claim is algorithmic. No theorem is claimed.

**Why this matters right now.** One setup is a demonstration and a reviewer reads it as a special case. The
four setups and the one printed rival number are what lets the paper say the correction carries over.

## Why this plan exists

Navigation: ⬅️ [The claim](#the-claim) | 📋 [TOC](#table-of-contents) | [Next](#what-happens-visual) ➡️

**The gap.** Paper 1 has one setup (CLEVR) and no rival number. DCFM is the nearest published work, and its
Colored MNIST table is the only place a rival number exists.

**The approach.** Freeze the CLEVR recipe, change only the data, and fix every bar in code before the first
run.

**Key points.**

1. Colored MNIST comes first because it is the only setup where the paper can say "better than". Its two
   risks are settled before it runs: the FID protocol, and what each method was allowed to see.
2. The three further setups test contact and both-present, chosen because counting did not carry over on
   CLEVR.
3. "Comparable" is a word the paper will use often, so its margin is a constant in code before any number
   exists, as `scripts/xray_detector_gap/score_gap.py` does for its bars.
4. The X-ray step waits on two checks with their own bars: a scorer that can find both findings, and a
   generator that trains on about 611 films.

## What happens (visual)

Navigation: ⬅️ [Why this plan exists](#why-this-plan-exists) | 📋 [TOC](#table-of-contents) | [Next](#description-the-axes-the-four-steps-and-their-criteria) ➡️

```mermaid
flowchart TD
  G{"1. Owner: the CLEVR core is frozen, go"} --> R["2. Review file with the questions"]
  R --> F["3. FID protocol against DCFM's"]
  R --> S["4. What each method was allowed to see"]
  F --> B["5. Margins and bars in code"]
  S --> B
  B --> O{"6. Owner: FID route, the seeing table, squares-with-circles, go"}
  O --> C["7 to 9. Colored MNIST: build, train, score"]
  C --> OC{"10. Owner reads Colored MNIST"}
  OC --> T["11 to 13. CLEVR, two-digit MNIST, squares with circles"]
  T --> OT{"14. Owner reads the three setups"}
  O --> X1["15 to 17. X-ray: split, scorer bar, generator smoke"]
  X1 --> OX{"18. Owner: go or stop on X-ray training"}
  OX --> X2["19. X-ray experts, correction, joint model"]
  X2 --> OX2{"20. Owner reads the X-ray result"}
```

## Description: the axes, the four steps and their criteria

Navigation: ⬅️ [What happens](#what-happens-visual) | 📋 [TOC](#table-of-contents) | [Next](#what-each-method-was-allowed-to-see) ➡️

### The axes

| Axis | Values | Varies in |
|---|---|---|
| Setup | Colored MNIST; CLEVR; two-digit MNIST; blue squares with red circles; chest X-ray (cardiomegaly with effusion) | the data |
| Combination | seen; unseen | the evaluation |
| Method | our correction; the joint model; DCFM's printed numbers (Colored MNIST and X-ray only); the plain product as the floor | the model |

One experiment is one (setup, combination, method) cell. Training choices and scoring choices are separate:
each trained model is scored on both seen and unseen combinations without retraining.

**The cells that carry the science** are three: Colored MNIST, unseen, our correction against DCFM-A's 11.41
and against the joint model; CLEVR, unseen, our correction against the joint model; X-ray, our correction
against the joint model trained on real joint films. The rest (seen cells, two-digit MNIST, squares with
circles) is breadth.

**Mixed comparisons.** Our correction against DCFM differs on more than one axis (the method, the split's
random draw, and what each method saw), so it is marked mixed wherever it appears, and the paper reads each
side on its own unless tasks 3 and 4 match the protocol and the seeing rules.

### Step 1. Colored MNIST against DCFM

Rebuild DCFM's Colored MNIST (10 digits by 10 colours, 50 of 100 combinations seen, spread over 10 data
holders, IID split). Train our correction on the seen combinations only and score only the unseen ones. DCFM's
split draw is not published, so the split is partly matched and says so.

**Criterion, both attributes present** (the headline if the FID protocol cannot be matched). On the 50
unseen combinations, our correction's transfer ratio (unseen over seen) of at least 0.9 supports the claim,
below 0.7 is a null, and between is inconclusive. The gain over the plain product on unseen combinations
must also reach `MIN_GAIN_OVER_PRODUCT`, a constant fixed in code by [task 5](#5-fix-the-margins-and-bars-in-code)
before the run. Against the joint model, "better than" needs a one-sided exact McNemar p below 0.05 on paired
samples; "comparable" uses the margin from task 5.

**Criterion, novel FID** (only if [task 3](#3-settle-the-fid-protocol-against-dcfms) matches the protocol).
Our novel FID below 11.41 on each of 3 sampling seeds supports "better than DCFM-A". At or above 25.19 means
no better than finished experts without retraining. Between the two is reported as between, with no "better
than" sentence. If the protocol cannot be matched, FID is printed as partly matched and the paper leads
with both attributes present.

**Prediction.** Transfer ratio 0.85 to 0.95; novel FID unknown, since no digit-and-colour run exists here.

### Step 2. The three further setups

CLEVR scenes, two-digit MNIST, and blue squares with red circles, each with its own seen and unseen split
fixed by [task 11](#11-build-the-three-setups-data-and-splits). CLEVR's default split is the one already run:
train on 1 red and 1 blue, read the other 8 count pairs. Two-digit MNIST's default is half the 100 digit pairs
seen. The squares-with-circles combination is defined by the owner at [instruction 6.3](#6-settle-the-two-risks-and-the-open-definitions).
Each shows breadth and carries no rival number.

**Criterion, per setup.** On unseen combinations, contact (CLEVR, squares with circles) and both attributes
present (all three): transfer ratio at least 0.9 supports, below 0.7 is a null, between is inconclusive.
Against the joint model, "comparable" uses the per-setup margin fixed in code by task 5. Counts right are
printed and claim nothing.

**Prediction.** CLEVR contact ratio near the 0.946 already measured; two-digit MNIST both-present ratio at
least 0.9, since the composed digit models drew 1,200 of 1,280 held-out pairs when each worked on its own
half; squares with circles unknown.

### Step 3. A margin for "comparable", fixed before any run

Every threshold sits in `2-classifier-guidance/scripts/paper1/paper1_wide_bars.py` and is committed before
the first run of steps 1, 2 or 4. The rule for "comparable", fixed now: our correction is comparable to the
joint model when a one-sided exact test shows it is not worse by more than the margin (p below 0.05), and the
margin for each setup is twice the automatic reader's error rate on real held-out images of that setup,
measured before any generated picture is scored, and never below 0.05.

**Criterion.** This step fails if any run of steps 1, 2 or 4 was launched at a commit older than the bars
file's. A run that did is reported as exploratory only, and its setup is run again.

### Step 4. The X-ray extension

A joint model trained on real films that show both cardiomegaly and effusion, against two single-finding
experts composed with our correction. Cardiomegaly with effusion is the pair because both are large findings
that detectors usually find well (not yet measured here), unless the X-ray session's research says otherwise.
NIH ChestX-ray14 has 1,063 films with both findings (679 patients); 452 are on the official test list, which
leaves 611 films from 479 patients to train on (counted from `Data_Entry_2017.csv` and `test_list.txt`,
2 December 2026). That may be too few.

**Criterion.** Two gates with bars in code before training. (a) The scorer: each finding's AUC on the
official test list at least `XRAY_SCORER_MIN_AUC` (proposed 0.75, the bar the nodule detector was held to),
else stop. (b) The generator smoke: its bar is fixed in code by [task 17](#17-price-and-smoke-the-x-ray-generator)
before it trains, else stop. Then: the composed experts are comparable to the joint model if their
both-findings-present rate is not worse by more than the margin from task 5, by a one-sided exact test at p
below 0.05; worse by more than the margin is a null. DCFM's utility (under 0.25 for every method, read from
its Figure 9) is shown beside, with no "better than".

## What each method was allowed to see

Navigation: ⬅️ [Description](#description-the-axes-the-four-steps-and-their-criteria) | 📋 [TOC](#table-of-contents) | [Next](#purpose-and-goal) ➡️

DCFM composes models trained on different data holders. Ours composes one model per attribute. The paper
states exactly what each method saw, and [task 4](#4-state-what-each-method-was-allowed-to-see) completes this
table from DCFM's text and our code before Colored MNIST runs. Cells marked "to confirm" are not read yet.

| What it saw | DCFM-A (printed) | Our correction | The joint model |
|---|---|---|---|
| Images of unseen combinations | none | none | none |
| Images of seen combinations | each holder sees its own share of the 50; no holder's images leave it | the digit expert and the colour expert each train on all 50 seen combinations pooled; the correction trains on the same pooled images | the same pooled images |
| Labels | to confirm (p. 6 to p. 7) | each expert sees one attribute label; the correction sees both | both |
| Models exchanged or retrained | DCFM-A exchanges models between holders and retrains after the exchange (Table 1, p. 7) | none: the experts are finished, only the correction trains | n/a |
| Independence penalty | CoInD's, carried across holders | none | none |

**The asymmetry the paper must state.** Our correction and our experts see the seen combinations pooled in
one place, which DCFM's holders never do. DCFM retrains its experts after exchanging them, which ours never
do. Neither method sees an unseen combination. The owner chooses at [instruction 6.2](#6-settle-the-two-risks-and-the-open-definitions)
whether to add a matched variant where each expert and the correction see one holder's data only.

## Purpose and goal

Navigation: ⬅️ [What each method was allowed to see](#what-each-method-was-allowed-to-see) | 📋 [TOC](#table-of-contents) | [Next](#tasks) ➡️

**Purpose.** Give Paper 1 breadth (four setups) and one rival number (DCFM on Colored MNIST), each judged
against a bar in code.

**Goals.**

1. The two risks settled in writing before Colored MNIST runs.
2. The bars file committed before any run.
3. Colored MNIST, CLEVR, two-digit MNIST and squares with circles each answered supported, null or
   inconclusive on unseen combinations.
4. The X-ray step either run to its comparable read or stopped at one of its two gates, with the reason.

## Tasks

Navigation: ⬅️ [Purpose and goal](#purpose-and-goal) | 📋 [TOC](#table-of-contents) | [Next](#instructions) ➡️

**For Claude to execute.** No task launches a GPU job before [instruction 6](#6-settle-the-two-risks-and-the-open-definitions).

### 0. Check this plan before working from it

- [ ] **0.1** Paste: `/verify-plan @plans/paper-1-clevr-touching/plans/02-widen-to-four-setups-and-dcfm.md`.
  Done when the report is clean or its proposals are applied.
- [ ] **0.2** Paste: `/xref-pillar @plans/paper-1-clevr-touching/plans/02-widen-to-four-setups-and-dcfm.md`.
  Done when its proposed links are applied or there are none.

▶ **Next: [instruction 1](#1-confirm-the-clevr-core-is-frozen)**, the owner's go.

### 2. Write the review file with the questions

◀ **Needs: [instruction 1](#1-confirm-the-clevr-core-is-frozen)**, the frozen recipe named.

- [ ] **Write the verdict file** `plans/paper-1-clevr-touching/review/02-widen-to-four-setups-and-dcfm.md`
  to `~/.claude/REVIEW_FILE_SKELETON.md`, with the frozen recipe's name, an empty `## Runs` table and these
  questions, each with its bar from [the description](#description-the-axes-the-four-steps-and-their-criteria):
  (1) Colored MNIST both-present transfer ratio; (2) Colored MNIST novel FID against 11.41 and 25.19, or
  "partly matched"; (3) Colored MNIST against the joint model; (4 to 6) contact and both-present transfer
  ratio and comparability with the joint model for CLEVR, two-digit MNIST and squares with circles; (7) the
  X-ray scorer's AUC; (8) the X-ray generator smoke; (9) X-ray comparability.
  - **Done when:** the file exists, each question carries its bar and prediction, and no answer is filled.

▶ **Next: [task 3](#3-settle-the-fid-protocol-against-dcfms) and [task 4](#4-state-what-each-method-was-allowed-to-see)**, in either order.

### 3. Settle the FID protocol against DCFM's

- [ ] **Read DCFM (arXiv 2606.10153) pages 6 and 7 and every appendix page on evaluation**, and CoInD's public
  evaluation code (`github.com/sachit3022/compositional-generation`, whose independence penalty DCFM uses),
  and write `2-classifier-guidance/scripts/paper1/wide/fid_protocol.json` with one entry per field: the
  feature network and its weights, the feature layer, the image size and resizing, how grey or colour is fed,
  the number of generated samples per combination and in all, the reference set (which real images, which
  split, how many), and the FID implementation. Each entry is marked "printed, page N", "in CoInD's code,
  file and line", or "not printed".
  - Also record which FID package can be installed in `co3` and where its Inception weights would sit on an
    offline node, since none is installed now.
  - **Done when:** every field has a value or "not printed". The decision rule is fixed here: if the feature
    network, the sample count and the reference set are all printed or found in CoInD's code, FID is a
    headline measure beside 11.41; if any of the three is missing, the paper leads with both attributes
    present and prints FID as partly matched.

### 4. State what each method was allowed to see

- [ ] **Complete [the seeing table](#what-each-method-was-allowed-to-see)** in this plan from DCFM pages 3 to 7
  and our code, marking each cell read (with page) or inferred, and add a guard to the Colored MNIST data
  builder that stops if the correction's or the joint model's training set holds any unseen combination, and
  prints the count of images per combination and per holder.
  - **Done when:** no cell says "to confirm", and the guard is in the builder's source.

▶ **Next: [task 5](#5-fix-the-margins-and-bars-in-code)**.

### 5. Fix the margins and bars in code

◀ **Needs: [task 3](#3-settle-the-fid-protocol-against-dcfms)** (the sample count) and [task 4](#4-state-what-each-method-was-allowed-to-see).

- [ ] **Write `2-classifier-guidance/scripts/paper1/paper1_wide_bars.py`** holding every threshold this plan
  names: `TRANSFER_SUPPORT_RATIO = 0.9`, `TRANSFER_NULL_RATIO = 0.7`, `MIN_GAIN_OVER_PRODUCT` (its value set
  here, before any picture exists), `DCFM_A_NOVEL_FID = 11.41`, `DDM_NOVEL_FID = 25.19`, `FID_SEEDS = 3`, the
  sample counts from task 3, `MCNEMAR_P = 0.05`, the comparability rule (twice the reader's error on real
  held-out images, floor `COMPARABLE_MARGIN_FLOOR = 0.05`), `XRAY_SCORER_MIN_AUC`, and a reader that turns
  each setup's counts into supported, null or inconclusive.
  - Each setup's reader error is measured on real held-out images (for Colored MNIST, real test images of all
    100 combinations; these images train nothing) and written to `reader_error.json` beside the bars before
    any generated picture is scored.
  - **Done when:** `python3 -m py_compile` passes, the owner has read it ([instruction 6.4](#6-settle-the-two-risks-and-the-open-definitions)),
    and it is committed. Its commit hash goes in the review file.

▶ **Next: [instruction 6](#6-settle-the-two-risks-and-the-open-definitions)**.

### 7. Build Colored MNIST and its split

◀ **Needs: [instruction 6](#6-settle-the-two-risks-and-the-open-definitions)**, the go.

- [ ] **Write `2-classifier-guidance/scripts/paper1/wide/colored_mnist.py`**: MNIST from `/datasets/mmolefe/raw/mnist/`,
  painted in DCFM's ten colours (page 6; if the palette is not printed, the ten colours are fixed in the file
  and the table says so), 50 seen combinations over 10 holders by DCFM's IID description, the split's seed
  recorded, and the guard from task 4.
  - Output: `/datasets/mmolefe/poe_repair_min/paper1/wide/colored-mnist/` with `split.json`. Cost: CPU only.
  - **Done when:** the printout shows 50 seen and 50 unseen combinations, each digit and each colour seen at
    least once, and no unseen combination in any training list.

### 8. Train the Colored MNIST models

- [ ] **Train the digit expert, the colour expert, our correction (frozen recipe) and the joint model** on the
  seen combinations, each through `sbatch` with a 200-update smoke first, logging to W&B as
  `paper1-wide-cmnist-<model>`.
  - Cost: about 4 to 7 GPU-hours (inferred).
  - **Done when:** four checkpoints exist under `/datasets/mmolefe/poe_repair_min/paper1/wide/colored-mnist/models/`
    and each run is a row in the review file's `## Runs` table.

### 9. Sample and score Colored MNIST

- [ ] **Sample every method on seen and unseen combinations** at the sample counts in the bars file (the
  plain product, our correction and the joint model at equal tries), score both attributes present (a digit
  classifier trained on real MNIST, the colour read as the nearest of the ten colours from the foreground
  pixels) and novel FID by `fid_protocol.json`, log `wide/cmnist/both_present/{seen,unseen}` and
  `wide/cmnist/fid_novel` per method to W&B, save one picture grid per method (unseen combinations, one row
  per digit, one column per colour), and run the bars file's reader.
  - **Done when:** the reader prints supported, null or inconclusive for questions 1 to 3, and the grids are
    under `outputs/paper1/paper1-wide-cmnist-score/`.

▶ **Next: [instruction 10](#10-read-the-colored-mnist-result)**.

### 11. Build the three setups' data and splits

◀ **Needs: [instruction 10](#10-read-the-colored-mnist-result)** and [instruction 6.3](#6-settle-the-two-risks-and-the-open-definitions) (the squares-with-circles definition).

- [ ] **Write one `split.json` per setup** under `/datasets/mmolefe/poe_repair_min/paper1/wide/<setup>/`: CLEVR
  (seen: 1 red and 1 blue; unseen: the other 8 count pairs, the evaluation seeds 40,000 to 40,255 already
  used), two-digit MNIST (half the 100 digit pairs seen, drawn with a recorded seed), squares with circles (as
  defined at instruction 6.3), each with the guard that no unseen combination enters training.
  - **Done when:** each printout lists seen and unseen combinations and their image counts.

### 12. Train and sample the three setups

- [ ] **Train our correction (frozen recipe) and the joint model per setup** on the seen split (CLEVR reuses
  its red, blue and empty-scene experts; two-digit MNIST and squares with circles get new experts), then
  sample the plain product, our correction and the joint model on seen and unseen combinations at equal
  tries. Run names `paper1-wide-<setup>-<model>`.
  - Cost: about 8 to 15 GPU-hours in all (inferred).
  - **Done when:** every (setup, method, combination) cell has its pictures and each run is in the review
    file's `## Runs` table.

### 13. Score the three setups

- [ ] **Score contact and both attributes present** with each setup's automatic reader and, for the headline
  numbers, a blind round run the way the CLEVR core runs its blind count (fresh reviewer sessions shown only
  the sheet folder, never the key); log `wide/<setup>/contact/{seen,unseen}` and
  `wide/<setup>/both_present/{seen,unseen}`; run the bars file's reader.
  - **Done when:** the reader prints a verdict for questions 4 to 6.

▶ **Next: [instruction 14](#14-read-the-three-setups)**.

### 15. Split the X-ray films and record where they live

◀ **Needs: [instruction 6](#6-settle-the-two-risks-and-the-open-definitions)**; runs beside steps 1 and 2.

- [ ] **Confirm the pair with the X-ray session's research**, then write `xray_split.json`: the 611 training
  films with both findings (479 patients) and the 452 test-list films, split by patient so no patient is on
  both sides, plus the single-finding films each expert trains on. Ask for an environment entry recording
  `/datasets/mmolefe/data/nih/`.
  - **Done when:** the split prints the counts above and zero shared patients.

### 16. Build the both-findings scorer, bar first

- [ ] **Fix `XRAY_SCORER_MIN_AUC` in the bars file and commit it, then fine-tune** a cardiomegaly and effusion
  scorer on NIH training patients only, the way the nodule detector was trained
  (`/datasets/mmolefe/poe_repair_min/xray-paper1/detector-ft/` holds its setup).
  - **Done when:** each finding's AUC on the official test list is printed against the bar, and the scorer
    stops as written if either misses.

### 17. Price and smoke the X-ray generator

- [ ] **Fix the smoke's bar in the bars file and commit it**, then train one single-finding generator briefly
  on the training films, recording seconds per update, memory and the projected cost of the full step.
  - **Done when:** the smoke's verdict against its bar and the projected GPU-hours are in the review file.

▶ **Next: [instruction 18](#18-say-go-or-stop-on-the-x-ray-training)**.

### 19. Train and read the X-ray step

◀ **Needs: [instruction 18](#18-say-go-or-stop-on-the-x-ray-training)**, the go.

- [ ] **Train the cardiomegaly expert, the effusion expert, our correction on the 611 joint films, and the joint
  model on the same films**; sample each; score both findings present with the task 16 scorer; run the bars
  file's comparability reader; draw one sheet of real, joint-model and composed films side by side.
  - **Done when:** the reader prints a verdict for question 9.

▶ **Next: [instruction 20](#20-read-the-x-ray-result)**.

### Close out. Record what this plan taught

- [ ] Paste `/ingest-error-pattern --from-run-log @plans/paper-1-clevr-touching/plans/02-widen-to-four-setups-and-dcfm.md` after any red run.
- [ ] Paste `/sync-plan-tree @plans/paper-1-clevr-touching/plans/02-widen-to-four-setups-and-dcfm.md: <one line on what ran>`.

## Instructions

Navigation: ⬅️ [Tasks](#tasks) | 📋 [TOC](#table-of-contents) | [Next](#what-has-to-pass-before-this-runs) ➡️

**For the owner to follow.** These steps share the numbering above.

### 1. Confirm the CLEVR core is frozen

◀ **Needs:** the inductive-bias screens (about midday 3 December) and the seeded runs' blind count (about 4
to 5 December).

1.1 Open `artifacts/notes/progress/setup/supervisor.md` in VS Code and scroll to the newest Paper 1 entry
    above `## Final review`.
1.2 Check it names one recipe as frozen and gives its blind count on the 626 evaluation cases.
   - ✅ Tell Claude the recipe's name: "the CLEVR core is frozen at <recipe>, go on plan 02".
   - ❌ No recipe named yet: nothing in this plan starts.

▶ **Next: [task 2](#2-write-the-review-file-with-the-questions)**.

### 6. Settle the two risks and the open definitions

◀ **Needs: [tasks 3 to 5](#5-fix-the-margins-and-bars-in-code)** done.

6.1 **The FID route.** Open `2-classifier-guidance/scripts/paper1/wide/fid_protocol.json`. If the feature
    network, sample count and reference set are all filled, FID is a headline measure. If any says "not
    printed", choose: write to DCFM's authors from your own email asking for the missing fields (and wait no
    longer than you are willing to hold step 1), or accept that the paper leads with both attributes present.
    Tell Claude which.
6.2 **What each method saw.** Read [the seeing table](#what-each-method-was-allowed-to-see). Choose whether the
    paper states the asymmetry as it stands, or adds a matched variant where each expert and the correction
    see one holder's data only (one more correction training on Colored MNIST, about 2 GPU-hours, inferred).
6.3 **Squares with circles.** Say what one combination is in this setup (for example a pairing of square size
    and circle size, or of positions), how many there are, and which are seen. Claude writes it into task 11's
    split.
6.4 **The bars.** In VS Code's Source Control panel, read `paper1_wide_bars.py` and `reader_error.json`.
   - ✅ Say go: this is the yes for step 1's GPU cost (about 4 to 7 GPU-hours) and for task 15 onward.
   - ❌ Say what to change; Claude changes it before any run, and the change is visible in the diff.

▶ **Next: [task 7](#7-build-colored-mnist-and-its-split)** and [task 15](#15-split-the-x-ray-films-and-record-where-they-live).

### 10. Read the Colored MNIST result

◀ **Needs: [task 9](#9-sample-and-score-colored-mnist)** done.

10.1 In a browser, open `https://wandb.ai/prime_lab/poe-repair-animals-compose`, click **Runs** in the left
     sidebar, type `paper1-wide-cmnist` in the search box, and open the scoring run.
10.2 In the **Charts** tab, search `wide/cmnist/both_present`. You should see seen and unseen values for the
     plain product, our correction and the joint model; write down our correction's unseen over seen.
10.3 Pull the grids: `scripts/cluster.sh pull outputs/paper1/paper1-wide-cmnist-score`, open our correction's
     unseen grid, and check by eye that each tile shows the row's digit in the column's colour.
   - ✅ The reader's verdict matches what you see: record it in the review file's question 1 to 3 answers.
   - ❌ The grid disagrees with the number (for example the reader counts a blob as a digit): stop and say so
     before step 2.
10.4 Say go for step 2 (about 8 to 15 GPU-hours).

▶ **Next: [task 11](#11-build-the-three-setups-data-and-splits)**.

### 14. Read the three setups

◀ **Needs: [task 13](#13-score-the-three-setups)** done.

14.1 In W&B as in 10.1, search `paper1-wide-` and compare `wide/<setup>/contact/unseen` and
     `wide/<setup>/both_present/unseen` across the three setups.
14.2 Pull each setup's sheet with `scripts/cluster.sh pull outputs/paper1/paper1-wide-<setup>-score` and look
     at the unseen pictures beside the joint model's.
   - ✅ Record each verdict in the review file.
   - ❌ A setup where the pictures and the verdict disagree: say which before the paper uses it.

### 18. Say go or stop on the X-ray training

◀ **Needs: [task 16](#16-build-the-both-findings-scorer-bar-first)** and [task 17](#17-price-and-smoke-the-x-ray-generator).

18.1 Read the scorer's two AUCs against `XRAY_SCORER_MIN_AUC` and the smoke's verdict and projected GPU-hours
     in the review file.
   - ✅ Both passed and the cost is acceptable: say go for task 19.
   - ❌ Either missed: the X-ray step stops here and the reason goes to [Paper 3](#what-moves-to-paper-3).

### 20. Read the X-ray result

◀ **Needs: [task 19](#19-train-and-read-the-x-ray-step)** done.

20.1 Pull the sheet of real, joint-model and composed films and look at a dozen of each: is the heart's
     outline wide, and is the lower lung field's fluid level visible, in the composed films as in the real ones?
20.2 Compare with the reader's comparability verdict and record it in the review file.

## What has to pass before this runs

Navigation: ⬅️ [Instructions](#instructions) | 📋 [TOC](#table-of-contents) | [Next](#outputs--figures--deliverables) ➡️

> Every number this plan produces is read against a bar written before it, and the one rival comparison is
> stated with what it matches and what it does not.

**Pass.** The CLEVR core is frozen (instruction 1). The FID protocol is settled or the paper leads with
both-present (task 3, instruction 6.1). The seeing table has no unconfirmed cell (task 4, instruction 6.2).
The bars file is committed before any run (task 5).

**Stop.** No frozen CLEVR recipe; a Colored MNIST run launched before the bars commit; an X-ray gate missed
(instruction 18).

**When you get results,** answer them in `plans/paper-1-clevr-touching/review/02-widen-to-four-setups-and-dcfm.md`.

## Outputs / Figures / Deliverables

Navigation: ⬅️ [What has to pass](#what-has-to-pass-before-this-runs) | 📋 [TOC](#table-of-contents) | [Next](#what-moves-to-paper-3) ➡️

| Deliverable | What it is | Where | Made by |
|---|---|---|---|
| The review file | the questions, bars and answers | `plans/paper-1-clevr-touching/review/02-widen-to-four-setups-and-dcfm.md` | task 2 |
| `fid_protocol.json` | DCFM's FID protocol field by field | `2-classifier-guidance/scripts/paper1/wide/` | task 3 |
| The bars file | every threshold, in code | `2-classifier-guidance/scripts/paper1/paper1_wide_bars.py` | task 5 |
| Colored MNIST table | novel FID and both-present per method on unseen and seen combinations, DCFM's printed rows beside, marked partly matched where they are | the review file, then the paper | task 9 |
| Colored MNIST grid | our correction's unseen combinations, digit by colour | `outputs/paper1/paper1-wide-cmnist-score/` | task 9 |
| Breadth figure | one row per setup: plain product, our correction, the joint model on unseen combinations | `outputs/paper1/paper1-wide-<setup>-score/` | task 13 |
| X-ray sheet | real, joint-model and composed films side by side | `outputs/paper1/paper1-wide-xray-score/` | task 19 |

## What moves to Paper 3

Navigation: ⬅️ [Outputs](#outputs--figures--deliverables) | 📋 [TOC](#table-of-contents) | [Next](#still-open) ➡️

Whether generated X-rays are clinically valid; whether one finding hides another; the nodule with
tuberculosis pair and its detector problem (the best fine-tuned nodule detector reached an overall AUC of
0.693 against the 0.75 bar, so the effusion gap was never read on it); and a reader study.

## Still open

Navigation: ⬅️ [What moves to Paper 3](#what-moves-to-paper-3) | 📋 [TOC](#table-of-contents) | [Next](#orchestration-keeping-catalogs-and-plan-files-in-sync) ➡️

- DCFM's FID sample count is not printed (p. 7), and its split draw is not published; task 3 says whether
  anything else is missing.
- DCFM's ten colours and whether each image carries both labels: task 4 reads pages 3 to 7.
- What one combination is in the squares-with-circles setup: instruction 6.3.
- Whether an X-ray generator trains on 611 films, and at what resolution: task 17.
- How "both findings present" is scored on cardiomegaly with effusion: task 16, bar first.
- Where FID tooling and Inception weights live on the cluster: no environment page covers it.
- [Paper 1 setup](01-setup.md) links to `02-first-result.md` and `03-full-plan.md` in this folder, and neither
  file exists in this checkout, so this plan's number 02 does not collide with a file on disk.

## Orchestration: keeping catalogs and plan files in sync

Navigation: ⬅️ [Still open](#still-open) | 📋 [TOC](#table-of-contents) | [Next](#references) ➡️

| Step | Command | Triggered by |
|------|---------|--------------|
| Check the plan | `/verify-plan @plans/paper-1-clevr-touching/plans/02-widen-to-four-setups-and-dcfm.md` | task 0.1 |
| Cross-reference | `/xref-pillar @plans/paper-1-clevr-touching/plans/02-widen-to-four-setups-and-dcfm.md` | task 0.2 |
| Capture failures | `/ingest-error-pattern --from-run-log @plans/paper-1-clevr-touching/plans/02-widen-to-four-setups-and-dcfm.md` | the close out |
| Bring the tree current | `/sync-plan-tree @plans/paper-1-clevr-touching/plans/02-widen-to-four-setups-and-dcfm.md` | the close out |

## References

Navigation: ⬅️ [Orchestration](#orchestration-keeping-catalogs-and-plan-files-in-sync) | 📋 [TOC](#table-of-contents) | [Next](#next-step) ➡️

**Papers.** DCFM, Morshed and Boddeti, arXiv 2606.10153 (ICML 2026): Colored MNIST p. 6 to 7 and Table 1;
chest X-ray p. 8 and Figure 9. CoInD, ICLR 2025, code at `github.com/sachit3022/compositional-generation`.

**Notes read from.** [The DCFM experiment list](../../../artifacts/notes/progress/gaps/04-exploiting-dcfm.md),
[Loop 4's DCFM note](../../../artifacts/notes/progress/targets/dcfm-compositional-flow-matching-from-separate-silos.md),
[the setup supervisor page](../../../artifacts/notes/progress/setup/supervisor.md) (the CLEVR results, the
contact-transfer experiment and the X-ray detector results, 1 to 2 December 2026).

**Code read from.** `scripts/xray_detector_gap/score_gap.py` (bars as constants), `2-classifier-guidance/scripts/paper1/`
(the CLEVR correction, the joint model and the blind-sheet builder).

## Next step

Navigation: ⬅️ [References](#references) | 📋 [TOC](#table-of-contents)

The paper's results section, filled from the review file's answers.

## Error Matrix

Navigation: ⬅️ [Next step](#next-step) | 📋 [TOC](#table-of-contents)

<details>
<summary>Known failures in this setting and their fixes</summary>

| Symptom | Cause | Fix |
|---|---|---|
| A job sits on the CPU with no error on `mscluster110` to `112` | `co3` used on a Blackwell node | select `co3_bw` by host name, as `m7_train.sbatch` does |
| `import pytorch_fid` (or another FID package) fails | no FID package in `co3` | install as task 3 records, with Inception weights placed for an offline node |
| A Slurm submission is refused | the per-user job caps | wait; never launch outside Slurm without the owner's yes |
| `scripts/cluster.sh run` refuses to start | uncommitted tracked changes | commit first |

</details>
