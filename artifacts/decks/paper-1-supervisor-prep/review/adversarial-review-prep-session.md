# Paper 1: independent adversarial review (prep session)

Written 6 December 2026 for the research supervisor, to be reconciled before any substantial new compute is approved. Nothing in the project's code, results or records was changed. This file is the only thing written.

## What this review rests on, and what it does not

**Read in full:** the 49-page deep dive (`sources/paper-1-deep-dive-verbatim.txt`), the Paper 1 executive summary as of 3 December, the briefing's own notes.

**Read in part:** `supervisor.md` (lines 1 to 1,153 by search, lines 1,153 to 1,442 by each entry's headline only); the master register version 1 (`05-master-experiment-register.md`, the tables and rows for workstreams A to G; the jsonl was not opened); the minimum-joint-set protocol (`protocols/G-04-minimum-joint-set-protocol.md`); the design file `review-experiment-designs.md`, sections D14 and D15 and the owner's data target only; the code docstrings of `paper1_layout_repair.py`, `paper1_best_sampler.py`, `paper1_joint_model.py`, `paper1_rivals.py`, `paper1_fk_product.py`, `paper1_combined.py`; the joint model's training record and timing files on `/datasets`; one repair sheet.

**Not opened, on purpose:** `adversarial-review.md`, `dynamics-and-shortcomings-summary.md`, `small-data-brief.md`, so this review stays independent of the internal one. **Not read:** the literature register (`02-*`), the maths investigation (`03-*`), the history register (`04-*`), the confound matrix (`06-*`), the jsonl rows, any blind-round `blind-read.json`. Where I say "already done", I mean I saw it in `supervisor.md` or the register, not that I re-verified the run.

**Limits of independence.** This session walked the owner through the briefing and relayed questions to the supervisor between 1 and 3 December, so it shares some of that vocabulary. My first findings (compute, selection, joint baseline) were formed on 3 December from the code and logs, before the register existed; several were then also found by the supervisor's own reviewer. Literature points marked "snippet" come from search result summaries, not from reading the paper. This review was requested on 3 December and the record has moved three days since; runs were launched in that time with the owner's recorded yes (D14, D5, EXP-G-06, D15 to D22). I review the state at 6 December 09:15 UTC.

**Corrections to my own earlier statements.** (1) On 3 December I told the owner that on the squares toy "the experts never share a number, so adding them is exactly sampling their product". That holds only when the empty model is as wide as the experts' backgrounds (finding 6 below). (2) I listed the joint model's compute as "about 1" by copying the executive summary; its measured cost is 0.2 of Method A (the supervisor has recorded this, and the briefing's figure label is corrected in this change).

## What holds up under attack (positives first)

| Claim | Evidence I checked | Why it survives |
|---|---|---|
| The joint model costs about 0.2 of Method A per picture | `timing.jsonl`: 0.1694 s against 0.7655 s per picture on one RTX 3090; 63 against 315 network calls | measured on one device, and the supervisor now reports calls per picture beside every count |
| Contact beats the joint model at equal network calls | P1-da, `supervisor.md` 4 Dec 14:16: strict blind contact 555 (ours, 356.7 calls) against 507 (joint best of 5, 332.7 calls), p 2e-5 | pre-registered, strict rule with 60 renderer controls, differential read by method |
| Bars were written before results, and failures are closed and logged | the entries from P1-bi to P1-df show fails, inconclusives and trades recorded plainly | this is the behaviour that makes the rest checkable |
| The empty-expert samples are clean | P1-bl: 0 objects found by the learned counter in 256 draws; mean difference 4.245 against 4.190 grey levels between two true empty renders | the sample-level confound is closed (finding 7 covers what this does not test) |
| Training seed spread is measured and quoted | 433 / 430 / 384 counts (automatic) for seeds 0 / 1 / 2 of the 3 December best version | the programme knows 49 counts is the noise floor |

## Findings

Severity: critical (changes a headline claim or invalidates a planned run), major, moderate, minor. "Done?" says whether the record already shows the control.

### 1. The 626 is a development set, and the best version was assembled on it
- **Claim challenged:** the 617 of 626 counts and 615 contact of the current best version (D13, `supervisor.md` 6 Dec 02:48).
- **Source:** register "Words this uses" ("four blind rounds and dozens of automatic reads have used them"); `supervisor.md` 4 to 6 Dec shows about 25 further blind rounds on the same 626 (P1-cq to P1-dd, D2, D9, D10, D12, D13, D15, D19).
- **Why:** each choice (late weight 0, window 23 to 31, guidance 1.5, the D9 pick, layouts) was screened on 384 cases and then passed or failed on the same 626. That is adaptive reuse of one test set. A pass at a bar of "within 5 to 10 cases" is then partly selection.
- **Consequence:** 617 and 615 are upward-biased by an amount nobody has measured. Differences between recent versions (a handful of cases) are inside that bias.
- **Argument:** repeated adaptive queries to one holdout overfit it; Dwork et al., "The reusable holdout", Science 2015; Bouthillier et al., MLSys 2021 on benchmark variance.
- **Corrective:** the test cases are only starting-noise seeds (`split.json` keys `evaluation`, `tuning`, `check`), so fresh cases cost minutes of sampling, not data. Freeze the recipe in a hash-committed file, draw the sealed set (EXP-F-07, seeds 60,000 to 60,255) and read it once; draw a second sealed set for the final paper number if the first is spent on a decision.
- **Done?** Defined, not read. **Severity: critical** until read.

### 2. The contact result is partly given by the layout rule, not learned
- **Claim challenged:** the correction "learns the interaction" (central hypothesis, executive summary); contact 615 of 626 (D13).
- **Source:** design file, D15: for touching cases "one red and one blue centre are placed at touching distance: the red radius plus the blue radius … times a factor drawn between 1.0 and 1.15"; D19 keeps this; D11 feeds these centre maps to the correction as an input.
- **Why:** the 626 cases are chosen because the lone experts' pictures touch. The final sampler now places the objects touching by rule, and the network draws what the layout says. A contact rate near 98 percent then measures how well the network follows a given layout, which a joint model given the same layout can also do.
- **Consequence:** the data-efficiency claim ("the correction needs 10 to 20 percent of the joint scenes") can be met by layout following alone. The comparison with the joint model must give both the same layout.
- **Corrective:** (a) EXP-G-06 (joint model given D11's layout input) must be read at every size of the curve, not only at full data; (b) one probe with the rule's layouts moved apart by 2 to 3 pixels: if the pictures keep touching, the network learned contact, if they show a gap, it follows the layout; (c) report, in one table, which information each method receives (counts, centres, masks, layout, pick).
- **Done?** G-06 registered at full data (6 Dec 05:11); (b) not found. **Severity: critical for the data claim, major for the rest.**

### 3. The rival's pick rule differs from ours
- **Claim challenged:** best version contact 622 against joint best of 5 contact 507 (`supervisor.md` line 1285).
- **Source:** the best version uses the D9 pick (counts and contact together; strict contact 576 to 622 of 626 from the pick alone, D9). The joint rival's best of 5 uses the learned-counter pick (P1-bv, P1-da, P1-dd), which looks at counts only.
- **Why:** the pick alone is worth +46 contact for our tries. The rival never got it. Any generic best-of-N method would gain the same.
- **Consequence:** the 622 against 507 gap overstates composition by up to the size of the pick's own gain.
- **Corrective:** re-pick the joint model's saved five tries with D9's rule (no sampling; CPU and one blind read of the new picks). Then report only comparisons where both sides share the pick rule.
- **Done?** The layout-given joint best of 4 with D9's pick is registered inside EXP-G-06; the plain joint model with D9's pick is not. **Severity: critical** for any sentence that quotes 622 against 507.

### 4. The minimum-joint-set protocol can return an undefined ratio and does not count its own validation data
- **Claim challenged:** EXP-G-04 and EXP-G-05; the efficiency ratio eta.
- **Source:** G-04: T_main = 0.9 × M of the joint model from scratch at 6,546 scenes; checkpoint by the lowest loss on a fixed 300-scene validation set held outside every subset; D14: "target met" is counts at least 607 and contact at least 605, "within 10 of D13".
- **Why (a):** T is anchored to the weaker method's full-data score. If the correction already exceeds T at 50 scenes (its single-try strict contact beats the joint model's by +11 to +19 at full data), N* for the correction is censored below the smallest size and eta has no finite value.
- **Why (b):** at N = 50 the 300 validation scenes are six times the training set. Both methods use them, so the comparison is fair, but "N joint scenes" is false as a statement about how much joint data the method used. A reviewer will read it that way.
- **Why (c):** D14's target (607 and 605) sits inside the sheet-to-sheet spread of its reference (±10). "Target met" and "reference" cannot be told apart.
- **Why (d):** D14 compares the best version's own scaling, not against a joint rival built with the same machinery (layout, pick, autoguidance, augmentation). A reader cannot attribute the result to the correction.
- **Corrective:** (a) register eta at two anchors, T_main and T_self (0.9 × the correction's own full-data M), and report censoring as a lower bound; (b) choose the checkpoint by a rule that uses no extra scenes (fixed update count, or validation carved from the N), or count the 300 inside the budget and say so in the caption; (c) report the whole curve of M against N with bootstrap intervals over draws instead of threshold crossings; (d) write the refutation now: "the claim fails if the lower 95 percent bound of eta is at or below 1 at every size up to 500, or if the strongest joint baseline reaches T at no more than 2 times the correction's N".
- **Done?** G-04 states "a ratio whose interval includes 1 is not a claim"; (a), (b) and (d) are not in the protocol I read. **Severity: critical** (central claim; the largest planned spend, about 230 GPU-hours for EXP-G-05).

### 5. The strongest low-data rival is not yet in the plan at the right size
- **Claim challenged:** EXP-D-04, EXP-D-05, EXP-F-03 and the joint baselines in EXP-G-05.
- **Source:** `paper1-joint-rival/edm2/train.log`: dropout 0.0, no augmentation, 124 million weights, 6,546 scenes; validation loss rises after 1,003 kimg (0.0242 to 0.0275 at 2,759 kimg), so the model overfits. D5 and G-05 train it from scratch at 50 to 1,000 scenes.
- **Why:** at 50 to 500 scenes a from-scratch 124M model is a strawman, and the literature already says initialisation from a pretrained model beats scratch on small data while overfitting remains the open problem (snippet: DomainStudio, "few-shot image generation with diffusion models", arXiv 2211.03264; adapters reduce overfitting). Our correction gets D14's flips and shifts; the rival gets none in D5.
- **Consequence:** eta is inflated unless the rival is tuned as hard as the correction at each N.
- **Corrective:** at every N, give the rival the same augmentation, the same hyperparameter-search budget and the same layout input; add (i) an expert-initialised joint model (EXP-D-04) and (ii) a capacity-matched joint model of the correction's 9.9M weights trained from scratch (P1-z exists at full data only); (iii) a rank-16 adapter-only fine-tune of one expert. Run EXP-D-04 before EXP-G-05, as the register's dependency already says.
- **Done?** D-04 and D-05 planned; (ii) and (iii) at low N not found. **Severity: major.**

### 6. Mathematics: three statements need conditions, one claim is not quantifiable on CLEVR
- **Decomposition and the zero-gap condition.** I re-derived the deep dive's PDE: with a = s_R − s_E and b = s_B − s_E, ∂u log h = ½(Δ log h + |∇ log h|²) − a·b, so ∂u q = ½Δq − q(a·b − E_q[a·b]). The Duhamel and total-variation steps (§1.4) follow, and the weight dlog w = a·b dr matches `paper1_fk_product.py` (valid for the probability-flow ODE as well, as the docstring says).
  - **(a) "Disjoint coordinates are sufficient" (deep dive §1.3; executive summary "composition by sums is exact when parts are independent and disjoint")** is true only if the reference is the shared factor. For p_R = f_R(x_r) e(x_b), p_B = e(x_r) f_B(x_b), p_E = e(x_r) e(x_b) the cross term a·b vanishes. If p_E has width v ≠ s, then a_b = −x_b (1/(s²+u) − 1/(v²+u)) is non-zero and a·b varies with x. This is the P1-bg caveat at v = 2s. The executive summary's "so the whole correction is interaction" needs "when the empty model has the experts' background width".
  - **(b) The clean product of the data distributions is empty on CLEVR.** The red expert's data contains no blue object and the blue expert's none red, so p_R p_B is zero on every image with an object. The "sampling gap" D_P − D_sum is then a property of the networks' extrapolation, not of the data, and "interaction = D_J − D_P" has no data meaning. The squares toy hides this because a red-only image has the blue channel at canvas black, which equals the empty model's. The register's note that P1-bj collapses to one particle agrees. Consequence: Contribution 1 can be stated on toys; on CLEVR it can only be measured as "what the networks do off their data". **Corrective:** build EXP-A-05's toy with shared channels and exclusion (experts trained where the other colour never appears), and state Contribution 1 as toy-only until it exists.
  - **(c) The decomposition describes the one-application regression optimum.** The correction is trained once and sampled twice per step. D1 (5 Dec) read "on real noised scenes the second application only adds error". Keep the decomposition's wording to the trained operator.
  - **(d) The total-variation bound (§1.4) is correct but probably vacuous.** TV ≤ ½ ∫ E|C_v − E C_v| dv with C_v = ⟨D_R − D_E, D_B − D_E⟩/σ⁴. Total variation never exceeds 1, and the integrand scales like σ⁻⁴ near σ → 0 unless the inner product decays. Evaluate the integral on stored trajectories before the paper cites the bound.
- **Severity:** (a) major (it is in the summary the owner shows others), (b) major, (c) and (d) moderate. **Done?** (b) is partly in the maths record's "near-singular" note; (a) is in the P1-bg entry as a caveat, not in the summary.

### 7. The expert-error term is the dominant unknown, and the empty-model check does not reach it
- **Claim challenged:** EXP-F-01 "already tried successfully" (P1-bl).
- **Source:** `paper1-p1bl-empty/empty-check.json` compares empty-model samples with true empty renders.
- **Why:** the sum evaluates the empty and colour experts at noisy states that contain objects, which they never saw. Samples from the empty model say nothing about its denoiser there. Deep dive §1.1 lists this third term and notes it is not separated on CLEVR; the squares toy shows the size of the effect (neural plain sum 0.000 against exact plain sum 0.141 clean touching pairs).
- **Corrective:** EXP-F-12 and EXP-A-06 (denoiser-level checks) are the right rows; run them before B-04 and B-07 spend compute on the product. **Done?** planned. **Severity: major.**

### 8. Evaluator validity: bias differs by method
- **Claim challenged:** every blind count and contact figure (all calls by reviewer agents; the tuning calls and the blind calls are agent sessions, `supervisor.md` decisions 2026-11-27).
- **Source:** QI12 (learned counter recall of blind "too few": 0.82 and 0.72 for the best version against 0.69 for the halved pass; 4 Dec 08:13); QI13 (reviewers read 1 to 2 pixel gaps as contact: 19 cases for the joint rival, 5 for ours).
- **Why:** if the measurement error is larger for one method, a reported lead can be an artefact. Agreement between two agents (0.95 to 0.985) is reliability, not validity.
- **Corrective:** EXP-F-08 should report accuracy against renderer truth per method and per class (too few, too many, contact), with the owner's 100 hand calls as the human anchor, and a pre-set rule that no comparison is quoted where the two methods' accuracies differ by more than 0.03. **Done?** F-08 is running per `STATE.md`; the per-method stratification is not in what I read. **Severity: major.**

### 9. Selection on the evaluated quantity, and the counter's training data
- **Claim challenged:** counts 617 with the pick and repair; D20's single-colour counter.
- **Source:** the pick and the repair both read counts from the learned counter (trained on renderer positions of all joint renders, P1-ai); D20 stage 1 passes narrowly (0.9526 red, 0.9612 blue against a 0.95 line).
- **Why:** the final numbers are produced by tries filtered by a detector and then called by agents. At low N the counter itself must not use more joint scenes than N.
- **Corrective:** D14 already retrains the counter per subset; keep that for every cell of the curve and state it in the figure caption. For the paper, call the final sheet with a detector the pipeline never used.
- **Done?** counter per subset in D14. **Severity: moderate.**

### 10. The pipeline's gains rely on annotations the medical case lacks
- **Claim challenged:** transfer to two separately trained medical models (workstream H; executive summary "a hospital holds one model trained on films with disease A…").
- **Source:** the centre head trains on renderer object centres and masks; repair needs colour thresholds and copy-paste of whole objects; supervisor's note that the centre head alone separates 405 from 442 against the joint model's 407.
- **Why:** none of centre masks, colour separation, or a shared empty scene exists for two disease models trained on different patients' films. Deep dive §8.2 notes attenuation adds, so a product of densities is the wrong model. The earlier X-ray result (paste beat composition downstream) is not reversed by anything on CLEVR.
- **Corrective:** state each method's annotation cost per joint scene; add a no-annotation variant (no centre head, no layout input) to the curve; confine medical statements to motivation until the projection toy (EXP-H-01) and a real pair exist.
- **Done?** F-03 covers the centre head; the no-annotation variant at low N is not registered. **Severity: major** for the abstract's framing, moderate for the experiments.

### 11. Toy rungs are not calibrated against CLEVR
- **Claim challenged:** the staged ladder in the owner's roadmap (analytical, coloured shapes, synthetic scenes, CLEVR screen, full CLEVR), and "each stage eliminates unsuitable hypotheses".
- **Source:** squares toy, Method A plus a Langevin corrector 0.895 to 0.996 clean touching pairs; CLEVR, Langevin on the corrected score lowered counts (277 to 236 and 215 of 384) and Method A contact (501 to 492 of 626).
- **Why:** the toy ranked a known CLEVR failure as a success. A rung that cannot reproduce known verdicts cannot reject hypotheses.
- **Corrective:** before any rung is used to veto an idea, require it to reproduce at least three known CLEVR verdicts (Langevin null, self-attention null, centre head positive). Build only the lab pieces a registered experiment needs; six general labs before the register's rows are run is scope growth. **Done?** not found. **Severity: moderate.**

### 12. Statistics: many one-sided tests, training seeds mostly single
- **Source:** about 30 pass/fail McNemar decisions between 4 and 6 December, one-sided, each at p below 0.05; 442 was seed 0 of three (433 / 430 / 384 automatic); EXP-F-02 (blind count of seeds 1 and 2) listed as planned.
- **Why:** with that many looks, some "passes" are expected by chance, and a single training seed cannot support a recipe-level claim when seed spread is up to 49 counts.
- **Corrective:** treat screens as hypotheses; for each claim in the paper, at least three training seeds, a bootstrap over seeds and cases, and Holm correction over the final claim family. **Done?** F-02 planned. **Severity: major.**

### 13. Memorisation is the first risk at 50 to 500 scenes and is "reading only"
- **Source:** D14: "the distance from each picture to its nearest training scene … deciding nothing".
- **Why:** with counts and contact as the target, a correction that reproduces a few training scenes can score well on both. Rule layouts reduce this (copying share 0.40 to 0.04) but do not remove it.
- **Corrective:** make a copying share at most 0.10 against a held-out joint reference a condition of "target met" at every N, not a side read. **Done?** read, not a gate. **Severity: major.**

### 14. Realism: the tuned joint model is closer to real renders than the best version
- **Source:** EXP-F-05 tuned joint KID 113 (×1000); best version KID 240 (D12); QI measures say colour and material are the main signal separating our pictures from real ones.
- **Why:** a paper that leads with counts and contact while the rival draws more realistic pictures will be read as trading realism for metrics.
- **Corrective:** report KID, the classifier-against-real and ghost share beside every count and contact in the main table, for both methods at equal calls. **Done?** measured; not yet a table column. **Severity: moderate.**

### 15. The register is stale in places
- **Source:** register v1 (3 Dec 11:12) lists EXP-C-02 (copy of the red expert, 15 GPU-hours) as planned and EXP-C-04 as depending on it; `supervisor.md` 5 Dec 05:58 records P1-bi FAILS (−147 counts, −37 contact). B-01, D-01, D-02 are marked running; their results may have landed.
- **Corrective:** refresh statuses before the next approval; do not release C-04 (78 GPU-hours) on a dependency that has failed. **Severity: moderate.**

### 16. Repetition check
- **Repeats without a meaningful change:** none that I can name from the entries I read. D17 (rank-16 adapters as the correction) differs from the count adapters of P1-r, P1-ab, P1-ac, P1-bf (adapters for counting). D16 and D22 differ from P1-bi (frozen encoder, inner features). The record shows the loop rule "diagnose, change one thing, new bar" being applied.
- **Risk:** D16 to D18 are three more forms of a correction after P1-bi, P1-bo and P1-bq failed. A pre-set stop ("no further correction forms until the curve exists") would protect the budget.

### 17. Minor
- Joint rows are not byte-reproducible across GPUs (`paper1-p1bh-joint/same-try0/same.json`: 6 of 626 identical, up to 74 grey levels at count 2). The identity checks were relaxed to 128 cases per count (D10, 5 Dec 07:29). Record the device beside every picture folder.
- The executive summary's table mixes automatic and blind reads and one-training-seed rows in one column; label each cell.
- Literature (snippets only, not read): CFGComposer (arXiv 2611.15101) learns a correction for product of experts, so novelty rests on frozen separately trained experts plus a few joint scenes, not on "a learned correction". Catastrophic Compositional Generation (arXiv 2606.23920) reports that Feynman-Kac correctors work with analytic scores and fail with learned ones, which predicts the P1-bj result.

## The central hypothesis: what would falsify it

The deep dive's Contribution 3 (few joint scenes suffice) is stated so that it can be supported and not refuted. Proposed before any curve exists:

| Outcome at N ≤ 500, three draws, strongest joint baseline given equal layout, augmentation, tuning and pick | Verdict |
|---|---|
| eta lower 95 percent bound above 1 at some N, copying share at most 0.10, on the sealed set | supports |
| the strongest joint baseline reaches T within 2 times the correction's N | refuted for a data-efficiency claim; the paper becomes a contact-and-compute result |
| correction and strongest baseline within seed spread at every N | inconclusive; report the curve |
| correction at or above T at 50 scenes, so N* is censored | report eta as a lower bound; add T_self |

## Order of work before any substantial compute (cheapest first)

| Step | Cost | What it settles |
|---|---|---|
| 1. Freeze the recipe in a hash-committed file; read the sealed set once (F-07) | about 3 sampling hours, one blind round | whether 617 and 615 survive (finding 1) |
| 2. Re-pick the joint model's saved five tries with D9's rule; one blind read | CPU, one blind round | finding 3 |
| 3. Layout-shift probe on D13 (touching layouts moved 2 to 3 pixels apart) | minutes of sampling | finding 2 |
| 4. F-08 stratified by method; F-02 (blind count of training seeds 1 and 2) | reviewers only | findings 8 and 12 |
| 5. Revise G-04: second anchor T_self, validation inside the budget, refutation line, copying gate | no compute | finding 4, 13 |
| 6. EXP-A-05 shared-channel plus exclusion toy; EXP-F-12 denoiser-level check | CPU, minutes | finding 6(b) and 7, before B-04 or B-07 |
| 7. EXP-D-04, then EXP-G-06 at every N | about 20 plus 30 GPU-hours | findings 2 and 5 |
| 8. EXP-G-05 (about 230 GPU-hours) | only after 1 to 7 | the paper's central number |

Hold: B-07 (two-stage distillation from product samples, 60 GPU-hours, deep dive §2.5 and §7.6) until the product exists at all on CLEVR (finding 6(b)); C-04 (78 GPU-hours) until C-02's failure is reconciled (finding 15).

## For the supervisor's four named rows

- **EXP-G-04:** findings 4 and 13. The protocol is careful on subsets, the contact census and the checkpoint rule; it needs a second target anchor, validation inside the budget, a written refutation and a copying gate.
- **EXP-G-05:** findings 2, 4, 5. Not worth 230 GPU-hours until the rival and layout parity are fixed.
- **EXP-D-04 and EXP-F-03 (fair rivals):** finding 5 and the layout, pick and annotation factors of findings 2, 3 and 10; make F-03 a factorial over {centre head, layout input, repair, pick} for both methods at N = 500 as well as at full data.
- **EXP-F-08 (evaluator validity):** finding 8.
