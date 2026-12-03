# Paper 1 deep dive: item-by-item coverage

Every claim, hypothesis, equation, derivation, proposed experiment or architecture, control, confound, caveat, recommendation, literature reference, metric, question, figure and table in the 49-page external assessment, one row each, with a provisional disposition. The rows themselves, with every field, are in [the coverage data](01-document-coverage.jsonl); this page is the readable view. Dispositions are provisional: the supervisor decides.

## Corrections applied

The independent [coverage audit](01-coverage-audit.md) (commit a5e57f61) found nothing missing and asked for three changes, all now applied:

1. **Five caveats added as rows AUD-001 to AUD-005**, copied verbatim from the audit. Each was held only inside a figure row or a merged row: score-space directions are not pixel regions (AUD-001), the target T must be prespecified (AUD-002), pair counts are not an effective sample size (AUD-003), twisted SMC still needs a useful proposal (AUD-004), and the 411, 442, 514 and 527 counts are not comparable (AUD-005).
2. **The history field was corrected** on the rows named in the audit's history corrections H1 to H11, using the values the audit takes from `04-history-reconciliation.jsonl` (not re-checked here). Runs below 1,500 joint scenes exist (H1); an exact nonzero-gap target exists in P1-bg (H2); P1-bh and P1-bl have finished (H3, H4: P1-bh experts alone 574 blob and 569 learned-counter, composed 349 blob and 394 learned; P1-bl found objects in 0 of 256 empty-model draws); 411 is a blob-counter read (H5); compute for the joint-model rival is measured (H6); a hard contact gate was tried in P1-a (H7); plus evidence additions (H8 to H11). Over the 469 original rows the split moved from 271 new, 144 partly done and 53 done to 248 new, 164 partly done and 56 done (one row stays unknown).
3. **Three fixes:** DOC-445's page is now 45 to 46; DOC-360's plain-sum sentence is marked as the extractor's inference; DOC-008, DOC-009 and DOC-318 cite HIST-P1-ba-curve, not the abandoned P1-f.

## How the extraction was done

The source was read in page order in six ranges (pages 1 to 8, 9 to 16, 17 to 24, 25 to 32, 33 to 40, 41 to 49), from its text layer with page markers, and every one of the 49 rendered page images was opened as well, because the text layer breaks every equation, fraction, underbrace and table. Equations in the rows are transcribed from the images, in plain text in `text` and in LaTeX in `math`. Each table row in the PDF became its own item (the C_u comparison table, the Feynman-Kac environment, particle and interpretation tables, the mechanism, inductive-bias, variant, failure-mechanism, factorial, compute, evaluation, controls, patch, augmentation, method, acquisition, medical and consolidated-assessment tables, and the 23 roadmap checkboxes), and the PDF's 'Already tried?' lines became status items merged into the proposal they describe.

The `already_investigated` field was filled from the executive summary the PDF answers (`artifacts/notes/progress/setup/paper-1-executive-summary.md`) and by searching `artifacts/notes/progress/setup/supervisor.md` for the matching experiment; pointers are the project's own experiment ids (P1-a to P1-bl) or a supervisor.md date. Where the history contradicts the PDF's own 'Already tried?' line, the row says so in `reason`. The `reason` field is this extractor's judgement and is kept apart from the faithful `text`.

## Counts

474 items: 469 extracted rows DOC-001 to DOC-469 and 5 added by the audit. All 49 page images were checked. The tables below count all 474.

| Kind | Items |
|---|---|
| claim | 87 |
| proposed-experiment | 67 |
| recommendation | 57 |
| literature-reference | 51 |
| caveat | 44 |
| metric | 41 |
| figure | 29 |
| control | 26 |
| hypothesis | 21 |
| proposed-architecture | 20 |
| equation | 18 |
| confound | 5 |
| derivation | 4 |
| table | 3 |
| question | 1 |

| Section | Items |
|---|---|
| Executive assessment | 10 |
| 1: Is the mathematical decomposition correct, and when is the sampling gap small? | 48 |
| 2: Can Feynman-Kac weighting close the sampling gap? Is there a cheaper deterministic solution? | 52 |
| 3: Which architecture best fits local and global interactions? | 35 |
| 4: Should the correction be small and trained from scratch or initialised from an expert? | 27 |
| 5: If both experts counted perfectly, would the composition count perfectly? | 45 |
| 6: What additional confounds should be isolated? | 57 |
| 7: What would allow the correction to learn from just 50 to 500 joint examples? | 78 |
| 8: How does this translate to two separately trained medical-image models? | 54 |
| Consolidated assessment of the proposed research directions | 19 |
| Proposed implementation roadmap: research experiment tracker | 24 |
| The five experiments I would prioritise | 5 |
| Final assessment: what should Paper 1 actually claim? | 19 |
| Reference links | 1 |

| Provisional disposition | Items |
|---|---|
| accept | 375 |
| merge | 67 |
| investigate-further | 17 |
| defer | 12 |
| modify | 3 |

| Already investigated (first word of the field) | Items |
|---|---|
| no | 251 |
| partly | 165 |
| yes | 57 |
| unknown | 1 |

## Page by page

Items are counted on the page where they start; an item spanning two pages is listed in `page` as a range.

| Page | Sections | Items | Image checked |
|---|---|---|---|
| 1 | title and contents | 0 | yes |
| 2 | contents (end), Executive assessment | 2 | yes |
| 3 | Executive assessment | 3 | yes |
| 4 | Executive assessment, 1.1 | 7 | yes |
| 5 | 1.1, 1.2 | 8 | yes |
| 6 | 1.2 | 5 | yes |
| 7 | 1.3, 1.4 | 9 | yes |
| 8 | 1.4, 1.5 | 9 | yes |
| 9 | 1.5, 1.6 | 11 | yes |
| 10 | 1.6, 2.1 | 8 | yes |
| 11 | 2.1, 2.2 | 5 | yes |
| 12 | 2.2, 2.3 | 12 | yes |
| 13 | 2.3, 2.4 | 17 | yes |
| 14 | 2.4, 2.5 | 8 | yes |
| 15 | 2.6, 3, 3.1 | 13 | yes |
| 16 | 3.1, 3.2 | 8 | yes |
| 17 | 3.2 | 4 | yes |
| 18 | 3.2, 3.3, 3.4 | 10 | yes |
| 19 | 3.4, 4.1 | 7 | yes |
| 20 | 4.1, 4.2 | 6 | yes |
| 21 | 4.2 | 9 | yes |
| 22 | 4.3, 5 | 12 | yes |
| 23 | 5.1, 5.2 | 9 | yes |
| 24 | 5.2, 5.3 | 7 | yes |
| 25 | 5.3, 5.4 | 11 | yes |
| 26 | 5.4, 5.5 | 7 | yes |
| 27 | 5.5 | 10 | yes |
| 28 | 6, 6.1, 6.2 | 11 | yes |
| 29 | 6.2, 6.3 | 8 | yes |
| 30 | 6.3, 6.4 | 17 | yes |
| 31 | 6.4, 6.5, 6.6 | 13 | yes |
| 32 | 6.6, 7, 7.1 | 12 | yes |
| 33 | 7.1, 7.2 | 8 | yes |
| 34 | 7.2, 7.3 | 8 | yes |
| 35 | 7.3, 7.4, 7.5 | 17 | yes |
| 36 | 7.5, 7.6 | 5 | yes |
| 37 | 7.6, 7.7 | 7 | yes |
| 38 | 7.7, 7.8 | 16 | yes |
| 39 | 7.8, 8 | 14 | yes |
| 40 | 8.1 | 9 | yes |
| 41 | 8.2, 8.3 | 10 | yes |
| 42 | 8.3, 8.4 | 23 | yes |
| 43 | 8.5 | 9 | yes |
| 44 | 8.5, Consolidated assessment of the proposed research directions | 19 | yes |
| 45 | Consolidated assessment of the proposed research directions, Proposed implementation roadmap: research experiment tracker, The five experiments I would prioritise | 27 | yes |
| 46 | The five experiments I would prioritise, Final assessment: what should Paper 1 actually claim? | 7 | yes |
| 47 | Final assessment: what should Paper 1 actually claim? | 14 | yes |
| 48 | Final assessment: what should Paper 1 actually claim?, Reference links | 3 | yes |
| 49 | continues the section above | 0 | yes |

## Items by section

### Executive assessment

| ID | Page | Kind | Summary | Disposition |
|---|---|---|---|---|
| DOC-001 | 2 | claim | The executive summary of 3 December 2026 holds eight questions and all eight are answered. | accept |
| DOC-002 | 2-3 | claim | The paper is approaching a more interesting contribution than simply learning a correction that improves compositional generation; three scientific questions emerge: sampling (are we sampling the ... | accept |
| DOC-003 | 3 | figure | Diagram 'The central hypothesis of Paper 1': two independently trained experts feed three boxes (Sampling: are we sampling the right product? Interaction: what does the product lack? Counting: are ... | accept |
| DOC-004 | 3 | claim | The latest results establish that explicit object-level interventions are more effective than most generic attempts to improve the learned correction. | accept |
| DOC-005 | 3 | figure | Bar chart 'Both counts correct, latest blind results', 626 evaluation cases, compute relative to Method A: Method A 354/626 (1x, 56.5%); joint model + layout repair 407/626 (~1.1x, 65.0%); best ... | accept |
| DOC-006 | 4 | figure | Scatter 'Both-count accuracy' (y, 50% to 90%) against 'Relative generation compute' (x, 1 to 4), five points for the five versions in the bar chart. | accept |
| DOC-007 | 4 | claim | The best single-attempt method improves count accuracy by approximately 14 percentage points for a reported 6% increase in generation cost; the best-of-four version improves it by approximately 25.6 ... | accept |
| DOC-008 | 4 | hypothesis | The most important hypothesis of Paper 1 remains untested: whether a learned correction can exploit pretrained expert knowledge to learn the joint distribution from substantially fewer joint examples ... | accept |
| DOC-009 | 4 | recommendation | The 50 to 500 scene experiments should become central to the paper rather than an additional ablation. | accept |
| DOC-010 | 4 | caveat | The current 442/626 headline is a single training-seed result, pending blind evaluation of the other seeds. | accept |
### 1: Is the mathematical decomposition correct, and when is the sampling gap small?

**1.1 The decomposition is correct, with an important qualification**

| ID | Page | Kind | Summary | Disposition |
|---|---|---|---|---|
| DOC-011 | 4 | equation | Proposed decomposition: Delta* = D_J - D_sum = (D_P - D_sum) [sampling gap] + (D_J - D_P) [interaction gap], with D_J the ideal denoiser of the desired joint distribution, D_P the ideal denoiser of ... | accept |
| DOC-012 | 4 | caveat | The decomposition is an exact algebraic identity provided that the clean product distribution exists and all denoisers are defined under the same noise process. | accept |
| DOC-013 | 5 | figure | Diagram: Expert sum Dsum to True product DP to Desired joint DJ; the first bracket is the sampling gap, the second the interaction gap, the whole span the 'Total ideal learned correction Delta*'. | accept |
| DOC-014 | 5 | literature-reference | Du et al., Reduce, Reuse, Recycle (ICML 2023) explains why combining noised scores does not generally produce the score of the noised product. | accept |
| DOC-015 | 5 | literature-reference | Bradley et al., Mechanisms of Projective Composition of Diffusion Models (ICML 2025) establishes conditions under which score composition can be exact and support compositional generalisation. | accept |
| DOC-016 | 5 | equation | With expert estimation error, D_hat_sum the output of the actual networks: D_J - D_hat_sum = (D_J - D_P) + (D_P - D_sum) + (D_sum - D_hat_sum). | accept |
| DOC-017 | 5 | caveat | The learned correction can absorb all three terms (interaction, sampling gap, expert error), so a successful correction does not automatically prove that everything it learned represents interaction. | accept |
| DOC-018 | 5 | confound | Already tried: Partially: the exact Gaussian-mixture toy isolates the first two gaps, the empty-model and count-right-expert investigations are running, and a full separation of expert approximation ... | investigate-further |

**1.2 A more precise mathematical characterisation of the sampling gap**

| ID | Page | Kind | Summary | Disposition |
|---|---|---|---|---|
| DOC-019 | 5 | recommendation | There is an opportunity to derive a diagnostic of the sampling gap directly from the frozen experts. | accept |
| DOC-020 | 5-6 | equation | Assume variance-exploding Gaussian corruption as in EDM. | accept |
| DOC-021 | 6 | equation | Concept-specific deviations from the shared reference: a = s_R - s_E, b = s_B - s_E; composed score s_sum = s_E + a + b; product of the noised distributions h_u(x) = p_{R,u}(x) p_{B,u}(x) / ... | accept |
| DOC-022 | 6 | derivation | Using the heat equation and differentiating log h_u: d_u h_u = (1/2) Laplacian h_u - h_u a^T b. | accept |
| DOC-023 | 6 | derivation | Assuming sufficient regularity and normalisability, the normalised q_u = h_u / Z_u satisfies d_u q_u = (1/2) Laplacian q_u - q_u (a^T b - E_{q_u}[a^T b]); this identifies the extra term that makes ... | investigate-further |
| DOC-024 | 6 | hypothesis | Define C_u(x) = (s_R - s_E)^T (s_B - s_E). | accept |
| DOC-025 | 6 | literature-reference | Paper origins: Du et al., ICML 2023; Skreta et al., Feynman-Kac Correctors in Diffusion, ICML 2025. | accept |

**1.3 When is the gap exactly zero?**

| ID | Page | Kind | Summary | Disposition |
|---|---|---|---|---|
| DOC-026 | 7 | claim | First sufficient condition for zero gap: if the concept-specific score deviations are orthogonal everywhere, a^T b = 0, the additional term disappears. | accept |
| DOC-027 | 7 | claim | Second sufficient condition: even if the deviations overlap, the term disappears after normalisation when their inner product is constant over space, a^T b = c(u). | accept |
| DOC-028 | 7 | claim | Therefore disjoint coordinates are a sufficient but not a necessary condition for exact composition. | accept |
| DOC-029 | 7 | figure | Two vector panels: 'Disjoint concept directions', a and b at a right angle, a.b = 0, caption 'Your channel-separated toy is an example'; 'Shared concept directions', a and b at an acute angle, a.b != ... | accept |
| DOC-030 | 7 | claim | This is consistent with the exact result on the 16x16 Gaussian-mixture toy: red and blue contributions occupy independent colour channels, so the relevant score interaction vanishes. | accept |
| DOC-031 | 7 | hypothesis | The mere existence of a shared background does not imply a large sampling gap: a genuinely shared, independent background factor can cancel exactly. | investigate-further |

**1.4 Can its size be bounded using the experts alone?**

| ID | Page | Kind | Summary | Disposition |
|---|---|---|---|---|
| DOC-032 | 7 | claim | The size of the gap can be bounded using the experts alone, at the distribution level, under explicit assumptions. | accept |
| DOC-033 | 7 | derivation | With P_u the Gaussian heat evolution, Duhamel representation: q_u - P_u q_0 = - integral_0^u P_{u-v}[ q_v (C_v - E_{q_v} C_v) ] dv. | accept |
| DOC-034 | 8 | equation | Using contraction of the heat semigroup in total variation: TV(q_u, P_u q_0) <= (1/2) integral_0^u E_{q_v}[ /C_v - E_{q_v} C_v/ ] dv. | investigate-further |
| DOC-035 | 8 | equation | If C_v is uniformly bounded over space: TV(q_u, P_u q_0) <= (1/4) integral_0^u osc_x(C_v) dv, where oscillation is the difference between its supremum and infimum. | investigate-further |
| DOC-036 | 8 | claim | This is a useful theoretical direction because the quantities depend on the experts, not on access to joint images. | accept |
| DOC-037 | 8 | caveat | The bound covers the mismatch between distributions; it does not automatically bound the pointwise denoiser gap D_P - D_sum. | accept |
| DOC-038 | 8 | equation | For EDM denoisers D_i(x, sigma) = x + sigma^2 s_i(x, sigma); therefore D_P - D_sum = sigma^2 (s_P - s_sum), and the score-gap question relates to relative Fisher information, not just the distance ... | accept |
| DOC-039 | 8 | proposed-experiment | Already tried: No equivalent quantitative expert-only bound is documented. | accept |
| DOC-040 | 8 | recommendation | Treat this as a candidate theoretical result requiring independent mathematical checking before manuscript submission. | accept |

**1.5 The experiment I would run on CLEVR**

| ID | Page | Kind | Summary | Disposition |
|---|---|---|---|---|
| DOC-041 | 8 | proposed-experiment | Compute C_u(x) at every sampling step from the three existing predictions; in denoiser form C_u(x) = (D_R - D_E)^T (D_B - D_E) / sigma^4. | accept |
| DOC-042 | 8 | caveat | Calculate C_u globally, per pixel and per region; per-pixel contributions should be interpreted as diagnostics, not independent regional density ratios. | accept |
| DOC-043 | 9 | figure | 'Expert-only interaction diagnostic': three panels, separated, touching and overlapping red and blue discs; orange marks an illustrative score-conflict region. | accept |
| DOC-044 | 9 | metric | Row of the 'Compare' table for the C_u diagnostic. | accept |
| DOC-045 | 9 | metric | Row of the 'Compare' table for the C_u diagnostic. | accept |
| DOC-046 | 9 | metric | Row of the 'Compare' table for the C_u diagnostic. | accept |
| DOC-047 | 9 | metric | Row of the 'Compare' table for the C_u diagnostic. | accept |
| DOC-048 | 9 | metric | Row of the 'Compare' table for the C_u diagnostic. | accept |
| DOC-049 | 9 | metric | Row of the 'Compare' table for the C_u diagnostic. | accept |
| DOC-050 | 9 | literature-reference | Paper origin of the diagnostic: Feynman-Kac Correctors, ICML 2025; Bradley's projective-composition theory, ICML 2025. | accept |
| DOC-051 | 9 | claim | Already tried: The disjoint-channel toy and the planned Feynman-Kac experiment are related; an explicit score-inner-product diagnostic across the full CLEVR trajectory is new according to the summary. | accept |
| DOC-052 | 9 | caveat | A large positive inner product is not synonymous with a visual collision, nor is a negative inner product proof of one; it is the nonconstant term in the density evolution that has the direct ... | accept |

**1.6 A potentially fundamental support problem**

| ID | Page | Kind | Summary | Disposition |
|---|---|---|---|---|
| DOC-053 | 9 | caveat | Support problem, to resolve before claims about the true clean product: the red-only expert is trained on red objects and no blue, the blue-only on the opposite, the empty expert on neither, so at ... | investigate-further |
| DOC-054 | 10 | claim | At positive noise levels Gaussian corruption usually produces positive densities, but division by the empty density can still cause tail and normalisation problems. | accept |
| DOC-055 | 10 | control | Regularised product at a small reference noise level tau: q_tau(x) proportional to p_{R,tau}(x) p_{B,tau}(x) / p_{E,tau}(x). | investigate-further |
| DOC-056 | 10 | literature-reference | Paper origin: Du et al., ICML 2023; Bradley et al., ICML 2025, for the distributional assumptions underlying composition. | accept |
| DOC-057 | 10 | caveat | Already tried: Not documented. | accept |
### 2: Can Feynman-Kac weighting close the sampling gap? Is there a cheaper deterministic solution?

**2.1 What Feynman-Kac actually guarantees**

| ID | Page | Kind | Summary | Disposition |
|---|---|---|---|---|
| DOC-058 | 10 | literature-reference | Skreta et al., Feynman-Kac Correctors in Diffusion: Annealing, Guidance, and Product of Experts, ICML 2025, is the right paper for this investigation. | accept |
| DOC-059 | 10 | equation | Two intermediate distributions are generally different: the product of noised distributions p_{R,u} p_{B,u} / (Z_u p_{E,u}) and the noised clean product P_u( p_R p_B / (Z_0 p_E) ). | accept |
| DOC-060 | 10 | claim | Feynman-Kac correction can build a weighted sampling process that follows a specified sequence of intermediate product distributions and, under appropriate conditions, recover the desired endpoint in ... | accept |
| DOC-061 | 10 | caveat | It does not mean that every intermediate particle distribution equals the Gaussian-noised clean product; this matters because the sampling gap is defined by comparing denoisers of those two different ... | accept |
| DOC-062 | 11 | claim | Can 8 to 16 particles be exact? No theoretical guarantee establishes that eight or sixteen particles suffice for exact sampling of the CLEVR product (dimension 64 x 64 x 3 = 12,288). | accept |
| DOC-063 | 11 | figure | 'Understanding particle degeneracy': illustrative importance weights for 16 particles decaying sharply by particle index; weight concentration 'Moderate'; actual particles 16, effective sample size ... | accept |
| DOC-064 | 11 | metric | Effective sample size ESS = (sum_i w_i)^2 / sum_i w_i^2; record it throughout the trajectory together with the number of surviving distinct particle ancestors. | accept |
| DOC-065 | 11 | caveat | Resampling can make the current weights equal again without restoring the diversity previously lost. | accept |

**2.2 Derive the weighting specifically for your signed product**

| ID | Page | Kind | Summary | Disposition |
|---|---|---|---|---|
| DOC-066 | 11-12 | derivation | Using C_u = (s_R - s_E)^T (s_B - s_E), the forward product evolution has the extra term -q_u (C_u - E_{q_u} C_u); reversing time with r = U - u, the source term becomes q_u (C_u - E_{q_u} C_u). | investigate-further |
| DOC-067 | 12 | equation | For the appropriate reverse-SDE proposal this gives a continuous-time unnormalised weight increment proportional to d log w = C_u(x_r) dr, a route to a simple expert-only weighting in the red + blue ... | investigate-further |
| DOC-068 | 12 | caveat | The implementation must account for its chosen proposal dynamics, noise schedule, initial distribution and numerical discretisation; it should not apply weights according to the sign of a visually ... | accept |
| DOC-069 | 12 | literature-reference | Paper origin: Feynman-Kac Correctors, ICML 2025; the signed-product derivation is the author's adaptation. | accept |
| DOC-070 | 12 | recommendation | Already tried: Running. | accept |

**2.3 The correct experiment for establishing whether sampling is the problem**

| ID | Page | Kind | Summary | Disposition |
|---|---|---|---|---|
| DOC-071 | 12 | recommendation | Validate the Feynman-Kac method in three environments of increasing difficulty. | accept |
| DOC-072 | 12 | control | Environment table row: existing disjoint-channel toy; known: exact sampling gap is zero; test: FKC should not introduce systematic changes beyond numerical and Monte Carlo error. | accept |
| DOC-073 | 12 | control | Environment table row: new coupled Gaussian-mixture toy; known: a constructed nonzero, analytically calculable sampling gap; test: can FKC recover the known product? | accept |
| DOC-074 | 12 | proposed-experiment | Environment table row: CLEVR; known: product sampling gap unknown; test: does FKC improve contact, counting and distributional fidelity? | accept |
| DOC-075 | 12 | claim | The second experiment is especially important: the existing exact toy is a case where no corrector should be necessary and does not establish that the Feynman-Kac implementation can correct a nonzero ... | accept |
| DOC-076 | 12 | proposed-experiment | For a small Gaussian example use a shared background distribution and concept-dependent covariance matrices; the product of Gaussian densities, when normalisable, is another Gaussian with exactly ... | accept |
| DOC-077 | 12 | literature-reference | Paper origins for the validation ladder: Du et al., ICML 2023; Skreta et al., ICML 2025. | accept |
| DOC-078 | 12 | claim | Already tried: The zero-gap toy is complete; a nonzero-gap analytical benchmark is not documented. | merge |
| DOC-079 | 13 | proposed-experiment | Recommended particle sweep row: 1 particle, unweighted baseline. | accept |
| DOC-080 | 13 | proposed-experiment | Recommended particle sweep row: 4 particles, comparison with existing best-of-four compute. | accept |
| DOC-081 | 13 | proposed-experiment | Recommended particle sweep row: 8 particles, practical low-budget test. | accept |
| DOC-082 | 13 | proposed-experiment | Recommended particle sweep row: 16 particles, main FKC experiment. | accept |
| DOC-083 | 13 | proposed-experiment | Recommended particle sweep row: 32 to 64 particles, convergence diagnostic on a smaller evaluation subset. | accept |
| DOC-084 | 13 | metric | Measure the quality of the sampling result, ESS, trajectory diversity, actual expert evaluations and wall-clock cost. | accept |
| DOC-085 | 13 | claim | Already tried: The 8 to 16 particle FKC investigation is running; the convergence study and equal-compute comparison are extensions. | merge |
| DOC-086 | 13 | claim | Interpretation table row: FKC closes the known gap on the coupled toy, so the implementation has passed an important positive control. | accept |
| DOC-087 | 13 | claim | Interpretation table row: FKC repairs CLEVR blending, so sampling was contributing to the failure. | accept |
| DOC-088 | 13 | claim | Interpretation table row: FKC improves product fidelity but blending remains, which is evidence that the intended product itself lacks the necessary interaction. | accept |
| DOC-089 | 13 | claim | Interpretation table row: FKC fails and particles collapse, so the experiment is inconclusive about the size of the sampling gap. | accept |
| DOC-090 | 13 | claim | Interpretation table row: FKC changes little and the product approximation is independently validated, which is stronger evidence that interaction, rather than sampling, dominates. | accept |
| DOC-091 | 13 | caveat | A negative result with eight particles alone is not sufficient to conclude that the entire remaining error is interaction. | accept |

**2.4 Can we use a deterministic correction instead?**

| ID | Page | Kind | Summary | Disposition |
|---|---|---|---|---|
| DOC-092 | 13 | claim | A deterministic correction is possible in principle; in practice there is no generally available cheap deterministic correction obtained just by adding the three expert scores. | accept |
| DOC-093 | 13 | equation | Deterministic transport velocity v_u = -(1/2) s_sum + w_u, where the extra field must satisfy div(q_u w_u) = q_u (C_u - E_{q_u} C_u). | investigate-further |
| DOC-094 | 13 | equation | One formulation w_u = grad phi_u gives a weighted Poisson equation div(q_u grad phi_u) = q_u (C_u - E_{q_u} C_u); solving it directly in 12,288 dimensions is unlikely to be cheap. | accept |
| DOC-095 | 13 | literature-reference | Published inspiration: Skreta et al., ICML 2025; Arbel et al., Annealed Flow Transport Monte Carlo, ICML 2021, which learns transport maps between intermediate target distributions. | accept |
| DOC-096 | 14 | recommendation | No equivalent learned deterministic transport correction is documented; do not prioritise solving this high-dimensional equation directly. | accept |

**2.5 My preferred cheaper alternative: distil the product correction**

| ID | Page | Kind | Summary | Disposition |
|---|---|---|---|---|
| DOC-097 | 14 | proposed-experiment | Preferred cheaper alternative: if Feynman-Kac eventually gives a reliable approximation to the product, use it offline to train a small sampling-gap corrector, giving cheap inference with no joint ... | defer |
| DOC-098 | 14 | figure | Flow diagram: red, blue and empty experts feed 'Expensive Feynman-Kac sampling', then 'Approximate product samples', then 'Learn sampling-gap correction', then 'Cheap inference, no joint images used'. | accept |
| DOC-099 | 14 | equation | Train a denoiser on samples from the approximated product with the normal objective: L_gap = E_{x0 ~ p_hat_P, sigma, eps}[ w(sigma) // x0 - D_sum(x_sigma) - G_phi(x_sigma) //^2 ]. | accept |
| DOC-100 | 14 | proposed-architecture | Freeze G_phi, then train a second correction H_theta on real joint data: D_final = D_sum + G_phi (product sampling) + H_theta (joint adaptation). | defer |
| DOC-101 | 14 | literature-reference | Published origins: Feynman-Kac Correctors, ICML 2025; Salimans and Ho, Progressive Distillation for Fast Sampling of Diffusion Models, ICLR 2022. | accept |
| DOC-102 | 14 | claim | Already tried: Partial overlap: a correction was trained directly on joint examples and a density-ratio teacher was previously investigated; distilling product samples from a validated sampling ... | merge |
| DOC-103 | 14 | caveat | This should be conditional on FKC passing its analytical validation; distilling a poor product sampler merely transfers its mistakes to another network. | accept |

**2.6 What about the classifier-weighted FKC experiment?**

| ID | Page | Kind | Summary | Disposition |
|---|---|---|---|---|
| DOC-104 | 15 | literature-reference | Wu et al., Practical and Asymptotically Exact Conditional Sampling in Diffusion Models, NeurIPS 2023, introduces the Twisted Diffusion Sampler. | accept |
| DOC-105 | 15 | equation | Ideally p_J(x) proportional to p_P(x) L(x), with L(x) proportional to p_J(x)/p_P(x); a calibrated classifier trained to distinguish joint from product samples can, under the appropriate class-prior ... | accept |
| DOC-106 | 15 | caveat | If the product distribution almost never generates non-hybridised touching scenes, the classifier must estimate an extreme density ratio, and resampling cannot recover useful regions the proposal ... | accept |
| DOC-107 | 15 | claim | Already tried: The classifier-weighted experiment is running; the previous density-ratio teacher failed on the toy, and classifier-gradient guidance was unsuccessful. | merge |
| DOC-108 | 15 | hypothesis | Prediction: the classifier-weighted route has greater value as a principled baseline and scientific diagnostic than as the eventual low-compute generation method. | accept |
### 3: Which architecture best fits local and global interactions?

**3 Which architecture best fits local and global interactions?**

| ID | Page | Kind | Summary | Disposition |
|---|---|---|---|---|
| DOC-109 | 15 | claim | The latest evidence changes the architectural recommendation: self-attention, a transformer branch, cross-attention and slots have been tested without a convincing improvement. | accept |
| DOC-110 | 15 | recommendation | Do not simply repeat those experiments with more layers. | accept |

**3.1 Why generic global modules probably failed**

| ID | Page | Kind | Summary | Disposition |
|---|---|---|---|---|
| DOC-111 | 15 | claim | There is a distinction between giving a model global information and giving it a mechanism that makes use of global information. | accept |
| DOC-112 | 15 | claim | Mechanism table row: self-attention provides communication across the image but does not guarantee correct object cardinality. | accept |
| DOC-113 | 15 | claim | Mechanism table row: a transformer branch provides a flexible global representation but does not guarantee distinct object identities. | accept |
| DOC-114 | 15 | claim | Mechanism table row: cross-attention between experts provides access to information from both experts but does not guarantee preservation of their separate objects. | accept |
| DOC-115 | 15 | claim | Mechanism table row: object slots provide a potential object-level representation but do not guarantee one correctly identified object per slot. | accept |
| DOC-116 | 16 | claim | Mechanism table row: centre supervision provides explicit evidence of instance locations but does not guarantee enforcement during sampling. | accept |
| DOC-117 | 16 | claim | Mechanism table row: layout repair provides direct intervention on instances but does not automatically give realistic geometry or contact. | accept |
| DOC-118 | 16 | claim | The last two mechanisms (centre supervision, layout repair) are the ones that demonstrated substantial improvements. | accept |
| DOC-119 | 16 | literature-reference | Consistent with Binyamin et al., Make It Count, CVPR 2025, which explicitly identifies and counts instances within the diffusion process rather than relying on stronger global features. | accept |
| DOC-120 | 16 | literature-reference | It also fits Bradley's ICML 2026 result: a particular type of locality in conditional scores supports length generalisation, and enforcing that locality can rescue previously failing models. | investigate-further |
| DOC-121 | 16 | hypothesis | Neither paper proves why the specific transformer experiments failed; potential explanations are insufficient instance supervision, optimisation difficulty and ineffective routing from the global ... | defer |

**3.2 My recommended architecture: local correction plus explicit object relations**

| ID | Page | Kind | Summary | Disposition |
|---|---|---|---|---|
| DOC-122 | 16 | proposed-architecture | Keep the successful convolutional correction and add a small, structured object-level module rather than another generic transformer. | accept |
| DOC-123 | 16 | literature-reference | Battaglia et al., Interaction Networks for Learning about Objects, Relations and Physics, NeurIPS 2016: objects as nodes, relations as edges, a shared learned function on object pairs, generalising ... | accept |
| DOC-124 | 17 | figure | Architecture diagram: 'Noisy image + expert predictions' feeds a 'Local CNN (contact and shading)' and a 'Centre head (explicit instances)'; the centre head feeds an 'Object interaction graph'; both ... | accept |
| DOC-125 | 17 | proposed-architecture | Represent each detected object by o_i = (c_i, l_i, r_i, f_i): colour or expert identity, centre, size or extent, and pooled features from the appropriate expert. | accept |
| DOC-126 | 17 | equation | Interaction message for a nearby pair: m_ij = phi_theta(f_i, f_j, l_j - l_i, r_i, r_j, sigma); messages update object-local features and the resulting correction is rasterised into the relevant image ... | accept |
| DOC-127 | 17 | equation | For instance Delta_local(x) = sum over (i,j) in E of M_ij(x) g_theta(x, m_ij), where M_ij is a soft spatial support for the interaction. | accept |
| DOC-128 | 18 | hypothesis | The intention is that the same learned function handles two interacting objects whether there are two objects in the scene or six. | investigate-further |
| DOC-129 | 18 | recommendation | Already tried: Partial overlap: object slots, centre heads and depth heads were investigated. | defer |

**3.3 Inductive biases that are worth testing**

| ID | Page | Kind | Summary | Disposition |
|---|---|---|---|---|
| DOC-130 | 18 | proposed-architecture | Inductive-bias table row. | accept |
| DOC-131 | 18 | proposed-architecture | Inductive-bias table row. | accept |
| DOC-132 | 18 | proposed-architecture | Inductive-bias table row. | defer |
| DOC-133 | 18 | proposed-architecture | Inductive-bias table row. | merge |
| DOC-134 | 18 | proposed-architecture | Inductive-bias table row. | accept |
| DOC-135 | 18 | proposed-architecture | Inductive-bias table row. | accept |
| DOC-136 | 18 | hypothesis | An inductive bias restricts which solutions the network can learn, while adding a transformer largely increases the solutions available; with limited joint data a more constrained hypothesis space ... | accept |

**3.4 Should the correction be restricted to the overlap?**

| ID | Page | Kind | Summary | Disposition |
|---|---|---|---|---|
| DOC-137 | 18 | recommendation | Test a soft locality constraint rather than a hard overlap mask. | accept |
| DOC-138 | 19 | figure | 'Where the interaction correction may be needed': overlapping red and blue discs with grey floor shadows; an orange dashed box marks contact and occlusion, a purple dashed ellipse marks potential ... | accept |
| DOC-139 | 19 | proposed-architecture | Residual parameterisation Delta_theta = M_contact (.) Delta_contact + M_halo (.) Delta_context + Delta_global, with (.) the elementwise product. | defer |
| DOC-140 | 19 | caveat | The masks should be soft and potentially noise-dependent: at high noise exact object boundaries may be unknown, so a strict spatial mask could suppress useful corrections before the layout has formed. | accept |
| DOC-141 | 19 | literature-reference | Published origins: Bradley, ICML 2026; Patch Diffusion, NeurIPS 2023; GLIGEN, CVPR 2023. | accept |
| DOC-142 | 19 | claim | Already tried: Partial overlap: spatial gating and boundary weighting were tested; boundary weighting improved contact but not counts. | merge |
| DOC-143 | 19 | recommendation | Prioritise this architecture for the 50 to 500 example regime, not for further indiscriminate optimisation of the full-data counting score. | accept |
### 4: Should the correction be small and trained from scratch or initialised from an expert?

**4.1 What ControlNet actually suggests**

| ID | Page | Kind | Summary | Disposition |
|---|---|---|---|---|
| DOC-144 | 19-20 | literature-reference | Zhang, Rao and Agrawala, Adding Conditional Control to Text-to-Image Diffusion Models, ICCV 2023: ControlNet freezes a diffusion backbone, reuses pretrained blocks in a trainable branch connected ... | accept |
| DOC-145 | 20 | recommendation | Do not zero-initialise the entire copied expert network: retain its learned weights and zero-initialise its residual connection to the composed prediction. | accept |
| DOC-146 | 20 | figure | Diagram: 'Frozen experts, existing composition' and 'Copied network, pretrained weights retained' feeding a 'Zero-initialised output', joined into 'Expert sum + learned residual'. | accept |
| DOC-147 | 20 | claim | The running ControlNet-style experiment is therefore well motivated. | accept |
| DOC-148 | 20 | caveat | ControlNet does not establish that a 124-million-parameter copy will learn cross-expert interactions from 50 joint examples; its notion of a relatively small training set is considerably larger than ... | accept |
| DOC-149 | 20 | claim | Already tried: Running: the 124M pretrained-copy correction is listed in the summary. | merge |

**4.2 There is a missing middle ground**

| ID | Page | Kind | Summary | Disposition |
|---|---|---|---|---|
| DOC-150 | 20 | recommendation | Compare three levels of feature reuse. | accept |
| DOC-151 | 21 | figure | Panel: current learned correction 9.9M trainable parameters; copied expert correction 124M (trainable if the entire copy is updated); 'Proposed middle ground': red, blue and empty features feed a ... | accept |
| DOC-152 | 21 | hypothesis | Method A receives only the experts' final clean-image predictions, which may discard useful intermediate representations of shape, geometry, instance identity and depth. | accept |
| DOC-153 | 21 | proposed-architecture | Extract frozen expert features at several resolutions and train a lightweight network to combine them: F_k = A_k(F_{R,k}, F_{B,k}, F_{E,k}), A_k a small trainable fusion adapter at resolution k; the ... | modify |
| DOC-154 | 21 | literature-reference | Mou et al., T2I-Adapter, AAAI 2024, for lightweight adapters that exploit the knowledge of frozen diffusion backbones. | accept |
| DOC-155 | 21 | literature-reference | Xie et al., DiffFit, ICCV 2023, for parameter-efficient adaptation of pretrained diffusion models. | accept |
| DOC-156 | 21 | literature-reference | ControlNet, ICCV 2023, for pretrained feature reuse and zero-initialised residual connections. | accept |
| DOC-157 | 21 | claim | Already tried: New according to the summary: reading the three final expert predictions is established and the expert-copy experiment is running; multiscale intermediate feature fusion from all three ... | merge |
| DOC-158 | 21 | recommendation | This would be the author's preferred new architecture for sample efficiency: it exploits pretrained knowledge without requiring 124 million parameters to adapt to a small joint dataset. | accept |
| DOC-159 | 21-22 | caveat | Independently trained networks do not necessarily have aligned internal feature channels; use separate learned projections or object-level pooling before fusion rather than directly adding ... | accept |

**4.3 Isolate the effect of pretraining from the effect of size**

| ID | Page | Kind | Summary | Disposition |
|---|---|---|---|---|
| DOC-160 | 22 | confound | The current copied-network experiment changes both architecture and initialisation; if it works it will not be clear whether the improvement came from pretraining, larger capacity or a more effective ... | accept |
| DOC-161 | 22 | control | Controlled comparison variant A: 9.9M correction CNN, random initialisation; status established. | accept |
| DOC-162 | 22 | control | Controlled comparison variant B: 124M expert architecture, random initialisation; status new control. | accept |
| DOC-163 | 22 | proposed-experiment | Controlled comparison variant C: 124M expert architecture, pretrained expert initialisation; status running. | accept |
| DOC-164 | 22 | proposed-experiment | Controlled comparison variant D: small feature-fusion adapter on frozen pretrained expert features; status new. | accept |
| DOC-165 | 22 | proposed-experiment | Controlled comparison variant E: expert architecture with limited trainable layers or LoRA, pretrained expert initialisation; status new correction variant. | defer |
| DOC-166 | 22 | control | All variants should retain the additive output structure and, where applicable, a zero-initialised residual connection. | accept |
| DOC-167 | 22 | literature-reference | Paper origins: ControlNet, T2I-Adapter and DiffFit; this comparison is the author's proposed experimental control. | accept |
| DOC-168 | 22 | claim | Already tried: The 192-to-384-width comparison controls one form of capacity increase; it does not isolate the advantage of the pretrained-copy initialisation. | accept |
| DOC-169 | 22 | recommendation | Evaluate the alternatives particularly at 100 and 500 joint examples. | accept |
| DOC-170 | 22 | hypothesis | If pretrained initialisation helps only at 7,274 examples and offers no improvement at 100, that would not support the sample-efficiency explanation. | accept |
### 5: If both experts counted perfectly, would the composition count perfectly?

**5 If both experts counted perfectly, would the composition count perfectly?**

| ID | Page | Kind | Summary | Disposition |
|---|---|---|---|---|
| DOC-171 | 22 | claim | If both experts counted perfectly, the composition would not necessarily count perfectly: perfect individual experts are neither sufficient nor necessary for perfect counting after composition; the ... | accept |

**5.1 Counting can fail even when both experts are correct**

| ID | Page | Kind | Summary | Disposition |
|---|---|---|---|---|
| DOC-172 | 23 | figure | Illustrative counterexample: three red objects (counted correct) and three blue objects (counted correct) compose into 'three hybrid objects' drawn purple. | accept |
| DOC-173 | 23 | claim | Independently correct counts do not establish a compatible joint spatial arrangement. | accept |
| DOC-174 | 23 | hypothesis | Failure-mechanism table row: collision, two objects occupy the same region and merge. | accept |
| DOC-175 | 23 | hypothesis | Failure-mechanism table row: occlusion, one object hides enough of another that it cannot be recognised. | accept |
| DOC-176 | 23 | hypothesis | Failure-mechanism table row: fragmentation, one object becomes two disconnected structures. | accept |
| DOC-177 | 23 | hypothesis | Failure-mechanism table row: competition, one expert suppresses part of the other expert's contribution. | accept |
| DOC-178 | 23 | literature-reference | Published origins: Bradley et al., Mechanisms of Projective Composition, ICML 2025; Binyamin et al., Make It Count, CVPR 2025. | accept |
| DOC-179 | 23 | claim | Already tried: The expert-count adaptation is directly relevant: improving independent counting from 411 to 527 did not produce a comparable improvement in composed counting. | accept |

**5.2 When would perfect experts guarantee perfect composition?**

| ID | Page | Kind | Summary | Disposition |
|---|---|---|---|---|
| DOC-180 | 23-24 | equation | Let C_R = {x : N_R(x) = n_R} and C_B = {x : N_B(x) = n_B}. | accept |
| DOC-181 | 24 | caveat | These assumptions do not describe the independently trained red-only and blue-only experts well: a red-only expert may implicitly specify that there are no blue objects, and the blue-only expert that ... | investigate-further |
| DOC-182 | 24 | claim | The disjoint-channel toy avoids some of this incompatibility through coordinate factorisation; CLEVR does not. | accept |
| DOC-183 | 24 | literature-reference | Paper origin: Bradley et al., ICML 2025, for projective composition and the importance of compatible distributional structure. | accept |
| DOC-184 | 24 | claim | Already tried: The disjoint-channel toy supports this argument; perfect-count experts in a shared, controlled scene representation have not yet been evaluated. | accept |

**5.3 I would remove the word 'ceiling' from the independent expert count result**

| ID | Page | Kind | Summary | Disposition |
|---|---|---|---|---|
| DOC-185 | 24 | recommendation | Remove the word 'ceiling' from the independent expert count result: the statement that no correction can recover objects an expert does not draw is too strong, because the correction sees the noisy ... | accept |
| DOC-186 | 24 | figure | Bar chart 'Independent counting versus corrected composition': original independent experts 411; best composed version 442; best composed version with 4 tries 514; count-adapted independent experts ... | accept |
| DOC-187 | 25 | recommendation | Describe 411 as the 'standalone expert counting reference' instead of a ceiling; this is more defensible theoretically and lets the correction be credited for genuinely recovering information. | accept |

**5.4 How to isolate the different sources of count error**

| ID | Page | Kind | Summary | Disposition |
|---|---|---|---|---|
| DOC-188 | 25 | recommendation | The proposed count-right-expert experiment is useful but should be made more controlled. | accept |
| DOC-189 | 25 | confound | Generating the red expert alone, the blue expert alone and their composition from the same seed does not guarantee that the objects occupy corresponding positions; each sampling trajectory can evolve ... | accept |
| DOC-190 | 25 | proposed-experiment | Oracle-layout experiment: one underlying scene graph (fixed positions, object shapes, sizes, colours, camera and lighting) rendered four ways (empty, red only, blue only, joint), since CLEVR is ... | accept |
| DOC-191 | 25 | figure | 'Controlled scene-graph experiment': 'One underlying scene graph, fixed positions, object shapes, sizes, colours, camera and lighting' drawn as two red and two blue discs, branching to four renders ... | accept |
| DOC-192 | 25 | proposed-experiment | Use of the oracle-layout renders: whether the experts independently preserve the requested objects. | accept |
| DOC-193 | 25 | proposed-experiment | Use of the oracle-layout renders: whether composition loses an object despite both objects being represented in the relevant intermediate predictions. | accept |
| DOC-194 | 25 | proposed-experiment | Use of the oracle-layout renders: whether the correction resolves physical interactions such as shadows and occlusion. | accept |
| DOC-195 | 25 | proposed-experiment | Use of the oracle-layout renders: whether an explicit layout removes the remaining counting errors. | accept |
| DOC-196 | 25 | caveat | The pixel difference between the counterfactual renders is not itself the denoising interaction gap; the renders provide controlled ground truth for investigating which visual mechanisms the ... | accept |
| DOC-197 | 25 | literature-reference | Published origins: Johnson et al., CLEVR: A Diagnostic Dataset for Compositional Language and Elementary Visual Reasoning, CVPR 2017; GLIGEN, CVPR 2023; Bradley et al., ICML 2025. | accept |
| DOC-198 | 26 | claim | Already tried: Partially: the exact toy, the centred-expert experiment and the count-right-expert plan investigate related issues; matched counterfactual renders with identical scene parameters are ... | merge |
| DOC-199 | 26 | control | Oracle layouts should be used as diagnostic controls, not as hidden additional information supplied only to the method in the headline comparison. | accept |

**5.5 Focus on over-generation now**

| ID | Page | Kind | Summary | Disposition |
|---|---|---|---|---|
| DOC-200 | 26 | figure | Donut chart 'Remaining count failures in the best version': 184 failures; too many objects 101 cases (54.9%); too few objects 68 cases (37.0%); wrong colour split 15 cases (8.2%). | accept |
| DOC-201 | 26 | claim | More than half of the remaining failures involve too many objects rather than missing objects. | accept |
| DOC-202 | 26 | figure | Two tiles: three red + three blue, 44.5% (114 failures out of 256); remaining count conditions, 18.9% (70 failures out of 370). | accept |
| DOC-203 | 26 | recommendation | The next improvements should be directed toward crowded configurations and reliable removal, rather than simply improving the ability to insert objects. | accept |
| DOC-204 | 26 | proposed-architecture | A better repair mechanism: instead of treating the current count as one number, maintain a temporary registry of the detected instances. | defer |
| DOC-205 | 27 | figure | Illustrative object registry: four red objects R1 to R4, R4 outlined; 'Requested: 3, Detected: 4'; 'Select the redundant instance for removal'. | accept |
| DOC-206 | 27 | proposed-architecture | Removal-choice criterion for the instance registry: detection confidence and consistency across previews. | accept |
| DOC-207 | 27 | proposed-architecture | Removal-choice criterion for the instance registry: whether removal restores the requested colour-specific count. | accept |
| DOC-208 | 27 | proposed-architecture | Removal-choice criterion for the instance registry: whether removal preserves required red-blue contact. | accept |
| DOC-209 | 27 | proposed-architecture | Removal-choice criterion for the instance registry: whether the object is a genuine extra instance or a fragmented part of another object. | accept |
| DOC-210 | 27 | recommendation | After editing, use noise-consistent spatial conditioning to preserve the edit. | accept |
| DOC-211 | 27 | literature-reference | Published origins: CountGen, CVPR 2025, for instance detection and count repair; Lugmayr et al., RePaint: Inpainting Using Denoising Diffusion Probabilistic Models, CVPR 2022, for maintaining known ... | accept |
| DOC-212 | 27 | claim | Already tried: Partial overlap: the existing repair already inserts and removes objects and holds edits for eight steps; the new proposal is an instance-consistency and contact-aware selection ... | merge |
| DOC-213 | 27 | claim | Conclusion on counting: counting is mathematically part of the difference between the desired joint distribution and the composed distribution, but computationally it may be better handled through an ... | accept |
| DOC-214 | 27 | recommendation | Separate 'what should exist' from 'how the existing objects interact': the first can be handled through layout, instance representations and repair; the second is where the learned interaction ... | accept |
### 6: What additional confounds should be isolated?

**6 What additional confounds should be isolated?**

| ID | Page | Kind | Summary | Disposition |
|---|---|---|---|---|
| DOC-215 | 28 | claim | Isolating confounds is particularly important for scrutiny at NeurIPS, ICLR or ICML. | accept |

**6.1 The joint-model comparison is not yet fully architecture-matched**

| ID | Page | Kind | Summary | Disposition |
|---|---|---|---|---|
| DOC-216 | 28 | table | Strongest current comparison: joint model + layout repair 407 both counts correct, 511 contact correct; correction + centre head + layout repair 442 and 562; difference +35 and +51. | accept |
| DOC-217 | 28 | confound | The correction-based model also receives object-centre supervision; a reviewer could reasonably ask whether the advantage comes from composition or from the auxiliary supervision. | accept |
| DOC-218 | 28 | proposed-experiment | Run a factorial comparison: {joint model, Method A} by {neither, centre head, repair, both}. | accept |
| DOC-219 | 28 | proposed-experiment | Factorial row, joint model: neither = existing (automatic, not blind); centre head = needed; repair = 407; both = needed. | accept |
| DOC-220 | 28 | table | Factorial row, Method A: neither 354; centre head 401 (marked with a dagger); repair 405 (dagger); both 442. | accept |
| DOC-221 | 28 | caveat | Footnotes: the original joint-model result is automatic rather than blind; the daggered values are from an earlier research summary, so verify that protocols are identical before combining them in a ... | accept |
| DOC-222 | 28 | literature-reference | Published inspiration: CountGen, CVPR 2025, for the explicit repair mechanism; Bouthillier et al., Accounting for Variance in Machine Learning Benchmarks, MLSys 2021, for fair comparison across ... | accept |
| DOC-223 | 28 | recommendation | Already tried: Partially: the joint model has been given layout repair; a joint model with both equivalent centre supervision and repair is not documented. | accept |

**6.2 Equal joint data does not mean equal total training data**

| ID | Page | Kind | Summary | Disposition |
|---|---|---|---|---|
| DOC-224 | 28 | table | Resources available to the composition method: red-only training images 15,000; blue-only 15,000; empty-scene 5,000; joint training images variable; frozen expert parameters 372M in total; current ... | accept |
| DOC-225 | 28 | claim | Access to the pretrained experts is completely legitimate because the research setting assumes pretrained experts are available. | accept |
| DOC-226 | 29 | caveat | Comparing against a joint model trained from scratch only on the small joint set does not establish that composition is the best way to exploit all available training information. | accept |
| DOC-227 | 29 | proposed-experiment | Scenario A, pretrained experts already exist: which approach is best when the existing models are available but joint data are scarce? | accept |
| DOC-228 | 29 | control | Scenario B, all unpaired training data are available: is keeping the models separate and composing them better than pretraining a single model on the union of all unpaired data (red-only, blue-only, ... | accept |
| DOC-229 | 29 | literature-reference | Published inspiration: ControlNet, ICCV 2023; DiffFit, ICCV 2023; Liang et al., NeurIPS 2024. | accept |
| DOC-230 | 29 | claim | Already tried: The scratch-trained joint model is established; a pooled-pretraining baseline using the same lone-scene datasets is not documented. | merge |
| DOC-231 | 29 | recommendation | The two scenarios support different claims; the paper need not win both to establish a useful result, but should not conflate them. | accept |

**6.3 The correction is trained on clean-data trajectories but deployed on composed trajectories**

| ID | Page | Kind | Summary | Disposition |
|---|---|---|---|---|
| DOC-232 | 29 | confound | The correction is trained on clean-data trajectories but deployed on composed trajectories: in training x_sigma = x_0 + sigma eps with x_0 ~ p_J; at inference x_sigma ~ p_sampler,sigma; these ... | accept |
| DOC-233 | 29 | figure | Schematic of distribution shift: left 'Training distribution', a trajectory inside an ellipse; right 'Inference trajectory', a trajectory that leaves the ellipse and ends outside it. | accept |
| DOC-234 | 30 | caveat | A correction can perform well on noised real joint scenes but fail on intermediate states containing unnatural hybrids, extra objects or distorted geometry. | accept |
| DOC-235 | 30 | proposed-experiment | First measure the shift: for training and inference states at comparable noise levels, compare the distributions of correction magnitudes, predicted centre-map errors, expert disagreements, ... | accept |
| DOC-236 | 30 | proposed-experiment | If the discrepancy is large, investigate controlled training perturbations that reproduce plausible composition errors, such as merged or duplicated objects. | defer |
| DOC-237 | 30 | caveat | Do not simply assign the original clean image as the target for an unrelated generated trajectory; there must be a justified correspondence between the corrupted input and the clean target. | accept |
| DOC-238 | 30 | literature-reference | Published inspiration: Karras et al., Analyzing and Improving the Training Dynamics of Diffusion Models, CVPR 2024, for the effects of intermediate prediction errors. | accept |
| DOC-239 | 30 | literature-reference | A particularly relevant October 2026 preprint, Ahn et al., Correction Training for Diffusion Models, explicitly investigates correction networks and repeated application during sampling; the author ... | accept |
| DOC-240 | 30 | claim | Already tried: The twice-per-step correction is established; an explicit training-versus-sampling distribution-shift investigation is not documented. | merge |

**6.4 Do not assume equal relative compute without measuring actual operations**

| ID | Page | Kind | Summary | Disposition |
|---|---|---|---|---|
| DOC-241 | 30 | caveat | The best version with four attempts uses 4.2 times the reported Method A generation cost against 4 times for Method A with four attempts: a near-matched comparison, not strictly identical compute. | accept |
| DOC-242 | 30 | metric | Compute-report table row: expert network evaluations, which account for the three frozen models. | accept |
| DOC-243 | 30 | metric | Compute-report table row: correction evaluations, which account for twice-per-step refinement. | accept |
| DOC-244 | 30 | metric | Compute-report table row: preview evaluations, which account for layout repair and candidate selection. | accept |
| DOC-245 | 30 | metric | Compute-report table row: counter or detector evaluations, which account for the external selection mechanism. | accept |
| DOC-246 | 30 | metric | Compute-report table row: FLOPs or measured GPU time, which allow comparison between different architectures. | accept |
| DOC-247 | 30 | metric | Compute-report table row: peak GPU memory, important for deployment. | accept |
| DOC-248 | 30 | metric | Compute-report table row: training cost, which separates expert pretraining from joint adaptation. | accept |
| DOC-249 | 30 | recommendation | The 6% generation overhead reported for repair should be measured consistently across methods and include its preview and edit-maintenance operations. | accept |
| DOC-250 | 30 | literature-reference | Published inspiration: Karras et al., CVPR 2024, for model-complexity versus quality comparisons. | accept |
| DOC-251 | 31 | claim | Already tried: Relative compute is already reported; a fully decomposed compute accounting is not documented. | merge |

**6.5 The evaluation must measure more than correct counts**

| ID | Page | Kind | Summary | Disposition |
|---|---|---|---|---|
| DOC-252 | 31 | claim | A model can produce the correct number of objects while producing an unrealistic or unrepresentative scene. | accept |
| DOC-253 | 31 | figure | Three panels: 'Correct count, but no contact' (three red and three blue apart); 'Correct contact, but repetitive layout' (three touching red-blue pairs in a grid); 'Desired behaviour: correct count, ... | accept |
| DOC-254 | 31 | metric | Report the all-three-correct metric as a principal endpoint. | accept |
| DOC-255 | 31 | metric | Evaluation table row: exact count and colour binding; inspiration GenEval, NeurIPS 2023; status established. | accept |
| DOC-256 | 31 | metric | Evaluation table row: actual red-blue contact; inspiration CLEVR, CVPR 2017; status established. | accept |
| DOC-257 | 31 | metric | Evaluation table row: physically plausible occlusion; inspiration CLEVR's scene-level reasoning; status needs a stricter rubric. | accept |
| DOC-258 | 31 | metric | Evaluation table row: layout diversity and coverage; inspiration Kynkaanniemi et al., Improved Precision and Recall Metric, NeurIPS 2019; status new. | accept |
| DOC-259 | 31 | metric | Evaluation table row: training-image nearest neighbours; inspiration Carlini et al., Extracting Training Data from Diffusion Models, USENIX Security 2023; status new. | accept |
| DOC-260 | 31 | metric | Evaluation table row: unseen layouts, shapes and lighting; inspiration Bradley et al., ICML 2025 and 2026; status partial overlap with the existing count-transfer test. | accept |
| DOC-261 | 31 | recommendation | If depth order is not supplied as a condition, evaluate whether the generated occlusion is physically plausible, rather than whether it agrees with an arbitrarily chosen ground-truth foreground ... | accept |

**6.6 Additional controls I would consider essential**

| ID | Page | Kind | Summary | Disposition |
|---|---|---|---|---|
| DOC-262 | 31 | control | Essential-controls table row: training-seed variance; control: blindly evaluate all three trained seeds; inspiration Bouthillier et al., MLSys 2021; status running or outstanding. | accept |
| DOC-263 | 31 | control | Essential-controls table row: empty-model errors; control: compare matched empty models and analytically controlled backgrounds; inspiration Projective Composition, ICML 2025; status running. | accept |
| DOC-264 | 32 | control | Essential-controls table row: the correction may ignore the experts; control: remove individual inputs or supply their sum alone; inspiration ControlNet-style feature-reuse ablations; status already ... | accept |
| DOC-265 | 32 | control | Essential-controls table row: selection-counter bias; control: evaluate with independent readers and a separate detector; inspiration GenEval, NeurIPS 2023; status partially addressed. | accept |
| DOC-266 | 32 | control | Essential-controls table row: test-set overuse; control: preserve a fresh confirmation set after architecture selection; inspiration Bouthillier et al., MLSys 2021; status new precaution. | accept |
| DOC-267 | 32 | control | Essential-controls table row: unequal counts; control: test combinations such as (1,3) and (3,1); inspiration Local Mechanisms, ICML 2026; status earlier investigations, best-recipe results ... | accept |
| DOC-268 | 32 | control | Essential-controls table row: repair artefacts; control: check copied-object repetition, unnatural geometry and shadows; inspiration RePaint, CVPR 2022; status new analysis. | accept |
| DOC-269 | 32 | control | Essential-controls table row: numerical solver error; control: compare more integration steps without changing the score; inspiration Reduce, Reuse, Recycle, ICML 2023; status related sampler ... | accept |
| DOC-270 | 32 | caveat | The blind reviewers are independent reviewer agents; their 98.5% agreement is impressive but agreement is not necessarily correctness. | accept |
| DOC-271 | 32 | caveat | The existing McNemar tests quantify paired generation differences conditional on the trained models; they do not measure the uncertainty caused by training a different correction network from another ... | accept |
### 7: What would allow the correction to learn from just 50 to 500 joint examples?

**7 What would allow the correction to learn from just 50 to 500 joint examples?**

| ID | Page | Kind | Summary | Disposition |
|---|---|---|---|---|
| DOC-272 | 32 | recommendation | Make 'what would allow the correction to learn from just 50 to 500 joint examples' the centre of the entire paper: the current work demonstrated improved compositional generation, and the ... | accept |

**7.1 What the published literature suggests**

| ID | Page | Kind | Summary | Disposition |
|---|---|---|---|---|
| DOC-273 | 32 | literature-reference | Liang et al., How Diffusion Models Learn to Factorize and Compose, NeurIPS 2024: in controlled distributions, relatively few compositional examples can establish factorised compositional ... | accept |
| DOC-274 | 32 | literature-reference | Favero et al., How Compositional Generalization and Creativity Improve as Diffusion Models Are Trained, ICML 2025: learning larger contextual structures requires more data than learning smaller-scale ... | accept |
| DOC-275 | 32 | literature-reference | Wang et al., Patch Diffusion, NeurIPS 2023: multi-scale patch-wise diffusion training can improve training and data efficiency. | accept |
| DOC-276 | 33 | literature-reference | Zhang et al., ControlNet, ICCV 2023: pretrained representations can be reused when learning additional conditioning mechanisms. | accept |
| DOC-277 | 33 | literature-reference | Ruiz et al., DreamBooth, CVPR 2023: existing generative priors can enable adaptation from very few examples of a subject. | accept |
| DOC-278 | 33 | literature-reference | Gupta et al., Conditional Distribution Modelling for Few-Shot Image Synthesis with Diffusion Models, ACCV 2024: prior knowledge of training distributions can improve synthesis from limited examples ... | accept |
| DOC-279 | 33 | caveat | These papers motivate the hypothesis, but none establishes that 50 or 500 examples will be sufficient for this particular learned interaction. | accept |
| DOC-280 | 33 | hypothesis | Two reasons the minimum-data experiment has a reasonable chance of succeeding: the correction does not need to relearn how to draw red and blue objects from scratch, and many joint images may contain ... | accept |

**7.2 Learn repeated local interactions from every joint image**

| ID | Page | Kind | Summary | Disposition |
|---|---|---|---|---|
| DOC-281 | 33 | equation | A joint scene with three red and three blue objects has up to K = n_R n_B = 9 cross-colour pairwise relationships; only some touch, but every scene provides multiple opportunities to observe ... | accept |
| DOC-282 | 33 | figure | 'Local-interaction supervision planner': 100 joint training images, 3 red and 3 blue objects, assumed fraction of pairs interacting 40%, 900 candidate pair relationships, 360 illustrative observed ... | accept |
| DOC-283 | 34 | metric | Report, beside the number of joint images, N_contact = sum over k = 1..N of sum over (i,j) of 1[contact_ij], the number of observed contact instances. | accept |
| DOC-284 | 34 | proposed-experiment | Investigate whether performance is better predicted by the number of independent scenes, the number of observed contact instances, or the diversity of interaction types. | accept |
| DOC-285 | 34 | literature-reference | Published origins: Battaglia et al., NeurIPS 2016; Patch Diffusion, NeurIPS 2023; Favero et al., ICML 2025. | accept |
| DOC-286 | 34 | claim | Already tried: The contact rule has been shown to transfer across count configurations; explicit interaction-level supervision accounting and patch-based training have not been documented. | merge |

**7.3 Patch-based residual training**

| ID | Page | Kind | Summary | Disposition |
|---|---|---|---|---|
| DOC-287 | 34 | recommendation | Patch-based residual training would be the author's highest-priority architectural addition for the minimum-data experiment. | accept |
| DOC-288 | 34 | literature-reference | Wang et al., Patch Diffusion: Faster and More Data-Efficient Training of Diffusion Models, NeurIPS 2023: trains diffusion scores over patches of varying sizes with positional information and ... | accept |
| DOC-289 | 34 | proposed-architecture | Application here: retain full-image expert predictions, but train the residual correction using repeated local interaction regions, with a shared local correction network. | accept |
| DOC-290 | 34 | figure | Diagram: 'Full training scene' with an orange dashed box around a touching red-blue pair and a purple dashed box around another, extracted as 'Interaction patches', both feeding a 'Shared local ... | accept |
| DOC-291 | 35 | proposed-architecture | Patch-type table row: contact patches; the correction learns to resolve overlap and hybridisation. | accept |
| DOC-292 | 35 | proposed-architecture | Patch-type table row: non-contact object patches; the correction learns to preserve the expert predictions when no interaction is required. | accept |
| DOC-293 | 35 | proposed-architecture | Patch-type table row: larger contextual patches; the correction learns shadows, lighting and surrounding geometry. | accept |
| DOC-294 | 35 | claim | The non-contact patches are especially important: the network should learn when not to intervene. | accept |
| DOC-295 | 35 | claim | Already tried: Partial overlap: the convolutional correction and boundary weighting exploit locality; multi-scale patch-level residual training with balanced contact and non-contact examples is not ... | merge |

**7.4 Augmentation that preserves the physical meaning of the scene**

| ID | Page | Kind | Summary | Disposition |
|---|---|---|---|---|
| DOC-296 | 35 | caveat | Do not indiscriminately rotate, recolour or distort CLEVR images: an arbitrary colour transformation could change the meaning of the experts, and mirroring could alter the implied direction of the ... | accept |
| DOC-297 | 35 | proposed-experiment | Augmentation table row: translation, qualified by preserving valid floor geometry and perspective. | accept |
| DOC-298 | 35 | proposed-experiment | Augmentation table row: horizontal reflection, qualified by transforming camera or lighting conditions consistently. | accept |
| DOC-299 | 35 | proposed-experiment | Augmentation table row: exchange red and blue roles, swapping the expert inputs, colour labels and corresponding targets. | accept |
| DOC-300 | 35 | proposed-experiment | Augmentation table row: resampling image noise: already available through diffusion training; not a new independent scene. | accept |
| DOC-301 | 35 | proposed-experiment | Augmentation table row: multi-scale patch extraction, preserving the surrounding expert predictions. | merge |
| DOC-302 | 35 | proposed-experiment | Augmentation table row: relighting through the renderer, which must be treated as newly rendered joint scenes, that is, additional joint data. | accept |
| DOC-303 | 35 | caveat | If you start with 50 joint images and render 5,000 new joint scenes, the experiment is no longer a pure 50-joint-image experiment. | accept |
| DOC-304 | 35 | literature-reference | Published origins: Karras et al., Training Generative Adversarial Networks with Limited Data, NeurIPS 2020, for data-limited augmentation and avoiding leakage of augmentation artefacts; Patch ... | accept |
| DOC-305 | 35 | claim | Already tried: The summary does not document a controlled low-data augmentation study. | merge |

**7.5 Meta-learning across different interactions**

| ID | Page | Kind | Summary | Disposition |
|---|---|---|---|---|
| DOC-306 | 35 | proposed-experiment | Meta-learning across different interactions is promising but should be regarded as a later extension. | defer |
| DOC-307 | 35 | literature-reference | Finn, Abbeel and Levine, Model-Agnostic Meta-Learning for Fast Adaptation of Deep Networks, ICML 2017: learn an initialisation that adapts rapidly to a new task from a small number of examples. | accept |
| DOC-308 | 36 | figure | 'Learning an interaction prior': pair A (red and blue discs), pair B (green square and orange disc), pair C (purple triangle and grey square) feed a 'Shared interaction initialisation: learn reusable ... | accept |
| DOC-309 | 36 | claim | This could become relevant to future medical work: a correction pretrained on several common pathology combinations might be adapted to a rare combination using relatively few joint films. | accept |
| DOC-310 | 36 | caveat | Formal meta-learning is difficult to justify with only one red-blue task: several genuinely distinct expert-pair tasks are needed first, and different noise seeds or counts do not establish broad ... | accept |
| DOC-311 | 36 | claim | Already tried: Partial overlap: the count-pair generalisation experiment shows transfer across scene cardinalities, not meta-learning across different semantic expert pairs. | merge |

**7.6 A new idea: pretrain on product samples, adapt on joint samples**

| ID | Page | Kind | Summary | Disposition |
|---|---|---|---|---|
| DOC-312 | 36 | proposed-experiment | New idea following from the decomposition: use Feynman-Kac or another validated product sampler to generate a large set of product-distribution images without real joint examples, train the ... | defer |
| DOC-313 | 37 | figure | Two-stage diagram. | accept |
| DOC-314 | 37 | hypothesis | This has greater scientific value than simply using Feynman-Kac at inference: it asks whether removing the product's sampling error makes the interaction easier to learn. | accept |
| DOC-315 | 37 | literature-reference | Published origins: Feynman-Kac Correctors, ICML 2025; Progressive Distillation, ICLR 2022. | accept |
| DOC-316 | 37 | claim | Already tried: New, with partial overlap with the density-ratio teacher and the existing learned correction. | merge |
| DOC-317 | 37 | caveat | Pursue this only if the analytical sampling controls establish that the generated product samples are trustworthy. | accept |

**7.7 What would a convincing equal-data comparison look like?**

| ID | Page | Kind | Summary | Disposition |
|---|---|---|---|---|
| DOC-318 | 37 | recommendation | Recommended joint dataset sizes: 50, 100, 200, 500 and 1,000 (planned) alongside 1,500, 3,000 and 7,274 (measured or running). | accept |
| DOC-319 | 37 | figure | 'Joint-data scaling experiment' bar chart of dataset sizes, 50 to 1,000 marked planned and 1,500, 3,000 and 7,274 marked measured or running. | accept |
| DOC-320 | 38 | control | Equal-data method table row: joint model from scratch; purpose: measures the difficulty of learning the entire distribution; status already tested at larger data sizes. | accept |
| DOC-321 | 38 | control | Equal-data method table row: joint model pretrained on pooled lone scenes; purpose: strong control for access to unpaired data; status new. | accept |
| DOC-322 | 38 | control | Equal-data method table row: joint model initialised from an expert; purpose: measures ordinary pretrained adaptation; status new control. | accept |
| DOC-323 | 38 | proposed-experiment | Equal-data method table row: small Method A correction; purpose: existing interaction-learning approach; status established. | accept |
| DOC-324 | 38 | proposed-experiment | Equal-data method table row: best Method A with centre head and repair; purpose: strongest current recipe; status running at larger data sizes. | accept |
| DOC-325 | 38 | proposed-experiment | Equal-data method table row: pretrained feature-fusion correction; purpose: tests sample efficiency from expert representations; status new. | accept |
| DOC-326 | 38 | control | Equal-data method table row: paste with learned harmonisation; purpose: tests whether post-composition editing is sufficient; status not documented. | accept |
| DOC-327 | 38 | literature-reference | Paper origins for the methods: ControlNet and DiffFit for pretrained adaptation; Patch Diffusion for efficient local learning; CountGen for explicit repair; RePaint for spatially constrained ... | accept |
| DOC-328 | 38 | literature-reference | A close precedent: Jin et al., Dual-Interrelated Diffusion Model for Few-Shot Anomaly Image Generation, CVPR 2025, uses interrelated diffusion models for whole-image and anomaly-region generation; ... | investigate-further |
| DOC-329 | 38 | recommendation | Use nested training subsets where practical, but repeat the experiment across independently selected subsets: fifty particularly informative images could give a very different result from fifty ... | accept |
| DOC-330 | 38 | proposed-experiment | Acquisition regime row: random, sampling joint images from the ordinary training distribution. | accept |
| DOC-331 | 38 | proposed-experiment | Acquisition regime row: interaction-balanced, covering counts, contact locations, depth orders, object shapes and lighting conditions. | accept |
| DOC-332 | 38 | hypothesis | The two acquisition regimes test whether the number of examples or the diversity of interactions is the more important variable. | accept |
| DOC-333 | 38 | literature-reference | Paper origins for the design decisions: Liang et al., NeurIPS 2024; Favero et al., ICML 2025; Bouthillier et al., MLSys 2021. | accept |
| DOC-334 | 38 | claim | Already tried: The ordinary data-scaling experiment is planned and partially measured at larger sizes; interaction-balanced selection and repeated low-data subsets are new extensions. | merge |

**7.8 Define the sample-efficiency claim quantitatively**

| ID | Page | Kind | Summary | Disposition |
|---|---|---|---|---|
| DOC-335 | 38 | metric | Define a target performance T and the minimum number of joint examples to reach it: N*_method(T) = min{ N : M_method(N) >= T }. | accept |
| DOC-336 | 39 | metric | Joint-data efficiency ratio eta(T) = N*_joint(T) / N*_correction(T). | accept |
| DOC-337 | 39 | figure | 'Illustrative joint-data efficiency calculator': joint model examples required 3000, correction examples required 300, ratio 10.0x, reduction in required joint data 90.0%. | accept |
| DOC-338 | 39 | claim | Example: if the correction needs 300 joint examples to reach a specified contact-and-count performance that the joint model reaches only with 3,000, the paper could claim a tenfold improvement in ... | accept |
| DOC-339 | 39 | caveat | Use a combined metric: reaching the same contact performance while generating substantially worse object counts would not demonstrate equivalent overall performance. | accept |
| DOC-340 | 39 | caveat | 'Sample amplifier' needs scientific meaning: training on 100 joint scenes and generating 10,000 is not automatically a hundredfold increase in useful information, because generated scenes may contain ... | accept |
| DOC-341 | 39 | metric | Sample-amplifier evidence required: joint correctness. | accept |
| DOC-342 | 39 | metric | Sample-amplifier evidence required: novel scene configurations. | accept |
| DOC-343 | 39 | metric | Sample-amplifier evidence required: coverage of different interaction types. | accept |
| DOC-344 | 39 | metric | Sample-amplifier evidence required: absence of excessive memorisation. | accept |
| DOC-345 | 39 | metric | Sample-amplifier evidence required: improvement on a downstream task trained using the generated data. | accept |
| DOC-346 | 39 | literature-reference | Published origins: Kynkaanniemi et al., NeurIPS 2019, for fidelity and coverage; Carlini et al., USENIX Security 2023, for memorisation; NODE21, IEEE TMI 2024, for downstream synthetic-data ... | accept |
| DOC-347 | 39 | claim | Already tried: The sample-amplifier hypothesis is explicitly stated in the summary; its full evaluation remains outstanding. | merge |
### 8: How does this translate to two separately trained medical-image models?

**8 How does this translate to two separately trained medical-image models?**

| ID | Page | Kind | Summary | Disposition |
|---|---|---|---|---|
| DOC-348 | 39-40 | claim | The medical translation is where the synthetic research becomes particularly interesting, but the medical equivalent of contact is more complicated than two coloured objects touching. | accept |

**8.1 The three levels of medical interaction**

| ID | Page | Kind | Summary | Disposition |
|---|---|---|---|---|
| DOC-349 | 40 | figure | Three conceptual radiograph sketches: Level 1 co-presence (upper-lung opacity and a contralateral nodule), Level 2 superimposition and masking (a nodule circled inside an opacity), Level 3 altered ... | accept |
| DOC-350 | 40 | hypothesis | Level 1, co-presence: two findings occur in different anatomical regions (example: an upper-lung TB-consistent abnormality and a distinct contralateral focal nodule). | accept |
| DOC-351 | 40 | hypothesis | Level 2, superimposition and masking: two findings contribute to the same projected region, making one harder to distinguish (example: a focal nodule obscured by TB-associated scarring or ... | accept |
| DOC-352 | 40 | hypothesis | Level 3, altered disease phenotype: the presence of one disease changes the biological manifestation of the other; requires clinically characterised joint data, not simply pixel-level blending. | accept |
| DOC-353 | 40 | claim | The synthetic Method A most directly addresses Level 2. | accept |
| DOC-354 | 40 | caveat | Level 3 is a fundamentally harder problem that may require knowledge of disease processes that cannot be inferred from two separately trained image generators. | accept |
| DOC-355 | 40 | literature-reference | Kim et al., Coexisting Bronchogenic Carcinoma and Pulmonary Tuberculosis in the Same Lobe, Korean Journal of Radiology, 2001, for clinical masking and diagnostic confusion. | accept |
| DOC-356 | 40 | literature-reference | Perez-Garcia et al., RadEdit, ECCV 2024, for controlled changes in medical-image manifestations. | accept |
| DOC-357 | 40 | claim | Already tried: The earlier X-ray research summary identifies masking, overlapping findings and disease interaction; the synthetic correction has not yet been clinically validated. | merge |

**8.2 The physics changes the correction objective**

| ID | Page | Kind | Summary | Disposition |
|---|---|---|---|---|
| DOC-358 | 41 | claim | In CLEVR an opaque foreground object can replace the appearance of an object behind it. | accept |
| DOC-359 | 41 | equation | A chest X-ray is approximately a projection of accumulated attenuation: I(u,v) = I_0(u,v) exp( - integral over the ray l(u,v) of mu(r) dr ). | accept |
| DOC-360 | 41 | hypothesis | In an ideal log-attenuation representation, independent contributions can be approximately additive. | investigate-further |
| DOC-361 | 41 | caveat | Real medical images complicate additivity through scatter, image processing, anatomical distortion, overlapping tissues and biological changes. | accept |
| DOC-362 | 41 | recommendation | Giving one expert exclusive ownership of a pixel is not a suitable general medical interaction rule; the correction must preserve evidence of both findings while allowing the combined image to ... | accept |
| DOC-363 | 41 | literature-reference | Lung Nodule Detection in Chest X-Rays Using Synthetic Ground-Truth Data Comparing CNN-Based Diagnosis to Human Performance, Scientific Reports, 2021: lesions inserted into CT volumes and ... | accept |
| DOC-364 | 41 | claim | Already tried: Synthetic occlusion repair and object insertion are established; physically motivated lesion insertion and projection-aware interaction learning are not documented as completed. | merge |

**8.3 Start with an intermediate experiment between CLEVR and clinical X-rays**

| ID | Page | Kind | Summary | Disposition |
|---|---|---|---|---|
| DOC-365 | 41 | proposed-experiment | Introduce a synthetic projection environment before the complete medical application: instead of opaque red and blue objects, render partially superimposed attenuation structures. | accept |
| DOC-366 | 41 | figure | Three panels: 'Opaque CLEVR' (red disc partly behind blue), 'Transparent toy' (translucent red and blue discs on black), 'Projection toy' (grey translucent discs on black). | accept |
| DOC-367 | 41 | proposed-experiment | Vary the degree of superimposition, attenuation, contrast and lesion size while retaining exact underlying object masks and locations. | accept |
| DOC-368 | 42 | metric | The projection toy distinguishes: an object genuinely disappearing from the generated scene. | accept |
| DOC-369 | 42 | metric | The projection toy distinguishes: an object remaining present but becoming harder to observe. | accept |
| DOC-370 | 42 | metric | The projection toy distinguishes: the generator creating unrealistic blending. | accept |
| DOC-371 | 42 | metric | The projection toy distinguishes: a detector failing despite the underlying object being present. | accept |
| DOC-372 | 42 | literature-reference | Published origins: the 2021 CT-based synthetic-nodule study; Bradley et al., ICML 2025, for controlled synthetic experiments investigating composition. | accept |
| DOC-373 | 42 | claim | Already tried: The existing coloured-square and CLEVR toys are closely related, but an attenuation-based projection toy is new. | merge |
| DOC-374 | 42 | claim | This could provide an analytically controlled bridge between the synthetic paper and the eventual clinical application. | accept |

**8.4 What would the minimum joint medical dataset look like?**

| ID | Page | Kind | Summary | Disposition |
|---|---|---|---|---|
| DOC-375 | 42 | recommendation | Do not define the minimum joint medical dataset by image count alone: fifty joint radiographs of essentially the same severe phenotype may provide less useful interaction supervision than fifty ... | accept |
| DOC-376 | 42 | metric | Dimension to record for a focal nodule and a second finding: anatomical relationship (separate, adjacent and superimposed findings). | accept |
| DOC-377 | 42 | metric | Dimension to record: nodule size (small through larger focal lesions). | accept |
| DOC-378 | 42 | metric | Dimension to record: conspicuity (subtle and conspicuous lesions). | accept |
| DOC-379 | 42 | metric | Dimension to record: disease severity (mild, moderate and severe surrounding abnormalities). | accept |
| DOC-380 | 42 | metric | Dimension to record: lesion location (apical, peripheral, central and lower-lung locations where appropriate). | accept |
| DOC-381 | 42 | metric | Dimension to record: acquisition characteristics (different scanners and clinically relevant imaging conditions). | accept |
| DOC-382 | 42 | metric | Dimension to record: ground truth (independently verified findings, with localisation where available). | accept |
| DOC-383 | 42 | proposed-experiment | Initial medical adaptation study size row: 25 to 50 real joint training examples, for feasibility screening. | accept |
| DOC-384 | 42 | proposed-experiment | Initial medical adaptation study size row: 100 real joint training examples, for initial low-data adaptation. | accept |
| DOC-385 | 42 | proposed-experiment | Initial medical adaptation study size row: 250 real joint training examples, for more varied interaction coverage. | accept |
| DOC-386 | 42 | proposed-experiment | Initial medical adaptation study size row: 500 real joint training examples, as a stronger adaptation reference. | accept |
| DOC-387 | 42 | caveat | These are experimental planning sizes, not clinically established requirements; a separate and adequately powered real joint test cohort is necessary. | accept |
| DOC-388 | 42 | literature-reference | de Wilde et al., Medical Diffusion on a Budget: Textual Inversion for Medical Image Generation, MIDL 2024: medical diffusion adaptation with datasets of 100 samples per studied modality, and an ... | investigate-further |
| DOC-389 | 42 | claim | Already tried: The medical minimum-data adaptation experiment has not been completed. | merge |
| DOC-390 | 42-43 | caveat | Tuberculosis itself can manifest as nodules: define the nodule as a distinct focal lesion and annotate the background TB-consistent phenotype; claims about a malignant nodule require appropriate ... | accept |

**8.5 The real-world sample amplifier experiment**

| ID | Page | Kind | Summary | Disposition |
|---|---|---|---|---|
| DOC-391 | 43 | claim | The strongest medical result would not be a visually convincing joint radiograph, but a result showing that a small number of real joint examples can be amplified into useful synthetic training data. | accept |
| DOC-392 | 43 | figure | Flow: disease expert A (pretrained) and disease expert B (pretrained) feed an 'Interaction correction' trained on 50 to 500 independently verified joint films, producing 'Diverse synthetic joint ... | accept |
| DOC-393 | 43 | control | Fair-comparison row: real data only; question: what can be achieved without synthetic augmentation? | accept |
| DOC-394 | 43 | control | Fair-comparison row: real data with conventional augmentation; question: is ordinary augmentation sufficient? | accept |
| DOC-395 | 43 | control | Fair-comparison row: real data with paste-generated lesions; question: is simple compositing sufficient? | accept |
| DOC-396 | 43 | control | Fair-comparison row: real data with RadEdit; question: is spatially controlled medical editing sufficient? | accept |
| DOC-397 | 43 | control | Fair-comparison row: real data with RoentMod; question: is training-free counterfactual generation sufficient? | accept |
| DOC-398 | 43 | proposed-experiment | Fair-comparison row: real data with Method A; question: does learning the interaction provide additional value? | defer |
| DOC-399 | 43-44 | literature-reference | Published origins: Sogancioglu et al., NODE21 Challenge, IEEE TMI 2024; Perez-Garcia et al., RadEdit, ECCV 2024; Cooke et al., RoentMod, npj Digital Medicine, 2026. | accept |
| DOC-400 | 44 | claim | Already tried: Earlier medical research reportedly found that pasting could outperform composition downstream; the updated interaction-correction method has not yet been shown to reverse that result, ... | accept |
| DOC-401 | 44 | caveat | A medical sample amplifier also needs privacy and memorisation checks: a model trained on rare clinical cases must not simply reproduce identifiable patient images. | accept |
### Consolidated assessment of the proposed research directions

| ID | Page | Kind | Summary | Disposition |
|---|---|---|---|---|
| DOC-402 | 44 | recommendation | Consolidated-assessment row: derive an expert-only sampling-gap diagnostic; origin Feynman-Kac, ICML 2025; status new mathematical extension; priority very high. | merge |
| DOC-403 | 44 | recommendation | Consolidated-assessment row: analytical toy with a known nonzero sampling gap; origin Du et al.; Feynman-Kac; status new; priority very high. | merge |
| DOC-404 | 44 | recommendation | Consolidated-assessment row: Feynman-Kac sampling; origin ICML 2025; status running; priority very high. | merge |
| DOC-405 | 44 | recommendation | Consolidated-assessment row: classifier-weighted twisted SMC; origin NeurIPS 2023; status running; priority medium. | merge |
| DOC-406 | 44 | recommendation | Consolidated-assessment row: distil the sampling-gap correction separately; origin Feynman-Kac; Progressive Distillation; status new; priority high, conditional. | merge |
| DOC-407 | 44 | recommendation | Consolidated-assessment row: generic global attention; origin transformer-based composition literature; status already tried; priority low. | merge |
| DOC-408 | 44 | recommendation | Consolidated-assessment row: unsupervised object slots; origin SlotDiffusion, NeurIPS 2023; status already tried; priority low. | merge |
| DOC-409 | 44 | recommendation | Consolidated-assessment row: centre-supervised interaction graph; origin Interaction Networks, NeurIPS 2016; status new extension; priority high. | merge |
| DOC-410 | 44 | recommendation | Consolidated-assessment row: frozen expert-feature fusion; origin ControlNet; T2I-Adapter; DiffFit; status new; priority very high. | merge |
| DOC-411 | 44 | recommendation | Consolidated-assessment row: full pretrained expert copy; origin ControlNet, ICCV 2023; status running; priority high. | merge |
| DOC-412 | 44 | recommendation | Consolidated-assessment row: count adapters; origin parameter-efficient adaptation; status running or partial gains; priority medium. | merge |
| DOC-413 | 44 | recommendation | Consolidated-assessment row: contact-aware instance repair; origin CountGen; RePaint; status new extension; priority high. | merge |
| DOC-414 | 44 | recommendation | Consolidated-assessment row: fully matched joint-model ablation; origin CountGen; benchmark methodology; status incomplete; priority very high. | merge |
| DOC-415 | 44 | recommendation | Consolidated-assessment row: multi-scale interaction-patch training; origin Patch Diffusion, NeurIPS 2023; status new; priority very high. | merge |
| DOC-416 | 44 | recommendation | Consolidated-assessment row: 50 to 500 joint-image scaling; origin Liang et al., NeurIPS 2024; status planned; priority highest. | merge |
| DOC-417 | 44 | recommendation | Consolidated-assessment row: interaction-balanced data selection; origin Favero et al., ICML 2025; status new; priority high. | merge |
| DOC-418 | 44 | recommendation | Consolidated-assessment row: meta-learning across expert pairs; origin MAML, ICML 2017; status new; priority later. | merge |
| DOC-419 | 45 | recommendation | Consolidated-assessment row: attenuation-based projection toy; origin synthetic nodule literature; status new; priority high for medical transfer. | merge |
| DOC-420 | 45 | recommendation | Consolidated-assessment row: clinical downstream augmentation; origin NODE21; RadEdit; RoentMod; status not established; priority later. | merge |
### Proposed implementation roadmap: research experiment tracker

| ID | Page | Kind | Summary | Disposition |
|---|---|---|---|---|
| DOC-421 | 45 | proposed-experiment | Roadmap checkbox: Phase 1 (establish the mathematical explanation): validate the normalisability and support of the clean product; new. | merge |
| DOC-422 | 45 | proposed-experiment | Roadmap checkbox: Phase 1: measure the expert-only score inner-product diagnostic; new. | merge |
| DOC-423 | 45 | proposed-experiment | Roadmap checkbox: Phase 1: build an analytical toy with a nonzero sampling gap; new. | merge |
| DOC-424 | 45 | proposed-experiment | Roadmap checkbox: Phase 1: complete Feynman-Kac experiments and ESS measurements; running. | merge |
| DOC-425 | 45 | proposed-experiment | Roadmap checkbox: Phase 1: complete the empty-model error investigation; running. | merge |
| DOC-426 | 45 | proposed-experiment | Roadmap checkbox: Phase 2 (establish a trustworthy best method): blind-count the other two training seeds; outstanding. | merge |
| DOC-427 | 45 | proposed-experiment | Roadmap checkbox: Phase 2: give the joint model identical centre supervision and repair; new. | merge |
| DOC-428 | 45 | proposed-experiment | Roadmap checkbox: Phase 2: complete the pretrained-copy correction experiment; running. | merge |
| DOC-429 | 45 | proposed-experiment | Roadmap checkbox: Phase 2: test frozen multiscale expert-feature fusion; new. | merge |
| DOC-430 | 45 | proposed-experiment | Roadmap checkbox: Phase 2: evaluate contact-aware removal and preservation; new extension. | merge |
| DOC-431 | 45 | proposed-experiment | Roadmap checkbox: Phase 2: complete actual inference-compute accounting; partial. | merge |
| DOC-432 | 45 | proposed-experiment | Roadmap checkbox: Phase 3 (establish the main novelty): run the 50, 100, 200, 500 and 1,000 joint-image scaling curve; planned. | merge |
| DOC-433 | 45 | proposed-experiment | Roadmap checkbox: Phase 3: add pooled-pretraining and expert-initialised joint baselines; new. | merge |
| DOC-434 | 45 | proposed-experiment | Roadmap checkbox: Phase 3: compare random and interaction-balanced subsets; new. | merge |
| DOC-435 | 45 | proposed-experiment | Roadmap checkbox: Phase 3: test multi-scale interaction-patch training; new. | merge |
| DOC-436 | 45 | proposed-experiment | Roadmap checkbox: Phase 3: measure diversity and memorisation; new. | merge |
| DOC-437 | 45 | proposed-experiment | Roadmap checkbox: Phase 3: evaluate unseen layouts and lighting conditions; new extension. | merge |
| DOC-438 | 45 | proposed-experiment | Roadmap checkbox: Phase 3: quantify the joint-data efficiency ratio; new. | merge |
| DOC-439 | 45 | proposed-experiment | Roadmap checkbox: Phase 4 (investigate medical transfer): build the attenuation-based projection toy; new. | merge |
| DOC-440 | 45 | proposed-experiment | Roadmap checkbox: Phase 4: establish clinically distinguishable expert definitions; planned. | merge |
| DOC-441 | 45 | proposed-experiment | Roadmap checkbox: Phase 4: train and evaluate a minimum-joint-set correction; planned. | merge |
| DOC-442 | 45 | proposed-experiment | Roadmap checkbox: Phase 4: compare against paste, RadEdit and RoentMod; planned. | merge |
| DOC-443 | 45 | proposed-experiment | Roadmap checkbox: Phase 4: validate downstream utility on independent real cases; outstanding. | merge |
| DOC-444 | 45 | caveat | The tracker shows '0/23 checked' and a 'Copy research roadmap' button described as an interactive control in the original response; it is a proposed checklist based on the summary, not live cluster ... | accept |
### The five experiments I would prioritise

| ID | Page | Kind | Summary | Disposition |
|---|---|---|---|---|
| DOC-445 | 45-46 | recommendation | Priority 01, the minimum joint set: run the 50 to 500 example experiment with the current successful architecture before introducing more complexity, compared against strong pretrained and ... | accept |
| DOC-446 | 46 | recommendation | Priority 02, measure the sampling gap scientifically: validate Feynman-Kac against a known nonzero-gap toy, calculate the score-inner-product diagnostic on CLEVR, and determine whether the product ... | accept |
| DOC-447 | 46 | recommendation | Priority 03, a small adapter using frozen intermediate expert features, exploiting pretrained object and geometry representations without training a complete 124M copied network (ControlNet, ... | modify |
| DOC-448 | 46 | recommendation | Priority 04, interaction-patch learning: test whether local interaction rules can be learned more efficiently from a small joint set using multiple scales, shared weights and balanced ... | accept |
| DOC-449 | 46 | recommendation | Priority 05, remove the remaining evaluation confounds: complete the blind evaluation across training seeds, give the joint model equivalent auxiliary supervision, measure diversity and compare ... | accept |
### Final assessment: what should Paper 1 actually claim?

| ID | Page | Kind | Summary | Disposition |
|---|---|---|---|---|
| DOC-450 | 46 | recommendation | Organise the paper around three contributions. | accept |
| DOC-451 | 46 | claim | Contribution 1, understanding compositional failure: Delta* = Delta_sampling + Delta_interaction; distinguish errors in sampling an intended product from information that the product distribution ... | modify |
| DOC-452 | 46 | claim | Contribution 2, learning reusable interaction rules: demonstrate that a learned correction preserves objects and resolves interactions in previously unseen configurations. | accept |
| DOC-453 | 47 | claim | Contribution 3, sample-efficient joint generation: establish how much joint supervision can be saved by exploiting independently pretrained experts. | accept |
| DOC-454 | 47 | claim | 'Which contribution is strongest' table row: plain composition fails on touching objects; evidence strong. | accept |
| DOC-455 | 47 | claim | 'Which contribution is strongest' table row: a learned correction substantially improves contact; evidence strong preliminary. | accept |
| DOC-456 | 47 | claim | 'Which contribution is strongest' table row: explicit object-centre supervision and repair improve counting; evidence supported. | accept |
| DOC-457 | 47 | claim | 'Which contribution is strongest' table row: contact rules generalise to unseen count configurations; evidence supported. | accept |
| DOC-458 | 47 | claim | 'Which contribution is strongest' table row: the learned correction is exclusively modelling interaction; evidence not established on CLEVR. | accept |
| DOC-459 | 47 | claim | 'Which contribution is strongest' table row: composition beats an equivalently adapted joint model; evidence promising, but additional matched controls required. | accept |
| DOC-460 | 47 | claim | 'Which contribution is strongest' table row: the correction needs substantially fewer joint images; evidence not established. | accept |
| DOC-461 | 47 | claim | 'Which contribution is strongest' table row: the generated samples amplify useful training information; evidence not established. | accept |
| DOC-462 | 47 | claim | 'Which contribution is strongest' table row: the method transfers to clinically meaningful disease interactions; evidence not established. | accept |
| DOC-463 | 47 | recommendation | Avoid claiming novelty solely on the basis of adding a learned residual to diffusion predictions; there is now closely related correction-training literature, including the October 2026 preprint. | accept |
| DOC-464 | 47 | question | The more distinctive research question: can the information missing between separately pretrained diffusion experts be isolated, learned from a small number of joint examples, and reused to generate ... | accept |
| DOC-465 | 47 | claim | That question is potentially a stronger contribution than another improvement in compositional image generation. | accept |
| DOC-466 | 47 | recommendation | The 514/626 result is useful, but achieving 600/626 should not be the central objective of the next research phase. | accept |
| DOC-467 | 48 | hypothesis | If 100 to 500 carefully chosen joint examples allow a small correction to match a joint model trained on several thousand examples, while maintaining diversity and physically plausible interactions, ... | accept |
| DOC-468 | 48 | caveat | Limitations of the assessment: it used the latest executive summary and earlier discussions to identify completed and outstanding experiments; it did not inspect the training implementation, ... | accept |
### Reference links

| ID | Page | Kind | Summary | Disposition |
|---|---|---|---|---|
| DOC-469 | 48-49 | literature-reference | Reference index of 35 numbered papers plus two unnumbered (Johnson et al., CLEVR, CVPR 2017; Karras et al., Analyzing and Improving the Training Dynamics of Diffusion Models, CVPR 2024), described as ... | investigate-further |

### Rows added by the coverage audit

| ID | Page | Section | Kind | Summary | Disposition |
|---|---|---|---|---|---|
| AUD-001 | 7 | 1.3 When is the gap exactly zero? | caveat | The vectors a and b in the zero-gap conditions (a^T b = 0, or a^T b = c(u)) are score-space directions, not necessarily spatial pixel regions (note under the 'Disjoint concept directions' and 'Shared ... | accept |
| AUD-002 | 39 | 7.8 Define the sample-efficiency claim quantitatively | control | The target performance T used in N*_method(T) and eta(T) must be prespecified, and both methods must attain the same prespecified performance and quality requirements (caption of the illustrative ... | accept |
| AUD-003 | 33 | 7.2 Learn repeated local interactions from every joint image | caveat | Counting candidate pair relationships (for example 100 scenes x 9 pairs = 900, 360 interacting at an assumed 40%) is a supervision-count illustration, not a statistical effective sample size: ... | accept |
| AUD-004 | 15 | 2.6 What about the classifier-weighted FKC experiment? | caveat | Twisted SMC is materially different from gradient guidance, but it still depends on a useful proposal and a target-ratio estimate. | accept |
| AUD-005 | 24 | 5.3 I would remove the word 'ceiling' from the independent expert count result | caveat | The counts in 'Independent counting versus corrected composition' (independent experts 411, best composed 442, best composed with 4 tries 514, count-adapted experts 527) come from protocols with ... | accept |

## Unreadable, ambiguous or inaccessible

- **Equations in the text layer.** Every displayed equation is mangled in the text extraction (underbraces on pages 4 and 10 become strings of box characters, fractions split across lines, the TV bounds on page 8 lose their structure). All were read from the page images; nothing was unreadable there.
- **Check-mark glyphs on page 23.** In the rendered image, the ticks after '3 red objects' and '3 blue objects' show as missing-glyph boxes; the text layer gives a check mark, so the meaning is clear (DOC-172).
- **Interactive control on page 45.** 'Copy research roadmap' is described as an interactive control in the original response and the tracker reads '0/23 checked'; the control is not reproduced, but all 23 rows are in the text (DOC-421 to DOC-444).
- **Hyperlink targets.** The text layer shows only 'Paper link' or 'Scholarly search'. The 37 targets were recovered from the raw PDF and are listed below; 13 of them are search queries, not papers.
- **CountGen (CVPR 2025) has no reference entry.** It is cited on pages 27, 28, 38, 44 and 46 but appears neither in the numbered index nor among the links (DOC-211, DOC-222, DOC-469).
- **Reference [8], 'Bradley, ICML 2026'.** The index names it 'Bradley, Local Mechanisms of Compositional Generalization (ICML 2026)' and links it to arXiv 2509.16447, not a proceedings page, so the venue is unconfirmed. Page 31 calls the same work 'Bradley et al., ICML 2025 and 2026', page 9 'Bradley's projective-composition theory, ICML 2025' (DOC-120, DOC-130).
- **Reference [32] has no authors**; it is cited only by title and journal (Scientific Reports, 2021).
- **Citation markers on page 33.** '[23] [24] [13] [25] [26]' cover five of the six papers in the table; ControlNet's [14] is not repeated (DOC-279).
- **Ahn et al., Correction Training (October 2026 preprint).** The PDF itself says no peer-reviewed venue was verified; it links to arXiv 2610.14136, which the project already cites for P1-u (DOC-239).
- **Line citations to the summary.** The PDF cites 'lines 81 to 113' and 'lines 108 to 113' of the uploaded executive summary; in the repository copy the failure split it quotes sits at line 119, so those line numbers refer to the uploaded version (DOC-200).
- **Daggered values in the factorial table (page 28).** 401 and 405 for Method A with centre head and with repair come from an earlier summary; the PDF itself asks that their protocols be verified before they share a table (DOC-221).
- **'8 to 16 particles is running' (pages 12 and 13).** The running Feynman-Kac experiment P1-bj uses 8 particles only; 16 and the convergence sweep are not in its design (DOC-085).
- **Illustrative figures.** The diagnostic heatmaps (page 9), particle weights (page 11), supervision planner (page 33), efficiency calculator (page 39) and radiographs (page 40) are labelled in the PDF as illustrative, not measured; their numbers are not results.

## Where the history adds to the PDF's 'Already tried?' lines

- **Frozen expert-feature fusion is not wholly new.** Method D on the squares toy added the three experts' inner decoder features to Method A and gave no gain (0.887 against 0.891 clean touching pairs at 1,024 joint scenes), recorded in supervisor.md on 2026-11-27 at 21:15; HIST-FR and HIST-TOY-G1 used expert features in guidance heads. None is a multiscale fusion correction, so the CLEVR version is still untested (DOC-152, DOC-153, DOC-157).
- **Layout repair already removes objects** (the smallest one of an over-full colour), and it is triggered and scored by the same counter; the registry proposal changes which object is removed (DOC-204, DOC-212, DOC-265).
- **A harmonised paste was judged blind** on 96 touching seeds (9 right, against 43 for a plain paste with the lower object on top), so 'paste with learned harmonisation: not documented' is only partly true (DOC-326).
- **Low-data runs, an exact nonzero-gap target and the finished confound runs.** The audit's history corrections H1 to H4 show runs below 1,500 joint scenes (197 and 384 scenes on CLEVR, 16 to 11,329 on the squares toy), an exactly computed nonzero sampling gap in P1-bg at v = 2s, and finished P1-bh and P1-bl reads; the rows now say so.
- **P1-bj's written prediction** reads few contact gains as 'the purple is the missing interaction, not sampling error', which is the reading the PDF says eight particles alone cannot support (DOC-091).
- **The earlier medical result** that pasting beat composition downstream is in the X-ray summary, line 40 (DOC-400).

## Link targets recovered from the PDF

| Index | Paper |
|---|---|
| 1 | [Du et al., Reduce, Reuse, Recycle, ICML 2023](https://proceedings.mlr.press/v202/du23a.html) |
| 2 | [Bradley et al., Mechanisms of Projective Composition, ICML 2025](https://proceedings.mlr.press/v267/bradley25a.html) |
| 3 | [Skreta et al., Feynman-Kac Correctors, ICML 2025](https://proceedings.mlr.press/v267/skreta25a.html) |
| 4 | [Arbel et al., Annealed Flow Transport Monte Carlo, ICML 2021](https://proceedings.mlr.press/v139/arbel21a.html) |
| 5 | [Salimans and Ho, Progressive Distillation, ICLR 2022](https://arxiv.org/abs/2202.00512) |
| 6 | [Wu et al., Twisted Diffusion Sampler, NeurIPS 2023](https://proceedings.neurips.cc/paper_files/paper/2023/hash/63e8bc7bbf1cfea36d1d1b6538aecce5-Abstract.html) |
| 7 | [Binyamin et al., Make It Count, CVPR 2025](https://arxiv.org/abs/2406.10210) |
| 8 | [Bradley, Local Mechanisms of Compositional Generalization (index says ICML 2026)](https://arxiv.org/abs/2509.16447) |
| 9 | [Battaglia et al., Interaction Networks, NeurIPS 2016](https://proceedings.neurips.cc/paper/2016/hash/3147da8ab4a0437c15ef51a5cc7f2dc4-Abstract.html) |
| 10 | [Zhou et al., Bottom-Up Object Detection (search query)](https://scholar.google.com/scholar?q=Bottom-Up+Object+Detection+by+Grouping+Extreme+and+Center+Points+Zhou+2019) |
| 11 | [Wu et al., SlotDiffusion, NeurIPS 2023](https://arxiv.org/abs/2305.11281) |
| 12 | [Li et al., GLIGEN (search query)](https://scholar.google.com/scholar?q=GLIGEN+Open-Set+Grounded+Text-to-Image+Generation+Li+CVPR+2023) |
| 13 | [Wang et al., Patch Diffusion, NeurIPS 2023](https://proceedings.neurips.cc/paper_files/paper/2023/hash/e4667dd0a5a54b74019b72b677ed8ec1-Abstract-Conference.html) |
| 14 | [Zhang, Rao and Agrawala, ControlNet, ICCV 2023](https://openaccess.thecvf.com/content/ICCV2023/html/Zhang_Adding_Conditional_Control_to_Text-to-Image_Diffusion_Models_ICCV_2023_paper.html) |
| 15 | [Mou et al., T2I-Adapter, AAAI 2024](https://doi.org/10.1609/aaai.v38i5.28226) |
| 16 | [Xie et al., DiffFit, ICCV 2023](https://doi.org/10.1109/ICCV51070.2023.00390) |
| 17 | [Lugmayr et al., RePaint, CVPR 2022](https://openaccess.thecvf.com/content/CVPR2022/html/Lugmayr_RePaint_Inpainting_Using_Denoising_Diffusion_Probabilistic_Models_CVPR_2022_paper.html) |
| 18 | [Bouthillier et al., Accounting for Variance, MLSys 2021](https://proceedings.mlsys.org/paper/2021/hash/0184b0cd3cfb185989f858a1d9f5c1eb-Abstract.html) |
| 19 | [Ahn et al., Correction Training, preprint](https://arxiv.org/abs/2610.14136) |
| 20 | [Kynkaanniemi et al., Improved Precision and Recall (search query)](https://scholar.google.com/scholar?q=Kynk%C3%A4%C3%A4nniemi+Improved+Precision+and+Recall+Metric+for+Assessing+Generative+Models+2019) |
| 21 | [Carlini et al., Extracting Training Data (search query)](https://scholar.google.com/scholar?q=Carlini+Extracting+Training+Data+from+Diffusion+Models+USENIX+Security+2023) |
| 22 | [Ghosh et al., GenEval, NeurIPS 2023](https://arxiv.org/abs/2310.11513) |
| 23 | [Liang et al., How Diffusion Models Learn to Factorize and Compose, NeurIPS 2024](https://arxiv.org/abs/2408.13256) |
| 24 | [Favero et al., Compositional Generalization and Creativity (search query)](https://scholar.google.com/scholar?q=How+Compositional+Generalization+and+Creativity+Improve+as+Diffusion+Models+Are+Trained+Favero) |
| 25 | [Ruiz et al., DreamBooth (search query)](https://scholar.google.com/scholar?q=DreamBooth+Fine+Tuning+Text+to+Image+Diffusion+Models+for+Subject+Driven+Generation+Ruiz+CVPR+2023) |
| 26 | [Gupta et al., Few-Shot Image Synthesis, ACCV 2024 (search query)](https://scholar.google.com/scholar?q=Conditional+Distribution+Modelling+for+Few-Shot+Image+Synthesis+with+Diffusion+Models+Gupta+ACCV+2024) |
| 27 | [Karras et al., GANs with Limited Data (search query)](https://scholar.google.com/scholar?q=Karras+Training+Generative+Adversarial+Networks+with+Limited+Data+NeurIPS+2020) |
| 28 | [Finn, Abbeel and Levine, MAML, ICML 2017](https://proceedings.mlr.press/v70/finn17a.html) |
| 29 | [Jin et al., Dual-Interrelated Diffusion Model, CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/html/Jin_Dual-Interrelated_Diffusion_Model_for_Few-Shot_Anomaly_Image_Generation_CVPR_2025_paper.html) |
| 30 | [Kim et al., Coexisting Carcinoma and Tuberculosis, 2001 (search query)](https://scholar.google.com/scholar?q=Coexisting+Bronchogenic+Carcinoma+and+Pulmonary+Tuberculosis+in+the+Same+Lobe+Kim+2001) |
| 31 | [Perez-Garcia et al., RadEdit, ECCV 2024](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/1923_ECCV_2024_paper.php) |
| 32 | [Lung Nodule Detection with Synthetic Ground Truth, Scientific Reports 2021 (search query)](https://scholar.google.com/scholar?q=Lung+Nodule+Detection+in+Chest+X-Rays+Using+Synthetic+Ground-Truth+Data+Comparing+CNN-Based+Diagnosis+to+Human+Performance) |
| 33 | [de Wilde et al., Medical Diffusion on a Budget, MIDL 2024](https://proceedings.mlr.press/v250/wilde24a.html) |
| 34 | [Sogancioglu et al., NODE21, IEEE TMI 2024](https://doi.org/10.1109/TMI.2024.3382042) |
| 35 | [Cooke et al., RoentMod, npj Digital Medicine 2026](https://doi.org/10.1038/s41746-026-02497-6) |
| unnumbered | [Johnson et al., CLEVR, CVPR 2017 (search query)](https://scholar.google.com/scholar?q=Johnson+CLEVR+A+Diagnostic+Dataset+for+Compositional+Language+and+Elementary+Visual+Reasoning+CVPR+2017) |
| unnumbered | [Karras et al., Analyzing and Improving the Training Dynamics, CVPR 2024 (search query)](https://scholar.google.com/scholar?q=Analyzing+and+Improving+the+Training+Dynamics+of+Diffusion+Models+Karras+CVPR+2024) |
