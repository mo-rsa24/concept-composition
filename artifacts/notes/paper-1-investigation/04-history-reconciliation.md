# Paper 1 history reconciliation: every experiment by mechanism

Every Paper 1 experiment this project has run, is running or has queued, grouped by what it changed, so a new idea can be checked against what was actually done. One row per experiment lives in [the machine-readable register](04-history-reconciliation.jsonl); this page is the readable view of the same rows, followed by the places where the record disagrees with itself or is missing.

The register covers the running record on [the supervisor page](../progress/setup/supervisor.md) up to its entry of 2026-12-03 10:24 UTC, the method-search reviews under `artifacts/notes/progress/method-search/` that served Paper 1 (M1, M7, M10, M11), [the state of both papers](../progress/setup/state-of-both-papers.md), [the Paper 1 executive summary](../progress/setup/paper-1-executive-summary.md), [the Paper 1 setup hand-off](../progress/setup/paper-1-handoff.md), [the Codex audit of Paper 1](../progress/setup/codex-audit-paper-1.md), the Slurm queue and accounting read at 10:10 UTC on 3 December, and the run folders under `/datasets/mmolefe/poe_repair_min/paper1/` where a result needed checking. Paper 2 work (SDXL, CO3, the identity dial, method-search steps M2, M5, M9, M12 to M15) is left out.

## Words this uses

| Word | Meaning here |
|---|---|
| blind | counted by reviewer agents on shuffled pictures under neutral names, never shown the method |
| automatic | read by a script: the colour-blob counter (misses its 0.9 trust bar, under-reads some versions and flatters repairs), the pixel contact rule (some red pixel within 1 pixel of some blue pixel), the purple share, or a digit or object scorer |
| exact | computed from known quantities: the toys' exact denoisers, pixel identity checks, AUCs |
| the 626 | the 626 touching evaluation cases on CLEVR (134 with one of each colour, 236 with two, 256 with three) |
| the 384 | 384 touching tuning cases (128 per count) used for screens |
| screen | a single-try run on the 384 judged by the automatic counter, usually against +20 counts right with contact down at most 10 |
| Method A | the learned correction: a convolutional network (width 192, about 9.9 million weights) that reads the noisy picture and the three experts' predictions and adds a correction to their plain sum, trained by denoising on joint scenes |
| B442 | the best single-try version: Method A's correction trained with the object-centre head, applied twice per step, with layout repair at step 14 (442 of 626 both counts right, blind) |
| the toy bar | on the two toys: works at a clean touching share of at least 0.8 and 0.5 above the neural plain sum; partial at 0.2 above; fails otherwise |

**Status values.** succeeded: met its written bar, or, for a measurement with no pass bar, ran and is readable. failed: missed its bar. null: ran cleanly and showed no effect where one was looked for. inconclusive: landed in a band its rule calls inconclusive, or partial on the toy bar, or could not be read by its own instrument. running, queued: from the Slurm queue at 10:10 UTC or the record. abandoned: stopped before a result (cost, a design flaw, superseded). never ran: registered but its condition never came. Three rows (P1-l, P1-az, P1-be) finished after the supervisor page's last entry; their numbers were read here from the run folders and their status is plain arithmetic against the written bar, marked `recorded_on_supervisor_page: false`.

Identifiers: `HIST-P1-*`, `HIST-D*` and `HIST-M*` use the project's own ids. Work the project never gave an id (the first result and its diagnosis, the CLEVR Method A levers before the queue, the toy rungs, single measurements) carries a descriptive id minted here: `HIST-FR*`, `HIST-DIAG-*`, `HIST-PUSH-*`, `HIST-MA-*`, `HIST-CLEVR-*`, `HIST-TOY-*`, `HIST-HARD-*` and similar.

## How many, by workstream and status

| Workstream | succeeded | failed | null | inconclusive | running | queued | abandoned | never ran | total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A, decomposition and sampling gap | 6 | 0 | 0 | 0 | 2 | 0 | 0 | 0 | 8 |
| B, samplers and correctors | 6 | 14 | 7 | 2 | 0 | 0 | 0 | 0 | 29 |
| C, architecture and inductive bias | 7 | 10 | 4 | 2 | 0 | 0 | 3 | 1 | 27 |
| D, pretraining and adapters | 1 | 1 | 1 | 2 | 2 | 1 | 0 | 0 | 8 |
| E, counting and object preservation | 13 | 8 | 1 | 0 | 0 | 0 | 1 | 1 | 24 |
| F, evaluation and confounds | 12 | 1 | 0 | 1 | 0 | 0 | 0 | 1 | 15 |
| G, joint data and scaling | 6 | 6 | 0 | 2 | 2 | 1 | 1 | 0 | 18 |
| H, transfer and X-ray | 1 | 1 | 0 | 1 | 0 | 1 | 0 | 0 | 4 |
| all | 52 | 41 | 13 | 10 | 6 | 3 | 5 | 3 | 133 |

## A: decomposition and sampling gap

| Id | Date | What was changed | Status | Headline | Read |
|---|---|---|---|---|---|
| `HIST-DIAG-overlap-lower` | 2026-11-27 | Sampler rule: the overlap of the two lone masks given to the lower object (one owner per overlap) | succeeded | purple 0.986 to 0.154 | automatic (pixel purple share) |
| `HIST-DIAG-two-fixes` | 2026-11-27 | Sampler: harmonised paste (lower-on-top paste re-noised and finished by the sampler, from step 10 or 15); separate starting noise per expert | succeeded | purple 0.163 and 0.140 | automatic (pixel purple share) |
| `HIST-TOY-rung0` | 2026-11-27 | Exact denoisers: exact joint against exact plain sum and the neural plain sum | succeeded | exact sum 0.141, neural sum 0.000 | exact (computed) |
| `HIST-P1-t` | 2026-11-30 | Expert training data: red and blue experts retrained on one centred square only, against experts trained on squares anywhere; composed by plain sum; exact and neural versions | succeeded | exact gap 0.77; neural 0.008 as registered | exact (exact experts); automatic pixel rule (neural) |
| `HIST-P1-bg` | 2026-12-03 | Exact computation: experts as Gaussian mixtures over their training pictures, empty model a Gaussian at the blank canvas, product and joint denoisers in closed form at every noise level | succeeded | gap at most 8e-13 | exact |
| `HIST-P1-bh` | 2026-12-03 | Confound removal: P1-r's count adapters plus best of 8 starting noises per seed picked by the learned counter on each expert's finished lone picture; same per-model fix on the joint model; the picked ... | succeeded | experts 574; composed 349 (blob) | automatic (blob and learned counters; the learned column is right by construction where it picked) |
| `HIST-P1-bj` | 2026-12-03 | Inference compute and sampler: 8 particles, Feynman-Kac weights from the experts' denoisers, resample below effective sample size 4 | running | running | not applicable |
| `HIST-P1-bk` | 2026-12-03 | Inference compute: classifier log-odds as extra weight on top of P1-bj (b) | running | running | not applicable |

## B: samplers and correctors

| Id | Date | What was changed | Status | Headline | Read |
|---|---|---|---|---|---|
| `HIST-M1-paper1` | 2026-11-23 | Sampler and guidance: two separately trained digit models composed side by side; a checker trained on the experts' own samples pushes sampling; compared with a random push of the same size and with ... | null | 295 vs paste 287 of 320 (lead under 13.54) | automatic (digit judge), spot-checked by eye |
| `HIST-M7` | 2026-11-24 | Baseline: four EDM2-xs experts (one per position, plus empty) trained on CLEVR renders; pictures pasted from each expert's window | succeeded | paste 1,024 of 1,024 in place | automatic (object scorer, 100% on held-out renders), spot-checked by eye |
| `HIST-M10` | 2026-11-25 | Experts and sampler: red and blue EDM2-xs experts trained on 15,000 lone renders each (counts 1 to 3); composed by plain product, by product plus two Langevin steps per sampler step, and by mask ... | inconclusive | by eye: product 0.000, corrector 0.000, paste 0.205 | blind (eye calls); scorer automatic and rejected |
| `HIST-M10-checkers` | 2026-11-25 | Guidance head: a checker on the experts' denoised maps (four noise windows) and a second checker on the noisy picture, both trained on pastes | failed | 0.645 and 0.641 against 0.75 | automatic (held-out accuracy) |
| `HIST-M11` | 2026-11-25 | Sampler: which half of the canvas each digit expert holds (expert vote against coin flip), with and without a Langevin corrector; a shared-canvas experiment with no halves | null | vote 312, coin 313, paste 299 of 320 | automatic (digit judge) |
| `HIST-CLEVR-B` | 2026-11-27 | Classifier guidance: push on log q11 - log(q10+q11) - log(q01+q11) from a four-way classifier (neither, red only, blue only, both) | failed | 18 of 626 | automatic |
| `HIST-CLEVR-C` | 2026-11-27 | Classifier guidance: logit-gradient push from a head whose drawn examples are the sampler's own states at their sigma (seeds 200000 to 201023) | failed | 261 of 626, purple on 622+ | automatic |
| `HIST-CLEVR-corrector` | 2026-11-27 | Sampler: Langevin corrector (eta 0.05 sigma^2), 5 and 20 steps, on Method A at 1,599 and 197 scenes | failed | 492 / 483 vs 501 without | automatic |
| `HIST-FR` | 2026-11-27 | Classifier guidance: a head on the frozen experts' decoder features trained on 64 real joint renders against region-sampler pictures; push w sigma^2 grad logit on steps 10 to 22 over the region ... | failed | 1 of 96 vs region sampler 2 (no) | blind (16 reviewer agents, third on splits) |
| `HIST-PUSH-aligned` | 2026-11-27 | Guidance head training: direction-alignment loss at weight 1; push on all steps; weight ladder 1, 4, 16, 64 | failed | 18 to 42 of 626 vs paste 517 | automatic (pixel contact) |
| `HIST-PUSH-all-steps` | 2026-11-27 | Classifier guidance: the same head at weight 1 pushing on all 32 steps | null | purple 0.982 (no change) | automatic |
| `HIST-PUSH-full-noise` | 2026-11-27 | Guidance head training data: noise 0.28 to 80 instead of 0.28 to 10.5 | failed | best 36 of 626 | automatic |
| `HIST-PUSH-sepnoise` | 2026-11-27 | Sampler: separate starting noise per expert (offset 100,000) with the 384-scene aligned head | failed | 131 of 527 vs paste 461 | automatic |
| `HIST-TOY-B` | 2026-11-27 | Classifier guidance: four-way ratio push, weights 1 to 64, 1,024 and all scenes | failed | 0.000 | exact |
| `HIST-TOY-C` | 2026-11-27 | Classifier guidance: head trained on real against the sampler's own states; at A's budget also with drawn states from 8,192 seeds; weights 1 to 64 | failed | 0.000 | exact |
| `HIST-TOY-rung6` | 2026-11-27 | Sampler: inclusive-captions Langevin corrector (eta 0.05 sigma^2) after every Heun step, 0, 5 and 20 steps, on saved models | succeeded | A 0.996 with 20 steps; plain sum 0.000 | exact |
| `HIST-CLEVR-corrector-sweep` | 2026-11-28 | Sampler: corrector step size 0.005, 0.01, 0.02, 0.05 at 5 and 20 steps | null | all within a few seeds | automatic |
| `HIST-TOY-G1` | 2026-11-28 | Guidance head: a scalar phi(x, sigma) on the experts' features; its gradient is the push; trained by A's EDM2 denoising loss, 1,024 scenes, 20,000 updates | succeeded | 0.766 / 0.965 | exact |
| `HIST-TOY-G2` | 2026-11-28 | Guidance head trained as the CLEVR head was: real against the sampler's states plus the alignment loss | failed | 0.000 | exact |
| `HIST-TOY-G3` | 2026-11-28 | Guidance head supervised directly by the exact interaction (exact joint denoiser minus neural plain sum) | succeeded | 0.914 / 0.977 | exact |
| `HIST-TOY-L5` | 2026-11-28 | Sampler: discriminator-gradient push retrained each round on fresh samples | inconclusive | plain sum 0.000; on A +0.02 to +0.055 | exact |
| `HIST-P1-a` | 2026-11-29 | Sampler: correction gated to the overlap of grown masks plus W pixels (W = 0, 2, 5); region sampler outside | failed | 225 vs 295 | automatic (counter, between versions of Method A) |
| `HIST-P1-d` | 2026-11-29 | Sampler: SuperDiff AND weights, two settings (and-rows, fixed-kappa k05-rows) | succeeded | 0 of 626 | automatic |
| `HIST-P1-e` | 2026-11-29 | Sampler: correction applied twice per step on the candidate | null | 572, counts 299 vs 295 | automatic |
| `HIST-PUSH-corrector` | 2026-11-29 | Sampler: 5 Langevin steps (eta 0.05 sigma^2) after each Heun step on the 384-scene aligned head at weight 64 | failed | 56 of 626 (prediction 40 to 90 held) | automatic |
| `HIST-TOY-HL-cells` | 2026-11-29 | Guidance head losses at 1,024 and 256 scenes; G4 single changes on HL1 (weight averaging, shifts, 60,000 updates, small vision transformer) | null | all about 0.8 plain; ViT 0.613 | exact |
| `HIST-D1` | 2026-11-30 | Sampler: correction multiplied by 0, 0.5, 1, 1.5, 2 | succeeded | contact 0 to 356 | automatic |
| `HIST-P1-u` | 2026-12-01 | Sampler: 64 correction passes per picture redistributed (3 on a block of 16 steps, 1 elsewhere) | null | +4 to +9 | automatic |
| `HIST-P1-ap` | 2026-12-02 | Sampler: k = 2 unadjusted Langevin steps per step from 8 to 20 using the corrected denoiser, s = 0.05 and 0.2, then repair as B442 | failed | -41 and -62 | automatic |

## C: architecture and inductive bias

| Id | Date | What was changed | Status | Headline | Read |
|---|---|---|---|---|---|
| `HIST-TOY-D` | 2026-11-27 | Architecture input: Method A plus the three experts' inner decoder features (8% more weights), 20,000 updates | succeeded | 0.887 vs A 0.891 | exact |
| `HIST-CLEVR-L4-port` | 2026-11-28 | Loss: --adv-weight in paper1_interaction.py, full variant, weights 0.003 and 0.03 | abandoned | not run (47 GPU-h projected) | not applicable |
| `HIST-MA-w192` | 2026-11-28 | Architecture: width 192 instead of 96, 4,448 scenes, 16,000 updates | inconclusive | 521 vs 517 | automatic |
| `HIST-TOY-L1` | 2026-11-28 | Loss: contact-band and occlusion-edge weighting of the denoising loss | null | 0.664 vs 0.652 | exact |
| `HIST-TOY-L2` | 2026-11-28 | Training noise distribution shifted above sigma 2 | failed | 0.379 vs 0.652 | exact |
| `HIST-TOY-L3` | 2026-11-28 | Loss: reward fine-tune with the denoising loss as anchor; no-reward control | null | 0.801 vs control 0.805 | exact |
| `HIST-TOY-L4` | 2026-11-28 | Loss: hinge discriminator with R1 penalty and EMA on real joint scenes against A's one-step estimates; A trained to fool it beside denoising; weights 0.03 and 0.003 | succeeded | 0.879 vs 0.652 | exact |
| `HIST-TOY-L4c` | 2026-11-28 | Loss: cheaper adversarial variant at weight 0.03 | succeeded | 0.855 (bar 0.80) | exact |
| `HIST-CLEVR-L4c` | 2026-11-29 | Loss: adversarial weight 0.03, R1 through the discriminator's own layers, red and blue experts only, on the 1,599-scene recipe | failed | 471 vs parent 501 | automatic |
| `HIST-HARD-L` | 2026-11-29 | Losses L3 (reward, with no-reward control), L4 (adversarial 0.03), L5 on A | succeeded | L4 0.758 plain | exact |
| `HIST-P1-c` | 2026-11-29 | Loss: object-presence term from each expert's own prediction at weights 0.1, 1, 10; 8,000-update tune recipe; weight-0 control | failed | counts 218 vs control 234 | automatic |
| `HIST-MA-w384` | 2026-11-30 | Architecture: width 384 on 4,448 scenes; stopped at 16,000 of 48,000 updates | failed | 511 vs 521 | automatic |
| `HIST-TOY-R1` | 2026-11-30 | Loss: MSE toward sigma^2 grad log(D/(1-D)), detached, with the discriminator trained as in L4; no adversarial term | failed | 0.047 vs parent 0.492 | exact |
| `HIST-P1-z-no-experts` | 2026-12-01 | Architecture input: same network sees only noisy picture, noise level and counts; outputs the whole denoised picture (a small joint model) | succeeded | 161 vs 266 both right | automatic |
| `HIST-P1-ae` | 2026-12-02 | Architecture: branch G (1,663,427 weights) pools to 16 by 16, 4 self-attention layers, gated by a fixed noise window (near 1 on steps 16 to 18) | failed | 203 vs 203 | automatic |
| `HIST-P1-al` | 2026-12-02 | Stacking hook in the best-version sampler | never ran | not run | not applicable |
| `HIST-P1-ar` | 2026-12-02 | Loss: cross-entropy count head | abandoned | cancelled | not applicable |
| `HIST-P1-ay` | 2026-12-02 | Sampler on the slots correction: twice per step, layout repair at 14 held 8 | inconclusive | +15 | automatic |
| `HIST-P1-k` | 2026-12-02 | Architecture: self-attention after the 32 by 32 blocks (6 heads of 64 channels, 789,504 more weights), 48,000 updates, no weight averaging | failed | 323 vs bar 340 | automatic |
| `HIST-P1-y` | 2026-12-02 | Architecture: slot block at 16 by 16 (one query per asked object, two attention layers, Hungarian matching to renderer objects, centre and mask loss at 0.1), fed back through a zero-initialised layer | succeeded | +22 vs Method A | automatic |
| `HIST-P1-z-sum-only` | 2026-12-02 | Architecture input: noisy picture, noise level, count and the plain sum as one picture; output added to the sum | succeeded | contact 529 vs 572 | automatic |
| `HIST-P1-ag` | 2026-12-03 | Architecture plus optimisation: P1-k's block, EMA, 144,000 updates on mscluster106 card 1 | abandoned | not trained | not applicable |
| `HIST-P1-as` | 2026-12-03 | Loss: visible-mask heads and which-colour-is-nearer where red meets blue | failed | +10, contact -13 | automatic |
| `HIST-P1-at` | 2026-12-03 | Loss: pixels within 2 of a red-blue boundary weighted up | failed | -11 counts, +14 contact | automatic |
| `HIST-P1-au` | 2026-12-03 | Architecture: 16 by 16 block where red-expert features attend to blue and the reverse (725,632 weights) | null | +1 | automatic |
| `HIST-P1-ax` | 2026-12-03 | Loss: squared difference between the frozen P1-ai counter's centre maps on D and the true maps, sigma 2.2 to 16.6, weight raised 0.1 to 10 before training | null | -6 | automatic |
| `HIST-P1-az` | 2026-12-03 | Architecture plus loss: slots with the centre-head loss (weight 10), 48,000 updates | failed | +11 (not yet on the supervisor page) | automatic |

## D: pretraining and adapters

| Id | Date | What was changed | Status | Headline | Read |
|---|---|---|---|---|---|
| `HIST-D4` | 2026-11-30 | Adapter: rank-4 LoRA on all 162 layers, 30 minutes (3,764 updates), noise 4.5 to 80 only | inconclusive | 86 to 92 of 128 | automatic |
| `HIST-P1-ab` | 2026-12-01 | Sampling with adapted experts inside Method A twice per step and inside layout repair (correction not retrained) | inconclusive | +13 and +18 | automatic |
| `HIST-P1-r` | 2026-12-01 | Pretrained expert adaptation: rank-16 LoRA, rate 3e-3, 5,000 updates on each expert's own count-right drawings | succeeded | 527 vs 411 | automatic (blob counter on lone pictures) |
| `HIST-P1-ac` | 2026-12-02 | Training inputs: correction retrained with adapted experts (48,000 updates) | null | 169 vs 216 (lower) | automatic |
| `HIST-P1-bb` | 2026-12-03 | Expert size: red, blue and empty experts at edm2-img64-s (192 channels), same lone renders, rate 0.010 | running | training | not applicable |
| `HIST-P1-be` | 2026-12-03 | Sampling only: count-adapted experts with the centre-head correction, repair at 14, single try and best of 4 | failed | +12 (not yet on the supervisor page) | automatic |
| `HIST-P1-bf` | 2026-12-03 | Adapters: 15,000 updates, data filtered by the learned counter (667 kept per count), active only at sigma 2.17 to 80 (steps 0 to 16), rank 16 | running | training | not applicable |
| `HIST-P1-bi` | 2026-12-03 | Architecture and pretraining: copy of the red expert's EDM2-xs U-Net (124 million weights), zero-initialised input and output layers, trained on the 7,274 scenes with the centre head | queued | smoke only | not applicable |

## E: counting and object preservation

| Id | Date | What was changed | Status | Headline | Read |
|---|---|---|---|---|---|
| `HIST-CEIL-experts` | 2026-11-29 | Measurement: blob counter on the lone red and blue pictures | succeeded | 411 of 626 | automatic |
| `HIST-P1-i` | 2026-11-29 | Measurement: count the clean-image prediction at each of 32 steps with the blob counter | succeeded | 0.9 settled at step 23 | automatic |
| `HIST-P1-j` | 2026-11-29 | Training noise distribution: last 32 of 64 sigmas log-uniform on 4.5 to 80 | abandoned | cancelled | automatic (pulse, tuning seeds, not a verdict) |
| `HIST-P1-o` | 2026-11-29 | Inference compute: 8 particles per seed resampled where counts are set | never ran | not run | not applicable |
| `HIST-P1-q` | 2026-11-29 | Measurement: experts asked for k red and m blue; correction told the mean of the two one-hots (trained on equal counts only) | succeeded | mixed counts A 385 vs paste 611 | automatic |
| `HIST-D2` | 2026-11-30 | Conditioning probe: both experts asked for 2, correction told 1, 2 or 3 | succeeded | follows on 40% at told 1 | automatic |
| `HIST-D3` | 2026-11-30 | Inference compute: 8 tries, pick the first whose step-22 count is the asked count | succeeded | 203 to 344 (+141) | automatic |
| `HIST-BESTN-price` | 2026-12-01 | Measurement on D3's eight tries already on disk | succeeded | 203/269/331/372 | automatic |
| `HIST-P1-m` | 2026-12-01 | Loss: Diffusion-DPO on counter-picked pairs; cheaper fine-tune on winners only | succeeded | 338 auto; 376 blind vs 354 | automatic, then blind |
| `HIST-P1-n` | 2026-12-01 | Loss and architecture: centre-map head on the correction (maps from the renders' per-object masks, weight 10) | succeeded | 336 auto; 401 blind | automatic, then blind |
| `HIST-P1-v` | 2026-12-01 | Sampler: mean hidden-state difference (count-right minus count-wrong lone drawings) added at three self-attention blocks with strength alpha | null | +5 (bar +20) | automatic |
| `HIST-P1-x` | 2026-12-01 | Sampler: at step 14, a 4-step preview is counted; a missing object is copied in, an extra removed; state held 8 steps; then Method A to the end | succeeded | blind 405 vs 354 | automatic, then blind |
| `HIST-SPLIT-failure` | 2026-12-01 | Measurement: case-by-case table of experts alone against Method A twice per step | succeeded | 178 of 327 misses made by composing | automatic, 12 of each kind looked at by eye |
| `HIST-P1-af` | 2026-12-02 | Sampler on a trained correction: layout repair (step 14, hold 8) run with the centre-head correction; called B442 | succeeded | 442 blind (+37) | blind |
| `HIST-P1-ah` | 2026-12-02 | Sampler: second layout repair at step 18 | failed | 456 vs 442, p 0.087 | blind |
| `HIST-P1-ai` | 2026-12-02 | Instrument inside the sampler: a learned counter trained on renders' true positions replaces the blob counter in the repair | failed | counter 0.9988; screen -30 | automatic |
| `HIST-P1-aj` | 2026-12-02 | Inference compute: 4 tries per seed, first try whose step-22 blob count is the asked count | succeeded | 514 blind at 4.2x compute | blind |
| `HIST-P1-ao-best-of-n` | 2026-12-02 | Inference compute: Method A tries N = 1, 2, 4, 8 picked at step 22 by the blob counter | failed | A best of 4 474 > B442 442 | blind |
| `HIST-P1-av` | 2026-12-02 | Sampler: steps 8 to 16 steer toward one object per centre-head peak, fixed peak floors 0.2 and 0.4 | failed | -3, barely acted | automatic |
| `HIST-P1-aw` | 2026-12-02 | Sampler: the asked count's strongest peaks whatever their height | failed | +7 | automatic |
| `HIST-P1-s` | 2026-12-02 | Conditioning and data: two one-hot counts; 7,278 unequal touching scenes added to the 7,274 equal ones | failed | 695 mixed; contact 1,106 vs 1,191 | automatic |
| `HIST-P1-w` | 2026-12-02 | Conditioning dropout and sampling guidance: delta(no count) + W (delta(counts) - delta(no count)) on steps 12 to 22 | succeeded | +26 at W 3 vs Method A | automatic |
| `HIST-P1-ak` | 2026-12-03 | Conditioning plus loss: two-count input with the centre-head loss | failed | 747 vs about 802 needed | automatic |
| `HIST-P1-ba-best8` | 2026-12-03 | Inference compute: 8 tries, merged from two best-sampler runs | failed | +15 | automatic |

## F: evaluation and confounds

| Id | Date | What was changed | Status | Headline | Read |
|---|---|---|---|---|---|
| `HIST-FR-setup-checks` | 2026-11-26 | Instrument checks: Heun sampler port against archived pictures; region sampler with all-ones masks against the plain sum; 512 joint renders and packing; shadow ring measurement | succeeded | all checks pass; halo 11.1 vs 1.6 grey levels | exact (pixel checks) |
| `HIST-BASE-blind` | 2026-11-27 | Evaluation of training-free baselines: region sampler with one owner per overlap, harmonised paste, lower-on-top paste | succeeded | paste 43, harmonised 9, one owner 1 of 96 | blind |
| `HIST-SPREAD-1599` | 2026-11-28 | Repeat: 1,599-scene run trained to 48,000 (stopped at 20,250) kept at the same update 7,000 as the 16,000-update run | succeeded | spread about 12 seeds | automatic |
| `HIST-BT1` | 2026-11-29 | Evaluation: blind sheet of 460 pictures (candidate and paste on 192 touching seeds plus 76 real scenes) | inconclusive | 96 vs 87 of 192, p 0.184 | blind (reviewers agree on 1,793 of 1,840 fields) |
| `HIST-P1-b` | 2026-11-29 | Instrument: colour-blob counter, settings tuned on real scenes and half the blind pictures (foreground 0.06, margin 0.1, minimum size 4) | failed | 0.885 / 0.865 vs 0.9 | automatic against blind |
| `HIST-P1-h` | 2026-11-29 | Evaluation (conditional) | never ran | not run | not applicable |
| `HIST-D3-blind` | 2026-11-30 | Evaluation: 192 fresh check-set seeds, first try against pick at step 22 and at step 14; 576 pictures blind | succeeded | 113 to 162 of 192 | blind |
| `HIST-METRICS-extra` | 2026-12-01 | Measurement (CPU) | succeeded | A and joint level on survival | automatic |
| `HIST-P1-ad` | 2026-12-02 | Evaluation: 2,504 pictures (Method A, layout repair, preference, centre head) on one shuffled sheet | succeeded | 354 / 405 / 401 / 376 | blind |
| `HIST-P1-an` | 2026-12-02 | Evaluation: plain sum; Method A once and twice; centre head; layout repair; centre head with repair | succeeded | table built | automatic (blind for some rows) |
| `HIST-P1-aq` | 2026-12-02 | Evaluation: 2,630 pictures, 23 reviewer agents, 126 anchors from the P1-af round | succeeded | anchors 0.976 | blind |
| `HIST-SPLIT-overlap` | 2026-12-02 | Measurement: P1-ad blind calls split into thirds by overlap pixels | succeeded | every version loses about 0.18 | blind |
| `HIST-COUNTER-blob-vs-learned` | 2026-12-03 | Measurement: learned and blob counters on 4,500 fresh lone drawings per expert | succeeded | blob undercounts at 3 | automatic |
| `HIST-P1-am` | 2026-12-03 | Robustness: the centre-head correction trained with seeds 1 and 2, read as B442 | succeeded | 433 / 430 / 384 | automatic |
| `HIST-P1-bl` | 2026-12-03 | Confound check: 256 empty-expert draws against true empty renders | succeeded | 0 objects; mean diff 4.245 vs 4.19 | automatic |

## G: joint data and scaling

| Id | Date | What was changed | Status | Headline | Read |
|---|---|---|---|---|---|
| `HIST-MA-1599` | 2026-11-27 | Training data: 1,599 touching scenes (3,000 new renders at seed base 8,100,000 plus the 197) | failed | 501 vs 517 | automatic |
| `HIST-MA-197` | 2026-11-27 | Training data: 197 touching scenes only; then 16,000 updates instead of 4,000 | failed | 376 of 626 | automatic |
| `HIST-MA-384` | 2026-11-27 | Learned correction trained by denoising on 384 joint scenes (width 96, 4,000 updates); output added to the plain sum | failed | 303 of 626 vs paste 517 | automatic (pixel contact) |
| `HIST-PUSH-384` | 2026-11-27 | Guidance head data: aligned head on 384 joint scenes instead of 64 | failed | peak 68 of 626 at w 64 | automatic |
| `HIST-TOY-A-curve` | 2026-11-27 | Learned correction (Method A, trained by denoising on joint scenes, 5,000 updates) at 16 to 11,329 joint scenes; zero-delta control | inconclusive | 0.797 at 1,024 scenes (partial) | exact (pixel rule on the toy) |
| `HIST-TOY-A-longer` | 2026-11-27 | Optimisation budget: 20,000 updates instead of 5,000 at 1,024 and at all 11,329 scenes | succeeded | 0.891 at 1,024 (works) | exact |
| `HIST-MA-4448` | 2026-11-28 | Training data 4,448 touching scenes at 16,000 updates; then 48,000 updates (one change) | failed | 468 to 510 | automatic |
| `HIST-HARD-curve` | 2026-11-29 | Learned correction at 256, 1,024 and 4,096 scenes, 5,000 updates | inconclusive | 4,096: 0.547 / 0.859 | exact |
| `HIST-MA-candidate` | 2026-11-29 | Mixed (three changes, made as the blind test's candidate): width 192, 7,274 touching scenes, 48,000 updates; also width 96 at 7,274 scenes for comparison | succeeded | 539 vs paste 517 | automatic |
| `HIST-P1-g` | 2026-11-29 | Cumulative stack S0 to S6: width 128, all 118,551 scenes, 15,000 updates, EMA 0.999, adversarial 0.03, reward 0.01 with control; S1b branch width 256 | succeeded | S6 0.898 / 0.957 | exact |
| `HIST-P1-p` | 2026-11-30 | Rival: one EDM2-xs network trained from scratch on the 6,546 training scenes of the joint pack, label = both counts; training compute about the candidate's (6.4 against 5.95 GPU hours); sampling ... | succeeded | rival 522/311 vs A 572/299 | automatic |
| `HIST-P1-f` | 2026-12-01 | Training data size at width 192, 48,000 updates | abandoned | first attempt invalid; rerun read as P1-ba | automatic |
| `HIST-P1-ao-joint-repair` | 2026-12-02 | Rival given the same help: joint model (P1-p) with layout repair | succeeded | B442 442/562 vs 407/511 | blind |
| `HIST-MIN-JOINT` | 2026-12-03 | Training data size: 50, 100, 200, 500, 1,000 touching scenes (nested), centre-head correction and joint model from scratch at each | queued | planned | not applicable |
| `HIST-P1-ba-curve` | 2026-12-03 | Training data size: Method A twice per step, 48,000 updates, 1,500, 3,000, 7,274 scenes | succeeded | counts 213/301/299 | automatic |
| `HIST-P1-bc` | 2026-12-03 | Mixed: centre-head correction plus boundary weighting (factor 4), 96,000 updates, EMA 0.999, repair, best of 4; on current experts and on bigger experts | running | training | not applicable |
| `HIST-P1-bd` | 2026-12-03 | Data size 1,500, 3,000, 7,274; seeds 1 and 2; no-centre and no-boundary ablations; sampling ablations | running | training | not applicable |
| `HIST-P1-l` | 2026-12-03 | Optimisation: 144,000 updates, EMA 0.999, checkpoint picked by counts right on 629 tuning seeds (mixed: three changes) | failed | 281 counts, 543 contact (not yet on the supervisor page) | automatic |

## H: transfer and X-ray

| Id | Date | What was changed | Status | Headline | Read |
|---|---|---|---|---|---|
| `HIST-P1-aa` | 2026-12-01 | Training data regime: two-count corrections on 756 scenes each, regime A (1,1 only), B (four pairs), C (all nine) | succeeded | contact ratio 0.946 | automatic |
| `HIST-W79` | 2026-12-02 | Plan for later (root running order step 79), waiting for the CLEVR core freeze | queued | planned | not applicable |
| `HIST-XR-detector-ft` | 2026-12-02 | Detector fine-tuned on NIH training patients from CheXpert and MIMIC weights, 6 epochs | failed | 0.693 vs 0.75 | exact |
| `HIST-XR-detector-gap` | 2026-12-02 | Real-film measurement: frozen CheXpert and MIMIC DenseNet-121 features at 512 pixels, logistic-regression head, official NIH test split, no-effusion cell reweighted | inconclusive | gap +0.008, interval wide | exact (computed AUCs) |

## Inconsistencies and gaps in the record

Each item names where the disagreement sits. Nothing here re-judges a result; it says where two parts of the record do
not agree, where a bar was applied differently from how it was written, and where a result or its evidence is missing.

### Numbers that disagree between entries

1. **Reviewer agreement.** [The Paper 1 executive summary](../progress/setup/paper-1-executive-summary.md) says second
   reviewers agree on 98.5 percent of calls. That is the P1-aq round only (259 of 263). P1-ad's round, which carries
   Method A's 354 and the three count fixes, agreed on 0.95 of counts-right calls (239 of 251) and 0.93 on both counts
   (234 of 251); the layout-repair check set agreed on 72 of 77 (0.94). [The state of both papers](../progress/setup/state-of-both-papers.md)
   says 0.95.
2. **"No whole-picture view passed."** The executive summary's table says self-attention, the transformer branch,
   cross-attention and slots all failed ("+1 to +22 automatic against a +20 bar"). Object slots (P1-y) passed their own
   screen, 225 against 203 (+22), on the supervisor page at 2026-12-02 14:12; their bar was against Method A twice per
   step, while the later screens were against B442.
3. **Where counts settle.** Three step numbers are used. P1-i (the 626, evaluation): 0.9 of seeds hold their final count
   first at step 23 (sigma 0.19), per count steps 19, 22, 26. D3 (the 384, tuning): step 22 (sigma 0.28), per count 19,
   22, 24. P1-bf's design uses step 16 (from the centre head's peaks reaching 0.41 there). The 2026-12-01 12:30 entry
   says counts are readable from step 12 (sigma 6.5); P1-i says 0.02 at step 13 (sigma 5.0) and nothing readable above
   sigma 5.
4. **The lower-on-top paste, blind, on the same 96 seeds.** 44 of 96 on the first result's sheet (2026-11-27 03:24) and
   43 of 96 on the baseline sheet (06:11). The Codex audit could not verify 43, 9 and 1 because that sheet's call files
   are blank on the cluster (audit items N15 to N17).
5. **The older 1,500-scene run.** On 2026-12-01 11:20 it was declared "not a valid point" because it trained 11,750
   updates instead of 48,000 (contact 491, counts 229). On 2026-12-03 06:58 the same run is one of "two 1,500 trainings
   that kept the same update with near-equal validation loss", and its 16-count, 19-contact gap is used as the size of the
   run-to-run spread.
6. **The run-to-run spread used in bars.** Most bars use "about 12 seeds", measured once on contact (489 against 501 for
   two 1,599-scene runs) and later applied to counts (P1-z's bar: "12 is the run-to-run spread seen on counts"). Later
   measurements are larger: 16 counts and 19 contact between two 1,500-scene runs (P1-ba), and 49 counts and 34 to 48
   contact between training seeds of the best version (P1-am, automatic).
7. **"More joint data helps contact, not counts."** The executive summary states this with counts 213, 301, 299 at 1,500,
   3,000 and 7,274 scenes. Counts rose 88 from 1,500 to 3,000; the supervisor page reads it as counts rising up to 3,000
   and then stopping.
8. **"Every training-free method: red meets blue 0 to 68."** In the executive summary's table, 68 is the aligned
   classifier push (a trained head on 384 scenes, HIST-PUSH-384); SuperDiff and the plain sum read 0.
9. **The counter's direction of error changes by set.** On the 192 check-set cases it flattered layout repair (139
   against 131 blind) and under-read Method A (105 against 117). On the 626 it under-read every version (Method A 299
   against 354 blind; layout repair 392 against 405; centre head 336 against 401). P1-b found it undercounts the paste
   more than Method A. Counter-read gaps between versions before P1-ad are not reliable sizes, as the record says.
10. **Experts-alone counts depend on the counter.** 411 (and P1-r's 527) are blob-counter reads. On 4,500 fresh lone
    drawings the learned counter keeps 1,339 and 1,316 at count 3 where the blob counter keeps 966 and 913. P1-bb's bar
    (470) and P1-bf's bar (560) were written against blob reads. The colour experts' own check in M10 (blind eye calls,
    seeds 0 to 31) found red right on 29 of 32 at 3 objects, against 163 of 256 by the blob counter on the 626. P1-bh
    (2026-12-03 10:24) settles the size: by the learned counter the original experts are both right on 569 of 626, not
    411, and the "experts cap the counts" reading is withdrawn on the supervisor page.
11. **Reproducibility across cards.** P1-i's final pictures read 300 counts on an RTX 3060 against 299 on an RTX 3090.
    In P1-ao, Method A's try 0 was not byte-identical to its earlier twice-per-step pictures (6 of 626 identical,
    largest difference 96 grey levels). The aligned push with and without the corrector ran on different cards and
    batch sizes, and P1-a's gated rows ran on 3090s against Blackwell rows. These are recorded, not resolved.
12. **A misdated entry.** The supervisor page's "three results" entry (P1-aa, the P1-z no-experts control, P1-n) is
    stamped 2026-12-02 23:18 UTC, but it sits between entries of 1 December 19:36 and 2 December 01:07, and its commit
    (4b8238ca) is dated 1 December 23:18. The register dates those rows 2026-12-01.
13. **The joint model's compute.** Written as "about 1" or "about 1.1 times Method A" (supervisor page and executive
    summary, through 2 December); corrected on 3 December 10:21 to about 0.2 (66.5 against 332.6 network calls per
    picture). Every comparison against the joint model was therefore at unequal compute in its disfavour.
14. **B442's compute multiple** is "about 1.055" (2026-12-02 05:03), 1.056 (05:51) and 1.06 (executive summary). Minor.

### Bars applied differently from how they were written

1. **P1-m and P1-n failed their written bar and were then judged by a new one.** The count queue's bar (2026-11-29
   20:00) was counts right at least 340 by the automatic counter, with a pass going to a blind hand count. P1-m read 338
   and P1-n 336, so both missed. Both were put on the P1-ad blind sheet, whose bar (340 blind and McNemar p below 0.05
   against Method A) was written after their automatic results were seen, and both are now reported as meeting it. The
   P1-ad bar itself was written before any blind call.
2. **The 340 line was set against the counter.** It was chosen against the counter's 299 for Method A. On blind counts
   Method A reads 354, so the 340 part passes trivially and only the paired test carries P1-ad's verdict. The supervisor
   page says this openly.
3. **The first result's real-scene check.** Written as at least 82 of 96 real touching scenes called right; the sheet
   held only 76 real scenes, so it was read as 0.85 of the sheet (65 of 76), on the owner's word, before the blind
   calls. The Codex audit notes there is no independent timestamp for that consent.
4. **The first push's 1-grey-level stop.** `FIRST_PUSH_MIN_GREY` read 0.93 against 1; the owner overrode it and the run
   carried on. Recorded as an override.
5. **M7's window control** missed its 95 percent rule and was changed after it failed (owner option A), before any
   paste existed. **M10's count scorer** missed its 0.95 bar and the rows were then read on blind eye calls by the
   owner's answer to board question 114.
6. **P1-t.** The registered neural read missed (0.008 against 0.000). A brightness-stretched read made after looking
   (1.00 against 0.05) is reported beside it, labelled post hoc, and the row is called supported on the exact experts
   and by eye.
7. **Headline comparison moved after a failed claim.** P1-ao's claim (B442 at about 1.06 times the compute is level with
   Method A best of 4) failed (474 against 442, p 0.014). The main recipe was then set to B442 with best of 4 and the
   paper's lead comparison to matched compute. Stated openly on 2026-12-02 06:02 and 06:50.
8. **Adopted without passing.** P1-e (twice per step) did not pass its counts rule and became the default sampler on its
   contact gain (+33). Stated openly.
9. **Screens scored by the counter that drives them.** P1-x, P1-ah, P1-aj, P1-ao best of N and P1-m's winners were
   picked or triggered by the blob counter and scored by it. Blind reads followed for P1-x, P1-ah, P1-aj, P1-ao N = 4
   and P1-m; not for P1-ao N = 1, 2, 8 or P1-ba's best of 8.
10. **Selection on the test set.** The adversarial review (recorded 2026-12-03 10:21) notes that the best version was
    chosen on the 626 evaluation cases across four blind rounds, and that the 626 are cases where the lone experts'
    pictures overlap (48 percent of noises dropped at count 1).
11. **Designs changed before results, not bars.** P1-ar was cancelled on a design flaw before any result; P1-ax's weight
    went from 0.1 to 10 after its smoke and before training; P1-av's fixed floors selected almost nothing and P1-aw was
    registered as a new experiment. Cost guards were raised several times (4 to 10, 16, 26, 30, 36 and 60 GPU-hours);
    they are spend guards, not result bars. D3's reading moved from "evidence met, by far" (13:45) to "partly circular,
    an upper bound" (14:05) before its blind count confirmed a smaller gain.

### Results never read, or read only automatically

1. **Finished but not on the supervisor page** (numbers read here from the run folders; `recorded_on_supervisor_page:
   false`): P1-l, three times longer with weight averaging (picked update 132,000; on the 626 counts right 281, contact
   543, against a bar of 340 and 517); P1-az, slots with the centre head (screen 288, +11, contact 360); P1-be, P1-r's
   adapters inside B442 (single try 289, +12, contact 346; best of 4 354 against P1-aj's 353). P1-bl, the empty-model
   check, is on the page only through the adversarial review's reading (draws as close to true empty renders as two
   true renders are); its flag rule's second line (mean difference above the true-to-true difference) has not been read
   against 4.245 against 4.19 between pairs and 0.336 against 0.179 between mean images.
2. **Blind counts owed:** the paste and the joint model alone on the 626 (no blind count of either exists, and the
   paste was never blind-counted on the 626 at all); training seeds 1 and 2 of the best version (P1-am's flag rule is on
   blind counts); Method A best of N for N = 1, 2, 8.
3. **Blind contact owed:** P1-ad's reviewers called no blended strip on any of 2,504 pictures, so contact for Method A
   single try, layout repair, the centre head and preference training rests on the automatic read. Reviewer-seen
   touching exists only for the P1-aq round's rows and B442.
4. **Occlusion:** a stricter which-object-is-in-front question was deferred (Codex review) and never asked; the blind
   rubric accepted unsure calls as correct.
5. **Owed reads inside finished runs:** P1-w's guidance-off match against the plain two-count run on the 384 is not
   reported; P1-w and P1-y were never run on the 626; P1-ac's fall (169 against 216) is unexplained and its training
   curves (W&B vb0pgo9x) are unread; the squares toy's HL3 has no no-reward control; the harder toy's L1, L2 and L5
   fake-set rows were not run; Method D was never built on CLEVR; unadjusted against Metropolis-adjusted Langevin was
   never compared.
6. **Running now and not yet read:** P1-bb (bigger experts), P1-bc and P1-bd (combined recipe and its curve), P1-bf
   (retrained adapters), P1-bj and P1-bk (Feynman-Kac weighting and the classifier weight).
   P1-bi has a checked smoke but no full training in the queue; its second smoke ran out of memory on a 12 GB card.

### Runs whose record is missing or incomplete

1. **Cited result cards that are not here.** The supervisor page cites `artifacts/results/does-the-contact-push-beat-the-region-sampler/README.md`
   for the first result and `artifacts/results/does-the-interaction-term-work-on-a-small-toy/` for the squares toy.
   Neither exists in this checkout and neither has any git history.
2. **The Codex audit's unverifiable items.** The second blind sheet's calls (paste 43, harmonised 9, one owner 1) are
   blank on the cluster; the aligned head's weight-1 contact count (16) has no measurement file
   (`paper1-diag-push-aligned/contact.json` is missing). The audit also found that later training reused 72 of each blind
   sheet's 76 real scenes, that the first pack's "64 touching" training scenes were 36 touching of 64, that the overlap
   band in code is narrower than the plan's, and that the high-noise push bucket is mislabelled.
3. **Commits not recorded** for the CLEVR diagnostic pushes after the first result, the early Method A data series (384,
   197, 1,599, 4,448 scenes), the squares toy's rungs 0 to 2 and the harder-toy stack; job ids or run folders are given
   instead where the record has them.
4. **RunPod batch two** overspent its $22 cap after its builder stopped on a network error; the first 3,000-scene point
   and the first count-adapter run were not copied back, and the 1,500-scene point trained 11,750 of 48,000 updates.
   All three were rerun.
5. **P1-am seed 2's repair read** (job 98475) ended in TIMEOUT in Slurm accounting, yet the supervisor page records
   seed 2's repair numbers (384 counts, 524 contact); where that read was finished is not stated.
6. **P1-ag** never trained (projected 79 GPU-hours against its 60-hour stop), so the fair test of self-attention with
   weight averaging and longer training does not exist.
7. **W&B before 2026-12-01** carries no plain titles and no sampling reads; runs before that date are traced by their
   folders and jobs only.
8. **An X-ray number with no source.** [The X-ray summary](../progress/setup/xray-paper1-executive-summary.md) states that
   pasting beat composition downstream in an earlier project (AUC 0.600 against 0.535); no run folder or record for it
   is named.
