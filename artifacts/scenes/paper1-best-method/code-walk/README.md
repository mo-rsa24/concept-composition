# The code walk: one picture with Paper 1's best method

Rung 3 of the [best-method ladder](../README.md): the code that makes one picture with the best method, walked in reading order, each block of lines beside the equation it computes. The page is the [best-method code walk](https://claude.ai/artifact/CzdRM8CGQejHMQN6KxZLLJ) (private). Click a box and its lines light in the code pane; open Code and press the down arrow to step through the sections one at a time.

<a href="paper1-best-method-one-picture-high-level-design-explainer-light.png"><img src="paper1-best-method-one-picture-high-level-design-explainer-light.png" width="400" alt="Three lanes: the experts, the conditioning and the correction joining into D_new at every evaluation; the Heun step, look-ahead, repair plan and hold in one try; the four tries, the learned counter and the picked picture"></a>

**What the diagram shows**

The top lane runs at every evaluation: three frozen experts, the conditioning made from σ and k, and the trained correction δ (9,935,939 weights, width 192), called twice in sequence, the second call reading the first corrected guess. The middle lane is one try of the sampler: 32 Heun steps from σ = 80, with the look-ahead, the repair plan and the shift and hold at step 14. The bottom lane runs the try 4 times and keeps the first picture the learned counter reads as (k, k).

**Where every number comes from**

`gen_codewalk.py` in this folder writes the page's code file, the diagram's spec and this README. It copies the four source files byte for byte, finds each section by the text it starts and ends with, and asserts that first line. Every number is read from the ladder's [numbers file](../numbers.json) or computed by the project's own code (`paper1_sample.sigmas`, `paper1_layout_repair.preview_steps`, the files' constants). The pictures are seed 20025, count 2, from the 626-case run `paper1-p1aj-n4-626/c2` (its `repairs/` views and `tries/`), scaled from 64 to 256 pixels with nearest-neighbour.

**Figures from the other rungs**

Four sections carry a figure the ladder drew elsewhere, at full width under their equations: 1.2 shows [the inside of δ](../network-view/02-inside-delta.png), 1.11 shows [one call of the composed denoiser](../network-view/01-experts-and-sum.png), 3.9 shows [the counter](../network-view/03-counter.png), and 4.1 shows [the rung 0 overview](../network-view/00-overview.png).

**Rebuild**

```bash
cd artifacts/scenes/paper1-best-method/code-walk
/home-mscluster/mmolefe/miniforge3/envs/co3/bin/python gen_codewalk.py
python3 -I ~/.claude/skills/hld-diagram/scripts/draw_hld.py paper1-best-method-one-picture-high-level-design-explainer.json --out-dir /tmp/cw --stem paper1-best-method-one-picture-high-level-design-explainer
/home-mscluster/mmolefe/miniforge3/envs/co3/bin/python gen_codewalk.py /tmp/cw/paper1-best-method-one-picture-high-level-design-explainer.svg
python3 -I ~/.claude/skills/hld-diagram/scripts/build_codewalk.py codewalk.json paper1-best-method-codewalk.html --strict
```

## Reading order

### The correction and the corrected denoiser: `2-classifier-guidance/scripts/paper1/paper1_interaction.py`

1. [1.1 InteractionNet.__init__: the correction's layers](../../../../2-classifier-guidance/scripts/paper1/paper1_interaction.py#L368-L391), lines 368 to 391. Builds the correction δ as a small U-Net of base width w.
1. [1.2 InteractionNet.raw: F, the map before c_out](../../../../2-classifier-guidance/scripts/paper1/paper1_interaction.py#L393-L422), lines 393 to 422. Runs the layers in order. The conditioning e is one vector of 256 values made from σ and k and handed to every Block.
1. [1.3 InteractionNet.forward: δ = c_out(σ) F](../../../../2-classifier-guidance/scripts/paper1/paper1_interaction.py#L424-L425), lines 424 to 425. Multiplies F by c_out(σ), so the network's output is read on the scale of a clean picture at every noise level, the way EDM2's preconditioning scales a denoiser's output.
1. [1.4 Block: two convolutions, each after a scale and shift from e](../../../../2-classifier-guidance/scripts/paper1/paper1_interaction.py#L323-L337), lines 323 to 337. Every Block reads the conditioning e twice: a linear layer turns e into a scale s and a shift b per channel, which act on the group-normalised features before the SiLU and the 3 × 3 convolution.
1. [1.5 fourier: σ as 32 sines and cosines](../../../../2-classifier-guidance/scripts/paper1/paper1_interaction.py#L316-L320), lines 316 to 320. The noise level enters as c = log(σ) / 4, at 16 frequencies spaced evenly in octaves from π to 2^7 π, the sine and cosine of each: 32 values.
1. [1.6 c_in: the noisy picture scaled to unit variance](../../../../2-classifier-guidance/scripts/paper1/paper1_interaction.py#L280-L281), lines 280 to 281. x is a clean picture plus σ times unit noise, so its variance is σ_data² + σ², with σ_data = 0.5 (SIGMA_DATA).
1. [1.7 c_out: how far δ may move the picture](../../../../2-classifier-guidance/scripts/paper1/paper1_interaction.py#L284-L285), lines 284 to 285. c_out puts F on the scale of a clean picture.
1. [1.8 combined: the plain sum plus δ](../../../../2-classifier-guidance/scripts/paper1/paper1_interaction.py#L455-L458), lines 455 to 458. The plain sum of the three experts' guesses is formed first, in the same floating-point order as the plain sum on its own, and δ is added on top.
1. [1.9 interaction_denoiser: what every call is told](../../../../2-classifier-guidance/scripts/paper1/paper1_interaction.py#L461-L506), lines 461 to 506. Sets what every evaluation sees: both experts are told the one-hot of k, δ is told k, and with the default scale δ is added at full strength.
1. [1.10 delta: one call of the correction](../../../../2-classifier-guidance/scripts/paper1/paper1_interaction.py#L508-L513), lines 508 to 513. With guidance at its default 1.0 this is model(x, σ, k, a, b, e) and nothing else; a, b and e are whatever red, blue and empty guesses the caller hands in.
1. [1.11 denoise: the experts once, δ twice](../../../../2-classifier-guidance/scripts/paper1/paper1_interaction.py#L515-L528), lines 515 to 528. One evaluation calls the three frozen experts once, and the first δ is added to their plain sum.

### The layout repair: `2-classifier-guidance/scripts/paper1/paper1_layout_repair.py`

1. [2.1 The plan, step 1: sample with the correction twice per step](../../../../2-classifier-guidance/scripts/paper1/paper1_layout_repair.py#L10-L11), lines 10 to 11. Up to the repair step the sampler is EDM2's Heun sampler over the corrected denoiser of 1.11, from the seed's own starting noise at σ = 80.
1. [2.2 The plan, step 2: read a look-ahead, not D](../../../../2-classifier-guidance/scripts/paper1/paper1_layout_repair.py#L12-L20), lines 12 to 20. At step 14 (σ = 3.83) the predicted clean picture D is still too blurred to count, so the repair counts a 4-step look-ahead of the finished picture, read with the automatic counter's colour and component rules.
1. [2.3 The plan, step 3: paste the median object, blank the smallest](../../../../2-classifier-guidance/scripts/paper1/paper1_layout_repair.py#L21-L33), lines 21 to 33. Too few of a colour: copy that colour's median-size object into a free allowed place nearest the scene's middle, one copy per missing object.
1. [2.4 The plan, step 4: shift x by the edit, then hold it](../../../../2-classifier-guidance/scripts/paper1/paper1_layout_repair.py#L34-L40), lines 34 to 40. The noisy state moves by the edit, which with strength 1 is D' re-noised with the noise the sampler already holds.
1. [2.5 The settings, in the source](../../../../2-classifier-guidance/scripts/paper1/paper1_layout_repair.py#L89-L97), lines 89 to 97. The repair's settings sit in the source as constants, each with its reason in the comment beside it.
1. [2.6 objects and centre_of: the blob counter](../../../../2-classifier-guidance/scripts/paper1/paper1_layout_repair.py#L106-L119), lines 106 to 119. An object is an 8-neighbour component of one colour's pixels with at least MIN_SIZE pixels, and its centre is the mean of its pixel coordinates.
1. [2.7 centre_prior: where a copy may land](../../../../2-classifier-guidance/scripts/paper1/paper1_layout_repair.py#L122-L139), lines 122 to 139. Every object centre the lone red and blue experts drew on the check seeds, counts 1 to 3, marked on a 64 × 64 map and grown by 3 pixels: the floor positions an object can sit on.
1. [2.8 place: the free allowed spot nearest the middle](../../../../2-classifier-guidance/scripts/paper1/paper1_layout_repair.py#L142-L160), lines 142 to 160. Sliding the copy's shape over the occupied map (F.conv2d, which does not flip the copy) finds every shift where the copy touches nothing.
1. [2.9 plan_repair: count, then paste or blank](../../../../2-classifier-guidance/scripts/paper1/paper1_layout_repair.py#L163-L209), lines 163 to 209. Counts each colour on the preview. Short of k: copies of the median-size object (grown by 1 pixel, kept on foreground and off the other colour) go to free allowed places, one per missing object.
1. [2.10 preview_steps: which steps the look-ahead visits](../../../../2-classifier-guidance/scripts/paper1/paper1_layout_repair.py#L226-L228), lines 226 to 228. 4 + 1 sampler steps from r to the end, evenly spaced and rounded: from step 14 they are 14, 18, 23, 28, 32, the last being σ = 0.
1. [2.11 look_ahead: four Euler steps to a guess of the finished picture](../../../../2-classifier-guidance/scripts/paper1/paper1_layout_repair.py#L231-L242), lines 231 to 242. Deterministic Euler steps of the same corrected denoiser over those steps, reusing step 14's own D as the first evaluation, so the preview costs 3 extra evaluations.
1. [2.12 held, as first written: pull D onto D' inside the edit](../../../../2-classifier-guidance/scripts/paper1/paper1_layout_repair.py#L253-L258), lines 253 to 258. For steps r to r + H − 1 the denoiser's output is pulled onto the edited picture inside the edited pixels, as inpainting holds a known region.

**2.9 plan_repair: count, then paste or blank**

<a href="pictures/seed20025-step14-before.png"><img src="pictures/seed20025-step14-before.png" width="120" alt="Seed 20025, asked 2 red and 2 blue: D at step 14, the predicted clean picture, too blurred to count"></a> <a href="pictures/seed20025-step14-preview.png"><img src="pictures/seed20025-step14-preview.png" width="120" alt="The 4-step look-ahead from step 14: the blob counter reads 1 red and 2 blue, because the tall red stack is one component"></a> <a href="pictures/seed20025-step14-edited.png"><img src="pictures/seed20025-step14-edited.png" width="120" alt="D' with one red copy of 382 pixels pasted from (32.9, 24.5) to (22.8, 51.5) (row, column)"></a>

Seed 20025, asked 2 red and 2 blue: D at step 14, the predicted clean picture, too blurred to count. The 4-step look-ahead from step 14: the blob counter reads 1 red and 2 blue, because the tall red stack is one component. D' with one red copy of 382 pixels pasted from (32.9, 24.5) to (22.8, 51.5) (row, column).

**What to look for.** Read left to right: D at step 14, the look-ahead the counter reads, then the edit written into D. The look-ahead joins the touching red shapes into one blob, so the plan pastes one red copy.

### One try, then four, and the counter: `2-classifier-guidance/scripts/paper1/paper1_best_sampler.py`

1. [3.1 load_correction: the denoiser the best method uses](../../../../2-classifier-guidance/scripts/paper1/paper1_best_sampler.py#L336-L341), lines 336 to 341. The centre-head checkpoint (paper1-methodA-joint4-w192-u48k-centre/interaction.pt, the --checkpoint default) is loaded by pi.load_interaction, which builds InteractionNet at the checkpoint's width, 192: 9,935,939 weights.
1. [3.2 best_heun opens: each picture's own hold](../../../../2-classifier-guidance/scripts/paper1/paper1_best_sampler.py#L247-L267), lines 247 to 267. Each picture keeps its own hold window, from its repair step to 8 steps later (--hold 8); inside it, every evaluation of the step, the first and the Heun correction's, is pulled onto that picture's D' inside its edited pixels m.
1. [3.3 The step loop: one call of the corrected denoiser](../../../../2-classifier-guidance/scripts/paper1/paper1_best_sampler.py#L269-L273), lines 269 to 273. Step i calls the corrected denoiser of 1.11 at x and σ_i.
1. [3.4 At step 14: the preview and the plan](../../../../2-classifier-guidance/scripts/paper1/paper1_best_sampler.py#L279-L302), lines 279 to 302. At step 14 the code passes D through held before the preview.
1. [3.5 The shift: move x by the edit and re-evaluate](../../../../2-classifier-guidance/scripts/paper1/paper1_best_sampler.py#L303-L325), lines 303 to 325. For each repaired picture x moves by D' − D (strength 1), the step's first evaluation is taken again at the moved x (one extra evaluation), and the hold is set from step 14 to step 22.
1. [3.6 The Heun step](../../../../2-classifier-guidance/scripts/paper1/paper1_best_sampler.py#L326-L333), lines 326 to 333. The sampler takes an Euler step to the next noise level.
1. [3.7 TRY_OFFSET: where each try's noise comes from](../../../../2-classifier-guidance/scripts/paper1/paper1_best_sampler.py#L86-L86), line 86. Try j starts from seed s + 1,000,000 × j, so the 4 tries of one case start from 4 different noises, and try 0 starts from the case's own seed.
1. [3.8 The tries: the whole sampler, four times](../../../../2-classifier-guidance/scripts/paper1/paper1_best_sampler.py#L384-L389), lines 384 to 389. Each try draws its own starting noise at σ = 80 and runs best_heun to the end; the 626-case run saved all 4 finished tries, about 266.1 evaluations per picture in all.
1. [3.9 CentreCounter: a picture in, two maps of object centres out](../../../../2-classifier-guidance/scripts/paper1/paper1_best_sampler.py#L102-L126), lines 102 to 126. A second small U-Net, trained apart from the sampler on rendered scenes whose object centres are known.
1. [3.10 peaks: count the local maxima above the threshold](../../../../2-classifier-guidance/scripts/paper1/paper1_best_sampler.py#L129-L136), lines 129 to 136. A pixel is a peak when it equals the largest value in its 3 × 3 neighbourhood and exceeds the threshold the counter's checkpoint carries (chosen on validation renders).
1. [3.11 LearnedCounter.counts: the count is the number of peaks](../../../../2-classifier-guidance/scripts/paper1/paper1_best_sampler.py#L139-L159), lines 139 to 159. Loads counter.pt with its width and threshold, reads pictures in batches, and returns per picture the number of red peaks and the number of blue peaks.

**3.5 The shift: move x by the edit and re-evaluate**

<a href="pictures/seed20025-step14-after.png"><img src="pictures/seed20025-step14-after.png" width="120" alt="D re-evaluated at the shifted x: the pasted copy shows only faintly, which is why the edited pixels are held for 8 steps"></a>

D re-evaluated at the shifted x: the pasted copy shows only faintly, which is why the edited pixels are held for 8 steps.

**What to look for.** Compare the pasted red copy in D' with D re-evaluated at the moved x. Its faint return is why moving x once is not enough and the edited pixels are held.

**3.8 The tries: the whole sampler, four times**

<a href="pictures/seed20025-try0.png"><img src="pictures/seed20025-try0.png" width="120" alt="Try 0, from seed 20025 + 1,000,000 × 0: the learned counter reads 3 red, 2 blue"></a> <a href="pictures/seed20025-try1.png"><img src="pictures/seed20025-try1.png" width="120" alt="Try 1, from seed 20025 + 1,000,000 × 1: the learned counter reads 2 red, 2 blue (picked)"></a> <a href="pictures/seed20025-try2.png"><img src="pictures/seed20025-try2.png" width="120" alt="Try 2, from seed 20025 + 1,000,000 × 2: the learned counter reads 2 red, 2 blue"></a> <a href="pictures/seed20025-try3.png"><img src="pictures/seed20025-try3.png" width="120" alt="Try 3, from seed 20025 + 1,000,000 × 3: the learned counter reads 3 red, 2 blue"></a>

Try 0, from seed 20025 + 1,000,000 × 0: the learned counter reads 3 red, 2 blue. Try 1, from seed 20025 + 1,000,000 × 1: the learned counter reads 2 red, 2 blue (picked). Try 2, from seed 20025 + 1,000,000 × 2: the learned counter reads 2 red, 2 blue. Try 3, from seed 20025 + 1,000,000 × 3: the learned counter reads 3 red, 2 blue.

**What to look for.** Try 1 and try 2 read (2, 2). The rule keeps try 1 because it is the first that does.

### The pick: `2-classifier-guidance/scripts/paper1/paper1_improved_sampler.py`

1. [4.1 The pick (P1-bt): first try the learned counter reads as (k, k)](../../../../2-classifier-guidance/scripts/paper1/paper1_improved_sampler.py#L369-L379), lines 369 to 379. Every finished try is read by the learned counter (and by the blob counter, for the record); the picture kept is the first try whose learned count is (k, k), or try 0 when none is.

## What the walk leaves out

**No term figures under the equations.** The paper-walk mode draws one graph per term beside each equation; this walk carries the equations and the real pictures of seed 20025 only.

**Switches the best method leaves off.** `plan_repair_learned`, `--repair-steps` with two steps, `--correction slots` and `global`, count guidance and the in-sampler pick at step 22 are in the files and unbanded on the page.

codex stills: no

## Files

| File | What it is |
|---|---|
| `paper1-best-method-codewalk.html` | the built page, published at the link above |
| `codewalk.json` | the page's manifest: title, lede, notes, the one stage |
| `paper1-best-method-code.json` | the four files byte for byte with their 35 sections, equations, terms and pictures |
| `paper1-best-method-one-picture-high-level-design-explainer.json` | the diagram's spec, 12 boxes and 15 arrows |
| `paper1-best-method-one-picture-high-level-design-explainer.svg` | the diagram, each box coloured by its role in the ladder's colour key |
| `paper1-best-method-one-picture-high-level-design-explainer-light.png` | the diagram rendered for this README |
| `gen_codewalk.py` | writes the three JSON files, the coloured SVG and this README |
| `pictures/` | seed 20025's repair views at step 14 and its four finished tries |
