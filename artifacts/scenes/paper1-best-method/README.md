# Paper 1's best method, as a zoom ladder

The centre-head correction with layout repair, best of 4 tries picked by the accurate counter, explained from the whole method down to the code. The ladder's record is `ladder.json`; every number on every figure comes from `make_numbers.py` and its `numbers.json`; the walk follows [the route file](../../../plans/route-zoom-ladder-paper1-best-method.md).

## Reading order

<a href="network-view/00-overview.png"><img src="network-view/00-overview.png" width="200" alt="One real case followed from starting noise through the repair to the four tries and the counter's pick"></a>

**00, the whole method on one real case.** Seed 20025, asked for 2 red and 2 blue. The look-ahead at step 14 reads the tall red stack as one object, so the repair pastes a red copy; try 0 ends with 3 red. The old blob counter read try 0 as 2 and 2 and would have kept it; the accurate counter rejects it and picks try 1. The lower lane is what runs inside every step, each network drawn as a small U-Net: three frozen experts (faded), their plain sum, and the trained correction (glowing) added twice; the counter's U-Net sits beside the pick. The bars are the 626-case results. Drawn by `network-view/draw_00_overview.py` from the run's saved repair views (`paper1-p1aj-n4-626/c2/repairs/`), its saved tries, `picks.json` from P1-bt, and the starting noise recomputed from the seed.

<a href="network-view/01-experts-and-sum.png"><img src="network-view/01-experts-and-sum.png" width="200" alt="The three frozen experts' real guesses, their plain sum going dark where red and blue overlap, the correction's two passes and the corrected guess"></a>

**01, one call of the composed denoiser.** The three frozen experts' real guesses at step 14 (sigma 3.83), their plain sum (dark where red and blue overlap), the correction's two passes (mean size 0.019 then 0.009 on the -1 to 1 scale) and the corrected guess, with the overlap enlarged. x is the picked picture noised to step 14's level with the seed's own noise, a stand-in for the sampler's own x at that step. Drawn by `network-view/draw_01_experts_and_sum.py` from `network-view/real_pass.npz`, which `network-view/real_pass.py` computes with the run's own networks.

<a href="network-view/02-inside-delta.png"><img src="network-view/02-inside-delta.png" width="200" alt="Inside the correction network: 12 input channels, 192 channels at 64 by 64, 384 at 32 by 32, a skip, a zero-initialised output, and the conditioning path from sigma and the count"></a>

**02, inside the correction network.** A small U-Net with 9,935,939 weights: the noisy picture and the three guesses as 12 channels at 64 by 64; 192 channels at 64 by 64, 384 at 32 by 32, the 192-channel map joined back by a skip (576 channels), and a last 3 by 3 convolution that starts at zero, scaled by c_out. Sigma and the count go through 32 sine and cosine values and a one-hot to a 256-value vector that scales and shifts every residual block. The centre head is used only in training. Drawn by `network-view/draw_02_inside_delta.py`; sizes read from `paper1_interaction.py` through `numbers.json`.

<a href="network-view/03-counter.png"><img src="network-view/03-counter.png" width="200" alt="The accurate counter's U-Net and its real red and blue centre maps on the four tries"></a>

**03, the accurate counter.** A small U-Net (769,410 weights, base width 32) that turns a picture and its difference from the empty floor into a red and a blue centre map; the count is the number of peaks above 0.5. On try 0 its red map puts two peaks on the tall red stack and one on the pasted copy, so it reads 3 red and the try is dropped. Drawn by `network-view/draw_03_counter.py` from the counter's real maps in `real_pass.npz`.

**Code walk, the code that makes one picture.** The four source files cut into 35 sections in the order the method runs (the correction network and the composed denoiser in `paper1_interaction.py`, the repair in `paper1_layout_repair.py`, the sampler and the counter in `paper1_best_sampler.py`, the pick in `paper1_improved_sampler.py`), each beside the equation its lines compute and the figures above where they apply. Open the [interactive code walk](https://claude.ai/artifact/CzdRM8CGQejHMQN6KxZLLJ) or read [its page in this folder](code-walk/README.md); `code-walk/gen_codewalk.py` rebuilds it. Built by `hld-diagram --codewalk`.

## Still owed

- The scene library entries (the Obsidian section and the card links) are not written.
- The Greek letters inside the code walk's equations show as empty boxes on the cluster host, which lacks the font; a laptop browser should draw them and has not been checked.

## Style samples

`style-gate/` holds the four candidate styles drawn on the correction's U-Net, the experts' product and one sampler step; the owner chose the annotated overview with cheat-sheet parts.
