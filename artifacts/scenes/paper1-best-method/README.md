# Paper 1's best method, as a zoom ladder

The centre-head correction with layout repair, best of 4 tries picked by the accurate counter, explained from the whole method down to the code. The ladder's record is `ladder.json`; every number on every figure comes from `make_numbers.py` and its `numbers.json`; the walk follows [the route file](../../../plans/route-zoom-ladder-paper1-best-method.md).

## Reading order

<a href="network-view/00-overview.png"><img src="network-view/00-overview.png" width="200" alt="One real case followed from starting noise through the repair to the four tries and the counter's pick"></a>

**00, the whole method on one real case.** Seed 20025, asked for 2 red and 2 blue. The look-ahead at step 14 reads the tall red stack as one object, so the repair pastes a red copy; try 0 ends with 3 red. The old blob counter read try 0 as 2 and 2 and would have kept it; the accurate counter rejects it and picks try 1. The lower lane is what runs inside every step: three frozen experts, their plain sum, and the trained correction added twice. The bars are the 626-case results. Drawn by `network-view/draw_00_overview.py` from the run's saved repair views (`paper1-p1aj-n4-626/c2/repairs/`), its saved tries, `picks.json` from P1-bt, and the starting noise recomputed from the seed.

## Style samples

`style-gate/` holds the four candidate styles drawn on the correction's U-Net, the experts' product and one sampler step; the owner chose the annotated overview with cheat-sheet parts.
