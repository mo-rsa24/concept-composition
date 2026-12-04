# Route: the zoom ladder for Paper 1's best method

The ladder explains the best method (centre-head correction, layout repair, best of 4 picked by the accurate counter) from the whole method down to the code. Its record is [the ladder record](../artifacts/scenes/paper1-best-method/ladder.json); every number comes from [the numbers script](../artifacts/scenes/paper1-best-method/make_numbers.py).

- [x] **Rung 0, the overview.** One annotated figure following seed 20025 (2 red, 2 blue) from starting noise through the repair at step 14 to the four tries and the counter's pick. Leaves `network-view/00-overview.png`.
- [x] **Rung 0.5, the network views.** Three cheat-sheet figures in zoom order: the three experts, their plain sum and the fix; inside the correction network with its inputs and conditioning; the accurate counter. Leaves `network-view/01..03-*.png`.
- [x] **Rung 3, the code walk.** `InteractionNet.raw()` and `forward()`, `interaction_denoiser`, the repair and the pick, each block beside its equation. Leaves `code-walk/`.
- [x] **Close.** `README.md` in the scene folder: the figures in reading order, each with its card entry.
