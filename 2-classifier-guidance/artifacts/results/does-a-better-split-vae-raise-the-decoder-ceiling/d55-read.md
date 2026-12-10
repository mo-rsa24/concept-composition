# D55: an improved split VAE and the decoder ceiling, the read

Design: review-experiment-designs.md, D55 (commit f4b60a6a), build choices appended before the run. Made by `2-classifier-guidance/scripts/paper1/paper1_d55.py` on branch `exec/paper1-d55`, commit `05782293`, 2026-12-10 09:06:53 UTC. Every number below is in `d55-read.json` beside this file, and each VAE's own read (`vae-<candidate>-s<seed>/read.json`) carries its candidate and seed beside every metric.

**The bars, as registered.** Each candidate's swap both-right (unseen pairs, 100 per pair, seed 5313), mean over its three seeds, minus V0's, bootstrap over the 50 unseen pairs at 98.75 percent. Raises unseen swap: ahead by at least 0.05 with the interval above 0, while seen reconstruction is no more than 0.02 below V0's and the leakage gain no more than 0.03 above V0's. Closes the gap: in addition, swap both-right at least the candidate's own seen reconstruction minus 0.03. Lowers it: V0 ahead by at least 0.05. Null: otherwise. Yellow and magenta: on the 10 unseen pairs in those two colours, swap colour right at least 0.80 in each colour, with the interval of the difference from V0 above 0. The floor every expert-based latent arm must beat: the label-only variety read on the same VAE, ahead with the 95 percent interval over the 50 pairs above 0.

**The control.** V0 seed 0 did not reproduce study 4's codes to within 0.001 (largest difference 4.678), so, as the design sets out, V0 is study 4's own VAE (`paper1-d53v/vae-split`) plus seeds 1 and 2. The retrained seed 0 is kept in `vae-V0-s0/` and not used in any bar.

## The five candidates

Swap both right is the share of the 5,000 swap pictures (unseen pairs, 100 per pair, seed 5313) that D44's scorer reads as the asked digit in the asked colour, mean over seeds 0, 1 and 2. The difference from V0 is per pair, bootstrapped over the 50 unseen pairs at 98.75 percent. Seen reconstruction is both right on the 6,000 seen validation pictures. Leakage gain is the 03:25 gain probe's mean over its two directions. Yellow and magenta are swap colour right in those colours.

| Candidate | Swap both right (seeds 0, 1, 2) | Minus V0 [98.75%] | Seen reconstruction | Leakage gain | Yellow / magenta colour right | Verdict |
|---|---|---|---|---|---|---|
| V0: control, study 4's recipe | 0.869 (0.854, 0.881, 0.873) | | 0.935 | 0.0736 | 0.651 / 0.558 | control |
| V1: cycle consistency on swapped codes | 0.888 (0.900, 0.884, 0.880) | +0.019 [+0.007, +0.032] | 0.932 (-0.003) | 0.0385 (-0.0351) | 0.655 / 0.642 | null |
| V2: decoder widths doubled, one more convolution | 0.880 (0.892, 0.878, 0.869) | +0.011 [-0.010, +0.036] | 0.951 (+0.016) | 0.1303 (+0.0567) | 0.681 / 0.733 | null |
| V3: traversal penalty on stroke colour | 0.894 (0.861, 0.912, 0.909) | +0.024 [+0.013, +0.039] | 0.937 (+0.002) | 0.0787 (+0.0051) | 0.723 / 0.657 | null |
| V4: colour code regressed on palette RGB | 0.899 (0.901, 0.892, 0.904) | +0.030 [+0.005, +0.063] | 0.942 (+0.007) | 0.0896 (+0.0160) | 0.743 / 0.775 | null |

## Each bar's verdict

- **V1, null.** Ahead of V0 by +0.0186, interval [+0.007, +0.032] (raise needs at least +0.05 with the interval above 0). Seen reconstruction -0.0028 against V0 (no lower than -0.02: met); leakage gain -0.0351 against V0 (no higher than +0.03: met). Swap minus its own reconstruction -0.044 (closing needs at least -0.03). Yellow and magenta bar: yellow 0.655 (V0 0.651, +0.004 [-0.016, +0.031], fails); magenta 0.642 (V0 0.558, +0.084 [+0.055, +0.147], fails); fails.
- **V2, null.** Ahead of V0 by +0.0106, interval [-0.010, +0.036] (raise needs at least +0.05 with the interval above 0). Seen reconstruction +0.0161 against V0 (no lower than -0.02: met); leakage gain +0.0567 against V0 (no higher than +0.03: not met). Swap minus its own reconstruction -0.071 (closing needs at least -0.03). Yellow and magenta bar: yellow 0.681 (V0 0.651, +0.029 [-0.025, +0.115], fails); magenta 0.733 (V0 0.558, +0.175 [+0.107, +0.245], fails); fails.
- **V3, null.** Ahead of V0 by +0.0244, interval [+0.013, +0.039] (raise needs at least +0.05 with the interval above 0). Seen reconstruction +0.0024 against V0 (no lower than -0.02: met); leakage gain +0.0051 against V0 (no higher than +0.03: met). Swap minus its own reconstruction -0.043 (closing needs at least -0.03). Yellow and magenta bar: yellow 0.723 (V0 0.651, +0.071 [+0.051, +0.103], fails); magenta 0.657 (V0 0.558, +0.099 [+0.063, +0.151], fails); fails.
- **V4, null.** Ahead of V0 by +0.0296, interval [+0.005, +0.063] (raise needs at least +0.05 with the interval above 0). Seen reconstruction +0.0073 against V0 (no lower than -0.02: met); leakage gain +0.0160 against V0 (no higher than +0.03: met). Swap minus its own reconstruction -0.043 (closing needs at least -0.03). Yellow and magenta bar: yellow 0.743 (V0 0.651, +0.091 [+0.022, +0.179], fails); magenta 0.775 (V0 0.558, +0.217 [+0.127, +0.373], fails); fails.

**Passing 'raises':** none. **Recipe for D54's arm 6:** study 4's recipe (no candidate passes 'raises').

## The variety floor

The label-only variety read (a random digit-d training picture's shape block with a random colour-c training picture's colour block, 100 per unseen pair, seed 5312) per VAE; an expert-based latent arm counts as adding something only when ahead of its own VAE's floor with the 95 percent interval over the 50 pairs above 0.

| VAE | Variety both right |
|---|---|
| V0-s0 | 0.877 |
| V0-s1 | 0.901 |
| V0-s2 | 0.897 |
| V1-s0 | 0.920 |
| V1-s1 | 0.908 |
| V1-s2 | 0.900 |
| V2-s0 | 0.913 |
| V2-s1 | 0.903 |
| V2-s2 | 0.892 |
| V3-s0 | 0.880 |
| V3-s1 | 0.927 |
| V3-s2 | 0.928 |
| V4-s0 | 0.922 |
| V4-s1 | 0.922 |
| V4-s2 | 0.929 |

## Step 0: what the wrong yellows and magentas read as (study 4's VAE)

- registered_swap_npz, yellow: 41 wrong of 100; read as {'orange': 40, 'grey': 1}; share read as orange 0.97561; mean stroke RGB of the wrong ones [185.6, 171.6, 0.0], of the right ones [209.5, 204.9, 0.0].
- registered_swap_npz, magenta: 36 wrong of 100; read as {'rose': 25, 'violet': 11}; share read as rose 0.69444; mean stroke RGB of the wrong ones [186.5, 0.0, 180.7], of the right ones [208.3, 0.0, 209.7].
- diagnostics_100_per_pair_seed5313, yellow: 201 wrong of 500; read as {'orange': 201}; share read as orange 1.0; mean stroke RGB of the wrong ones [190.1, 173.6, 0.0], of the right ones [211.4, 206.3, 0.0].
- diagnostics_100_per_pair_seed5313, magenta: 213 wrong of 500; read as {'rose': 100, 'violet': 113}; share read as rose 0.46948; mean stroke RGB of the wrong ones [181.1, 0.0, 182.7], of the right ones [207.1, 0.0, 208.1].

Prediction (Wrong yellows read as orange and wrong magentas as rose on at least 0.7 of them, at about 0.7.): **failed**.

Study 4b's block experts at K0: both right 0.8612 against study 4's variety 0.8766: -0.0154, 95 percent interval [-0.029, -0.002]; does not clear the floor.

Study 4b's block experts at K20: both right 0.8840 against study 4's variety 0.8766: +0.0074, 95 percent interval [-0.005, +0.021]; does not clear the floor.

## Predictions against outcomes

- **step0.** Predicted: Wrong yellows read as orange and wrong magentas as rose on at least 0.7 of them, at about 0.7. Outcome: failed.
- **V1.** Predicted: Raises at about 0.5 (swap 0.88 to 0.92); closes the gap at about 0.2. Outcome: verdict null; swap mean 0.888.
- **V2.** Predicted: Null at about 0.6, with reconstruction up 0.01 to 0.03 and swap within 0.03 of V0. A surprise is V2 closing the gap. Outcome: verdict null; reconstruction +0.016 against V0 (predicted +0.01 to +0.03); swap +0.011 against V0 (predicted within 0.03).
- **V3.** Predicted: Raises at about 0.35. Outcome: verdict null; swap mean 0.894.
- **V4.** Predicted: Raises at about 0.45; fixes yellow and magenta at about 0.5. Outcome: verdict null; swap mean 0.899.
- **any_closes.** Predicted: Any candidate closes the gap: about 0.3. Outcome: no.
- **experts.** Predicted: The experts on the best VAE beat its variety floor: about 0.4. They track the swap read (within 0.03). Outcome: not run: no candidate passes 'raises'; the design runs this step only if one does.

V2's decoder weights: study 4's 845,667, V2's 3,399,427.

## The experts on the best VAE

Skipped: no candidate passes 'raises'; the design runs this step only if one does
