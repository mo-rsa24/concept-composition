# Does a better split VAE raise the decoder ceiling (Paper 1, D55)

**No.** None of the four one-change variants of study 4's split VAE raises swap decoding on the 50 unseen digit-colour pairs by
the registered 0.05, so D54's arm 6 keeps study 4's recipe. The best, the colour code tied to RGB (V4), is ahead of the control by
0.030 with a 98.75 percent interval of [+0.005, +0.063].

**Words this uses.** **Swap decoding:** the shape block (code numbers 0 to 15) of a digit-d picture joined to the colour block
(numbers 16 to 19) of a colour-c picture, decoded, for a pair (d, c) never seen in training. It is what a perfect latent sampler
would get. **Both right:** D44's scorer reads the asked digit in the asked colour. **Variety floor:** the same join made from
random training pictures of digit d and colour c, with no model in the latent at all.

| Candidate | Swap both right, mean of seeds 0 to 2 | Minus the control [98.75%] | Seen reconstruction | Verdict |
|---|---|---|---|---|
| V0, the control (study 4's VAE plus seeds 1 and 2) | 0.869 | | 0.935 | |
| V1, cycle consistency on swapped codes | 0.888 | +0.019 [+0.007, +0.032] | 0.932 | null |
| V2, decoder twice as wide | 0.880 | +0.011 [−0.010, +0.036] | 0.951 | null |
| V3, a penalty on colour drift along shape paths | 0.894 | +0.024 [+0.013, +0.039] | 0.937 | null |
| V4, the colour code regressed on palette RGB | 0.899 | +0.030 [+0.005, +0.063] | 0.942 | null |

Every number, each bar's verdict with its interval, and each prediction against its outcome are in [the D55 read](d55-read.md),
with the machine-readable copy in [its JSON](d55-read.json) and step 0's tables in [the step 0 record](step0.json).

**What this folder holds.** Copies of the read files the run wrote to `/datasets/mmolefe/poe_repair_min/paper1/paper1-d55/`.
The VAEs, their codes, their swap pictures (`vae-<candidate>-s<seed>/swap-100.npz`) and their per-VAE reads (`read.json`, each
carrying its candidate and seed beside every number) stay there. No figure was drawn for this question.

**How it was made.** `2-classifier-guidance/scripts/paper1/paper1_d55.py` on branch `exec/paper1-d55`, launched with
`launch_d55.sh run` from commit `05782293`: the 15 VAEs in `batch` job 105278 (19 min 29 s on an RTX 3060), the reads in jobs
105279 to 105283, the bars in job 105284, on 10 December 2026. Step 0 ran on the CPU in the session. The design is the D55
entry in [the experiment designs](../../../../artifacts/notes/paper-1-investigation/review-experiment-designs.md), with the
build's choices in the entry that follows it, written before anything trained. Both entries are on branch
`exec/classifier-guidance-ladder` (commits `f4b60a6a` and `dfea92bd`); this branch's copy of that file predates them.
