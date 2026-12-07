# Paper 2: the record of decisions and results

Entries are dated in UTC, newest at the bottom. Earlier Paper 2 entries are on [the supervisor page](supervisor.md),
and the plain overview is [the Paper 2 summary](paper-2-executive-summary.md).

2026-12-04 14:15 UTC, **P2-m, the DPO dial's held-out preference accuracy: bar not met.** At checkpoint 1,000, the one
the bar reads (`paper2_p2m_eval.py`, `MIN_HELDOUT_ACCURACY = 0.7`), the dial gives the good picture the higher implicit
reward on **0.5 of 10 held-out pairs** (checkpoint 250: 0.4; checkpoint 500: 0.7) and on 1.0 of 33 training pairs.
Ten pairs is too few to separate 0.5 from 0.7 with any confidence. Source:
`/datasets/mmolefe/poe_repair_min/paper2/paper2-p2m-dpo/accuracy.json` (written 2026-12-01). The other P2-m bar, two
clear at least 0.20 above CO3 on the 64 held-out pictures, is unread: the 64 DPO pictures are in
`paper2-p2m-eval/dpo/`, and there is no CO3 row, no check of the saved CO3 pictures against a redraw, and no blind
sheet.

2026-12-04 14:30 UTC, **P2-m, judging the DPO dial: the owner said yes; conditions written before any new picture.**
Question: does CO3 with the DPO dial draw two clear animals more often than CO3 alone on the 16 held-out pairs at
seeds 16001 to 16004? Bar, unchanged from 2026-12-01 17:49 UTC and held in `paper2_p2m_eval.py`: two clear at least
0.20 above CO3 on the 64 matched pictures (13 more pictures) with a one-sided exact McNemar p below 0.05. Prediction,
also unchanged: not met. How this differs from the 2026-12-01 design: (1) both rows are drawn again on one cluster
RTX 3090, where the design reused the saved CO3 pictures after a same-card check that never ran and the DPO pictures
came from a RunPod RTX 4090; the 4090 pictures are kept and not judged; (2) the sheet holds two rows (128 pages),
since the DreamSync dial is not trained. A later DreamSync read needs these CO3 pages on its sheet again.
Job: `2-classifier-guidance/scripts/paper2/paper2_p2m_samecard.sbatch`, output
`/datasets/mmolefe/poe_repair_min/paper2/paper2-p2m-eval/same-card/`. Not submitted when this entry was written.

2026-12-07 04:20 UTC, **Toy rung, dials trained on exact labels: question, bars and prediction, written before any code or run.** Why:
the four toy dials were trained on the base model's own drawings (identity and binding by gradient through a soft reading of
the model's decoded estimate, with targets placed where the model drew its objects; count and relation by fine-tuning on the
frozen model's own draws that hit the target; `2-classifier-guidance/scripts/paper2/toy/dials_toy.py`, header). None steered
alone: success at strength 1 was identity 0.304, binding 0.001, count 0.168, relation 0.221 on the toy CO3 base (identity
0.160, binding 0.602, count 0.448, relation 0.506 on the width-128 base), against 0.85 (supervisor, 2026-11-29 12:10 UTC). No
dial was trained on the toy's exact labels, which exist for free (true objects, colours and positions on every one of the
200,000 canvases). Question: does a dial trained on exact labelled canvases steer alone, and does it leave the other dials'
properties unchanged when stacked? One axis changes against the earlier dials: where the target comes from (exact labels
against the model's own draws). Fixed: rank 4 on every convolution and linear layer, the same closeness term, the same noise
window, the same held-out test conditions (binding trained on green diamond and tested on yellow square), the same seeds, the
same 1,024 test canvases, the same random dial of equal norm. Bars, unchanged from `dials_toy.py`: success at strength 1 at
least 0.85 (`R1_DIAL_HIT_MIN`), rising with strength, and a lead over the random dial of at least 0.20 with p below 0.05
(`R1_DIAL_VS_RANDOM_MIN`, `P_MAX`); stacked pairs show interference of at least 0.10 with a bootstrap interval above 0
(`R1_INTERFERENCE_SHOWN`). Verdict on the question (new, written now): at least 2 of 4 dials meet every solo bar means the
training signal was the blocker and the stacking test goes ahead; exactly 1 means inconclusive; 0 means the signal was not the
blocker and the toy gives no support for stacked dials. Order: the width-128 conditional base first (stage 2 took 151 seconds
before), the toy CO3 base (1,493 seconds) only if at least one dial passes on the first. Prediction: identity and binding
reach 0.85, count and relation do not, and at least one stacked pair interferes at 0.10 or more. Cost: not measured; the old
stage 2 took 151 seconds and the width-128 base trained in 29 minutes, so I expect under one GPU-hour in all, through `sbatch`
only, with the queue position told to the owner first. Nothing written or run yet beyond this entry.
