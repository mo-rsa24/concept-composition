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
