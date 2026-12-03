"""Paper 1 experiment map for 3 Dec 2026: one box per experiment, coloured by verdict; drawn from supervisor.md entries."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
C = {"pass": ("#d9f2d9", "#1b7a1b", "PASS"), "fail": ("#f9d6d5", "#b42318", "FAIL"), "inc": ("#fff4cc", "#a77b00", "MIXED"),
     "run": ("#ffe1c2", "#d46b08", "RUNNING"), "wait": ("#eeeeee", "#888888", "WAITING")}
cols = [
 ("Our method: make it better", [
  ("pass", "Best of 4, accurate-counter pick", "585 of 626 counts right, blind\n(old pick 514)"),
  ("fail", "Removal at step 18", "+46 counts but too-few +10\n(bar: at most +5)"),
  ("fail", "Particle weighting,\nclassifier weight", "174 and 187 vs best of 8 = 363\nroute closed"),
  ("wait", "Input perturbation, expert copy,\nLoRA on a frozen copy", "queued behind job caps\nstart about 05:40 SAST"),
 ]),
 ("Against the joint model (rival)", [
  ("fail", "CFGComposer-style mix", "rival wins counts (p 0.03)\nwe win contact 572 vs 522"),
  ("inc", "Rival gets the same pick", "counts level: 606 vs 616\ncontact 502 vs 576"),
  ("pass", "Unfiltered seeds", "contact lead 0.09 to 0.14\np at most 2e-8"),
  ("fail", "Blind, our 3 training seeds", "contact lead: seed 0 yes,\nseed 1 borderline, seed 2 no"),
  ("pass", "Best version at seeds 1 and 2,\nsame pick as the rival", "contact 540 and 533 vs 502\np 9e-4 and 0.009"),
 ]),
 ("Why it works, where it breaks", [
  ("pass", "Does repair paste the extra?", "yes: 38 of 51\n(bar 30)"),
  ("inc", "Which mechanism loses counts", "mixed, top share 0.35\n(bar 0.5): inconclusive"),
  ("fail", "Sampling gap on contact pixels?", "touching/apart ratio about 1\n(bar 1.5): no"),
  ("fail", "Experts already aligned\nwhere objects overlap?", "gap 1.0 to 1.6 spreads\n(bar 2): no"),
  ("fail", "Can reviewers see purple?", "12 of 40, 0 of 23\nblind purple dropped"),
 ]),
 ("Long runs and yours to decide", [
  ("fail", "Bigger experts alone", "424 vs bar 470 (old counter);\naccurate counter 581 vs 569"),
  ("wait", "Rival training seeds", "needed to settle the seed\nquestion; reserved for you"),
  ("wait", "Minimum joint set (G-05)", "protocol written;\nreserved for you"),
  ("wait", "Your 100 hand calls", "agreement figure for the\nblind reviewers"),
 ]),
]
W, H, bw, bh, gx, gy = 4, 5, 3.3, 1.15, 0.35, 0.25
fig, ax = plt.subplots(figsize=(16, 9.2)); ax.set_xlim(0, W*(bw+gx)+gx); ax.set_ylim(-0.6, H*(bh+gy)+1.3); ax.axis("off")
top = H*(bh+gy)+0.6
ax.text(0.2, top+0.45, "Paper 1 experiments, 3 Dec 2026, 17:15 UTC", fontsize=15, weight="bold", family="monospace")
for i, (title, boxes) in enumerate(cols):
    x = gx + i*(bw+gx)
    ax.text(x, top, title, fontsize=11.5, weight="bold", family="monospace")
    for j, (st, name, detail) in enumerate(boxes):
        y = top - 0.25 - (j+1)*(bh+gy)
        f, e, lab = C[st]
        ax.add_patch(FancyBboxPatch((x, y), bw, bh, boxstyle="round,pad=0.02", fc=f, ec=e, lw=2.2, ls="--" if st == "wait" else "-"))
        ax.text(x+0.08, y+bh-0.12, name, fontsize=8.8, weight="bold", va="top", family="monospace")
        ax.text(x+0.08, y+0.08, detail, fontsize=8.2, va="bottom", family="monospace")
        ax.text(x+bw-0.08, y+0.08, lab, fontsize=7.5, weight="bold", color=e, ha="right", va="bottom", family="monospace")
for k, st in enumerate(["pass", "fail", "inc", "run", "wait"]):
    f, e, lab = C[st]; x = 0.3 + k*2.2
    ax.add_patch(FancyBboxPatch((x, -0.45), 0.35, 0.25, boxstyle="round,pad=0.01", fc=f, ec=e, lw=2))
    ax.text(x+0.45, -0.33, {"pass":"passed its bar","fail":"failed / no","inc":"mixed or inconclusive","run":"running now","wait":"waiting"}[st], fontsize=9, va="center", family="monospace")
fig.savefig("paper1-experiments-2026-12-03.png", dpi=130, bbox_inches="tight", facecolor="white")
