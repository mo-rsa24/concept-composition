"""Paper 1 on 4 December 2026: every experiment of the day as four lanes of boxes, coloured by verdict.

Numbers are copied from artifacts/notes/progress/setup/supervisor.md (entries of 2026-12-04); blind reads on the
626 evaluation cases unless a box says 384 (the tuning screen).
Run: python draw_paper1_today.py  (writes paper1-experiments-2026-12-04.png beside this file)
"""
import os
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

C = {  # fill, edge
    "pass": ("#d7eed8", "#2e7d32"),
    "fail": ("#f8d7d7", "#c62828"),
    "trade": ("#fde3c4", "#e65100"),
    "run": ("#dbeafa", "#1565c0"),
    "find": ("#ececec", "#555555"),
}

LANES = [
    ("Counts in\none try", [
        ("fail", "Counter steer\n(CT1, P1-bx)\n270 vs 275"),
        ("fail", "Per-colour count\nswap (CT5)\ndoes not act"),
        ("trade", "Remove extras at\nstep 18 (CT6)\n+45 right, +10 short"),
        ("fail", "Remove if confident\n(P1-cl)\nno threshold qualifies"),
        ("fail", "Experts' count push\n(CT5c, CT1b)\nlabels stop at 3"),
        ("fail", "Remove, look ahead,\nundo (P1-cn)\ntoo few 27"),
        ("trade", "Undo unless both\ncolours right (P1-cs)\nblind +31 right, +14 short"),
        ("fail", "Keep step-14 repair\n(P1-ct, screen)\n308 vs bar 315"),
        ("pass", "P1-ct blind, 626\n(P1-cu)\n500 vs 431 right"),
        ("pass", "P1-ct best of 4\n(P1-cv)\n592 vs 587"),
        ("pass", "P1-ct best of 3\n(P1-cw)\n= best of 4, 0.81x cost"),
        ("fail", "Add with look-ahead\n(P1-db, screen)\n315 vs bar 318"),
    ]),
    ("Picture\nquality", [
        ("find", "QI1-6 measured\ncolour, ghosts, KID\nall need work"),
        ("find", "QI7\nexperts are fine"),
        ("find", "QI8 cause:\nsecond pass of the\ncorrection per step"),
        ("fail", "Twice early, once\nlate (P1-ck)\ntouching -15"),
        ("pass", "Halved late pass\n(P1-cm, screen)\nKID 888 to 628"),
        ("fail", "Halved, blind\nsingle try\ncounts -11"),
        ("trade", "Halved, best of 4\n(P1-cq)\ntouching 555 vs 576"),
        ("pass", "Halved under P1-ct\n(P1-cz, screen)\n323 vs 308, KID 647"),
        ("pass", "P1-cz blind, 626\n(P1-dc): 521 vs 501\nghosts 7% to 0.5%"),
        ("fail", "Full pass at joins\n(P1-de, screen)\ntouching 346 = P1-cz"),
    ]),
    ("Against the\njoint model", [
        ("trade", "P1-ct vs tuned joint\nsingle try (P1-cx)\ncounts 499 vs 450 ✓\ntouching level"),
        ("find", "QI12: counter misses\nmissing objects\non removal methods"),
        ("find", "QI13: reviewers count\n1-2 pixel gaps\nas touching"),
        ("pass", "Strict touching rule\n(P1-cy)\n557 vs 538, p 0.038"),
        ("trade", "Equal compute\n(P1-da, joint best of 5)\ntouching 555 vs 507 ✓\ncounts 505 vs 607"),
        ("trade", "P1-cz vs joint (P1-dd)\ncounts 520 vs 460 ✓\ntouching 548 vs 537 ✗\nvs best of 5: 548 vs 506 ✓"),
    ]),
    ("Trainings\n(multi-day)", [
        ("fail", "Method C push\n(CT9, P1-cj)\nno signal before step 19"),
        ("fail", "Adversarial fine-tune\n(CT9, P1-ci)\ndiscriminator at 0.504"),
        ("fail", "Revision P1-df\ndiscriminator gate\n0.50 vs 0.80, closed"),
        ("fail", "Two-pass training\n(CT4, P1-ca)\ncounts +14, touching -18"),
        ("run", "Rollout training\n(CT3, P1-bz)\nabout 3 more days"),
        ("run", "Token adapters (CT7)\nrestarted, stable\noptimiser"),
        ("run", "G1 guidance head\n(CT10)\n~43 hours"),
    ]),
]

BW, BH, GX, GY = 2.55, 1.3, 0.32, 0.75
LX = 2.6
ncol = max(len(b) for _, b in LANES)
W = LX + ncol * (BW + GX)
H = len(LANES) * (BH + GY) + 1.3
fig, ax = plt.subplots(figsize=(W, H))
ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
ax.text(0.15, H - 0.35, "Paper 1, 4 December 2026: every experiment and its verdict (blind on the 626 evaluation cases unless marked screen)",
        fontsize=15, weight="bold", va="top", family="monospace")
for li, (name, boxes) in enumerate(LANES):
    y = H - 1.2 - li * (BH + GY) - BH
    ax.text(0.15, y + BH / 2, name, fontsize=11.5, weight="bold", va="center", family="monospace", wrap=True)
    for bi, (kind, txt) in enumerate(boxes):
        x = LX + bi * (BW + GX)
        fc, ec = C[kind]
        ax.add_patch(FancyBboxPatch((x, y), BW, BH, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    fc=fc, ec=ec, lw=2))
        ax.text(x + BW / 2, y + BH / 2, txt, ha="center", va="center", fontsize=8.4, family="monospace")
        if bi:
            ax.annotate("", xy=(x - 0.02, y + BH / 2), xytext=(x - GX + 0.02, y + BH / 2),
                        arrowprops=dict(arrowstyle="->", color="#444444", lw=1.2))
lx = LX
for kind, lab in [("pass", "passed its bar"), ("fail", "failed, closed"), ("trade", "mixed: a gain with a cost"),
                  ("find", "measurement or diagnosis"), ("run", "running")]:
    fc, ec = C[kind]
    ax.add_patch(FancyBboxPatch((lx, 0.25), 0.4, 0.3, boxstyle="round,pad=0.01", fc=fc, ec=ec, lw=2))
    ax.text(lx + 0.5, 0.4, lab, va="center", fontsize=10, family="monospace")
    lx += 0.6 + 0.16 * len(lab) + 0.6
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "paper1-experiments-2026-12-04.png")
fig.savefig(out, dpi=110, bbox_inches="tight", facecolor="white")
print(out)
