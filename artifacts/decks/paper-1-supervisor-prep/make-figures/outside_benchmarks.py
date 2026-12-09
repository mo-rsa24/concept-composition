"""Outside CLEVR: the like-for-like comparisons we ran, all against the correction. Numbers from supervisor.md, 9 December 11:28 UTC, read files under /datasets/mmolefe/poe_repair_min/paper1/:
D44 (paper1-d44-read, 7 December 23:55) correction 0.596, joint 0.987, plain sum 0.380; D44b (paper1-d44b-read) picked over four tries 0.853 (try 0: 0.671), joint 0.994, plain sum 0.508; D44c (paper1-d44c-read, CoInD's harder split, 19 of 100 pairs seen) 0.280, 0.848, 0.201;
D46 (paper1-d46-read, CelebA with 'smiling male' held out) 0.189, 0.814, 0.692; D48 (paper1-d48-read, Langevin corrector, 20 steps, Coloured MNIST) correction 0.596 to 0.473, plain sum 0.380 to 0.637, joint 0.987, 2,049 network calls per picture against 315.
Measure: share of generated pictures with both attributes right on the unseen combinations. Usage: python outside_benchmarks.py <out_dir>
"""
import sys, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
out = sys.argv[1]; INK = "#1d2433"; plt.rcParams.update({"font.family": "DejaVu Sans"})
fig = plt.figure(figsize=(17, 9.4)); fig.patch.set_facecolor("#fbfaf6")
fig.text(0.012, 0.968, "Outside CLEVR the like-for-like comparisons were run, and the correction lost", fontsize=19, weight="bold", color=INK, ha="left", va="center")
fig.text(0.012, 0.935, "Share of pictures with both attributes right, on combinations never seen in training (higher is better). Same scorer for the three bars of a group.", fontsize=11.5, color=INK, ha="left", va="center")
groups = [("Coloured MNIST\n(D44, one try)", (0.596, 0.987, 0.380)), ("Coloured MNIST\n(D44b, best of four tries)", (0.853, 0.994, 0.508)), ("CoInD's harder split\n(D44c, 19 of 100 pairs seen)", (0.280, 0.848, 0.201)), ("CelebA, 'smiling male'\nheld out (D46)", (0.189, 0.814, 0.692))]
cols = ["#2b8a3e", "#4c4f9c", "#adb5bd"]; names = ["ours (the correction)", "joint model", "plain sum"]
ax = fig.add_axes([0.05, 0.22, 0.58, 0.62]); w = 0.26
for k in range(3):
    xs = np.arange(4) + (k - 1) * w; vals = [g[1][k] for g in groups]
    ax.bar(xs, vals, w * 0.92, color=cols[k], label=names[k])
    for x, v in zip(xs, vals): ax.text(x, v + 0.015, f"{v:.3f}", ha="center", fontsize=8.6, weight="bold")
ax.set_xticks(range(4)); ax.set_xticklabels([g[0] for g in groups], fontsize=9.2); ax.set_ylim(0, 1.12); ax.set_ylabel("both attributes right (of 1)", fontsize=10); ax.spines[["top", "right"]].set_visible(False); ax.legend(loc="upper right", fontsize=9.2, frameon=False, ncol=3, bbox_to_anchor=(1.0, 1.06))
# D48
a2 = fig.add_axes([0.70, 0.52, 0.27, 0.32]); x = np.arange(2); a2.bar(x - 0.2, [0.596, 0.473], 0.36, color="#2b8a3e", label="ours"); a2.bar(x + 0.2, [0.380, 0.637], 0.36, color="#adb5bd", label="plain sum")
a2.axhline(0.987, color="#4c4f9c", lw=1.6, ls="--"); a2.text(1.45, 0.987, "joint 0.987", fontsize=8.4, color="#4c4f9c", va="bottom", ha="right")
for xi, v in ((-0.2, 0.596), (0.8, 0.473), (0.2, 0.380), (1.2, 0.637)): a2.text(xi, v + 0.02, f"{v:.3f}", ha="center", fontsize=8.6, weight="bold")
a2.set_xticks(x); a2.set_xticklabels(["no corrector", "Langevin corrector,\n20 steps"], fontsize=8.8); a2.set_ylim(0, 1.15); a2.spines[["top", "right"]].set_visible(False); a2.legend(fontsize=8.4, frameon=False, loc="center left", bbox_to_anchor=(0.0, 0.78))
a2.set_title("Langevin corrector on Coloured MNIST (D48)", fontsize=10, color=INK, loc="left")
fig.text(0.70, 0.46, "It helps the plain sum and hurts the correction. The corrected-sum\nlead disappears, at 2,049 network calls per picture against 315.", fontsize=8.8, color="#6b7686", ha="left", va="center", linespacing=1.35)
fig.patches.append(matplotlib.patches.FancyBboxPatch((0.012, 0.015), 0.976, 0.14, boxstyle="round,pad=0.003", transform=fig.transFigure, fc="white", ec=INK, lw=1.6))
fig.text(0.024, 0.128, "Plain reading", fontsize=11.5, weight="bold", color="#1c5fd6", ha="left", va="center")
fig.text(0.024, 0.075, "Outside CLEVR the joint model wins clearly everywhere we tested, and on CelebA the correction is below the plain sum. The claim stays the CLEVR result on how few joint scenes are needed, which the second blind round decides on Friday.\nCoInD prints 52.38 percent on its own palette, scorer and networks: that is a scale only, not a comparison. DCFM's printed FID values use their own setup, so they sit beside ours as marked different.", fontsize=9.3, color=INK, ha="left", va="center", linespacing=1.4)
fig.savefig(f"{out}/outside-benchmarks.png", dpi=100, bbox_inches="tight", facecolor="#fbfaf6"); plt.close(fig)
