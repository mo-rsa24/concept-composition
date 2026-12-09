"""CFGComposer printed results. Numbers from the project's reading note of arXiv 2611.15101 (second-hand; the PDF is not on disk): Table II (SRGR 0.9916 against 0.8018 RoboGesture fine-tuned; FID 27.18 against 62.31 DiffSHEG on BEAT plus AT2M;
G-MSE 0.0079 against 0.0139 DiffSHEG fine-tuned), Table I (beat alignment 0.1826 against 0.1808 SemTalk, ground truth 0.1743, closer is better; human net preference on semantic accuracy +0.570 against -0.132 DiffSHEG, 17 raters, 50 test clips), Figure 4 (SRGR about 0.915 at lambda 0, about 0.987 at lambda 1, read from a plot).
Usage: python cfgcomposer_results.py <out_dir>
"""
import sys, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
out = sys.argv[1]; INK = "#1d2433"; plt.rcParams.update({"font.family": "DejaVu Sans"})
fig = plt.figure(figsize=(17, 9.8)); fig.patch.set_facecolor("#fbfaf6")
fig.text(0.012, 0.972, "CFGComposer: what it reports", fontsize=19, weight="bold", color=INK, ha="left", va="center")
fig.text(0.012, 0.94, "Printed numbers from the project's reading note (the PDF is not on disk). One run, no seeds. Each panel: CFGComposer against the best baseline the paper lists for that metric.", fontsize=11.2, color=INK, ha="left", va="center")
panels = [("SRGR (0 to 1, higher is better)", "Table II", [("best baseline\nRoboGesture, fine-tuned", 0.8018, "#adb5bd"), ("CFGComposer", 0.9916, "#e8590c")], 1.12, None),
          ("FID on a motion encoder (lower is better)", "Table II", [("best baseline\nDiffSHEG + AT2M", 62.31, "#adb5bd"), ("CFGComposer", 27.18, "#e8590c")], 75, None),
          ("G-MSE in the gesture window (lower is better)", "Table II", [("best baseline\nDiffSHEG, fine-tuned", 0.0139, "#adb5bd"), ("CFGComposer", 0.0079, "#e8590c")], 0.0165, None),
          ("Beat alignment (closer to the real 0.1743 is better)", "Table I", [("SemTalk", 0.1808, "#adb5bd"), ("CFGComposer", 0.1826, "#e8590c")], 0.215, 0.1743),
          ("Human net preference, semantic accuracy (-1 to +1)", "Table I, 17 raters, 50 clips", [("best baseline\nDiffSHEG", -0.132, "#adb5bd"), ("CFGComposer", 0.570, "#e8590c")], None, None)]
pos = [(0.04, 0.55), (0.37, 0.55), (0.70, 0.55), (0.04, 0.10), (0.37, 0.10)]
for (title, src, bars, ymax, ref), (x, y) in zip(panels, pos):
    ax = fig.add_axes([x, y, 0.25, 0.28]); vals = [b[1] for b in bars]
    ax.bar([0, 1], vals, 0.55, color=[b[2] for b in bars]); ax.set_xticks([0, 1]); ax.set_xticklabels([b[0] for b in bars], fontsize=8.6); ax.spines[["top", "right"]].set_visible(False); ax.tick_params(labelsize=8.4)
    if ymax: ax.set_ylim(0, ymax)
    else: ax.set_ylim(-0.4, 0.8); ax.axhline(0, color=INK, lw=0.8)
    if ref: ax.axhline(ref, color="#2b8a3e", lw=1.6, ls="--"); ax.text(1.45, ref, "real\n0.1743", fontsize=8.4, color="#2b8a3e", va="center")
    for i, v in enumerate(vals): ax.text(i, v + (0.02 * (ymax or 1) if v >= 0 else -0.06), f"{v:g}", ha="center", fontsize=9.4, weight="bold")
    ax.set_title(title + "\n(" + src + ")", fontsize=9.6, color=INK, loc="left")
fig.patches.append(matplotlib.patches.FancyBboxPatch((0.70, 0.10), 0.285, 0.34, boxstyle="round,pad=0.003", transform=fig.transFigure, fc="white", ec=INK, lw=1.6))
fig.text(0.712, 0.425, "How to read it", fontsize=12, weight="bold", color="#1c5fd6", ha="left", va="center")
notes = "Ahead on four of five measures. On beat\nalignment the baseline is slightly closer\nto the real value (0.1808 against 0.1826).\n\nWhat to keep in mind:\n- one run, no seeds\n- lambda was chosen on the same metrics\n- most of the gain is already at lambda 1,\n  the joint model alone: SRGR about 0.987\n  against 0.9916 (read from a plot)\n- the baseline product uses guidance weights\n  that differ from the plain product\n\nQualitative pictures: not available; the\npaper's figures are not on disk. One robot\nfigure shows a 'counting two' gesture."
fig.text(0.712, 0.25, notes, fontsize=9.0, color=INK, ha="left", va="center", linespacing=1.35)
fig.savefig(f"{out}/cfgcomposer-results.png", dpi=100, bbox_inches="tight", facecolor="#fbfaf6"); plt.close(fig)
