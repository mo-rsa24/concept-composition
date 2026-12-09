import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
fig, ax = plt.subplots(figsize=(15, 7.6)); ax.set_xlim(0, 15); ax.set_ylim(0, 7.6); ax.axis("off")
def box(x, y, w, h, t, fc="#ffffff", bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.08", fc=fc, ec="#222222", lw=2))
    ax.text(x + w/2, y + h/2, t, ha="center", va="center", family="monospace", fontsize=10.5, weight="bold" if bold else "normal")
def arr(x1, y1, x2, y2):
    ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="-|>", color="#222222", lw=1.6))
ax.text(0.2, 7.25, "Paper 1: where the data comes from, what each model is trained on, and what it is judged on", family="monospace", fontsize=12.5, weight="bold")
box(0.2, 3.0, 2.3, 1.5, "CLEVR renderer\nBlender 2.78c\n64 x 64 px\nrendered by us")
rows = [(5.6, "15,000 red-only\n(5,000 per count)"), (4.35, "15,000 blue-only"), (3.1, "5,000 empty floors"), (1.1, "7,274 joint scenes\nk red + k blue, touching")]
for y, t in rows:
    box(3.3, y, 2.9, 1.0, t); arr(2.5, 3.75, 3.3, y + 0.5)
box(7.0, 4.35, 3.0, 2.25, "3 frozen experts\nred, blue, empty\nEDM2-xs, 124 M weights\neach, 2 M images seen", fc="#eeeeee")
for y, _ in rows[:3]: arr(6.2, y + 0.5, 7.0, 5.45)
box(7.0, 1.75, 3.0, 0.9, "6,546 for training", bold=True); box(7.0, 0.35, 3.0, 0.9, "728 held out:\nrealism and copying check")
arr(6.2, 1.6, 7.0, 2.2); arr(6.2, 1.6, 7.0, 0.8)
box(10.8, 3.55, 2.0, 1.4, "correction\n(trained)\n~9.9 M weights", fc="#eaf1ff")
box(10.8, 1.5, 2.0, 1.4, "joint model\n(the rival)\nEDM2-xs, from\nscratch", fc="#fff1e6")
arr(10.0, 5.45, 10.8, 4.5); arr(10.0, 2.2, 10.8, 3.9); arr(10.0, 2.2, 10.8, 2.2)
box(13.3, 1.2, 1.55, 4.4, "judged on\nrequests,\nnot images:\n\n384 tuning\n\n626 test\n\n647 sealed\n\n256 final\nread", fc="#f6f6f6")
arr(12.8, 4.25, 13.3, 4.0); arr(12.8, 2.2, 13.3, 2.6)
ax.text(0.2, 0.05, "Data-size runs (D14, D30) train on 500 or 1,000 of the 6,546, plus 300 validation scenes counted as joint data: 800 and 1,300 in all.", family="monospace", fontsize=9.5, style="italic")
fig.savefig("/tmp/claude-328600100/s/469534930325/scratchpad/p1-data-split.png", dpi=130, bbox_inches="tight")
