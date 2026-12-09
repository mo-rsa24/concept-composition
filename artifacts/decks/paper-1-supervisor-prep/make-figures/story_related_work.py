"""Story picture: the closest papers against ours, three questions. Every cell is from field-table.md and likely-questions.md (DCFM arXiv 2606.10153 read pages 2 to 9; CoInD arXiv 2503.01145).
CFGComposer has no source on disk and is left out (open-questions.md). Usage: python story_related_work.py <out_dir>
"""
import sys, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
sys.path.insert(0, "/home-mscluster/mmolefe/.claude/skills/zoom-ladder/scripts")
from annotated_explainer import ANNOTATED as S
out = sys.argv[1]; OURS = "#2b8a3e"; GREY = "#868e96"
fig, ax = plt.subplots(figsize=(15, 7.4)); ax.set_xlim(0, 15); ax.set_ylim(0, 7.4); ax.axis("off"); fig.patch.set_facecolor(S["bg"])
def t(x, y, s, size=12, wt="normal", ha="center", col=None): ax.text(x, y, s, ha=ha, va="center", fontsize=size, weight=wt, color=col or S["ink"], family=S["font"], linespacing=1.35, zorder=6)
def box(x, y, w, h, fc, ec): ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc=fc, ec=ec, lw=1.8, zorder=3))
t(0.2, 7.0, "How our method differs from the closest papers", 19, "bold", "left")
cols = [("DCFM", "", GREY, "#f1f3f5"), ("CoInD", "", GREY, "#f1f3f5"), ("Ours", "", OURS, "#e7f5ea")]
rows = ["What is combined", "The experts", "The interaction"]
cells = [["attributes of\none object", "attributes of\none face", "separate objects\nthat touch"],
         ["each retrains against\nfrozen peers, or one\nstudent copies them", "one model\ntrained jointly", "experts stay frozen"],
         ["interaction removed", "independence pushed\ntoward zero", "interaction learned from\na few joint scenes"]]
x0 = [3.6, 7.2, 10.8]
for (n, s, ec, fc), x in zip(cols, x0):
    t(x + 1.6, 6.3, n, 15, "bold", col=ec); t(x + 1.6, 5.85, s, 9.5, col=S["fixed"])
for r, lab in enumerate(rows):
    y = 4.05 - r * 1.6; t(0.3, y + 0.6, lab, 12, "bold", "left")
    for c, x in enumerate(x0): box(x, y, 3.2, 1.2, cols[c][3], cols[c][2]); t(x + 1.6, y + 0.6, cells[r][c], 11.5)
ax.add_patch(FancyBboxPatch((10.7, 0.75), 3.4, 4.85, boxstyle="round,pad=0.02,rounding_size=0.12", fc="none", ec=OURS, lw=3.2, zorder=2))
fig.savefig(f"{out}/story-related-work.png", dpi=100, bbox_inches="tight", facecolor=S["bg"]); plt.close(fig)
