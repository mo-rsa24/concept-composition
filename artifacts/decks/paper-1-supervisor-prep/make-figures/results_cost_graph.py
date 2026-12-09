"""Results B3: counts right and touching right (of 626, blind) against network calls per picture, one point per measured version.

Measured points only; no curve is fitted. Ours are joined in the order the parts were added. Values are the same as results_table.py (blind-read.json of each round;
the one-try, four-try and guidance points copied from supervisor.md). Calls: one forward pass of a network per call, summed over all steps, tries, guides and experts for one picture.
Usage: python results_cost_graph.py <out_dir>
"""
import sys, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, "/home-mscluster/mmolefe/.claude/skills/zoom-ladder/scripts")
from annotated_explainer import ANNOTATED as S
out = sys.argv[1]
ours = [("one try", 356, 520, 548), ("four tries picked", 1424, 593, 611), ("+ weaker-copy guidance", 1678, 601, 620), ("+ layout input\n(final)", 1681, 617, 615)]
joint = [("best of 5,\nlearned counter", 333, 606, 506), ("best of 5,\nour pick rule", 333, 603, 607), ("given the layout,\n4 tries", 530, 612, 624)]
fig, axs = plt.subplots(1, 2, figsize=(16, 7.4), sharex=True); fig.patch.set_facecolor(S["bg"])
for ax, (idx, title, lo, hi) in zip(axs, [(2, "Counts right: both colours drawn exactly k times", 500, 635), (3, "Touching right: red meets blue", 490, 635)]):
    ax.set_facecolor(S["bg"]); ax.set_xscale("log"); ax.set_xlim(250, 3000); ax.set_ylim(lo, hi)
    ax.plot([p[1] for p in ours], [p[idx] for p in ours], color=S["cout"], lw=1.2, ls=":", zorder=2)
    ax.scatter([p[1] for p in ours], [p[idx] for p in ours], s=110, color=S["cout"], zorder=3, label="ours (three frozen experts + correction)")
    ax.scatter([p[1] for p in joint], [p[idx] for p in joint], s=110, color=S["fixed"], marker="s", zorder=3, label="joint model (trained on joint scenes)")
    for grp, c, dy in ((ours, S["cout"], 1), (joint, S["fixed"], -1)):
        for name, x, y1, y2 in grp:
            y = (y1, y2)[idx - 2]
            OFF = {2: {"one try": (8, -26), "four tries picked": (-30, -36), "+ weaker-copy guidance": (12, -14), "+ layout input\n(final)": (12, 4),
                       "best of 5,\nlearned counter": (14, 4), "best of 5,\nour pick rule": (14, -22), "given the layout,\n4 tries": (12, 6)},
                   3: {"one try": (8, -26), "four tries picked": (-30, -36), "+ weaker-copy guidance": (12, 8), "+ layout input\n(final)": (12, -22),
                       "best of 5,\nlearned counter": (14, -4), "best of 5,\nour pick rule": (14, -4), "given the layout,\n4 tries": (12, 4)}}
            off = OFF[idx][name]
            ax.annotate(f"{name}\n{y}", (x, y), textcoords="offset points", xytext=off, fontsize=8.8, color=S["ink"], family=S["font"])
    ax.set_title(title, fontsize=11.5, weight="bold", family=S["font"], color=S["ink"], loc="left")
    ax.set_xlabel("network calls per picture (log scale; one forward pass of one network per call)", fontsize=9.6, family=S["font"])
    ax.set_ylabel("requests right, of 626 (blind reviewers)", fontsize=9.6, family=S["font"]); ax.grid(alpha=0.25)
    ax.set_xticks([300, 500, 1000, 2000]); ax.set_xticklabels(['300', '500', '1,000', '2,000']); ax.xaxis.set_minor_formatter(plt.NullFormatter())
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
axs[0].legend(loc="lower right", fontsize=9, frameon=False)
fig.suptitle("What each method costs and what it gets right", fontsize=15, weight="bold", x=0.01, ha="left", family=S["font"])
fig.text(0.01, 0.905, "Each point is one measured version on the same 626 requests. The joint model needs about a third to a fifth of our calls (530 or 333 against 1,681).\nThe dotted line joins ours in build order; it is not a fit.",
         fontsize=9.6, family=S["font"], color=S["ink"])
fig.text(0.01, 0.015, "Sources: blind-read.json of paper1-p1dd, d13, g06 and d24 blind-626 rounds; one-try, four-try and guidance points from supervisor.md. Reads differ by about 5 to 10.",
         fontsize=8, color=S["fixed"], family=S["font"])
fig.tight_layout(rect=(0, 0.04, 1, 0.9)); fig.savefig(f"{out}/results-b3-counts-against-calls.png", dpi=105, facecolor=S["bg"]); plt.close(fig)
