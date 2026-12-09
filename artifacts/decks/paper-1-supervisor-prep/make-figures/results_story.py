"""Results B4: where we started, where it went wrong, where it went right. One request (2 red + 2 blue, seed 20000) drawn by each version in the order built,
with that version's blind counts right and touching on the 626 test requests, and the dead ends marked underneath.

Blind numbers are read from each round's blind-read.json (paper1-p1ad, p1af, p1cu, d10, d12, d13) and from the P1-dd round (p1cz single try).
Early rounds (p1ad, p1af) used an older contact rule, so only counts are shown for them. Calls per picture are quoted where a round recorded them.
Dead-end numbers are copied from supervisor.md (entries named on the figure). Usage: python results_story.py <out_dir>
"""
import sys, json, textwrap, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
from PIL import Image
sys.path.insert(0, "/home-mscluster/mmolefe/.claude/skills/zoom-ladder/scripts")
from annotated_explainer import ANNOTATED as S, card
P = "/datasets/mmolefe/poe_repair_min/paper1/"; out = sys.argv[1]
def sets(d): return json.load(open(P + d + "/blind-read.json"))["sets"]
d10, d12, d13, cu, dd = sets("paper1-d10-blind-626"), sets("paper1-d12-blind-626"), sets("paper1-d13-blind-626"), sets("paper1-p1cu-blind-626"), sets("paper1-p1dd-blind-626")
a = json.load(open(P + "paper1-p1ad-blind-626/blind-read.json"))["methodA"]["counts_right"]; af = json.load(open(P + "paper1-p1af-blind-626/blind-read.json"))["centre_repair_blind"]
st = [  # label, picture, counts, contact (None = older rule or not read), calls, colour tag
 ("plain sum of the three experts, no correction", "paper1-first-row-plainsum/count-2/020000.png", None, None, None, "start"),
 ("first correction, applied twice per step, one try", "paper1-methodA-joint4-w192-u48k-twice/rows/count-2/020000.png", a, None, None, "start"),
 ("plus centre head and layout repair, one try", "paper1-p1af-centre-repair-c2/rows/count-2/020000.png", af, None, None, "start"),
 ("new repair and removal rules, one try", "paper1-p1cu-626/rows/count-2/020000.png", cu["p1ct_single"]["counts_right"], cu["p1ct_single"]["contact"], None, "up"),
 ("second pass halved late, one try", "paper1-p1dc-626/rows/count-2/020000.png", dd["p1cz_single"]["counts_right"], dd["p1cz_single"]["contact"], "356", "up"),
 ("four tries, best picked on counts and touching", "paper1-d10-pick/both/best-of-4/count-2/020000.png", d10["late_weight_0_four_tries"]["counts_right"], d10["late_weight_0_four_tries"]["contact"], "1,424", "up"),
 ("plus guidance from weaker copies, steps 23 to 31", "paper1-d12-pick/both/best-of-4/count-2/020000.png", d12["autoguidance_four_tries"]["counts_right"], d12["autoguidance_four_tries"]["contact"], "1,678", "up"),
 ("plus layout input (final version)", "paper1-d13-pick/both/best-of-4/count-2/020000.png", d13["layout_given_four_tries"]["counts_right"], d13["layout_given_four_tries"]["contact"], "1,681", "up")]
for s in st: print(s[0], s[2], s[3], s[4])
fig, ax = plt.subplots(figsize=(18, 10.0)); ax.set_xlim(0, 18); ax.set_ylim(0, 10.0); ax.axis("off"); fig.patch.set_facecolor(S["bg"])
def t(x, y, s, size=10, wt="normal", ha="center", c=None, va="center"): ax.text(x, y, s, ha=ha, va=va, fontsize=size, weight=wt, color=c or S["ink"], family=S["font"], linespacing=1.3, zorder=6)
t(0.2, 9.85, "Where we started, what went wrong, and what went right", 16, "bold", "left")
t(0.2, 9.4, "One request (2 red + 2 blue touching, seed 20000) drawn by each version in build order. Under each picture: how many of 626 test requests it gets right, read blind.", 9.6, ha="left")
t(0.2, 9.05, "Counts right: both colours drawn exactly k times. Touching: red meets blue. Reads differ by about 5 to 10. Calls: network passes per picture.", 9.2, ha="left", c=S["fixed"])
w = 1.72; x0 = 0.55; dx = 2.16; ytop = 6.5
WR = lambda s, n: "\n".join(textwrap.wrap(s, n))
for i, (lab, pic, cr, ct, calls, tag) in enumerate(st):
    x = x0 + i * dx; im = np.asarray(Image.open(P + pic).convert("RGB"))
    ax.imshow(im, extent=(x, x + w, ytop - w, ytop), zorder=3, interpolation="nearest")
    ax.add_patch(Rectangle((x, ytop - w), w, w, fill=False, ec=S["cout"] if i == len(st) - 1 else S["edge"], lw=2.4 if i == len(st) - 1 else 1.4, zorder=4))
    t(x + w / 2, ytop + 0.55, WR(lab, 24), 8.6, "bold", va="center")
    t(x + w / 2, ytop - w - 0.3, "no reviewer count;\npurple where\nred meets blue" if cr is None else f"counts right {cr}", 9.2, "bold" if cr else "normal", c=S["fixed"] if cr is None else None)
    if cr is not None:
        t(x + w / 2, ytop - w - 0.62, f"touching {ct}" if ct else "touching: older rule", 9, c=None if ct else S["fixed"])
        if calls: t(x + w / 2, ytop - w - 0.88, f"{calls} calls", 8.4, c=S["fixed"])
    if i: ax.add_patch(FancyArrowPatch((x - dx + w + 0.03, ytop - w / 2), (x - 0.03, ytop - w / 2), arrowstyle="-|>", mutation_scale=12, lw=1.6, color=S["fixed"], zorder=5))
for a0, a1, lab, c in [(0, 2, "STARTED: the sum blurs red into purple where objects touch", S["cin"]), (3, 7, "WENT RIGHT: fewer wrong counts, colour back, touching kept", "#2b8a3e")]:
    xa, xb = x0 + a0 * dx, x0 + a1 * dx + w
    ax.plot([xa, xa, xb, xb], [8.15, 8.28, 8.28, 8.15], color=c, lw=1.6, zorder=2); t((xa + xb) / 2, 8.5, lab, 9.2, "bold", c=c)
# went wrong cards
ax.text(0.2, 3.55, "WENT WRONG: five things that did not work, each with its number, and what we did next", ha="left", va="center", fontsize=10.4, weight="bold", color="#c92a2a", family=S["font"], zorder=8, bbox=dict(fc=S["bg"], ec="none", pad=3))
wrong = [(1.5, "Applying the correction twice per step raised touching (539 to 572 of 626) but made colour bright and matte and added ghosts (4 December).", "second pass halved late", 4),
         (4.3, "Guidance from weaker copies on every step cut KID from 647 to 284 but counts fell from 323 to 292 of 384 (P1-di).", "only steps 23 to 31: counts kept, KID 298 (P1-dk)", 6),
         (7.1, "Adversarial fine-tune of the correction: its discriminator never learned (accuracy at most 0.504) and nothing improved (P1-ci).", "closed; colour fixed by the pass schedule", 4),
         (9.9, "Dropping three of four tries at step 14 halves the calls but loses 54 counts and 122 touching, blind (D34).", "kept all four tries; calls stay our weakest number", 5),
         (12.7, "The layout input, not the correction, carried our touching lead: the joint model given the layout touches 624, ours 614 (G-06).", "reported as it is; the case rests on realism, copying and low data", 7)]
for xx, txt, fix, tgt in wrong:
    ax.add_patch(Rectangle((xx, 0.95), 2.6, 2.3, fc="#fff5f5", ec="#c92a2a", lw=1.2, zorder=2))
    ax.text(xx + 0.1, 3.15, WR(txt, 29), ha="left", va="top", fontsize=8.2, color=S["ink"], family=S["font"], linespacing=1.3, zorder=6)
    ax.text(xx + 0.1, 1.95, WR("then: " + fix, 29), ha="left", va="top", fontsize=8.2, weight="bold", color="#2b8a3e", family=S["font"], linespacing=1.3, zorder=6)
    ax.add_patch(FancyArrowPatch((xx + 1.3, 3.25), (x0 + tgt * dx + w / 2, ytop - w - 1.0), arrowstyle="-|>", mutation_scale=9, lw=0.9, color="#c92a2a", ls="--", zorder=1))
t(16.7, 2.1, "Where we are now:\ncounts right 617\nof 626, touching\n615, realism KID\n176 (from 695)", 9.2, "bold", c="#2b8a3e")
t(0.2, 0.6, "Not a controlled sweep: the order is build order, each on its own blind sheet. The picture is one request, not a sample.", 8.8, ha="left", c=S["fixed"])
t(0.2, 0.25, "Sources: blind-read.json of the paper1 p1ad, p1af, p1cu, d10, d12, d13, p1dd rounds; dead-end numbers from supervisor.md.", 8, ha="left", c=S["fixed"])
fig.savefig(f"{out}/results-b4-story.png", dpi=105, bbox_inches="tight", facecolor=S["bg"]); plt.close(fig)
