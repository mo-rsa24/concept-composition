"""Results B6: where our final version still fails, as real pictures (first three of each failure type in seed order, not chosen by how they look), and the measured limits with their numbers.

Pictures and blind calls: paper1-g06-blind-626, row correction_layout_given_four_tries (our final recipe given the layout, four tries, one blind sheet). Failure types from the reviewers' red and blue counts:
too many = more objects than asked, too few = fewer than asked, wrong split = right total but a colour has the wrong count, not touching = counts right but red does not touch blue.
Limit rows quote supervisor.md entries named in the figure (D30, D44 read 7 December 2026). Usage: python results_limits.py <out_dir>
"""
import sys, json, csv, glob, os, textwrap, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image
sys.path.insert(0, "/home-mscluster/mmolefe/.claude/skills/zoom-ladder/scripts")
from annotated_explainer import ANNOTATED as S
P = "/datasets/mmolefe/poe_repair_min/paper1/"; out = sys.argv[1]; D = "paper1-g06-blind-626"; ROW = "correction_layout_given_four_tries"
c = {}
for f in sorted(glob.glob(P + D + "/calls/calls-list-*.csv")):
    if os.path.basename(f).startswith("calls-list-o"): continue
    for r in csv.DictReader(open(f)): c.setdefault(r["picture"], r)
cases = []
for e in json.load(open(P + D + "/key.json"))["key"]:
    if e["row"] != ROW or e["picture"] not in c: continue
    r = c[e["picture"]]; k = e["count"]; red, blue = int(r["red_count"]), int(r["blue_count"]); tot = red + blue
    kind = None
    if (red, blue) != (k, k): kind = "too many" if tot > 2 * k else ("too few" if tot < 2 * k else "wrong split")
    elif r["touching"] != "yes": kind = "not touching"
    cases.append(dict(k=k, seed=e["seed"], path=e["path"], red=red, blue=blue, kind=kind, touching=r["touching"] == "yes"))
cases.sort(key=lambda x: (x["k"], x["seed"]))
from collections import Counter
cnt = Counter(x["kind"] for x in cases); print(cnt)
cols = [("too many", "more objects than asked"), ("too few", "fewer objects than asked"), ("not touching", "counts right, red does not touch blue")]
fig, ax = plt.subplots(figsize=(17, 11.2)); ax.set_xlim(0, 17); ax.set_ylim(0, 11.2); ax.axis("off"); fig.patch.set_facecolor(S["bg"])
WR = lambda s, n: "\n".join(textwrap.wrap(s, n))
def t(x, y, s, size=10, wt="normal", ha="center", col=None, va="center"): ax.text(x, y, s, ha=ha, va=va, fontsize=size, weight=wt, color=col or S["ink"], family=S["font"], linespacing=1.3, zorder=6)
t(0.2, 10.85, "Where our final version still fails", 16, "bold", "left")
t(0.2, 10.3, f"Our final recipe given the layout, four tries, blind reviewers on 626 requests (counts right {626 - cnt['too many'] - cnt['too few'] - cnt['wrong split']}, touching right {626 - sum(1 for x in cases if not x['touching'])}). Failures: the first three of each type in seed order.", 9.6, ha="left")
t(0.2, 9.85, f"Failures among the 626: too many {cnt['too many']}, too few {cnt['too few']}, wrong split {cnt['wrong split']}, counts right but not touching {cnt['not touching']}.", 9.6, "bold", "left")
w = 1.55; x0 = 0.4
for ci, (kind, desc) in enumerate(cols):
    xs = x0 + ci * 5.5
    t(xs + 2.4, 9.35, f"{kind}: {desc}\n({cnt[kind]} of 626)", 10, "bold", col="#c92a2a")
    ex = [x for x in cases if x["kind"] == kind][:3]
    for i, x in enumerate(ex):
        px = xs + i * (w + 0.2); im = np.asarray(Image.open(x["path"]).convert("RGB"))
        ax.imshow(im, extent=(px, px + w, 7.45, 7.45 + w), zorder=3, interpolation="nearest")
        ax.add_patch(Rectangle((px, 7.45), w, w, fill=False, ec="#c92a2a", lw=1.4, zorder=4))
        t(px + w / 2, 7.25, f"asked {x['k']} red + {x['k']} blue\nseed {x['seed']}", 8.2)
        t(px + w / 2, 6.8, f"call: {x['red']} red, {x['blue']} blue\n" + ("touching" if x["touching"] else "not touching"), 8.2, "bold", col="#c92a2a")
# limits table
t(0.2, 5.95, "Measured limits beyond single pictures", 11, "bold", "left")
lim = [("Full data: the joint model ties us, and touches slightly more often", "given the same layout: joint 612 counts and 624 touching against our 617 and 614 of 626 requests", "G-06, blind"),
       ("Cost: about three times the network calls per picture", "1,681 against 530 for the joint model (333 for the joint model trained from scratch, best of 5)", "G-06, D24"),
       ("Few scenes: ahead in 2 of 4 cells, not yet in best against best", "+19 and +18 counts (p 0.006, 0.011); best recipe against best: +6 at 800 scenes (p 0.21), +14 at 1,300 (p 0.035)", "D30; D30c Friday"),
       ("Coloured MNIST: we lose on unseen digit-colour pairs", "both right 0.596 against 0.987 for the joint model (plain sum 0.380); the misses are the digit, colour is right 0.999", "D44, 7 December"),
       ("Differences smaller than the noise cannot be claimed", "three training seeds of one recipe: counts 609 to 614, touching 612 to 619; blind reviewers differ by about 5", "D26, 7 December"),
       ("Looks: the joint model's pictures are closer to real", "KID (lower is closer) 182 to 429 for the joint model against 447 to 599 for ours in every D30 cell; moved to Paper 2's appearance dial", "D30; owner 8 Dec"),
       ("Unequal counts (for example 1 red and 3 blue) are not measured for the final version", "an earlier method got 385 of 1,536 mixed-count requests right", "P1-q, 29 November"),
       ("Not yet read: objects held out of all joint data, CelebA, X-ray, a second seed, a corrector on Coloured MNIST", "marked pending; nothing from them is claimed", "D31, D46, D30c, D48")]
y = 5.5
for i, (a, b, src) in enumerate(lim):
    ax.add_patch(Rectangle((0.2, y - 0.3), 16.6, 0.6, fc="#fff5f5" if i % 2 == 0 else S["bg"], ec="none", zorder=1))
    t(0.35, y, WR(a, 60), 9.2, "bold", "left"); t(7.5, y, WR(b, 78), 9, "normal", "left"); t(15.6, y, src, 8.6, col=S["fixed"], ha="left"); y -= 0.62
t(0.2, 0.35, "Sources: pictures from paper1-g06-blind-626 (row correction_layout_given_four_tries); limit rows from supervisor.md (G-06, D24, D26, D30, D44, P1-q).", 8, ha="left", col=S["fixed"])
fig.savefig(f"{out}/results-b6-where-we-still-fail.png", dpi=105, bbox_inches="tight", facecolor=S["bg"]); plt.close(fig)
