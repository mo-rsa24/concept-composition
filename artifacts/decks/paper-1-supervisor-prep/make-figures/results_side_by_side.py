"""Results B2: the same scenes drawn by the joint model (best of 5, picked by a learned counter) and by our final version (four tries picked, layout input).

Scenes: the first N seeds, in seed order, of each count k (1, 2, 3) of the 626 held-out touching cases. No selection by outcome.
Marks under each picture are the blind reviewers' calls: counts right = (red, blue) == (k, k); contact = touching yes.
Both methods: paper1-g06-blind-626, rows joint_layout_given_four_tries (joint model given the layout, four tries) and correction_layout_given_four_tries (ours given the layout, four tries), one blind sheet.
Totals printed on the figure are recomputed here from the call files. Usage: python results_side_by_side.py <out_dir> [N per count]
"""
import sys, json, csv, glob, os, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image
sys.path.insert(0, "/home-mscluster/mmolefe/.claude/skills/zoom-ladder/scripts")
from annotated_explainer import ANNOTATED as S
P = "/datasets/mmolefe/poe_repair_min/paper1/"; out = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 2
def calls(d):
    r = {}
    for f in sorted(glob.glob(P + d + "/calls/calls-list-*.csv")):
        if os.path.basename(f).startswith("calls-list-o"): continue
        for row in csv.DictReader(open(f)): r.setdefault(row["picture"], row)
    return r
def rows(d, name):
    c = calls(d); res = {}
    for e in json.load(open(P + d + "/key.json"))["key"]:
        if e["row"] != name or e["picture"] not in c: continue
        r = c[e["picture"]]; k = e["count"]
        res[(k, e["seed"])] = dict(path=e["path"], counts=(int(r["red_count"]), int(r["blue_count"])) == (k, k), contact=r["touching"] == "yes", red=int(r["red_count"]), blue=int(r["blue_count"]))
    return res
J = rows("paper1-g06-blind-626", "joint_layout_given_four_tries"); O = rows("paper1-g06-blind-626", "correction_layout_given_four_tries")
tot = lambda R, f: sum(v[f] for v in R.values())
print(len(J), len(O), "joint counts", tot(J, "counts"), "contact", tot(J, "contact"), "ours counts", tot(O, "counts"), "contact", tot(O, "contact"))
ok = lambda v: v["counts"] and v["contact"]
common = sorted(set(J) & set(O))
first = [(k, sd) for k in (1, 2, 3) for sd in [x for (kk, x) in common if kk == k][:2]]
def firstper(cond): return [(k, [sd for (kk, sd) in common if kk == k and cond(J[(kk, sd)], O[(kk, sd)])][:1]) for k in (1, 2, 3)]
jw = [(k, l[0]) for k, l in firstper(lambda j, o: ok(o) and not ok(j)) if l]
ow = [(k, l[0]) for k, l in firstper(lambda j, o: ok(j) and not ok(o)) if l]
nj = sum(1 for c in common if ok(O[c]) and not ok(J[c])); no = sum(1 for c in common if ok(J[c]) and not ok(O[c])); both = sum(1 for c in common if ok(J[c]) and ok(O[c]))
print("both ok", both, "ours only", nj, "joint only", no)
blocks = [("A. The first requests in seed order, chosen before any result was looked at (2 per count)", first),
          (f"B. Requests where the joint model's picture is wrong and ours is right (first one per count; {nj} of 626 requests are like this)", jw),
          (f"C. Requests where our picture is wrong and the joint model's is right (first one per count; {no} of 626 requests are like this)", ow)]
w, gap = 1.75, 0.35; W = 17.0; BH = 2 * (w + 0.75) + 0.7; H = 2.4 + len(blocks) * BH + 0.4
fig = plt.figure(figsize=(W, H)); fig.patch.set_facecolor(S["bg"]); ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off"); ax.set_xlim(0, W); ax.set_ylim(0, H)
def t(x, y, s, size=10, wt="normal", ha="center", c=None): ax.text(x, y, s, ha=ha, va="center", fontsize=size, weight=wt, color=c or S["ink"], family=S["font"], linespacing=1.3, zorder=6)
t(0.2, H - 0.3, "The same request, drawn by the joint model and by our method", 16, "bold", "left")
t(0.2, H - 0.75, "Asked: k red and k blue objects that touch (k = 1, 2, 3). One column is one request: same seed, each method draws its own picture. Marks are blind reviewers' calls.", 9.6, ha="left")
t(0.2, H - 1.12, f"All 626 requests, blind.  Joint model: counts right {tot(J,'counts')}, touching {tot(J,'contact')}.   Ours: counts right {tot(O,'counts')}, touching {tot(O,'contact')}.   Both fully right: {both}.   (one blind sheet for both methods)", 9.6, "bold", "left")
t(0.2, H - 1.5, "Both get the same layout and four tries, picked by the same rule.   Joint model: one network, 530 calls per picture.   Ours: three frozen experts plus a correction, 1,681 calls.", 9.2, ha="left", c=S["fixed"])
for b, (title, cases) in enumerate(blocks):
    top = H - 1.95 - b * BH
    t(0.2, top, title, 11, "bold", "left")
    for r, (name, R, colr) in enumerate([("joint model", J, S["fixed"]), ("ours", O, S["cout"])]):
        y = top - 0.45 - w - r * (w + 0.75)
        t(0.2, y + w / 2, name, 10.5, "bold", "left", colr)
        for i, (k, sd) in enumerate(cases):
            x = 1.6 + i * (w + gap + 0.15) * (1 if len(cases) > 3 else 1.75)
            v = R[(k, sd)]; im = np.asarray(Image.open(v["path"]).convert("RGB"))
            ax.imshow(im, extent=(x, x + w, y, y + w), zorder=3, interpolation="nearest")
            ax.add_patch(Rectangle((x, y), w, w, fill=False, ec=colr if r else S["edge"], lw=1.6, zorder=4))
            if r == 0: t(x + w / 2, y + w + 0.17, f"{k} red + {k} blue, seed {sd}", 8.6)
            c1 = "#2b8a3e" if v["counts"] else "#c92a2a"; c2 = "#2b8a3e" if v["contact"] else "#c92a2a"
            t(x + w / 2, y - 0.2, ("✓ " if v["counts"] else "✗ ") + f"{v['red']} red, {v['blue']} blue", 8.8, "bold", c=c1)
            t(x + w / 2, y - 0.46, "✓ touching" if v["contact"] else "✗ not touching", 8.8, "bold", c=c2)
t(0.2, 0.2, "Sources: paper1-g06-blind-626 (rows joint_layout_given_four_tries, correction_layout_given_four_tries).", 8, ha="left", c=S["fixed"])
fig.savefig(f"{out}/results-b2-side-by-side.png", dpi=100, facecolor=S["bg"]); plt.close(fig)
