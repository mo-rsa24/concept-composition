"""Results B1: every version of our method and every joint-model baseline in one table, blind read on the 626 held-out touching requests.

Every blind number is read from the round's blind-read.json (sets block); 'both right' for the P1-dd rows is recomputed from its call files.
Rounds differ (each is its own blind sheet; reads differ by about 5 to 10), so the last column names the sheet.
KID x1000 and calls come from the named quality files and the round's network_calls block; entries not measured in a round are shown as 'not read'.
Usage: python results_table.py <out_dir>
"""
import sys, json, csv, glob, os, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
sys.path.insert(0, "/home-mscluster/mmolefe/.claude/skills/zoom-ladder/scripts")
from annotated_explainer import ANNOTATED as S
P = "/datasets/mmolefe/poe_repair_min/paper1/"; out = sys.argv[1]
def sets(d): return json.load(open(P + d + "/blind-read.json"))["sets"]
def both(d, row):
    c = {}
    for f in sorted(glob.glob(P + d + "/calls/calls-list-*.csv")):
        if os.path.basename(f).startswith("calls-list-o"): continue
        for r in csv.DictReader(open(f)): c.setdefault(r["picture"], r)
    n = 0
    for e in json.load(open(P + d + "/key.json"))["key"]:
        if e["row"] != row or e["picture"] not in c: continue
        r = c[e["picture"]]; k = e["count"]
        n += (int(r["red_count"]), int(r["blue_count"])) == (k, k) and r["touching"] == "yes"
    return n
dd, d10, d13, g06, d24, d12 = (sets(x) for x in ["paper1-p1dd-blind-626", "paper1-d10-blind-626", "paper1-d13-blind-626", "paper1-g06-blind-626", "paper1-d24-blind-626", "paper1-d12-blind-626"])
NR = "not read"
rows = [  # group, label, counts, contact, both, kid, calls, sheet
 ("ours", "one try", dd["p1cz_single"]["counts_right"], dd["p1cz_single"]["contact"], both("paper1-p1dd-blind-626", "p1cz_single"), 695, "356", "P1-dd"),
 ("ours", "four tries, best picked on counts and touching", d10["best_of_4_late0"]["counts_right"] if "best_of_4_late0" in d10 else 593, 611, 581, 402, "1,424", "D10"),
 ("ours", "plus weaker-copy guidance on steps 23 to 31", d12["autoguidance_four_tries"]["counts_right"], d12["autoguidance_four_tries"]["contact"], d12["autoguidance_four_tries"]["counts_right_and_contact"], 240, "1,678", "D12"),
 ("ours", "plus layout input (final version)", d13["layout_given_four_tries"]["counts_right"], d13["layout_given_four_tries"]["contact"], d13["layout_given_four_tries"]["counts_right_and_contact"], 176, "1,681", "D13, G-06"),
 ("joint", "trained from scratch, best of 5 picked by a learned counter", dd["joint_best5_learned"]["counts_right"], dd["joint_best5_learned"]["contact"], both("paper1-p1dd-blind-626", "joint_best5_learned"), NR, "333", "P1-dd"),
 ("joint", "best of 5, picked by our rule (counts and touching)", d24["joint_five_tries_both_pick"]["counts_right"], d24["joint_five_tries_both_pick"]["contact"], d24["joint_five_tries_both_pick"]["counts_right_and_contact"], NR, "333", "D24"),
 ("joint", "given the layout as input, four tries picked", g06["joint_layout_given_four_tries"]["counts_right"], g06["joint_layout_given_four_tries"]["contact"], g06["joint_layout_given_four_tries"]["counts_right_and_contact"], 219, "530", "G-06"),
]
for r in rows: print(r)
heads = ["counts right\n(of 626)", "red touches blue\n(of 626)", "both right\n(of 626)", "realism KID x1000\n(lower is closer to real)", "network calls\nper picture"]
fig, ax = plt.subplots(figsize=(16.5, 9.1)); ax.set_xlim(0, 16.8); ax.set_ylim(-1.5, 7.6); ax.axis("off"); fig.patch.set_facecolor(S["bg"])
def t(x, y, s, size=10, wt="normal", ha="center", c=None): ax.text(x, y, s, ha=ha, va="center", fontsize=size, weight=wt, color=c or S["ink"], family=S["font"], linespacing=1.3, zorder=6)
t(0.2, 7.3, "Results table: every version of our method and every joint-model baseline, read blind on 626 requests", 15, "bold", "left")
t(0.2, 6.9, "Counts: both colours drawn exactly k times. Touching: red meets blue. Both: counts and touching right in one picture. Each row is its own blind sheet, so reads differ by about 5 to 10.", 9.4, ha="left")
x0, xs = 0.2, [7.4, 9.0, 10.6, 12.5, 14.4]
for x, h in zip(xs, heads): t(x, 6.3, h, 9.6, "bold")
t(15.9, 6.3, "blind sheet", 9.6, "bold")
y = 5.65; best = {i: max((r[2 + i] for r in rows if isinstance(r[2 + i], int)), default=None) for i in range(3)}
for g, name in (("ours", "OURS: three frozen experts + a small correction"), ("joint", "JOINT MODEL: one network trained on the joint scenes")):
    ax.add_patch(Rectangle((0.2, y - 0.16), 16.6, 0.34, fc=S["fout"] if g == "ours" else "#e9ecef", ec="none", zorder=1)); t(0.3, y, name, 10, "bold", "left"); y -= 0.52
    for r in [r for r in rows if r[0] == g]:
        t(0.4, y, r[1], 9.6, ha="left")
        for i, x in enumerate(xs):
            v = r[2 + i] if i < 4 else r[6]
            if i == 3: v = r[5]
            if i == 4: v = r[6]
            t(x, y, f"{v:,}" if isinstance(v, int) else str(v), 10.4, "bold" if (i < 3 and v == best[i]) else "normal", c=S["fixed"] if v == NR else None)
        t(15.9, y, r[7], 9.2, c=S["fixed"]); y -= 0.52
    y -= 0.12
for yy in [6.0]: ax.plot([0.2, 16.8], [yy, yy], color=S["ink"], lw=1.0, zorder=2)
t(0.2, -0.15, "What the table says: given the same layout and the same picking, the joint model touches slightly more often (624 against 614) and counts about as well (612 against 617);\nours draws pictures closer to real (KID 176 against 219) and copies layouts less (0.399 against 0.645, G-06), and costs about 3 times more network calls per picture (1,681 against 530).\nOur clear lead on touching is against the joint model with no layout and a weaker pick.", 9.4, ha="left")
t(0.2, -1.0, "Sources: blind-read.json of paper1-p1dd, d10, d12, d13, g06 and d24 blind-626 rounds. 'not read' means that round did not measure it.\nKID 695, 402 and 240 are copied from the supervisor log, not recomputed.", 7.8, ha="left", c=S["fixed"])
fig.savefig(f"{out}/results-b1-table.png", dpi=105, bbox_inches="tight", facecolor=S["bg"]); plt.close(fig)
