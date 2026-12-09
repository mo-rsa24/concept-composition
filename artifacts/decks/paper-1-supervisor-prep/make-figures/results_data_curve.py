"""Results B5: how the joint model and our correction do when trained on few joint scenes (100 and 500 of the 6,546), measured points only.

Reads /datasets/mmolefe/poe_repair_min/paper1/paper1-d5b-snapshots/table.md (D5b). M = both counts right (learned counter) and red meets blue (pixel rule), fraction of the 626 test requests,
single try, no repair, no layout on either side. Copying = share of 384 generated pictures nearer one of the model's own training scenes than every held-out scene is.
Left panel: M against how long each joint model trained (thousand images seen, six snapshots), the corrections as horizontal lines (one checkpoint each, plus the final one).
Right panel: copying against the same axis. Usage: python results_data_curve.py <out_dir>
"""
import sys, re, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, "/home-mscluster/mmolefe/.claude/skills/zoom-ladder/scripts")
from annotated_explainer import ANNOTATED as S
out = sys.argv[1]
T = "/datasets/mmolefe/poe_repair_min/paper1/paper1-d5b-snapshots/table.md"
rows = {}
for line in open(T):
    if not line.startswith("| corr-") and not line.startswith("| joint-"): continue
    c = [x.strip() for x in line.strip().strip("|").split("|")]
    if len(c) < 11: continue
    m = re.match(r"([\d.]+) \[([\d.]+), ([\d.]+)\]", c[6]); cl = re.match(r"(\d+) of 384", c[10])
    if not m or not cl: continue
    rows[c[0]] = dict(k=int(c[1]) if c[1] else None, M=float(m.group(1)), lo=float(m.group(2)), hi=float(m.group(3)), copy=int(cl.group(1)) / 384)
for k, v in rows.items(): print(k, v)
snaps = [64, 128, 256, 512, 1024, 1984]
J = {n: [rows[f"joint-n{n}-k{k:04d}"] for k in snaps] for n in (100, 500)}
col = {100: "#1f6fb2", 500: "#c2410c"}
fig, axs = plt.subplots(1, 2, figsize=(16.5, 8.8), sharex=True); fig.patch.set_facecolor(S["bg"])
for ax in axs:
    ax.set_facecolor(S["bg"]); ax.set_xscale("log"); ax.set_xlim(52, 3600); ax.set_xticks(snaps); ax.set_xticklabels([f"{k:,}" for k in snaps]); ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_xlabel("how long the joint model trained (thousand training images seen)", fontsize=9.6, family=S["font"]); ax.grid(alpha=0.25)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
a = axs[0]
for n in (100, 500):
    y = [r["M"] for r in J[n]]; lo = [r["M"] - r["lo"] for r in J[n]]; hi = [r["hi"] - r["M"] for r in J[n]]
    a.errorbar(snaps, y, yerr=[lo, hi], fmt="s-", color=col[n], lw=1.8, ms=8, capsize=3, label=f"joint model, trained on {n} scenes")
    for x, v in zip(snaps, y): a.annotate(f"{v:.2f}", (x, v), textcoords="offset points", xytext=(0, 10 if n == 500 else -17), ha="center", fontsize=8.6, color=col[n])
for n, ls in ((100, "-"), (500, "-")):
    r, f = rows[f"corr-n{n}"], rows[f"corr-n{n}-final"]
    a.axhline(r["M"], color=col[n], lw=1.4, ls="--", alpha=0.9); a.text(3500, r["M"] + (0.015 if n == 100 else -0.04), f"our correction, {n} scenes: {r['M']:.2f}", ha="right", fontsize=9, color=col[n], family=S["font"])
    a.axhline(f["M"], color=col[n], lw=1.0, ls=":", alpha=0.9); a.text(3500, f["M"] + (-0.04 if n == 100 else 0.015), f"final checkpoint: {f['M']:.2f}", ha="right", fontsize=8.4, color=col[n], family=S["font"])
a.set_ylim(0, 1.05); a.set_ylabel("share of the 626 test requests with both counts right and red touching blue (M)", fontsize=9.4, family=S["font"])
a.set_title("A. The score of the joint model keeps rising with training", fontsize=11.5, weight="bold", loc="left", family=S["font"])
a.legend(loc="center left", fontsize=9, frameon=False, bbox_to_anchor=(0.0, 0.62))
b = axs[1]
for n in (100, 500):
    y = [r["copy"] for r in J[n]]
    b.plot(snaps, y, "s-", color=col[n], lw=1.8, ms=8)
    for x, v in zip(snaps, y): b.annotate(f"{round(v * 384)}", (x, v), textcoords="offset points", xytext=(0, 10 if n == 100 else -17), ha="center", fontsize=8.6, color=col[n])
for n in (100, 500):
    r, f = rows[f"corr-n{n}"], rows[f"corr-n{n}-final"]
    b.axhline(r["copy"], color=col[n], lw=1.4, ls="--"); b.axhline(f["copy"], color=col[n], lw=1.0, ls=":")
b.text(3500, 0.2, "our corrections: 0 of 384 pictures copy (dashed);\n24 of 384 for the 100-scene final checkpoint (dotted)", ha="right", fontsize=8.8, color=S["ink"], family=S["font"])
b.axhline(0.10, color="#2b8a3e", lw=1.2); b.text(60, 0.115, "copying limit set for the claim: 10 percent (38 of 384)", fontsize=8.8, color="#2b8a3e", family=S["font"])
b.set_ylim(0, 1.05); b.set_ylabel("share of 384 generated pictures nearer one of the model's own training scenes\nthan every held-out scene is (copying)", fontsize=9.4, family=S["font"])
b.set_title("B. It scores higher because it copies its training scenes", fontsize=11.5, weight="bold", loc="left", family=S["font"])
fig.suptitle("Few joint scenes: the joint model catches up only by copying", fontsize=15, weight="bold", x=0.01, ha="left", family=S["font"])
fig.text(0.01, 0.905, "Measured points only, single try, no repair, no layout on either side. Each point is one trained model scored on 626 test requests\n(copying on 384). Numbers on points: M in panel A, pictures of 384 that copy in panel B. Bars on M are 95 percent intervals.",
         fontsize=9.4, family=S["font"], color=S["ink"])
fig.text(0.01, 0.15, "Why this matters: a picture that copies a training scene scores as right, because every training scene has the right counts and touching.\nAt 64 thousand images (the point the registered rule kept) the joint models are barely trained, which is where the correction led\n(0.24 against 0.03 at 100 scenes).\n"
         "Not yet measured: our best version and the joint model given the layout, each trained on 500 and 1,000 scenes (D14 and D30), and any point between 500 and the full 6,546 scenes.", fontsize=9.0, family=S["font"], color=S["ink"], va="top")
fig.text(0.01, 0.006, "Source: paper1-d5b-snapshots/table.md under /datasets/mmolefe/poe_repair_min/paper1/ (D5b, read 7 December). The joint model trained on all 6,546 scenes reads M 0.46 in the D5 table\n(kept snapshot); the correction was not read at that size in this setting.",
         fontsize=8, color=S["fixed"], family=S["font"])
fig.tight_layout(rect=(0, 0.2, 1, 0.88)); fig.savefig(f"{out}/results-b5-few-scenes.png", dpi=105, facecolor=S["bg"]); plt.close(fig)
