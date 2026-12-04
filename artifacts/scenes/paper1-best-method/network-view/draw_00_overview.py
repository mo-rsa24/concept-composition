"""Rung 0: the annotated overview of Paper 1's best method, one real case (seed 20025, 2 red, 2 blue) from noise to the
picked picture. Style: annotated explainer (zoom-ladder/scripts/annotated_explainer.py). Numbers from ../numbers.json."""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle
from PIL import Image
sys.path.insert(0, str(Path.home() / ".claude/skills/zoom-ladder/scripts"))
import annotated_explainer as ae
HERE = Path(__file__).resolve().parent
N = json.loads((HERE.parent / "numbers.json").read_text()); C = N["case"]; R = N["results_626"]; S = N["sampler"]
B = Path("/datasets/mmolefe/poe_repair_min/paper1/paper1-p1aj-n4-626/c2")
sys.path.insert(0, "/home-mscluster/mmolefe/Playground/PhD/concept-composition/2-classifier-guidance/scripts/paper1")
sys.path.insert(0, "/home-mscluster/mmolefe/Playground/PhD/projective-composition/reference/edm2")
import paper1_sample as ps
s = dict(ae.ANNOTATED); seed = C["seed"]
def load(p): return np.asarray(Image.open(p).convert("RGB")) / 255.0
views = {v: load(B / f"repairs/count-2/0{seed}-{v}.png") for v in ("before", "preview", "edited")}
tries = [load(B / f"tries/try-{j}/count-2/{seed + 1000000 * j:06d}.png") for j in range(4)]
eps = ps.starting_noise([seed])[0][0].permute(1, 2, 0).cpu().numpy() / S["sigma_max"]
noise = np.clip(eps * 0.22 + 0.5, 0, 1)

fig, ax = plt.subplots(figsize=(18, 11)); fig.patch.set_facecolor(s["bg"]); ax.set_facecolor(s["bg"])
ax.set_xlim(0, 18); ax.set_ylim(0, 11); ax.axis("off")
def img(a, x, y, w, ec, lw=1.8):
    ax.imshow(a, extent=(x, x + w, y, y + w), zorder=3, interpolation="nearest")
    ax.add_patch(Rectangle((x, y), w, w, fill=False, ec=ec, lw=lw, zorder=4))
def txt(x, y, t, size=10, color=None, weight="normal", ha="center", va="top"):
    ax.text(x, y, t, ha=ha, va=va, fontsize=size, color=color or s["ink"], weight=weight, family=s["font"], linespacing=1.3, zorder=5)

ax.text(0.3, 10.8, "Paper 1's best method, followed through one real case: 2 red and 2 blue objects, seed 20025", fontsize=16,
        weight="bold", color=s["ink"], family=s["font"], va="top")
ax.text(0.3, 10.35, "three frozen experts that never saw each other, one small trained correction, a repair halfway, four tries, and a counter that picks",
        fontsize=11, color=s["fixed"], family=s["font"], va="top")
W, Y = 1.9, 6.6                      # picture size and the row's bottom
# 1 input
ae.bracket(ax, 0.3, 2.4, 9.55, "input", s)
ae.card(ax, 0.3, 8.65, 2.1, 0.6, "asked: 2 red,\n2 blue", s, kind="in", size=10, weight="bold")
img(noise, 0.4, Y, W, s["cin"]); txt(1.35, Y - 0.12, f"starting noise\n64 x 64 x 3 at sigma {S['sigma_max']}")
# 2 steps 0 to 13
ae.bracket(ax, 2.9, 4.95, 9.55, f"steps 0 to {S['repair_step'] - 1}", s)
img(views["before"], 3.0, Y, W, s["chid"]); txt(3.95, Y - 0.12, f"the guess of the clean\npicture at step {S['repair_step']}:\nstill blurry")
# 3 repair
ae.bracket(ax, 5.45, 10.05, 9.55, f"layout repair at step {S['repair_step']}", s)
img(views["preview"], 5.55, Y, W, s["chid"])
txt(6.5, Y - 0.12, f"look ahead {S['preview_steps']} steps and\ncount blobs: {C['preview_counts'][0]} red, {C['preview_counts'][1]} blue\n(the tall red stack\nreads as one)")
img(views["edited"], 8.05, Y, W, s["accent"], lw=2.4)
a = C["action"]; cx, cy = 8.05 + a["to"][1] / 64 * W, Y + W - a["to"][0] / 64 * W
cx = min(cx, 8.05 + W - 0.36); ax.add_patch(Circle((cx, cy), 0.33, fill=False, ec=s["accent"], lw=2.2, ls="--", zorder=6))
txt(9.0, Y - 0.12, f"red looks short by one:\npaste a copy of the red\nobject ({a['pixels']} pixels), then\nhold it for {S['hold']} steps", color=s["accent"])
ae.line(ax, [(7.5, Y + W / 2), (8.0, Y + W / 2)], s["edge"])
# 4 finish
ae.bracket(ax, 10.55, 12.6, 9.55, f"steps {S['repair_step'] + 1} to {S['steps'] - 1}", s)
img(tries[0], 10.6, Y, W, s["cout"])
lp = C["learned_per_try"]
txt(11.55, Y - 0.12, f"try 0 finished:\n{lp[0][0]} red, {lp[0][1]} blue\nthe stack was two, so\nthe paste made a third", color=s["cout"])
for x0 in (2.35, 4.95, 10.0, 12.55): ae.line(ax, [(x0, Y + W / 2), (x0 + 0.5, Y + W / 2)], s["edge"])
# 5 four tries and the counter
ae.bracket(ax, 13.05, 17.7, 9.55, f"{S['tries']} tries, the accurate counter picks", s)
w2 = 1.05
for j in range(4):
    x, y = 13.15 + (j % 2) * 2.35, Y + 1.25 - (j // 2) * 1.6 + 0.2
    ok = tuple(lp[j]) == (2, 2); chosen = j == C["picked_try"]
    img(tries[j], x, y, w2, s["cout"] if not ok else (s["chid"] if not chosen else s["accent"]), lw=3.2 if chosen else 1.6)
    txt(x + w2 + 0.08, y + w2 - 0.05, f"try {j}\nreads {lp[j][0]}, {lp[j][1]}\n" + ("PICKED" if chosen else ("right" if ok else "wrong")),
        size=9.5, ha="left", color=s["accent"] if chosen else (s["chid"] if ok else s["cout"]), weight="bold" if chosen else "normal")
txt(15.4, Y - 0.32, f"the old blob counter read try 0 as {C['try0_blob'][0]}, {C['try0_blob'][1]}\nand would have kept it", size=9.5, color=s["fixed"])

# lower lane: what runs inside every step
ax.plot([0.3, 17.7], [5.0, 5.0], color="#d8d4ca", lw=1.0)
txt(0.3, 4.8, "inside every one of the 32 steps: the composed denoiser (5 network calls)", size=12.5, weight="bold", ha="left")
yl = 2.55
sys.path.insert(0, str(HERE)); from ladder_draw import unet_glyph, glow
ae.card(ax, 0.3, yl, 1.9, 1.0, "noisy picture x\nnoise level sigma\ncount k", s, kind="in", size=9.5)
for i, name in enumerate(("red expert, told k", "blue expert, told k", "empty-scene expert")):
    yy = 3.55 - i * 1.0
    unet_glyph(ax, 2.75, yy - 0.05, 1.1, 0.62, s["fixed"], faded=True)
    txt(3.95, yy + 0.27, name, size=9, ha="left", va="center", color=s["fixed"])
    ae.line(ax, [(2.2, yl + 0.5), (2.72, yy + 0.27)], s["fixed"], lw=1.0)
    ae.line(ax, [(5.75, yy + 0.27), (6.1, yl + 0.5)], s["fixed"], lw=1.0)
txt(4.0, 1.1, "frozen EDM2-xs experts (U-Nets),\neach trained alone", size=9, color=s["fixed"])
ae.card(ax, 6.1, yl, 2.1, 1.0, "plain sum\nD_red + D_blue\n- D_empty", s, kind="hid", size=9.5)
unet_glyph(ax, 8.75, yl - 0.05, 1.5, 1.1, s["accent"], focus=True)
txt(9.5, yl + 1.45, "correction delta (U-Net)", size=9.5, weight="bold", color=s["accent"])
txt(9.5, yl - 0.25, f"{N['delta']['weights']:,} weights,\nthe only trained part;\napplied {S['applications']} times per call", size=8.8, color=s["accent"])
ae.card(ax, 11.0, yl, 1.9, 1.0, "D_new =\nplain sum + delta", s, kind="out", size=9.5)
ae.line(ax, [(8.2, yl + 0.5), (8.7, yl + 0.5)], s["edge"]); ae.line(ax, [(10.3, yl + 0.5), (10.95, yl + 0.5)], s["edge"])
unet_glyph(ax, 13.25, 5.2, 0.85, 0.5, s["cout"])
txt(14.25, 5.45, "accurate counter (small U-Net) reads each try", size=9, ha="left", va="center", color=s["cout"])
txt(7.15, yl - 0.12, "touching objects\nturn purple here", size=9, color=s["cout"])
# results
txt(14.1, 4.8, "on all 626 test cases", size=12.5, weight="bold", ha="left")
bars = [("old\npick", R["counts_right_blind_old_pick"], s["fixed"]), ("accurate\npick", R["counts_right_blind"], s["accent"]),
        ("ours", R["touching_pixel"], s["chid"]), ("joint\nmodel", R["joint_same_pick_touching"], s["cin"])]
for i, (lab, v, c) in enumerate(bars):
    x = 14.2 + i * 0.92; h = v / 626 * 2.3
    ax.add_patch(Rectangle((x, 1.4), 0.62, h, fc=c, ec=s["edge"], lw=1.0, zorder=3))
    txt(x + 0.31, 1.4 + h + 0.22, str(v), size=10, weight="bold", va="bottom")
    txt(x + 0.31, 1.3, lab, size=7.8)
txt(14.97, 0.62, "counts right\n(blind)", size=9, weight="bold"); txt(16.81, 0.62, "touching, same\npick (pixel rule)", size=9, weight="bold")
out = HERE / "00-overview.png"; fig.savefig(out, dpi=130, bbox_inches="tight", facecolor=s["bg"]); fig.savefig(out.with_suffix(".svg"), bbox_inches="tight", facecolor=s["bg"]); print(out)
