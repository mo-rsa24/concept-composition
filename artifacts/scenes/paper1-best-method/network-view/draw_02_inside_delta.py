"""Rung 0.5, figure 02: inside the correction network delta, with the real inputs of seed 20025 at step 14 and its real output."""
import json
import numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ladder_draw import S, N, HERE, text, arrow, box, formula, picture, signed, slab, glow
R = np.load(HERE / "real_pass.npz"); J = json.loads((HERE / "real_pass.json").read_text())
d = N["delta"]; w = d["width"]; sig = J["sigma_step14"]
c_in = 1 / np.sqrt(sig ** 2 + 0.25); c_out = sig * 0.5 / np.sqrt(sig ** 2 + 0.25); c_noise = np.log(sig) / 4
fig, ax = plt.subplots(figsize=(23, 11)); ax.set_xlim(0, 23); ax.set_ylim(0, 11); ax.axis("off")
text(ax, 0.2, 10.7, "Inside the correction network delta: a small U-Net, the only part that is trained", 17, weight="bold", ha="left", va="top")
text(ax, 0.2, 10.2, f"{d['weights']:,} weights at width {w}; shown on seed 20025 at step 14 (sigma {sig:.2f}); feature maps drawn as slabs: face = picture size, depth = channels",
     11, color=S["frozen"], ha="left", va="top")
# real inputs
ins = [("noisy picture x", R["x"]), ("D_red", R["d_red"]), ("D_blue", R["d_blue"]), ("D_empty", R["d_empty"])]
for i, (lab, a) in enumerate(ins):
    picture(ax, a, 0.3, 7.3 - i * 1.55, 1.15, ec=S["cin"] if i == 0 else S["fadeline"])
    text(ax, 1.55, 7.3 - i * 1.55 + 0.58, lab + ("\ntimes c_in" if i == 0 else "\n3 channels"), 9, ha="left")
text(ax, 1.2, 2.25, "x and the three frozen\nexperts' guesses", 9, color=S["frozen"])
y64, y32 = 5.2, 2.3
slab(ax, 3.4, y64, 2.0, 2.0, 0.12, "in", f"input\n{d['input_channels']} ch, 64 x 64")
for i in range(4): arrow(ax, (2.6, 7.85 - i * 1.55 + 0.0), (3.35, y64 + 1.0), color=S["fadeline"], lw=0.9)
X = [6.3, 8.6, 11.6, 12.9, 15.0, 18.0]
slab(ax, X[0], y64, 2.0, 2.0, 0.55, "hid", f"conv 3x3, then\n2 residual blocks\n{w} ch, 64 x 64", focus=True)
slab(ax, X[2], y32, 1.0, 1.0, 0.8, "hid", f"2x2 average pool,\n2 residual blocks\n{2 * w} ch, 32 x 32", focus=True)
slab(ax, X[4], y64, 2.0, 2.0, 0.55, "hid", f"upsample, join the skip\n({d['skip_join_channels']} ch), 2 residual\nblocks: {w} ch, 64 x 64", focus=True)
slab(ax, X[5], y64, 2.0, 2.0, 0.06, "acc", f"conv 3x3 to\n3 channels,\nstarts at zero")
arrow(ax, (5.55, y64 + 1.0), (6.25, y64 + 1.0)); arrow(ax, (8.9, y64 + 0.6), (11.55, y32 + 0.7)); arrow(ax, (13.4, y32 + 0.7), (14.95, y64 + 0.6))
arrow(ax, (17.6, y64 + 1.0), (17.95, y64 + 1.0))
arrow(ax, (8.0, y64 + 2.45), (15.3, y64 + 2.45), color=S["accent"], lw=1.6, rad=-0.18)
text(ax, 11.6, 9.15, f"skip: the {w}-channel 64 x 64 map is joined back after the bottom", 9.5, color=S["accent"])
text(ax, 12.2, 4.3, "each output pixel sees a 38 x 38\npixel window; no attention", 9, color=S["frozen"])
# output
dl, m = signed(R["delta1"])
picture(ax, dl, 21.0, y64 + 0.4, 1.6, ec=S["cout"], lw=2)
text(ax, 21.8, y64 + 0.15, f"delta, the fix\n(grey = 0; largest\n{m:.2f} on -1..1)", 9, va="top")
arrow(ax, (20.15, y64 + 1.2), (20.95, y64 + 1.2)); text(ax, 20.55, y64 + 1.55, "x c_out", 9)
formula(ax, 19.6, 9.55, r"$\delta = c_{out}(\sigma)\, F(c_{in}(\sigma)\,x,\ D_{red},\ D_{blue},\ D_{empty};\ \sigma, k)$", 11)
formula(ax, 19.6, 8.6, rf"$c_{{out}} = \frac{{0.5\,\sigma}}{{\sqrt{{\sigma^2+0.25}}}} = {c_out:.3f}$   $c_{{in}} = \frac{{1}}{{\sqrt{{\sigma^2+0.25}}}} = {c_in:.3f}$", 10)
# conditioning lane
box(ax, 3.4, 0.35, 2.6, 0.9, "acc", rf"sigma {sig:.2f}: $\log\sigma/4 = {c_noise:.3f}$" "\n32 sin and cos values", size=8.8)
box(ax, 6.3, 0.35, 1.9, 0.9, "acc", "count k = 2\none-hot [0, 1, 0]", size=8.8)
box(ax, 8.6, 0.35, 2.2, 0.9, "acc", f"2-layer MLP\n35 to {d['cond_values']} values", size=8.8, focus=True)
arrow(ax, (6.05, 0.8), (8.55, 0.8)); arrow(ax, (8.2, 0.8), (8.55, 0.8))
for xx, yy in ((X[0] + 1.0, y64 - 0.75), (X[2] + 0.5, y32 - 0.85), (X[4] + 1.0, y64 - 0.75)):
    arrow(ax, (10.85, 0.8), (xx, yy), color=S["accent"], lw=0.9, ls="--", rad=0.12)
text(ax, 7.2, 1.75, "scale and shift into every residual block", 9, color=S["accent"])
# centre head and residual block inset
box(ax, 13.0, 0.35, 3.0, 1.05, "plain", "centre head (training only)\n1x1 conv: 192 to 2 maps,\nred and blue object centres", size=8.6, faded=True, dashed=True)
arrow(ax, (15.8, y64 - 0.8), (15.0, 1.45), color=S["fadeline"], ls="--", lw=1.0)
text(ax, 14.5, 1.65, f"loss weight {d['centre_weight']:.0f}", 8.5, color=S["frozen"])
box(ax, 16.6, 0.35, 5.6, 1.05, "plain", "one residual block: [GroupNorm, x(1 + scale) + shift,\nSiLU, conv 3x3] twice, added to its input\n(a 1x1 conv on the skip when channels change)", size=8.3)
fig.savefig(HERE / "02-inside-delta.png", dpi=120, bbox_inches="tight", facecolor="white"); fig.savefig(HERE / "02-inside-delta.svg", bbox_inches="tight", facecolor="white"); print("ok")
