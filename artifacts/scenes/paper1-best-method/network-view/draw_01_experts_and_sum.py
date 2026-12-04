"""Rung 0.5, figure 01: one call of the composed denoiser on seed 20025 at step 14: the three frozen experts' real guesses,
their plain sum, the correction's two passes and the corrected guess."""
import json
import numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from ladder_draw import S, N, HERE, text, arrow, box, formula, picture, signed, unet_glyph
R = np.load(HERE / "real_pass.npz"); J = json.loads((HERE / "real_pass.json").read_text()); sig = J["sigma_step14"]
fig, ax = plt.subplots(figsize=(22, 11)); ax.set_xlim(0, 22); ax.set_ylim(0, 11); ax.axis("off")
text(ax, 0.2, 10.75, "One call of the composed denoiser: three frozen experts, their plain sum, and the trained fix", 17, weight="bold", ha="left", va="top")
text(ax, 0.2, 10.25, f"real outputs on seed 20025 at step 14 (sigma {sig:.2f}); x is the picked picture noised to that level with the seed's own noise; 5 network calls per call",
     11, color=S["frozen"], ha="left", va="top")
P = 1.7
picture(ax, R["x"], 0.3, 5.0, P, ec=S["cin"], lw=2); text(ax, 0.3 + P / 2, 4.75, "noisy picture x\ncount k = 2", 10, va="top")
rows = [("red expert", "told k; trained on\nred-only scenes", "d_red", 7.6), ("blue expert", "told k; trained on\nblue-only scenes", "d_blue", 4.9),
        ("empty-scene expert", "no count; trained\non empty floors", "d_empty", 2.2)]
for name, sub, key, y in rows:
    unet_glyph(ax, 3.2, y, 2.2, 1.3, S["frozen"], faded=True, label=name + " (EDM2-xs, frozen)", sub=sub, size=9.5)
    arrow(ax, (2.05, 5.85), (3.15, y + 0.65), color=S["fadeline"], lw=1.0)
    picture(ax, R[key], 6.4, y - 0.1, 1.5, ec=S["fadeline"])
    arrow(ax, (5.45, y + 0.65), (6.35, y + 0.65), color=S["fadeline"], lw=1.0)
    text(ax, 7.15, y + 1.55, {"d_red": "D_red", "d_blue": "D_blue", "d_empty": "D_empty"}[key], 10, weight="bold")
for sym, y in (("+", 7.6), ("+", 4.9), ("-", 2.2)):
    text(ax, 8.25, y + 0.65, sym, 18, weight="bold", color=S["ink"]); arrow(ax, (8.5, y + 0.65), (9.35, 5.75), color=S["edge"], lw=1.0)
picture(ax, R["plain"], 9.4, 4.9, P, ec=S["chid"], lw=2)
text(ax, 9.4 + P / 2, 4.65, "plain sum\nD_red + D_blue - D_empty\ngoes dark where red\nand blue overlap", 10, va="top")
# correction
unet_glyph(ax, 12.2, 7.4, 2.4, 1.4, S["accent"], focus=True, label="correction delta (trained)", sub="reads x and all three guesses", size=10)
arrow(ax, (7.95, 8.6), (12.15, 8.1), color=S["accent"], lw=0.9, ls=":")
d1, m1 = signed(R["delta1"]); d2, m2 = signed(R["delta2"])
picture(ax, d1, 12.3, 4.4, 1.25, ec=S["accent"]); picture(ax, d2, 13.75, 4.4, 1.25, ec=S["accent"])
text(ax, 12.92, 4.15, f"pass 1\nmean |fix| {J['delta_abs_mean'][0]:.3f}", 9, va="top"); text(ax, 14.37, 4.15, f"pass 2\nmean |fix| {J['delta_abs_mean'][1]:.3f}", 9, va="top")
arrow(ax, (13.4, 7.35), (13.4, 5.7), color=S["accent"], lw=1.3)
text(ax, 13.6, 3.1, "the second pass reads\nD_red + c/2 and D_blue + c/2\n(c = the first fix)", 9, color=S["accent"], va="top")
# output
picture(ax, R["dnew"], 16.4, 4.9, P, ec=S["cout"], lw=2.4)
arrow(ax, (11.15, 5.75), (16.35, 5.75), color=S["edge"]); arrow(ax, (15.05, 5.05), (16.35, 5.5), color=S["accent"])
text(ax, 16.4 + P / 2, 4.65, "D_new, the corrected\nguess: red and blue\nkept apart", 10, va="top")
# zoom on the overlap: plain sum against corrected
r0, r1, c0, c1 = 22, 50, 14, 46
zp, zn = R["plain"][r0:r1, c0:c1], R["dnew"][r0:r1, c0:c1]
ax.imshow(zp, extent=(18.6, 20.2, 7.0, 8.6), zorder=3, interpolation="nearest"); ax.add_patch(Rectangle((18.6, 7.0), 1.6, 1.6, fill=False, ec=S["chid"], lw=1.6, zorder=4))
ax.imshow(zn, extent=(20.3, 21.9, 7.0, 8.6), zorder=3, interpolation="nearest"); ax.add_patch(Rectangle((20.3, 7.0), 1.6, 1.6, fill=False, ec=S["cout"], lw=1.6, zorder=4))
text(ax, 20.25, 8.95, "where the objects meet, enlarged", 9.5, weight="bold"); text(ax, 19.4, 6.75, "plain sum", 9, va="top"); text(ax, 21.1, 6.75, "corrected", 9, va="top")
for (a, b) in ((9.4 + P * c0 / 64, 4.9 + P * (1 - r1 / 64)), (9.4 + P * c1 / 64, 4.9 + P * (1 - r0 / 64))): pass
ax.add_patch(Rectangle((16.4 + P * c0 / 64, 4.9 + P * (1 - r1 / 64)), P * (c1 - c0) / 64, P * (r1 - r0) / 64, fill=False, ec=S["accent"], lw=1.2, ls="--", zorder=5))
formula(ax, 6.0, 0.75, r"$D_{new} = D_{red} + D_{blue} - D_{empty} + \delta$", 13)
formula(ax, 14.6, 0.75, r"$\nabla\log p_{red} + \nabla\log p_{blue} - \nabla\log p_{empty}$" + "  : the product of the experts, which drops their interaction", 11)
fig.savefig(HERE / "01-experts-and-sum.png", dpi=120, bbox_inches="tight", facecolor="white"); fig.savefig(HERE / "01-experts-and-sum.svg", bbox_inches="tight", facecolor="white"); print("ok")
