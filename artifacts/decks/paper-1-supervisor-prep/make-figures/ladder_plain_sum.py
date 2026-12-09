"""Level 0.5, figure 4: the plain sum of the three frozen experts, drawn as networks (three frozen U-Nets, a sum, the one trained correction), then as arrows (measured sizes and angle),
then as the overlap of two densities (schematic), with real pictures of what each version makes.
Real values from correction_feature_maps.py (2 red + 2 blue request, seed 20000, noise level 1): rms of red's push (red guess minus empty-floor guess) 0.086, blue's push 0.084, their sum 0.137, cosine 0.296.
Expert feature maps come from unet_feature_maps.py (red expert on its own picture, noise level 1); the blue and empty experts have the same structure.
Usage: python ladder_plain_sum.py <cfm.npz> <ufm.npz> <out_dir>
"""
import sys, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch, Arc, Circle
from PIL import Image
sys.path.insert(0, "/home-mscluster/mmolefe/.claude/skills/zoom-ladder/scripts")
from annotated_explainer import ANNOTATED as S
d = np.load(sys.argv[1]); u_ = np.load(sys.argv[2]); out = sys.argv[3]; pr = d["push_rms"]; cr = float(d["rms"][1])
P = "/datasets/mmolefe/poe_repair_min/paper1/"
pic = lambda p: np.asarray(Image.open(P + p).convert("RGB"))
RED = "#c92a2a"
W, H = 21.2, 14.2
fig, ax = plt.subplots(figsize=(W, H)); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off"); fig.patch.set_facecolor(S["bg"])
def t(x, y, s, size=9, wt="normal", ha="center", c=None, va="center"): ax.text(x, y, s, ha=ha, va=va, fontsize=size, weight=wt, color=c or S["ink"], family=S["font"], linespacing=1.3, zorder=8)
def arrow(p, q, c, lw=2.0, ls="-", ms=14, rad=0.0): ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=ms, lw=lw, color=c, ls=ls, connectionstyle=f"arc3,rad={rad}", zorder=6))
def poly(pts, c, lw=1.4, ls="-", head=True):
    xs, ys = zip(*pts); ax.plot(xs[:-1] + (xs[-1],), ys[:-1] + (ys[-1],), color=c, lw=lw, ls=ls, zorder=5) if not head else ax.plot(xs[:-1], ys[:-1], color=c, lw=lw, ls=ls, zorder=5)
    if head: arrow(pts[-2], pts[-1], c, lw, ls, 10)
def img(a, cx, cy, w, ec):
    ax.imshow(a, extent=(cx - w / 2, cx + w / 2, cy - w / 2, cy + w / 2), zorder=4, interpolation="nearest")
    ax.add_patch(Rectangle((cx - w / 2, cy - w / 2), w, w, fill=False, ec=ec, lw=1.8, zorder=5))
def vol(a, cx, cy, w, sheets, ec, back="#eef2fb"):
    off = 0.06
    for k in range(sheets, 0, -1): ax.add_patch(Rectangle((cx - w / 2 + off * k, cy - w / 2 + off * k), w, w, fc=back, ec=ec, lw=0.8, zorder=2 + (sheets - k) * 0.01))
    ax.imshow(a, extent=(cx - w / 2, cx + w / 2, cy - w / 2, cy + w / 2), zorder=4, interpolation="nearest")
    ax.add_patch(Rectangle((cx - w / 2, cy - w / 2), w, w, fill=False, ec=ec, lw=1.6, zorder=5))
    return cx + w / 2 + off * sheets
t(0.2, 13.85, "Figure 4: the plain sum of the three frozen experts, and what it leaves out", 15, "bold", "left")
t(0.2, 13.4, "Blue goes in, grey is frozen, green is trained, orange is what the correction adds.", 9.2, ha="left")
# ---------------- A: networks
t(0.2, 12.85, "A. As networks: three frozen U-Nets, a sum, then the one trained correction", 11, "bold", "left", c=S["chid"])
rows = [(11.75, "red expert (frozen)", RED, "g_red", "red's guess"), (10.35, "blue expert (frozen)", S["cin"], "g_blue", "blue's guess"), (8.95, "empty-floor expert (frozen)", S["fixed"], "g_empty", "empty-floor guess")]
img(d["noisy"], 1.1, 10.35, 1.1, S["cin"]); t(1.1, 9.5, "noisy picture\n3 x 64 x 64", 8.2)
xs = [3.45, 4.55, 5.5, 6.45, 7.4]; ws = [0.8, 0.58, 0.4, 0.58, 0.8]; shs = [2, 3, 4, 3, 2]; keys = ["enc64", "enc32", "enc8", "dec32", "dec64"]
for ry, lab, col, gk, glab in rows:
    t(3.0, ry + 0.66, lab, 8.4, "bold", "left", c=col)
    for i, (x, w, sh, k) in enumerate(zip(xs, ws, shs, keys)):
        vol(u_[k], x, ry, w, sh, S["fixed"], "#f1f1f1")
        if i < 4: arrow((x + w / 2 + 0.06 * sh + 0.03, ry), (xs[i + 1] - ws[i + 1] / 2 - 0.03, ry), S["fixed"], 1.0, "-", 7)
    poly([(xs[0], ry - 0.52), (xs[0], ry - 0.63), (xs[4], ry - 0.63), (xs[4], ry - 0.54)], S["fixed"], 1.0, "--")
    arrow((1.82, 10.35), (2.95, ry), S["cin"], 1.2, "-", 9)
    arrow((7.98, ry), (8.35, ry), S["cout"], 1.2, "-", 9)
    img(d[gk], 8.9, ry, 0.95, S["cout"]); t(8.9, ry + 0.66, glab, 7.8)
t(0.3, 7.6, "Stacks are channels at one size; maps drawn are the red expert's.", 7.9, ha="left", c=S["fixed"], va="center")
# sum node
for ry, sg in ((11.75, "+"), (10.35, "+"), (8.95, "−")):
    arrow((9.45, ry), (10.0, 10.35 + (ry - 10.35) * 0.18), S["accent"], 1.3, "-", 9); t(9.72, ry + (10.35 - ry) * 0.3 + (0.17 if ry > 10.35 else (-0.17 if ry < 10.35 else 0.17)), sg, 11, "bold", c=S["accent"])
ax.add_patch(Circle((10.4, 10.35), 0.42, fc="white", ec=S["accent"], lw=2.0, zorder=4)); t(10.4, 10.35, "Σ", 15, "bold", c=S["accent"])
arrow((10.84, 10.35), (11.38, 10.35), S["accent"], 1.6, "-", 10)
img(d["plain"], 12.0, 10.35, 1.1, S["edge"]); t(12.0, 9.5, "plain sum\nof the guesses", 8.2, "bold")
t(10.4, 9.55, "no weights,\nnothing trained", 7.8, c=S["fixed"])
# correction network
t(15.1, 11.4, "the correction: small convolution U-Net, trained, 9.94 million weights", 9.2, "bold", c=S["chid"])
cx = [13.6, 14.65, 15.6, 16.55]; cw = [0.8, 0.8, 0.5, 0.8]; csh = [3, 3, 5, 3]; ck = ["conv_in", "enc1", "mid1", "dec1"]
for i, (x, w, sh, k) in enumerate(zip(cx, cw, csh, ck)):
    vol(d[k], x, 10.35, w, sh, S["chid"])
    if i < 3: arrow((x + w / 2 + 0.06 * sh + 0.03, 10.35), (cx[i + 1] - cw[i + 1] / 2 - 0.03, 10.35), S["chid"], 1.1, "-", 8)
t(14.1, 9.4, "convolution blocks, 64 x 64\nthen 32 x 32 and back up", 7.8, c=S["chid"]); t(16.1, 9.4, "skip, no attention", 7.8, c=S["chid"])
poly([(8.9, 8.47), (8.9, 7.75), (13.6, 7.75), (13.6, 9.87)], S["cin"], 1.3, "--")
t(11.2, 7.95, "the noisy picture, the three guesses (12 channels) and the layout (2 channels) also go in", 8, c=S["cin"])
arrow((17.35, 10.35), (17.5, 10.35), S["chid"], 1.1, "-", 8)
img(d["delta_img"], 18.0, 10.35, 0.95, S["accent"]); t(18.0, 9.55, "correction\n(difference, brightened)", 7.8, c=S["accent"])
poly([(12.0, 10.95), (12.0, 12.2), (19.1, 12.2), (19.1, 10.7)], S["edge"], 1.4)
t(15.6, 12.4, "the plain sum is carried over and the correction is added to it", 8, c=S["edge"])
arrow((18.5, 10.35), (18.78, 10.35), S["accent"], 1.5, "-", 9)
ax.add_patch(Circle((19.1, 10.35), 0.3, fc="white", ec=S["accent"], lw=2.0, zorder=4)); t(19.1, 10.35, "+", 15, "bold", c=S["accent"])
arrow((19.42, 10.35), (19.78, 10.35), S["cout"], 1.6, "-", 10)
img(d["corrected"], 20.3, 10.35, 0.85, S["cout"]); t(20.3, 9.55, "corrected\nguess", 7.8, "bold", c=S["cout"])
# ---------------- B: arrows
t(0.2, 7.05, "B. As arrows added tip to tail: measured lengths and angle (noise level 1)", 11, "bold", "left", c=S["chid"])
u = 30.0; O = np.array([1.6, 3.5]); cosn = pr[3]; ang = np.arccos(cosn)
R = O + np.array([pr[0] * u, 0]); Bv = np.array([pr[1] * u * np.cos(ang), pr[1] * u * np.sin(ang)]); Sm = R + Bv
dirc = np.array([0.9, 0.25]); dirc /= np.linalg.norm(dirc); Cn = Sm + dirc * cr * u
arrow(O, R, RED); arrow(R, Sm, S["cin"]); arrow(O, Sm, S["edge"], 2.2, "--"); arrow(Sm, Cn, S["accent"], 3.0)
ax.add_patch(Rectangle((O[0] - 0.06, O[1] - 0.06), 0.12, 0.12, fc=S["fixed"], ec="none", zorder=7)); t(O[0] - 0.1, O[1] - 0.4, "empty-floor guess", 8.2, ha="left")
t((O[0] + R[0]) / 2, O[1] + 0.5, f"red's push: length {pr[0]:.3f}", 8.4, c=RED)
t(R[0] + Bv[0] / 2 + 1.5, R[1] + Bv[1] / 2, f"blue's push: length {pr[1]:.3f}", 8.4, c=S["cin"])
t(O[0] + (Sm[0] - O[0]) / 2 - 1.6, O[1] + (Sm[1] - O[1]) / 2 + 0.55, f"plain sum: length {pr[2]:.3f}", 8.4, c=S["edge"])
t(Cn[0] + 0.1, Cn[1] + 0.4, f"correction: length {cr:.3f}", 8.4, c=S["accent"])
ax.add_patch(Arc(tuple(R), 1.1, 1.1, theta1=0, theta2=np.degrees(ang), color=S["fixed"], lw=1.2, zorder=6)); t(R[0] + 1.6, R[1] + 0.3, f"{np.degrees(ang):.0f} degrees apart\n(cosine {cosn:.2f})", 8, c=S["fixed"])
t(0.2, 0.95, "A push is a guess minus the empty-floor guess. Lengths are root mean square over\nthe 4 x 64 x 64 latent (measured); the correction's direction is schematic.", 7.9, ha="left", c=S["fixed"])
# ---------------- C: overlap, schematic
t(9.7, 7.05, "C. As the overlap of two densities (schematic)", 11, "bold", "left", c=S["chid"])
gx, gy = np.meshgrid(np.linspace(0, 1, 140), np.linspace(0, 1, 140))
gr = np.exp(-(((gx - 0.38) / 0.17) ** 2 + ((gy - 0.5) / 0.26) ** 2)); gb = np.exp(-(((gx - 0.62) / 0.17) ** 2 + ((gy - 0.5) / 0.26) ** 2))
x0, y0, wd, ht = 9.9, 4.6, 4.6, 2.0; ext = (x0, x0 + wd, y0, y0 + ht)
ax.contour(gr, levels=[0.25, 0.5, 0.75], extent=ext, colors=[RED], linewidths=1.0, zorder=3); ax.contour(gb, levels=[0.25, 0.5, 0.75], extent=ext, colors=[S["cin"]], linewidths=1.0, zorder=3)
ax.contourf(gr * gb, levels=[0.12, 1.5], extent=ext, colors=["#f3c8f0"], alpha=0.9, zorder=2)
t(x0 + 0.9, y0 + ht + 0.12, "red expert: where\nred objects can be", 7.8, c=RED); t(x0 + 3.7, y0 + ht + 0.12, "blue expert: where\nblue objects can be", 7.8, c=S["cin"])
t(x0 + wd / 2, y0 + 0.3, "overlap kept by the sum", 8.4, "bold", c="#8e2a8a")
t(15.75, 6.0, "The sum of the two experts, minus the empty-floor\nexpert, keeps only the overlap: the picture both\nagree on. It treats the two as independent,\nso it has no way to place a red object\nagainst a blue one.", 8.6, ha="left")
t(15.75, 4.85, "The correction is what this overlap misses\nwhen the two objects touch.", 8.8, "bold", ha="left", c=S["accent"])
t(9.7, 4.0, "What each looks like on the 2 red + 2 blue request (seed 20000), one try", 9.4, "bold", "left")
row = [("lone red expert's\npicture", "paper1-first-lone-red/count-2/020000.png", RED), ("lone blue expert's\npicture", "paper1-first-lone-blue/count-2/020000.png", S["cin"]), ("plain sum alone:\n2 dark objects where\n4 were asked", "paper1-first-row-plainsum/count-2/020000.png", S["edge"]), ("final version:\nplain sum plus correction,\nfour tries, layout", "paper1-d13-pick/both/best-of-4/count-2/020000.png", S["cout"])]
for i, (lab, pth, ec) in enumerate(row):
    c_ = 10.55 + i * 2.5; img(pic(pth), c_, 2.75, 1.5, ec); t(c_, 1.5, lab, 8.2)
t(9.7, 0.75, "Single draws, not picked for looks.", 8, ha="left", c=S["fixed"])
t(0.2, 0.2, "Source: correction_feature_maps.py, unet_feature_maps.py.", 7.8, ha="left", c=S["fixed"])
fig.savefig(f"{out}/ladder-0p5-plain-sum.png", dpi=100, bbox_inches="tight", facecolor=S["bg"]); plt.close(fig)
