import sys, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from PIL import Image
out = sys.argv[1]
P = "/datasets/mmolefe/poe_repair_min/paper1/"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
def box(ax, x, y, w, h, text, fc="#ffffff", ec="#222222", fs=10, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01,rounding_size=0.015", fc=fc, ec=ec, lw=1.4))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, wrap=True, weight="bold" if bold else "normal")
def arrow(ax, x0, y0, x1, y1, text=None, color="#222222", ls="-"):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color=color, lw=1.4, ls=ls))
    if text: ax.text((x0 + x1) / 2, (y0 + y1) / 2 + 0.012, text, ha="center", va="bottom", fontsize=8.5, color=color)
RED, BLUE, GREY, GREEN, YEL = "#f6d5d5", "#d6e2f7", "#ececec", "#d9f0d9", "#fdf2c4"

# ---------------- rung 1: the whole system
fig, ax = plt.subplots(figsize=(14, 7.2)); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
ax.text(0.0, 0.97, "Rung 1: the whole system. Three frozen image models, one small trained correction, one repair step while sampling.", fontsize=13, weight="bold")
ax.text(0.0, 0.93, "Left: what each part was trained on. Middle: how one picture is drawn. Right: how it is judged.", fontsize=10.5)
box(ax, 0.00, 0.74, 0.17, 0.1, "red-only scenes\n1 to 3 red objects", RED)
box(ax, 0.00, 0.60, 0.17, 0.1, "blue-only scenes\n1 to 3 blue objects", BLUE)
box(ax, 0.00, 0.46, 0.17, 0.1, "empty scenes\n(floor only)", GREY)
box(ax, 0.00, 0.20, 0.17, 0.14, "7,274 joint scenes\nk red + k blue,\na red and a blue touch", GREEN)
box(ax, 0.22, 0.74, 0.17, 0.1, "red expert (EDM2 xs)\ntold the count k\nFROZEN", RED, bold=False)
box(ax, 0.22, 0.60, 0.17, 0.1, "blue expert (EDM2 xs)\ntold the count k\nFROZEN", BLUE)
box(ax, 0.22, 0.46, 0.17, 0.1, "empty-scene model\nFROZEN", GREY)
box(ax, 0.22, 0.20, 0.17, 0.14, "correction network\n(about 9.9 million weights)\n+ object-centre head\nTRAINED, 48,000 updates", YEL)
for y in (0.79, 0.65, 0.51): arrow(ax, 0.17, y, 0.22, y)
arrow(ax, 0.17, 0.27, 0.22, 0.27)
box(ax, 0.45, 0.60, 0.2, 0.2, "at every sampler step:\nplain sum\nD_red + D_blue - D_empty\n+ correction (applied twice)", "#ffffff")
for y in (0.79, 0.65, 0.51): arrow(ax, 0.39, y, 0.45, 0.70)
arrow(ax, 0.39, 0.30, 0.47, 0.60)
box(ax, 0.44, 0.36, 0.22, 0.16, "32 noise levels,\nsigma 80 down to 0.002\n(Heun sampler, 63 calls)\nat step 14 (sigma 3.83): layout repair", "#ffffff", fs=9)
arrow(ax, 0.55, 0.60, 0.55, 0.52)
box(ax, 0.45, 0.12, 0.2, 0.14, "finished 64 x 64 picture\nasked: k red, k blue,\na red touching a blue", "#ffffff")
arrow(ax, 0.55, 0.36, 0.55, 0.26)
ax.text(0.45, 0.06, "noise x at sigma 80 from the case's seed  ->  picture", fontsize=9, color="#555555")
box(ax, 0.72, 0.62, 0.27, 0.18, "626 test cases where a red and a\nblue must touch (134 at 1+1,\n236 at 2+2, 256 at 3+3),\nnever used in training or tuning", "#ffffff")
box(ax, 0.72, 0.30, 0.27, 0.24, "blind reviewers (fresh agents) see\nshuffled, unlabelled pictures and\ncall: red count, blue count,\ndo red and blue meet, purple band?\nSecond reviewers agree on 0.95+", "#ffffff")
arrow(ax, 0.65, 0.19, 0.72, 0.40)
arrow(ax, 0.855, 0.62, 0.855, 0.54)
box(ax, 0.72, 0.08, 0.27, 0.14, "numbers: counts right, red meets\nblue, no purple band, all three;\npaired test against each rival\n(one-sided exact McNemar)", "#ffffff")
arrow(ax, 0.855, 0.30, 0.855, 0.22)
fig.savefig(f"{out}/zoom-1-whole-system.png", dpi=110, bbox_inches="tight"); plt.close(fig)

# ---------------- rung 2: experts and the plain sum, on real pictures
cases = [(1, 20002), (1, 20003), (2, 20000), (3, 20002)]
cols = [("red expert alone", "paper1-first-lone-red/count-{k}/{s:06d}.png"),
        ("blue expert alone", "paper1-first-lone-blue/count-{k}/{s:06d}.png"),
        ("plain sum\nD_red + D_blue - D_empty", "paper1-first-row-plainsum/count-{k}/{s:06d}.png"),
        ("plain sum + learned correction\n(Method A, twice per step)", "paper1-methodA-joint4-w192-u48k-twice/rows/count-{k}/{s:06d}.png")]
fig, axs = plt.subplots(len(cases), 4, figsize=(11, 11.6))
for i, (k, s) in enumerate(cases):
    for j, (name, pat) in enumerate(cols):
        a = axs[i, j]; a.imshow(Image.open(P + pat.format(k=k, s=s)).convert("RGB"), interpolation="nearest"); a.set_xticks([]); a.set_yticks([])
        if i == 0: a.set_title(name, fontsize=10.5)
        if j == 0: a.set_ylabel(f"asked {k} red + {k} blue\nseed {s}", fontsize=10)
fig.suptitle("Rung 2: two experts and their plain sum, the same seed in every row\n"
             "Rows: the first test seed at 1+1, the second at 1+1, the first at 2+2 and at 3+3 (seed order, not chosen by result).\n"
             "The sum is taken on the models' guesses at every one of the 32 steps, so its picture is not the two lone pictures pasted;\n"
             "where both experts claim the same pixels it draws a dark purple blend. The correction turns that into red and blue objects.", fontsize=10.5, x=0.02, ha="left")
fig.tight_layout(rect=(0, 0, 1, 0.93))
fig.savefig(f"{out}/zoom-2-experts-and-plain-sum.png", dpi=100); plt.close(fig)

# ---------------- rung 3: the correction network
fig, ax = plt.subplots(figsize=(15, 7.4)); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
ax.text(0.0, 0.97, "Rung 3: the correction network (Method A's delta, width 192, about 9.9 million weights). Shapes are channels x height x width.", fontsize=13, weight="bold")
ins = [("noisy picture, scaled\nc_in(sigma) x   3x64x64", "#ffffff"), ("red expert's guess\nD_red   3x64x64", RED),
       ("blue expert's guess\nD_blue   3x64x64", BLUE), ("empty model's guess\nD_empty   3x64x64", GREY)]
for i, (t, c) in enumerate(ins):
    box(ax, 0.0, 0.72 - i * 0.12, 0.15, 0.1, t, c, fs=9)
    arrow(ax, 0.15, 0.77 - i * 0.12, 0.19, 0.6)
box(ax, 0.19, 0.52, 0.08, 0.16, "stack\n12x64x64", "#ffffff", fs=9)
box(ax, 0.29, 0.52, 0.09, 0.16, "3x3 conv\n-> 192x64x64\n2 residual\nblocks", "#ffffff", fs=9)
box(ax, 0.40, 0.40, 0.1, 0.16, "average pool\n2 residual blocks\n384x32x32", "#ffffff", fs=9)
box(ax, 0.52, 0.52, 0.1, 0.16, "upsample, join\nwith the 64x64\nmap (576 ch),\n2 residual blocks\n-> 192x64x64", "#ffffff", fs=9)
box(ax, 0.64, 0.52, 0.1, 0.16, "3x3 conv\n(starts at zero)\n-> F  3x64x64", "#ffffff", fs=9)
box(ax, 0.76, 0.52, 0.1, 0.16, "x c_out(sigma)\n= correction\ndelta 3x64x64", YEL, fs=9)
box(ax, 0.875, 0.52, 0.115, 0.16, "D_new =\nD_red + D_blue\n- D_empty + delta", "#ffffff", fs=9)
arrow(ax, 0.27, 0.6, 0.29, 0.6); arrow(ax, 0.335, 0.52, 0.40, 0.48); arrow(ax, 0.50, 0.48, 0.52, 0.56)
arrow(ax, 0.38, 0.66, 0.52, 0.66, "skip at 64x64")
arrow(ax, 0.62, 0.6, 0.64, 0.6); arrow(ax, 0.74, 0.6, 0.76, 0.6); arrow(ax, 0.86, 0.6, 0.88, 0.6)
box(ax, 0.29, 0.10, 0.3, 0.14, "noise level: log(sigma)/4 -> 32 sine and cosine features\nasked count k -> one-hot of 3\n-> 2-layer network -> 256 values\n-> a scale and shift inside every residual block", GREEN, fs=9)
arrow(ax, 0.44, 0.24, 0.44, 0.40, color="#2e7d32", ls="--")
box(ax, 0.64, 0.20, 0.2, 0.18, "object-centre head (B442 only):\n1x1 conv from the last 192x64x64\nmap -> 2 maps (red centres,\nblue centres), loss weight 10,\nused in training only", "#fde3cf", fs=9)
arrow(ax, 0.57, 0.52, 0.66, 0.38, color="#b5651d", ls="--")
ax.text(0.0, 0.03, "No attention: each output pixel sees a 38 x 38 input window. The last convolution starts at zero, so before training D_new is exactly the plain sum.\n"
        "Trained with EDM2's own denoising loss on the joint scenes; only this network learns. Code: 2-classifier-guidance/scripts/paper1/paper1_interaction.py (InteractionNet).", fontsize=9.5)
fig.savefig(f"{out}/zoom-3-correction-network.png", dpi=105, bbox_inches="tight"); plt.close(fig)

# ---------------- rung 4: one denoising step with small numbers
s0, s1 = 3.829, 2.902
x = np.array([0.9, -3.2, 2.4])
Dr, Db, De = np.array([0.5, -0.6, -0.6]), np.array([-0.6, -0.6, 0.5]), np.array([-0.1, -0.1, -0.1])
plain = Dr + Db - De
d1 = np.array([0.3, 0.3, -0.35]); d2 = np.array([0.2, 0.2, -0.25])
new = plain + d1 + d2
dirn_p, dirn_n = (x - plain) / s0, (x - new) / s0
xp, xn = x + (s1 - s0) * dirn_p, x + (s1 - s0) * dirn_n
def sw(v):  # -1..1 to colour
    return tuple(np.clip((v + 1) / 2, 0, 1))
fig = plt.figure(figsize=(14, 7.6)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
ax.text(0.01, 0.96, "Rung 4: one denoising step at one pixel where a red cube touches a blue sphere (step 14, sigma 3.829 -> step 15, sigma 2.902)", fontsize=13, weight="bold")
ax.text(0.01, 0.92, "Pixel values are (red, green, blue) on the -1 to 1 scale. The guesses below are ILLUSTRATIVE numbers chosen to show the arithmetic; the formulas and the two noise levels are the code's.", fontsize=10, color="#8a1c1c")
rows = [("red expert's guess D_red", Dr), ("blue expert's guess D_blue", Db), ("empty model's guess D_empty", De),
        ("plain sum = D_red + D_blue - D_empty", plain), ("correction, pass 1", d1), ("correction, pass 2 (fed the corrected guess)", d2),
        ("corrected guess D_new = plain sum + both passes", new)]
for i, (t, v) in enumerate(rows):
    y = 0.84 - i * 0.075
    ax.text(0.03, y, t, fontsize=11, va="center")
    ax.text(0.40, y, "(" + ", ".join(f"{a:+.2f}" for a in v) + ")", fontsize=11, va="center", family="DejaVu Sans Mono")
    if i not in (4, 5):
        ax.add_patch(plt.Rectangle((0.56, y - 0.028), 0.04, 0.056, color=sw(v), ec="k"))
ax.text(0.62, 0.84 - 3 * 0.075, "purple: red and blue both half on, green off", fontsize=10, va="center")
ax.text(0.62, 0.84 - 6 * 0.075, "red: the cube sits in front here", fontsize=10, va="center")
y = 0.29
ax.text(0.03, y, f"noisy pixel now x = ({x[0]:+.2f}, {x[1]:+.2f}, {x[2]:+.2f}).  Step rule (Euler part of Heun): x_next = x + (sigma_next - sigma) (x - D) / sigma", fontsize=11)
ax.text(0.03, y - 0.06, f"with the plain sum:   x_next = ({xp[0]:+.2f}, {xp[1]:+.2f}, {xp[2]:+.2f})   stays purple", fontsize=11, family="DejaVu Sans Mono")
ax.text(0.03, y - 0.11, f"with the correction:  x_next = ({xn[0]:+.2f}, {xn[1]:+.2f}, {xn[2]:+.2f})   red up, blue down: a small step toward red", fontsize=11, family="DejaVu Sans Mono")
ax.text(0.03, y - 0.17, "Heun then re-evaluates D at sigma 2.902 and averages the two directions; 31 such steps finish the picture.", fontsize=10.5)
for k, (name, path) in enumerate([("plain sum, finished", "paper1-first-row-plainsum/count-1/020003.png"),
                                   ("Method A, finished", "paper1-methodA-joint4-w192-u48k-twice/rows/count-1/020003.png")]):
    a = fig.add_axes([0.70 + k * 0.13, 0.05, 0.12, 0.2]); im = np.asarray(Image.open(P + path).convert("RGB"))
    a.imshow(im, interpolation="nearest"); a.plot([29], [45], "o", mfc="none", mec="yellow", ms=9, mew=2); a.set_xticks([]); a.set_yticks([])
    v = im[45, 29] / 127.5 - 1
    a.set_title(name, fontsize=9); a.set_xlabel("pixel (45, 29):\n(" + ", ".join(f"{t:+.2f}" for t in v) + ")", fontsize=8.5)
ax.text(0.70, 0.30, "REAL finished pixels, case 1+1 seed 20003\n(the plain sum ends near black there):", fontsize=9.5, weight="bold")
fig.savefig(f"{out}/zoom-4-one-denoising-step.png", dpi=100); plt.close(fig)
print("ok", plain, new, xp, xn)
