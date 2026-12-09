"""Level 0.5, figure 2: the expert U-Net drawn block by block. Structure read from EDM2's code
(PhD/projective-composition/reference/edm2/training/networks_edm2.py: Block, UNet) and weights per stage from the layer table in
/datasets/mmolefe/poe_repair_min/paper1/paper1-joint-rival/edm2/log.txt (the joint model's table; a colour expert's label layer is 1,536
weights smaller, 3 inputs where the joint model's reads 6). Pictures: paper1-first-lone-red, seed 20000, 2 red + 2 blue; the noisy
input is that picture plus illustrative noise. Usage: python ladder_expert_unet.py <out_dir>
"""
import re, sys, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch, Circle
from PIL import Image
sys.path.insert(0, "/home-mscluster/mmolefe/.claude/skills/zoom-ladder/scripts")
from annotated_explainer import ANNOTATED as S, card, line

out = sys.argv[1]
P = "/datasets/mmolefe/poe_repair_min/paper1/"
LOG = P + "paper1-joint-rival/edm2/log.txt"
red = np.asarray(Image.open(P + "paper1-first-lone-red/count-2/020000.png").convert("RGB")) / 255.0
noisy = np.clip(0.4 * red + 0.6 * (np.random.default_rng(1).standard_normal(red.shape) * 0.28 + 0.5), 0, 1)

w, total = {}, None
for ln in open(LOG):
    m = re.match(r"unet\.(enc|dec)\.(\d+)x\d+_(\S+)\s+(\d+|-)\s+-\s+\[128, (\d+), (\d+), \d+\]", ln)
    if m:
        side, res, _, par, c, _ = m.groups()
        w[(side, int(res))] = w.get((side, int(res)), 0) + int(par)
    if ln.startswith("Total"):
        total = int(ln.split()[1])
assert total == 124202021, total
RES = [64, 32, 16, 8]
CH = {64: 128, 32: 256, 16: 384, 8: 512}
ROWY = {64: 7.55, 32: 5.95, 16: 4.35, 8: 2.75}
EX0, DX0, STEP, BW, BH = 1.9, 6.4, 0.76, 0.62, 0.6

fig, ax = plt.subplots(figsize=(17.5, 10.7)); ax.set_xlim(0, 17.5); ax.set_ylim(0, 10.7); ax.axis("off")
fig.patch.set_facecolor(S["bg"])
def txt(x, y, t, size=10, weight="normal", ha="center", color=None, va="center"):
    ax.text(x, y, t, ha=ha, va=va, fontsize=size, weight=weight, color=color or S["ink"], family=S["font"], zorder=6, linespacing=1.3)
def img(a, x, y, wd, ec):
    ax.imshow(a, extent=(x, x + wd, y, y + wd), zorder=3, interpolation="nearest")
    ax.add_patch(Rectangle((x, y), wd, wd, fill=False, ec=ec, lw=1.6, zorder=4))
def blk(x, y, label, attn=False, special=False):
    fc = "#cfe8d6" if attn else ("#fdf2c4" if special else "#e8f3ea")
    ax.add_patch(FancyBboxPatch((x, y - BH / 2), BW, BH, boxstyle="round,pad=0.01,rounding_size=0.07", fc=fc, ec=S["chid"], lw=2.2 if attn else 1.3, zorder=3))
    txt(x + BW / 2, y, label, 8.2, "bold" if attn else "normal")
    if attn:
        ax.add_patch(Circle((x + BW - 0.04, y + BH / 2 - 0.02), 0.09, fc=S["chid"], ec="white", lw=0.8, zorder=5))
        txt(x + BW - 0.04, y + BH / 2 - 0.02, "A", 6.5, "bold", color="white")
def hop(x0, x1, y):
    line(ax, [(x0 + BW + 0.005, y), (x1 - 0.005, y)], S["fixed"], 0.9, ms=7)

ax.text(0.1, 10.55, "Level 0.5, figure 2: inside one frozen expert, block by block (the red expert; the blue and empty-floor experts are the same network)", fontsize=14.5, weight="bold", color=S["ink"], family=S["font"], va="top")
ax.text(0.1, 10.12, "Each small box is one block of the network. A green box with an A also has self-attention. Read the encoder rows left to right, top to bottom, then the decoder rows left to right, bottom to top. Structure from EDM2's code, sizes from its training log.",
        fontsize=9.6, color=S["ink"], family=S["font"], va="top")

img(noisy, 0.2, ROWY[64] - 0.6, 1.2, S["cin"]); txt(0.8, ROWY[64] - 0.88, "noisy picture\n64x64x3 + a constant\nchannel = 4 channels", 7.8)
line(ax, [(1.42, ROWY[64]), (EX0 - 0.02, ROWY[64])], S["cin"], 1.4)
img(red, 11.5, ROWY[64] - 0.6, 1.2, S["cout"]); txt(12.1, ROWY[64] - 0.88, "clean guess D\n64x64x3", 7.8)
txt(EX0 + 1.9, 8.55, "encoder: squeeze  (3 blocks per stage)", 10.2, "bold")
txt(DX0 + 2.4, 8.55, "decoder: expand  (4 blocks per stage)", 10.2, "bold")

for i, r in enumerate(RES):
    y = ROWY[r]; attn = r in (16, 8)
    labels = ["conv" if r == 64 else "down", "b0", "b1", "b2"]
    for j, lab in enumerate(labels):
        blk(EX0 + j * STEP, y, lab, attn=(attn and j > 0), special=(j == 0))
        if j: hop(EX0 + (j - 1) * STEP, EX0 + j * STEP, y)
    if i < 3:
        yn = ROWY[RES[i + 1]]
        xe, xs = EX0 + 3 * STEP + BW / 2, EX0 + BW / 2
        line(ax, [(xe, y - BH / 2), (xe, y - 0.8), (xs, y - 0.8), (xs, yn + BH / 2 + 0.01)], S["fixed"], 1.0, ms=8)

for r in reversed(RES):
    y = ROWY[r]; attn = r in (16, 8)
    labels = (["in0", "in1"] if r == 8 else ["up"]) + ["b0", "b1", "b2", "b3"]
    for j, lab in enumerate(labels):
        blk(DX0 + j * STEP, y, lab, attn=(attn and lab.startswith("b")) or lab == "in0", special=(lab in ("up", "in1")))
        if j: hop(DX0 + (j - 1) * STEP, DX0 + j * STEP, y)
    if r != 64:
        yn = ROWY[RES[RES.index(r) - 1]]
        xe, xs = DX0 + (len(labels) - 1) * STEP + BW / 2, DX0 + BW / 2
        line(ax, [(xe, y + BH / 2), (xe, y + 0.8), (xs, y + 0.8), (xs, yn - BH / 2 - 0.01)], S["fixed"], 1.0, ms=8)
xo = DX0 + 4 * STEP
blk(xo + STEP, ROWY[64], "out\nconv", special=True)
hop(xo, xo + STEP, ROWY[64])
line(ax, [(xo + STEP + BW + 0.01, ROWY[64]), (11.45, ROWY[64])], S["cout"], 1.4)

for r in RES:
    y = ROWY[r]
    line(ax, [(EX0 + 3 * STEP + BW + 0.05, y + 0.45), (DX0 - 0.05, y + 0.45)], S["fixed"], 1.3)
    txt(5.6, y + 0.58, "4 skips", 7.8, color=S["fixed"])
    txt(5.6, y - 0.02, f"{r} x {r}\n{CH[r]} ch", 9, "bold")
    txt(5.6, y - 0.4, f"{w[('enc', r)]/1e6:.1f} M | {w[('dec', r)]/1e6:.1f} M", 7.6, color=S["fixed"])
line(ax, [(EX0 + 3 * STEP + BW + 0.05, ROWY[8] - 0.62), (DX0 - 0.05, ROWY[8] - 0.62)], S["chid"], 1.3)
txt(5.6, ROWY[8] - 0.82, "bottleneck", 8, color=S["chid"])
txt(5.6, 9.05, "weights per stage:\nencoder | decoder", 7.8, color=S["fixed"])
ax.text(0.2, 1.85, "A = self-attention: in the blocks at 16 x 16 and 8 x 8, and in the first bottleneck block (in0). 'down' and 'up' change the size; 'conv' is the first 3 x 3 convolution (4 to 128 channels).\nEach decoder block takes the stage's matching encoder output (a skip) joined onto its input. EDM2 keeps weights and activations at unit size instead of using group norm.",
        fontsize=8.1, color=S["fixed"], family=S["font"], va="top")

bx, bw = 12.95, 4.4
ax.add_patch(FancyBboxPatch((bx - 0.1, 2.6), bw + 0.2, 7.2, boxstyle="round,pad=0.02,rounding_size=0.1", lw=1.4, edgecolor=S["chid"], facecolor="#f4faf5", zorder=1))
txt(bx + bw / 2, 9.62, "one block, opened (EDM2's Block.forward)", 10.2, "bold", color=S["chid"])
steps = [("resample", "halve (down) or double (up) the size;\nonly in the 'down' and 'up' blocks"),
         ("pixel norm", "rescale each pixel's channels to unit size (encoder blocks;\na 1 x 1 conv first if the channel count changes)"),
         ("SiLU, then 3 x 3 convolution", "the residual branch starts"),
         ("multiply by (1 + conditioning)", "one number per channel, from the noise level\nand the count"),
         ("SiLU, then 3 x 3 convolution", "the residual branch ends"),
         ("sum with the block's input", "the branch counts 0.3, the input 0.7\n(a balanced sum)"),
         ("self-attention (A blocks only)", "1 x 1 conv to queries, keys, values; each pixel looks\nat every pixel; 1 x 1 conv; summed in at 0.3"),
         ("clip to -256 and 256", "keeps the activations bounded")]
y = 9.35
for i, (a, b) in enumerate(steps):
    hh = 0.72
    fc = "#cfe8d6" if "attention" in a else S["fhid"]
    ax.add_patch(FancyBboxPatch((bx, y - hh), bw, hh, boxstyle="round,pad=0.02,rounding_size=0.08", lw=1.3, edgecolor=S["chid"], facecolor=fc, zorder=3))
    txt(bx + bw / 2, y - 0.2, a, 8.6, "bold")
    txt(bx + bw / 2, y - 0.5, b, 7.2)
    if i < len(steps) - 1: line(ax, [(bx + bw / 2, y - hh - 0.005), (bx + bw / 2, y - hh - 0.095)], S["fixed"], 1.0, ms=6)
    y -= hh + 0.1
line(ax, [(11.0, 5.35), (bx - 0.12, 5.35)], S["chid"], 1.0, arrow=False, ls=":")

txt(0.2, 1.25, "the conditioning: what tells every block the noise level and the count", 9.5, "bold", ha="left")
card(ax, 0.2, 0.3, 2.45, 0.65, "noise level\n(log sigma / 4): 128 sine\nand cosine features", S, "in", 7.6)
card(ax, 2.95, 0.3, 1.7, 0.65, "linear layer\n65,536 weights", S, "hid", 7.8)
card(ax, 4.95, 0.3, 2.7, 0.65, "count k, one-hot of 3\nlinear layer, 1,536 weights\n(joint model: 6, 3,072)", S, "in", 7.6)
card(ax, 8.15, 0.3, 2.6, 0.65, "two 512-number vectors\nadded half and half,\nthen SiLU", S, "hid", 7.8)
line(ax, [(2.65, 0.62), (2.95, 0.62)], S["cin"], 1.2); line(ax, [(4.65, 0.62), (4.95, 0.62)], S["cin"], 1.2); line(ax, [(7.65, 0.62), (8.15, 0.62)], S["cin"], 1.2)
line(ax, [(10.75, 0.62), (13.9, 0.62), (13.9, 2.55)], S["chid"], 1.3)
txt(15.4, 1.4, "each block turns the 512 numbers into one\nmultiplier per channel (its own linear layer)", 8, color=S["chid"])
txt(0.2, 0.08, f"Total {total:,} weights (joint model's table; a colour expert's label layer is 1,536 weights smaller). Sources: networks_edm2.py (Block, UNet), paper1-joint-rival/edm2/log.txt. Pictures: paper1-first-lone-red, seed 20000.", 7.8, ha="left", color=S["fixed"])
fig.savefig(f"{out}/ladder-0p5-expert-unet.png", dpi=105, bbox_inches="tight", facecolor=S["bg"]); plt.close(fig)
