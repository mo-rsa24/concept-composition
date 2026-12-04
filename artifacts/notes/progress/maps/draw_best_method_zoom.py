"""Paper 1's best method in three zoom levels: the whole method, one denoising call, the correction network.
Every number is read from the code (paper1_interaction.py, paper1_layout_repair.py, paper1_best_sampler.py) or from the run's
train.json (paper1-methodA-joint4-w192-u48k-centre) and supervisor.md (P1-bt, P1-bw)."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
F = "monospace"
fig, ax = plt.subplots(figsize=(19, 14)); ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")
COL = {"in": ("#eaf1ff", "#3b6fc4"), "proc": ("#ffffff", "#222222"), "frozen": ("#eeeeee", "#666666"),
       "learn": ("#ffe8d1", "#d46b08"), "out": ("#e3f5e3", "#1b7a1b"), "side": ("#f6f0ff", "#7a4fc4")}
def box(x, y, w, h, title, body="", kind="proc", fs=9.5, dashed=False):
    f, e = COL[kind]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25", fc=f, ec=e, lw=2.2, ls="--" if dashed else "-"))
    ax.text(x + w/2, y + h - 0.9, title, ha="center", va="top", fontsize=fs + 0.5, weight="bold", family=F)
    if body: ax.text(x + w/2, y + h - 3.0, body, ha="center", va="top", fontsize=fs - 0.6, family=F, linespacing=1.35)
def arrow(x1, y1, x2, y2, label="", c="#222222", ls="-", rad=0.0, fs=8.5, ly=1.0):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=16, color=c, lw=1.8, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}"))
    if label: ax.text((x1 + x2)/2, (y1 + y2)/2 + ly, label, ha="center", fontsize=fs, family=F, color=c)
def band(y, h, title, sub):
    ax.add_patch(FancyBboxPatch((0.5, y), 99, h, boxstyle="round,pad=0.2", fc="none", ec="#bbbbbb", lw=1.2))
    ax.text(1.5, y + h - 1.2, title, fontsize=13, weight="bold", family=F, va="top")
    ax.text(1.5, y + h - 3.6, sub, fontsize=9.5, family=F, va="top", color="#444444")

ax.text(1, 99.3, "Paper 1, best method: centre-head correction + layout repair, best of 4 picked by the accurate counter", fontsize=15, weight="bold", family=F, va="top")
ax.text(1, 96.6, "626 test cases with touching objects: both counts right 585 (blind), touching 576 (pixel rule); seeds 1 and 2 touching 540 and 533, joint model 502", fontsize=10, family=F, va="top", color="#333333")

# ---------------- zoom 1: the whole method ----------------
band(66, 28.5, "Zoom 1: the whole method", "input, process, output; boxes marked 'zoom 2' open below")
y = 69
box(2, y, 13, 18, "INPUT", "asked count k\n(1 to 3 red,\nas many blue)\n\nstarting noise\n64 x 64 x 3,\none seed", "in")
box(19, y, 15, 18, "Sampler", "32 Heun steps,\nsigma 80 to 0\n\nevery step calls\nthe composed\ndenoiser\n(zoom 2)", "proc")
box(38, y, 17, 18, "Layout repair, step 14", "look ahead 4 steps,\ncount blobs per colour\ntoo few: paste a copy\ntoo many: blank smallest\nhold edited pixels\nfor 8 steps", "proc")
box(59, y, 13, 18, "x 4 tries", "seeds s, s + 1M,\ns + 2M, s + 3M\n\n266 network\nevaluations\nper picture\nin all", "proc")
box(75.5, y, 11.5, 18, "Counter", "accurate counter,\na small U-Net:\npicture to red\nand blue centre\nmaps; count peaks\nkeep first try\nreading (k, k)", "side")
box(90, y, 8.5, 18, "OUTPUT", "one 64 x 64\npicture\n\n585 / 626\ncounts right\n576 / 626\ntouching", "out")
for a, b in [(15, 19), (34, 38), (55, 59), (72, 75.5), (87, 90)]: arrow(a + 0.3, y + 9, b - 0.3, y + 9)
ax.text(46.5, y - 1.6, "the repair is the main source of extra objects: 38 of 51 too-many cases are its pasted copy", ha="center", fontsize=8.5, family=F, color="#b42318")
ax.text(81.2, y - 1.6, "0.94 agreement with blind reviewers", ha="center", fontsize=8.5, family=F, color="#7a4fc4")

# ---------------- zoom 2: one denoising call ----------------
band(34, 30.5, "Zoom 2: one call of the composed denoiser (inside every sampler step)", "three frozen experts that never saw each other, plus the one trained piece; 5 network calls per call")
y = 39
box(2, y + 4, 11, 13, "INPUT", "noisy picture x\nnoise level sigma\ncount k", "in")
box(17, y + 13.5, 15, 6.5, "Red expert", "EDM2-xs, frozen, told k", "frozen")
box(17, y + 5.5, 15, 6.5, "Blue expert", "EDM2-xs, frozen, told k", "frozen")
box(17, y - 2.5, 15, 6.5, "Empty-scene expert", "EDM2-xs, frozen, no count", "frozen")
box(37, y + 4, 16, 13, "Plain sum", "D_red + D_blue\n- D_empty\n\nmerges touching\nobjects into purple", "proc")
box(57, y + 4, 15, 13, "Correction delta", "reads x and all three\nguesses; outputs a\n3-channel fix\n(zoom 3)", "learn")
box(76, y + 4, 9, 13, "+", "D_new =\nplain sum\n+ delta", "proc", fs=11)
box(89, y + 4, 9.5, 13, "OUTPUT", "D_new: guess\nof the clean\npicture", "out")
for yy in (y + 16.7, y + 8.7, y + 0.7): arrow(13.3, y + 10.5, 16.7, yy)
for yy in (y + 16.7, y + 8.7, y + 0.7): arrow(32.3, yy, 36.7, y + 10.5)
arrow(53.3, y + 10.5, 56.7, y + 10.5); arrow(72.3, y + 10.5, 75.7, y + 10.5); arrow(85.3, y + 10.5, 88.7, y + 10.5)
arrow(44.5, y + 3.8, 80.5, y + 3.8, "plain sum also goes straight to +", c="#666666", rad=0.25, ly=-3.5)
ax.text(66, y - 3.4, "applied twice per call: the second pass reads D_red + c/2, D_blue + c/2 (c = the first fix)", ha="center", fontsize=8.5, family=F, color="#d46b08")

# ---------------- zoom 3: the correction network ----------------
band(-1.5, 34, "Zoom 3: the correction network delta (the only thing trained: 9,935,939 weights)", "a small U-Net trained by denoising on 6,546 joint scenes (728 held out); batch 64, Adam 2e-4, best at update 21,750")
y = 4.5
box(2, y + 7, 12, 13, "INPUT", "12 channels\n64 x 64:\nscaled x,\nD_red, D_blue,\nD_empty", "in")
box(16.5, y + 7, 9, 13, "conv 3x3", "12 to 192\nchannels", "learn")
box(28, y + 7, 10, 13, "2 res blocks", "192 ch\n64 x 64\n(GroupNorm,\nSiLU, conv)", "learn")
box(40.5, y + 3, 10, 9.5, "2 res blocks", "384 ch\n32 x 32\n(after 2x2\naverage pool)", "learn")
box(53, y + 7, 10, 13, "2 res blocks", "upsample +\nskip join:\n576 to 192 ch\n64 x 64", "learn")
box(65.5, y + 7, 10, 13, "conv 3x3", "192 to 3 ch\nstarts at zero,\nso delta = 0\nbefore training", "learn")
box(78, y + 7, 8, 13, "x c_out", "scaled by\nnoise level\n(as EDM2)", "proc")
box(89, y + 7, 9.5, 13, "OUTPUT", "delta:\n3 x 64 x 64\nfix added to\nthe plain sum", "out")
arrow(14.3, y + 13.5, 16.2, y + 13.5); arrow(25.8, y + 13.5, 27.7, y + 13.5); arrow(38.3, y + 11, 40.2, y + 9)
arrow(50.8, y + 9, 52.7, y + 11); arrow(63.3, y + 13.5, 65.2, y + 13.5); arrow(75.8, y + 13.5, 77.7, y + 13.5); arrow(86.3, y + 13.5, 88.7, y + 13.5)
arrow(33, y + 20.4, 58, y + 20.4, "skip connection", c="#666666", rad=-0.04, ly=1.4)
box(16.5, y - 4.5, 21.5, 7.5, "Conditioning", "log(sigma)/4 as 32 sin/cos + count one-hot\nto 256 values: scale and shift every block", "side", fs=8.5)
box(53, y - 4.5, 22.5, 7.5, "Centre head (training only)", "1x1 conv 192 to 2 maps: red and blue\nobject centres; loss weight 10", "side", fs=8.5, dashed=True)
arrow(58, y + 6.7, 62, y + 3.2, c="#7a4fc4", ls="--")
ax.text(44, y + 15.5, "each output pixel sees\na 38 x 38 pixel window;\nno attention", ha="center", fontsize=8.2, family=F, color="#444444")

for k, (lab, kind) in enumerate([("input", "in"), ("frozen expert", "frozen"), ("trained (delta)", "learn"), ("helper network", "side"), ("output", "out")]):
    f, e = COL[kind]; x = 2 + k * 15
    ax.add_patch(FancyBboxPatch((x, -5.3), 2.2, 1.6, boxstyle="round,pad=0.1", fc=f, ec=e, lw=1.8))
    ax.text(x + 3, -4.5, lab, fontsize=9, family=F, va="center")
ax.set_ylim(-6.5, 100)
fig.savefig("paper1-best-method-zoom.png", dpi=120, bbox_inches="tight", facecolor="white")
print("ok")
