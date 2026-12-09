"""What goes in and what comes out of a DCFM network, with real tensors. Input: a noisy 28 x 28 x 3 picture (paper: Coloured MNIST images are in R^(28x28x3)), the time t (one number) and the label slots.
Output: a velocity of exactly the input's shape. The ground truth for a linear path is x1 - x0 (arXiv 2606.10153, Eq. 9). The digit is a real MNIST training image (/datasets/mmolefe/raw/mnist), coloured yellow here; the noise is drawn with a fixed seed;
every picture below is computed with numpy, no network is run. Path convention x_t = (1 - t) x0 + t x1 (noise at t = 0, data at t = 1). Usage: python dcfm_shapes.py <out_dir>
"""
import sys, struct, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
sys.path.insert(0, "make-figures")
from diagram_kit import network, flame
out = sys.argv[1]
def idx(path):
    with open(path, "rb") as f: _, n, h, w = struct.unpack(">IIII", f.read(16)); return np.frombuffer(f.read(), np.uint8).reshape(n, h, w)
imgs = idx("/datasets/mmolefe/raw/mnist/train-images-idx3-ubyte"); labs = np.frombuffer(open("/datasets/mmolefe/raw/mnist/train-labels-idx1-ubyte", "rb").read()[8:], np.uint8)
i0 = int(np.where(labs == 0)[0][0]); g = imgs[i0] / 255.0
x1 = 2 * (g[..., None] * np.array([1.0, 0.92, 0.0])) - 1           # yellow 0 in [-1, 1], 28 x 28 x 3
rng = np.random.default_rng(3); x0 = rng.standard_normal(x1.shape)   # noise
t = 0.5; xt = (1 - t) * x0 + t * x1; u = x1 - x0
disp = lambda a: np.clip((a + 1) / 2, 0, 1)
sgn = lambda a: np.clip(0.5 + 0.5 * a / np.abs(a).max(), 0, 1)
fig = plt.figure(figsize=(17, 10.4)); fig.patch.set_facecolor("#fbfaf6"); bg = fig.add_axes([0, 0, 1, 1]); bg.set_xlim(0, 17); bg.set_ylim(0, 10.4); bg.axis("off")
T = lambda x, y, s, size=10.5, wt="normal", ha="center", col="#1d2433": bg.text(x, y, s, ha=ha, va="center", fontsize=size, weight=wt, color=col, linespacing=1.35)
def pic(x, y, w, a, ec="#6b7686"):
    ax = fig.add_axes([x / 17, y / 10.4, w / 17, w / 10.4]); ax.imshow(a, interpolation="nearest"); ax.set_xticks([]); ax.set_yticks([]); [s.set_edgecolor(ec) for s in ax.spines.values()]; [s.set_linewidth(1.8) for s in ax.spines.values()]
def arr(p, q, c="#6a5acd", lw=3): bg.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=15, lw=lw, color=c, zorder=5))
T(0.2, 10.0, "What goes in and what comes out: the output has the same shape as the picture", 19, "bold", "left")
T(0.2, 9.55, "Real tensors for a Coloured MNIST picture (28 by 28 pixels, 3 colour channels). Computed here with numpy; no network is run.", 11.5, ha="left")
# row 1
T(1.55, 8.9, "goes in: the noisy picture", 11.5, "bold", col="#1c5fd6"); pic(0.5, 6.65, 2.1, disp(xt), "#4c4f9c"); T(1.55, 6.35, "28 x 28 x 3", 10, "bold"); T(1.55, 6.0, "picture at time t = 0.5:\nhalf noise, half yellow 0", 8.6, col="#6b7686")
T(4.5, 8.9, "also goes in", 11.5, "bold", col="#1c5fd6")
bg.add_patch(FancyBboxPatch((3.7, 7.65), 1.6, 0.6, boxstyle="round,pad=0.02,rounding_size=0.1", fc="white", ec="#1d2433", lw=1.8)); T(4.5, 7.95, "t = 0.5", 11, "bold"); T(4.5, 7.4, "the time: one number", 8.4, col="#6b7686")
bg.add_patch(FancyBboxPatch((3.7, 6.5), 0.75, 0.5, boxstyle="round,pad=0.02,rounding_size=0.1", fc="white", ec="#1d2433", lw=1.6)); T(4.07, 6.75, "0", 10.5, "bold"); bg.add_patch(FancyBboxPatch((4.55, 6.5), 0.75, 0.5, boxstyle="round,pad=0.02,rounding_size=0.1", fc="#e9ecef", ec="#adb5bd", ls="--", lw=1.6)); T(4.92, 6.75, "hidden", 8.6, col="#868e96")
T(4.5, 6.2, "the label slots: a few numbers", 8.4, col="#6b7686")
arr((5.6, 7.6), (6.5, 7.6)); network(bg, 6.7, 7.0, 1.9, 1.3); flame(bg, 8.75, 8.35, 0.15); T(7.65, 6.65, "the network", 10, "bold"); T(7.65, 6.3, "inputs: those three things", 8.4, col="#6b7686")
arr((8.9, 7.6), (9.8, 7.6)); T(12.0, 8.9, "comes out: a velocity", 11.5, "bold", col="#1c5fd6"); pic(10.9, 6.65, 2.1, sgn(u), "#4c4f9c"); T(11.95, 6.35, "28 x 28 x 3", 10, "bold"); T(11.95, 5.95, "one number per pixel per channel: how that value\nshould change. Drawn here with the true velocity as\na stand-in; a trained network's output has this shape.", 8.0, col="#6b7686")
bg.add_patch(FancyBboxPatch((13.6, 6.0), 3.2, 2.7, boxstyle="round,pad=0.02,rounding_size=0.1", fc="#fff1da", ec="#b45309", lw=2)); T(15.2, 8.3, "Same shape in and out", 10.8, "bold", col="#b45309")
T(15.2, 7.1, "The velocity is an image-sized\nsheet of numbers, not a few\nnumbers and not a class score.\n\nThe picture is shown here with\ngrey meaning 'no change'.", 8.8)
# row 2: ground truth
T(0.2, 5.55, "Where the ground truth comes from: exact arithmetic, no network", 12.5, "bold", "left", "#1c5fd6")
labels = [("x0: noise", disp(x0 * 0.5), "28 x 28 x 3"), ("x1: the real picture", disp(x1), "28 x 28 x 3"), ("u = x1 - x0: the true velocity", sgn(u), "28 x 28 x 3"), ("one step: x_t + 0.25 u", disp(xt + 0.25 * u), "28 x 28 x 3")]
for k, (lab, a, sh) in enumerate(labels):
    x = 0.5 + k * 3.2; pic(x, 2.75, 1.9, a, "#2b8a3e" if k == 2 else "#6b7686"); T(x + 0.95, 2.45, lab, 9.2, "bold"); T(x + 0.95, 2.15, sh, 8.4, col="#6b7686")
    if k < 3: T(x + 2.55, 3.7, ["to", "=", "->"][k] if False else ["", "", ""][k], 10)
T(2.3, 3.7, "", 10)
for x in (2.55, 5.75, 8.95): T(x + 0.1, 3.7, "-> ", 14, "bold", col="#6b7686")
T(13.3, 3.9, "The network is trained to guess the third\npicture from the first, which is why its\noutput has that shape. If it guessed\nperfectly, a step with its output gives\nthe fourth picture: closer to the digit.", 9.4, ha="left")
# row 3: table
bg.add_patch(FancyBboxPatch((0.3, 0.1), 16.4, 1.5, boxstyle="round,pad=0.02,rounding_size=0.1", fc="white", ec="#1d2433", lw=1.8))
T(0.5, 1.4, "Several things a network can output, all of the same shape as the picture (28 x 28 x 3), and meaning different things:", 10.2, "bold", "left", "#1c5fd6")
for k, (a, b) in enumerate((("noise guess", "which part of the picture is noise"), ("score", "which way makes the picture more likely"), ("clean-picture guess", "what the real picture looks like"), ("velocity (DCFM)", "how to move the picture toward the real one"))):
    T(0.5 + k * 4.1, 0.95, a, 9.6, "bold", "left", "#b45309" if k == 3 else "#1d2433"); T(0.5 + k * 4.1, 0.55, b, 8.4, ha="left", col="#6b7686")
fig.savefig(f"{out}/dcfm-shapes.png", dpi=100, facecolor="#fbfaf6"); plt.close(fig)
