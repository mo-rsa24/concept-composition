"""DCFM against our method. Differences from the DCFM note's table (what is composed, what may pass between data holders, what is trained after the experts, the assumption about the attributes).
Comparison status from facts-new-work.md: D44 (Coloured MNIST) lost, both right 0.596 against 0.987 for the joint model and 0.380 for the plain sum; D44b, D44c running; D46 CelebA running; D47 waiting; D45 X-ray written, not approved.
DCFM has no public code. Pictures: real renders for ours; a digit tile is illustrative for DCFM's Coloured MNIST. Usage: python dcfm_vs_ours.py <out_dir>
"""
import sys, textwrap, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
sys.path.insert(0, "make-figures")
from diagram_kit import *
out = sys.argv[1]; P = "/datasets/mmolefe/poe_repair_min/paper1/"
def load(rel): return np.asarray(Image.open(P + rel).convert("RGB")) / 255.0
red = load("paper1-first-lone-red/count-2/020000.png"); blue = load("paper1-first-lone-blue/count-2/020000.png"); joint = load("paper1-d13-pick/both/best-of-4/count-2/020000.png")
fig, ax = plt.subplots(figsize=(17, 10.4)); ax.set_xlim(0, 17); ax.set_ylim(0, 10.4); ax.axis("off"); fig.patch.set_facecolor("#fbfaf6")
W = lambda s, n: "\n".join(textwrap.fill(l, n) for l in s.split("\n"))
def img(a, x, y, w): ax.imshow(a, extent=(x, x + w, y, y + w), zorder=3, interpolation="nearest"); ax.add_patch(plt.Rectangle((x, y), w, w, fill=False, ec="#6b7686", lw=1.6, zorder=4))
text(ax, 0.2, 10.0, "DCFM and our method: the same goal, a different problem", 19, "bold", "left")
text(ax, 0.2, 9.55, "Both build what no single model saw by combining separately learned models. What they combine, and what happens to the interaction, differ.", 12, ha="left")
# DCFM panel
box(ax, 0.3, 5.5, 8.0, 3.6, "#b45309", "#fff7ee"); text(ax, 4.3, 8.8, "DCFM: attributes of one image", 12.5, "bold", col="#b45309")
digit_tile(ax, 0.8, 6.3, "4", "#e03131", 1.6); text(ax, 1.6, 5.95, "one digit with one colour", 9)
text(ax, 2.9, 7.1, "digit  +  colour\nare two attributes\nof the same object", 10, ha="left")
text(ax, 0.6, 5.7, "", 8)
text(ax, 4.9, 7.55, W("It pushes the interaction between attributes toward zero with a penalty, so the joint guess equals the sum of the single-attribute guesses.", 34), 9.4, ha="left")
text(ax, 4.9, 6.2, W("Holders may exchange trained models; the experts are retrained (A) or a new student is trained (B).", 34), 9.4, ha="left")
# ours panel
box(ax, 8.7, 5.5, 8.0, 3.6, "#2b8a3e", "#f4fbf5"); text(ax, 12.7, 8.8, "Ours: separate objects that touch", 12.5, "bold", col="#2b8a3e")
img(red, 9.0, 6.4, 1.1); text(ax, 9.55, 6.1, "red expert", 8.6); img(blue, 10.3, 6.4, 1.1); text(ax, 10.85, 6.1, "blue expert", 8.6); img(joint, 11.9, 6.4, 1.1); text(ax, 12.45, 6.1, "together, touching", 8.6)
text(ax, 11.6, 7.7, "+", 22); 
text(ax, 13.4, 7.5, W("It learns the interaction: a small correction reads each expert's output and adds what the plain sum misses.", 32), 9.4, ha="left")
text(ax, 13.4, 6.2, W("The experts stay frozen; only the 9.9 million weight correction is trained.", 32), 9.4, ha="left")
# differences
text(ax, 0.2, 5.1, "The four differences", 12.5, "bold", "left", "#1c5fd6")
rows = [("What is composed", "attributes of one image: a digit and its colour, diseases on one X-ray", "separate objects in one picture"),
        ("What happens to the interaction", "pushed toward zero by a penalty (their assumption: attributes are conditionally independent)", "learned and kept: for example one object hiding or shading another"),
        ("What is trained after the experts", "the experts again (DCFM-A) or a whole new student (DCFM-B)", "a small correction; the experts stay frozen"),
        ("What may pass between data holders", "the trained models, 1 to 3 times (A) or up and back once (B)", "nothing: two finished experts and samples from them")]
for i, (a, b, c) in enumerate(rows):
    y = 4.35 - i * 0.78
    text(ax, 0.3, y, W(a, 26), 9.8, "bold", "left"); text(ax, 5.0, y, W(b, 56), 9.0, ha="left", col="#b45309"); text(ax, 11.0, y, W(c, 50), 9.0, ha="left", col="#2b8a3e")
text(ax, 5.0, 4.95, "DCFM", 10.5, "bold", "left", "#b45309"); text(ax, 11.0, 4.95, "Ours", 10.5, "bold", "left", "#2b8a3e"); ax.plot([0.3, 16.7], [4.75, 4.75], color="#adb5bd", lw=1)
# status
box(ax, 0.3, 0.1, 16.4, 1.15, "#1d2433", "white")
text(ax, 0.5, 1.0, "Like for like was run, and lost. DCFM has no public code, so we ran our method in their setup and compare with their printed numbers.", 10.2, "bold", "left", "#1c5fd6")
text(ax, 0.5, 0.5, "Run and lost (both attributes right, ours / joint model): Coloured MNIST 0.596 / 0.987; with the best recipe 0.853 / 0.994; CoInD's harder split 0.280 / 0.848; CelebA 0.189 / 0.814.\nShapes3D: waiting on a download approval.  X-ray: written, not approved.  Statuses as of 9 December.", 8.6, ha="left")
fig.savefig(f"{out}/dcfm-vs-ours.png", dpi=100, bbox_inches="tight", facecolor="#fbfaf6"); plt.close(fig)
