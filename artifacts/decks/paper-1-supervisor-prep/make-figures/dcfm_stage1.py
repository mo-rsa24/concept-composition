"""DCFM Stage I, one client, picture-first. Paper: arXiv 2606.10153 section 5.1: Eq. 9 flow-matching loss with ground-truth velocity x1 - x0, Eq. 5 composition with weights 1, Eqs. 7 and 10 independence penalty, Eq. 11 total.
Digit tiles are illustrative of the kind of data (Coloured MNIST), not samples from the paper. Usage: python dcfm_stage1.py <out_dir>
"""
import sys, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, "make-figures")
from diagram_kit import *
out = sys.argv[1]
fig, ax = plt.subplots(figsize=(17, 9.6)); ax.set_xlim(0, 17); ax.set_ylim(0, 9.6); ax.axis("off"); fig.patch.set_facecolor("#fbfaf6")
text(ax, 0.2, 9.2, "DCFM Stage I: one client trains on its own data", 19, "bold", "left")
text(ax, 0.2, 8.75, "Every client does this first, on its own silo, and shares nothing but the trained model afterwards.", 12, ha="left")
# pipeline
text(ax, 1.6, 8.15, "1. Data in", 12.5, "bold", col="#1c5fd6"); text(ax, 6.2, 8.15, "2. Network", 12.5, "bold", col="#1c5fd6"); text(ax, 10.2, 8.15, "3. Output", 12.5, "bold", col="#1c5fd6"); text(ax, 14.4, 8.15, "4. Ground truth", 12.5, "bold", col="#1c5fd6")
cylinder(ax, 0.4, 6.35, 1.0, 1.3, label="D_a"); text(ax, 0.9, 6.05, "client a's silo", 10)
for i, (d, c) in enumerate((("5", "#f06595"), ("9", "#fcc419"), ("6", "#22b8cf"))): digit_tile(ax, 1.7 + i * 0.62, 6.9, d, c)
text(ax, 2.65, 6.55, "a few digit-colour pairs only\n(illustrative)", 8.8, col="#6b7686")
text(ax, 1.6, 5.2, "each example: a noisy picture x_t,\nthe time t, and its labels y.\nEvery image has both labels;\nthe silo lacks pairs, not labels.\n(labels are sometimes masked)", 9.0)
arrow(ax, (3.9, 7.0), (4.7, 7.0), "#6a5acd", 3.5)
network(ax, 4.9, 6.2, 2.4, 1.6); flame(ax, 7.5, 7.7); text(ax, 6.1, 5.85, "flow-matching network v(x_t, t, y)\ntrainable (the flame)", 9.6)
arrow(ax, (7.7, 7.0), (8.6, 7.0), "#6a5acd", 3.5)
box(ax, 8.7, 6.3, 3.1, 1.4, "#4c4f9c", "#e5e8ff"); text(ax, 10.25, 7.0, "a velocity:\nwhich way, and how fast,\nto move the noisy picture", 10)
box(ax, 12.8, 6.3, 3.9, 1.4, "#2b8a3e", "#e7f5ea"); text(ax, 14.75, 7.0, "the true velocity of a straight path\nfrom noise x0 to the real image x1:\nx1 - x0   (Eq. 9)", 10)
# two losses
text(ax, 0.2, 4.45, "5. Two checks make up the loss (Eq. 11):  L = L_FM + lambda * L_CI", 13, "bold", "left", "#1c5fd6")
box(ax, 0.3, 1.9, 7.9, 2.15, "#2b8a3e", "#f4fbf5"); text(ax, 0.5, 3.75, "Check 1: match the true velocity   (Eq. 9)", 11, "bold", "left", "#2b8a3e")
box(ax, 0.6, 2.2, 3.1, 0.9, "#4c4f9c", "#e5e8ff"); text(ax, 2.15, 2.65, r"$v_\theta(x_t,y)$", 15); text(ax, 4.0, 2.65, "-", 20); box(ax, 4.3, 2.2, 2.3, 0.9, "#2b8a3e", "#e7f5ea"); text(ax, 5.45, 2.65, r"$x_1-x_0$", 15); text(ax, 7.2, 2.65, r"squared", 10.5)
text(ax, 4.0, 3.45, "the network's velocity, minus the true one", 9.4, col="#6b7686")
box(ax, 8.6, 1.9, 8.1, 2.15, "#d9480f", "#fff7ef"); text(ax, 8.8, 3.75, "Check 2: the independence penalty   (Eqs. 5, 7, 10)", 11, "bold", "left", "#d9480f")
box(ax, 8.9, 2.2, 2.7, 0.9, "#4c4f9c", "#e5e8ff"); text(ax, 10.25, 2.65, r"$v_\theta(x_t,y_1,y_2)$", 13); text(ax, 11.85, 2.65, "-", 20)
box(ax, 12.1, 2.2, 4.4, 0.9, "#d9480f", "#ffe8cc"); text(ax, 14.3, 2.65, r"$v_\theta(x_t,y_1)+v_\theta(x_t,y_2)-v_\theta(x_t)$", 12)
text(ax, 12.7, 3.45, "the joint guess (from this same network), minus the sum of the single-attribute guesses", 9.4, col="#6b7686")
text(ax, 0.3, 1.5, "In plain words: the network must get the right direction, and its guess for two attributes together must equal the sum of its guesses for each alone. lambda sets how hard the second check pushes.", 10.2, ha="left")
box(ax, 0.3, 0.15, 16.4, 1.1, "#1d2433", "white"); text(ax, 0.5, 1.02, "Moving parts", 10.5, "bold", "left", "#1c5fd6")
text(ax, 0.5, 0.45, "Networks trained: 1 per client, all trainable.   Frozen: none.   Distillation: none.\nTricks: masked labels (so it also learns each attribute alone) and the penalty weight lambda.", 9.4, ha="left")
fig.savefig(f"{out}/dcfm-stage1.png", dpi=100, bbox_inches="tight", facecolor="#fbfaf6"); plt.close(fig)
