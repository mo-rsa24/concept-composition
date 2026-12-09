"""How labels reach a DCFM network, and how a yellow 0 is asked for. Facts: arXiv 2606.10153 section 5.1 (labels sometimes masked so the model learns each attribute's marginal; Eq. 15 writes the masked label as y masked by m) and Eq. 5 (composition at sampling).
The way a network takes its label is the usual conditional input (an embedding of the label slots): it is an input, not a classification output. The example pictures are illustrative tiles. Usage: python dcfm_label_masking.py <out_dir>
"""
import sys, textwrap, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, "make-figures")
from diagram_kit import *
out = sys.argv[1]; W = lambda s, n: "\n".join(textwrap.fill(l, n) for l in s.split("\n"))
C = {"red": "#e03131", "yellow": "#f2e600", "green": "#37b24d"}
fig, ax = plt.subplots(figsize=(17, 9.8)); ax.set_xlim(0, 17); ax.set_ylim(0, 9.8); ax.axis("off"); fig.patch.set_facecolor("#fbfaf6")
def slot(ax, x, y, s, hidden, w=0.95):
    box(ax, x, y, w, 0.5, "#adb5bd" if hidden else "#1d2433", "#e9ecef" if hidden else "white", "--" if hidden else "-", 1.6); text(ax, x + w / 2, y + 0.25, "hidden" if hidden else s, 8.6 if hidden else 10, "normal" if hidden else "bold", col="#868e96" if hidden else "#1d2433")
text(ax, 0.2, 9.4, "How the labels are shown to the network, and how you ask for a yellow 0", 19, "bold", "left")
text(ax, 0.2, 8.95, "The labels are inputs, in two slots (digit, colour). In training a slot is sometimes hidden. No logits: what comes out is always a picture-shaped velocity.", 11.5, ha="left")
# training
text(ax, 4.0, 8.4, "1. Training: the picture stays whole, the label is sometimes hidden", 11.5, "bold", col="#1c5fd6")
rows = [("0", "red", False, False, "both labels shown"), ("0", "green", False, True, "colour hidden: it is still a green 0"), ("2", "red", True, False, "digit hidden"), ("3", "yellow", True, True, "no label at all")]
text(ax, 2.6, 7.95, "the real picture", 9, col="#6b7686"); text(ax, 4.9, 7.95, "what the network is told", 9, col="#6b7686")
for i, (d, c, hd, hc, note) in enumerate(rows):
    y = 6.75 - i * 1.45; digit_tile(ax, 2.0, y, d, C[c], 1.0)
    arrow(ax, (3.2, y + 0.5), (3.85, y + 0.5), "#6a5acd", 2.2, 11); slot(ax, 4.0, y + 0.55, d, hd); slot(ax, 5.1, y + 0.55, c, hc)
    text(ax, 4.0, y + 0.2, note, 7.8, ha="left", col="#6b7686")
text(ax, 0.3, 4.5, "slots:\ndigit | colour", 8.8, ha="left", col="#6b7686")
network(ax, 6.6, 4.7, 1.3, 1.1); flame(ax, 7.95, 5.75, 0.14); arrow(ax, (6.3, 5.25), (6.55, 5.25), "#6a5acd", 2.2, 10)
box(ax, 6.2, 2.9, 1.9, 1.1, "#2b8a3e", "#e7f5ea"); text(ax, 7.15, 3.45, "target: the true\nvelocity of that\nsame picture", 8.4)
text(ax, 7.2, 4.4, "output: a velocity", 8.6, col="#4c4f9c")
text(ax, 0.3, 1.9, W("With the colour slot hidden the network still learns from a green 0, but is not told it is green. So for 'digit 0, colour hidden' it can only learn the direction that suits a 0 of any colour. That is what the paper means by learning each attribute on its own.", 80), 8.8, ha="left")
# inference
box(ax, 8.6, 1.3, 8.1, 7.1, "#2b8a3e", "#f4fbf5"); text(ax, 12.65, 8.15, "2. Asking for a yellow 0: three calls on the same noisy picture", 11.5, "bold", col="#2b8a3e")
calls = [("hidden", "hidden", "the plain direction", "v(x)", 6.9), ("0", "hidden", "the digit-0 direction", "v(x, 0)", 5.5), ("hidden", "yellow", "the yellow direction", "v(x, yellow)", 4.1)]
for dh, ch, lab, sym, y in calls:
    network(ax, 9.0, y, 1.2, 0.9); slot(ax, 10.6, y + 0.4, dh, dh == "hidden", 0.9); slot(ax, 11.6, y + 0.4, ch, ch == "hidden", 0.9)
    arrow(ax, (12.7, y + 0.5), (13.4, y + 0.5), "#6a5acd", 2.2, 11); box(ax, 13.5, y + 0.15, 3.0, 0.7, "#4c4f9c", "#e5e8ff"); text(ax, 15.0, y + 0.5, lab, 9.4)
text(ax, 10.6, 3.85, "digit slot | colour slot", 8.4, ha="left", col="#6b7686")
box(ax, 9.0, 1.55, 7.5, 1.85, "#2b8a3e", "white"); text(ax, 12.75, 3.05, "combine (Eq. 5, weights 1)", 10, "bold", col="#2b8a3e")
text(ax, 12.75, 2.4, r"$\hat v = v(x)+[v(x,0)-v(x)]+[v(x,\mathrm{yellow})-v(x)]$", 13)
text(ax, 12.75, 1.85, "= one small step toward a yellow 0; repeat from noise", 9.2)
box(ax, 0.3, 0.1, 16.4, 0.9, "#1d2433", "white")
text(ax, 0.5, 0.55, "Whether DCFM samples through these three calls is not stated in the paper (it gives this rule for novel combinations, and says A is a mixture of experts, B one student).\nNo network is ever shown 'yellow 0' as a whole, because nobody has one.", 9.0, ha="left")
fig.savefig(f"{out}/dcfm-label-masking.png", dpi=100, bbox_inches="tight", facecolor="#fbfaf6"); plt.close(fig)
