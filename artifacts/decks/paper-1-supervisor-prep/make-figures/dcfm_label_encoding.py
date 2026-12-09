"""How a label slot can reach a network. Paper (arXiv 2606.10153 section 5.1, Eqs. 8 and 9): a masking vector m is drawn each time; the masked attribute vector is y masked by m, where an attribute is replaced by a null token when its mask entry is 0.
Mask probabilities: all attributes shown (pi_full), exactly one attribute shown (pi_marg split evenly), none shown (pi_uncond). The paper does not say how a label is turned into numbers for the network (no mention of an embedding or a one-hot code in the text read);
the right-hand panel shows the usual way (an index into a learned table, with the null token as an extra row, added to the time embedding) and is marked as typical practice, not stated by DCFM. Usage: python dcfm_label_encoding.py <out_dir>
"""
import sys, textwrap, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, "make-figures")
from diagram_kit import *
out = sys.argv[1]; W = lambda s, n: "\n".join(textwrap.fill(l, n) for l in s.split("\n"))
fig, ax = plt.subplots(figsize=(17, 9.0)); ax.set_xlim(0, 17); ax.set_ylim(0, 9.0); ax.axis("off"); fig.patch.set_facecolor("#fbfaf6")
text(ax, 0.2, 8.6, "The label slots: what the paper says, and the usual way they reach a network", 19, "bold", "left")
text(ax, 0.2, 8.15, "Left: the paper's own rule for which slots are hidden (Eq. 8). Right: how a slot is usually turned into numbers. The paper does not say; this part is typical practice.", 11.5, ha="left")
# left
text(ax, 4.0, 7.55, "1. Each training step draws a mask (the paper's Eq. 8)", 12, "bold", col="#1c5fd6")
rows = [("both shown", "0", "red", "pi_full"), ("only the digit shown", "0", None, "pi_marg x 1/2"), ("only the colour shown", None, "red", "pi_marg x 1/2"), ("nothing shown", None, None, "pi_uncond")]
for i, (lab, d, c, p) in enumerate(rows):
    y = 6.5 - i * 1.15; text(ax, 0.3, y + 0.25, lab, 9.6, "bold", "left")
    for j, v in enumerate((d, c)):
        hid = v is None; box(ax, 3.6 + j * 1.15, y, 1.05, 0.5, "#adb5bd" if hid else "#1d2433", "#e9ecef" if hid else "white", "--" if hid else "-", 1.6); text(ax, 4.125 + j * 1.15, y + 0.25, "null" if hid else v, 9 if hid else 10.5, "normal" if hid else "bold", col="#868e96" if hid else "#1d2433")
    text(ax, 6.2, y + 0.25, "chosen with weight " + p, 8.8, ha="left", col="#6b7686")
text(ax, 0.3, 1.75, W("A hidden slot is replaced by a special null token (the paper's empty set symbol). The weights pi_full, pi_marg and pi_uncond add up to 1. The loss (Eq. 9) is the squared difference between the network's velocity for the masked labels and the true velocity of the same picture.", 76), 9.2, ha="left")
# right
box(ax, 9.0, 1.4, 7.7, 6.3, "#6b7686", "#f1f3f5"); text(ax, 12.85, 7.4, "2. The usual way (typical; not stated by DCFM)", 11.5, "bold", col="#6b7686")
for k, (slotname, val) in enumerate((("digit slot", "0"), ("colour slot", "yellow"))):
    y = 6.2 - k * 1.7; text(ax, 9.3, y + 0.95, slotname, 9.6, "bold", "left"); box(ax, 9.3, y, 1.1, 0.5, "#1d2433", "white"); text(ax, 9.85, y + 0.25, val, 10, "bold")
    arrow(ax, (10.5, y + 0.25), (11.1, y + 0.25), "#6a5acd", 2.4, 11)
    box(ax, 11.2, y - 0.55, 2.2, 1.6, "#4c4f9c", "#e5e8ff"); text(ax, 12.3, y + 0.75, "a table of rows", 8.8, "bold"); text(ax, 12.3, y + 0.3, "one row per value,\nplus one for null", 8.2); text(ax, 12.3, y - 0.3, "pick the row", 8.2, col="#4c4f9c")
    arrow(ax, (13.5, y + 0.25), (14.1, y + 0.25), "#6a5acd", 2.4, 11); box(ax, 14.2, y, 2.3, 0.55, "#2b8a3e", "#e7f5ea"); text(ax, 15.35, y + 0.27, "a list of numbers", 8.8)
text(ax, 12.85, 3.15, W("The two lists are joined with the time's list and fed into the network's blocks, so every block knows the time and which labels are shown.", 56), 9.2)
text(ax, 12.85, 2.2, W("A one-hot code is the same idea without the learned table: one number per possible value, a single 1. A learned table is the common choice for networks of this kind.", 56), 8.8, col="#6b7686")
box(ax, 0.3, 0.1, 16.4, 1.05, "#1d2433", "white"); text(ax, 0.5, 0.82, "Not logits", 10, "bold", "left", "#1c5fd6")
text(ax, 0.5, 0.4, "These numbers go in. What comes out is a picture-shaped velocity. Nothing predicts a class. The labels only tell the network which direction to compute.", 9.4, ha="left")
fig.savefig(f"{out}/dcfm-label-encoding.png", dpi=100, bbox_inches="tight", facecolor="#fbfaf6"); plt.close(fig)
