"""How digit + colour works in DCFM's Coloured MNIST. Facts from arXiv 2606.10153 (read in the PDF text): each client trains one flow model conditioned on both labels, with labels sometimes masked so it also learns each attribute alone (section 5.1);
composition at sampling is Eq. 5 (unconditional velocity plus a difference per attribute); DCFM-A takes each attribute's velocity from a chosen client (routing vector, Eq. 12); DCFM-B's student copies the teachers (Eq. 15) on samples they generate.
The three clients' contents are an illustration (nobody holds yellow 0), not the paper's real assignment. The yellow 0 picture is the DCFM-A column of their Figure 5, cropped. Usage: python dcfm_digit_colour.py <out_dir>
"""
import sys, textwrap, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
sys.path.insert(0, "make-figures")
from diagram_kit import *
out = sys.argv[1]
C = {"red": "#e03131", "yellow": "#f2e600", "blue": "#339af0", "green": "#37b24d"}
fig5 = np.asarray(Image.open("figures/dcfm-fig5-novel-digits.png").convert("RGB")); y0 = fig5[28:138, 362:470]
W = lambda s, n: "\n".join(textwrap.fill(l, n) for l in s.split("\n"))
fig, ax = plt.subplots(figsize=(17, 9.4)); ax.set_xlim(0, 17); ax.set_ylim(0, 9.4); ax.axis("off"); fig.patch.set_facecolor("#fbfaf6")
text(ax, 0.2, 9.0, "How a digit and a colour are composed in DCFM (Coloured MNIST)", 19, "bold", "left")
text(ax, 0.2, 8.55, "Not one network for digits and another for colours: every client has one network that knows both labels, but each client saw only some pairs.", 12, ha="left")
# A
text(ax, 2.8, 8.0, "1. What the clients hold", 12.5, "bold", col="#1c5fd6")
clients = [[("0", "red"), ("3", "yellow"), ("4", "blue")], [("1", "red"), ("2", "yellow"), ("0", "green")], [("0", "blue"), ("1", "yellow"), ("4", "red")]]
for i, row in enumerate(clients):
    y = 6.5 - i * 1.35; text(ax, 0.3, y + 0.28, f"client {i + 1}", 10, ha="left", col="#6b7686")
    for j, (d, c) in enumerate(row): digit_tile(ax, 1.5 + j * 0.75, y, d, C[c], 0.62)
box(ax, 0.3, 2.0, 4.9, 1.45, "#adb5bd", "white", "--"); digit_tile(ax, 0.5, 2.3, "0", C["yellow"], 0.75); text(ax, 1.5, 2.9, "yellow 0: no client has it.", 10, "bold", "left"); text(ax, 1.5, 2.45, "Every digit and every colour is seen\nsomewhere, but not every pair.", 9, "normal", "left")
text(ax, 0.3, 1.55, "Illustration: the paper's real split is 10 clients,\nhalf of the 100 pairs on no client.", 8.6, ha="left", col="#6b7686")
# B
text(ax, 8.2, 8.0, "2. One network per client, labels sometimes hidden", 12.5, "bold", col="#1c5fd6")
network(ax, 5.8, 5.5, 2.0, 1.4); flame(ax, 7.95, 6.85, 0.16)
text(ax, 6.8, 5.15, "client's network (a flow model)", 9)
box(ax, 8.6, 6.0, 2.6, 0.8, "#4c4f9c", "#e5e8ff"); text(ax, 9.9, 6.4, "out: a velocity\n(picture-shaped)", 9.2); arrow(ax, (7.9, 6.2), (8.55, 6.4), "#6a5acd", 2.6, 12)
text(ax, 5.8, 4.55, "It can be asked four ways, because during training the labels\nwere sometimes hidden:", 9.2, ha="left")
asks = [("digit 0 + colour red", "pair it saw"), ("digit 0 only", "digit's own direction"), ("colour yellow only", "colour's own direction"), ("no label", "plain, unconditional direction")]
for i, (a, b) in enumerate(asks): text(ax, 5.9, 3.85 - i * 0.55, f"- {a}:  {b}", 9.2, ha="left")
text(ax, 5.8, 1.55, "Stage I ground truth: the true velocity of the real picture\nthe example came from (their Eq. 9), whichever labels are shown.", 9, ha="left", col="#2b8a3e")
# C
text(ax, 14.0, 8.0, "3. Drawing the yellow 0", 12.5, "bold", col="#1c5fd6")
box(ax, 11.6, 4.1, 5.2, 3.6, "#2b8a3e", "#f4fbf5")
text(ax, 11.8, 7.35, "no label direction (what any picture needs)", 9, ha="left"); text(ax, 11.8, 6.85, "+ the digit-0 change, from a client that saw 0", 9, ha="left", col="#e8590c")
text(ax, 11.8, 6.35, "+ the yellow change, from a client that saw yellow", 9, ha="left", col="#b08900"); text(ax, 11.8, 5.85, "= the composed direction (Eq. 5)", 9.4, "bold", "left", "#2b8a3e")
ax.imshow(y0, extent=(12.2, 13.6, 4.2, 5.6), zorder=3, interpolation="nearest"); text(ax, 14.7, 4.9, "their Figure 5, DCFM-A:\nthe yellow 0, which no\nclient had", 8.8, ha="left", col="#6b7686")
text(ax, 11.6, 3.7, W("In DCFM-A the routing vector picks which client's network gives each of those directions. In DCFM-B one student gives all of them.", 52), 9.2, ha="left")
box(ax, 0.3, 0.1, 16.4, 0.95, "#1d2433", "white"); text(ax, 0.5, 0.58, "So 'one learns colour, the other learns digit' is only half right: no network is the colour one. Each network knows both, from the pairs it saw.\nWhat DCFM adds is a way to take the digit from one client and the colour from another.", 9.4, ha="left")
fig.savefig(f"{out}/dcfm-digit-colour.png", dpi=100, bbox_inches="tight", facecolor="#fbfaf6"); plt.close(fig)
