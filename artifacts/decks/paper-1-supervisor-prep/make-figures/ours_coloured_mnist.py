"""Our method on Coloured MNIST (D44), set beside DCFM. Setup from supervisor.md 7 December 09:33 and 23:55 (D44): separate networks for the digit (told the digit only), the colour (told the colour only) and one unconditioned model, all trained first and frozen;
a correction trained on the 50 seen digit-colour pairs (D5's recipe without the centre head, one try, no pick, no autoguidance); a joint model trained on the same 50 seen pairs as the baseline. Result on the 50 unseen pairs: both right 0.596 (correction), 0.987 (joint), 0.380 (plain sum); digit right 0.596 and colour right 0.999 for the correction.
The correction's inputs follow the CLEVR recipe; D44's code was not reopened here. Usage: python ours_coloured_mnist.py <out_dir>
"""
import sys, textwrap, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, "make-figures")
from diagram_kit import *
out = sys.argv[1]; W = lambda s, n: "\n".join(textwrap.fill(l, n) for l in s.split("\n"))
fig, ax = plt.subplots(figsize=(17, 10.2)); ax.set_xlim(0, 17); ax.set_ylim(0, 10.2); ax.axis("off"); fig.patch.set_facecolor("#fbfaf6")
text(ax, 0.2, 9.8, "Our method on Coloured MNIST: separate networks and a learned correction", 19, "bold", "left")
text(ax, 0.2, 9.35, "Here it really is one network for the digit and another for the colour, plus a third told nothing. A small correction is then learned on top.", 11.5, ha="left")
text(ax, 3.0, 8.8, "1. The three frozen experts", 12, "bold", col="#1c5fd6"); text(ax, 9.5, 8.8, "2. Adding them, then the correction", 12, "bold", col="#1c5fd6"); text(ax, 15.0, 8.8, "3. Output", 12, "bold", col="#1c5fd6")
experts = [("digit expert", "told the digit only", 7.35), ("colour expert", "told the colour only", 5.85), ("unconditioned model", "told nothing", 4.35)]
for lab, told, y in experts:
    network(ax, 0.6, y, 1.6, 1.0, fc="#d3f9d8", ec="#2b8a3e"); snow(ax, 2.4, y + 0.95, 0.16); text(ax, 1.4, y - 0.2, lab, 9.4, "bold"); text(ax, 2.9, y + 0.5, told, 9, ha="left", col="#6b7686")
    arrow(ax, (4.9, y + 0.5), (6.2, 6.1), "#adb5bd", 1.4, 10)
text(ax, 0.6, 3.5, "Asked for a yellow 0: the digit expert gets '0', the colour expert\ngets 'yellow'. One call each, no hidden slots.", 8.6, ha="left", col="#6b7686")
box(ax, 6.3, 5.3, 3.0, 1.6, "#2b8a3e", "#e7f5ea"); text(ax, 7.8, 6.1, "plain sum\ndigit + colour - unconditioned", 9.4)
network(ax, 7.0, 3.55, 1.7, 1.1); flame(ax, 8.85, 4.6, 0.15); text(ax, 7.85, 3.4, "the correction: trained on the\n50 seen pairs, 9.9 million weights", 8.8)
arrow(ax, (9.35, 6.0), (11.0, 6.0), "#2b8a3e", 2.6); arrow(ax, (9.1, 4.2), (10.6, 5.25), "#b45309", 2.4)
text(ax, 7.8, 4.9, "it reads the noisy picture, the three guesses,\nthe noise level and the asked labels", 8.4, col="#b45309")
box(ax, 11.1, 5.3, 2.6, 1.4, "#4c4f9c", "#e5e8ff"); text(ax, 12.4, 6.0, "sum + correction\n= the guess of\nthe clean picture", 9.2)
box(ax, 14.2, 5.3, 2.5, 1.4, "#2b8a3e", "#e7f5ea"); text(ax, 15.45, 6.0, "ground truth in\ntraining: the clean\npicture of a seen pair", 8.8); arrow(ax, (13.75, 6.0), (14.15, 6.0), "#1d2433", 2, 10)
# comparison
box(ax, 0.3, 0.1, 10.0, 3.0, "#6b7686", "#f1f3f5"); text(ax, 0.5, 2.8, "DCFM and ours, side by side, for the same ask", 11.5, "bold", "left", "#6b7686")
rows = [("", "DCFM", "ours"), ("networks", "one per client, labels sometimes hidden", "three separate, each told only its own label"), ("asking for a yellow 0", "3 calls to the label-masked network(s)", "1 call to each of the 3 networks"), ("interaction between digit and colour", "pushed toward zero by a penalty", "learned by the correction")]
for i, (a, b, c) in enumerate(rows):
    y = 2.3 - i * 0.6; text(ax, 0.5, y, W(a, 22), 8.8, "bold", "left"); text(ax, 3.4, y, W(b, 34), 8.6, ha="left", col="#b45309" if i else "#1d2433"); text(ax, 7.0, y, W(c, 32), 8.6, ha="left", col="#2b8a3e" if i else "#1d2433")
# result
box(ax, 10.6, 0.1, 6.1, 3.25, "#c92a2a", "#fff5f5"); text(ax, 10.8, 3.05, "What it scored on the 50 unseen pairs", 11.5, "bold", "left", "#c92a2a")
text(ax, 10.8, 2.5, "digit and colour both right (of 1):", 9.2, ha="left")
for i, (lab, v, c) in enumerate((("plain sum", 0.380, "#868e96"), ("ours (the correction)", 0.596, "#2b8a3e"), ("joint model", 0.987, "#4c4f9c"))):
    y = 2.0 - i * 0.5; text(ax, 10.8, y, lab, 9, ha="left"); ax.add_patch(plt.Rectangle((13.3, y - 0.15), 2.6 * v, 0.3, fc=c, ec="none", zorder=3)); text(ax, 13.3 + 2.6 * v + 0.1, y, f"{v:.3f}", 9, "bold", "left")
text(ax, 10.8, 0.42, W("The correction's misses are the digit (right on 0.596), not the colour (right on 0.999). A loss against the joint model.", 62), 8.6, ha="left")
fig.savefig(f"{out}/ours-coloured-mnist.png", dpi=100, bbox_inches="tight", facecolor="#fbfaf6"); plt.close(fig)
