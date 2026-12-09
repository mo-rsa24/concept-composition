"""Proposal: our method inside DCFM's Coloured MNIST silo setup. DCFM (arXiv 2606.10153): 10 clients, 100 digit-colour pairs, half unseen, IID and Dirichlet 0.1 splits, each client trains a label-masked flow network (Stage I), then DCFM-A or DCFM-B make the sum of single-attribute velocities right.
Ours (supervisor.md D44): the sum digit + colour - unconditioned, then a learned correction. A label-masked network can play all three expert roles by masking, so DCFM's Stage I networks are our experts. The only open design choice is where the correction is trained when data may not leave a silo.
This is a proposal for the design session; nothing here has been run. Usage: python ours_in_dcfm_setup.py <out_dir>
"""
import sys, textwrap, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, "make-figures")
from diagram_kit import *
out = sys.argv[1]; W = lambda s, n: "\n".join(textwrap.fill(l, n) for l in s.split("\n"))
fig, ax = plt.subplots(figsize=(17, 10.4)); ax.set_xlim(0, 17); ax.set_ylim(0, 10.4); ax.axis("off"); fig.patch.set_facecolor("#fbfaf6")
text(ax, 0.2, 10.0, "Proposal: our method inside DCFM's silo setup (not run; parked as J5)", 19, "bold", "left")
text(ax, 0.2, 9.55, "Same silos, same label slots, same Stage I networks. Only step two changes: DCFM retrains the networks so the sum is right; ours learns what the sum misses.", 11.2, ha="left")
# shared start
box(ax, 0.3, 6.35, 3.7, 2.7, "#6b7686", "#f1f3f5"); text(ax, 2.15, 8.75, "Shared: Stage I", 11.5, "bold", col="#6b7686")
for i, y in enumerate((7.7, 6.6)): cylinder(ax, 0.5, y, 0.7, 0.85, label="D"); arrow(ax, (1.3, y + 0.45), (1.9, y + 0.45), "#6a5acd", 2.4, 11); network(ax, 2.0, y, 1.3, 0.85); flame(ax, 3.45, y + 0.85, 0.15)
text(ax, 2.15, 6.45, "", 8)
text(ax, 2.15, 5.95, "each client: a label-masked network on its own silo", 8.6, col="#6b7686")
arrow(ax, (4.05, 7.7), (4.8, 8.3), "#b45309", 2.6); arrow(ax, (4.05, 7.5), (4.8, 6.0), "#2b8a3e", 2.6)
box(ax, 4.9, 7.55, 5.6, 1.5, "#b45309", "#fff1da"); text(ax, 7.7, 8.7, "DCFM", 11.5, "bold", col="#b45309"); text(ax, 7.7, 8.0, W("retrain the networks (A) or distil a student (B) so that the joint guess equals the sum of single-attribute guesses", 54), 9.2)
box(ax, 4.9, 4.9, 5.6, 2.1, "#2b8a3e", "#f4fbf5"); text(ax, 7.7, 6.65, "Ours", 11.5, "bold", col="#2b8a3e")
text(ax, 7.7, 5.7, W("keep the networks as they are. Three calls to a label-masked network are the digit expert, the colour expert and the unconditioned model. Add them, then add a small learned correction.", 54), 9.2)
box(ax, 11.0, 4.9, 5.7, 4.15, "#4c4f9c", "#f3f4ff"); text(ax, 13.85, 8.75, "Compared on the same protocol", 11.5, "bold", col="#4c4f9c")
for i, s in enumerate(("10 clients, 100 pairs, half unseen", "IID split and Dirichlet 0.1 split", "FID on seen and on unseen pairs", "their printed values: unseen 11.41 (IID), 9.29 (non-IID)", "our own measure: digit and colour both right")):
    text(ax, 11.2, 8.1 - i * 0.62, "- " + s, 9.2, ha="left")
text(ax, 11.2, 4.95 + 0.0, "", 8)
# design choice
text(ax, 0.2, 4.35, "The one open design choice: where is the correction trained, when data may not leave a silo?", 12.5, "bold", "left", "#1c5fd6")
opts = [("A. Pooled (what D44 did)", "All seen pairs in one place.", "Simplest, and the correction sees every seen pair.", "Breaks DCFM's rule that data stays in silos, so the comparison is marked as mixed.", "#6b7686"),
        ("B. One per client, peers frozen", "Each client trains a correction on its own silo; the other clients' networks are frozen (as in DCFM-A). Share the small corrections.", "Keeps the rule. Only models move.", "Each correction has seen few pairs; needs a way to combine them at sampling.", "#2b8a3e"),
        ("C. On samples the networks make", "A server trains one correction from samples the frozen networks generate (as in DCFM-B).", "Keeps the rule. One correction.", "Samples hold only seen pairs, and the target becomes the networks' own velocity, not the real picture.", "#b45309")]
for i, (h, a, pro, con, ec) in enumerate(opts):
    x = 0.3 + i * 5.55; box(ax, x, 0.15, 5.3, 3.9, ec, "white"); text(ax, x + 0.15, 3.7, h, 10.6, "bold", "left", ec)
    text(ax, x + 0.15, 2.85, W(a, 52), 9.0, ha="left"); text(ax, x + 0.15, 1.75, W("Good: " + pro, 52), 9.0, ha="left", col="#2b8a3e"); text(ax, x + 0.15, 0.75, W("Cost: " + con, 52), 9.0, ha="left", col="#c92a2a")
fig.savefig(f"{out}/ours-in-dcfm-setup.png", dpi=100, bbox_inches="tight", facecolor="#fbfaf6"); plt.close(fig)
