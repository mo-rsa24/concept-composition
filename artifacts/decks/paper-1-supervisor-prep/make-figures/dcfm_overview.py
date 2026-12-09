"""DCFM at a glance: the whole method as one pipeline, in the paper's own flame (trainable) and snowflake (frozen) marks. Details are in the four figures it points to.
Sources: arXiv 2606.10153 sections 5.1 to 5.3 and 3.2; Figure 4 of the paper is the model for the layout. Usage: python dcfm_overview.py <out_dir>
"""
import sys, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, "make-figures")
from diagram_kit import *
out = sys.argv[1]
fig, ax = plt.subplots(figsize=(17, 8.6)); ax.set_xlim(0, 17); ax.set_ylim(0, 8.6); ax.axis("off"); fig.patch.set_facecolor("#fbfaf6")
text(ax, 0.2, 8.2, "DCFM at a glance", 19, "bold", "left")
text(ax, 0.2, 7.75, "Train locally, share only models, then make the models agree. Flame = trainable, snowflake = frozen. A velocity is an image-sized sheet of numbers: how to change each pixel.", 12, ha="left")
# stage I
box(ax, 0.3, 3.6, 3.7, 3.6, "#6b7686", "#f1f3f5"); text(ax, 2.15, 6.95, "Stage I: local training", 11.5, "bold", col="#6b7686")
for i, y in enumerate((5.8, 4.55)):
    cylinder(ax, 0.5, y, 0.7, 0.85, label="D"); arrow(ax, (1.3, y + 0.45), (1.9, y + 0.45), "#6a5acd", 2.5, 12); network(ax, 2.0, y, 1.3, 0.85); flame(ax, 3.45, y + 0.85, 0.16)
text(ax, 2.15, 4.2, "each client, on its own silo", 9, col="#6b7686"); text(ax, 2.15, 3.85, "figure: Stage I", 8.8, col="#1c5fd6")
arrow(ax, (4.05, 5.4), (4.8, 5.4), "#1d2433", 2.4); text(ax, 4.4, 5.75, "swap\nmodels", 8.8)
# A
box(ax, 4.9, 4.9, 5.3, 2.3, "#b45309", "#fff1da"); text(ax, 7.55, 6.95, "Stage II-A: retrain each expert", 11.5, "bold", col="#b45309")
network(ax, 5.1, 5.55, 1.2, 0.8); flame(ax, 6.45, 6.35, 0.16); text(ax, 5.7, 5.35, "own expert", 8.6)
network(ax, 6.9, 5.55, 1.0, 0.7, fc="#d3f9d8", ec="#2b8a3e"); snow(ax, 8.05, 6.25, 0.16); network(ax, 8.4, 5.55, 1.0, 0.7, fc="#d3f9d8", ec="#2b8a3e"); snow(ax, 9.55, 6.25, 0.16); text(ax, 8.2, 5.35, "peers, frozen", 8.6)
text(ax, 7.55, 5.05, "must agree with the peers   figure: DCFM-A", 8.8, col="#1c5fd6")
# B
box(ax, 4.9, 1.2, 5.3, 2.3, "#4c4f9c", "#e5e8ff"); text(ax, 7.55, 3.25, "Stage II-B: one student", 11.5, "bold", col="#4c4f9c")
network(ax, 5.1, 1.85, 1.0, 0.7, fc="#d3f9d8", ec="#2b8a3e"); snow(ax, 6.25, 2.55, 0.16); network(ax, 6.5, 1.85, 1.0, 0.7, fc="#d3f9d8", ec="#2b8a3e"); snow(ax, 7.65, 2.55, 0.16); text(ax, 6.3, 1.65, "teachers, frozen", 8.6)
arrow(ax, (7.8, 2.2), (8.5, 2.2), "#1d2433", 2.2, 12); network(ax, 8.6, 1.85, 1.2, 0.8); flame(ax, 9.95, 2.65, 0.16); text(ax, 9.2, 1.65, "student", 8.6)
text(ax, 7.55, 1.4, "copies the teachers   figure: DCFM-B", 8.8, col="#1c5fd6")
arrow(ax, (4.0, 4.6), (4.85, 2.7), "#1d2433", 2.4, 14)
# sampling
arrow(ax, (10.25, 6.0), (11.2, 5.2), "#1d2433", 2.4); arrow(ax, (10.25, 2.4), (11.2, 4.3), "#1d2433", 2.4)
box(ax, 11.3, 3.6, 5.4, 3.6, "#2b8a3e", "#e7f5ea"); text(ax, 14.0, 6.95, "Sampling: draw an unseen combination", 11.5, "bold", col="#2b8a3e")
text(ax, 11.5, 5.7, "noise  ->  small steps  ->  a sample\nwith the asked attributes", 10, ha="left")
text(ax, 11.5, 4.7, "the paper's rule: add one velocity per\nasked attribute (Eq. 5); its sampler is\nnot stated", 9.4, ha="left")
text(ax, 11.5, 3.85, "figure: sampling", 8.8, ha="left", col="#1c5fd6")
# bottom
box(ax, 0.3, 0.1, 16.4, 0.85, "#1d2433", "white")
text(ax, 0.5, 0.52, "What stays the same in all three: velocity networks, a penalty that makes the joint guess equal the sum of single-attribute guesses, and no raw data leaving a client.\nA keeps one expert per client and needs several models at sampling; B makes one student, which is cheaper to sample. Printed results and where we differ are in the next figures.", 8.8, ha="left")
fig.savefig(f"{out}/dcfm-overview.png", dpi=100, bbox_inches="tight", facecolor="#fbfaf6"); plt.close(fig)
