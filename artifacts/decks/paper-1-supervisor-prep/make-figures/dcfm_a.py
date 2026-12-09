"""DCFM-A, picture-first. Paper: arXiv 2606.10153 section 5.2: all clients exchange their Stage I models (allgather), then each client retrains its own expert with a penalty against the composition of
its peers' frozen models. Eq. 12 (the composed velocity z from a routing vector r), Eq. 13 (frozen unless the model is its own, stop-gradient), Eq. 14 (total loss). Cost: DCFM note, Tables 3 and 4.
Usage: python dcfm_a.py <out_dir>
"""
import sys, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, "make-figures")
from diagram_kit import *
out = sys.argv[1]
fig, ax = plt.subplots(figsize=(17, 9.8)); ax.set_xlim(0, 17); ax.set_ylim(0, 9.8); ax.axis("off"); fig.patch.set_facecolor("#fbfaf6")
text(ax, 0.2, 9.4, "DCFM-A: each client retrains its own expert against its peers", 19, "bold", "left")
text(ax, 0.2, 8.95, "After Stage I the clients swap trained models (never data). Client a then trains again, with the other clients' models held fixed.", 12, ha="left")
for x, h in ((1.8, "1. Data in"), (6.3, "2. Network"), (10.3, "3. Output"), (14.0, "4. Ground truth")): text(ax, x, 8.4, h, 12.5, "bold", col="#1c5fd6")
# data in
cylinder(ax, 0.5, 7.0, 1.0, 1.2, label="D_a"); text(ax, 1.0, 6.75, "client a's own silo", 9.6)
for lab, y in (("client b's model: frozen", 5.45), ("client c's model: frozen", 4.3)):
    network(ax, 0.5, y, 1.5, 0.8, fc="#d3f9d8", ec="#2b8a3e"); snow(ax, 2.35, y + 0.75); text(ax, 1.25, y - 0.22, lab, 8.8)
text(ax, 3.3, 5.0, "peers' models, used to\nbuild z (column 4)", 8.8, ha="left", col="#6b7686")
# network
network(ax, 5.0, 6.5, 2.4, 1.6); flame(ax, 7.6, 8.0); text(ax, 6.2, 6.15, "client a's expert, retrained\ntrainable (the flame)", 9.8)
arrow(ax, (1.7, 7.6), (4.8, 7.3), "#6a5acd", 3.5); arrow(ax, (7.8, 7.3), (9.0, 7.3), "#6a5acd", 3.5)
box(ax, 9.1, 6.6, 2.5, 1.4, "#4c4f9c", "#e5e8ff"); text(ax, 10.35, 7.3, "a velocity,\nas in Stage I", 10.2)
# ground truth: two
box(ax, 12.2, 7.05, 4.5, 1.0, "#2b8a3e", "#e7f5ea"); text(ax, 14.45, 7.55, "the true velocity x1 - x0 (Eq. 9)", 10.2)
box(ax, 12.2, 5.7, 4.5, 1.1, "#d9480f", "#ffe8cc"); text(ax, 14.45, 6.25, "the peers' composed velocity z (Eq. 12):\nthe velocity the other clients' models\nwould give for the same labels", 9.6)
arrow(ax, (3.2, 4.7), (12.15, 5.85), "#adb5bd", 1.5, 12)
# routing
text(ax, 0.2, 3.75, "How the composition z is built (Eqs. 12, 13)", 12, "bold", "left", "#1c5fd6")
box(ax, 0.3, 1.85, 7.8, 1.65, "#6b7686", "#f1f3f5"); text(ax, 0.5, 3.2, "A routing vector r chooses which client's model supplies each part:", 10, "bold", "left")
text(ax, 0.5, 2.7, "r_1 picks the model for attribute y_1, r_2 for y_2, and r_0 for the 'no label' part.", 9.4, "normal", "left")
text(ax, 0.5, 2.2, "A peer's model is frozen (stop-gradient). At least one choice is client a's own\nmodel, which can learn (Eq. 13).", 9.4, "normal", "left")
# loss
text(ax, 8.6, 3.75, "5. Loss (Eq. 14):  L = L_FM + lambda * L_peerCI", 12, "bold", "left", "#1c5fd6")
box(ax, 8.5, 1.85, 8.3, 1.65, "#d9480f", "#fff7ef")
box(ax, 8.7, 2.2, 2.6, 0.95, "#4c4f9c", "#e5e8ff"); text(ax, 10.0, 2.68, r"$v'^{(a)}(x_t|y_i,y_j)$", 12); text(ax, 11.6, 2.68, "-", 22)
box(ax, 11.9, 1.95, 4.7, 1.45, "#adb5bd", "white")
text(ax, 12.2, 3.1, r"$v'^{(a)}(x_t|y_i)$", 11, ha="left"); flame(ax, 14.7, 3.12, 0.2)
text(ax, 12.2, 2.67, r"$+\ v^{(b)}(x_t|y_j)$", 11, ha="left"); snow(ax, 14.7, 2.67, 0.2)
text(ax, 12.2, 2.24, r"$-\ v^{(c)}(x_t)$", 11, ha="left"); snow(ax, 14.7, 2.24, 0.2)
text(ax, 0.3, 1.5, "In plain words: client a's guess for two attributes together must equal the sum of the single-attribute guesses made by itself and its peers.\nThe peers cannot move, so client a has to fit in with them.", 10, ha="left")
box(ax, 0.3, 0.05, 16.4, 1.1, "#1d2433", "white"); text(ax, 0.5, 0.95, "Moving parts", 10, "bold", "left", "#1c5fd6")
text(ax, 0.5, 0.45, "Networks trained: each client's own expert, again. Frozen: every peer's Stage I model. Distillation: none. Tricks: the routing vector, stop-gradient on peers, lambda.\nModels are swapped 1 to 3 times (printed Table 3). Cost: about 4 forward and 2 backward passes per step against 1 and 1 for the baselines (printed Table 4).", 8.8, ha="left")
fig.savefig(f"{out}/dcfm-a.png", dpi=100, bbox_inches="tight", facecolor="#fbfaf6"); plt.close(fig)
