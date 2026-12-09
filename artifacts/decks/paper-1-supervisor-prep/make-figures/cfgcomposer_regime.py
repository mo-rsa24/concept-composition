"""CFGComposer regime and overview, picture-first. Source: the project's reading note of arXiv 2611.15101 (the PDF is not on disk; equation and page numbers are second-hand) and the closest-methods comparison.
Facts used: two frozen experts (audio to motion, text to motion), one joint audio-text model trained on 775 clips, motion of 300 frames and 60 joints, sampling eps = eps_PoE + lambda (eps_joint - eps_PoE) with lambda 0.7 (Eqs. 11, 12).
Usage: python cfgcomposer_regime.py <out_dir>
"""
import sys, textwrap, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, "make-figures")
from diagram_kit import *
out = sys.argv[1]; W = lambda s, n: "\n".join(textwrap.fill(l, n) for l in s.split("\n"))
fig, ax = plt.subplots(figsize=(17, 9.6)); ax.set_xlim(0, 17); ax.set_ylim(0, 9.6); ax.axis("off"); fig.patch.set_facecolor("#fbfaf6")
text(ax, 0.2, 9.2, "CFGComposer: two frozen experts plus a joint model", 19, "bold", "left")
text(ax, 0.2, 8.75, "It generates whole-body motion from speech audio and a gesture caption. Equation and page numbers come from the project's reading note.", 11.5, ha="left")
for x, h in ((1.7, "1. Data in"), (6.4, "2. Networks"), (14.0, "3. Combined at every step")): text(ax, x, 8.2, h, 12.5, "bold", col="#1c5fd6")
# data in
t = np.linspace(0, 1, 200); ax.plot(0.4 + 2.6 * t, 7.1 + 0.35 * np.sin(36 * t) * np.sin(np.pi * t), color="#e8590c", lw=1.6, zorder=4); text(ax, 1.7, 6.55, "speech audio\n5 seconds, as Whisper features", 9)
box(ax, 0.4, 5.25, 2.6, 0.7, "#1c7ed6", "#e7f0ff"); text(ax, 1.7, 5.6, '"thumbs up"', 11, "bold"); text(ax, 1.7, 4.9, "a gesture caption", 9)
box(ax, 0.4, 3.5, 2.6, 0.95, "#6b7686", "#f1f3f5"); text(ax, 1.7, 3.98, "a noisy motion x_t:\n300 frames, 60 joints", 9.4)
text(ax, 1.7, 3.05, "the same noisy motion\ngoes into all three networks", 8.4, col="#6b7686")
# networks
nets = [("audio-to-motion expert", "#d3f9d8", "#2b8a3e", "snow", "frozen: trained on the full BEAT\naudio-motion data (300k steps)", 6.6), ("text-to-motion expert", "#d3f9d8", "#2b8a3e", "snow", "frozen: trained on gesture captions\nand the authors' caption set (200k steps)", 4.85), ("joint audio-text model", "#c9d6ff", "#4c4f9c", "flame", "trained on 775 joint clips (the only\npart with both conditions together)", 3.1)]
for lab, fc, ec, mark, note, y in nets:
    network(ax, 4.6, y, 1.9, 1.05, fc=fc, ec=ec); (snow(ax, 6.7, y + 1.0, 0.17) if mark == "snow" else flame(ax, 6.75, y + 1.0, 0.16)); text(ax, 5.55, y - 0.18, lab, 9.6, "bold"); text(ax, 7.2, y + 0.5, W(note.replace("\n", " "), 30), 8.4, ha="left", col="#6b7686")
for y in (7.1, 5.35, 3.6): arrow(ax, (3.1, 4.0), (4.5, y), "#adb5bd", 1.3, 10)
# combine
for y in (7.1, 5.35, 3.6): arrow(ax, (10.35, y), (11.25, 5.9), '#adb5bd', 1.3, 10)
box(ax, 11.3, 4.1, 5.4, 3.6, "#2b8a3e", "#f4fbf5")
text(ax, 11.5, 7.3, "each network gives a guess of the noise", 9.4, ha="left")
text(ax, 11.5, 6.65, "the two experts together = the product of experts", 9.4, ha="left", col="#2b8a3e")
text(ax, 11.5, 5.85, r"$\hat\epsilon=\hat\epsilon_{PoE}+\lambda\,(\hat\epsilon_{joint}-\hat\epsilon_{PoE})$", 15, ha="left"); text(ax, 11.5, 5.25, "(Eq. 12 in the note; lambda = 0.7)", 8.6, ha="left", col="#6b7686")
text(ax, 11.5, 4.6, W("the joint model's difference from the product is added back, scaled by lambda", 46), 9.2, ha="left")
# bottom
box(ax, 0.3, 0.1, 8.0, 2.2, "#d9480f", "#fff7ef"); text(ax, 0.5, 2.0, "Where it meets our method", 11.5, "bold", "left", "#d9480f")
text(ax, 0.5, 1.05, W("Learning the missing term from joint data and adding it to frozen experts is the same idea as ours. It collides with our claim, and we cite it. What is distinct to us: a small correction that reads each expert's output, separate touching objects, and how few joint examples are needed.", 78), 9.4, ha="left")
box(ax, 8.7, 0.1, 8.0, 2.2, "#6b7686", "#f1f3f5"); text(ax, 8.9, 2.0, "A caveat the reading note keeps", 11.5, "bold", "left", "#6b7686")
text(ax, 8.9, 1.05, W("The product of experts is run with guidance weights of about 1.92 and 3.08 in the gesture window, where the plain product has 1 and 1, and the joint model gets no guidance. So the joint-minus-product gap mixes the interaction with a guidance difference.", 78), 9.4, ha="left")
fig.savefig(f"{out}/cfgcomposer-regime.png", dpi=100, bbox_inches="tight", facecolor="#fbfaf6"); plt.close(fig)
