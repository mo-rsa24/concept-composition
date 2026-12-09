"""CFGComposer: how the joint model is trained, picture-first. Source: the project's reading note of arXiv 2611.15101 (the PDF is not on disk; equation, algorithm and page numbers are second-hand):
Eq. 16 and Algorithm 1 (p. 5): x0 mean squared error loss, t uniform on 0 to 999, joint condition dropout 0.1, 50k steps, 775 training and 195 validation clips from BEAT's annotated gestures, each annotation at 5 frame offsets.
Inputs (p. 3 to 5): noisy motion x_t (300 frames, 60 joints), audio as Whisper features condensed to one token, a caption embedding, a per-frame embedding of the gesture window. Backbone: Transformer, d 512, 8 layers; initialisation not stated.
Usage: python cfgcomposer_training.py <out_dir>
"""
import sys, textwrap, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, "make-figures")
from diagram_kit import *
out = sys.argv[1]; W = lambda s, n: "\n".join(textwrap.fill(l, n) for l in s.split("\n"))
fig, ax = plt.subplots(figsize=(17, 9.4)); ax.set_xlim(0, 17); ax.set_ylim(0, 9.4); ax.axis("off"); fig.patch.set_facecolor("#fbfaf6")
text(ax, 0.2, 9.0, "CFGComposer: how the joint model is trained", 19, "bold", "left")
text(ax, 0.2, 8.55, "Only the joint audio-text model is trained here. The two experts were trained earlier and do not appear in this loss. Numbers: the reading note.", 11.5, ha="left")
for x, h in ((2.1, "1. Data in"), (6.4, "2. Network"), (10.3, "3. Output"), (14.2, "4. Ground truth")): text(ax, x, 8.0, h, 12.5, "bold", col="#1c5fd6")
# data
cylinder(ax, 0.4, 6.3, 1.0, 1.3, label="775"); text(ax, 0.9, 6.0, "joint clips", 9.4)
text(ax, 1.7, 7.35, "each clip: a gesture\nannotation, placed at\n5 time offsets", 8.8, ha="left"); text(ax, 0.3, 5.6, "195 more clips are kept for validation", 8.6, ha="left", col="#6b7686")
text(ax, 0.3, 4.85, W("each example: the noisy motion x_t, the time t, the speech audio, the caption, and the gesture window", 40), 8.9, ha="left")
text(ax, 0.3, 3.85, W("all conditions are dropped together 10 percent of the time, so the model also learns the unconditioned case", 40), 8.9, ha="left", col="#6b7686")
# network
network(ax, 5.2, 6.1, 2.4, 1.6); flame(ax, 7.8, 7.65, 0.17); text(ax, 6.4, 5.75, "the joint audio-text model\ntrainable; a Transformer, d 512,\n8 layers (initialisation not stated)", 9.2)
arrow(ax, (3.9, 6.9), (5.1, 6.9), "#6a5acd", 3.4, 14); arrow(ax, (7.9, 6.9), (9.1, 6.9), "#6a5acd", 3.4, 14)
box(ax, 9.2, 6.2, 2.4, 1.4, "#4c4f9c", "#e5e8ff"); text(ax, 10.4, 6.9, "the predicted clean\nmotion x0\n(300 frames, 60 joints)", 9.6)
box(ax, 12.4, 6.2, 4.3, 1.4, "#2b8a3e", "#e7f5ea"); text(ax, 14.55, 6.9, "the real clean motion x0 of the clip\nthe noisy example was made from", 9.6)
# loss
text(ax, 0.2, 3.1, "5. Loss (Eq. 16 in the note): a plain mean squared error on the clean motion", 12.5, "bold", "left", "#1c5fd6")
box(ax, 0.3, 1.5, 9.4, 1.4, "#d9480f", "#fff7ef"); box(ax, 0.6, 1.8, 3.6, 0.8, "#4c4f9c", "#e5e8ff"); text(ax, 2.4, 2.2, r"$f_\theta(x_t,t,\mathrm{audio},\mathrm{caption},\mathrm{window})$", 11.5)
text(ax, 4.5, 2.2, "-", 22); box(ax, 4.8, 1.8, 1.0, 0.8, "#2b8a3e", "#e7f5ea"); text(ax, 5.3, 2.2, r"$x_0$", 15); text(ax, 6.2, 2.2, "squared, averaged", 9.6, ha="left")
text(ax, 10.0, 2.2, W("In plain words: the model must predict the real clean motion from a noisy one, given the audio, the caption and the window. The time t is drawn evenly from 0 to 999.", 56), 9.8, ha="left")
box(ax, 0.3, 0.1, 16.4, 1.1, "#1d2433", "white"); text(ax, 0.5, 0.95, "Moving parts", 10, "bold", "left", "#1c5fd6")
text(ax, 0.5, 0.42, "Networks trained: 1 (the joint model), 50k steps. Frozen: none in this stage. Distillation: none. Tricks: joint condition dropout 0.1, each annotation at 5 offsets, the gesture window as a per-frame input.\nThe experts, trained earlier: audio-to-motion on the full BEAT data (300k steps), text-to-motion on gesture captions and the authors' caption set (200k steps).", 8.4, ha="left")
fig.savefig(f"{out}/cfgcomposer-training.png", dpi=100, bbox_inches="tight", facecolor="#fbfaf6"); plt.close(fig)
