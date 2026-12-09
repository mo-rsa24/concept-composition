"""DCFM sampling, picture-first. Paper: arXiv 2606.10153 section 3.2: Eq. 3 (the sample is the integral of a velocity from noise), Eq. 5 (composed velocity: the unconditional velocity plus a weighted difference per attribute),
Eq. 6 (velocity and score), Appendix A (needs conditional independence of the attributes). The 2D arrows are an illustration of Eq. 5 with made-up vectors, not measured values. Usage: python dcfm_sampling.py <out_dir>
"""
import sys, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, "make-figures")
from diagram_kit import *
out = sys.argv[1]
fig, ax = plt.subplots(figsize=(17, 9.6)); ax.set_xlim(0, 17); ax.set_ylim(0, 9.6); ax.axis("off"); fig.patch.set_facecolor("#fbfaf6")
text(ax, 0.2, 9.2, "DCFM sampling: drawing a combination nobody saw", 19, "bold", "left")
text(ax, 0.2, 8.75, "No training here. The trained models are used to steer noise toward the picture of the asked attributes, one small step at a time.", 12, ha="left")
# left: vector panel
text(ax, 3.0, 8.15, "One step: adding the velocities (Eq. 5)", 12, "bold", col="#1c5fd6")
P0 = (0.9, 5.4); P1 = (2.9, 5.9); P2 = (4.0, 7.2); P3 = (5.5, 6.9)
arrow(ax, P0, P1, "#6b7686", 3.2); text(ax, 0.9, 5.05, "unconditional v(x_t)", 9, col="#6b7686", ha="left")
arrow(ax, P1, P2, "#e8590c", 3.2); text(ax, 2.75, 6.85, "+ w1 (v(x_t, y1) - v(x_t))\npushes toward y1", 8.6, col="#e8590c", ha="right")
arrow(ax, P2, P3, "#1c7ed6", 3.2); text(ax, 4.6, 7.75, "+ w2 (v(x_t, y2) - v(x_t))\npushes toward y2", 8.6, col="#1c7ed6")
arrow(ax, (0.9, 4.45), (5.5, 5.95), "#2b8a3e", 4.2); text(ax, 3.4, 4.35, "composed velocity: the total of the three arrows", 9.4, "bold", col="#2b8a3e")
text(ax, 3.0, 3.55, "y1, y2: the asked attributes (for example a digit and a colour).\nw1, w2: how strongly each attribute is pushed. Made-up vectors, for illustration.", 8.6, col="#6b7686")
# middle: the loop
text(ax, 10.0, 8.15, "The whole sample", 12, "bold", col="#1c5fd6")
steps = [("noise\nx0 ~ N(0, I)", "#868e96"), ("small step\nx_t + v-hat dt", "#2b8a3e"), ("... repeated ...", "#2b8a3e"), ("a sample with\nattributes y1 and y2", "#1c5fd6")]
for i, (s, c) in enumerate(steps):
    x = 6.7 + i * 2.5; box(ax, x, 6.4, 2.1, 1.3, c, "white"); text(ax, x + 1.05, 7.05, s, 9.4)
    if i < 3: arrow(ax, (x + 2.12, 7.05), (x + 2.48, 7.05), "#1d2433", 2, 12)
text(ax, 6.7, 6.0, "If sampled through the rule on the left, v-hat is the composed velocity at every step. The steps together are Eq. 3:\nthe sample is the noise plus the integral of the velocity over time.", 9.4, ha="left")
# what supplies
text(ax, 10.0, 5.2, "Which models supply the velocities", 12, "bold", col="#1c5fd6")
box(ax, 6.7, 3.2, 4.0, 1.75, "#b45309", "#fff1da"); text(ax, 8.7, 4.55, "DCFM-A: a mixture of experts", 10.5, "bold", col="#b45309"); text(ax, 8.7, 3.85, "the paper's words: sampled from a mixture\nof the clients' experts, which is expensive.\nHow they are routed is not stated.", 9.2)
box(ax, 10.9, 3.2, 4.0, 1.75, "#4c4f9c", "#e5e8ff"); text(ax, 12.9, 4.55, "DCFM-B: one student", 10.5, "bold", col="#4c4f9c"); text(ax, 12.9, 3.85, "the paper's words: efficient sampling from\none student. Whether it is called through\nthe rule or with the full label is not stated.", 9.2)
# equations
box(ax, 0.3, 1.45, 16.4, 1.35, "#1d2433", "white")
text(ax, 0.5, 2.5, "The rule, as in the paper:", 10.5, "bold", "left", "#1c5fd6")
text(ax, 4.3, 2.0, r"$\hat v_\theta(x_t,y)=v_\theta(x_t)+\sum_{i=1}^{k} w_i\,\left(v_\theta(x_t,y_i)-v_\theta(x_t)\right)$     (Eq. 5)", 14, ha="left")
text(ax, 0.5, 1.7, "Needs one unconditional and\none velocity per attribute.", 8.6, ha="left", col="#6b7686")
text(ax, 0.3, 1.1, "In plain words: start from the unconditional direction, then push toward each asked attribute by that attribute's extra direction. This is valid when the attributes are conditionally\nindependent given the image, which the training penalty enforces (their Appendix A derives it from the score form, Eq. 6).", 9.4, ha="left")
box(ax, 0.3, 0.05, 16.4, 0.7, "#1d2433", "white"); text(ax, 0.5, 0.4, "Not stated in the paper: the sampler, the guidance weights, and whether DCFM-A or DCFM-B sample through this rule.", 8.8, ha="left")
fig.savefig(f"{out}/dcfm-sampling.png", dpi=100, bbox_inches="tight", facecolor="#fbfaf6"); plt.close(fig)
