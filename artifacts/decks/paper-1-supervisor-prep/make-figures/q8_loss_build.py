"""Question 8: the loss built one term at a time, plain words first, with one toy pixel as worked numbers (illustrative, not from a run).
Real equation and weight from facts-new-work.md (question 8; paper1_interaction.py training_loss): lambda(sigma) = (sigma^2 + 0.5^2) / (0.5 sigma)^2, which is 8 at sigma 0.5.
Usage: python q8_loss_build.py <out_dir>
"""
import sys, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
sys.path.insert(0, "/home-mscluster/mmolefe/.claude/skills/zoom-ladder/scripts")
from annotated_explainer import ANNOTATED as S
out = sys.argv[1]
fig, ax = plt.subplots(figsize=(17, 9.4)); ax.set_xlim(0, 17); ax.set_ylim(0, 9.4); ax.axis("off"); fig.patch.set_facecolor(S["bg"])
def t(x, y, s, size=11, wt="normal", ha="center", col=None): ax.text(x, y, s, ha=ha, va="center", fontsize=size, weight=wt, color=col or S["ink"], family=S["font"], linespacing=1.35, zorder=6)
def box(x, y, w, h, ec, fc="white"): ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.1", fc=fc, ec=ec, lw=2, zorder=2))
t(0.2, 9.0, "The loss, built one step at a time", 19, "bold", "left")
t(0.2, 8.55, "Toy example: one pixel of one picture. The numbers are illustrative, chosen to show each step; they are not from a run.", 11.5, ha="left", col=S["fixed"])
for x, h in ((0.4, "In words"), (7.4, "As a formula"), (12.6, "On the toy pixel")): t(x, 8.0, h, 13, "bold", "left", S["cin"])
rows = [
 ("1. The plain sum: add the red and blue guesses, take off the empty floor", r"$S=D_r+D_b-D_e$", "0.7 + 0.4 - 0.5 = 0.6", S["fixed"], "#f1f3f5"),
 ("2. Add the correction, the only part that learns", r"$G=S+\Delta_\theta$", "0.6 + 0.25 = 0.85", "#b45309", "#fff1da"),
 ("3. How far is the guess from the clean scene? Square it", r"$(G-x_0)^2$", "clean = 0.9: (0.85 - 0.9)^2 = 0.0025\nno correction: (0.6 - 0.9)^2 = 0.09", S["cout"], "#e7f5ea"),
 ("4. Weight by the noise level, so each noise level contributes in proportion", r"$\lambda(\sigma)\,(G-x_0)^2$", "weight 8 at sigma 0.5 (about 4 at sigma 5)\n8 x 0.0025 = 0.02", S["cin"], "#e3ecfb"),
 ("5. Let the model learn how sure it is at each noise level (EDM2's uncertainty term u)", r"$\dfrac{\lambda(\sigma)}{e^{u(\sigma)}}(G-x_0)^2+u(\sigma)$", "a learned number per noise level;\nnot worked here", S["fixed"], "#f6f6f6"),
]
for i, (w, f, n, ec, fc) in enumerate(rows):
    y = 6.35 - i * 1.28; box(0.3, y, 15.0 if False else 16.4, 1.1, ec, fc)
    import textwrap
    t(0.5, y + 0.55, "\n".join(textwrap.wrap(w, 46)), 10.3, ha="left"); t(7.4, y + 0.55, f, 15, ha="left"); t(12.6, y + 0.55, n, 9.6, ha="left")
    if i < 4: ax.add_patch(FancyArrowPatch((8.5, y - 0.02), (8.5, y - 0.18), arrowstyle="-|>", mutation_scale=12, lw=1.6, color=S["ink"], zorder=5))
box(0.3, 0.05, 16.4, 0.5, S["ink"], "white")
t(0.5, 0.3, r"Averaged over many pictures and noise levels:   $\mathcal{L}(\theta)=\mathbb{E}\left[\frac{\lambda(\sigma)}{e^{u(\sigma)}}\,\|D_r+D_b-D_e+\Delta_\theta-x_0\|^2+u(\sigma)\right]$,  with the noisy picture  $x_\sigma=x_0+\sigma n$", 11.5, ha="left")
fig.savefig(f"{out}/q8-loss-derivation.png", dpi=100, bbox_inches="tight", facecolor=S["bg"]); plt.close(fig)
