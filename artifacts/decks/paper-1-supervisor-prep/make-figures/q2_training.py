"""Question 2 as a method card (method-card-spec.md): data in, network, output, ground truth, loss in plain words and the real equation, moving parts.
Real pictures: a rendered joint scene (paper1-first-render-joint, joint_000000) and the same scene with noise added here (numpy, seed 0, rescaled so it stays visible).
Facts (facts-new-work.md, Q2 and Q8): correction about 9.9 million weights, 48,000 updates, loss as in paper1_interaction.py training_loss. No model is run.
Usage: python q2_training.py <out_dir>
"""
import sys, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch, FancyBboxPatch
from PIL import Image
sys.path.insert(0, "/home-mscluster/mmolefe/.claude/skills/zoom-ladder/scripts")
from annotated_explainer import ANNOTATED as S
out = sys.argv[1]
clean = np.asarray(Image.open("/datasets/mmolefe/poe_repair_min/paper1/paper1-first-render-joint/renders/joint/images/joint_000000.png").convert("RGB")) / 255.0
rng = np.random.default_rng(0); noisy = np.clip(0.5 + (clean - 0.5 + 0.5 * rng.standard_normal(clean.shape)) * 0.5, 0, 1)
fig, ax = plt.subplots(figsize=(17, 9.6)); ax.set_xlim(0, 17); ax.set_ylim(0, 9.6); ax.axis("off"); fig.patch.set_facecolor(S["bg"])
def t(x, y, s, size=11, wt="normal", ha="center", col=None): ax.text(x, y, s, ha=ha, va="center", fontsize=size, weight=wt, color=col or S["ink"], family=S["font"], linespacing=1.35, zorder=6)
def img(a, x, y, w, ec): ax.imshow(a, extent=(x, x + w, y, y + w), zorder=3, interpolation="nearest"); ax.add_patch(Rectangle((x, y), w, w, fill=False, ec=ec, lw=2, zorder=4))
def box(x, y, w, h, s, ec, fc="white", size=10.5, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.1", fc=fc, ec=ec, lw=2.2, ls=ls, zorder=3)); t(x + w / 2, y + h / 2, s, size)
def arrow(p, q, c=None, lw=2): ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=16, lw=lw, color=c or S["ink"], zorder=5))
t(0.2, 9.2, "How the correction is trained", 19, "bold", "left")
heads = [(1.6, "1. Data in"), (5.4, "2. Network"), (9.2, "3. Output"), (12.2, "4. Ground truth"), (15.4, "5. Loss")]
for x, h in heads: t(x, 8.55, h, 13, "bold", col=S["cin"])
# 1 data
img(noisy, 0.5, 6.4, 1.9, S["cin"]); t(1.45, 6.1, "a real joint scene\nwith noise added", 10)
t(1.45, 5.35, "6,546 joint scenes,\nred touching blue,\n64 by 64 pixels", 10, col=S["fixed"])
# 2 network
box(3.6, 7.35, 3.6, 0.75, "red, blue and empty-floor experts\nfrozen, not trained", S["fixed"], "#f1f3f5", 9.8)
box(3.6, 6.1, 3.6, 0.95, "the correction: a small convolutional\nnetwork, trained, about 9.9 million\nweights, 48,000 updates", "#b45309", "#fff1da", 9.8)
arrow((2.5, 7.4), (3.55, 7.7), S["fixed"], 1.5); arrow((2.5, 6.9), (3.55, 6.6), "#b45309", 1.5); arrow((5.4, 7.3), (5.4, 7.1), S["fixed"], 1.5)
t(5.4, 5.6, "it reads: the noisy picture, the three expert\nguesses, the noise level, the asked counts, the layout", 9.5, col="#b45309")
# 3 output
box(8.2, 6.5, 2.0, 1.3, "a picture-sized\ncorrection\n(64 by 64)", S["chid"], "#e7f5ea", 10); arrow((7.25, 6.6), (8.15, 6.9), "#b45309", 1.8)
box(8.2, 5.1, 2.0, 1.0, "sum + correction\n= the full guess\nof the clean scene", S["chid"], "#e7f5ea", 9.3); arrow((9.2, 6.45), (9.2, 6.15), S["chid"], 1.5)
t(9.2, 4.7, "the plain sum is red + blue - empty", 9, col=S["fixed"])
# 4 ground truth
img(clean, 11.3, 6.4, 1.9, S["cout"]); t(12.25, 6.1, "the clean scene it came from", 10)
t(12.25, 5.35, "nothing is guessed: the target\nis the scene that was noised", 10, col=S["fixed"])
# arrows into loss
arrow((10.25, 5.6), (14.5, 7.15), S["chid"], 1.6); arrow((13.3, 7.3), (14.5, 7.3), S["cout"], 1.6)
box(14.5, 6.3, 2.3, 1.9, "squared difference\nbetween the full\nguess and the clean\nscene, weighted by\nthe noise level", S["cout"], "#e7f5ea", 9.6)
# equation
ax.add_patch(Rectangle((0.3, 2.55), 16.4, 1.7, fc="white", ec=S["ink"], lw=1.4, zorder=2))
t(0.5, 4.0, "The loss as written in the training code, training_loss in paper1_interaction.py (the EDM2 denoising loss, with the correction added):", 10.5, ha="left")
t(8.5, 3.3, r"$\mathcal{L}(\theta)=\mathbb{E}\left[\ \dfrac{\lambda(\sigma)}{e^{u(\sigma)}}\ \left\|\,D_r+D_b-D_e+\Delta_\theta-x_0\,\right\|^2+u(\sigma)\right],\quad x_\sigma=x_0+\sigma\,n$", 17)
t(0.5, 2.8, r"$D_r, D_b, D_e$: the frozen red, blue and empty guesses.   $\Delta_\theta$: the correction.   $x_0$: the clean scene.   $\lambda(\sigma)=(\sigma^2+0.5^2)/(0.5\,\sigma)^2$: the noise weight.   $u(\sigma)$: a learned per-noise uncertainty.", 9.6, ha="left")
# moving parts
t(0.3, 1.95, "Moving parts", 12.5, "bold", "left", S["cin"])
parts = ["Networks trained: 1 (the correction). Frozen: 3 (the experts).", "Distillation: none. The experts are not retrained.",
         "Tricks: a learned weight per noise level; an object-centre head used only in training (weight 10).", "Training and sampling are separate: no sampler runs while training. At sampling the correction is applied at every step."]
for i, s in enumerate(parts): t(0.5, 1.5 - i * 0.37, "- " + s if False else s, 10, ha="left")
fig.savefig(f"{out}/q2-training-overview.png", dpi=100, bbox_inches="tight", facecolor=S["bg"]); plt.close(fig)
