"""DCFM training as a method card (method-card-spec.md). Equation numbers and wording are from arXiv 2606.10153 read in the PDF: Eq. 5 composition, Eq. 7 and 10 CI penalty,
Eq. 9 flow-matching loss (ground truth u_t = x1 - x0), Eq. 11 Stage I total, Eqs. 12 to 14 DCFM-A, Eqs. 15 to 17 DCFM-B. Cost: about 4 forward and 2 backward passes per DCFM-A step (DCFM note, Table 3).
Usage: python dcfm_training.py <out_dir>
"""
import sys, textwrap, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
sys.path.insert(0, "/home-mscluster/mmolefe/.claude/skills/zoom-ladder/scripts")
from annotated_explainer import ANNOTATED as S
out = sys.argv[1]
fig, ax = plt.subplots(figsize=(17, 11.4)); ax.set_xlim(0, 17); ax.set_ylim(0, 11.4); ax.axis("off"); fig.patch.set_facecolor(S["bg"])
def T(x, y, s, size=10, wt="normal", ha="center", col=None): ax.text(x, y, s, ha=ha, va="center", fontsize=size, weight=wt, color=col or S["ink"], family=S["font"], linespacing=1.3, zorder=6)
def B(x, y, w, h, ec, fc="white", ls="-"): ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec, lw=1.8, ls=ls, zorder=2))
W = lambda s, n: "\n".join(textwrap.fill(l, n) for l in s.split("\n"))
T(0.2, 11.0, "DCFM: how it is trained", 19, "bold", "left")
T(0.2, 10.55, "Several clients each hold their own data and may share trained models, never data. Two stages, then one of two second stages. (arXiv 2606.10153)", 11.5, ha="left")
cols = [(2.3, 4.7, "Stage I: every client, locally", S["fixed"], "#f1f3f5"), (7.2, 4.7, "Stage II-A: each client retrains its expert", "#b45309", "#fff1da"), (12.1, 4.7, "Stage II-B: one student on a server", S["cin"], "#e3ecfb")]
rows = ["1. Data in", "2. Network", "3. Output", "4. Ground truth", "5. Loss"]
ys = [7.95, 6.6, 5.6, 4.55, 2.15]; hs = [1.45, 1.25, 0.9, 0.95, 2.3]
for x, w, h, ec, fc in cols: B(x, 9.45, w, 0.7, ec, fc); T(x + w / 2, 9.8, h, 11, "bold", col=ec)
for r, y, hh in zip(rows, ys, hs): T(0.2, y + hh / 2, r, 11, "bold", "left", S["cin"])
cells = [
 ["its own silo only: a subset of the attribute combinations (on Coloured MNIST, 10 clients, half of all digit-colour pairs on no client). Labels are sometimes masked so the model also learns each attribute on its own.",
  "its own silo again, plus the other clients' frozen models. A routing vector r chooses which peer supplies each attribute.",
  "no real data: samples the frozen teachers generate by running their own flows from noise (x-hat_t)."],
 ["a flow-matching model, one per client (a conditional network, its weights called theta). Trained.",
  "the same client network, trained again. The peers' models are frozen (stop-gradient), Eq. 13.",
  "one new network, the student. Trained. All teachers are frozen."],
 ["a velocity: the direction and speed to move a noisy picture toward a clean one.", "a velocity, as in Stage I.", "a velocity, matching the teacher's."],
 ["the true velocity of a straight path from noise to the real image, x1 - x0 (Eq. 9).", "the same true velocity (Eq. 9), plus the composition of the frozen peers' velocities, one per attribute (Eq. 12).", "the frozen teacher's velocity at the generated x-hat_t, treated as the truth (Eq. 15). This is the distillation."],
]
for ci, (x, w, _, ec, fc) in enumerate(cols):
    for ri in range(4): B(x, ys[ri], w, hs[ri], ec, "white"); T(x + 0.1, ys[ri] + hs[ri] / 2, W(cells[ri][ci], 52 if ri == 0 else 56), 8.4, ha="left")
    B(x, ys[4], w, hs[4], ec, "white")
losses = [("matches the true velocity, and makes the joint velocity equal the sum of the single-attribute velocities (Eqs. 10, 11):", r"$\mathcal{L}=\mathcal{L}_{FM}+\lambda\,\mathbb{E}\|v_\theta(x_t,y)-\hat v_\theta(x_t,y)\|^2$"),
          ("same, but the sum is built from the peers' frozen models, so each client's expert must agree with its peers (Eqs. 12, 14):", r"$\mathcal{L}_A=\mathcal{L}_{FM}+\lambda\,\mathbb{E}\|v^{(a)}_\theta(x_t,y)-z_\theta^{(r_0)}(x_t)\|^2$"),
          ("copies the teachers, plus the same independence penalty on the student itself (Eqs. 15 to 17):", r"$\mathcal{L}_B=\mathbb{E}\|v_\theta(\hat x_t,y)-\bar v^{(r)}(\hat x_t,y)\|^2+\lambda\,\mathcal{L}_{studentCI}$")]
for (x, w, _, ec, fc), (wd, eq) in zip(cols, losses):
    T(x + 0.1, ys[4] + 1.7, W(wd, 54), 8.4, ha="left"); T(x + w / 2, ys[4] + 0.7, eq, 11)
    T(x + 0.1, ys[4] + 0.2, "lambda: the strength of the penalty", 8, ha="left", col=S["fixed"])
B(0.2, 0.2, 16.6, 1.85, S["ink"], "white"); T(0.4, 1.88, "Moving parts", 11.5, "bold", "left", S["cin"])
mp = ["Networks trained: one per client in Stage I, the same networks again in II-A, or one new student in II-B. Frozen: the peers in II-A, every teacher in II-B.",
      "Distillation: yes in II-B (a student copies the teachers' velocities); no in II-A. Tricks: masked labels, the penalty weight lambda, the routing vector r, stop-gradient on peers, teacher flows run to make training samples.",
      "Cost: about 4 forward and 2 backward network passes per II-A training step, against 1 and 1 for the baselines (printed Table 3).   Sampling: Eq. 5 adds each attribute's velocity difference to the unconditional velocity."]
for i, s in enumerate(mp): T(0.4, [1.5, 1.0, 0.5][i], W(s, 175), 8.8, ha="left")
fig.savefig(f"{out}/dcfm-training-card.png", dpi=100, bbox_inches="tight", facecolor=S["bg"]); plt.close(fig)
