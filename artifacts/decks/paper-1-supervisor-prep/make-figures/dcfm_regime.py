"""DCFM regime and overview, picture-first. The central picture is the paper's own Figure 3 (arXiv 2606.10153, cropped): the toy with one missing combination, three baselines against DCFM.
Text from the abstract, introduction and section 6; the 2 by 2 schematic redraws the toy's data layout (their Figure 2: blue top-left, green bottom-left, orange bottom-right, nothing top-right).
Usage: python dcfm_regime.py <out_dir>
"""
import sys, textwrap, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch
from PIL import Image
sys.path.insert(0, "/home-mscluster/mmolefe/.claude/skills/zoom-ladder/scripts")
from annotated_explainer import ANNOTATED as S
out = sys.argv[1]
toy = np.asarray(Image.open("figures/dcfm-fig3-toy-missing-mode.png").convert("RGB"))
fig, ax = plt.subplots(figsize=(17, 9.8)); ax.set_xlim(0, 17); ax.set_ylim(0, 9.8); ax.axis("off"); fig.patch.set_facecolor(S["bg"])
def T(x, y, s, size=10.5, wt="normal", ha="center", col=None): ax.text(x, y, s, ha=ha, va="center", fontsize=size, weight=wt, color=col or S["ink"], family=S["font"], linespacing=1.35, zorder=6)
def B(x, y, w, h, ec, fc="white", ls="-"): ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.1", fc=fc, ec=ec, lw=2, ls=ls, zorder=2))
W = lambda s, n: "\n".join(textwrap.fill(l, n) for l in s.split("\n"))
T(0.2, 9.4, "DCFM: the problem it solves and the idea", 19, "bold", "left")
T(0.2, 8.95, "Several data holders, each seeing only part of the picture. Only trained models can be shared. The goal: combinations nobody saw.", 12, ha="left")
# left: schematic + literature
T(2.4, 8.5, "The regime, in the paper's toy", 12, "bold", col=S["cin"])
cells = {(0, 1): ("#1c7ed6", "(1,1)"), (0, 0): ("#37b24d", "(1,2)"), (1, 0): ("#f08c00", "(2,2)"), (1, 1): (None, "(2,1)")}
x0, y0, cs = 0.9, 6.3, 1.05
for (cx, cy), (c, lab) in cells.items():
    ax.add_patch(Rectangle((x0 + cx * cs, y0 + cy * cs), cs, cs, fc=c or "#dee2e6", ec="white", lw=3, zorder=3)); T(x0 + cx * cs + cs / 2, y0 + cy * cs + cs / 2, lab if c else "?", 11 if c else 16, "bold", col="white" if c else "#868e96")
T(x0 + cs, y0 - 0.3, "attribute 1: left or right", 9.2, col=S["fixed"]); T(x0 - 0.35, y0 + cs, "attribute 2:\ntop or\nbottom", 8.8, col=S["fixed"])
T(3.75, y0 + cs, W("Four combinations exist. No data holder has the top right (2,1). DCFM must still generate it.", 24), 9.8, ha="left")
B(0.2, 0.2, 5.0, 4.5, S["fixed"], "#f1f3f5"); T(2.7, 4.35, "What the literature offered", 10.5, "bold", col=S["fixed"])
lit = ["Federated learning averages parameters into one global model. That assumes the average is coherent, which fails on disjoint combinations.", "Mixture or product of experts composes independent models at sampling. Nothing guarantees how they fit together."]
for i, s in enumerate(lit): T(0.4, 3.35 - i * 1.55, W("- " + s, 46), 9.5, ha="left")
T(0.4, 0.65, "Datasets: Coloured MNIST (10 clients),\nrobot planning (2), chest X-rays (4).", 9, ha="left", col=S["fixed"])
# middle: their Figure 3
h = 7.55; w = h * toy.shape[1] / toy.shape[0]; ax.imshow(toy, extent=(5.5, 5.5 + w, 0.3, 0.3 + h), zorder=3, interpolation="lanczos"); ax.set_aspect("auto")
T(5.5 + w / 2, 8.2, "Their Figure 3: the same toy, three baselines and DCFM", 10.8, "bold", col=S["cin"])
# right: idea
xr = 5.5 + w + 0.3
B(xr, 3.2, 16.85 - xr, 5.2, S["chid"], "#e7f5ea"); T(xr + (16.85 - xr) / 2, 8.05, "How to read it, and DCFM's idea", 11.5, "bold", col=S["chid"])
T(xr + 0.15, 6.75, W("Circled: the combination no holder has. Top three rows: the baselines. Bottom row: DCFM. In their caption the baselines fail to recover the circled mode and DCFM recovers it, in both the IID and non-IID splits.", 36), 9.4, ha="left")
T(xr + 0.15, 4.95, W("Idea: make the attributes behave independently across all holders: the joint guess equals the sum of the single-attribute guesses, enforced by a penalty, with no data exchanged.", 36), 9.4, ha="left")
B(xr, 0.3, 16.85 - xr, 2.7, S["fixed"], "white"); T(xr + 0.15, 2.65, "Two variants", 10.5, "bold", "left", S["cin"])
T(xr + 0.15, 1.9, W("DCFM-A: each holder retrains its own expert against its peers' frozen models.", 36), 9.2, ha="left", col="#b45309"); T(xr + 0.15, 0.95, W("DCFM-B: one student on a server copies all the experts' velocities, with the same penalty.", 36), 9.2, ha="left", col=S["cin"])
fig.savefig(f"{out}/dcfm-regime-overview.png", dpi=100, bbox_inches="tight", facecolor=S["bg"]); plt.close(fig)
