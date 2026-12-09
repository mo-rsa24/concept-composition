"""What DCFM claims, against what, measured by what, and how it did. Source: arXiv 2606.10153 abstract and contributions (section 1), sections 4 and 6, and the project's DCFM note (all 56 table cells read twice). Our caveats are marked as ours.
Usage: python dcfm_claims.py <out_dir>
"""
import sys, textwrap, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, "make-figures")
from diagram_kit import *
out = sys.argv[1]; W = lambda s, n: "\n".join(textwrap.fill(l, n) for l in s.split("\n"))
fig, ax = plt.subplots(figsize=(17, 10.0)); ax.set_xlim(0, 17); ax.set_ylim(0, 10.0); ax.axis("off"); fig.patch.set_facecolor("#fbfaf6")
text(ax, 0.2, 9.6, "What DCFM claims, against what, measured by what, and how it did", 19, "bold", "left")
text(ax, 0.2, 9.15, "In the authors' words (abstract): DCFM 'substantially outperforms federated learning and mixture-of-experts baselines' on three kinds of task.", 11.5, ha="left")
cols = [(0.3, 3.5, "The claim"), (4.0, 3.6, "Against what"), (7.8, 3.6, "Measured by"), (11.6, 5.1, "The result")]
for x, w, h in cols: text(ax, x, 8.6, h, 12, "bold", "left", "#1c5fd6")
rows = [("1. Models trained separately in separate silos do not compose: they pick up false links between attributes and their velocities do not fit together (their section 4).", "a toy with one missing combination: FedFlow, Decentralized Diffusion Models (DDM), Diffusion Federated Dataset (DFD)", "whether the missing mode is generated (their Figure 3)", "all three baselines fail to produce it; DCFM produces it, IID and non-IID", "#6b7686", "#f1f3f5"),
        ("2. Making the attributes conditionally independent across silos, with no data exchanged, fixes it. Two ways: DCFM-A (each client retrains against its peers) and DCFM-B (one student).", "the same baselines, and each with a local independence penalty added", "FID on combinations no client saw, on Coloured MNIST (lower is better)", "DCFM 9 to 12 against 18 to 38 for the baselines. On seen combinations DCFM is not best.", "#b45309", "#fff7ee"),
        ("3. It works across image generation, robot planning and medical images.", "the same baselines", "robot: success rate on held-out moves; X-rays: FID and a utility score", "robot (non-IID): 53 to 55 percent against 30. X-rays: FID similar, utility higher, plot points only, and no combination is held out.", "#2b8a3e", "#f4fbf5")]
for i, (c, a, m, r, ec, fc) in enumerate(rows):
    y = 6.65 - i * 1.95; box(ax, 0.2, y, 16.6, 1.75, ec, fc)
    text(ax, 0.35, y + 0.88, W(c, 40), 9.2, ha="left"); text(ax, 4.1, y + 0.88, W(a, 38), 9.0, ha="left"); text(ax, 7.9, y + 0.88, W(m, 38), 9.0, ha="left"); text(ax, 11.7, y + 0.88, W(r, 54), 9.2, ha="left", col=ec)
box(ax, 0.2, 0.15, 16.6, 1.65, "#c92a2a", "#fff5f5"); text(ax, 0.4, 1.55, "What the claims do not say (our reading of the paper and our note)", 11, "bold", "left", "#c92a2a")
text(ax, 0.4, 0.82, W("They are all against federated or mixture-of-experts methods. The table rows in our note include no model trained on pooled data, so we cannot tell how close DCFM gets to one: on Coloured MNIST our own pooled joint model scores 0.987 both-right on unseen pairs. The number of samples behind each FID is not stated. The X-ray results are plot points with no table, and the X-ray test holds out no combination. The sampler and the MNIST architecture are not stated. DCFM-A costs more to train (about 4 forward and 2 backward passes per step) and to sample from.", 190), 9.2, ha="left")
fig.savefig(f"{out}/dcfm-claims.png", dpi=100, bbox_inches="tight", facecolor="#fbfaf6"); plt.close(fig)
