"""Can our method be compared on DCFM's own experiments? Source: DCFM section 4 (the toy: two attributes with two values, combination (2,1) never occurs; IID and non-IID partitions; baselines FedFlow with parameter averaging, DDM with one model per node and a router from marginal label statistics,
DFD with one model per node and energy-based routing; the local independence penalty is their Eq. 7 added to each node's loss), section 6 and the project's notes. The predictions are our reasoning, not results. Usage: python compare_on_dcfm_experiments.py <out_dir>
"""
import sys, textwrap, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Ellipse
sys.path.insert(0, "make-figures")
from diagram_kit import *
out = sys.argv[1]; W = lambda s, n: "\n".join(textwrap.fill(l, n) for l in s.split("\n"))
fig, ax = plt.subplots(figsize=(17, 10.6)); ax.set_xlim(0, 17); ax.set_ylim(0, 10.6); ax.axis("off"); fig.patch.set_facecolor("#fbfaf6")
text(ax, 0.2, 10.2, "Can our method be compared on DCFM's own experiments?", 19, "bold", "left")
text(ax, 0.2, 9.75, "Partly yes. The toy and Coloured MNIST can be run; the robot and X-ray experiments cannot. The catch is a difference of premise, shown on the left.", 11.5, ha="left")
# toy grid
text(ax, 2.7, 9.2, "Their toy: four combinations, one never seen", 11.5, "bold", col="#1c5fd6")
cells = {(0, 1): ("#1c7ed6", "(1,1) seen"), (0, 0): ("#37b24d", "(1,2) seen"), (1, 0): ("#f08c00", "(2,2) seen"), (1, 1): (None, "(2,1) never seen")}
x0, y0, cs = 0.7, 6.5, 1.15
for (cx, cy), (c, lab) in cells.items():
    ax.add_patch(Rectangle((x0 + cx * cs, y0 + cy * cs), cs, cs, fc=c or "#dee2e6", ec="white", lw=3, zorder=3)); text(ax, x0 + cx * cs + cs / 2, y0 + cy * cs + cs / 2, lab if c else "?", 8.8 if c else 15, "bold", col="white" if c else "#868e96")
text(ax, 3.55, 8.4, "", 8)
text(ax, 3.4, y0 + 1.15, W("Each attribute is seen only beside certain values: 'top' only on the left, 'right' only at the bottom.", 30), 8.8, ha="left")
box(ax, 0.3, 4.35, 5.3, 1.95, "#c92a2a", "#fff5f5"); text(ax, 0.45, 6.05, "Why our correction cannot fix this toy (our reasoning)", 9.8, "bold", "left", "#c92a2a")
text(ax, 0.45, 5.2, W("DCFM's own reason for the failure: the models do not treat the attributes as independent. DCFM adds a penalty that forces independence. Our correction does the opposite: it learns an interaction from the cells it has seen, and the missing cell is not among them. So we expect no help.", 62), 8.7, ha="left")
text(ax, 0.3, 4.05, "Their baselines, as their section 4 describes them:", 10, "bold", "left", "#1c5fd6")
yy = 3.65
for s_ in ("FedFlow: average the nodes' parameters (Tun et al. 2023)", "DDM: one model per node, routed by marginal label statistics (McAllister et al. 2025)", "DFD: one model per node, energy-based routing (Hahn and Lee 2025)", "each also with a local independence penalty (their Eq. 7)"):
    t_ = W("- " + s_, 66); n_ = t_.count("\n") + 1; text(ax, 0.4, yy - 0.12 * (n_ - 1), t_, 8.4, ha="left"); yy -= 0.3 * n_ + 0.12
# table
text(ax, 11.2, 9.35, "What each of their experiments needs from us", 11.5, "bold", col="#1c5fd6")
rows = [("Toy (2D)", "Yes, minutes", "a small 2D network per node, the same for every arm; reimplement their three baselines from section 4; our correction on the seen cells", "Expect no help. A boundary of our method, not a tuning problem.", "#c92a2a"),
        ("Coloured MNIST (their Table 1)", "Yes; parked as J5", "silos, label-masked networks, the same measures. Compare with their printed FID or reimplemented baselines", "Design session: the plain sum with Langevin steps may be our best arm.", "#b45309"),
        ("Their three baselines", "Yes, by reimplementing", "all three are described in their section 4; fidelity unchecked, no code", "Or compare only with their printed numbers, marked as mixed.", "#6b7686"),
        ("Robot planning", "No", "needs their robot environment and trajectories", "Skip.", "#868e96"),
        ("Chest X-rays", "Not now", "our both-findings scorer passes 159 of 1,061 real films; the run is unapproved", "Skip for Paper 1.", "#868e96")]
for i, (a, b, c, d, ec) in enumerate(rows):
    y = 7.55 - i * 1.5; box(ax, 6.1, y, 10.7, 1.4, ec, "white"); text(ax, 6.25, y + 1.05, a, 10, "bold", "left", ec); text(ax, 16.65, y + 1.05, b, 9.6, "bold", "right", ec)
    text(ax, 6.25, y + 0.62, W(c, 108), 8.6, ha="left"); text(ax, 6.25, y + 0.22, W(d, 108), 8.6, ha="left", col="#6b7686")
box(ax, 0.3, 0.1, 16.4, 1.15, "#1d2433", "white"); text(ax, 0.5, 1.0, "The adjustment that matters", 10.5, "bold", "left", "#1c5fd6")
text(ax, 0.5, 0.5, W("Our method learns an interaction; DCFM assumes there is none. Their benchmarks are built so the attributes are independent, which is where a learned correction has nothing true to learn. That fits our outside results, where the correction lost. It does not say our method is wrong on CLEVR, where touching is a real interaction.", 175), 8.8, ha="left")
fig.savefig(f"{out}/compare-on-dcfm-experiments.png", dpi=100, bbox_inches="tight", facecolor="#fbfaf6"); plt.close(fig)
