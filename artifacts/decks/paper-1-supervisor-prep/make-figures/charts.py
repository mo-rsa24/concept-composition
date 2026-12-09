import sys, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
out = sys.argv[1]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
# counts right (blind) against compute
pts = [("Method A, 1 try", 1.0, 354, "#777777"), ("object-centre head, 1 try", 1.0, 401, "#777777"),
       ("preference fine-tune, 1 try", 1.0, 376, "#777777"), ("layout repair on Method A", 1.055, 405, "#777777"),
       ("B442: centre head + repair", 1.056, 442, "#1f4e9a"), ("B442, repair twice", 1.107, 456, "#777777"),
       ("Method A, best of 4", 4.0, 474, "#e69500"), ("B442, best of 4", 4.22, 514, "#1f7a1f")]
fig, ax = plt.subplots(figsize=(10, 6))
for name, x, y, c in pts:
    ax.scatter([x], [y], s=70, color=c, zorder=3)
    dx = 0.06 if x < 2 else -0.06; ha = "left" if x < 2 else "right"
    yo = {405: 8, 401: -5}.get(y, 0)
    ax.annotate(f"{name}: {y}", (x, y), xytext=(x + dx, y + yo), va="center", ha=ha, fontsize=9.5)
ax.axhline(407, color="#c0392b", ls="--", lw=1); ax.text(3.1, 398, "joint model, same 7,274 scenes, with layout repair: 407 at 0.2x compute (one try; best of 5 reads 606, P1-dd)", color="#c0392b", fontsize=9, ha="center", va="top")
ax.axhline(0, color="k", lw=0.5)
ax.set_xlim(0.7, 4.8); ax.set_ylim(330, 540)
ax.set_xlabel("compute per picture, in multiples of Method A's network calls (Method A = 315 calls)")
ax.set_ylabel("test cases with both counts right, of 626 (blind reviewer count)")
ax.set_title("Counts right against compute, blind counts on the 626 touching test cases\n(plain sum: 0 usable; every touching picture a purple blend)", fontsize=11)
ax.grid(alpha=0.3)
fig.text(0.01, 0.005, "Sources: supervisor.md blind rounds P1-ad, P1-af, P1-aq (2 Dec); compute from the 05:51 entry. Layout repair's 1.055 is 'about 5.5 percent more calls' (P1-x).", fontsize=8.5)
fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(f"{out}/findings-counts-against-compute.png", dpi=110); plt.close(fig)

# where next
def box(ax, x, y, w, h, text, fc="#fff", fs=9.2, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.005,rounding_size=0.012", fc=fc, ec="#222", lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, weight="bold" if bold else "normal")
def arr(ax, a, b):
    ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="-|>", lw=1.2, color="#333"))
fig = plt.figure(figsize=(15, 9)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
ax.text(0.01, 0.965, "Where the method can go next. Colour = state: green measured, yellow planned with bars written, grey not designed yet.", fontsize=13, weight="bold")
G, Y, Gr = "#d9f0d9", "#fdf2c4", "#e8e8e8"
box(ax, 0.36, 0.45, 0.28, 0.13, "Paper 1 core (now)\nCLEVR 64x64, red and blue experts frozen,\nlearned correction + centre head + layout repair\n442 single try, 514 best of 4 (blind, of 626)", "#d6e2f7", 10, True)
ax.text(0.01, 0.90, "A. Other interactions, each its own experiment", fontsize=11, weight="bold")
inter = [("contact: red meets blue\n562 of 626 blind (B442);\n552 also cleanly in front", G), ("occlusion: who is in front\nloose call only; strict blind call not run", Y),
         ("light and shadow: one object\nshades the other; not measured", Gr), ("colour: bleeding between\ntouching objects; not measured", Gr),
         ("overlap: one inside or through\nthe other; not measured", Gr)]
for i, (t, c) in enumerate(inter):
    box(ax, 0.01 + i * 0.198, 0.76, 0.185, 0.11, t, c); arr(ax, (0.10 + i * 0.198, 0.76), (0.5, 0.58))
ax.text(0.01, 0.155, "B. (row above) The wider Paper 1 plan (step 79, approved, not started; bars in code first)", fontsize=11, weight="bold")
wide = [("Colored MNIST against DCFM\n50 of 100 combinations seen;\nboth attributes present >= 0.9\nof seen; FID only if protocol matches", Y),
        ("two-digit MNIST\nhalf the 100 digit pairs seen;\nboth present >= 0.9", Y),
        ("blue squares with red circles\ncombination defined by owner;\ncontact and both present", Y),
        ("X-ray: cardiomegaly + effusion\nexperts + correction against a model\ntrained on 611 real joint films;\nscorer AUC >= 0.75 first", Y)]
for i, (t, c) in enumerate(wide):
    box(ax, 0.01 + i * 0.248, 0.19, 0.235, 0.15, t, c); arr(ax, (0.5, 0.45), (0.13 + i * 0.248, 0.34))
box(ax, 0.72, 0.47, 0.27, 0.11, "Paper 2: controls for one interaction,\nidentity (two clear animals), on SDXL with CO3;\nidentity dial so far inconclusive / null", Gr)
arr(ax, (0.64, 0.515), (0.72, 0.525))
box(ax, 0.01, 0.47, 0.27, 0.11, "Paper 3: ecological and clinical validity\nof composed X-rays: does one finding hide\nanother; reader study; nodule + TB pair", Gr)
arr(ax, (0.36, 0.515), (0.28, 0.525))
ax.text(0.01, 0.06, "Sources: plans/paper-1-clevr-touching/plans/02-widen-to-four-setups-and-dcfm.md (steps 1 to 4, 'What moves to Paper 3'); supervisor.md (contact 562; nodule detector AUC 0.693 against 0.75);\n"
        "state-of-both-papers.md (Paper 2). The interaction list in row A is the owner's; only contact has a blind number.", fontsize=9)
fig.savefig(f"{out}/next-where-the-method-can-go.png", dpi=100); plt.close(fig)
