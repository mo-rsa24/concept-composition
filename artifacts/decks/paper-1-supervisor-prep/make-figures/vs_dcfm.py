import sys, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from PIL import Image
out = sys.argv[1]
plt.rcParams.update({"font.family": "DejaVu Sans"})
def box(ax, x, y, w, h, text, fc="#fff", fs=9.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.005,rounding_size=0.01", fc=fc, ec="#222", lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)
fig = plt.figure(figsize=(15, 9.6)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
ax.text(0.01, 0.975, "Paper 1 against DCFM: what each method is allowed to see and to train, stage by stage", fontsize=14, weight="bold")
ax.text(0.01, 0.948, "DCFM read end to end (arXiv 2606.10153, pages cited); Paper 1 from supervisor.md and paper1_interaction.py. Neither has been run against the other.", fontsize=10)
stages = ["What is composed", "What each data holder sees", "Joint examples of the target", "What crosses between holders",
          "What is trained after the experts", "Are the experts changed?", "What happens to the interaction", "Benchmarks", "Headline number"]
P1 = ["separate objects in one picture that touch:\nk red + k blue, a red meeting a blue",
      "red expert: red-only scenes; blue expert:\nblue-only scenes; empty model: empty floor",
      "YES: 7,274 rendered joint touching scenes\ntrain the correction",
      "nothing during training; at the end the\nfinished experts' outputs are read",
      "a small correction network (9.9M weights)\nreading every expert's guess, + centre head",
      "no: all three stay frozen",
      "LEARNED and added: what the sum misses\nwhere objects touch (contact, counts)",
      "CLEVR-style scenes, 64x64, 626 touching\ntest cases, blind reviewer counts",
      "best single try: both counts right 442 of 626,\nred meets blue 562 (blind; B442)"]
DC = ["attributes of ONE thing: a digit and its colour;\ndiseases on one X-ray; start and end of a move",
      "each of n clients sees its own images with\nfull attribute labels (p2, Constraint 1)",
      "NO: the novel combinations appear on no\nclient (half of 100 unseen on Colored MNIST, p6)",
      "the models themselves: DCFM-A all-gathers\n1 to 3 rounds; DCFM-B uploads to a server (p9)",
      "DCFM-A: each expert again; DCFM-B: one new\nstudent on the experts' samples (p5-p6)",
      "yes: retrained (A) or replaced by a student (B)",
      "PUSHED TO ZERO: a penalty makes the joint\nvelocity equal the sum of single ones (Eq. 7, 12)",
      "Colored MNIST 28x28, OGBench robot moves,\nNIH chest X-ray 14 at 256x256 (p6-p8)",
      "Colored MNIST novel FID 11.41 (IID) against\n25.19 for finished experts (Table 1, p7)"]
y0, dy = 0.875, 0.092
ax.text(0.38, 0.905, "Paper 1", fontsize=13, weight="bold", ha="center", color="#1f4e9a")
ax.text(0.76, 0.905, "DCFM (Morshed and Boddeti, ICML 2026)", fontsize=13, weight="bold", ha="center", color="#7a3a00")
for i, (s, a, b) in enumerate(zip(stages, P1, DC)):
    y = y0 - i * dy
    ax.text(0.01, y - 0.035, s, fontsize=10.5, weight="bold", va="center")
    fa = "#d6e2f7"; fb = "#fbe3cc"
    if i in (2, 5, 6): fa, fb = "#cfe9cf", "#f6cccc"
    box(ax, 0.225, y - 0.075, 0.31, 0.077, a, fa); box(ax, 0.56, y - 0.075, 0.43, 0.077, b, fb)
ax.text(0.01, 0.004, "Green and red rows mark where the two differ in kind: Paper 1 uses joint examples, keeps its experts frozen and learns the interaction; "
        "DCFM sees no joint example of the target,\nretrains its experts, and removes the interaction by design. So the methods solve different problems and are not yet compared on a shared benchmark.", fontsize=10)
fig.savefig(f"{out}/paper-1-against-dcfm-what-each-sees.png", dpi=100); plt.close(fig)
