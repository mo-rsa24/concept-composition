import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
W, H = 16, 13.0
fig, ax = plt.subplots(figsize=(W, H)); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
M = dict(family="monospace")
def box(x, y, w, h, t, fc="#ffffff", fs=10, ec="#222222", lw=2, ha="center"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.03,rounding_size=0.08", fc=fc, ec=ec, lw=lw))
    ax.text(x + (w/2 if ha=="center" else 0.15), y + h/2, t, ha=ha, va="center", fontsize=fs, **M)
def arr(x1, y1, x2, y2, c="#222222"):
    ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="-|>", color=c, lw=1.6))
# the shared term
ax.text(0.2, 12.65, "Four methods, one term: what the plain sum misses", fontsize=15, weight="bold", **M)
box(0.2, 11.0, 15.6, 1.1, "", fc="#f6f6f6")
ax.text(0.45, 11.7, r"$D_{\mathrm{joint}} \;=\; (D_{\mathrm{red}} + D_{\mathrm{blue}} - D_{\mathrm{empty}}) \;+\; \delta$", fontsize=15)
ax.text(8.6, 11.55, "bracket = the plain sum (product of experts)\nδ = what the plain sum misses (interaction plus\n     sampling gap). Each method decides what to do with δ.", fontsize=10.5, va="center", **M)
cols = [
 ("CoInD", "#fff1e6", "δ pushed to 0",
  "one labelled dataset: every\nimage carries ALL labels;\nsome combinations missing\n(every value seen, Def. 1)",
  "ONE classifier-free network\n(8.2 M weights), asked 4 ways:\nboth labels, digit only,\ncolour only, no label",
  r"$L_{\mathrm{score}} + \lambda\,\|\epsilon(d,c)-[\epsilon(d)+\epsilon(c)-\epsilon(\varnothing)]\|^2$" "\n" "only at SEEN combinations\n(Alg. 1; λ from 0.2 to 100)",
  "Composed GLIDE's sum:\nε(d) + ε(c) − ε(∅)\nDDIM, 100 to 150 steps",
  "no separate joint model,\nno teacher: its OWN both-\nlabel output must equal\nits one-label sum"),
 ("DCFM", "#fff1e6", "δ pushed to 0",
  "separate silos (10 clients,\nMNIST); each image carries\nALL labels; silos lack\ncombinations, not labels",
  "each client's expert is\nitself joint-conditional\nA: retrain vs frozen peers\nB: distil one student",
  r"$L_{\mathrm{FM}} + \lambda\,\|v(x,y)-\hat v(x,y)\|^2$" "\n" r"$\hat v = v(x)+\sum_i (v(x,y_i)-v(x))$" "\n" r"same network gives $v(x,y)$",
  "not stated in the paper\n(sampler, guidance and\narchitecture all missing)",
  "teacher = the experts (B),\nnever a pooled joint model;\nthe paper assumes the\ninteraction is 0 (Eq. 1)"),
 ("CFGComposer", "#eaf6ea", "δ estimated, added",
  "experts on big single-\ncondition sets; a WHOLE\njoint model trained on\n775 joint clips",
  "experts frozen;\njoint model as large\nas an expert",
  r"plain $x_0$ loss for the joint model" "\n" r"$\delta \approx \epsilon_{\mathrm{joint}} - \epsilon_{\mathrm{PoE}}$",
  r"$\epsilon_{\mathrm{PoE}} + 0.7\,(\epsilon_{\mathrm{joint}} - \epsilon_{\mathrm{PoE}})$" "\n" "both run at every step",
  "YES: the correction comes\nfrom a joint model\n(from our reading note;\nPDF not yet on disk)"),
 ("Ours (Paper 1)", "#eaf1ff", "δ learned, added",
  "lone scenes for each expert;\na FEW joint scenes\n(800 to 1,300 in the\ndata-size runs)",
  "3 experts frozen;\na small correction\n(9.9 M weights) reads\neach expert's guess",
  r"$\|D_{\mathrm{sum}} + \delta_\phi - x_0\|^2$ (EDM2 weighted)" "\n" "learn δ directly from\nthe joint scenes",
  r"$D_{\mathrm{sum}} + \delta_\phi$" "\n" "no joint model at all",
  "no joint model, no teacher:\nδ learned straight\nfrom the data"),
]
rows = [("data", 8.1, 1.6), ("trained", 6.35, 1.5), ("loss", 4.45, 1.65), ("sampling", 2.85, 1.35), ("joint model\nor teacher?", 1.0, 1.6)]
cw, x0 = 3.4, 1.75
for j, (name, fc, verdict, *cells) in enumerate(cols):
    x = x0 + j * (cw + 0.12)
    box(x, 10.3, cw, 0.55, name, fc=fc, fs=12)
    vc = "#b00020" if "0" in verdict else "#1a6b2a"
    ax.text(x + cw/2, 9.98, verdict, ha="center", va="center", fontsize=11, weight="bold", color=vc, **M)
    for (lab, y, h), t in zip(rows, cells):
        box(x, y, cw, h, t, fs=9.6)
for lab, y, h in rows:
    ax.text(0.2, y + h/2, lab, va="center", fontsize=10.5, weight="bold", **M)
ax.text(0.2, 0.05, "CoInD and DCFM read from their PDFs, figures included (coind-read-from-pdf.md, dcfm-read-from-pdf.md). Their zero means zero examples of the TEST\ncombination: every training image carries all labels. DCFM's X-ray experiment holds out no combination at all.", fontsize=9, style="italic", **M)
fig.savefig("/tmp/claude-328600100/s/469534930325/scratchpad/four-methods-one-term.png", dpi=115, bbox_inches="tight")
