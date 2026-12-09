import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
M=dict(family="monospace")
fig, axs = plt.subplots(1, 2, figsize=(14, 5.6), gridspec_kw=dict(width_ratios=[5, 3]))
def bars(ax, title, rows):
    labs=[r[0] for r in rows]; vals=[r[1] for r in rows]; cols=[r[2] for r in rows]
    y=range(len(rows))[::-1]
    ax.barh(list(y), vals, color=cols, edgecolor="#222222")
    for yy,v in zip(y,vals): ax.text(v+1.2, yy, f"{v:.1f}", va="center", fontsize=10, **M)
    ax.set_yticks(list(y)); ax.set_yticklabels(labs, fontsize=10, **M); ax.set_xlim(0,105)
    ax.set_xlabel("unseen combinations with digit AND colour right (%)", fontsize=9.5, **M)
    ax.set_title(title, fontsize=11.5, loc="left", weight="bold", **M)
    for s in ("top","right"): ax.spines[s].set_visible(False)
J="#9aa7b8"; C="#f2b27a"; O="#7aa7e0"
bars(axs[0], "CoInD's paper: Coloured MNIST, diagonal split (as printed)", [
 ("plain model, asked jointly  e(d,c)", 33.14, J),
 ("plain model, composed  e(d)+e(c)-e(0)", 7.40, C),
 ("LACE: one network per attribute, composed", 10.85, C),
 ("CoInD, composed  e(d)+e(c)-e(0)  (lambda 1)", 52.38, C),
 ("CoInD, asked jointly  e(d,c)  (lambda 0.5)", 68.82, J)])
bars(axs[1], "Our rebuild of that split (D44c)", [
 ("joint model  e(d,c)", 84.8, J),
 ("plain sum of experts", 20.1, C),
 ("plain sum + our correction", 28.0, O)])
fig.text(0.01, -0.11, "grey = one model asked for the pair directly;  orange = composed from one-attribute predictions;  blue = ours.\n"
 "Sources: CoInD Fig. 4a p. 8 and Table 7a p. 32 (coind-read-from-pdf.md); paper1-d44c-read/d44-read.md. The two panels use different palettes,\n"
 "scorers and networks, so compare within a panel, not across.", fontsize=9, style="italic", **M)
fig.tight_layout(); fig.savefig("/tmp/claude-328600100/s/469534930325/scratchpad/joint-vs-composed.png", dpi=120, bbox_inches="tight")
