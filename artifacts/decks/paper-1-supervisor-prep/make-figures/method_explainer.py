"""How the pieces of our best method work, with real pictures. Facts from the code docstrings and supervisor.md:
layout input: paper1_d11_layout.py (a (2, 64, 64) tensor of red and blue object-centre maps, Gaussian bumps of 1.5 pixels, peak 1, at each object's visible centre; taken from a training scene of the same count chosen by the case's seed; enters through a 3 by 3 convolution that starts at zero);
repair: paper1_layout_repair.py and repairs.jsonl of paper1-p1af-centre-repair-c2 (seeds 20001 and 20000); autoguidance: P1-di, P1-dj, P1-dk (guess g + w (d - g), w 1.5, steps 23 to 31, guide = the same network's early snapshot at one eighth of its training);
timeline: supervisor.md 30 November, 1 and 5 December. Usage: python method_explainer.py <out_dir>
"""
import sys, numpy as np, torch, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch, FancyArrowPatch
from PIL import Image
sys.path.insert(0, "make-figures")
out = sys.argv[1]; P = "/datasets/mmolefe/poe_repair_min/paper1/"; INK = "#1d2433"
def load(rel): return np.asarray(Image.open(P + rel).convert("RGB")) / 255.0
def base(w, h, title, sub):
    fig, ax = plt.subplots(figsize=(w, h)); ax.set_xlim(0, w); ax.set_ylim(0, h); ax.axis("off"); fig.patch.set_facecolor("#fbfaf6")
    ax.text(0.2, h - 0.4, title, fontsize=19, weight="bold", color=INK, va="center"); ax.text(0.2, h - 0.85, sub, fontsize=11.5, color=INK, va="center"); return fig, ax
def T(ax, x, y, s, size=10, wt="normal", ha="center", col=INK): ax.text(x, y, s, ha=ha, va="center", fontsize=size, weight=wt, color=col, linespacing=1.35, zorder=8)
def B(ax, x, y, w, h, ec=INK, fc="white", ls="-"): ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.1", fc=fc, ec=ec, lw=2, ls=ls, zorder=2))
def A(ax, p, q, c=INK, lw=2.2): ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=15, lw=lw, color=c, zorder=5))
def IM(ax, a, x, y, w, ec="#6b7686"): ax.imshow(a, extent=(x, x + w, y, y + w), zorder=3, interpolation="nearest"); ax.add_patch(Rectangle((x, y), w, w, fill=False, ec=ec, lw=1.8, zorder=4))
# ---------- 1. layout input
d = torch.load(P + "paper1-pack-joint4-touching/centre-maps.pt", map_location="cpu", weights_only=False); names = d["names"]; maps = d["maps"].numpy()
i = [k for k, n in enumerate(names) if n.startswith("count-2/")][5]; scene = load("paper1-pack-joint4-touching/s1/" + names[i]); m = maps[i]
fig, ax = base(17, 8.8, "The layout input: where the objects sit, as two small maps", "Not a picture of the objects: two 64 by 64 maps, one for red and one for blue, with a bright dot at each object's centre.")
T(ax, 2.2, 7.65, "1. A real joint scene", 12, "bold", col="#1c5fd6"); IM(ax, scene, 0.9, 4.7, 2.6); T(ax, 2.2, 4.4, "2 red and 2 blue, touching", 9, col="#6b7686")
T(ax, 7.0, 7.65, "2. Its object centres: two maps", 12, "bold", col="#1c5fd6")
for k, (c, nm) in enumerate(((0, "red map"), (1, "blue map"))):
    rgb = np.zeros((64, 64, 3)); rgb[..., 0 if c == 0 else 2] = m[c]; rgb = np.clip(rgb + 0.05, 0, 1); IM(ax, rgb, 5.3 + k * 2.5, 4.7, 2.3); T(ax, 6.45 + k * 2.5, 4.4, nm + "\n64 x 64", 9)
A(ax, (3.6, 6.0), (5.2, 6.0)); T(ax, 10.6, 5.5, "an object's centre is the mean of its visible pixels\n(from the renderer's object masks); a dot is a Gaussian\nbump 1.5 pixels wide, peak 1", 8.8, "normal", "left", "#6b7686")
B(ax, 0.4, 2.0, 7.2, 1.95, "#6b7686", "#f1f3f5"); T(ax, 0.6, 3.7, "Where the layout comes from", 11, "bold", "left", "#6b7686")
T(ax, 0.6, 2.85, "At sampling, each request is given the maps of one training scene with\nthe same count, picked by the request's seed through a fixed shuffle.\nThe 728 held-out scenes are never used. So it is joint data,\nused at sampling time.", 9, "normal", "left")
B(ax, 7.9, 2.0, 8.9, 1.95, "#4c4f9c", "#eef0ff"); T(ax, 8.1, 3.7, "How the correction uses it", 11, "bold", "left", "#4c4f9c")
T(ax, 8.1, 2.85, "The two maps go through one new 3 by 3 convolution and are added to the\nfirst convolution's output. That convolution starts at zero, so at the start\nthe correction behaves exactly as before; training teaches it what to do\nwith the maps.", 9, "normal", "left")
B(ax, 0.4, 0.2, 16.4, 1.7, "#c92a2a", "#fff5f5"); T(ax, 0.6, 1.6, "What it did, and what to be careful about", 11, "bold", "left", "#c92a2a")
T(ax, 0.6, 0.85, "Blind counts of 626 rose from 600 to 617 with contact kept (design D13). But 250 of the 626 pictures (0.40) are nearest to the training scene whose layout they were given:\nthe layout is followed, and partly that scene's look with it. The joint model we compare with is given the same layout input.", 9, "normal", "left")
fig.savefig(f"{out}/method-layout-input.png", dpi=100, bbox_inches="tight", facecolor="#fbfaf6"); plt.close(fig)
# ---------- 2. repair
fig, ax = base(17, 10.2, "The repair at step 14: look ahead, count, fix, hold", "Real cases (2 red and 2 blue asked). The picture at step 14 is too blurry to count, so the sampler looks ahead to the finished picture.")
cols = ["before", "preview", "edited", "after"]; heads = ["before: the sampler's\nguess at step 14", "preview: look-ahead\nto the finished picture", "edited: the repair\nwritten into the guess", "after: the guess re-read\nafter the shift"]
cases = [("020001", "Missing object: the preview shows 1 red where 2 were asked. A red object is copied to a free place."), ("020000", "Extra object: the preview shows 3 blue where 2 were asked. The smallest blue one is blanked out.")]
for c, h in enumerate(heads): T(ax, 2.6 + c * 3.6, 8.75, h, 10, "bold", col="#1c5fd6")
for r, (sd, note) in enumerate(cases):
    y = 5.5 - r * 3.2; T(ax, 8.6, y + 2.55, note, 9.6, "bold", col="#b45309")
    for c, nm in enumerate(cols):
        a = load(f"paper1-p1af-centre-repair-c2/rows/repairs/count-2/{sd}-{nm}.png"); IM(ax, a, 1.5 + c * 3.6, y, 2.2, "#2b8a3e" if nm == "after" else "#6b7686")
        if c < 3: A(ax, (3.8 + c * 3.6, y + 1.1), (4.9 + c * 3.6 - 0.2, y + 1.1), "#adb5bd", 1.6)
T(ax, 8.6, 1.5, "The noisy picture is shifted by the edit (the same as re-noising the edited guess with the noise the sampler already holds). The shift alone is mostly washed out,\nas the 'after' column shows, so the edited pixels are also held for 8 steps.", 9.4)
T(ax, 8.6, 0.7, "A missing object: a copy of that colour's median-size object, put in free floor space nearest the others (floor positions from where the lone experts put objects). A colour with no object at all is left alone.", 8.6, col="#6b7686")
fig.savefig(f"{out}/method-repair.png", dpi=100, bbox_inches="tight", facecolor="#fbfaf6"); plt.close(fig)
# ---------- 3. autoguidance
fig, ax = base(17, 9.6, "Autoguidance: push each expert away from a weaker copy of itself", "Used only on steps 23 to 31, after the counting is settled. It sharpens the picture; used earlier it moved the layout and lost objects.")
T(ax, 3.0, 8.2, "The rule (EDM2's autoguidance)", 12, "bold", col="#1c5fd6")
o = (0.9, 5.2); g = (3.0, 5.8); dm = (5.3, 7.2); gd = (6.3, 7.6)
A(ax, o, g, "#6b7686", 3); T(ax, 1.8, 5.0, "guide's guess g\n(a weaker copy)", 9, col="#6b7686")
A(ax, o, dm, "#1c7ed6", 3); T(ax, 4.4, 7.55, "the expert's own guess d", 9, col="#1c7ed6")
A(ax, o, gd, "#2b8a3e", 4.2); T(ax, 6.6, 8.0, "guided guess\ng + w (d - g)", 9.6, "bold", "left", "#2b8a3e")
T(ax, 0.4, 3.7, "w = 1.5: go 1.5 times the way from the guide to the expert.\nThe guide is the same network stopped early: an early snapshot\nat one eighth of its training, retrained for our experts because\nonly the final snapshots were kept. The vectors are made up,\nto show the idea.", 8.8, "normal", "left", "#6b7686")
T(ax, 12.5, 8.2, "Same requests, without and with it", 12, "bold", col="#1c5fd6"); T(ax, 12.5, 7.85, "the screen's own pictures: P1-cz without, P1-dk with", 8.8, col="#6b7686")
for k, sd in enumerate(("010000", "010001", "010002")):
    a1 = load(f"paper1-p1cz-screen/rows/count-2/{sd}.png"); a2 = load(f"paper1-p1dk-screen/rows-a-w1.5-s23-31/count-2/{sd}.png"); x = 9.3 + k * 2.5
    IM(ax, a1, x, 5.5, 2.2); IM(ax, a2, x, 2.8, 2.2, "#2b8a3e")
T(ax, 9.15, 6.6, "none", 9.4, "bold", "right", "#6b7686"); T(ax, 9.15, 3.9, "steps\n23 to 31", 9.4, "bold", "right", "#2b8a3e")
B(ax, 0.3, 0.2, 16.4, 2.1, "#1d2433", "white"); T(ax, 0.5, 1.95, "Why steps 23 to 31 (three registered trials, bars written before each run)", 11, "bold", "left", "#1c5fd6")
T(ax, 0.5, 1.15, "All steps: realism score (KID, lower is closer to real) fell from 647 to 284, but missing objects rose from 11 to 51 and contact and counts dropped.  Steps 16 to 31: still 43 missing objects.\nSteps 23 to 31: KID 647 to 298, missing objects 13, counts within 1, contact within 8.  So it goes after the steps that decide the layout and the counts, and before nothing else.", 9, "normal", "left")
fig.savefig(f"{out}/method-autoguidance.png", dpi=100, bbox_inches="tight", facecolor="#fbfaf6"); plt.close(fig)
# ---------- 4. timeline
fig, ax = base(17, 9.8, "The 32 steps of our best method, and why each choice sits where it does", "Step 0 is pure noise and step 31 the last. Each marker says what is done there and the evidence it came from.")
x0, x1 = 0.6, 16.4; sx = lambda s: x0 + (x1 - x0) * s / 31
ax.add_patch(Rectangle((sx(0), 6.9), sx(15) - sx(0), 0.8, fc="#e7f5ea", ec="#2b8a3e", lw=2, zorder=3)); ax.add_patch(Rectangle((sx(15), 6.9), sx(22) - sx(15), 0.8, fc="#fff1da", ec="#b45309", lw=2, zorder=3)); ax.add_patch(Rectangle((sx(22), 6.9), sx(31) - sx(22), 0.8, fc="#e3ecfb", ec="#1c5fd6", lw=2, zorder=3))
T(ax, (sx(0) + sx(15)) / 2, 7.3, "steps 0 to 15: layout and counts are decided", 10, "bold", col="#2b8a3e"); T(ax, (sx(15) + sx(22)) / 2, 7.3, "16 to 22: counts settle", 9.6, "bold", col="#b45309"); T(ax, (sx(22) + sx(31)) / 2, 7.3, "23 to 31: details", 10, "bold", col="#1c5fd6")
for s in (0, 14, 18, 22, 23, 31): ax.plot([sx(s)] * 2, [6.75, 7.85], color=INK, lw=1.2, zorder=4); T(ax, sx(s), 8.05, str(s), 9.5, "bold")
marks = [(sx(0.3), "Every step, from the start", "#2b8a3e", "The correction is applied twice per step. The layout map is an input throughout.", "Where the two passes go does not matter (counts right of 384): 2 per step 203; 3 on steps 0 to 15 then 1: 207; 3 on 8 to 23: 212; 3 on 16 to 31: 211."),
         (sx(14), "Step 14: repair", "#b45309", "Look ahead to the finished picture, count each colour, copy an object for a missing one, blank the smallest for an extra one, hold the edit 8 steps.", "Counts and layout are committed by about step 15. Reading the guess directly at step 14 is too blurry: 10 percent of cases show their final counts there."),
         (sx(18), "Step 18: repair again", "#b45309", "The same rule a second time (removing extras, adding missing ones).", "Part of the best version (P1-ah, repair at 14 and 18). I did not re-read its screen here; its look-ahead reads at steps 22, 25 and 28."),
         (sx(22), "Step 22: pick one of four tries", "#4c4f9c", "Four starting noises are run. A small learned counter counts the clean-picture guess at step 22; the first try with the asked count is kept.", "At step 22 the counter's count agrees with the final count on 0.99, 0.92 and 0.83 of tries for 2, 4 and 6 objects; at step 14 on only 0.16, 0.04 and 0.01."),
         (sx(27), "Steps 23 to 31: autoguidance", "#1c5fd6", "Each expert's guess is pushed away from a weaker copy of itself, weight 1.5.", "Tried on all steps and on 16 to 31 first; both lost objects. 23 to 31 halved the realism score with counts kept.")]
yy = [5.9, 4.9, 3.9, 2.9, 1.9]
for k, (x, h, ec, what, why) in enumerate(marks):
    y = 5.95 - k * 1.1; B(ax, 0.3, y - 0.45, 16.4, 0.95, ec, "white"); T(ax, 0.5, y + 0.22, h, 10.2, "bold", "left", ec); T(ax, 4.2, y + 0.2, what, 8.8, "normal", "left"); T(ax, 4.2, y - 0.2, "Evidence: " + why, 8.4, "normal", "left", "#6b7686")
T(ax, 0.3, 0.3, "These placements came from probes and registered screens (bars written before each run), not from theory. Source: the design notes in supervisor.md, 30 November to 5 December.", 9.2, "normal", "left", "#6b7686")
fig.savefig(f"{out}/method-timeline.png", dpi=100, bbox_inches="tight", facecolor="#fbfaf6"); plt.close(fig)
