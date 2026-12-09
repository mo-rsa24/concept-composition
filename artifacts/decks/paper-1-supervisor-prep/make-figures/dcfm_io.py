"""What goes in, what comes out and what it is compared with, per DCFM stage. Facts: arXiv 2606.10153 Eq. 9 (Stage I truth x1 - x0), Eq. 12 (peers' composed velocity), Eq. 15 (student copies the teacher at a sample the teacher generated), Eq. 16 (the student's own check). Usage: python dcfm_io.py <out_dir>
"""
import sys, textwrap, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, "make-figures")
from diagram_kit import *
out = sys.argv[1]; W = lambda s, n: "\n".join(textwrap.fill(l, n) for l in s.split("\n"))
fig, ax = plt.subplots(figsize=(17, 8.2)); ax.set_xlim(0, 17); ax.set_ylim(0, 8.2); ax.axis("off"); fig.patch.set_facecolor("#fbfaf6")
text(ax, 0.2, 7.8, "What goes in, what comes out, and what it is compared with", 19, "bold", "left")
text(ax, 0.2, 7.35, "On Coloured MNIST, per stage. The output is always a velocity: an arrow for every pixel, saying how to move the noisy picture toward a clean one.", 12, ha="left")
cols = [(0.3, 2.3, "Stage"), (2.7, 4.2, "What goes in"), (7.0, 3.0, "What comes out"), (10.2, 6.5, "What it is compared with (the ground truth)")]
for x, w, h in cols: text(ax, x, 6.8, h, 11.5, "bold", "left", "#1c5fd6")
rows = [("Stage I\n(each client)", "#6b7686", "#f1f3f5", "a noisy real picture from the client's own data, the time, and its labels (digit, colour), sometimes hidden", "a velocity for that noisy picture", "the true velocity of a straight path from noise to the real picture it came from, x1 - x0 (Eq. 9). Hiding a label leaves this target unchanged; the paper says it lets the network learn each attribute on its own."),
        ("DCFM-A\n(a client retrains)", "#b45309", "#fff1da", "the same, plus the other clients' frozen networks", "a velocity", "the same true velocity, and the composed velocity the peers would give for the same labels: the sum of their single-attribute guesses (Eq. 12)."),
        ("DCFM-B\n(the student)", "#4c4f9c", "#e5e8ff", "a noisy sample that a frozen teacher generated, with labels (some hidden). No real image.", "a velocity", "the teacher's own velocity at that same sample (Eq. 15), plus the student's own check that its guesses for digit and colour add up (Eq. 16)."),
        ("Sampling\n(no training)", "#2b8a3e", "#e7f5ea", "pure noise, and the asked digit and colour", "a picture, after many small steps", "nothing: this stage compares with nothing. Eq. 5 is the paper's rule for novel combinations; its sampler is not stated.")]
for i, (a, ec, fc, b, c, d) in enumerate(rows):
    y = 5.35 - i * 1.5; box(ax, 0.2, y, 16.5, 1.3, ec, fc); text(ax, 0.4, y + 0.65, a, 10.5, "bold", "left", ec)
    text(ax, 2.8, y + 0.65, W(b, 42), 9.2, ha="left"); text(ax, 7.1, y + 0.65, W(c, 26), 9.4, ha="left"); text(ax, 10.3, y + 0.65, W(d, 62), 9.0, ha="left")
text(ax, 0.2, 0.35, "Why the student has no real images: the teachers can generate their own samples, and the student only needs to match the teachers' velocities on them.", 10, ha="left")
fig.savefig(f"{out}/dcfm-io-table.png", dpi=100, bbox_inches="tight", facecolor="#fbfaf6"); plt.close(fig)
