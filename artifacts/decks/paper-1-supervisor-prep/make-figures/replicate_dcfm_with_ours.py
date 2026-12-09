"""The experiment: our method inside DCFM's Coloured MNIST setting, step by step, with the same networks for every arm. A proposal; nothing here has been run, and Paper 1 runs are paused until Friday 11 December.
Setting (arXiv 2606.10153 section 6.1): 10 clients, 10 digits x 10 colours = 100 pairs, coverage 1/2 (half the pairs on no client), IID and Dirichlet(alpha 0.1) splits, FID on seen and unseen pairs, precision and recall; printed FID on unseen pairs 11.41 (IID), 9.29 (non-IID).
Our parts (supervisor.md D44 entries and paper1_interaction.py): label-masked networks in EDM2's style (one-hot, learned table), the plain sum digit + colour - unconditioned, the correction, our blind-free scorer for both attributes right.
DCFM has no public code, so arm B reimplements its objective from the paper's equations (Eqs. 8 to 14). Usage: python replicate_dcfm_with_ours.py <out_dir>
"""
import sys, textwrap, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, "make-figures")
from diagram_kit import *
out = sys.argv[1]; W = lambda s, n: "\n".join(textwrap.fill(l, n) for l in s.split("\n"))
fig, ax = plt.subplots(figsize=(17, 11)); ax.set_xlim(0, 17); ax.set_ylim(0, 11); ax.axis("off"); fig.patch.set_facecolor("#fbfaf6")
text(ax, 0.2, 10.6, "Replicating DCFM's setting with our method: the experiment, step by step", 19, "bold", "left")
text(ax, 0.2, 10.15, "A proposal, not run, parked as J5 behind J2 (design session, 9 December). Every arm shares the silos, networks and measures; only the fix to the sum differs.", 11.5, ha="left")
steps = [("1. The data and silos", "#6b7686", "#f1f3f5", "Coloured MNIST: 10 digits x 10 colours = 100 pairs. Half the pairs are on no client. 10 clients, split two ways: IID, and skewed (Dirichlet 0.1). Data never leaves a client.", "from DCFM section 6.1"),
         ("2. Stage I: one label-masked network per client", "#6b7686", "#f1f3f5", "Each client trains one network on its silo. Input: noisy picture, noise level, label slots (one-hot digit + one-hot colour, parts hidden by DCFM's mask). Output: a picture-sized guess. Same for every arm.", "label input: see the label figure"),
         ("3. The sum, from three calls", "#4c4f9c", "#eef0ff", "Call a Stage I network with digit only, colour only and nothing, and add digit + colour - nothing. This is DCFM's composition without a fix.", "arm A: plain sum"),
         ("4. The fix to the sum: three arms", "#b45309", "#fff7ee", "A: none. B: DCFM's fix, reimplemented from its equations (retrain against peers, or a student). C: ours: leave the networks, add a small learned correction, trained where the data is allowed to be (per client, peers frozen).", "the only step that differs"),
         ("5. Sampling", "#2b8a3e", "#f4fbf5", "The same sampler and the same number of steps for every arm. Start from noise, ask for an unseen pair such as yellow 0.", "same for all arms"),
         ("6. Measures", "#c92a2a", "#fff5f5", "FID on seen and on unseen pairs; our scorer for 'digit and colour both right'; precision and recall. Compared with the three arms side by side, and with DCFM's printed unseen FID 11.41 (IID), 9.29 (non-IID).", "printed numbers: a sanity check only")]
for i, (h, ec, fc, body, note) in enumerate(steps):
    y = 8.45 - i * 1.55; box(ax, 0.3, y, 11.2, 1.35, ec, fc); text(ax, 0.5, y + 1.05, h, 11, "bold", "left", ec); text(ax, 0.5, y + 0.45, W(body, 118), 8.9, ha="left"); text(ax, 11.3, y + 1.05, note, 8.4, ha="right", col="#6b7686")
    if i < 5: arrow(ax, (5.9, y - 0.02), (5.9, y - 0.18), "#1d2433", 1.8, 11)
# right column
box(ax, 11.9, 5.6, 4.9, 4.2, "#2b8a3e", "#f4fbf5"); text(ax, 14.35, 9.5, "What stays ours", 11.5, "bold", col="#2b8a3e")
for i, s in enumerate(("the sum: digit + colour - nothing", "a small correction (about 9.9 million weights), the only new part trained for the fix", "the correction's inputs: the noisy picture, the three guesses, the noise level, the asked labels", "the loss: the clean picture against sum + correction", "our scorer and our FID code")):
    text(ax, 12.1, 8.95 - i * 0.82, W("- " + s, 46), 8.6, ha="left")
box(ax, 11.9, 0.3, 4.9, 5.1, "#b45309", "#fff7ee"); text(ax, 14.35, 5.1, "What we must be honest about", 11.5, "bold", col="#b45309")
for i, s in enumerate(("DCFM has no public code: arm B is our reading of its equations, not its code", "their network architecture and FID details are not stated, so our networks differ from theirs: that is why all three arms share ours", "the number of samples behind their FID is not stated", "our networks use EDM2's denoising loss, not flow matching", "their printed numbers are a sanity check, not a head-to-head")):
    text(ax, 12.1, 4.55 - i * 0.82, W("- " + s, 44), 8.6, ha="left")
fig.savefig(f"{out}/replicate-dcfm-with-ours.png", dpi=100, bbox_inches="tight", facecolor="#fbfaf6"); plt.close(fig)
