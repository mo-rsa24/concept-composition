#!/usr/bin/env python3
"""Write the code-walk files for Paper 1's best method from the code and numbers.json.

    /home-mscluster/mmolefe/miniforge3/envs/co3/bin/python gen_codewalk.py            # spec, code JSON, manifest
    /home-mscluster/mmolefe/miniforge3/envs/co3/bin/python gen_codewalk.py <drawn.svg> # also the role-coloured SVG

Reads four files of 2-classifier-guidance/scripts/paper1/ byte for byte and never edits them. Each section's lines are
found by the text they start and end with, from a given line on, and the first line is asserted, so a wrong line number
cannot reach the page. Every number in a caption, a box or an equation is read from ../numbers.json (make_numbers.py) or
computed by the project's own code (paper1_sample.sigmas, paper1_layout_repair.preview_steps and the constants of the
four files). Writes the HLD spec, paper1-best-method-code.json, codewalk.json and, given the SVG draw_hld.py drew,
that SVG with each box coloured by its role in ladder.json's colour key.
"""
import json
import math
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = Path("/home-mscluster/mmolefe/Playground/PhD/concept-composition")
CODE = REPO / "2-classifier-guidance/scripts/paper1"
sys.path.insert(0, str(CODE))
import paper1_sample as ps  # noqa: E402
import paper1_layout_repair as lr  # noqa: E402

STEM = "paper1-best-method-one-picture-high-level-design-explainer"
DRAWN = Path(sys.argv[1]) if len(sys.argv) > 1 else None
N = json.loads((HERE.parent / "numbers.json").read_text())
KEY = json.loads((HERE.parent / "ladder.json").read_text())["colour_key"]
BLUE, GREEN, RED, ORANGE, GREY = KEY["input"], KEY["hidden"], KEY["output"], KEY["method_own_part"], KEY["frozen"]

FILES = {
    "inter": "2-classifier-guidance/scripts/paper1/paper1_interaction.py",
    "repair": "2-classifier-guidance/scripts/paper1/paper1_layout_repair.py",
    "best": "2-classifier-guidance/scripts/paper1/paper1_best_sampler.py",
    "pick": "2-classifier-guidance/scripts/paper1/paper1_improved_sampler.py",
}
TEXT = {k: (REPO / v).read_text() for k, v in FILES.items()}
LINES = {k: t.split("\n") for k, t in TEXT.items()}


def L(f, first, last, after=1, nth_last=1):
    """1-based [a, b]: the first line at or after `after` containing `first`, to the nth_last line from there containing `last`."""
    ls = LINES[f]
    a = next(i for i in range(after - 1, len(ls)) if first in ls[i])
    hits = [i for i in range(a, len(ls)) if last in ls[i]]
    b = hits[nth_last - 1]
    return [a + 1, b + 1]


def const(f, name):
    """The value a module-level `NAME = value` line sets, read from the file's text."""
    m = re.search(rf"^{name}\s*=\s*([^#\n]+)", TEXT[f], re.M)
    return m.group(1).strip()


# numbers ---------------------------------------------------------------------------------------------------------------
D, S, C = N["delta"], N["sampler"], N["case"]
w, w2, skip, cin, out_ch = D["width"], 2 * D["width"], D["skip_join_channels"], D["input_channels"], D["out_channels"]
lev = D["levels"]
SIG = [float(v) for v in ps.sigmas("cpu")]
r = S["repair_step"]
sig_r = SIG[r]
SD = float(const("inter", "SIGMA_DATA"))
c_in = lambda s: 1 / math.sqrt(SD ** 2 + s ** 2)
c_out = lambda s: s * SD / math.sqrt(s ** 2 + SD ** 2)
prev = lr.preview_steps(r, S["preview_steps"])
assert S["steps"] == ps.STEPS and S["sigma_max"] == ps.SIGMA_MAX and S["applications"] == lr.APPLICATIONS
assert r == lr.REPAIR_STEP and S["preview_steps"] == lr.PREVIEW_STEPS
EVALS = lr.EVALS_BASE
TRY_OFFSET = int(const("best", "TRY_OFFSET").replace("_", ""))
n_expert = lr.EXPERT_CALLS_PER_EVAL
fmt = lambda v: f"{v:,}"
f2 = lambda v: f"{v:.2f}"
act = C["action"]
learned = C["learned_per_try"]
k = C["count"]
pc = C["preview_counts"]

# colours and symbols ---------------------------------------------------------------------------------------------------
col = lambda c: (lambda s: rf"\textcolor{{{c}}}{{{s}}}")
Bl, Gr, Rd, Or, Gy = col(BLUE), col(GREEN), col(RED), col(ORANGE), col(GREY)
x = Bl("x")
Dr, Db, De = Gy(r"D_{\text{red}}"), Gy(r"D_{\text{blue}}"), Gy(r"D_{\text{empty}}")
dl = Or(r"\delta")
Fm = Or("F")
e = Gr("e")
Dn = Rd(r"D_{\text{new}}")
T = lambda tex, name, colour=None: {"tex": tex, "name": name, **({"colour": colour} if colour else {})}
t_x = T("x", "the noisy picture, 3 × 64 × 64, at noise level σ", BLUE)
t_sig = T(r"\sigma", "the noise level of this evaluation (80 at step 0, 0 after step 31)")
t_k = T("k", "the asked count: k red and k blue objects")
t_D = T(r"D_{\text{red}}, D_{\text{blue}}, D_{\text{empty}}", "the three frozen experts' guesses of the clean picture: k red objects alone, k blue alone, the empty floor", GREY)
t_dl = T(r"\delta", "the trained correction's output, a 3-channel picture added to the plain sum", ORANGE)
t_F = T("F", "the correction network's raw 3-channel map, before c_out(σ)", ORANGE)
t_e = T("e", "the conditioning vector, 256 values made from σ and k", GREEN)
t_Dn = T(r"D_{\text{new}}", "the corrected guess of the clean picture the sampler steps with", RED)
pic = lambda f, cap, alt=None, **kw: {"file": f, "caption": cap, "alt": alt or cap, **kw}
P = "pictures/"
case_line = f"Seed {C['seed']}, asked {k} red and {k} blue"
preview_pics = [
    pic(P + f"seed{C['seed']}-step14-before.png", f"{case_line}: D at step {r}, the predicted clean picture, too blurred to count"),
    pic(P + f"seed{C['seed']}-step14-preview.png", f"The {S['preview_steps']}-step look-ahead from step {r}: the blob counter reads "
        f"{pc[0]} red and {pc[1]} blue, because the tall red stack is one component"),
]
edit_pics = [
    pic(P + f"seed{C['seed']}-step14-edited.png", f"D' with one red copy of {act['pixels']} pixels pasted from "
        f"({act['from'][0]}, {act['from'][1]}) to ({act['to'][0]}, {act['to'][1]}) (row, column)"),
    pic(P + f"seed{C['seed']}-step14-after.png", f"D re-evaluated at the shifted x: the pasted copy shows only faintly, "
        f"which is why the edited pixels are held for {S['hold']} steps"),
]
try_pics = [pic(P + f"seed{C['seed']}-try{j}.png",
                f"Try {j}, from seed {C['seed']} + {fmt(TRY_OFFSET)} × {j}: the learned counter reads {learned[j][0]} red, {learned[j][1]} blue"
                + (" (picked)" if j == C["picked_try"] else ""))
            for j in range(S["tries"])]

sections = {f: [] for f in FILES}


def sec(f, sid, title, lines, boxes, why, math_=None, terms=None, pictures=None):
    first = LINES[f][lines[0] - 1]
    s = {"id": sid, "title": title, "lines": lines, "boxes": boxes, "why": why, "docs": "none"}
    if math_:
        s["math"] = math_
    if terms:
        s["terms"] = terms
    if pictures:
        s["pictures"] = pictures
    s["_first"] = first
    sections[f].append(s)


# 1. paper1_interaction.py: the correction and the corrected denoiser -----------------------------------------------------
sec("inter", "net-init", "1.1 InteractionNet.__init__: the correction's layers",
    L("inter", "class InteractionNet(nn.Module):", "self.attn = Attention16(2 * w, groups=groups)"), ["deltanet", "cond"],
    f"Builds the correction δ as a small U-Net of base width w. At the width the checkpoint carries, {w} (loaded in 3.1), "
    f"conv_in reads {cin} channels at "
    f"{lev[0][1]} × {lev[0][1]}; enc keeps {lev[0][0]} channels there; mid holds {lev[1][0]} channels at {lev[1][1]} × {lev[1][1]}; "
    f"dec reads the upsampled {lev[1][0]} joined to the {lev[0][0]}-channel skip, {skip} channels, and conv_out returns {out_ch}. "
    "conv_out starts at zero, so a newly built δ is exactly 0 and the denoiser is the plain sum.",
    [rf"{dl}(x,\sigma,k,{Dr},{Db},{De}) = c_{{\text{{out}}}}(\sigma)\,{Fm}\big(c_{{\text{{in}}}}(\sigma)\,{x},\ {Dr},\ {Db},\ {De};\ \sigma,\ k\big)",
     rf"\text{{conv\_in}}: {cin} \to {lev[0][0]}\ ({lev[0][1]}\times{lev[0][1]}),\quad \text{{enc}}: {lev[0][0]} \to {lev[0][0]}",
     rf"\text{{mid}}: {lev[0][0]} \to {lev[1][0]}\ ({lev[1][1]}\times{lev[1][1]}),\quad \text{{dec}}: {lev[1][0]} + {lev[0][0]} = {skip} \to {lev[0][0]},\quad \text{{conv\_out}}: {lev[0][0]} \to {out_ch}",
     rf"\text{{conv\_out}} = 0 \text{{ at the start}} \;\Rightarrow\; {dl} = 0"],
    [t_x, t_sig, t_k, t_D, t_dl, t_F])

sec("inter", "raw", "1.2 InteractionNet.raw: F, the map before c_out",
    L("inter", "def raw(self, x, sigma, count, d_red, d_blue, d_empty):", "return self.conv_out(h)"),
    ["x", "experts", "cond", "deltanet"],
    f"Runs the layers in order. The conditioning e is one vector of {D['cond_values']} values made from σ and k and handed to "
    f"every Block. The picture input is four 3-channel pictures stacked into {cin} channels: the scaled noisy picture and the "
    "three experts' guesses. The skip s is kept at full size and joined back after the middle.",
    [rf"{e} = \text{{MLP}}\big([\,\text{{fourier}}(\sigma),\ \text{{onehot}}(k)\,]\big),\quad {D['fourier']} + {D['count_onehot']} \to {D['cond_values']}",
     rf"h_0 = \text{{conv\_in}}\big([\,c_{{\text{{in}}}}(\sigma)\,{x},\ {Dr},\ {Db},\ {De}\,]\big),\quad 3+3+3+3 = {cin} \to {lev[0][0]}",
     rf"s = \text{{enc}}_2(\text{{enc}}_1(h_0, {e}), {e})\quad ({lev[0][0]} \times {lev[0][1]} \times {lev[0][1]})",
     rf"m = \text{{mid}}_2(\text{{mid}}_1(\text{{pool}}(s), {e}), {e})\quad ({lev[1][0]} \times {lev[1][1]} \times {lev[1][1]})",
     rf"{Fm} = \text{{conv\_out}}\big(\text{{dec}}_2(\text{{dec}}_1([\,\text{{up}}(m),\ s\,], {e}), {e})\big)\quad ({skip} \to {lev[0][0]} \to {out_ch})"],
    [t_x, t_D, t_e, t_F],
    [pic("../network-view/02-inside-delta.png", f"Rung 0.5: inside δ on seed {C['seed']} at step {r}, the four input "
         "pictures, the feature maps as slabs, the skip, the conditioning into every Block, and δ itself", wide=True)])

sec("inter", "forward", "1.3 InteractionNet.forward: δ = c_out(σ) F",
    L("inter", "def forward(self, x, sigma, count, d_red=None, d_blue=None, d_empty=None):", "return c_out("),
    ["deltanet"],
    "Multiplies F by c_out(σ), so the network's output is read on the scale of a clean picture at every noise level, the way "
    "EDM2's preconditioning scales a denoiser's output.",
    [rf"{dl} = c_{{\text{{out}}}}(\sigma)\;{Fm}(\dots)"], [t_dl, t_F])

sec("inter", "block", "1.4 Block: two convolutions, each after a scale and shift from e",
    L("inter", "class Block(nn.Module):", "return self.skip(h) + y"), ["deltanet", "cond"],
    "Every Block reads the conditioning e twice: a linear layer turns e into a scale s and a shift b per channel, which act on "
    "the group-normalised features before the SiLU and the 3 × 3 convolution. The skip is a 1 × 1 convolution when the channel "
    f"count changes ({lev[0][0]} to {lev[1][0]} entering mid, {skip} to {lev[0][0]} entering dec).",
    [rf"(s_1, b_1) = W_1 {e},\quad y = \text{{conv}}_1\big(\text{{SiLU}}(\text{{GN}}(h)\,(1+s_1) + b_1)\big)",
     rf"(s_2, b_2) = W_2 {e},\quad y = \text{{conv}}_2\big(\text{{SiLU}}(\text{{GN}}(y)\,(1+s_2) + b_2)\big)",
     r"\text{Block}(h, e) = \text{skip}(h) + y"],
    [t_e, T("s, b", "the per-channel scale and shift the conditioning sets"), T(r"\text{GN}", "group normalisation, 8 groups")])

c_noise0 = math.log(SIG[0]) / 4
sec("inter", "fourier", "1.5 fourier: σ as 32 sines and cosines",
    L("inter", "def fourier(sigma):", "return torch.cat([(c_noise * freqs).sin()"), ["cond"],
    f"The noise level enters as c = log(σ) / 4, at {D['fourier'] // 2} frequencies spaced evenly in octaves from π to 2^7 π, "
    f"the sine and cosine of each: {D['fourier']} values. Joined to the {D['count_onehot']}-value one-hot of k they are the "
    f"input of the conditioning MLP, which ends at {D['cond_values']} values.",
    [r"c = \tfrac14 \log\sigma,\qquad f_i = \pi\, 2^{7i/15},\quad i = 0, \dots, 15",
     rf"\text{{fourier}}(\sigma) = [\,\sin(c f_0), \dots, \sin(c f_{{15}}),\ \cos(c f_0), \dots, \cos(c f_{{15}})\,] \in \mathbb{{R}}^{{{D['fourier']}}}",
     rf"\sigma = {SIG[0]:g}:\quad c = \tfrac14 \log {SIG[0]:g} = {f2(c_noise0)}"],
    [t_sig])

sec("inter", "c-in", "1.6 c_in: the noisy picture scaled to unit variance",
    L("inter", "def c_in(sigma):", "return 1 /"), ["x", "deltanet"],
    f"x is a clean picture plus σ times unit noise, so its variance is σ_data² + σ², with σ_data = {SD:g} (SIGMA_DATA). "
    "c_in divides that out before F reads x.",
    [r"c_{\text{in}}(\sigma) = \frac{1}{\sqrt{\sigma_{\text{data}}^2 + \sigma^2}}",
     rf"c_{{\text{{in}}}}({SIG[0]:g}) = {c_in(SIG[0]):.4f},\qquad c_{{\text{{in}}}}({f2(sig_r)}) = {c_in(sig_r):.3f}\ \ (\text{{step }} {r})"],
    [t_x, t_sig])

sec("inter", "c-out", "1.7 c_out: how far δ may move the picture",
    L("inter", "def c_out(sigma):", "return sigma * SIGMA_DATA"), ["deltanet"],
    f"c_out puts F on the scale of a clean picture. It is close to σ_data = {SD:g} when σ is large and shrinks with σ "
    "near the end, so the same F moves the picture most while it is least known.",
    [r"c_{\text{out}}(\sigma) = \frac{\sigma\,\sigma_{\text{data}}}{\sqrt{\sigma^2 + \sigma_{\text{data}}^2}}",
     rf"c_{{\text{{out}}}}({SIG[0]:g}) = {c_out(SIG[0]):.4f},\qquad c_{{\text{{out}}}}({f2(sig_r)}) = {c_out(sig_r):.3f}\ \ (\text{{step }} {r})"],
    [t_sig])

sec("inter", "combined", "1.8 combined: the plain sum plus δ",
    L("inter", "def combined(d_r, d_b, d_e, delta=None, scale=1.0):", "return plain if delta is None"), ["experts", "combine"],
    "The plain sum of the three experts' guesses is formed first, in the same floating-point order as the plain sum on its "
    "own, and δ is added on top. scale is 1 in the best method.",
    [rf"{Dn} = {Dr} + {Db} - {De} + {dl}"], [t_D, t_dl, t_Dn])

sec("inter", "denoiser", "1.9 interaction_denoiser: what every call is told",
    L("inter", "def interaction_denoiser(", "steps_guided = set(guidance_steps or ())"), ["x", "experts", "combine"],
    "Sets what every evaluation sees: both experts are told the one-hot of k, δ is told k, and with the default scale δ is "
    "added at full strength. blue_k, delta_k, schedule and guidance keep their defaults and change nothing. Section 3.1 shows "
    "the best method asking for two applications.",
    None, [t_k])

sec("inter", "delta-call", "1.10 delta: one call of the correction",
    L("inter", "def delta(x, sv, step, a, b, e):", "return free + guidance * (cond - free)"), ["deltanet"],
    "With guidance at its default 1.0 this is model(x, σ, k, a, b, e) and nothing else; a, b and e are whatever red, blue and "
    "empty guesses the caller hands in.",
    [rf"{dl}(x, \sigma, k, a, b, e)"], [t_dl])

sec("inter", "denoise", "1.11 denoise: the experts once, δ twice",
    L("inter", "def denoise(x, s, step, second=False):", "return denoise", after=515), ["experts", "deltanet", "combine"],
    "One evaluation calls the three frozen experts once, and the first δ is added to their plain sum. The second δ call "
    "does not repeat the first: it reads red and blue guesses shifted by half the first correction, so the plain sum it sees "
    f"is D_1. One evaluation makes {n_expert} expert calls and {S['applications']} δ calls in sequence, "
    f"{S['calls_per_evaluation']} calls in all.",
    [rf"D_1 = {Dr} + {Db} - {De} + {dl}(x, \sigma, k, {Dr}, {Db}, {De})",
     rf"c = D_1 - ({Dr} + {Db} - {De})",
     rf"{Dn} = D_1 + {dl}\big(x, \sigma, k,\ {Dr} + \tfrac{{c}}{{2}},\ {Db} + \tfrac{{c}}{{2}},\ {De}\big)",
     rf"\big({Dr} + \tfrac{{c}}{{2}}\big) + \big({Db} + \tfrac{{c}}{{2}}\big) - {De} = D_1"],
    [t_D, t_dl, T("c", "the correction so far: D_1 minus the plain sum"), t_Dn],
    [pic("../network-view/01-experts-and-sum.png", f"Rung 0.5: one evaluation on seed {C['seed']} at step {r}, the three "
         "experts' real guesses, their plain sum, and the two passes of δ", wide=True)])

# 2. paper1_layout_repair.py: the repair -----------------------------------------------------------------------------------
doc = lambda a, b: [L("repair", a, a)[0], L("repair", b, b)[0] - 1]
sec("repair", "doc-1", "2.1 The plan, step 1: sample with the correction twice per step",
    doc("  1. Sample with Method A", "  2. At step r,"), ["heun", "combine"],
    f"Up to the repair step the sampler is EDM2's Heun sampler over the corrected denoiser of 1.11, from the seed's own "
    f"starting noise at σ = {S['sigma_max']}.")
sec("repair", "doc-2", "2.2 The plan, step 2: read a look-ahead, not D",
    doc("  2. At step r,", "  3. The repair, planned"), ["preview"],
    f"At step {r} (σ = {f2(sig_r)}) the predicted clean picture D is still too blurred to count, so the repair counts a "
    f"{S['preview_steps']}-step look-ahead of the finished picture, read with the automatic counter's colour and component rules.")
sec("repair", "doc-3", "2.3 The plan, step 3: paste the median object, blank the smallest",
    doc("  3. The repair, planned", "  4. Steering:"), ["plan"],
    "Too few of a colour: copy that colour's median-size object into a free allowed place nearest the scene's middle, one copy "
    "per missing object. Too many: blank the smallest to the mean empty scene. The edit is written into D, giving D'.")
sec("repair", "doc-4", "2.4 The plan, step 4: shift x by the edit, then hold it",
    doc("  4. Steering:", "  5. Continue sampling"), ["hold", "x"],
    f"The noisy state moves by the edit, which with strength 1 is D' re-noised with the noise the sampler already holds. The "
    f"shift alone washes out, so the edited pixels are also held for H steps. HOLD here is {const('repair', 'HOLD')}; "
    f"the best sampler runs --hold {S['hold']} (section 3.2).",
    [rf"{x}_r \leftarrow {x}_r + (D^{{\prime}} - D) \quad (x_r = D + \sigma_r \varepsilon \;\Rightarrow\; x_r^{{\prime}} = D^{{\prime}} + \sigma_r \varepsilon)"],
    [t_x])

sec("repair", "settings", "2.5 The settings, in the source",
    L("repair", "APPLICATIONS = 2", "EVALS_BASE = 2 * ps.STEPS - 1"), ["combine", "preview", "plan", "hold"],
    "The repair's settings sit in the source as constants, each with its reason in the comment beside it. HOLD is the "
    f"one the best sampler overrides (3.2).",
    [rf"\text{{evaluations without a repair}} = 2 \times {ps.STEPS} - 1 = {EVALS}"])

sec("repair", "objects", "2.6 objects and centre_of: the blob counter",
    L("repair", "def objects(mask):", "return float(ys.mean()), float(xs.mean())"), ["plan"],
    "An object is an 8-neighbour component of one colour's pixels with at least MIN_SIZE pixels, and its centre is the mean "
    "of its pixel coordinates. Two touching objects of one colour therefore count as one, which is what happens to seed "
    f"{C['seed']}'s red stack.",
    [r"\text{objects}(M) = \{\,\text{components of } M \text{ with } \ge \text{MIN\_SIZE pixels}\,\},\quad n_c = |\text{objects}(M_c)|"])

sec("repair", "prior", "2.7 centre_prior: where a copy may land",
    L("repair", "def centre_prior(split_path, empty01):", "return ndimage.binary_dilation(hits, EIGHT, iterations=PRIOR_RADIUS), n"),
    ["plan"],
    f"Every object centre the lone red and blue experts drew on the check seeds, counts 1 to 3, marked on a 64 × 64 map "
    f"and grown by {lr.PRIOR_RADIUS} pixels: the floor positions an object can sit on.")

sec("repair", "place", "2.8 place: the free allowed spot nearest the middle",
    L("repair", "def place(template, occupied, prior, target):", "return int(tops[best] - y0), int(lefts[best] - x0)"),
    ["plan"],
    "Sliding the copy's shape over the occupied map (F.conv2d, which does not flip the copy) finds every shift where the "
    "copy touches nothing. Of those whose centre lies on the allowed map, the one nearest the mean centre of the objects "
    "already there wins.",
    [r"(dy, dx)^{*} = \arg\min_{\text{free},\ \text{centre allowed}} \big\| \,\text{centre} + (dy, dx) - \bar c\, \big\|^2",
     r"\text{hit}(y, x) = \sum_{u, v} \text{occupied}(y + u, x + v)\,\text{copy}(u, v)",
     r"\text{free}(y, x) \iff \text{hit}(y, x) < 0.5"],
    [T(r"\bar c", "the mean centre of the objects already in the preview")])

sec("repair", "plan-repair", "2.9 plan_repair: count, then paste or blank",
    L("repair", "def plan_repair(", "return out, edited, record"), ["plan"],
    f"Counts each colour on the preview. Short of k: copies of the median-size object (grown by {lr.TEMPLATE_GROW} pixel, kept on "
    "foreground and off the other colour) go to free allowed places, one per missing object. Over k: the smallest objects are "
    f"blanked to the mean empty scene (grown by {lr.REMOVE_GROW}). Objects come from the preview; the edit is written into D. "
    f"On seed {C['seed']} the preview reads {pc[0]} red and {pc[1]} blue, so one red copy is pasted.",
    [r"n_c < k \;\Rightarrow\; \text{paste } k - n_c \text{ copies of the median-size object}",
     r"n_c > k \;\Rightarrow\; \text{blank the } n_c - k \text{ smallest objects}",
     r"D^{\prime}[\text{copy}] = \hat x[\text{template}],\qquad D^{\prime}[\text{blanked}] = \bar E"],
    [t_k, T("n_c", "the blob count of colour c on the preview"), T(r"\hat x", "the look-ahead preview"),
     T(r"\bar E", "the mean empty scene")],
    preview_pics + edit_pics[:1])

sec("repair", "preview-steps", "2.10 preview_steps: which steps the look-ahead visits",
    L("repair", "def preview_steps(r, n_steps):", "return sorted("), ["preview"],
    f"{S['preview_steps']} + 1 sampler steps from r to the end, evenly spaced and rounded: from step {r} they are "
    f"{', '.join(map(str, prev))}, the last being σ = 0.",
    [rf"\{{\text{{round}}(r + \tfrac{{j}}{{{S['preview_steps']}}}(32 - r))\}}_{{j=0}}^{{{S['preview_steps']}}} = \{{{', '.join(map(str, prev))}\}}"])

sec("repair", "look-ahead", "2.11 look_ahead: four Euler steps to a guess of the finished picture",
    L("repair", "def look_ahead(denoise, x, d_r, t, r, n_steps):", "return xp, extra"), ["preview"],
    f"Deterministic Euler steps of the same corrected denoiser over those steps, reusing step {r}'s own D as the first "
    f"evaluation, so the preview costs {S['preview_steps'] - 1} extra evaluations. The last step lands at σ = 0, where the "
    "state equals D. x itself is not changed.",
    [rf"\hat x_b = \hat x_a + (\sigma_b - \sigma_a)\,\frac{{\hat x_a - D(\hat x_a, \sigma_a)}}{{\sigma_a}},\qquad \hat x_{{r}} = {x}_r",
     r"\sigma_b = 0 \;\Rightarrow\; \hat x = D(\hat x_a, \sigma_a)"],
    [t_x, T(r"\hat x", "the look-ahead state; its last value is the preview")], preview_pics)

sec("repair", "held-first", "2.12 held, as first written: pull D onto D' inside the edit",
    L("repair", "def held(d, i):", "return d", after=246, nth_last=2), ["hold"],
    "For steps r to r + H − 1 the denoiser's output is pulled onto the edited picture inside the edited pixels, as inpainting "
    "holds a known region. best_heun's held (3.2) is this rule kept per picture, so several repairs can overlap.",
    [r"D \leftarrow D + m \odot (D^{\prime} - D),\qquad r \le i < r + H"],
    [T("m", "the edited pixels, 1 inside the paste or the blanking and 0 elsewhere")])

# 3. paper1_best_sampler.py: one try, then four -----------------------------------------------------------------------------
sec("best", "load-correction", "3.1 load_correction: the denoiser the best method uses",
    L("best", "def load_correction(args, nets):", '{"correction": "centre", "checkpoint": str(args.checkpoint)'),
    ["deltanet", "combine"],
    "The centre-head checkpoint (paper1-methodA-joint4-w192-u48k-centre/interaction.pt, the --checkpoint default) is "
    f"loaded by pi.load_interaction, which builds InteractionNet at the checkpoint's width, {w}: {fmt(D['weights'])} weights. "
    "The checkpoint sets neither attention16 nor two_count, so those branches of 1.1 and 1.2 stay off. It is called through "
    f"interaction_denoiser with applications = lr.APPLICATIONS = {lr.APPLICATIONS}.")

sec("best", "bh-held", "3.2 best_heun opens: each picture's own hold",
    L("best", "def best_heun(", "return d", after=247, nth_last=2), ["hold"],
    f"Each picture keeps its own hold window, from its repair step to {S['hold']} steps later (--hold {S['hold']}); inside it, "
    "every evaluation of the step, the first and the Heun correction's, is pulled onto that picture's D' inside its edited "
    "pixels m.",
    [rf"D \leftarrow D + m \odot (D^{{\prime}} - D),\qquad r \le i < r + {S['hold']}"],
    [T("m", "the edited pixels of this picture's repair")])

sec("best", "bh-eval", "3.3 The step loop: one call of the corrected denoiser",
    L("best", "for i in range(ps.STEPS):", "read = lr.to01(encoder, d)", after=247), ["heun", "combine"],
    f"Step i calls the corrected denoiser of 1.11 at x and σ_i. read_at is the in-sampler pick of P1-aj; the best method "
    "picks on the finished pictures instead (4.1).",
    [rf"D = {Dn}({x}_i, \sigma_i)"], [t_Dn])

sec("best", "bh-repair", "3.4 At step 14: the preview and the plan",
    L("best", "if i in steps:", "chosen.append(j)", after=247), ["preview", "plan"],
    f"At step {r} the code passes D through held before the preview. With one repair step no hold is active yet, so this "
    "is still D. The plan is lr.plan_repair (2.9): the 626-case run used --counter blob, so the else branch runs and "
    "plan_repair_learned is not called. Pictures with nothing to fix carry on unchanged.",
    None, None, preview_pics)

sec("best", "bh-shift", "3.5 The shift: move x by the edit and re-evaluate",
    L("best", "if chosen:", "d[idx] = d_again[idx]", after=247), ["hold", "x"],
    f"For each repaired picture x moves by D' − D (strength 1), the step's first evaluation is taken again at the moved x "
    f"(one extra evaluation), and the hold is set from step {r} to step {r + S['hold']}.",
    [rf"{x}_r \leftarrow {x}_r + (D^{{\prime}} - D) = D^{{\prime}} + \sigma_r \varepsilon"], [t_x], edit_pics)

sec("best", "bh-heun", "3.6 The Heun step",
    L("best", "d = held(d, i)", "return x, records, read", after=247), ["heun"],
    "The sampler takes an Euler step to the next noise level. Except on the last step it evaluates the denoiser again "
    f"there and averages the two slopes, which gives {EVALS} evaluations over {ps.STEPS} steps when no repair adds work.",
    [rf"d_i = \frac{{{x}_i - D({x}_i, \sigma_i)}}{{\sigma_i}},\qquad \tilde x = {x}_i + (\sigma_{{i+1}} - \sigma_i)\, d_i",
     rf"{x}_{{i+1}} = {x}_i + (\sigma_{{i+1}} - \sigma_i)\,\tfrac12\Big(d_i + \frac{{\tilde x - D(\tilde x, \sigma_{{i+1}})}}{{\sigma_{{i+1}}}}\Big)\quad (i < {ps.STEPS - 1})",
     rf"\sigma_i = \Big({ps.SIGMA_MAX:g}^{{1/{ps.RHO:g}}} + \tfrac{{i}}{{{ps.STEPS - 1}}}\big({ps.SIGMA_MIN:g}^{{1/{ps.RHO:g}}} - {ps.SIGMA_MAX:g}^{{1/{ps.RHO:g}}}\big)\Big)^{{{ps.RHO:g}}}",
     rf"\sigma_0 = {S['sigma_max']},\quad \sigma_{{{r}}} = {f2(sig_r)},\quad \sigma_{{{ps.STEPS - 1}}} = {SIG[ps.STEPS - 1]:g},\quad \sigma_{{{ps.STEPS}}} = 0"],
    [t_x, t_sig])

sec("best", "try-offset", "3.7 TRY_OFFSET: where each try's noise comes from",
    L("best", "TRY_OFFSET = 1_000_000", "TRY_OFFSET = 1_000_000"), ["tries"],
    f"Try j starts from seed s + {fmt(TRY_OFFSET)} × j, so the {S['tries']} tries of one case start from {S['tries']} "
    "different noises, and try 0 starts from the case's own seed.")

sec("best", "tries-loop", "3.8 The tries: the whole sampler, four times",
    L("best", "for j in range(args.tries):", "read_at=args.pick_step if best_of else None)"), ["tries", "x", "heun"],
    f"Each try draws its own starting noise at σ = {S['sigma_max']} and runs best_heun to the end; the 626-case run saved all "
    f"{S['tries']} finished tries, about {S['evaluations_per_picture_4_tries']} evaluations per picture in all.",
    [rf"{x}^{{(j)}}_0 = {S['sigma_max']}\;\varepsilon\big(s + {fmt(TRY_OFFSET)}\, j\big),\qquad j = 0, \dots, {S['tries'] - 1}"],
    [t_x, T("s", "the case's seed")], try_pics)

sec("best", "centre-counter", "3.9 CentreCounter: a picture in, two maps of object centres out",
    L("best", "class CentreCounter(nn.Module):", "return self.out(a)"), ["counter"],
    "A second small U-Net, trained apart from the sampler on rendered scenes whose object centres are known. It reads the "
    "picture and its difference from the mean empty scene (6 channels) and returns two 64 × 64 maps, red centres and blue "
    "centres. It is trained to put one peak on each visible object, so it can separate two touching objects of one colour "
    "when it draws two peaks; the blob counter always joins their connected pixels into one.",
    [r"H = \text{sigmoid}\big(\text{U-Net}([\,2p - 1,\ 4(p - \bar E)\,])\big) \in [0, 1]^{2 \times 64 \times 64}"],
    [T("p", "the picture on 0 to 1"), T(r"\bar E", "the mean empty scene")],
    [pic("../network-view/03-counter.png", f"Rung 0.5: the counter's layers, and its real centre maps on the four tries "
         f"of seed {C['seed']}", wide=True)])

sec("best", "peaks", "3.10 peaks: count the local maxima above the threshold",
    L("best", "def peaks(heat, thr):", "return out"), ["counter"],
    "A pixel is a peak when it equals the largest value in its 3 × 3 neighbourhood and exceeds the threshold the counter's "
    "checkpoint carries (chosen on validation renders). Every such pixel counts; there is no separate step that merges a "
    "flat top into one peak.",
    [r"(y, x) \text{ is a peak of colour } c \iff H_c(y, x) = \max_{3 \times 3} H_c \ \text{ and } \ H_c(y, x) > \tau"],
    [T(r"\tau", "the peak threshold stored in counter.pt")])

sec("best", "learned-counter", "3.11 LearnedCounter.counts: the count is the number of peaks",
    L("best", "class LearnedCounter:", "return [len(p[0]) for p in pk], [len(p[1]) for p in pk]"), ["counter"],
    "Loads counter.pt with its width and threshold, reads pictures in batches, and returns per picture the number of red "
    "peaks and the number of blue peaks.",
    [r"\text{counts}(p) = \big(\#\text{red peaks},\ \#\text{blue peaks}\big)"])

# 4. paper1_improved_sampler.py: the pick --------------------------------------------------------------------------------
sec("pick", "pick", "4.1 The pick (P1-bt): first try the learned counter reads as (k, k)",
    L("pick", "reads = []", "shutil.copyfile(src / \"tries\"", after=L("pick", "def cmd_pick_finished(args):", "x")[0]),
    ["tries", "counter", "pick"],
    f"Every finished try is read by the learned counter (and by the blob counter, for the record); the picture kept is the "
    f"first try whose learned count is (k, k), or try 0 when none is. On seed {C['seed']} the reads are "
    + ", ".join(f"try {j} ({a}, {b})" for j, (a, b) in enumerate(learned))
    + f", so try {C['picked_try']} is kept. The blob counter read try 0 as ({C['try0_blob'][0]}, {C['try0_blob'][1]}) and "
    "would have kept it.",
    [rf"j^{{*}} = \min\{{\, j \in \{{0, \dots, {S['tries'] - 1}\}} : \text{{counts}}(\text{{try}}_j) = (k, k)\,\}},\ \text{{else }} 0"],
    [t_k], try_pics + [pic("../network-view/00-overview.png",
                           f"Rung 0: seed {C['seed']} from starting noise through the repair to the four tries and the pick",
                           wide=True)])

# checks: first line is the text it was found by, ranges in file, no overlap within a file ---------------------------------
for f, secs in sections.items():
    for s in secs:
        assert 1 <= s["lines"][0] <= s["lines"][1] <= len(LINES[f]), (f, s["id"])
        assert LINES[f][s["lines"][0] - 1] == s.pop("_first")
    srt = sorted(secs, key=lambda s: s["lines"][0])
    for a, b in zip(srt, srt[1:]):
        assert a["lines"][1] < b["lines"][0], (f, a["id"], b["id"])

code = {"files": [{"language": "python", "file_name": Path(FILES[f]).name, "text": TEXT[f], "sections": sections[f]} for f in FILES]}
(HERE / "paper1-best-method-code.json").write_text(json.dumps(code, indent=1, ensure_ascii=False))

# the diagram's spec ---------------------------------------------------------------------------------------------------
nodes = [
    {"id": "x", "kind": "tensor", "cells": "4x4", "eyebrow": "input", "label": "x at σ, count k",
     "sub": f"3 × 64 × 64, from σ = {S['sigma_max']}", "col": 0, "row": 0.55, "h": 128},
    {"id": "experts", "kind": "block", "eyebrow": "frozen", "label": "three experts",
     "sub": "D_red, D_blue, D_empty", "col": 1.35, "row": 0},
    {"id": "cond", "kind": "op", "eyebrow": "hidden", "label": "conditioning e",
     "sub": f"{D['fourier'] // 2} sin + {D['fourier'] // 2} cos, one-hot k → {D['cond_values']}", "col": 1.35, "row": 1.1},
    {"id": "deltanet", "kind": "block", "eyebrow": "trained correction", "label": "δ₁, then δ₂",
     "sub": f"{fmt(D['weights'])} weights, width {w}", "col": 2.7, "row": 0.55},
    {"id": "combine", "kind": "op", "eyebrow": "corrected guess", "label": "D_new",
     "sub": "sum + δ₁, then + δ₂", "col": 4.05, "row": 0},
    {"id": "heun", "kind": "block", "eyebrow": "sampler", "label": "Heun step",
     "sub": f"{S['steps']} steps from σ = {S['sigma_max']}", "col": 4.05, "row": 2.25},
    {"id": "preview", "kind": "op", "eyebrow": f"at step {r}", "label": "look-ahead",
     "sub": f"{S['preview_steps']} Euler steps to σ = 0", "col": 2.7, "row": 2.25},
    {"id": "plan", "kind": "op", "eyebrow": "repair plan", "label": "paste or blank",
     "sub": "median copy, or smallest out", "col": 1.35, "row": 2.25},
    {"id": "hold", "kind": "op", "eyebrow": "steering", "label": "shift x, hold D'",
     "sub": f"held for {S['hold']} steps", "col": 0, "row": 2.25},
    {"id": "tries", "kind": "tensor", "cells": "4x1", "eyebrow": "best of 4", "label": f"{S['tries']} finished tries",
     "sub": f"try j starts at seed s + {fmt(TRY_OFFSET)} j", "col": 4.05, "row": 3.65},
    {"id": "counter", "kind": "block", "eyebrow": "accurate counter", "label": "learned counter",
     "sub": "peaks of two centre maps", "col": 2.7, "row": 3.65},
    {"id": "pick", "kind": "tensor", "cells": "4x4", "eyebrow": "output", "label": "the picked picture",
     "sub": "first try read as (k, k)", "col": 1.35, "row": 3.65},
]
edges = [
    {"from": "x", "to": "experts", "style": "sync", "label": "x, σ, k", "label_seg": "last"},
    {"from": "x", "to": "cond", "style": "sync", "label": "σ, k", "label_seg": "last"},
    {"from": "x", "to": "deltanet", "style": "sync", "label": "c_in(σ) x", "label_seg": "last"},
    {"from": "experts", "to": "deltanet", "style": "sync", "label": "3 guesses"},
    {"from": "cond", "to": "deltanet", "style": "sync", "label": "e, every Block"},
    {"from": "experts", "to": "combine", "style": "sync", "label": "plain sum"},
    {"from": "deltanet", "to": "combine", "style": "sync", "label": "δ₁; D₁ back for δ₂", "both": True},
    {"from": "combine", "to": "heun", "style": "sync", "label": "D_new, every evaluation"},
    {"from": "heun", "to": "preview", "style": "sync", "label": f"x at step {r}"},
    {"from": "preview", "to": "plan", "style": "sync", "label": "preview"},
    {"from": "plan", "to": "hold", "style": "sync", "label": "D', pixels"},
    {"from": "hold", "to": "x", "style": "async", "sides": "tb", "label": "x + (D' − D),\nD held"},
    {"from": "heun", "to": "tries", "style": "sync", "sides": "bt", "label": "run the whole try ×4"},
    {"from": "tries", "to": "counter", "style": "sync", "label": "4 pictures"},
    {"from": "counter", "to": "pick", "style": "sync", "label": "first (k, k)"},
]
spec = {
    "title": "Paper 1's best method: the code path that makes one picture",
    "page_title": "Paper 1 Best Method Code",
    "subtitle": "paper1_interaction.py, paper1_layout_repair.py, paper1_best_sampler.py, paper1_improved_sampler.py",
    "lede": "The top lane runs at every evaluation: three frozen experts form the plain sum, then the trained correction "
            "runs twice in sequence, its second call reading guesses whose plain sum is the first corrected guess. The middle lane is one try of the sampler with the repair at step "
            f"{r}. The bottom lane runs the try {S['tries']} times and keeps the first picture the learned counter reads as (k, k).",
    "look": "deep-learning",
    "flow": "computation",
    "row_h": 128,
    "nodes": nodes,
    "edges": edges,
    "lanes": [{"label": "every evaluation", "members": ["x", "experts", "cond", "deltanet", "combine"]},
              {"label": "one try", "members": ["heun", "preview", "plan", "hold"]},
              {"label": "best of 4", "members": ["tries", "counter", "pick"]}],
    "details": [
        {"heading": "Where each box comes from", "lines": [
            "<strong>x, experts, conditioning, δ, D_new</strong>: <code>paper1_interaction.py</code>, <code>InteractionNet</code>, "
            "<code>fourier</code>, <code>combined</code>, <code>interaction_denoiser</code>.",
            "<strong>Heun step, look-ahead, paste or blank, shift and hold</strong>: <code>paper1_best_sampler.best_heun</code>, "
            "calling <code>paper1_layout_repair.look_ahead</code> and <code>plan_repair</code>.",
            "<strong>tries, learned counter, picked picture</strong>: <code>paper1_best_sampler.cmd_sample</code>, "
            "<code>CentreCounter</code>, <code>LearnedCounter</code>, and <code>paper1_improved_sampler.cmd_pick_finished</code>."]},
        {"heading": "How to read the lines", "lines": [
            "A solid line hands a picture or a guess to the next step. The dashed line from the hold up to x is "
            "the repair's change to the state: x moves once by the edit at the repair step, and D is held for the next steps."]},
        {"heading": "What is not drawn", "lines": [
            "The experts' own networks (EDM2 pixel U-Nets, frozen), the training of δ and of the counter, plan_repair_learned "
            "and the other switches of paper1_best_sampler.py, which the best method leaves at their defaults."]},
    ],
}
(HERE / f"{STEM}.json").write_text(json.dumps(spec, indent=1, ensure_ascii=False))

manifest = {
    "title": "Paper 1 Best Method Code",
    "lede": "The code that makes one picture with Paper 1's best method, walked in reading order: the correction δ and the "
            "corrected denoiser, the layout repair at step " + str(r) + ", the Heun loop, the four tries, the learned counter "
            "and the pick. Click a box, or open Code and press the down arrow: each section gives what its lines do, the "
            "equation they compute, every symbol named, and for the repair and the pick the real pictures of seed "
            + str(C["seed"]) + ". Colours follow the ladder key: input blue, hidden green, frozen grey, the method's own parts "
            "orange, output red.",
    "notes": "Every number on this page is read from ../numbers.json (make_numbers.py) or computed by the project's own code "
             "(paper1_sample.sigmas, paper1_layout_repair.preview_steps and the files' constants) by gen_codewalk.py, which "
             "copies the four files byte for byte and asserts the first line of every section. The pictures are seed "
             f"{C['seed']}, count {k}, from the 626-case run paper1-p1aj-n4-626/c2 (its repairs/ views and tries/), scaled "
             "from 64 to 256 pixels with nearest-neighbour so each pixel stays a square. The run used the blob counter inside "
             f"the repair, hold {S['hold']}, {S['applications']} applications and {S['tries']} tries; the pick is "
             "paper1-p1bt-learned-pick-626.",
    "see_also": [],
    "stages": [{"id": "best", "name": "One picture with the best method", "spec": f"{STEM}.json", "svg": f"{STEM}.svg",
                "code": "paper1-best-method-code.json", "planned": False}],
}
(HERE / "codewalk.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False))

if DRAWN:
    svg = DRAWN.read_text()
    roles = {"x": BLUE, "experts": GREY, "cond": GREEN, "deltanet": ORANGE, "combine": ORANGE, "heun": GREEN,
             "preview": ORANGE, "plan": ORANGE, "hold": ORANGE, "tries": GREEN, "counter": ORANGE, "pick": RED}
    for nid, c in roles.items():
        svg, n = re.subn(rf'(<g class="node" id="n-{nid}" style="--k:)[^"]*(")', rf"\g<1>{c}\g<2>", svg)
        assert n == 1, f"box {nid} not found once in the SVG"
    for nid in ("x", "tries", "pick"):   # draw_hld puts a tensor's label against its grid at this size: move it down
        g = re.search(rf'<g class="node" id="n-{nid}".*?</g>', svg, re.S)
        body = re.sub(r'(<text class="(?:label|sub)" x="[^"]+" y=")([0-9.]+)', lambda mm: f"{mm.group(1)}{float(mm.group(2)) + (8 if 'label' in mm.group(0) else 16):.1f}", g.group(0))
        svg = svg.replace(g.group(0), body)
    (HERE / f"{STEM}.svg").write_text(svg)

n_sec = sum(len(s) for s in sections.values())
n_pic = sum(len(s.get("pictures", [])) for v in sections.values() for s in v)
print(f"wrote code ({len(FILES)} files, {n_sec} sections, {n_pic} pictures), spec, manifest"
      + (", and the role-coloured SVG" if DRAWN else ""))
for f, secs in sections.items():
    print(f, [(s["id"], s["lines"]) for s in secs])

# README.md: the walk in reading order, written from the same sections so its line ranges are the page's ---------------
URL = "https://claude.ai/artifact/CzdRM8CGQejHMQN6KxZLLJ"
UP = "../../../../"
def first_sentence(t):
    parts = t.split(". ")
    out = parts[0] if len(parts[0]) >= 40 or len(parts) == 1 else parts[0] + ". " + parts[1]
    return out.rstrip(".") + "."
md = [
    "# The code walk: one picture with Paper 1's best method",
    "",
    "Rung 3 of the [best-method ladder](../README.md): the code that makes one picture with the best method, walked in "
    "reading order, each block of lines beside the equation it computes. The page is the "
    f"[best-method code walk]({URL}) (private). Click a box and its lines light in the code pane; open Code and press the "
    "down arrow to step through the sections one at a time.",
    "",
    f'<a href="{STEM}-light.png"><img src="{STEM}-light.png" width="400" alt="Three lanes: the experts, the conditioning '
    'and the correction joining into D_new at every evaluation; the Heun step, look-ahead, repair plan and hold in one try; '
    'the four tries, the learned counter and the picked picture"></a>',
    "",
    "**What the diagram shows**",
    "",
    f"The top lane runs at every evaluation: three frozen experts, the conditioning made from σ and k, and the trained "
    f"correction δ ({fmt(D['weights'])} weights, width {w}), called twice in sequence, the second call reading the first "
    "corrected guess. The "
    f"middle lane is one try of the sampler: {S['steps']} Heun steps from σ = {S['sigma_max']}, with the look-ahead, the "
    f"repair plan and the shift and hold at step {r}. The bottom lane runs the try {S['tries']} times and keeps the first "
    "picture the learned counter reads as (k, k).",
    "",
    "**Where every number comes from**",
    "",
    "`gen_codewalk.py` in this folder writes the page's code file, the diagram's spec and this README. It copies the four "
    "source files byte for byte, finds each section by the text it starts and ends with, and asserts that first line. Every "
    "number is read from the ladder's [numbers file](../numbers.json) or computed by the project's own code "
    "(`paper1_sample.sigmas`, `paper1_layout_repair.preview_steps`, the files' constants). The pictures are seed "
    f"{C['seed']}, count {k}, from the 626-case run `paper1-p1aj-n4-626/c2` (its `repairs/` views and `tries/`), scaled from "
    "64 to 256 pixels with nearest-neighbour.",
    "",
    "**Figures from the other rungs**",
    "",
    "Four sections carry a figure the ladder drew elsewhere, at full width under their equations: 1.2 shows "
    "[the inside of δ](../network-view/02-inside-delta.png), 1.11 shows [one call of the composed denoiser]"
    "(../network-view/01-experts-and-sum.png), 3.9 shows [the counter](../network-view/03-counter.png), and 4.1 shows "
    "[the rung 0 overview](../network-view/00-overview.png).",
    "",
    "**Rebuild**",
    "",
    "```bash",
    "cd artifacts/scenes/paper1-best-method/code-walk",
    "/home-mscluster/mmolefe/miniforge3/envs/co3/bin/python gen_codewalk.py",
    f"python3 -I ~/.claude/skills/hld-diagram/scripts/draw_hld.py {STEM}.json --out-dir /tmp/cw --stem {STEM}",
    f"/home-mscluster/mmolefe/miniforge3/envs/co3/bin/python gen_codewalk.py /tmp/cw/{STEM}.svg",
    "python3 -I ~/.claude/skills/hld-diagram/scripts/build_codewalk.py codewalk.json paper1-best-method-codewalk.html --strict",
    "```",
    "",
    "## Reading order",
    "",
]
heads = {"inter": "The correction and the corrected denoiser", "repair": "The layout repair",
         "best": "One try, then four, and the counter", "pick": "The pick"}
shown = set()
LOOK = {"plan-repair": f"**What to look for.** Read left to right: D at step {r}, the look-ahead the counter reads, then the "
                       "edit written into D. The look-ahead joins the touching red shapes into one blob, so the plan pastes "
                       "one red copy.",
        "bh-shift": "**What to look for.** Compare the pasted red copy in D' with D re-evaluated at the moved x. Its faint "
                    "return is why moving x once is not enough and the edited pixels are held.",
        "tries-loop": "**What to look for.** " + " and ".join(f"try {j}" for j, c_ in enumerate(learned) if c_ == [k, k]).capitalize()
                      + f" read ({k}, {k}). The rule keeps try {C['picked_try']} because it is the first that does."}
for f in FILES:
    md += [f"### {heads[f]}: `{FILES[f]}`", ""]
    for s in sections[f]:
        a, b = s["lines"]
        where = f"line {a}" if a == b else f"lines {a} to {b}"
        md.append(f"1. [{s['title']}]({UP}{FILES[f]}#L{a}-L{b}), {where}. {first_sentence(s['why'])}")
    md.append("")
    for s in sections[f]:
        new = [p_ for p_ in s.get("pictures", []) if p_["file"].startswith("pictures/") and p_["file"] not in shown]
        if new:
            shown.update(p_["file"] for p_ in new)
            thumbs = " ".join(f'<a href="{p_["file"]}"><img src="{p_["file"]}" width="120" alt="{p_["alt"]}"></a>' for p_ in new)
            md += [f"**{s['title']}**", "", thumbs, "", " ".join(p_["caption"] + "." for p_ in new), ""]
            if s["id"] in LOOK:
                md += [LOOK[s["id"]], ""]
md += [
    "## What the walk leaves out",
    "",
    "**No term figures under the equations.** The paper-walk mode draws one graph per term beside each equation; this walk "
    "carries the equations and the real pictures of seed " + str(C["seed"]) + " only.",
    "",
    "**Switches the best method leaves off.** `plan_repair_learned`, `--repair-steps` with two steps, `--correction slots` "
    "and `global`, count guidance and the in-sampler pick at step 22 are in the files and unbanded on the page.",
    "",
    "codex stills: no",
    "",
    "## Files",
    "",
    "| File | What it is |",
    "|---|---|",
    "| `paper1-best-method-codewalk.html` | the built page, published at the link above |",
    "| `codewalk.json` | the page's manifest: title, lede, notes, the one stage |",
    "| `paper1-best-method-code.json` | the four files byte for byte with their 35 sections, equations, terms and pictures |",
    f"| `{STEM}.json` | the diagram's spec, 12 boxes and 15 arrows |",
    f"| `{STEM}.svg` | the diagram, each box coloured by its role in the ladder's colour key |",
    f"| `{STEM}-light.png` | the diagram rendered for this README |",
    "| `gen_codewalk.py` | writes the three JSON files, the coloured SVG and this README |",
    "| `pictures/` | seed " + str(C["seed"]) + "'s repair views at step " + str(r) + " and its four finished tries |",
    "",
]
(HERE / "README.md").write_text("\n".join(md))
