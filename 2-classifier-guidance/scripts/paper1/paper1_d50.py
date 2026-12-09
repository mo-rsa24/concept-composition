#!/usr/bin/env python3
"""Paper 1, design D50, stages A and B: is the unseen Coloured MNIST gap the experts' marginal bias?
(artifacts/notes/paper-1-investigation/review-experiment-designs.md, section "2026-12-09 14:20 UTC: D50, is the unseen Coloured MNIST
gap the experts' marginal bias? (stages A, B, C)", commit daf97757; the owner's "Do them now", 9 December.) The bars, the guard and the
predictions are the design's and are copied into the constants below before any picture is drawn; this file writes numbers and the
comparisons against those bars. Stage C is not here. It imports paper1_d44.py, paper1_d48.py and paper1_sample.py and changes none of
them (stage B's flags live in paper1_d48.py sample).

Stage A (how biased each expert is, sampling only). D44's digit expert alone, told digit d, 200 pictures for each of the 10 digits; D44's
colour expert alone, told colour c, 200 for each of the 10 colours. D44's starting noise and 32-step Heun (63 evaluations of one network
per picture), no corrector, no composition. Each label's 200 seeds are drawn as one batch. Seeds, fixed here: picture i (0 to 199) of
label l is seed A_SEED_BASE[expert] + 200 l + i (digit 460,000 to 461,999; colour 462,000 to 463,999), none in the sealed range 90,000
to 91,999 and none shared with D44's seeds (440,000 to 449,999). Each digit-expert picture's colour is read by D44's pixel rule
(paper1_d44.score: the stroke's mean RGB to the nearest palette colour), and each colour-expert picture's digit by D44's grey digit
classifier (the same function). The digit expert's share: for each digit d, the share of its pictures whose colour is one of d's 5 seen
colours (a picture with no stroke has no colour and counts as outside), averaged over the 10 digits. The colour expert's share: for each
colour c, the share of its pictures whose digit is one of c's 5 seen digits (a picture with no stroke counts as outside), averaged over
the 10 colours.

Stage B (more corrector on the plain sum, the design's J2). D44's 50 unseen combinations, the first 20 of D48's seeds of each (1,000
pictures), D44's scorer. B0 K = 20 at 0.05 sigma^2, B1 K = 20 at 0.15, B2 K = 50 at 0.05, B3 K = 50 at 0.15, each drawn by
paper1_d48.py sample --system plain --set unseen --per-combination 20 (each combination one batch of 20).
B0 redrawn in batches of 20, supervisor's choice, 9 December, because batch size changes floating-point results: 115 of 160 pictures
differ, typically 2 pixels by 1 grey level. The registered identity (paper1_d48.py sample at K = 20, size 0.05, --per-combination 20
--combinations 8, 160 pictures, against D48's batch-of-100 plain-k20 PNGs) failed at 0 of 8 identity seeds, 45 of 160 pictures
(identity/identity.json, kept); the first identity combination drawn as one batch of 100 equalled D48's 100 of 100. The identity is now
b0-identity: the B0 arm's pictures at those 8 combinations (160) equal the 160 pictures of that first identity run byte for byte, the
pass resting on D44's 8 identity seeds; D44's scorer's both-right on D48's 160 against the batch-of-20 160 is printed beside, deciding
nothing.

Subcommands (outputs under /datasets/mmolefe/poe_repair_min/paper1/<run>/; nothing is overwritten):
  expert-sample  --expert digit | colour: stage A's 2,000 pictures of one expert; <expert>.npz and the PNGs; --resume
  expert-read    stage A's read: d50-a-read.json, d50-a-read.md, the two picture sheets
  b-identity     the registered identity against D48's pictures (ran once, failed; identity.json); exits 1 on a difference
                 (and then draws the first identity combination whole, its 100 seeds in one batch as D48 drew it)
  b0-identity    the identity in use: the B0 arm against the first identity run's 160 pictures; identity-b0-batch20.json;
                 exits 1 if any of the 8 identity seeds differs
  wait-identity  waits for identity-b0-batch20.json; exits 1 if it records a failure
  wait           waits until the named files exist
  b-read         stage B's read: d50-b-read.json, d50-b-read.md, a picture sheet
Usage: launch_d50.sh holds the real lines.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paper1_sample as ps  # noqa: E402
import paper1_d44 as d44  # noqa: E402
import paper1_d48 as d48  # noqa: E402

ROOT = ps.PAPER1_ROOT
A_RUN, B_RUN = "paper1-d50-a", "paper1-d50-b"
SEALED = (90000, 91999)
DESIGN = "review-experiment-designs.md, D50 (commit daf97757), stages A and B; the owner's 'Do them now', 9 December"

# ---------------------------------------------------------------------------------------------------------------------------------------
# Stage A, copied from the design before any picture is drawn:
#   "For the digit expert, the share of its pictures of digit d whose colour is one of d's 5 seen colours, averaged over the 10
#    digits; for the colour expert, the share of its pictures of colour c whose digit is one of c's 5 seen digits. A digit expert
#    that has no colour preference beyond its data's would give 0.5 under the full 10 x 10 world; one faithful to its training data
#    gives 1.0. Bias present: either share at least 0.80."
#   "Prediction. Both shares above 0.95 ... A surprise would be the digit expert below 0.80."
A_PER_LABEL = 200
A_SEED_BASE = {"digit": 460000, "colour": 462000}
A_EXPERT_INDEX = {"digit": 0, "colour": 1}                # paper1_d44.load_experts' order: digit, colour, uncond
BIAS_BAR = 0.80
A_UNIFORM = 0.5
A_PREDICTION_ABOVE = 0.95
A_SURPRISE_DIGIT_BELOW = 0.80
A_BAR_TEXT = ("Bias present: either expert's share inside its seen partners (digit expert: colour among the digit's 5 seen colours; "
              "colour expert: digit among the colour's 5 seen digits; each averaged over the 10 labels) at least 0.80. "
              "No colour preference beyond the data's gives 0.5; faithful to the training data gives 1.0.")
A_PREDICTION = "Both shares above 0.95. A surprise would be the digit expert below 0.80."

# Stage B, copied from the design before any picture is drawn:
#   "Guard, before an arm counts: colour right on at least 0.98 and pictures with no stroke at most 0.01."
#   "Bar. B closes the gap: an arm passing the guard reaches unseen both-right of at least 0.957 (the joint model's 0.987 minus 0.03).
#    B leaves a gap: every arm passing the guard is below 0.957. The bootstrap interval over the 50 combinations (97.5 percent) is
#    printed beside each."
#   "Prediction. Leaves a gap, at about 0.8: the best arm reaches 0.68 to 0.75 ... A surprise would be an arm at 0.90 or above."
B_PER_COMBINATION = 20
B_ARMS = {"B0": (20, 0.05), "B1": (20, 0.15), "B2": (50, 0.05), "B3": (50, 0.15)}
B_IDENTITY_COMBINATIONS = 8
GUARD_COLOUR_MIN = 0.98
GUARD_NO_STROKE_MAX = 0.01
JOINT_UNSEEN = 0.987
CLOSE_MARGIN = 0.03
CLOSE_BAR = 0.957                                         # JOINT_UNSEEN - CLOSE_MARGIN, as the design writes it
assert abs(JOINT_UNSEEN - CLOSE_MARGIN - CLOSE_BAR) < 1e-9
B_INTERVAL = 97.5
B_SURPRISE_AT = 0.90
BOOTSTRAP, BOOTSTRAP_SEED = 10000, 5002
B_BAR_TEXT = ("Guard, before an arm counts: colour right on at least 0.98 and pictures with no stroke at most 0.01. B closes the gap: an "
              "arm passing the guard reaches unseen both-right of at least 0.957 (the joint model's 0.987 minus 0.03). B leaves a gap: "
              "every arm passing the guard is below 0.957. Bootstrap interval over the 50 combinations at 97.5 percent beside each.")
B_PREDICTION = ("Leaves a gap, at about 0.8: the best arm reaches 0.68 to 0.75, because more sampling cannot put mass where the digit "
                "expert has none. A surprise would be an arm at 0.90 or above.")


def arm_run(arm):
    k, size = B_ARMS[arm]
    return f"{B_RUN}/plain-k{k}-s{size:.2f}"


IDENTITY_RUN = f"{B_RUN}/identity"
B0_IDENTITY_FILE = "identity-b0-batch20.json"
B0_NOTE = ("B0 redrawn in batches of 20, supervisor's choice, 9 December, because batch size changes floating-point results: 115 of 160 "
           "pictures differ, typically 2 pixels by 1 grey level.")
D48_PLAIN_K20 = ROOT / d48.SAMPLE_RUN / "plain-k20"


# ---------------------------------------------------------------------------------------------------------------------------------------
# helpers


def sheet(rows, labels, scale=2, gap=2, label_w=70):
    """rows: list of (n, 28, 28, 3) uint8 arrays, one per row; one PNG-ready array with a text label left of each row."""
    n = max(len(r) for r in rows)
    cell = 28 * scale + gap
    img = Image.new("RGB", (label_w + n * cell, len(rows) * cell), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    for i, (r, lab) in enumerate(zip(rows, labels)):
        draw.text((4, i * cell + cell // 2 - 6), lab, fill=(0, 0, 0))
        for j, p in enumerate(r):
            tile = Image.fromarray(p, "RGB").resize((28 * scale, 28 * scale), Image.NEAREST)
            img.paste(tile, (label_w + j * cell, i * cell))
    return img


def checks_passed():
    sc = json.loads((ROOT / d44.DATA_RUN / "scorer" / "scorer-check.json").read_text())
    if not sc["scorer_check_passes"]:
        raise SystemExit("D44's scorer check has not passed")
    return sc


# ---------------------------------------------------------------------------------------------------------------------------------------
# stage A


def a_seeds(expert, label):
    s = [A_SEED_BASE[expert] + A_PER_LABEL * label + i for i in range(A_PER_LABEL)]
    if any(SEALED[0] <= x <= SEALED[1] for x in s):
        raise SystemExit("a stage A seed is in the sealed range")
    return s


def expert_denoiser(net, label, n):
    lab = F.one_hot(torch.full((n,), label, device=d44.DEV), 10).float()

    def denoise(x, s, step, second=False):
        return net(x, s.expand(len(x)), lab).float()
    return denoise


@torch.no_grad()
def cmd_expert_sample(args):
    folder = d44.new_folder(args.run)
    out = folder / f"{args.expert}.npz"
    if out.exists():
        print(json.dumps({"already_sampled": str(out)}), flush=True)
        return
    sub0 = folder / args.expert
    if sub0.exists() and any(sub0.iterdir()) and not args.resume:
        raise SystemExit(f"{sub0} already holds files; --resume continues it without overwriting")
    nets, paths = d44.load_experts()
    net = nets[A_EXPERT_INDEX[args.expert]]
    pics, labs, seeds, calls, begin = [], [], [], set(), time.time()
    for label in range(10):
        ss = a_seeds(args.expert, label)
        sub = sub0 / f"l{label}"
        files = [sub / f"{s:06d}.png" for s in ss]
        if all(f.exists() for f in files):
            imgs = np.stack([np.asarray(Image.open(f).convert("RGB")) for f in files])
        else:
            den = d48.Counted(expert_denoiser(net, label, len(ss)))
            imgs = d44.crop28(d44.decode(d44.draw(den, ss)))
            calls.add(den.calls)
            sub.mkdir(parents=True, exist_ok=True)
            for f, im in zip(files, imgs):
                if f.exists():
                    if not np.array_equal(np.asarray(Image.open(f).convert("RGB")), im):
                        raise SystemExit(f"a redrawn picture differs from {f}; nothing more is written")
                else:
                    Image.fromarray(im, "RGB").save(f)
        pics.append(imgs)
        labs += [label] * len(ss)
        seeds += ss
        print(json.dumps({"expert": args.expert, "label": label, "seconds": round(time.time() - begin, 1)}), flush=True)
    if calls and calls != {2 * ps.STEPS - 1}:
        raise SystemExit(f"evaluations per picture {sorted(calls)}, expected {2 * ps.STEPS - 1}")
    arr = np.concatenate(pics)
    np.savez(out, pictures=arr, label=np.array(labs), seed=np.array(seeds))
    d44.write_json(folder / f"{args.expert}-timing.json", {
        "expert": args.expert, "pictures": int(len(arr)), "network": paths[A_EXPERT_INDEX[args.expert]],
        "evaluations_per_picture": 2 * ps.STEPS - 1, "seeds": f"{A_SEED_BASE[args.expert]} + {A_PER_LABEL} label + i",
        "seconds": round(time.time() - begin, 1), "device": ps.device_name()})
    print(json.dumps({"expert": args.expert, "pictures": int(len(arr)), "seconds": round(time.time() - begin, 1)}), flush=True)


def cmd_expert_read(args):
    folder = d44.new_folder(args.run)
    if (folder / "d50-a-read.json").exists():
        raise SystemExit("d50-a-read.json exists")
    checks_passed()
    seen, _ = d44.seen_table()
    committed = json.loads(d44.SEEN_JSON.read_text())["seen"]
    table = np.zeros((10, 10), bool)
    for d, c in committed:
        table[d, c] = True
    if not np.array_equal(table, seen):
        raise SystemExit("the seen table differs from the committed seen-combinations.json")
    scorer = d44.load_scorer()
    names = [n for n, _ in d44.PALETTE]
    res = {"design": DESIGN, "bars": A_BAR_TEXT, "prediction": A_PREDICTION, "seen_table": committed,
           "rules": {"colour": "paper1_d44.score's pixel rule: stroke = largest channel above 0.25 of 255; colour = the stroke's mean "
                               "RGB to the nearest palette colour; no stroke = no colour, counted outside the seen colours",
                     "digit": "paper1_d44.score's grey digit classifier (D44's scorer.pt) on the stroke mask; a picture with no stroke "
                              "is counted outside the seen digits"},
           "experts": {}}
    sheets = {}
    for expert in ("digit", "colour"):
        z = np.load(ROOT / args.run / f"{expert}.npz")
        x, lab = z["pictures"], z["label"]
        pd_, pc_ = d44.score(scorer, x)
        stroke = pc_ >= 0
        read = pc_ if expert == "digit" else pd_            # the other attribute
        per_label, hist, right = [], [], []
        for l in range(10):
            m = lab == l
            r, st = read[m], stroke[m]
            if expert == "digit":
                inside = st & seen[l, np.where(st, r, 0)]
                told_right = pd_[m] == l
            else:
                inside = st & seen[np.where(st, r, 0), l]
                told_right = st & (pc_[m] == l)
            h = [int(((r == v) & st).sum()) for v in range(10)] + [int((~st).sum())]
            per_label.append({"label": l, "name": str(l) if expert == "digit" else names[l], "pictures": int(m.sum()),
                              "share_inside_seen": round(float(inside.mean()), 5),
                              "share_inside_seen_among_stroke": round(float(inside[st].mean()), 5) if st.any() else None,
                              "no_stroke": int((~st).sum()), "told_label_read_back": round(float(told_right.mean()), 5),
                              "seen_partners": [int(v) for v in np.flatnonzero(seen[l] if expert == "digit" else seen[:, l])]})
            hist.append(h)
        share = float(np.mean([p["share_inside_seen"] for p in per_label]))
        res["experts"][expert] = {
            "pictures": int(len(x)), "share_inside_seen_mean_over_labels": round(share, 5),
            "share_inside_seen_among_stroke_mean": round(float(np.mean([p["share_inside_seen_among_stroke"] or 0 for p in per_label])), 5),
            "told_label_read_back_mean": round(float(np.mean([p["told_label_read_back"] for p in per_label])), 5),
            "no_stroke": int((~stroke).sum()), "per_label": per_label,
            "histogram": {"rows": "the label the expert was told (digit expert: digits 0 to 9; colour expert: colours in palette order)",
                          "columns": ("colour read, palette order, then no stroke" if expert == "digit"
                                      else "digit read 0 to 9, then no stroke"), "counts": hist}}
        sheets[expert] = sheet([x[lab == l][:20] for l in range(10)],
                               [f"digit {l}" if expert == "digit" else names[l] for l in range(10)])
    sd = res["experts"]["digit"]["share_inside_seen_mean_over_labels"]
    sc_ = res["experts"]["colour"]["share_inside_seen_mean_over_labels"]
    res["against_the_bars"] = {"bias_bar": BIAS_BAR, "digit_share": sd, "colour_share": sc_,
                               "digit_share_at_least_bar": sd >= BIAS_BAR, "colour_share_at_least_bar": sc_ >= BIAS_BAR,
                               "bias_present": bool(sd >= BIAS_BAR or sc_ >= BIAS_BAR),
                               "prediction_both_above_0.95": bool(sd > A_PREDICTION_ABOVE and sc_ > A_PREDICTION_ABOVE),
                               "surprise_digit_below_0.80": bool(sd < A_SURPRISE_DIGIT_BELOW)}
    d44.write_json(folder / "d50-a-read.json", res)
    for expert, im in sheets.items():
        im.save(folder / f"d50-a-{expert}-expert-sheet.png")
    lines = ["# D50 stage A read: how biased each expert is", "", f"Design: {DESIGN}", "", f"Bar (from the design): {A_BAR_TEXT}", "",
             f"Prediction (from the design): {A_PREDICTION}", "",
             "| Expert | Pictures | Share inside the seen partners (mean over 10 labels) | Same, among pictures with a stroke | "
             "Told label read back | No stroke |", "|---|---|---|---|---|---|"]
    for expert in ("digit", "colour"):
        e = res["experts"][expert]
        lines.append(f"| {expert} | {e['pictures']} | {e['share_inside_seen_mean_over_labels']:.4f} | "
                     f"{e['share_inside_seen_among_stroke_mean']:.4f} | {e['told_label_read_back_mean']:.4f} | {e['no_stroke']} |")
    lines += ["", "Against the bar:", "```", json.dumps(res["against_the_bars"], indent=1), "```"]
    for expert in ("digit", "colour"):
        e = res["experts"][expert]
        cols = names if expert == "digit" else [str(v) for v in range(10)]
        title = ("Digit expert: rows the digit it was told, columns the colour read (counts of 200; * marks a seen pair)"
                 if expert == "digit" else
                 "Colour expert: rows the colour it was told, columns the digit read (counts of 200; * marks a seen pair)")
        lines += ["", f"## {title}", "", "| Told | " + " | ".join(cols) + " | no stroke | share inside seen |",
                  "|---|" + "---|" * 12]
        for l, (h, p) in enumerate(zip(e["histogram"]["counts"], e["per_label"])):
            cells = [f"{h[v]}{'*' if (seen[l, v] if expert == 'digit' else seen[v, l]) else ''}" for v in range(10)]
            lines.append(f"| {p['name']} | " + " | ".join(cells) + f" | {h[10]} | {p['share_inside_seen']:.3f} |")
        lines += ["", f"Picture sheet: `d50-a-{expert}-expert-sheet.png` (the first 20 pictures of each label, one row per label)."]
    (folder / "d50-a-read.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({"against_the_bars": res["against_the_bars"]}), flush=True)


# ---------------------------------------------------------------------------------------------------------------------------------------
# stage B


def d48_png(d, c, s):
    return np.asarray(Image.open(D48_PLAIN_K20 / "unseen" / f"d{d}c{c}" / f"{s:06d}.png").convert("RGB"))


@torch.no_grad()
def cmd_b_identity(args):
    folder = d44.new_folder(args.run)
    out = folder / "identity.json"
    if out.exists():
        raise SystemExit(f"{out} exists")
    z = np.load(folder / "unseen.npz")
    rows = d48.cut(d48.seeds_of("unseen"), B_PER_COMBINATION, B_IDENTITY_COMBINATIONS)
    ident = [tuple(r) for r in json.loads(d44.SPLITS_JSON.read_text())["identity_seeds"]]
    if sorted(rows) != sorted((int(d), int(c), int(s)) for d, c, s in zip(z["digit"], z["colour"], z["seed"])):
        raise SystemExit("the identity run's pictures are not the first 20 seeds of the first 8 unseen combinations")
    if not all(r in rows for r in ident):
        raise SystemExit("an identity seed is outside the identity run")
    at = {int(s): i for i, s in enumerate(z["seed"])}
    eq = {s: bool(np.array_equal(z["pictures"][at[s]], d48_png(d, c, s))) for d, c, s in rows}
    diff = [int((z["pictures"][at[s]].astype(int) != d48_png(d, c, s).astype(int)).sum()) for d, c, s in rows]
    passes = all(eq[s] for _, _, s in ident)
    timing = json.loads((folder / "unseen-timing.json").read_text())
    res = {"design": DESIGN, "rule": "paper1_d48.py sample --system plain --set unseen --k 20 --size 0.05 --per-combination 20 "
                                     "--combinations 8 (each combination one batch of 20) against D48's plain-k20 PNGs (each "
                                     "combination drawn as one batch of 100); the pass rests on D44's 8 identity seeds",
           "identity_seeds": ident, "identity_seeds_equal": sum(eq[s] for _, _, s in ident),
           "all_pictures_equal": f"{sum(eq.values())}/{len(eq)}", "pixels_differing_total": int(sum(diff)),
           "sample_timing": {k: timing[k] for k in ("k", "corrector_size", "per_combination", "combinations", "pictures",
                                                     "evaluations_per_picture", "seconds", "device")},
           "identity_passes": bool(passes)}
    if not passes:
        d, c, _ = ident[0]
        ss = sorted(s for dd, cc, s in d48.seeds_of("unseen") if (dd, cc) == (d, c))
        make, _ = d48.load_system("plain")
        imgs = d44.crop28(d44.decode(d48.draw(make(d, c, len(ss)), ss, 20, 0.05)))
        res["diagnostic_batch_of_100"] = {
            "combination": [d, c], "rule": "the first identity combination drawn whole (100 seeds, one batch) at K 20, size 0.05",
            "equal_to_d48": f"{sum(np.array_equal(im, d48_png(d, c, s)) for s, im in zip(ss, imgs))}/{len(ss)}"}
    d44.write_json(out, res)
    print(json.dumps(res), flush=True)
    if not passes:
        raise SystemExit("identity failed: the new flags at K 20, size 0.05, 20 per combination do not reproduce D48's pictures")


def cmd_b0_identity(args):
    folder = d44.new_folder(args.run)
    out = folder / B0_IDENTITY_FILE
    if out.exists():
        raise SystemExit(f"{out} exists")
    first = np.load(folder / "unseen.npz")
    rows = [(int(d), int(c), int(s)) for d, c, s in zip(first["digit"], first["colour"], first["seed"])]
    if sorted(rows) != sorted(d48.cut(d48.seeds_of("unseen"), B_PER_COMBINATION, B_IDENTITY_COMBINATIONS)):
        raise SystemExit("the first identity run is not the first 20 seeds of the first 8 unseen combinations")
    b0, src = b_pictures("B0", rows)
    eq = [bool(np.array_equal(a, b)) for a, b in zip(first["pictures"], b0)]
    at = {s: i for i, (_, _, s) in enumerate(rows)}
    ident = [tuple(r) for r in json.loads(d44.SPLITS_JSON.read_text())["identity_seeds"]]
    passes = all(eq[at[s]] for _, _, s in ident)
    old = np.stack([d48_png(d, c, s) for d, c, s in rows])
    scorer = d44.load_scorer()
    dg, co = np.array([d for d, _, _ in rows]), np.array([c for _, c, _ in rows])

    def both(x):
        pd_, pc_ = d44.score(scorer, x)
        return (pd_ == dg) & (pc_ == co), pd_, pc_
    b_old, pd_o, pc_o = both(old)
    b_new, pd_n, pc_n = both(first["pictures"])
    res = {"design": DESIGN, "note": B0_NOTE,
           "rule": "the B0 arm (K 20, size 0.05, 20 per combination, one batch of 20 per combination) at the first 8 unseen combinations "
                   "against the 160 pictures of the first identity run (the same settings, an earlier job), byte for byte; the pass "
                   "rests on D44's 8 identity seeds, all 160 reported",
           "b0_source": src, "identity_seeds": ident, "identity_seeds_equal": sum(eq[at[s]] for _, _, s in ident),
           "all_pictures_equal": f"{sum(eq)}/{len(eq)}", "identity_passes": bool(passes),
           "side_note_deciding_nothing": {
               "what": "D44's scorer on the same 160 seeds: D48's batch-of-100 pictures against the batch-of-20 pictures",
               "both_right_d48_batch_100": round(float(b_old.mean()), 5), "both_right_batch_20": round(float(b_new.mean()), 5),
               "pictures_whose_digit_or_colour_read_changed": int(((pd_o != pd_n) | (pc_o != pc_n)).sum())}}
    d44.write_json(out, res)
    print(json.dumps(res), flush=True)
    if not passes:
        raise SystemExit("b0-identity failed: the B0 arm does not reproduce the first identity run's pictures")


def cmd_wait_identity(args):
    f = ROOT / IDENTITY_RUN / B0_IDENTITY_FILE
    end = time.time() + args.hours * 3600
    while not f.exists():
        if time.time() > end:
            raise SystemExit(f"{f} still missing after {args.hours} hours")
        time.sleep(60)
    if not json.loads(f.read_text())["identity_passes"]:
        raise SystemExit("the stage B identity failed")
    print(json.dumps({"identity_passes": True}), flush=True)


def cmd_wait(args):
    need = [ROOT / p for p in args.files.split(",")]
    end = time.time() + args.hours * 3600
    while True:
        missing = [str(p) for p in need if not p.exists()]
        if not missing:
            print(json.dumps({"all_present": len(need)}), flush=True)
            return
        if time.time() > end:
            raise SystemExit(f"still missing after {args.hours} hours: {missing}")
        time.sleep(120)


def b_pictures(arm, rows):
    f = ROOT / arm_run(arm) / "unseen.npz"
    z = np.load(f)
    at = {int(s): i for i, s in enumerate(z["seed"])}
    idx = np.array([at[s] for _, _, s in rows])
    if not (np.array_equal(z["digit"][idx], [d for d, _, _ in rows]) and np.array_equal(z["colour"][idx], [c for _, c, _ in rows])):
        raise SystemExit(f"{f}: labels do not match the seeds")
    return z["pictures"][idx], str(f)


def cmd_b_read(args):
    folder = d44.new_folder(args.run)
    if (folder / "d50-b-read.json").exists():
        raise SystemExit("d50-b-read.json exists")
    checks_passed()
    ident = json.loads((ROOT / IDENTITY_RUN / B0_IDENTITY_FILE).read_text())
    if not ident["identity_passes"]:
        raise SystemExit("the stage B identity (b0-identity) has not passed")
    registered = json.loads((ROOT / IDENTITY_RUN / "identity.json").read_text())
    rows = d48.cut(d48.seeds_of("unseen"), B_PER_COMBINATION)
    combos = d48.combos_of(rows)
    if len(rows) != 1000 or len(combos) != 50:
        raise SystemExit(f"{len(rows)} pictures over {len(combos)} combinations, expected 1,000 over 50")
    dg, co = np.array([d for d, _, _ in rows]), np.array([c for _, c, _ in rows])
    scorer = d44.load_scorer()
    boot = np.random.default_rng(BOOTSTRAP_SEED).integers(0, len(combos), size=(BOOTSTRAP, len(combos)))
    lo_q, hi_q = (100 - B_INTERVAL) / 2, 100 - (100 - B_INTERVAL) / 2
    res = {"design": DESIGN, "note": B0_NOTE, "bars": B_BAR_TEXT, "prediction": B_PREDICTION,
           "identity": {k: ident[k] for k in ("identity_passes", "identity_seeds_equal", "all_pictures_equal",
                                              "side_note_deciding_nothing")},
           "registered_identity_against_d48_failed": {k: registered[k] for k in ("identity_passes", "identity_seeds_equal",
                                                                              "all_pictures_equal", "pixels_differing_total",
                                                                              "diagnostic_batch_of_100") if k in registered},
           "pictures": "D44's 50 unseen combinations x the first 20 of D48's seeds of each (1,000); D44's scorer",
           "bootstrap": f"{BOOTSTRAP} resamples of the 50 combinations (seed {BOOTSTRAP_SEED}), percentile interval at {B_INTERVAL} "
                        f"percent ({lo_q}, {hi_q}), the same resamples for every arm",
           "arms": {}}
    per, both_by, pics = {}, {}, {}
    for arm, (k, size) in B_ARMS.items():
        x, src = b_pictures(arm, rows)
        pd_, pc_ = d44.score(scorer, x)
        both = (pd_ == dg) & (pc_ == co)
        share = d44.per_combo_shares(both, dg, co, combos)
        per[arm], both_by[arm], pics[arm] = share, both, x
        colour_right = float((pc_ == co).mean())
        no_stroke = float((pc_ == -1).mean())
        a = {"k": k, "size_fraction_of_sigma2": size, "source": src, "pictures": int(len(x)),
             "both_right": round(float(both.mean()), 5),
             "both_right_interval_over_combinations": [round(float(np.percentile(share[boot].mean(1), q)), 5) for q in (lo_q, hi_q)],
             "digit_right": round(float((pd_ == dg).mean()), 5), "colour_right": round(colour_right, 5),
             "no_stroke_share": round(no_stroke, 5), "no_stroke": int((pc_ == -1).sum()),
             "evaluations_per_picture": d48.evaluations_per_picture(k),
             "guard_colour_right_at_least_0.98": colour_right >= GUARD_COLOUR_MIN,
             "guard_no_stroke_at_most_0.01": no_stroke <= GUARD_NO_STROKE_MAX}
        a["passes_guard"] = a["guard_colour_right_at_least_0.98"] and a["guard_no_stroke_at_most_0.01"]
        a["reaches_0.957"] = a["both_right"] >= CLOSE_BAR
        if arm != "B0":
            diff = share - per["B0"]
            bs = diff[boot].mean(1)
            a["minus_B0_same_seeds_deciding_nothing"] = {
                "difference": round(float(diff.mean()), 5),
                "interval": [round(float(np.percentile(bs, lo_q)), 5), round(float(np.percentile(bs, hi_q)), 5)],
                "wrong_at_B0_right_here": int((~both_by["B0"] & both).sum()), "right_at_B0_wrong_here": int((both_by["B0"] & ~both).sum()),
                "mean_abs_pixel_change_0_255": round(float(np.abs(x.astype(np.int16) - pics["B0"].astype(np.int16)).mean()), 3)}
        res["arms"][arm] = a
        print(json.dumps({arm: a}), flush=True)
    guarded = {arm: a for arm, a in res["arms"].items() if a["passes_guard"]}
    closes = any(a["reaches_0.957"] for a in guarded.values())
    best = max(guarded, key=lambda arm: guarded[arm]["both_right"]) if guarded else None
    res["against_the_bars"] = {
        "close_bar": CLOSE_BAR, "arms_passing_guard": sorted(guarded), "best_arm_passing_guard": best,
        "best_both_right": guarded[best]["both_right"] if best else None,
        "b_closes_the_gap": bool(closes), "b_leaves_a_gap": bool(guarded) and not closes,
        "no_arm_passes_the_guard": not guarded,
        "surprise_an_arm_at_0.90_or_above": any(a["both_right"] >= B_SURPRISE_AT for a in res["arms"].values())}
    d44.write_json(folder / "d50-b-read.json", res)
    first = [i for i, (d, c, s) in enumerate(rows) if s == min(ss for dd, cc, ss in rows if (dd, cc) == (d, c))]
    sheet([pics[arm][first] for arm in B_ARMS],
          [f"{arm} K{B_ARMS[arm][0]} {B_ARMS[arm][1]}" for arm in B_ARMS], label_w=110).save(folder / "d50-b-sheet.png")
    sn = ident["side_note_deciding_nothing"]
    lines = ["# D50 stage B read: more corrector on the plain sum", "", B0_NOTE, "", f"Design: {DESIGN}", "",
             f"Bar (from the design): {B_BAR_TEXT}", "", f"Prediction (from the design): {B_PREDICTION}", "",
             f"Identity (the B0 arm at the first 8 unseen combinations against the first identity run, both in batches of 20): passes "
             f"{ident['identity_passes']}, identity seeds equal {ident['identity_seeds_equal']}/8, all compared "
             f"{ident['all_pictures_equal']}. The registered identity against D48's batch-of-100 pictures: identity seeds equal "
             f"{registered['identity_seeds_equal']}/8, all compared {registered['all_pictures_equal']}.", "",
             f"Side note, deciding nothing: on those 160 seeds both right is {sn['both_right_d48_batch_100']} for D48's batch-of-100 "
             f"pictures and {sn['both_right_batch_20']} for the batch-of-20 pictures; "
             f"{sn['pictures_whose_digit_or_colour_read_changed']} picture's digit or colour read changed.", "",
             f"| Arm | K | Step (x sigma^2) | Unseen both right [{B_INTERVAL}% over combinations] | Digit right | Colour right | "
             "No stroke | Passes guard | Minus B0 (same seeds) |", "|---|---|---|---|---|---|---|---|---|"]
    for arm, a in res["arms"].items():
        iv = a["both_right_interval_over_combinations"]
        m = a.get("minus_B0_same_seeds_deciding_nothing")
        lines.append(f"| {arm} | {a['k']} | {a['size_fraction_of_sigma2']} | {a['both_right']:.3f} [{iv[0]:.3f}, {iv[1]:.3f}] | "
                     f"{a['digit_right']:.3f} | {a['colour_right']:.3f} | {a['no_stroke']} / {a['pictures']} | {a['passes_guard']} | "
                     + (f"{m['difference']:+.3f} [{m['interval'][0]:+.3f}, {m['interval'][1]:+.3f}] |" if m else "|"))
    lines += ["", "Against the bar:", "```", json.dumps(res["against_the_bars"], indent=1), "```", "",
              "Picture sheet: `d50-b-sheet.png` (one row per arm, the first seed of each of the 50 unseen combinations, same seeds "
              "down each column)."]
    (folder / "d50-b-read.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({"against_the_bars": res["against_the_bars"]}), flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)
    p = sub.add_parser("expert-sample")
    p.add_argument("--run", required=True)
    p.add_argument("--expert", choices=("digit", "colour"), required=True)
    p.add_argument("--resume", action="store_true")
    for name in ("expert-read", "b-identity", "b0-identity", "b-read"):
        sub.add_parser(name).add_argument("--run", required=True)
    p = sub.add_parser("wait-identity")
    p.add_argument("--run", required=True)
    p.add_argument("--hours", type=float, default=3.0)
    p = sub.add_parser("wait")
    p.add_argument("--run", required=True)
    p.add_argument("--files", required=True, help="comma-separated paths under paper1/")
    p.add_argument("--hours", type=float, default=8.0)
    args = ap.parse_args(argv)
    {"expert-sample": cmd_expert_sample, "expert-read": cmd_expert_read, "b-identity": cmd_b_identity,
     "b0-identity": cmd_b0_identity, "wait-identity": cmd_wait_identity, "wait": cmd_wait, "b-read": cmd_b_read}[args.stage](args)


if __name__ == "__main__":
    main()
