#!/usr/bin/env python3
"""Paper 1, D25: layouts moved 2 to 3 pixels apart (artifacts/notes/paper-1-investigation/review-experiment-designs.md, section 'D25:
layouts moved 2 to 3 pixels apart (review step 3)', design commit 30e73c11). Nothing here changes the design; this file writes down
how D25 is drawn, checked and read, committed before any D25 picture exists and before any reviewer exists.

Question (the design's). Does the correction draw contact itself, or does it draw what the layout tells it?

The layouts. The paper's recipe's rule layouts, D15's rule unchanged (paper1_d15_rule.centres and draw_maps, constants fixed there).
  unmoved   paper1_d15_rule.rule_layouts(k, seeds): D15's layout for each seed.
  moved     the same centres, with the touching pair (red[0] and blue[0], the rule's one touching red-blue pair) moved apart along the
            line joining their centres, symmetrically about their midpoint, until the gap between their rims is RIM_GAP = 2.5 pixels:
            the centre distance becomes R_RED + R_BLUE + 2.5 (11.1669 pixels), where R_RED + R_BLUE (8.6669) is the rule's distance
            at which the two rims meet. Every other centre is unchanged. Maps drawn by paper1_d15_rule.draw_maps, as D15's.
  The design's parenthesis ('the rule's touching distance plus 2.5 pixels') is read as rims-meeting distance plus 2.5, which is what
  makes the gap between rims 2.5 pixels; the rule's drawn distance (R_RED + R_BLUE) x a factor in 1.0 to 1.15 is replaced, not added to.
  `layouts` checks every moved layout of the 626 (rim gap 2.5 to 1e-9, every other centre unchanged) and reports, deciding nothing,
  moved centres outside the rule's region, moved centres nearer than MIN_SPACING to another centre, and layouts in which some other
  red-blue pair already sits within the rule's touching range (centre distance at most (R_RED + R_BLUE) x 1.15), moved and unmoved.

Our side: D15's pipeline (paper1_d15_tries.py sample: D13's paper1_d13_layout_best.py --arm d13, D11's network with the layout given,
D12's sampler), one try (try 0: the case seeds, in D2's batch layout of 128 per count), so no pick. The steps:
  ON   B442's repair at step 14 (paper1_improved_sampler.ORIGINAL_PLAN, the planner B442Then18 calls at step 14), hold 8
  ON   late weight 0 (D2), autoguidance placement a, weight 1.5, steps 23 to 31 (P1-dk, D12)
  ON   D11's layout input, a layout on every call, with D13's per-call row check (mismatches must be 0)
  OFF  the removal step: P1-ct's step-18 removal with look-ahead. paper1_look_undo.py is entered with --mode off in place of
       --mode b442-look-undo-both (its 'off': B442's planner at step 14 only, no step 18 planned, tried or looked ahead); every wrapper
       around it (D13, D12, D2) is unchanged and still checks it was called with b442-look-undo-both
  OFF  the pick and tries 1 to 3: one try, try 0
Identity, before any D25 picture: the same wrapper with removal restored (--removal on, so --mode b442-look-undo-both as D15 ran) and
unmoved layouts, on the first IDENTITY_CASES (128) cases of each count, one batch of 128, must equal D15's try 0
(paper1-d15-tries-626/rule-try0-c<k>) byte for byte on the first IDENTITY_REGISTERED (32); all 128 are reported. So the only switches
between D15's try 0 and D25's unmoved run are the removal step and nothing else, and between unmoved and moved only the layout.
Also reported (auto, deciding nothing): unmoved with removal off against D15's try 0 on every case whose step-18 removals D15 did not
keep (there the removal step changed nothing, so the pictures should be byte-identical).

The joint model given layouts (EXP-G-06; paper1_g06_joint_layout.py, the kept snapshot paper1-g06-layout/ema-004000.pt, its sampler
unchanged: EXP-F-05's tuned joint sampler, repair at step 10, autoguidance weight 2). The same probe: one try from the case seeds (try
0), unmoved against moved, the same layouts drawn from the same seeds, batches of 128 per count. The joint sampler has no removal step
and no pick in one try; its step-10 repair stays on, as our step-14 repair does. Identity: with paper1_d11_layout.layouts_for left as it
is (training layouts, as EXP-G-06 sampled), the first 128 cases of each count must equal EXP-G-06's try 0
(paper1-g06-tries-626/given-try0-c<k>) byte for byte on the first 32, so this wrapper changes nothing but the layout. Read
automatically only.

Folders (under /datasets/mmolefe/poe_repair_min/paper1/):
  paper1-d25-layouts                      layouts.json and unmoved-beside-moved.png (CPU, before sampling)
  paper1-d25-tries-626/identity-c<k>      ours, unmoved, removal on, first 128;  identity-c<k>-same/identity.json
  paper1-d25-tries-626/unmoved-c<k>       ours, unmoved, removal off, the 626
  paper1-d25-tries-626/moved-c<k>         ours, moved, removal off, the 626;     auto-read/auto-read.json
  paper1-d25-g06-626/...                  the joint model, the same names (identity-c<k> with training layouts)
  paper1-d25-read                         side-by-side.json: both automatic ratios
  paper1-d25-blind-150                    the blind sheet and blind-read.json

The automatic read (auto). On each run's 626 pictures: contact by the pixel rule (paper1_sample.contact: some red pixel within 1
pixel of some blue pixel, the rule D9's pick reads) and counts by the learned counter (P1-ai, paper1_best_sampler.LearnedCounter), as
paper1_d9_pick.py reads them. Contact share = pictures with pixel contact / 626. The read, the design's:
  ratio = contact share (moved) / contact share (unmoved)
  registered lines (review-experiment-designs.md, D25): Learned at 0.90 or above; Follows the layout below 0.50; Partly between.
  Prediction (the design's): about 0.6 to 0.75.
Beside it, deciding nothing: per count, the paired table (contact in both, only unmoved, only moved, neither), counts right, the share
of moved cases with contact among those whose moved layout has no other red-blue pair within touching range, network calls per picture.

The blind read (the design's: 150 cases drawn at random, 75 per layout, to check the automatic read; ours only). random.Random(1473)
draws 150 distinct cases of the 626 in one sample; the first 75 drawn show their moved picture, the other 75 their unmoved picture, so
no case appears twice. Sheet as D15's (P1-da's brief word for word, P1-cy's strict contact rule, 8x nearest neighbour to 512 x 512,
P1-dd's 60 renderer-known controls), fresh letter-only names (SHUFFLE_SEED 1470, assignment random.Random(1471)) checked against every
earlier sheet's key.json, N_LISTS = 3 lists of 70 (210 pictures) dealt from LIST_SEED 1474, overlap lists o1 and o2 (10 percent of the
non-control pictures and of the controls, OVERLAP_SEED 1472): 5 reviewer lists. Seeds 1470 to 1474 are used by no earlier sheet or
script (checked by `build` against every */key.json shuffle seed and every */lists.json seed). The leak check searches sheet/ and
calls/ for row names, source paths, file names, case numbers and source folder names; any hit exits 1.
  read: blind contact share among the 75 moved and among the 75 unmoved (touching == yes), the blind ratio, and beside it the pixel
  rule on the same 150 pictures (its ratio, and blind against pixel per layout); counts right; controls overall and per list;
  overlap agreement; and both automatic 626 ratios from the auto reads. Numbers only: no line is applied to the 150.

  python paper1_d25_moved.py layouts --run paper1-d25-layouts
  python paper1_d25_moved.py sample --model ours --layout {unmoved,moved} --removal {on,off} <paper1_d13_layout_best.py sample flags>
  python paper1_d25_moved.py sample --model joint --layout {unmoved,moved,training} <paper1_g06_joint_layout.py sample flags, no --arm>
  python paper1_d25_moved.py identity --model {ours,joint} --run <base>/identity-c<k>-same --count k
  python paper1_d25_moved.py auto --model {ours,joint} --run <base>/auto-read
  python paper1_d25_moved.py side --run paper1-d25-read
  python paper1_d25_moved.py items|build|lists|recheck|read --run paper1-d25-blind-150
"""
import argparse
import hashlib
import json
import math
import random
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "investigation"))
import paper1_d15_rule as rule  # noqa: E402

DESIGN = "review-experiment-designs.md, D25: layouts moved 2 to 3 pixels apart (commit 30e73c11)"
ROOT = rule.PAPER1_ROOT
OURS = ROOT / "paper1-d25-tries-626"
JOINT = ROOT / "paper1-d25-g06-626"
BASE = {"ours": OURS, "joint": JOINT}
LAYOUT_RUN = ROOT / "paper1-d25-layouts"
SIDE_RUN = ROOT / "paper1-d25-read"
D15_TRY0 = ROOT / "paper1-d15-tries-626" / "rule-try0-c{k}"
G06_TRY0 = ROOT / "paper1-g06-tries-626" / "given-try0-c{k}"
G06_KEPT = ROOT / "paper1-g06-layout" / "ema-004000.pt"
D11_CHECKPOINT = str(ROOT / "paper1-d11-layout" / "interaction-final.pt")
COUNTER = ROOT / "paper1-p1ai-counter" / "counter.pt"
COUNTS = (1, 2, 3)
IDENTITY_CASES = 128
IDENTITY_REGISTERED = 32
RIM_GAP = 2.5                                   # pixels between the moved pair's rims (the design's)
MOVED_DISTANCE = rule.R_RED + rule.R_BLUE + RIM_GAP
TOUCH_RANGE = (rule.R_RED + rule.R_BLUE) * rule.FACTOR_HIGH   # the rule's widest touching distance, for the side counts
D12_SETTINGS = {"late_weight": 0.0, "placement": "a", "guide_weight": 1.5, "guide_steps": "23-31"}
STEPS = {"on": ["B442's repair at step 14 (paper1_improved_sampler.ORIGINAL_PLAN), hold 8",
                "late weight 0 (D2)", "autoguidance placement a, weight 1.5, steps 23-31 (P1-dk, D12)",
                "D11's layout input on every call, D13's per-call row check"],
         "off": ["the removal step: P1-ct's step-18 removal with look-ahead (paper1_look_undo.py entered with --mode off)",
                 "the pick and tries 1 to 3 (one try: try 0)"]}
JOINT_STEPS = {"on": ["EXP-F-05's tuned joint sampler unchanged: repair at step 10, hold 8, autoguidance weight 2 (250-kimg guide)",
                      "the layout input on every call (EXP-G-06's kept snapshot), EXP-G-06's per-call row check"],
               "off": ["the pick and tries 1 to 11 (one try: try 0); the joint sampler has no removal step"]}
# the registered read (review-experiment-designs.md, D25), fixed before any picture
LEARNED_MIN = 0.90              # Learned: the ratio at 0.90 or above
FOLLOWS_BELOW = 0.50            # Follows the layout: below 0.50; Partly: between
PREDICTION = ("About 0.6 to 0.75: partly. The correction was trained on scenes whose centres touch, so it has some pull towards "
              "contact, but the layout input dominates where objects go")
# the blind sheet
BLIND_CASES, BLIND_PER_LAYOUT = 150, 75
SHUFFLE_SEED, OVERLAP_SEED, CASE_DRAW_SEED, LIST_SEED = 1470, 1472, 1473, 1474     # 1471 = SHUFFLE_SEED + 1, the name assignment
OWN_SEEDS = tuple(range(1470, 1475))
N_LISTS = 3
MOVED_ROW, UNMOVED_ROW = "moved_layout_one_try", "unmoved_layout_one_try"
ROWS = (MOVED_ROW, UNMOVED_ROW)
ROW_LAYOUT = {MOVED_ROW: "moved", UNMOVED_ROW: "unmoved"}
SOURCE_NAMES = (("paper1-d25-tries-626", "paper1-d25-g06-626", "paper1-d25-layouts", "paper1-d25-read", "paper1-d15-tries-626",
                 "paper1-g06-tries-626", "rule-try0", "given-try0", "auto-read", "moved", "unmoved", "rule_layout")
                + tuple(f"{a}-c{k}" for a in ("moved", "unmoved", "identity") for k in COUNTS))


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def resolve(path):
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def write_new(path, obj):
    path = Path(path)
    if path.exists():
        raise SystemExit(f"{path} exists; refusing to overwrite")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1) + "\n")


def cases():
    split = json.loads((ROOT / "paper1-first-lone-red" / "split.json").read_text())["evaluation"]
    out = [(k, s) for k in COUNTS for s in sorted(split[f"count-{k}"]["touching"])]
    if len(out) != 626:
        raise SystemExit(f"the split holds {len(out)} evaluation touching cases, not 626")
    return out


# ---------------------------------------------------------------------------------------------------------------------------------------
# the moved layout


def moved_centres(k, seed):
    """D15's centres for (k, seed) with red[0] and blue[0] moved apart symmetrically along their joining line to MOVED_DISTANCE."""
    c = rule.centres(k, seed)
    r0, b0 = np.array(c["red"][0]), np.array(c["blue"][0])
    d = float(np.hypot(*(b0 - r0)))
    u = (b0 - r0) / d
    mid = (r0 + b0) / 2
    r1, b1 = mid - u * MOVED_DISTANCE / 2, mid + u * MOVED_DISTANCE / 2
    return {"red": [tuple(float(v) for v in r1)] + c["red"][1:], "blue": [tuple(float(v) for v in b1)] + c["blue"][1:],
            "distance_before": d, "distance_after": float(np.hypot(*(b1 - r1))), "unmoved": c}


def layouts_of(kind):
    """A replacement for paper1_d11_layout.layouts_for drawing the `kind` layout, and the dict it records drawn centres into."""
    drawn = {}

    def layouts(k, seeds):
        import torch
        cs = [rule.centres(k, s) if kind == "unmoved" else moved_centres(k, s) for s in seeds]
        for s, c in zip(seeds, cs):
            drawn[f"count-{k}/{int(s):06d}"] = {"red": [[round(v, 4) for v in p] for p in c["red"]],
                                                "blue": [[round(v, 4) for v in p] for p in c["blue"]]}
        prefix = "rule-count" if kind == "unmoved" else "rule-moved-count"
        return torch.stack([rule.draw_maps(c) for c in cs]), [f"{prefix}-{k}/{int(s):07d}" for s in seeds]
    return layouts, drawn


def other_pairs_in_range(c):
    """Red-blue pairs other than (red[0], blue[0]) whose centres are within TOUCH_RANGE."""
    n = 0
    for i, r in enumerate(c["red"]):
        for j, b in enumerate(c["blue"]):
            if (i, j) != (0, 0) and math.hypot(r[0] - b[0], r[1] - b[1]) <= TOUCH_RANGE:
                n += 1
    return n


def cmd_layouts(args):
    from PIL import Image, ImageDraw
    folder = resolve(args.run)
    for f in ("layouts.json", "unmoved-beside-moved.png"):
        if (folder / f).exists():
            raise SystemExit(f"{folder / f} exists; refusing to overwrite")
    folder.mkdir(parents=True, exist_ok=True)
    cs = cases()
    check = {"layouts": 0, "rim_gap_off_by_more_than_1e-9": 0, "other_centres_changed": 0, "moved_centres_outside_region": 0,
             "moved_centres_nearer_than_min_spacing_to_another": 0, "other_red_blue_pair_in_touching_range_moved": 0,
             "other_red_blue_pair_in_touching_range_unmoved": 0, "rim_gap_before": [], "shift_per_centre": []}
    per_case = {}
    for k, s in cs:
        m = moved_centres(k, s)
        c = m["unmoved"]
        check["layouts"] += 1
        check["rim_gap_off_by_more_than_1e-9"] += abs(m["distance_after"] - (rule.R_RED + rule.R_BLUE) - RIM_GAP) > 1e-9
        check["other_centres_changed"] += (m["red"][1:] != c["red"][1:]) or (m["blue"][1:] != c["blue"][1:])
        moved_pts = [np.array(m["red"][0]), np.array(m["blue"][0])]
        check["moved_centres_outside_region"] += sum(not rule.inside(p) for p in moved_pts)
        others = [np.array(p) for p in m["red"][1:] + m["blue"][1:]]
        check["moved_centres_nearer_than_min_spacing_to_another"] += sum(
            any(np.hypot(*(p - q)) < rule.MIN_SPACING for q in others) for p in moved_pts)
        om, ou = other_pairs_in_range(m), other_pairs_in_range(c)
        check["other_red_blue_pair_in_touching_range_moved"] += om > 0
        check["other_red_blue_pair_in_touching_range_unmoved"] += ou > 0
        check["rim_gap_before"].append(m["distance_before"] - rule.R_RED - rule.R_BLUE)
        check["shift_per_centre"].append((m["distance_after"] - m["distance_before"]) / 2)
        per_case[f"count-{k}/{s:06d}"] = {"distance_before": round(m["distance_before"], 4), "distance_after": round(m["distance_after"], 4),
                                          "other_pairs_in_touching_range_moved": om, "other_pairs_in_touching_range_unmoved": ou}
    for key in ("rim_gap_before", "shift_per_centre"):
        v = np.array(check[key])
        check[key] = {"min": round(float(v.min()), 4), "median": round(float(np.median(v)), 4), "max": round(float(v.max()), 4)}
    check["pass"] = check["rim_gap_off_by_more_than_1e-9"] == 0 and check["other_centres_changed"] == 0
    # the picture: the first 10 cases of each count, left unmoved, right moved, both drawn as the sampler is given them
    scale, gap, pair_gap, label = 4, 6, 28, 16
    cell = rule.SIZE * scale

    def picture(c):
        m = rule.draw_maps(c)
        a = np.zeros((rule.SIZE, rule.SIZE, 3), np.float32)
        a[..., 0], a[..., 2] = m[0].numpy(), m[1].numpy()
        img = Image.fromarray((a * 255).round().astype(np.uint8)).resize((cell, cell), Image.NEAREST)
        ImageDraw.Draw(img).polygon([((cc + 0.5) * scale, (r + 0.5) * scale) for r, cc in rule.REGION], outline=(110, 110, 110))
        return img
    panels = [(k, s) for k in COUNTS for s in sorted(x for kk, x in cs if kk == k)[:10]]
    cols, rows = 5, 6
    W = cols * (2 * cell + gap) + (cols + 1) * pair_gap
    H = rows * (cell + label) + (rows + 1) * pair_gap + 24
    sheet = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(sheet)
    d.text((pair_gap, 6), "each pair: left = D15 rule layout (unmoved), right = D25 moved layout (the touching pair's rims 2.5 px "
                          "apart); red map in red, blue map in blue; grey outline = the rule's centre region", fill=(0, 0, 0))
    for i, (k, s) in enumerate(panels):
        m = moved_centres(k, s)
        x = pair_gap + (i % cols) * (2 * cell + gap + pair_gap)
        y = 24 + pair_gap + (i // cols) * (cell + label + pair_gap)
        d.text((x, y), f"count {k}, case seed {s}", fill=(0, 0, 0))
        sheet.paste(picture(m["unmoved"]), (x, y + label))
        sheet.paste(picture(m), (x + cell + gap, y + label))
    sheet.save(folder / "unmoved-beside-moved.png")
    out = {"design": DESIGN, "rule": f"moved: red[0] and blue[0] moved apart symmetrically along their joining line to centre distance "
                                     f"R_RED + R_BLUE + {RIM_GAP} = {MOVED_DISTANCE:.6f}; every other centre unchanged",
           "touching_range_for_side_counts": TOUCH_RANGE, "check_all_626_try0": check, "per_case": per_case,
           "rule_constants": rule.constants_record(), "picture": str(folder / "unmoved-beside-moved.png")}
    write_new(folder / "layouts.json", out)
    print(json.dumps(check), flush=True)
    if not check["pass"]:
        raise SystemExit("D25 moved-layout check failed")


# ---------------------------------------------------------------------------------------------------------------------------------------
# sample


def cmd_sample(argv):
    usage = ("usage: paper1_d25_moved.py sample --model ours --layout {unmoved,moved} --removal {on,off} <D13 sample flags> | "
             "--model joint --layout {unmoved,moved,training} <G-06 sample flags, no --arm>")
    if len(argv) < 4 or argv[0] != "--model" or argv[2] != "--layout":
        raise SystemExit(usage)
    model, layout, rest = argv[1], argv[3], argv[4:]
    import paper1_d11_layout as pdl
    drawn = None
    if layout in ("unmoved", "moved"):
        pdl.layouts_for, drawn = layouts_of(layout)
    elif not (model == "joint" and layout == "training"):
        raise SystemExit(usage)
    run = rest[rest.index("--run") + 1]
    path = ROOT / run / "summary.json"
    if model == "ours":
        if rest[:1] != ["--removal"] or rest[1] not in ("on", "off"):
            raise SystemExit(usage)
        removal, rest = rest[1], rest[2:]
        if "--mode" not in rest or rest[rest.index("--mode") + 1] != "b442-look-undo-both":
            raise SystemExit("D25 passes --mode b442-look-undo-both to D13's wrapper; --removal off switches the inner mode")
        import paper1_look_undo as plu
        import paper1_d13_layout_best as pdlb
        if removal == "off":
            inner = plu.main

            def main_without_removal(a):
                a = list(a)
                i = a.index("--mode")
                if a[i + 1] != "b442-look-undo-both":
                    raise SystemExit("D25: expected b442-look-undo-both inside")
                a[i + 1] = "off"
                return inner(a)
            plu.main = main_without_removal
        pdlb.main(["--arm", "d13", "sample", *rest])
        s = json.loads(path.read_text())
        want_mode = "off" if removal == "off" else "b442-look-undo-both"
        if s.get("mode") != want_mode or (removal == "off" and s.get("removal_log", {}).get("removals_tried") != 0):
            raise SystemExit(f"D25: mode {s.get('mode')}, removals tried {s.get('removal_log', {}).get('removals_tried')}")
        names = s["d13"]["layout_scenes"]
        prefix = "rule-count-" if layout == "unmoved" else "rule-moved-count-"
        if sorted(names) != sorted(drawn) or any(not v.startswith(prefix) for v in names.values()):
            raise SystemExit("D25: the layouts the sampler recorded are not the ones drawn here")
        s["d25"] = {"design": DESIGN, "model": "ours", "layout": layout, "removal": removal, "inner_mode": s.get("mode"),
                    "steps": {"on": STEPS["on"], "off": (STEPS["off"] if removal == "off" else STEPS["off"][1:])},
                    "moved_rule": None if layout == "unmoved" else f"rims {RIM_GAP} px apart, centre distance {MOVED_DISTANCE:.6f}",
                    "centres": drawn, "rule_file_sha256": sha_file(rule.__file__), "this_file_sha256": sha_file(__file__),
                    "argv": argv}
    elif model == "joint":
        if "--arm" in rest:
            raise SystemExit("D25 sets the joint model's arm (given)")
        import paper1_g06_joint_layout as g06
        g06.main(["sample", "--arm", "given", *rest])
        s = json.loads(path.read_text())
        if s["g06"].get("network") != str(G06_KEPT):
            raise SystemExit(f"D25: the joint network sampled is {s['g06'].get('network')}, not {G06_KEPT}")
        if drawn is not None:
            names = s["g06"]["layout_scenes"]
            prefix = "rule-count-" if layout == "unmoved" else "rule-moved-count-"
            if sorted(names) != sorted(drawn) or any(not v.startswith(prefix) for v in names.values()):
                raise SystemExit("D25: the layouts the joint sampler recorded are not the ones drawn here")
            s["g06"]["layout_rule"] = f"D25 {layout} rule layouts (paper1_d25_moved.py), in place of layouts_for"
        s["d25"] = {"design": DESIGN, "model": "joint", "layout": layout, "steps": JOINT_STEPS,
                    "moved_rule": None if layout != "moved" else f"rims {RIM_GAP} px apart, centre distance {MOVED_DISTANCE:.6f}",
                    "centres": drawn, "network": str(G06_KEPT), "network_sha256": sha_file(G06_KEPT),
                    "rule_file_sha256": sha_file(rule.__file__), "this_file_sha256": sha_file(__file__), "argv": argv}
    else:
        raise SystemExit(usage)
    path.write_text(json.dumps(s, indent=1) + "\n")
    print(json.dumps({"d25": {k: v for k, v in s["d25"].items() if k not in ("centres", "steps")},
                      "layouts_drawn": None if drawn is None else len(drawn)}), flush=True)


# ---------------------------------------------------------------------------------------------------------------------------------------
# identity


def cmd_identity(args):
    folder = resolve(args.run)
    target = folder / "identity.json"
    if target.exists():
        raise SystemExit(f"{target} exists; refusing to overwrite")
    k, base = args.count, BASE[args.model]
    a = base / f"identity-c{k}"
    b = Path(str(D15_TRY0 if args.model == "ours" else G06_TRY0).format(k=k))
    seeds = sorted(s for kk, s in cases() if kk == k)[:IDENTITY_CASES]
    s = json.loads((a / "summary.json").read_text())
    got = sorted(p.name for p in (a / f"count-{k}").glob("*.png"))
    want = [f"{x:06d}.png" for x in seeds]
    same = [(a / f"count-{k}" / n).is_file() and (b / f"count-{k}" / n).is_file()
            and (a / f"count-{k}" / n).read_bytes() == (b / f"count-{k}" / n).read_bytes() for n in want]
    d25 = s.get("d25") or {}
    if args.model == "ours":
        blk = s.get("d13") or {}
        checks = {"d25_unmoved_removal_on": d25.get("layout") == "unmoved" and d25.get("removal") == "on",
                  "inner_mode_b442_look_undo_both": s.get("mode") == "b442-look-undo-both",
                  "arm_d13_layout_given_trained": blk.get("arm") == "d13" and blk.get("layout") == "given"
                  and blk.get("layout_in_trained") is True,
                  "checkpoint_d11s": s.get("checkpoint") == D11_CHECKPOINT,
                  "d12_settings": {"late_weight": s.get("late_weight"), **{kk: blk.get(kk) for kk in ("placement", "guide_weight",
                                                                                                    "guide_steps")}} == D12_SETTINGS,
                  "layout_row_mismatches_zero": (blk.get("layout_rows") or {}).get("mismatches") == 0}
    else:
        g = s.get("g06") or {}
        checks = {"d25_training_layouts": d25.get("layout") == "training", "arm_given": g.get("arm") == "given",
                  "network_kept_snapshot": g.get("network") == str(G06_KEPT),
                  "layout_row_mismatches_zero": (g.get("layout_rows") or {}).get("mismatches") == 0}
    checks.update({"pictures_are_the_first_128": got == want, "first_32_identical": all(same[:IDENTITY_REGISTERED])})
    out = {"rule": f"{a.name} ({'ours: unmoved layouts, removal restored' if args.model == 'ours' else 'joint: training layouts'}, one "
                   f"batch of {IDENTITY_CASES}) against {b} by file bytes; registered: the first {IDENTITY_REGISTERED} identical",
           "a": str(a), "b": str(b), "model": args.model, "count": k, "identical_first_32": sum(same[:IDENTITY_REGISTERED]),
           "identical_all_128": sum(same), "differing": [w for w, ok in zip(want, same) if not ok], "checks": checks,
           "pass": all(checks.values())}
    write_new(target, out)
    print(json.dumps({kk: out[kk] for kk in ("model", "count", "identical_first_32", "identical_all_128", "pass")}), flush=True)
    if not out["pass"]:
        raise SystemExit(f"IDENTITY FAILED ({args.model}, count {k}): " + ", ".join(n for n, v in checks.items() if not v))


# ---------------------------------------------------------------------------------------------------------------------------------------
# the automatic read


def picture_path(model, layout, k, s):
    return BASE[model] / f"{layout}-c{k}" / f"count-{k}" / f"{s:06d}.png"


def pixel_and_counts(paths):
    import paper1_sample as ps
    import paper1_count_read as pcr
    import paper1_best_sampler as pbs
    empty = ps.load_mean_empty(pcr.MEAN_EMPTY)
    counter = pbs.LearnedCounter(COUNTER)
    touch, counts = [], []
    for i in range(0, len(paths), 512):
        pics = pcr.load_paths(paths[i:i + 512])
        touch += [bool(t) for t in ps.contact(pics, empty).tolist()]
        rc, bc = counter.counts(pics.numpy())
        counts += list(zip(rc, bc))
    return touch, counts


def cmd_auto(args):
    folder = resolve(args.run)
    target = folder / "auto-read.json"
    if target.exists():
        raise SystemExit(f"{target} exists; refusing to overwrite")
    model, cs = args.model, cases()
    layouts = json.loads((LAYOUT_RUN / "layouts.json").read_text())["per_case"]
    reads, sums = {}, {}
    for lay in ("unmoved", "moved"):
        for k in COUNTS:
            p = BASE[model] / f"{lay}-c{k}" / "summary.json"
            s = json.loads(p.read_text())
            d25 = s.get("d25") or {}
            if d25.get("layout") != lay or d25.get("model") != model or (model == "ours" and d25.get("removal") != "off"):
                raise SystemExit(f"{p}: d25 block {({kk: d25.get(kk) for kk in ('model', 'layout', 'removal')})}")
            if s.get("cases") != sum(kk == k for kk, _ in cs):
                raise SystemExit(f"{p}: {s.get('cases')} cases")
            sums[(lay, k)] = s
        paths = [picture_path(model, lay, k, s) for k, s in cs]
        missing = [str(p) for p in paths if not p.is_file()]
        if missing:
            raise SystemExit(f"{len(missing)} pictures missing, first {missing[:2]}")
        reads[lay] = pixel_and_counts(paths)

    def share(v):
        return round(sum(v) / len(v), 4)
    out = {"design": DESIGN, "model": model, "cases": len(cs),
           "reads": "contact: paper1_sample.contact (pixel rule, some red pixel within 1 pixel of some blue pixel); counts: the learned "
                    "counter (P1-ai) as paper1_d9_pick.py reads them; contact share = pixel contact / 626",
           "steps": STEPS if model == "ours" else JOINT_STEPS}
    tu, tm = reads["unmoved"][0], reads["moved"][0]
    su, sm = share(tu), share(tm)
    out["contact"] = {"unmoved": sum(tu), "moved": sum(tm), "unmoved_share": su, "moved_share": sm,
                      "ratio_moved_over_unmoved": None if su == 0 else round(sm / su, 4),
                      "registered_lines": {"learned_at_or_above": LEARNED_MIN, "follows_the_layout_below": FOLLOWS_BELOW},
                      "prediction_deciding_nothing": PREDICTION}
    per = {}
    for k in COUNTS:
        idx = [i for i, (kk, _) in enumerate(cs) if kk == k]
        a, b = [tu[i] for i in idx], [tm[i] for i in idx]
        per[str(k)] = {"cases": len(idx), "unmoved": sum(a), "moved": sum(b),
                       "ratio": None if sum(a) == 0 else round(sum(b) / sum(a), 4),
                       "both": sum(x and y for x, y in zip(a, b)), "only_unmoved": sum(x and not y for x, y in zip(a, b)),
                       "only_moved": sum(y and not x for x, y in zip(a, b)), "neither": sum(not x and not y for x, y in zip(a, b))}
    out["per_count_deciding_nothing"] = per
    out["paired_deciding_nothing"] = {"both": sum(x and y for x, y in zip(tu, tm)), "only_unmoved": sum(x and not y for x, y in zip(tu, tm)),
                                      "only_moved": sum(y and not x for x, y in zip(tu, tm)),
                                      "neither": sum(not x and not y for x, y in zip(tu, tm))}
    right = {lay: [tuple(c) == (k, k) for c, (k, _) in zip(reads[lay][1], cs)] for lay in reads}
    out["counts_right_learned_deciding_nothing"] = {lay: sum(v) for lay, v in right.items()}
    clean = [i for i, (k, s) in enumerate(cs) if layouts[f"count-{k}/{s:06d}"]["other_pairs_in_touching_range_moved"] == 0]
    out["moved_layouts_with_no_other_pair_in_touching_range_deciding_nothing"] = {
        "cases": len(clean), "unmoved_contact": sum(tu[i] for i in clean), "moved_contact": sum(tm[i] for i in clean),
        "ratio": None if not sum(tu[i] for i in clean) else round(sum(tm[i] for i in clean) / sum(tu[i] for i in clean), 4),
        "touching_range": TOUCH_RANGE}
    out["network_calls_per_picture_deciding_nothing"] = {
        lay: round(sum(sums[(lay, k)]["cases"] * sums[(lay, k)]["network_calls_per_picture"] for k in COUNTS) / len(cs), 3)
        for lay in ("unmoved", "moved")}
    if model == "ours":
        same, n, kept_cases = 0, 0, 0
        for k in COUNTS:
            log = json.loads((Path(str(D15_TRY0).format(k=k)) / "removal-log.json").read_text())["entries"]
            kept = {e["seed"] for e in log if e["kind"] == "remove"}
            for kk, s in cs:
                if kk != k:
                    continue
                if s in kept:
                    kept_cases += 1
                    continue
                n += 1
                same += picture_path("ours", "unmoved", k, s).read_bytes() == \
                    (Path(str(D15_TRY0).format(k=k)) / f"count-{k}" / f"{s:06d}.png").read_bytes()
        out["removal_switch_check_deciding_nothing"] = {
            "rule": "unmoved with removal off against D15's try 0 (removal on) on every case where D15's try 0 kept no step-18 removal",
            "cases_without_a_kept_removal": n, "byte_identical": same, "cases_with_a_kept_removal_in_d15_try0": kept_cases}
    out["per_case"] = [{"count": k, "seed": s, "unmoved_contact": tu[i], "moved_contact": tm[i],
                        "unmoved_learned": list(map(int, reads["unmoved"][1][i])), "moved_learned": list(map(int, reads["moved"][1][i]))}
                       for i, (k, s) in enumerate(cs)]
    write_new(target, out)
    print(json.dumps({kk: v for kk, v in out.items() if kk not in ("per_case", "steps")}), flush=True)


def cmd_side(args):
    folder = resolve(args.run)
    reads = {m: json.loads((BASE[m] / "auto-read" / "auto-read.json").read_text()) for m in BASE}
    out = {"design": DESIGN, "read": "contact share moved over unmoved, pixel rule, 626 cases, one try each",
           "registered_lines": {"learned_at_or_above": LEARNED_MIN, "follows_the_layout_below": FOLLOWS_BELOW},
           "table": {m: {"unmoved_contact": r["contact"]["unmoved"], "moved_contact": r["contact"]["moved"],
                         "unmoved_share": r["contact"]["unmoved_share"], "moved_share": r["contact"]["moved_share"],
                         "ratio": r["contact"]["ratio_moved_over_unmoved"],
                         "ratio_per_count": {k: v["ratio"] for k, v in r["per_count_deciding_nothing"].items()},
                         "counts_right_learned": r["counts_right_learned_deciding_nothing"],
                         "ratio_no_other_pair_in_range": r["moved_layouts_with_no_other_pair_in_touching_range_deciding_nothing"]["ratio"]}
                     for m, r in reads.items()},
           "sources": {m: str(BASE[m] / "auto-read" / "auto-read.json") for m in BASE}}
    write_new(folder / "side-by-side.json", out)
    print(json.dumps(out["table"], indent=1), flush=True)


# ---------------------------------------------------------------------------------------------------------------------------------------
# the blind sheet: items, build, lists, recheck (D15's, with this design's draw, seeds, rows and leak words)


def drawn_cases():
    rng = random.Random(CASE_DRAW_SEED)
    drawn = rng.sample(cases(), BLIND_CASES)
    return {MOVED_ROW: sorted(drawn[:BLIND_PER_LAYOUT]), UNMOVED_ROW: sorted(drawn[BLIND_PER_LAYOUT:])}


def cmd_items(args):
    import paper1_cy_blind as cy
    folder = resolve(args.run)
    if (folder / "items.json").exists():
        raise SystemExit(f"{folder / 'items.json'} exists; refusing to overwrite")
    auto = json.loads((OURS / "auto-read" / "auto-read.json").read_text())
    if auto.get("model") != "ours" or auto.get("cases") != 626:
        raise SystemExit("the automatic read on our side is not in place")
    draw = drawn_cases()
    items = []
    for row, cl in draw.items():
        for k, s in cl:
            path = picture_path("ours", ROW_LAYOUT[row], k, s)
            items.append({"row": row, "sets": [row], "seed": s, "count": k, "side": "touching", "path": str(path),
                          "layout": ROW_LAYOUT[row]})
    ctl = cy.controls()
    dd = cy.ROOT / "paper1-p1dd-blind-626" / "items.json"
    if sorted(c["path"] for c in ctl) != sorted(it["path"] for it in json.loads(dd.read_text())["items"] if it["row"] == cy.CTL):
        raise SystemExit("the 60 controls differ from P1-dd's")
    items += ctl
    missing = [it["path"] for it in items if not Path(it["path"]).is_file()]
    summary = {"items": len(items), **{r: sum(it["row"] == r for it in items) for r in ROWS}, cy.CTL: len(ctl),
               "draw": f"random.Random({CASE_DRAW_SEED}).sample(the 626 in count-then-seed order, {BLIND_CASES}); the first "
                       f"{BLIND_PER_LAYOUT} drawn show the moved picture, the rest the unmoved picture; no case twice",
               "per_count": {r: {k: sum(kk == k for kk, _ in v) for k in COUNTS} for r, v in draw.items()},
               "missing_files": len(missing), "control": {"source": str(cy.F08_TRUTH), "same_as_p1dd": True,
                                                          "touching": sum(c["truth_touching"] for c in ctl)},
               "sources": {"moved": str(OURS / "moved-c<k>"), "unmoved": str(OURS / "unmoved-c<k>")}}
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "items.json").write_text(json.dumps({"set": "evaluation", "summary": summary, "items": items}, indent=1) + "\n")
    print(json.dumps(summary), flush=True)
    if missing:
        raise SystemExit(f"missing, first: {missing[:1]}")


def earlier_seeds(folder):
    """Every seed an earlier sheet recorded: key.json shuffle seeds and the numbers in lists.json 'seeds'."""
    used = {}
    for kp in ROOT.glob("*/key.json"):
        if kp.parent == folder:
            continue
        try:
            v = json.loads(kp.read_text()).get("shuffle_seed")
            if isinstance(v, int):
                used.setdefault(v, []).append(str(kp))
        except (ValueError, AttributeError):
            continue
    for lp in ROOT.glob("*/lists.json"):
        if lp.parent == folder:
            continue
        try:
            for v in (json.loads(lp.read_text()).get("seeds") or {}).values():
                for n in re.findall(r"\d+", str(v)):
                    used.setdefault(int(n), []).append(str(lp))
        except (ValueError, AttributeError):
            continue
    return used


def cmd_build(args):
    import paper1_cy_blind as cy
    import paper1_da_blind as da
    import paper1_sheets as sh
    from PIL import Image
    folder = resolve(args.run)
    sheet, key_path = folder / sh.SHEET_DIR, folder / "key.json"
    if key_path.exists() or (sheet.exists() and any(sheet.iterdir())):
        raise SystemExit(f"{folder} already holds a sheet; never overwrite")
    used = earlier_seeds(folder)
    clash_seeds = {s: used[s] for s in OWN_SEEDS if s in used}
    if clash_seeds:
        raise SystemExit(f"seeds {sorted(clash_seeds)} were used by an earlier sheet: {clash_seeds}")
    items = json.loads((folder / "items.json").read_text())["items"]
    names = [f"{n}.png" for n in sh.neutral_names(len(items), SHUFFLE_SEED)]
    clash = sorted(set(names) & cy.earlier_names(folder))
    if clash:
        raise SystemExit(f"{len(clash)} names repeat an earlier sheet's, first {clash[:3]}")
    order = list(range(len(items)))
    random.Random(SHUFFLE_SEED + 1).shuffle(order)
    sheet.mkdir(parents=True, exist_ok=True)
    key = []
    for name, i in zip(names, order):
        item = items[i]
        pixels = np.asarray(Image.open(item["path"]).convert("RGB"))
        if pixels.shape != (64, 64, 3):
            raise SystemExit(f"{item['path']}: shape {pixels.shape}, expected 64 x 64")
        Image.fromarray(pixels.repeat(da.SCALE, 0).repeat(da.SCALE, 1), "RGB").save(sheet / name)
        key.append({"picture": name, **item})
    key_path.write_text(json.dumps({"rule": "D25: P1-da's brief (P1-cy contact rule and P1-cx count rules); 75 moved and 75 unmoved "
                                            "one-try pictures of 150 distinct cases, and P1-dd's 60 controls", "scale": da.SCALE,
                                    "shuffle_seed": SHUFFLE_SEED, "key": key}, indent=1) + "\n")
    print(json.dumps({"pictures": len(key), "sheet": str(sheet), "key": str(key_path), "size": 64 * da.SCALE,
                      "names_checked_against_earlier_sheets": True, "seeds_1470_to_1474_unused_before": True}), flush=True)


def leak_patterns(key):
    import paper1_sheets as sh
    pats = sh.leak_patterns(key)
    for s in SOURCE_NAMES + ROWS:
        pats[f"source {s}"] = re.compile(rf"(?<![A-Za-z0-9]){re.escape(s)}(?![A-Za-z0-9])", re.I)
    return pats


def cmd_lists(args):
    import paper1_cy_blind as cy
    import paper1_da_blind as da
    import paper1_sheets as sh
    folder = resolve(args.run)
    sheet, calls = folder / sh.SHEET_DIR, folder / "calls"
    if calls.exists() and any(calls.iterdir()):
        raise SystemExit(f"{calls} is not empty; never overwrite")
    calls.mkdir(exist_ok=True)
    key = json.loads((folder / "key.json").read_text())["key"]
    rng = random.Random(LIST_SEED)
    ctl = sorted(e["picture"] for e in key if e["row"] == cy.CTL)
    main = sorted(e["picture"] for e in key if e["row"] != cy.CTL)
    rng.shuffle(ctl)
    rng.shuffle(main)
    lists = [[] for _ in range(N_LISTS)]
    for j, name in enumerate(ctl + main):
        lists[j % N_LISTS].append(name)
    written = {}
    for n, names in enumerate(lists, 1):
        (calls / f"list-{n:02d}.txt").write_text("\n".join(sorted(names)) + "\n")
        written[f"list-{n:02d}"] = sorted(names)
    orng = random.Random(OVERLAP_SEED)
    om = sorted(orng.sample(sorted(main), math.ceil(len(main) * da.OVERLAP_PERCENT / 100)))
    oc = sorted(orng.sample(sorted(ctl), math.ceil(len(ctl) * da.OVERLAP_PERCENT / 100)))
    hm, hc = -(-len(om) // 2), -(-len(oc) // 2)
    for tag, part in (("o1", om[:hm] + oc[:hc]), ("o2", om[hm:] + oc[hc:])):
        (calls / f"list-{tag}.txt").write_text("\n".join(sorted(part)) + "\n")
        written[f"list-{tag}"] = sorted(part)
    (calls / "reviewer-brief.md").write_text(da.BRIEF.format(folder=folder, root=ROOT))
    sets = {}
    for e in key:
        sets.setdefault(e["row"], []).append({"picture": e["picture"], "seed": e["seed"], "count": e["count"],
                                              **({"truth_touching": e["truth_touching"]} if e["row"] == cy.CTL else {})})
    for v in sets.values():
        v.sort(key=lambda r: (r["count"], r["seed"]))
    (folder / "sets.json").write_text(json.dumps(sets, indent=1) + "\n")
    pats = leak_patterns(key)
    sheet_hits, calls_hits = cy.leak_hits(folder, sh.SHEET_DIR, pats), cy.leak_hits(folder, "calls", pats)
    on_sheet = sorted(p.name for p in sheet.iterdir())
    listed = sorted(x for n, v in written.items() if not n.startswith("list-o") for x in v)
    row_of = {e["picture"]: e["row"] for e in key}
    csv_in_calls = sorted(p.name for p in calls.rglob("*.csv"))
    out = {"lists": {n: {"pictures": len(v), "controls": sum(row_of[x] == cy.CTL for x in v),
                         **{r: sum(row_of[x] == r for x in v) for r in ROWS}} for n, v in written.items()},
           "assignment": written, "pictures_on_sheet": len(on_sheet), "pictures_listed": len(listed),
           "every_picture_once": listed == on_sheet, "sheet_holds_only_png": all(n.endswith(".png") for n in on_sheet),
           "overlap": len(om) + len(oc), "overlap_controls": len(oc), "rows": {k: len(v) for k, v in sets.items()},
           "seeds": {"shuffle": SHUFFLE_SEED, "name_assignment": SHUFFLE_SEED + 1, "overlap": OVERLAP_SEED, "case_draw": CASE_DRAW_SEED,
                     "control": f"{cy.CONTROL_SEED} (P1-cy's draw, reused)", "list": LIST_SEED},
           "leak_patterns": len(pats), "sheet_leak_hit_count": len(sheet_hits), "calls_leak_hit_count": len(calls_hits),
           "sheet_leak_hits": sheet_hits[:20], "calls_leak_hits": calls_hits[:20], "csv_in_calls": csv_in_calls}
    (folder / "lists.json").write_text(json.dumps(out, indent=1) + "\n")
    (folder / "check.json").write_text(json.dumps({k: out[k] for k in ("leak_patterns", "sheet_leak_hit_count", "calls_leak_hit_count",
                                                                       "sheet_leak_hits", "calls_leak_hits", "csv_in_calls")},
                                                  indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "assignment"}), flush=True)
    bad = sheet_hits or calls_hits or csv_in_calls or not out["every_picture_once"] or not out["sheet_holds_only_png"]
    raise SystemExit(1 if bad else 0)


def cmd_recheck(args):
    import paper1_cy_blind as cy
    import paper1_da_blind as da
    import paper1_sheets as sh
    folder = resolve(args.run)
    out_path = folder / "check-recheck.json"
    if out_path.exists():
        raise SystemExit(f"{out_path} exists; refusing to overwrite")
    key = json.loads((folder / "key.json").read_text())["key"]
    assignment = json.loads((folder / "lists.json").read_text())["assignment"]
    pats = leak_patterns(key)
    sheet_hits, calls_hits = cy.leak_hits(folder, sh.SHEET_DIR, pats), cy.leak_hits(folder, "calls", pats)
    on_sheet = sorted(p.name for p in (folder / sh.SHEET_DIR).iterdir())
    listed = sorted(x for n, v in assignment.items() if not n.startswith("list-o") for x in v)
    on_disk = {n: sorted((folder / "calls" / f"{n}.txt").read_text().split()) for n in assignment}
    csv_in_calls = sorted(p.name for p in (folder / "calls").rglob("*.csv"))
    out = {"leak_patterns": len(pats), "source_names": list(SOURCE_NAMES), "sheet_leak_hit_count": len(sheet_hits),
           "calls_leak_hit_count": len(calls_hits), "sheet_leak_hits": sheet_hits[:20], "calls_leak_hits": calls_hits[:20],
           "csv_in_calls": csv_in_calls, "pictures_on_sheet": len(on_sheet), "every_picture_once": listed == on_sheet,
           "list_files_match_lists_json": all(on_disk[n] == sorted(v) for n, v in assignment.items()),
           "brief_is_p1da_brief": (folder / "calls" / "reviewer-brief.md").read_text() == da.BRIEF.format(folder=folder, root=ROOT)}
    out_path.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "source_names"}), flush=True)
    bad = (sheet_hits or calls_hits or csv_in_calls or not out["every_picture_once"] or not out["list_files_match_lists_json"]
           or not out["brief_is_p1da_brief"])
    raise SystemExit(1 if bad else 0)


# ---------------------------------------------------------------------------------------------------------------------------------------
# read (the blind 150, after every reviewer has written its calls)


def cmd_read(args):
    import csv
    import exp_f_blind as eb
    import paper1_cx_blind as cx
    import paper1_cy_blind as cy
    import paper1_da_blind as da
    import paper1_sheets as sh
    folder = resolve(args.run)
    out_path = folder / "blind-read.json"
    if out_path.exists():
        raise SystemExit(f"{out_path} exists; refusing to overwrite")
    fields = da.NUMBERS + da.YESNO
    key = json.loads((folder / "key.json").read_text())["key"]
    assignment = json.loads((folder / "lists.json").read_text())["assignment"]
    by_list, problems = {}, []
    for name, pictures in assignment.items():
        path = folder / "calls" / f"calls-{name}.csv"
        if not path.is_file():
            problems.append(f"{path.name} missing")
            continue
        with open(path, newline="") as f:
            rows = [{"picture": (r.get("picture") or "").strip(), **{k: sh.normalise(r.get(k)) for k in fields}}
                    for r in csv.DictReader(f)]
        got = [r["picture"] for r in rows]
        if sorted(got) != sorted(pictures) or len(set(got)) != len(got):
            problems.append(f"{path.name}: pictures differ from {name}.txt")
        bad = [r["picture"] for r in rows if not (all(r[k] in ("yes", "no") for k in da.YESNO)
                                                   and all(re.fullmatch(r"\d+", r[k] or "") for k in da.NUMBERS))]
        if bad:
            problems.append(f"{path.name}: {len(bad)} malformed calls, first {bad[:3]}")
        by_list[name] = {r["picture"]: r for r in rows if r["picture"] in set(pictures)}
    if problems:
        raise SystemExit("cannot read: " + "; ".join(problems))
    calls = {p: c for n, v in by_list.items() if not n.startswith("list-o") for p, c in v.items()}
    second = {p: c for n, v in by_list.items() if n.startswith("list-o") for p, c in v.items()}
    missing = [e["picture"] for e in key if e["picture"] not in calls]
    if missing:
        raise SystemExit(f"{len(missing)} pictures without a call, first {missing[:3]}")
    import paper1_sample as ps
    import paper1_count_read as pcr
    empty = ps.load_mean_empty(pcr.MEAN_EMPTY)
    yes = lambda c, f: c[f] == "yes"  # noqa: E731
    out = {"sheet": str(folder), "design": DESIGN,
           "call_rule": "list reviewer's call; contact = touching yes; counts right = (red_count, blue_count) == (k, k); overlap calls "
                        "for agreement and their lists' control accuracy only",
           "rows": {}}
    for row in ROWS:
        es = sorted((e for e in key if e["row"] == row), key=lambda e: (e["count"], e["seed"]))
        c = [calls[e["picture"]] for e in es]
        blind = np.array([yes(x, "touching") for x in c], bool)
        pix = ps.contact(pcr.load_paths([e["path"] for e in es]), empty).numpy().astype(bool)
        kinds = [cx.kind(x, e["count"], eb.to_int) for x, e in zip(c, es)]
        out["rows"][row] = {"layout": ROW_LAYOUT[row], "pictures": len(es), "blind_contact": int(blind.sum()),
                            "blind_contact_share": round(float(blind.mean()), 4), "pixel_contact": int(pix.sum()),
                            "pixel_contact_share": round(float(pix.mean()), 4),
                            "pixel_yes_blind_yes": int((pix & blind).sum()), "pixel_yes_blind_no": int((pix & ~blind).sum()),
                            "pixel_no_blind_yes": int((~pix & blind).sum()), "pixel_no_blind_no": int((~pix & ~blind).sum()),
                            "blind_contact_by_count": [int(sum(b for b, e in zip(blind, es) if e["count"] == k)) for k in COUNTS],
                            "pictures_by_count": [sum(e["count"] == k for e in es) for k in COUNTS],
                            "blended": sum(yes(x, "blended") for x in c), "counts_right": kinds.count("right"),
                            "too_many": kinds.count("too many"), "too_few": kinds.count("too few"),
                            "wrong_split": kinds.count("wrong split")}
    m, u = out["rows"][MOVED_ROW], out["rows"][UNMOVED_ROW]
    out["ratios"] = {"blind_moved_over_unmoved": None if not u["blind_contact"] else round(m["blind_contact_share"] / u["blind_contact_share"], 4),
                     "pixel_on_the_same_150_moved_over_unmoved": None if not u["pixel_contact"]
                     else round(m["pixel_contact_share"] / u["pixel_contact_share"], 4),
                     "note": "75 distinct cases per layout (different cases), so the 150 ratios carry case-to-case spread the paired "
                             "626 reads do not"}
    autos = {}
    for model in BASE:
        p = BASE[model] / "auto-read" / "auto-read.json"
        if p.is_file():
            a = json.loads(p.read_text())
            autos[model] = {"ratio": a["contact"]["ratio_moved_over_unmoved"], "unmoved_share": a["contact"]["unmoved_share"],
                            "moved_share": a["contact"]["moved_share"], "source": str(p)}
    out["automatic_626"] = autos
    out["registered_lines"] = {"learned_at_or_above": LEARNED_MIN, "follows_the_layout_below": FOLLOWS_BELOW,
                               "read_on": "the automatic 626 ratio; the 150 check the automatic read"}
    ctl = [e for e in key if e["row"] == cy.CTL]
    right = lambda e, c: yes(c, "touching") == e["truth_touching"]  # noqa: E731
    hits = sum(right(e, calls[e["picture"]]) for e in ctl)
    ctl_by_pic = {e["picture"]: e for e in ctl}
    per_list = {}
    for name, pictures in assignment.items():
        here = [ctl_by_pic[p] for p in pictures if p in ctl_by_pic]
        h = sum(right(e, by_list[name][e["picture"]]) for e in here)
        acc = h / len(here) if here else None
        per_list[name] = {"controls": len(here), "right": h, "accuracy": None if acc is None else round(acc, 4),
                          "flagged_below_0_85": acc is not None and acc < da.CONTROL_FLAG}
    out["control"] = {"pictures": len(ctl), "right": hits, "accuracy": round(hits / len(ctl), 4), "interval_exact": cy.interval(hits, len(ctl)),
                      "touching_truth": {"n": sum(e["truth_touching"] for e in ctl),
                                         "called_touching": sum(right(e, calls[e["picture"]]) for e in ctl if e["truth_touching"])},
                      "apart_truth": {"n": sum(not e["truth_touching"] for e in ctl),
                                      "called_apart": sum(right(e, calls[e["picture"]]) for e in ctl if not e["truth_touching"])},
                      "per_list": per_list, "flagged_lists": [n for n, v in per_list.items() if v["flagged_below_0_85"]]}
    both = sorted(p for p in second if p in calls)
    row_of = {e["picture"]: e["row"] for e in key}
    out["overlap_agreement"] = {"pictures": len(both), "same_touching": sum(calls[p]["touching"] == second[p]["touching"] for p in both),
                                "per_row": {r: {"pictures": sum(row_of[p] == r for p in both),
                                                "same_touching": sum(row_of[p] == r and calls[p]["touching"] == second[p]["touching"]
                                                                     for p in both)} for r in ROWS + (cy.CTL,)}}
    out["prediction_deciding_nothing"] = PREDICTION
    write_new(out_path, out)
    print(json.dumps({k: out[k] for k in ("rows", "ratios", "automatic_626", "overlap_agreement")}, indent=1), flush=True)
    print(json.dumps({k: out["control"][k] for k in ("right", "accuracy", "interval_exact", "flagged_lists")}), flush=True)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "sample":
        return cmd_sample(argv[1:])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)
    p = sub.add_parser("identity")
    p.add_argument("--run", required=True)
    p.add_argument("--model", required=True, choices=tuple(BASE))
    p.add_argument("--count", type=int, required=True, choices=COUNTS)
    p = sub.add_parser("auto")
    p.add_argument("--run", required=True)
    p.add_argument("--model", required=True, choices=tuple(BASE))
    for stage in ("layouts", "side", "items", "build", "lists", "recheck", "read"):
        sub.add_parser(stage).add_argument("--run", required=True)
    args = ap.parse_args(argv)
    {"layouts": cmd_layouts, "identity": cmd_identity, "auto": cmd_auto, "side": cmd_side, "items": cmd_items, "build": cmd_build,
     "lists": cmd_lists, "recheck": cmd_recheck, "read": cmd_read}[args.stage](args)


if __name__ == "__main__":
    main()
