#!/usr/bin/env python3
"""Paper 1, D15: layouts made by a rule in place of training scenes (artifacts/notes/paper-1-investigation/review-experiment-designs.md,
section 'D15: layouts made by a rule in place of training scenes', design commit 60d34085). Nothing here changes the design; this file
is the rule, with its constants fixed below before any D15 picture exists.

The rule (the design's words, made exact). For count k and a try seed t (case seed + 1,000,000 j for try j), numpy
default_rng(t) draws, in this order:
  1. the touching pair: a red centre uniform inside REGION; an angle uniform on [0, 2 pi) and a factor uniform on
     [FACTOR_LOW, FACTOR_HIGH]; the blue centre at distance (R_RED + R_BLUE) x factor from the red one along that angle. If the blue
     centre falls outside REGION the whole layout is drawn again from step 1 (same generator, continuing).
  2. k - 1 more red centres, then k - 1 more blue centres, each uniform inside REGION, redrawn until it is at least MIN_SPACING from
     every centre already placed (any colour); after POINT_TRIES failures the whole layout is drawn again from step 1.
Every touching case gets one touching pair (the 626 evaluation cases are all touching cases). The maps are then drawn as
paper1_centre_maps.py draws the training maps that paper1_interaction.centre_maps reads: each colour's map is the maximum over its
centres of exp(-((row - r)^2 + (col - c)^2) / (2 BLOB^2)), BLOB = 1.5 pixels, on the 64 x 64 grid of integer rows and columns, stored
as float16 and read back as float32 (as layouts_for returns the saved maps).

Where the constants come from (measured by `constants`, which re-derives them and exits 1 if any differs from the literal here). The
single-colour training renders the experts train on, loop-6/m10/data/{r,b}-full.zip (sets r1 to r3 and b1 to b3, 5,000 renders each),
through their per-object visible masks at 64 pixels (loop-6/m7/s2/lone-masks/<set>/masks/<set>_<index>.npz, a pixel belongs to an
object when at least half covered, as paper1_centre_maps.py; mask check passed in paper1-exp-a04-alignment/mask-check.json). Each
object's centre is the mean row and column of its visible pixels (paper1_centre_maps.py's rule); its radius is sqrt(visible pixels /
pi).
  REGION       the convex hull of all 60,000 object centres of both colours (no object is fully hidden), as (row, column) vertices.
  MIN_SPACING  the smallest distance between two centres of the same picture (every picture holds one colour), over all 30,000.
  R_RED        the median radius of the 30,000 red objects (r1 to r3); R_BLUE the same for the 30,000 blue objects (b1 to b3).
  FACTOR       1.0 to 1.15, the design's.
No joint scene is read by the rule.

  python paper1_d15_rule.py constants --run paper1-d15-layouts      re-derive the constants; writes constants.json; exits 1 on a difference
  python paper1_d15_rule.py sheet --run paper1-d15-layouts          the 30 rule layouts beside 30 training layouts (before any sampling):
      the first 10 evaluation touching cases of each count, try 0's seeds; left the rule's layout, right the training layout
      paper1_d11_layout.layouts_for gives the same seed (D13's try 0); grey outline: REGION. Also a check over all 626 x 4 try seeds:
      every centre inside REGION, every non-touching pair at least MIN_SPACING, the touching distance inside its range; and, deciding
      nothing, the nearest red-to-blue peak distance in the rule's maps against the training maps' on the same seeds.
"""
import argparse
import hashlib
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

PAPER1_ROOT = Path("/datasets/mmolefe/poe_repair_min/paper1")
LONE_MASKS = Path("/datasets/mmolefe/poe_repair_min/loop-6/m7/s2/lone-masks")
SETS = {"red": ("r1", "r2", "r3"), "blue": ("b1", "b2", "b3")}
PER_SET = 5000
COVER = 0.5                     # paper1_centre_maps.COVER
BLOB = 1.5                      # paper1_centre_maps.BLOB
SIZE = 64
# ---- the rule's constants, fixed before any D15 picture (re-derived by `constants`) ------------------------------------------------
REGION = ((13.388889, 25.027778), (23.790909, 3.6), (28.028571, 4.057143), (47.949367, 21.544304), (52.661765, 26.308824),
          (54.582278, 28.924051), (53.84, 30.28), (53.012195, 31.695122), (52.012346, 33.037037), (48.414634, 37.658537),
          (43.709091, 43.6), (33.473684, 56.22807), (31.205128, 59.0), (31.04878, 59.04878), (29.272727, 59.5),
          (27.613636, 59.568182), (25.989362, 58.904255), (18.5, 46.611111), (14.483871, 38.33871), (13.642857, 35.321429),
          (13.5625, 34.625))      # (row, column), convex, in hull order
MIN_SPACING = 3.715671           # pixels: r3_002709's two red centres
R_RED = 4.296740                 # pixels: median sqrt(visible area / pi) over the red objects
R_BLUE = 4.370194                # pixels: the same over the blue objects
FACTOR_LOW, FACTOR_HIGH = 1.0, 1.15
POINT_TRIES = 1000               # draws per extra centre before the layout is drawn again
LAYOUT_TRIES = 1000              # whole-layout draws before the rule gives up (it never has to: see `sheet`'s check)
TOLERANCE = 1e-5                 # `constants`: largest difference allowed between a re-derived constant and its literal
# ------------------------------------------------------------------------------------------------------------------------------------
_V = np.array(REGION, dtype=np.float64)
_LO, _HI = _V.min(0), _V.max(0)


def _orientation():
    a = _V
    b = np.roll(_V, -1, 0)
    return np.sign(np.sum(a[:, 0] * b[:, 1] - b[:, 0] * a[:, 1]))


_SIGN = _orientation()


def inside(p):
    """True when the point p = (row, column) lies inside REGION or on its edge."""
    a, b = _V, np.roll(_V, -1, 0)
    cross = (b[:, 0] - a[:, 0]) * (p[1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (p[0] - a[:, 0])
    return bool(np.all(cross * _SIGN >= -1e-12))


def _uniform_in_region(rng):
    while True:
        p = rng.uniform(_LO, _HI)
        if inside(p):
            return p


def centres(k, seed):
    """The rule's centres for count k and try seed `seed`: {'red': [(row, col)] * k, 'blue': [...] * k, 'touching_distance',
    'factor', 'layout_draws'}; red[0] and blue[0] are the touching pair."""
    rng = np.random.default_rng(int(seed))
    for draw in range(1, LAYOUT_TRIES + 1):
        red0 = _uniform_in_region(rng)
        theta = rng.uniform(0.0, 2 * math.pi)
        factor = rng.uniform(FACTOR_LOW, FACTOR_HIGH)
        dist = (R_RED + R_BLUE) * factor
        blue0 = red0 + dist * np.array([math.sin(theta), math.cos(theta)])
        if not inside(blue0):
            continue
        placed = [red0, blue0]
        reds, blues, ok = [red0], [blue0], True
        for colour in ["red"] * (k - 1) + ["blue"] * (k - 1):
            for _ in range(POINT_TRIES):
                p = _uniform_in_region(rng)
                if all(np.hypot(*(p - q)) >= MIN_SPACING for q in placed):
                    break
            else:
                ok = False
                break
            placed.append(p)
            (reds if colour == "red" else blues).append(p)
        if ok:
            return {"red": [tuple(float(v) for v in p) for p in reds], "blue": [tuple(float(v) for v in p) for p in blues],
                    "touching_distance": float(dist), "factor": float(factor), "layout_draws": draw}
    raise SystemExit(f"D15 rule: no layout for count {k} seed {seed} in {LAYOUT_TRIES} draws")


def draw_maps(c):
    """(2, 64, 64) float32 maps from centres, drawn as paper1_centre_maps.py draws training maps, through float16."""
    yy, xx = np.mgrid[0:SIZE, 0:SIZE]
    m = np.zeros((2, SIZE, SIZE), np.float32)
    for ch, colour in enumerate(("red", "blue")):
        for cy, cx in c[colour]:
            m[ch] = np.maximum(m[ch], np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * BLOB ** 2)))
    return torch.from_numpy(m).half().float()


def rule_layouts(k, seeds):
    """paper1_d11_layout.layouts_for's signature: ((n, 2, 64, 64) maps, names), the names 'rule-count-<k>/<seed>'."""
    cs = [centres(k, s) for s in seeds]
    return torch.stack([draw_maps(c) for c in cs]), [f"rule-count-{k}/{int(s):07d}" for s in seeds]


def rule_record(k, seeds):
    """Per seed, the centres as recorded in a try's summary (rounded to 1e-4 pixel), for the copying read's recomputation check."""
    out = {}
    for s in seeds:
        c = centres(k, s)
        out[f"count-{k}/{int(s):06d}"] = {"red": [[round(v, 4) for v in p] for p in c["red"]],
                                          "blue": [[round(v, 4) for v in p] for p in c["blue"]],
                                          "touching_distance": round(c["touching_distance"], 4)}
    return out


def constants_record():
    return {"REGION": [list(p) for p in REGION], "MIN_SPACING": MIN_SPACING, "R_RED": R_RED, "R_BLUE": R_BLUE,
            "FACTOR": [FACTOR_LOW, FACTOR_HIGH], "BLOB": BLOB, "POINT_TRIES": POINT_TRIES, "LAYOUT_TRIES": LAYOUT_TRIES,
            "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


def run_folder(run):
    folder = PAPER1_ROOT / run
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def cmd_constants(args):
    from scipy.spatial import ConvexHull
    folder = run_folder(args.run)
    target = folder / "constants.json"
    if target.exists():
        raise SystemExit(f"{target} exists; refusing to overwrite")
    cent, rad, best, hidden, pictures = [], {"red": [], "blue": []}, (float("inf"), None), 0, 0
    for colour, sets in SETS.items():
        for s in sets:
            for i in range(PER_SET):
                m = np.load(LONE_MASKS / s / "masks" / f"{s}_{i:06d}.npz")["masks"].astype(np.float32) / 255.0 >= COVER
                pictures += 1
                cs = []
                for o in m:
                    if not o.any():
                        hidden += 1
                        continue
                    cs.append(np.argwhere(o).mean(0))
                    rad[colour].append(math.sqrt(o.sum() / math.pi))
                cent += cs
                for a, b in itertools.combinations(cs, 2):
                    d = float(np.hypot(*(a - b)))
                    if d < best[0]:
                        best = (d, f"{s}_{i:06d}")
    cent = np.array(cent)
    hull = ConvexHull(cent)
    region = [tuple(round(float(v), 6) for v in cent[j]) for j in hull.vertices]
    got = {"MIN_SPACING": best[0], "R_RED": float(np.median(rad["red"])), "R_BLUE": float(np.median(rad["blue"]))}
    diffs = {k: abs(v - globals()[k]) for k, v in got.items()}
    same_region = len(region) == len(REGION) and all(max(abs(a - b) for a, b in zip(p, q)) <= TOLERANCE for p, q in zip(region, REGION))
    out = {"pictures": pictures, "objects": len(cent), "hidden_objects": hidden, "re_derived": {**got, "REGION": region},
           "min_spacing_picture": best[1], "differences": diffs, "region_equal": same_region, "fixed": constants_record(),
           "radius_quartiles": {c: np.percentile(rad[c], [25, 50, 75]).round(4).tolist() for c in rad},
           "pass": same_region and all(d <= TOLERANCE for d in diffs.values())}
    target.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "fixed"}), flush=True)
    if not out["pass"]:
        raise SystemExit("D15 constants differ from their re-derivation")


def _peaks(m):
    """Local maxima of a (64, 64) map at least 0.5 (a training map's bumps peak near 1): (row, col) list."""
    t = torch.as_tensor(m)[None, None]
    mx = torch.nn.functional.max_pool2d(t, 3, 1, 1)[0, 0]
    return [tuple(map(int, p)) for p in ((torch.as_tensor(m) == mx) & (torch.as_tensor(m) >= 0.5)).nonzero().tolist()]


def _nearest_rb(maps):
    r, b = _peaks(maps[0]), _peaks(maps[1])
    if not r or not b:
        return None
    return min(math.hypot(p[0] - q[0], p[1] - q[1]) for p in r for q in b)


def cmd_sheet(args):
    from PIL import Image, ImageDraw
    import paper1_d11_layout as pdl
    import paper1_cx_blind as cx
    folder = run_folder(args.run)
    target = folder / "rule-beside-training.png"
    if target.exists():
        raise SystemExit(f"{target} exists; refusing to overwrite")
    cs = cx.cases()
    if len(cs) != 626:
        raise SystemExit(f"the split holds {len(cs)} evaluation touching cases, not 626")
    # the check over every try seed of the 626 x 4
    check = {"layouts": 0, "centres_outside_region": 0, "non_touching_pairs_below_spacing": 0, "touching_distance_out_of_range": 0,
             "layout_draws_max": 0, "min_non_touching_distance": float("inf"),
             "touching_distance_range_allowed": [(R_RED + R_BLUE) * FACTOR_LOW, (R_RED + R_BLUE) * FACTOR_HIGH]}
    nearest = {"rule": [], "training": []}
    for k in (1, 2, 3):
        ks = sorted(s for kk, s in cs if kk == k)
        for j in range(4):
            seeds = [s + 1_000_000 * j for s in ks]
            for s in seeds:
                c = centres(k, s)
                check["layouts"] += 1
                check["layout_draws_max"] = max(check["layout_draws_max"], c["layout_draws"])
                pts = [np.array(p) for p in c["red"] + c["blue"]]
                check["centres_outside_region"] += sum(not inside(p) for p in pts)
                lo, hi = check["touching_distance_range_allowed"]
                td = float(np.hypot(*(np.array(c["red"][0]) - np.array(c["blue"][0]))))
                check["touching_distance_out_of_range"] += not (lo - 1e-9 <= td <= hi + 1e-9)
                for a, b in itertools.combinations(range(len(pts)), 2):
                    if {a, b} == {0, k}:          # red[0] is pts[0], blue[0] is pts[k]
                        continue
                    d = float(np.hypot(*(pts[a] - pts[b])))
                    check["min_non_touching_distance"] = min(check["min_non_touching_distance"], d)
                    check["non_touching_pairs_below_spacing"] += d < MIN_SPACING
            if j == 0:
                rm, _ = rule_layouts(k, seeds)
                tm, _ = pdl.layouts_for(k, seeds)
                nearest["rule"] += [_nearest_rb(m.numpy()) for m in rm]
                nearest["training"] += [_nearest_rb(m.numpy()) for m in tm]
    check["pass"] = (check["centres_outside_region"] == 0 and check["non_touching_pairs_below_spacing"] == 0
                     and check["touching_distance_out_of_range"] == 0)
    peak = {n: {"layouts": len(v), "without_both_colours": sum(x is None for x in v),
                "median": round(float(np.median([x for x in v if x is not None])), 3),
                "quartiles": np.percentile([x for x in v if x is not None], [25, 75]).round(3).tolist()} for n, v in nearest.items()}
    # the sheet: 10 cases per count, try 0's seeds
    scale, gap, pair_gap, label = 4, 6, 28, 16
    cell = SIZE * scale
    panels = []
    for k in (1, 2, 3):
        ks = sorted(s for kk, s in cs if kk == k)[:10]
        rm, _ = rule_layouts(k, ks)
        tm, tn = pdl.layouts_for(k, ks)
        for s, r, t, n in zip(ks, rm, tm, tn):
            panels.append((k, s, r, t, n))

    def picture(m):
        a = np.zeros((SIZE, SIZE, 3), np.float32)
        a[..., 0], a[..., 2] = m[0].numpy(), m[1].numpy()
        img = Image.fromarray((a * 255).round().astype(np.uint8)).resize((cell, cell), Image.NEAREST)
        d = ImageDraw.Draw(img)
        d.polygon([((c + 0.5) * scale, (r + 0.5) * scale) for r, c in REGION], outline=(110, 110, 110))
        return img

    cols, rows = 5, 6
    W = cols * (2 * cell + gap) + (cols - 1) * pair_gap + 2 * pair_gap
    H = rows * (cell + label) + (rows - 1) * pair_gap + 2 * pair_gap + 24
    sheet = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(sheet)
    d.text((pair_gap, 6), "each pair: left = D15 rule layout (no joint scene), right = training layout D13 was given (layouts_for); "
                          "red map in red, blue map in blue; grey outline = the region of object centres in single-colour renders",
           fill=(0, 0, 0))
    for i, (k, s, r, t, n) in enumerate(panels):
        x = pair_gap + (i % cols) * (2 * cell + gap + pair_gap)
        y = 24 + pair_gap + (i // cols) * (cell + label + pair_gap)
        d.text((x, y), f"count {k}, case seed {s}", fill=(0, 0, 0))
        sheet.paste(picture(r), (x, y + label))
        sheet.paste(picture(t), (x + cell + gap, y + label))
    sheet.save(target)
    out = {"sheet": str(target), "pairs": len(panels), "left": "rule_layouts(k, try-0 seeds)", "right": "paper1_d11_layout.layouts_for"
           "(k, the same seeds): D13's try-0 layouts", "cases": [{"count": k, "seed": s, "training_scene": n} for k, s, _, _, n in panels],
           "check_all_626_x_4": check,
           "nearest_red_blue_peak_distance_try0_deciding_nothing": peak, "constants": constants_record()}
    (folder / "rule-beside-training.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({"sheet": str(target), "check": check, "nearest_red_blue_peak": peak}), flush=True)
    if not check["pass"]:
        raise SystemExit("D15 rule check failed")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)
    for stage in ("constants", "sheet"):
        sub.add_parser(stage).add_argument("--run", required=True)
    args = ap.parse_args(argv)
    {"constants": cmd_constants, "sheet": cmd_sheet}[args.stage](args)


if __name__ == "__main__":
    main()
