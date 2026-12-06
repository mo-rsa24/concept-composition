#!/usr/bin/env python3
"""Paper 1, D19: rule layouts with centres drawn from where objects sit in single-colour renders
(artifacts/notes/paper-1-investigation/review-experiment-designs.md, section 'D19: rule layouts with centres drawn from where objects
sit in single-colour renders', design commit eff75023). Nothing here changes the design; this file is the rule, with its histograms and
constants fixed below before any D19 picture exists.

The rule (the design's words, made exact). D15's rule (paper1_d15_rule.py, commit cf2871d5) with one change: where each centre is
drawn from. For count k and a try seed t (case seed + 1,000,000 j for try j), numpy default_rng(t) draws, in this order:
  1. the touching pair: a red centre from the red histogram (below); then the blue centre at D15's touching distance in a direction
     drawn uniformly: an angle uniform on [0, 2 pi) and a factor uniform on [FACTOR_LOW, FACTOR_HIGH] (D15's), the blue centre at
     distance (R_RED + R_BLUE) x factor from the red one along that angle. If the blue centre falls outside D15's REGION, the angle and
     the factor are drawn again (the blue centre redrawn, the red one kept); after POINT_TRIES failures the whole layout is drawn again
     from step 1 (same generator, continuing).
  2. k - 1 more red centres from the red histogram, then k - 1 more blue centres from the blue histogram, each redrawn until it is at
     least D15's MIN_SPACING from every centre already placed (any colour); after POINT_TRIES failures the whole layout is drawn again
     from step 1. A centre drawn from a histogram is not required to lie inside REGION (the design asks that only of the touching blue
     centre); `sheet` counts how many do not, deciding nothing.
A draw from a colour's histogram: one uniform u on [0, 1); the cell is the first whose cumulative probability (cells in row-major
order, row then column) exceeds u; then two uniforms on [-0.5, 0.5) add to the cell's row and column, so the centre is spread evenly
over its cell (a cell holds the centres that round to it). The maps are then drawn exactly as D15 draws them (paper1_d15_rule.draw_maps:
BLOB 1.5 pixels, maximum over a colour's centres, through float16).

The histograms. The single-colour training renders the experts train on, through their per-object visible masks at 64 pixels (D15's
source, unchanged: loop-6/m7/s2/lone-masks/<set>/masks/<set>_<index>.npz, sets r1 to r3 red and b1 to b3 blue, 5,000 each, a pixel
belongs to an object when at least half covered). Each object's centre is the mean row and column of its visible pixels (D15's rule);
it is counted in the cell (floor(row + 0.5), floor(column + 0.5)) of the 64 x 64 grid, giving an integer count per cell and colour:
30,000 red objects and 30,000 blue objects. The counts are committed beside this file as paper1_d19_histograms.json, whose sha256 is
HISTOGRAMS_SHA256 below; `constants` re-derives them from the masks and exits 1 on any difference. Each colour's counts are smoothed by
a Gaussian of SMOOTH_SIGMA = 1 pixel (scipy.ndimage.gaussian_filter, mode 'constant' with 0 outside the grid, truncate 4.0), divided by
their sum, and that is the colour's histogram the rule draws from. No joint scene is read by the rule.

  python paper1_d19_rule.py histograms --out <json>             count the cells from the masks (written once, then committed)
  python paper1_d19_rule.py constants --run paper1-d19-layouts  re-derive the counts; check the committed file and its hash and D15's
                                                                constants (paper1_d15_rule.py unchanged); writes constants.json; exits 1
                                                                on a difference
  python paper1_d19_rule.py sheet --run paper1-d19-layouts      the 30 D19 layouts beside 30 D15 layouts and 30 training layouts (before
      any sampling): the first 10 evaluation touching cases of each count, try 0's seeds; left D19, middle D15 (paper1_d15_rule.
      rule_layouts, the same seed), right the training layout paper1_d11_layout.layouts_for gives the same seed (D13's try 0); grey
      outline: REGION. Also a check over all 626 x 4 try seeds: every touching blue centre inside REGION, every non-touching pair at least
      MIN_SPACING, the touching distance inside its range; and, deciding nothing, the centres outside REGION, the median centre row and
      column per source, and the nearest red-to-blue peak distance in each source's maps on try 0's seeds.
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
import paper1_d15_rule as d15  # noqa: E402

PAPER1_ROOT = d15.PAPER1_ROOT
LONE_MASKS = d15.LONE_MASKS
SETS = d15.SETS
PER_SET = d15.PER_SET
COVER = d15.COVER
SIZE = d15.SIZE
# ---- the rule's histograms and constants, fixed before any D19 picture (re-derived by `constants`) ----------------------------------
HISTOGRAMS = HERE / "paper1_d19_histograms.json"
HISTOGRAMS_SHA256 = "cf50e9c24b348d205b528e703ae5eab885ab529141593cc6c9a94df6dcdc9d1a"
OBJECTS = {"red": 30000, "blue": 30000}
SMOOTH_SIGMA = 1.0               # pixels, the design's
SMOOTH_MODE, SMOOTH_TRUNCATE = "constant", 4.0
# paper1_d15_rule.py at cf2871d5, unchanged: D15's REGION, MIN_SPACING, R_RED, R_BLUE, FACTOR, BLOB and map drawing
D15_RULE_SHA256 = "e89a4c6eef442f0f73d7f31224d8106a24a423f3db961f3bb4cba7a34f42e83f"
REGION, MIN_SPACING, R_RED, R_BLUE = d15.REGION, d15.MIN_SPACING, d15.R_RED, d15.R_BLUE
FACTOR_LOW, FACTOR_HIGH = d15.FACTOR_LOW, d15.FACTOR_HIGH
POINT_TRIES, LAYOUT_TRIES = d15.POINT_TRIES, d15.LAYOUT_TRIES
# ------------------------------------------------------------------------------------------------------------------------------------
inside = d15.inside
draw_maps = d15.draw_maps


def sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_counts():
    """The committed integer counts {'red': (64, 64), 'blue': (64, 64)} int64, after checking the file's hash."""
    got = sha_file(HISTOGRAMS)
    if got != HISTOGRAMS_SHA256:
        raise SystemExit(f"{HISTOGRAMS}: sha256 {got}, fixed {HISTOGRAMS_SHA256}")
    d = json.loads(HISTOGRAMS.read_text())
    out = {c: np.array(d["counts"][c], dtype=np.int64) for c in ("red", "blue")}
    for c, n in OBJECTS.items():
        if out[c].shape != (SIZE, SIZE) or int(out[c].sum()) != n:
            raise SystemExit(f"{HISTOGRAMS}: {c} counts shape {out[c].shape}, total {int(out[c].sum())}, expected {n}")
    return out


_PROB = {}


def probabilities():
    """Per colour, the smoothed histogram divided by its sum, (64, 64) float64, and its cumulative sum in row-major order."""
    if not _PROB:
        from scipy.ndimage import gaussian_filter
        for c, h in load_counts().items():
            s = gaussian_filter(h.astype(np.float64), sigma=SMOOTH_SIGMA, mode=SMOOTH_MODE, cval=0.0, truncate=SMOOTH_TRUNCATE)
            p = s / s.sum()
            _PROB[c] = (p, np.cumsum(p.ravel()))
    return _PROB


def draw_from(rng, colour):
    """One centre (row, col) from the colour's smoothed histogram: a cell by one uniform, then uniform within the cell."""
    _, cdf = probabilities()[colour]
    u = rng.random()
    cell = min(int(np.searchsorted(cdf, u, side="right")), SIZE * SIZE - 1)
    off = rng.uniform(-0.5, 0.5, 2)
    return np.array([cell // SIZE + off[0], cell % SIZE + off[1]], dtype=np.float64)


def centres(k, seed):
    """The rule's centres for count k and try seed `seed`: {'red': [(row, col)] * k, 'blue': [...] * k, 'touching_distance',
    'factor', 'layout_draws', 'touching_redraws'}; red[0] and blue[0] are the touching pair."""
    rng = np.random.default_rng(int(seed))
    redraws = 0
    for draw in range(1, LAYOUT_TRIES + 1):
        red0 = draw_from(rng, "red")
        for _ in range(POINT_TRIES):
            theta = rng.uniform(0.0, 2 * math.pi)
            factor = rng.uniform(FACTOR_LOW, FACTOR_HIGH)
            dist = (R_RED + R_BLUE) * factor
            blue0 = red0 + dist * np.array([math.sin(theta), math.cos(theta)])
            if inside(blue0):
                break
            redraws += 1
        else:
            continue
        placed = [red0, blue0]
        reds, blues, ok = [red0], [blue0], True
        for colour in ["red"] * (k - 1) + ["blue"] * (k - 1):
            for _ in range(POINT_TRIES):
                p = draw_from(rng, colour)
                if all(np.hypot(*(p - q)) >= MIN_SPACING for q in placed):
                    break
            else:
                ok = False
                break
            placed.append(p)
            (reds if colour == "red" else blues).append(p)
        if ok:
            return {"red": [tuple(float(v) for v in p) for p in reds], "blue": [tuple(float(v) for v in p) for p in blues],
                    "touching_distance": float(dist), "factor": float(factor), "layout_draws": draw, "touching_redraws": redraws}
    raise SystemExit(f"D19 rule: no layout for count {k} seed {seed} in {LAYOUT_TRIES} draws")


def rule_layouts(k, seeds):
    """paper1_d11_layout.layouts_for's signature: ((n, 2, 64, 64) maps, names), the names 'rule19-count-<k>/<seed>'."""
    cs = [centres(k, s) for s in seeds]
    return torch.stack([draw_maps(c) for c in cs]), [f"rule19-count-{k}/{int(s):07d}" for s in seeds]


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
    return {"HISTOGRAMS": str(HISTOGRAMS.name), "HISTOGRAMS_SHA256": HISTOGRAMS_SHA256, "OBJECTS": OBJECTS,
            "SMOOTH_SIGMA": SMOOTH_SIGMA, "SMOOTH_MODE": SMOOTH_MODE, "SMOOTH_TRUNCATE": SMOOTH_TRUNCATE,
            "D15_RULE_SHA256": D15_RULE_SHA256, "d15_constants": d15.constants_record(),
            "source_sha256": sha_file(__file__)}


def run_folder(run):
    folder = PAPER1_ROOT / run
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def count_cells():
    """From the masks: per colour, the (64, 64) integer count of object centres by cell, and the object and hidden-object totals."""
    counts = {c: np.zeros((SIZE, SIZE), np.int64) for c in SETS}
    objects, hidden = {c: 0 for c in SETS}, 0
    for colour, sets in SETS.items():
        for s in sets:
            for i in range(PER_SET):
                m = np.load(LONE_MASKS / s / "masks" / f"{s}_{i:06d}.npz")["masks"].astype(np.float32) / 255.0 >= COVER
                for o in m:
                    if not o.any():
                        hidden += 1
                        continue
                    r, c = np.argwhere(o).mean(0)
                    counts[colour][int(math.floor(r + 0.5)), int(math.floor(c + 0.5))] += 1
                    objects[colour] += 1
    return counts, objects, hidden


def cmd_histograms(args):
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} exists; refusing to overwrite")
    counts, objects, hidden = count_cells()
    d = {"rule": "per colour, the count of single-colour-render object centres (mean row and column of the object's visible pixels at "
                 "64 x 64, a pixel visible when at least half covered) by cell (floor(row + 0.5), floor(column + 0.5)); red r1 to r3, "
                 "blue b1 to b3, 5,000 renders each, loop-6/m7/s2/lone-masks", "objects": objects, "hidden_objects": hidden,
         "counts": {c: v.tolist() for c, v in counts.items()}}
    out.write_text(json.dumps(d, separators=(",", ":")) + "\n")
    print(json.dumps({"out": str(out), "objects": objects, "hidden_objects": hidden, "sha256": sha_file(out)}), flush=True)


def cmd_constants(args):
    folder = run_folder(args.run)
    target = folder / "constants.json"
    if target.exists():
        raise SystemExit(f"{target} exists; refusing to overwrite")
    counts, objects, hidden = count_cells()
    fixed = load_counts()
    p = probabilities()
    checks = {"histograms_file_sha256": sha_file(HISTOGRAMS) == HISTOGRAMS_SHA256,
              "counts_equal_re_derived": all(np.array_equal(counts[c], fixed[c]) for c in SETS),
              "objects_equal": objects == OBJECTS,
              "d15_rule_unchanged": sha_file(d15.__file__) == D15_RULE_SHA256}
    yy, xx = np.mgrid[0:SIZE, 0:SIZE]
    out = {"objects": objects, "hidden_objects": hidden, "checks": checks, "fixed": constants_record(),
           "smoothed": {c: {"mass_by_row_quartiles": [int(np.searchsorted(np.cumsum(p[c][0].sum(1)), q)) for q in (0.25, 0.5, 0.75)],
                            "mass_by_col_quartiles": [int(np.searchsorted(np.cumsum(p[c][0].sum(0)), q)) for q in (0.25, 0.5, 0.75)],
                            "mean_row": round(float((p[c][0] * yy).sum()), 4), "mean_col": round(float((p[c][0] * xx).sum()), 4),
                            "mass_in_cells_with_no_count": round(float(p[c][0][fixed[c] == 0].sum()), 5),
                            "sha256_float64": hashlib.sha256(p[c][0].tobytes()).hexdigest()} for c in SETS},
           "pass": all(checks.values())}
    target.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out), flush=True)
    if not out["pass"]:
        raise SystemExit("D19 histograms or constants differ from their re-derivation")


def _summ(xs):
    return {"median": round(float(np.median(xs)), 3), "quartiles": np.percentile(xs, [25, 75]).round(3).tolist(), "n": len(xs)}


def cmd_sheet(args):
    from PIL import Image, ImageDraw
    import paper1_d11_layout as pdl
    import paper1_cx_blind as cx
    folder = run_folder(args.run)
    target = folder / "d19-beside-d15-beside-training.png"
    if target.exists():
        raise SystemExit(f"{target} exists; refusing to overwrite")
    cs = cx.cases()
    if len(cs) != 626:
        raise SystemExit(f"the split holds {len(cs)} evaluation touching cases, not 626")
    check = {"layouts": 0, "touching_blue_outside_region": 0, "non_touching_pairs_below_spacing": 0,
             "touching_distance_out_of_range": 0, "layout_draws_max": 0, "touching_redraws_max": 0,
             "min_non_touching_distance": float("inf"),
             "touching_distance_range_allowed": [(R_RED + R_BLUE) * FACTOR_LOW, (R_RED + R_BLUE) * FACTOR_HIGH]}
    outside = {"centres": 0, "outside_region": 0}
    rows_cols = {"d19": {"red": [], "blue": []}, "d15": {"red": [], "blue": []}}
    nearest = {"d19": [], "d15": [], "training": []}
    peak_rc = {"training": {"red": [], "blue": []}}
    for k in (1, 2, 3):
        ks = sorted(s for kk, s in cs if kk == k)
        for j in range(4):
            seeds = [s + 1_000_000 * j for s in ks]
            for s in seeds:
                c = centres(k, s)
                c15 = d15.centres(k, s)
                check["layouts"] += 1
                check["layout_draws_max"] = max(check["layout_draws_max"], c["layout_draws"])
                check["touching_redraws_max"] = max(check["touching_redraws_max"], c["touching_redraws"])
                pts = [np.array(p) for p in c["red"] + c["blue"]]
                check["touching_blue_outside_region"] += not inside(np.array(c["blue"][0]))
                outside["centres"] += len(pts)
                outside["outside_region"] += sum(not inside(p) for p in pts)
                lo, hi = check["touching_distance_range_allowed"]
                td = float(np.hypot(*(np.array(c["red"][0]) - np.array(c["blue"][0]))))
                check["touching_distance_out_of_range"] += not (lo - 1e-9 <= td <= hi + 1e-9)
                for a, b in itertools.combinations(range(len(pts)), 2):
                    if {a, b} == {0, k}:          # red[0] is pts[0], blue[0] is pts[k]
                        continue
                    d = float(np.hypot(*(pts[a] - pts[b])))
                    check["min_non_touching_distance"] = min(check["min_non_touching_distance"], d)
                    check["non_touching_pairs_below_spacing"] += d < MIN_SPACING
                for name, cc in (("d19", c), ("d15", c15)):
                    for colour in ("red", "blue"):
                        rows_cols[name][colour] += [list(p) for p in cc[colour]]
            if j == 0:
                rm, _ = rule_layouts(k, seeds)
                fm, _ = d15.rule_layouts(k, seeds)
                tm, _ = pdl.layouts_for(k, seeds)
                nearest["d19"] += [d15._nearest_rb(m.numpy()) for m in rm]
                nearest["d15"] += [d15._nearest_rb(m.numpy()) for m in fm]
                nearest["training"] += [d15._nearest_rb(m.numpy()) for m in tm]
                for m in tm:
                    peak_rc["training"]["red"] += d15._peaks(m[0].numpy())
                    peak_rc["training"]["blue"] += d15._peaks(m[1].numpy())
    check["pass"] = (check["touching_blue_outside_region"] == 0 and check["non_touching_pairs_below_spacing"] == 0
                     and check["touching_distance_out_of_range"] == 0)
    where = {}
    for name, v in list(rows_cols.items()) + list(peak_rc.items()):
        where[name] = {colour: {"row": _summ([p[0] for p in pts]), "col": _summ([p[1] for p in pts])} for colour, pts in v.items()}
    where["training"]["note"] = "peaks (local maxima at least 0.5) of the training maps on try 0's seeds; the rules' rows are all 626 x 4"
    where["histogram_mean"] = {c: {"row": round(float((probabilities()[c][0] * np.mgrid[0:SIZE, 0:SIZE][0]).sum()), 3),
                                   "col": round(float((probabilities()[c][0] * np.mgrid[0:SIZE, 0:SIZE][1]).sum()), 3)} for c in SETS}
    peak = {n: {"layouts": len(v), "without_both_colours": sum(x is None for x in v), **_summ([x for x in v if x is not None])}
            for n, v in nearest.items()}
    # the sheet: 10 cases per count, try 0's seeds, three panels each
    scale, gap, trip_gap, label = 4, 6, 28, 16
    cell = SIZE * scale
    panels = []
    for k in (1, 2, 3):
        ks = sorted(s for kk, s in cs if kk == k)[:10]
        rm, _ = rule_layouts(k, ks)
        fm, _ = d15.rule_layouts(k, ks)
        tm, tn = pdl.layouts_for(k, ks)
        for s, r, f, t, n in zip(ks, rm, fm, tm, tn):
            panels.append((k, s, r, f, t, n))

    def picture(m):
        a = np.zeros((SIZE, SIZE, 3), np.float32)
        a[..., 0], a[..., 2] = m[0].numpy(), m[1].numpy()
        img = Image.fromarray((a * 255).round().astype(np.uint8)).resize((cell, cell), Image.NEAREST)
        d = ImageDraw.Draw(img)
        d.polygon([((c + 0.5) * scale, (r + 0.5) * scale) for r, c in REGION], outline=(110, 110, 110))
        return img

    cols, rows = 3, 10
    W = cols * (3 * cell + 2 * gap) + (cols - 1) * trip_gap + 2 * trip_gap
    H = rows * (cell + label) + (rows - 1) * trip_gap + 2 * trip_gap + 24
    sheet = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(sheet)
    d.text((trip_gap, 6), "each triple, same case seed: left = D19 rule (centres from single-colour render histograms), middle = D15 rule "
                          "(centres uniform in the region), right = training layout D13 was given (layouts_for); red map in red, blue "
                          "map in blue; grey outline = the region of object centres in single-colour renders", fill=(0, 0, 0))
    for i, (k, s, r, f, t, n) in enumerate(panels):
        x = trip_gap + (i % cols) * (3 * cell + 2 * gap + trip_gap)
        y = 24 + trip_gap + (i // cols) * (cell + label + trip_gap)
        d.text((x, y), f"count {k}, case seed {s}: D19 | D15 | training", fill=(0, 0, 0))
        sheet.paste(picture(r), (x, y + label))
        sheet.paste(picture(f), (x + cell + gap, y + label))
        sheet.paste(picture(t), (x + 2 * (cell + gap), y + label))
    sheet.save(target)
    out = {"sheet": str(target), "triples": len(panels), "left": "rule_layouts(k, try-0 seeds): D19",
           "middle": "paper1_d15_rule.rule_layouts(k, the same seeds): D15's try-0 layouts",
           "right": "paper1_d11_layout.layouts_for(k, the same seeds): D13's try-0 layouts",
           "cases": [{"count": k, "seed": s, "training_scene": n} for k, s, _, _, _, n in panels],
           "check_all_626_x_4": check, "histogram_centres_outside_region_deciding_nothing": outside,
           "centre_rows_and_columns_deciding_nothing": where,
           "nearest_red_blue_peak_distance_try0_deciding_nothing": peak, "constants": constants_record()}
    (folder / "d19-beside-d15-beside-training.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({"sheet": str(target), "check": check, "outside": outside, "nearest_red_blue_peak": peak}), flush=True)
    if not check["pass"]:
        raise SystemExit("D19 rule check failed")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)
    sub.add_parser("histograms").add_argument("--out", required=True)
    for stage in ("constants", "sheet"):
        sub.add_parser(stage).add_argument("--run", required=True)
    args = ap.parse_args(argv)
    {"histograms": cmd_histograms, "constants": cmd_constants, "sheet": cmd_sheet}[args.stage](args)


if __name__ == "__main__":
    main()
