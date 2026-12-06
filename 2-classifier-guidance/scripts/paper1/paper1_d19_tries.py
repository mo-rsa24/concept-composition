#!/usr/bin/env python3
"""Paper 1, D19: rule layouts with centres drawn from where objects sit in single-colour renders
(artifacts/notes/paper-1-investigation/review-experiment-designs.md, section 'D19: rule layouts with centres drawn from where objects
sit in single-colour renders', design commit eff75023). Nothing here changes the design; this file writes down how D19's tries are
drawn, checked and read, committed before any D19 try is drawn, before any pick, KID or sheet exists and before any reviewer exists.
The rule and its histograms are paper1_d19_rule.py; D15's rule, the reference, is paper1_d15_rule.py unchanged.

What is drawn (launch_d19.sh sample). D15 unchanged except the layout rule: D13's sampler (paper1_d13_layout_best.py --arm d13: D11's
network with the layout given, D12's pipeline: P1-ct's repair at step 14 and removal with look-ahead at step 18, late weight 0,
autoguidance placement a, w 1.5, steps 23 to 31), with paper1_d11_layout.layouts_for replaced, for this process only, by
paper1_d19_rule.rule_layouts (source d19), or by paper1_d15_rule.rule_layouts (source d15, the identity: D15's rule restored).
Into paper1-d19-tries-626:
  identity-c<k>     source d15 on the first IDENTITY_CASES (128) cases of count k, one batch of 128 as D15 drew; `identity` checks it
                    against D15's try 0 (paper1-d15-tries-626/rule-try0-c<k>).
  hist-try<j>-c<k>  D19: source d19; try 0 from the case seeds in D2's batch layout, tries 1 to 3 from seeds s + 1,000,000 j in seed
                    order, as D15's, in the sampler's batches of 128 per count; each picture <s + 1,000,000 j>.png. A try's layouts
                    are rule_layouts(k, that try's seeds), so each picture's layout is drawn by its own try seed.
  tries/try-<j>/count-<k> link to hist-try<j>-c<k>/count-<k> (launch_d19.sh pick).
The pick (launch_d19.sh pick): paper1_d9_pick.py pick, unchanged (as D10, D12, D13 and D15 picked), over the four tries, into
paper1-d19-pick.

  sample --source {d19,d15} <paper1_d13_layout_best.py sample flags>
      Runs paper1_d13_layout_best.main(['--arm', 'd13', 'sample', ...]) with the layout source set, then adds a 'd19' block to the
      run's summary.json: the source, both rules' constants and file hashes, and every seed's centres as drawn. The per-call
      layout-row check (mismatches must be 0) is D13's, unchanged.
  identity --run paper1-d19-tries-626/identity-c<k>-same --count k
      The registered identity: with D15's rule restored, identity-c<k>'s pictures against D15's try 0 by file bytes. The first
      IDENTITY_REGISTERED (32) cases must be byte-identical; all 128 are compared and reported. Also required: the run records source
      d15, arm d13, D11's checkpoint, the layout given, layout_in trained, D12's settings, 0 layout-row mismatches, and centres equal to
      those D15's try 0 recorded for the same seeds. Writes identity.json; exits 1 on a failure (so the job stops before any D19 try).

The two sets on the sheet (the same 626 evaluation touching cases, the same pick rule over four tries, the same sampler and network):
  histogram_rule_four_tries    D19: paper1-d19-pick/both/best-of-4
  uniform_rule_four_tries      D15: paper1-d15-pick/both/best-of-4
  Only where the rule draws centres from differs. A case where both sets' picked pictures are byte-identical shows once, as row
  same_picture_two_or_more_sets, its call counting for both.

copying --run paper1-d19-copying (CPU): the copying share, D15's definition unchanged: D11's distance read (paper1_d11_layout.
  cmd_distances' rule: the root-mean-square pixel distance on the 0 to 1 scale over 64 x 64 x 3 between a picked picture and a training
  scene of the 6,546) against the training scene whose layout is nearest to the layout the picked try was given (Euclidean distance
  between the (2, 64, 64) centre maps, over layouts_for's pool of count k: the training scenes of count k, the 728 held-out scenes
  excluded). A picture counts as copied when it is nearer to that scene than to any other training scene (given_is_nearest); the share is
  copied pictures over 626. Read on both sets; the read on D15 is compared with D15's own copying record (26 of 626; equals_record, a
  difference recorded, not a stop). The given layouts are recomputed by each rule and checked against each try's recorded centres.
  Writes distances.json; refuses to overwrite.

quality --run paper1-d19-quality (GPU): on both sets' 626 picked pictures, in one run of investigation/qi_measure.py's code unchanged,
  as paper1_d15_tries.py quality: KID x 1000 against the 728 held-out joint renders (weighted to the evaluation's count mix) with its
  2,000-sample bootstrap 95 percent interval (the KID part of the bar reads these); deciding nothing: counts right and pixel contact,
  ghost share, isolated-object and all-pixel colour against real; network calls per picture for best of 1 to 4 from every try's
  summary.json; best of 1 to 3 by the automatic reads (the pick summaries' by_tries). Writes d19-quality.json.

items, build, lists, recheck: D15's sheet with these two sets: P1-da's brief word for word (counts and P1-cy's strict contact rule), 8x
nearest neighbour to 512 x 512, P1-dd's 60 renderer-known controls, fresh letter-only names (SHUFFLE_SEED 1440, assignment by
random.Random(1441)) checked against every earlier sheet's key.json, N_LISTS = 14 lists of 93 or 94 (1,312 pictures: 626 x 2 + 60,
fewer if pictures are shared) dealt as D15's from LIST_SEED 1444, overlap lists o1 and o2 (10 percent of the non-control pictures and of
the controls, OVERLAP_SEED 1442): 16 reviewer lists. 1443 draws nothing. Seeds 1440 to 1444 are used by no earlier sheet or script
(D13 1400 to 1404, EXP-G-06 1410 to 1414, D15 1420 to 1424, D14 1430 to 1434). The leak check searches sheet/ and calls/ for row and set
names, source paths, file names (each picked copy and the try it came from), case, try and scene numbers, and source folder names; any
hit exits 1. 'd19' is not a leak word: the brief names the sheet folder paper1-d19-blind-626, as D15 left 'd15' out.
  items checks, each a stop: each set holds the 626 split names per count; each pick summary says 626 cases, 4 tries and its own tries
  folder; each identity.json says the first 32 identical per count; every D19 try records source d19 and every D15 try source rule;
  every try of both records arm d13, D11's checkpoint, the layout given, layout_in trained, 0 layout-row mismatches, late weight 0,
  placement a, w 1.5, steps 23-31; tries/try-<j> resolves to D19's own tries; per case, each set's picked try follows the rule on its
  own picks.json, and each picked picture is byte-identical to the try it names.

read (the bar, review-experiment-designs.md D19, fixed here before any call; new = D19, ref = D15, both called on this one sheet; KID
from d19-quality.json, the one quality run that reads both):
  call       each picture's call is its own list's reviewer's; overlap calls only for agreement and their lists' control accuracy;
             malformed or missing calls stop the read.
  contact    touching == yes (the strict contact rule).   counts right   (red_count, blue_count) == (k, k).
  copying    D19's copying share from paper1-d19-copying/distances.json (above), D15's beside it.
  outcome, in the design's order:
    pass             KID (new) at least KID_PASS_FALL (20 percent) below ref's, KID_PASS_FALL x ref's KID or more under it, and the two
                     95 percent intervals apart (new's upper end below ref's lower end); counts right (new) not more than
                     PASS_COUNTS_FALL (5) below ref's on the same sheet; contact (new) not more than PASS_CONTACT_FALL (8) below ref's;
                     the copying share (new) at most COPY_SHARE_MAX (0.10)
    null on quality  KID (new) less than KID_NULL_FALL (10 percent) below ref's: (ref - new) / ref < 0.10, a KID above ref's included
    fail             counts right (new) more than FAIL_COUNTS_FALL (15) below ref's, or contact (new) below FAIL_CONTACT_BELOW (595)
    inconclusive     anything else, reported as a trade with every number
  Pass and null cannot both hold. Null and fail can; the outcome word then follows the design's order (null on quality) and the read
  records every line that holds (lines_holding) and null_and_fail_both_hold.
  Deciding nothing: counts and contact paired between D19 and D15 (exact McNemar both ways); too many, too few and wrong split; per
  count; best of 1 to 3 by the automatic reads; network calls per picture; the copying read's side numbers; calibration controls
  overall, by truth and per list (a list below 0.85 flagged); overlap agreement; the pixel contact rule against the calls; the numbers
  on record; the prediction. Writes blind-read.json; refuses to overwrite.

  bash launch_d19.sh layouts | sample | pick | copying | quality | sheet
  python paper1_d19_tries.py read --run paper1-d19-blind-626
"""
import argparse
import csv
import hashlib
import json
import math
import random
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "investigation"))
import paper1_cx_blind as cx  # noqa: E402
import paper1_cy_blind as cy  # noqa: E402
import paper1_da_blind as da  # noqa: E402
import paper1_d10_tries as d10  # noqa: E402
import paper1_d13_tries as d13  # noqa: E402
import paper1_d15_tries as d15t  # noqa: E402
import paper1_sheets as sh  # noqa: E402
import paper1_d15_rule as rule15  # noqa: E402
import paper1_d19_rule as rule19  # noqa: E402

ROOT = sh.PAPER1_ROOT
TRY_RUN = ROOT / "paper1-d19-tries-626"
TRIES = TRY_RUN / "tries" / "try-{j}"
PICK_RUN = ROOT / "paper1-d19-pick"
QUALITY_RUN = ROOT / "paper1-d19-quality"
QUALITY_FILE = QUALITY_RUN / "d19-quality.json"
COPY_RUN = ROOT / "paper1-d19-copying"
COPY_FILE = COPY_RUN / "distances.json"
LAYOUT_RUN = ROOT / "paper1-d19-layouts"
D15_TRY_RUN = d15t.TRY_RUN
D15_TRIES = d15t.TRIES
D15_PICK = d15t.PICK_RUN
D15_COPY_FILE = d15t.COPY_FILE
D15_QUALITY_FILE = d15t.QUALITY_FILE
D15_BLIND = ROOT / "paper1-d15-blind-626" / "blind-read.json"
D11_CHECKPOINT = d13.CHECKPOINTS["d13"]
P1DD = d13.P1DD
N_TRIES = 4
TRY_OFFSET = 1_000_000
IDENTITY_CASES = 128
IDENTITY_REGISTERED = 32
D12_SETTINGS = d13.D12_SETTINGS
NEW_SET, REF_SET = "histogram_rule_four_tries", "uniform_rule_four_tries"
SHARED_ROW, CTL = "same_picture_two_or_more_sets", cy.CTL
SETS = (NEW_SET, REF_SET)
ROWS = SETS + (SHARED_ROW,)
SOURCE_PICK = {NEW_SET: PICK_RUN, REF_SET: D15_PICK}
SOURCE_DIR = {s: SOURCE_PICK[s] / "both" / "best-of-4" for s in SETS}
SOURCE_TRIES = {NEW_SET: TRIES, REF_SET: D15_TRIES}
SOURCE_RULE = {NEW_SET: rule19, REF_SET: rule15}
SUMMARY_BLOCK = {NEW_SET: "d19", REF_SET: "d15"}      # the summary block holding each set's recorded centres
COUNTS = cx.COUNTS
SCALE = da.SCALE                # 8: 64 x 64 shown at 512 x 512, nearest neighbour
SHUFFLE_SEED, OVERLAP_SEED, LIST_SEED = 1440, 1442, 1444
N_LISTS = 14                    # 1,312 pictures (626 x 2 + 60), 93 or 94 per list; with o1 and o2, 16 reviewer lists
OVERLAP_PERCENT = da.OVERLAP_PERCENT
NUMBERS = da.NUMBERS
YESNO = da.YESNO
FIELDS = NUMBERS + YESNO
CONTROL_FLAG = da.CONTROL_FLAG  # 0.85
# the bar (review-experiment-designs.md, D19, blind round), fixed before any call
KID_PASS_FALL = 0.20            # pass: KID (new) at least 20 percent below the reference's, with the 95 percent intervals apart ...
PASS_COUNTS_FALL = 5            # ... counts right (new) not more than 5 below the reference's on the same sheet ...
PASS_CONTACT_FALL = 8           # ... contact (new) not more than 8 below the reference's ...
COPY_SHARE_MAX = 0.10           # ... and the copying share (new) at most 0.10
KID_NULL_FALL = 0.10            # null on quality: KID (new) less than 10 percent below the reference's
FAIL_COUNTS_FALL = 15           # fail: counts right (new) more than 15 below the reference's ...
FAIL_CONTACT_BELOW = 595        # ... or contact (new) below 595
PREDICTION = ("KID 200 to 250 against 286; counts and contact within 5 of D15's; copying share under 0.05. A pass has a 0.5 chance. A "
              "surprise would be no fall in KID, meaning the quality gap comes from how objects are arranged relative to each other "
              "(depth order, spacing) and not from where they sit in the frame")
ON_RECORD = {"d15_blind_on_its_own_sheet": {"counts_right": 614, "contact_strict": 621, "counts_right_and_contact": 609,
                                            "kid_x1000": 286.0855, "kid_ci95_x1000": [254.499, 321.4538],
                                            "copying_given_is_nearest": "26 of 626 (0.0415)",
                                            "source": str(D15_BLIND), "quality": str(D15_QUALITY_FILE), "copying": str(D15_COPY_FILE)}}
D15_COPIED_ON_RECORD = 26
SOURCE_NAMES = tuple(dict.fromkeys(
    d15t.SOURCE_NAMES
    + ("paper1-d19-tries-626", "paper1-d19-pick", "paper1-d19-quality", "paper1-d19-copying", "paper1-d19-layouts",
       "paper1-d15-blind-626", "d15", "rule19", "histogram_rule", "uniform_rule", "rule_layout_four_tries",
       "training_layout_four_tries")
    # not "d19": the brief names the sheet folder paper1-d19-blind-626, as D15's names paper1-d15-blind-626 (D15 left "d15" out)
    + tuple(f"hist-try{j}-c{k}" for j in range(N_TRIES) for k in COUNTS)))
BRIEF = da.BRIEF                # P1-da's brief word for word, as D10's, D13's and D15's sheets
RULE_TEXT = {"d19": ("paper1_d19_rule.rule_layouts(k, this run's seeds): k red and k blue centres by the D19 rule (each colour's "
                     "centres from that colour's single-colour renders' centre histogram on the 64 x 64 grid smoothed by a 1-pixel "
                     "Gaussian; one touching red-blue pair at (R_RED + R_BLUE) x a factor in 1.0 to 1.15 in a uniform direction, the "
                     "blue centre inside the region; the rest at least MIN_SPACING apart), drawn by each try seed; try j is drawn from "
                     "case seed + 1,000,000 j"),
             "d15": d15t.RULE_TEXT}
resolve = cy.resolve


def try_path(tries, k, s, j):
    return Path(str(tries).format(j=j)) / f"count-{k}" / f"{s + TRY_OFFSET * j:06d}.png"


def read_csv(path):
    with open(path, newline="") as f:
        return [{"picture": (r.get("picture") or "").strip(), **{k: sh.normalise(r.get(k)) for k in FIELDS}} for r in csv.DictReader(f)]


def well_formed(r):
    return all(r[k] in ("yes", "no") for k in YESNO) and all(re.fullmatch(r"\d+", r[k] or "") for k in NUMBERS)


def try_summary(s, j, k):
    run = TRY_RUN / f"hist-try{j}-c{k}" if s == NEW_SET else D15_TRY_RUN / f"rule-try{j}-c{k}"
    return run / "summary.json"


def picks_of(s):
    return {(p["count"], p["seed"]): p for p in json.loads((SOURCE_PICK[s] / "picks.json").read_text())}


def sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---------------------------------------------------------------------------------------------------------------------------------------
# sample


def cmd_sample(argv):
    if len(argv) < 3 or argv[0] != "--source" or argv[1] not in ("d19", "d15"):
        raise SystemExit("usage: paper1_d19_tries.py sample --source {d19,d15} <paper1_d13_layout_best.py sample flags>")
    source, rest = argv[1], argv[2:]
    import paper1_d11_layout as pdl
    import paper1_d13_layout_best as pdlb
    rule = rule19 if source == "d19" else rule15
    prefix = "rule19-count-" if source == "d19" else "rule-count-"
    drawn = {}

    def rule_layouts(k, seeds):
        drawn.update(rule.rule_record(k, seeds))
        return rule.rule_layouts(k, seeds)
    pdl.layouts_for = rule_layouts
    pdlb.main(["--arm", "d13", "sample", *rest])
    run = rest[rest.index("--run") + 1]
    root = Path(rest[rest.index("--root") + 1]) if "--root" in rest else ROOT
    path = root / run / "summary.json"
    s = json.loads(path.read_text())
    names = s["d13"]["layout_scenes"]
    if sorted(names) != sorted(drawn) or any(not v.startswith(prefix) for v in names.values()):
        raise SystemExit(f"D19: the layouts the sampler recorded are not the {source} rule's")
    s["d13"]["layout_rule"] = RULE_TEXT[source]
    s["d19"] = {"design": "review-experiment-designs.md, D19 (commit eff75023)", "source": source, "layouts": RULE_TEXT[source],
                "rule_constants": rule.constants_record(), "rule_file_sha256": sha_file(rule.__file__),
                "d19_rule_file_sha256": sha_file(rule19.__file__), "d15_rule_file_sha256": sha_file(rule15.__file__),
                "rule_centres": drawn, "argv": argv}
    path.write_text(json.dumps(s, indent=1) + "\n")
    print(json.dumps({"d19_source": source, "layouts_drawn": len(drawn)}), flush=True)


# ---------------------------------------------------------------------------------------------------------------------------------------
# identity


def cmd_identity(args):
    folder = resolve(args.run)
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / "identity.json"
    if target.exists():
        raise SystemExit(f"{target} exists; refusing to overwrite")
    k = args.count
    a = TRY_RUN / f"identity-c{k}"
    b = D15_TRY_RUN / f"rule-try0-c{k}"
    split = json.loads(cx.SPLIT.read_text())["evaluation"][f"count-{k}"]["touching"]
    seeds = sorted(split)[:IDENTITY_CASES]
    s = json.loads((a / "summary.json").read_text())
    blk, d19b = s.get("d13") or {}, s.get("d19") or {}
    rows = blk.get("layout_rows") or {}
    d15_record = json.loads((b / "summary.json").read_text())["d15"]["rule_centres"]
    mine = d19b.get("rule_centres") or {}
    centres_same = bool(mine) and all(mine.get(n) == d15_record.get(n) for n in mine) and len(mine) == len(seeds)
    got = sorted(p.name for p in (a / f"count-{k}").glob("*.png"))
    want = [f"{x:06d}.png" for x in seeds]
    same = []
    for name in want:
        pa, pb = a / f"count-{k}" / name, b / f"count-{k}" / name
        same.append(pa.is_file() and pb.is_file() and pa.read_bytes() == pb.read_bytes())
    pixels = {}
    differ = [w for w, ok in zip(want, same) if not ok]
    for name in differ[:10]:
        pa, pb = a / f"count-{k}" / name, b / f"count-{k}" / name
        if pa.is_file() and pb.is_file():
            xa = np.asarray(Image.open(pa).convert("RGB")).astype(int)
            xb = np.asarray(Image.open(pb).convert("RGB")).astype(int)
            pixels[name] = {"max_abs": int(np.abs(xa - xb).max()), "pixels_differ": int((xa != xb).any(2).sum())}
    checks = {"pictures_are_the_first_128": got == want,
              "summary_source_d15": d19b.get("source") == "d15",
              "centres_equal_d15_try0_record": centres_same,
              "summary_arm_d13": blk.get("arm") == "d13",
              "summary_layout_given": blk.get("layout") == "given",
              "summary_layout_in_trained": blk.get("layout_in_trained") is True,
              "summary_checkpoint_d11s": s.get("checkpoint") == D11_CHECKPOINT,
              "summary_d12_settings": {"late_weight": s.get("late_weight"), **{kk: blk.get(kk) for kk in ("placement", "guide_weight",
                                                                                                          "guide_steps")}}
              == D12_SETTINGS,
              "layout_row_mismatches_zero": rows.get("mismatches") == 0 and rows.get("calls", 0) > 0,
              "first_32_identical": all(same[:IDENTITY_REGISTERED]) and len(same) >= IDENTITY_REGISTERED}
    out = {"rule": f"identity-c{k} (D19's sampler with D15's rule restored, one batch of {IDENTITY_CASES}) against D15's try 0 by file "
                   f"bytes; registered: the first {IDENTITY_REGISTERED} cases identical",
           "a": str(a), "b": str(b), "count": k, "cases": len(want),
           "identical_first_32": sum(same[:IDENTITY_REGISTERED]), "identical_all_128": sum(same),
           "differing": differ, "differing_pixels_first_10": pixels,
           "layout_rows": {kk: v for kk, v in rows.items() if kk != "by_check"}, "layout_rows_by_check": rows.get("by_check"),
           "checks": checks, "pass": all(checks.values())}
    target.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({kk: out[kk] for kk in ("count", "identical_first_32", "identical_all_128", "layout_rows", "pass")}), flush=True)
    if not out["pass"]:
        raise SystemExit(f"IDENTITY FAILED (count {k}): " + ", ".join(n for n, v in checks.items() if not v))


# ---------------------------------------------------------------------------------------------------------------------------------------
# copying


def cmd_copying(args):
    import torch
    import paper1_disc as pdisc
    import paper1_rollout_train as prt
    import paper1_d11_layout as pdl
    import paper1_interaction as pi
    folder = resolve(args.run)
    target = folder / "distances.json"
    if target.exists():
        raise SystemExit(f"{target} exists; refusing to overwrite")
    cs = cx.cases()
    if len(cs) != 626:
        raise SystemExit(f"the split holds {len(cs)} evaluation touching cases, not 626")
    pics, _, names = pdisc.load_folder(prt.POSITIVES)
    held_out = pdl.training_names(pdl.START)
    keep = [i for i, n in enumerate(names) if n not in held_out]
    train = (pics[keep].float().flatten(1) + 1) / 2                       # 0 to 1, as paper1_d11_layout.cmd_distances
    train_names = [names[i] for i in keep]
    where = {n: i for i, n in enumerate(train_names)}
    saved = torch.load(pi.CENTRE_MAPS)
    pool = {}
    for k in COUNTS:
        idx = [i for i, n in enumerate(saved["names"]) if n.startswith(f"count-{k}/") and n not in held_out]
        pool[k] = (saved["maps"][idx].float().flatten(1), [saved["names"][i] for i in idx])
    recorded = {NEW_SET: {}, REF_SET: {}}
    for j in range(N_TRIES):
        for k in COUNTS:
            for s in SETS:
                recorded[s].update(json.loads(try_summary(s, j, k).read_text())[SUMMARY_BLOCK[s]]["rule_centres"])
    out = {"rule": "D15's copying definition, unchanged: D11's distance read (paper1_d11_layout.cmd_distances): root-mean-square pixel "
                   "distance on the 0 to 1 scale over 64 x 64 x 3 from each picked picture to the training scene whose layout is nearest "
                   "to the layout its picked try was given (Euclidean over the (2, 64, 64) centre maps, layouts_for's pool of count k) "
                   "and to the nearest other training scene; copied (given_is_nearest) when the first is smaller; copying share = "
                   "copied / 626",
           "bar": f"D19's share at most {COPY_SHARE_MAX}", "training_scenes": len(train_names), "sets": {}}
    for s in SETS:
        picks, rows = picks_of(s), []
        rule = SOURCE_RULE[s]
        for k in COUNTS:
            ks = [x for kk, x in cs if kk == k]
            js = [picks[(k, x)]["try_by_n_both"][str(N_TRIES)] for x in ks]
            try_seeds = [x + TRY_OFFSET * j for x, j in zip(ks, js)]
            given, _ = rule.rule_layouts(k, try_seeds)
            again = rule.rule_record(k, try_seeds)
            bad = [t for t in try_seeds if recorded[s].get(f"count-{k}/{t:06d}") != again[f"count-{k}/{t:06d}"]]
            if bad:
                raise SystemExit(f"{s} count {k}: the rule's centres differ from the run's record for try seeds {bad[:3]}")
            pm, pn = pool[k]
            ld = torch.cdist(given.flatten(1), pm)
            nearest_layout = ld.argmin(1).tolist()
            imgs = torch.stack([torch.from_numpy(np.asarray(Image.open(SOURCE_DIR[s] / f"count-{k}" / f"{x:06d}.png").convert("RGB")))
                                .permute(2, 0, 1).float() / 255.0 for x in ks]).flatten(1)
            d = torch.cdist(imgs, train) / math.sqrt(train.shape[1])
            for m, (x, j, ts) in enumerate(zip(ks, js, try_seeds)):
                scene = pn[nearest_layout[m]]
                g = where[scene]
                dg = float(d[m, g])
                other = d[m].clone()
                other[g] = float("inf")
                o = int(other.argmin())
                rows.append({"count": k, "seed": int(x), "try": int(j), "try_seed": int(ts), "layout_scene": scene,
                             "layout_distance": round(float(ld[m, nearest_layout[m]]), 5),
                             "distance_layout_scene": round(dg, 5), "nearest_other_scene": train_names[o],
                             "distance_nearest_other": round(float(other[o]), 5), "distance_nearest_any": round(float(d[m].min()), 5),
                             "given_is_nearest": dg < float(other[o])})
        dg = np.array([r["distance_layout_scene"] for r in rows])
        do = np.array([r["distance_nearest_other"] for r in rows])
        da_ = np.array([r["distance_nearest_any"] for r in rows])
        lay = np.array([r["layout_distance"] for r in rows])
        n_near = int(sum(r["given_is_nearest"] for r in rows))
        out["sets"][s] = {"pictures": str(SOURCE_DIR[s]), "layout": "D19 rule" if s == NEW_SET else "D15 rule",
                          "cases": len(rows), "given_is_nearest": n_near, "given_is_nearest_share": round(n_near / len(rows), 4),
                          "given_is_nearest_by_count": [sum(r["given_is_nearest"] for r in rows if r["count"] == c) for c in COUNTS],
                          "median_layout_distance": round(float(np.median(lay)), 5),
                          "median_distance_layout_scene": round(float(np.median(dg)), 5),
                          "median_distance_nearest_other": round(float(np.median(do)), 5),
                          "median_distance_nearest_any": round(float(np.median(da_)), 5),
                          "p10_distance_nearest_any": round(float(np.percentile(da_, 10)), 5),
                          "median_ratio_layout_scene_over_nearest_other": round(float(np.median(dg / do)), 4), "rows": rows}
        print(json.dumps({s: {kk: v for kk, v in out["sets"][s].items() if kk != "rows"}}), flush=True)
    new, ref = out["sets"][NEW_SET], out["sets"][REF_SET]
    on_record = json.loads(D15_COPY_FILE.read_text())["copying"]
    out["copying"] = {"share": new["given_is_nearest_share"], "copied": new["given_is_nearest"], "cases": new["cases"],
                      "max_share": COPY_SHARE_MAX, "within_bar": new["given_is_nearest_share"] <= COPY_SHARE_MAX,
                      "d15_same_read": {"copied": ref["given_is_nearest"], "share": ref["given_is_nearest_share"],
                                        "on_record": on_record["copied"], "source": str(D15_COPY_FILE),
                                        "equals_record": ref["given_is_nearest"] == on_record["copied"]}}
    folder.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out["copying"]), flush=True)
    if not out["copying"]["d15_same_read"]["equals_record"]:
        print("NOTE: the read on D15 differs from D15's copying record (recorded in distances.json)", flush=True)


# ---------------------------------------------------------------------------------------------------------------------------------------
# quality


def compute():
    """Network calls per picture for best of 1 to 4, both sets, from every try's logged summary.json, weighted by cases (as
    paper1_d13_tries.compute)."""
    out = {"rule": "per try, weighted by cases: summary network_calls_per_picture (experts, corrections and guides); best of N draws all "
                   "N tries, so its calls are the sum over tries 0 to N-1", "joint_best_of_5_on_record": d10.JOINT_BEST5_CALLS}
    for s in SETS:
        per_try, sources = {}, []
        for j in range(N_TRIES):
            paths = [try_summary(s, j, k) for k in COUNTS]
            ss = [json.loads(p.read_text()) for p in paths]
            sources += [str(p) for p in paths]
            n = sum(x["cases"] for x in ss)
            per_try[str(j)] = {"cases": n,
                               "network_calls_per_picture": round(sum(x["cases"] * x["network_calls_per_picture"] for x in ss) / n, 3),
                               "expert_and_correction_calls_per_picture": round(
                                   sum(x["cases"] * (x["expert_calls_per_picture"] + x["delta_calls_per_picture"]) for x in ss) / n, 3),
                               "evaluations_per_picture": round(sum(x["cases"] * x["evaluations_per_picture"] for x in ss) / n, 3)}
        best = {str(n): round(sum(per_try[str(j)]["network_calls_per_picture"] for j in range(n)), 3) for n in range(1, N_TRIES + 1)}
        out[s] = {"per_try": per_try, "best_of_n_network_calls_per_picture": best, "sources": sources}
    return out


def cmd_quality(args):
    import scipy.stats as stats
    import qi_measure as qm
    qm.OUT = resolve(args.run)
    target = qm.OUT / "d19-quality.json"
    if target.exists():
        raise SystemExit(f"{target} exists; refusing to overwrite")
    for name, folder in SOURCE_DIR.items():
        for k in COUNTS:
            if not (folder / f"count-{k}").is_dir():
                raise SystemExit(f"{name}: no pictures at {folder / f'count-{k}'}")
        qm.TUNING_SETS[name] = str(folder.relative_to(ROOT)) + "/count-{k}"
    qm.CASE_SET.update({"set": "evaluation", "limit": None})
    qm._cache.clear()
    if len(qm.cases()) != 626:
        raise SystemExit(f"the case set holds {len(qm.cases())} cases, not 626")
    real_iso = qm.colour_iso("real")
    real_all = {c: qm.hsv_pixels("real")[c] for c in ("red", "blue")}
    out = {"cases": "626 evaluation touching cases (split.json evaluation); real = the 728 held-out joint renders weighted to the "
                    "evaluation count mix", "code": "investigation/qi_measure.py unchanged, as paper1_d13_tries.py and "
                                                                    "paper1_d15_tries.py quality",
           "sources": {n: str(f) for n, f in SOURCE_DIR.items()}, "sets": {}}
    for name in SETS:
        v = {"counts_contact": qm.counts_contact(name), "ghosts": qm.ghost_split(name)}
        iso, allp = qm.colour_iso(name), qm.hsv_pixels(name)
        for colour in ("red", "blue"):
            h, w, n = iso[colour]
            rh, rw, _ = real_iso[colour]
            ah, aw = allp[colour]
            arh, arw = real_all[colour]
            v[colour] = {"isolated_objects": n,
                         "median_saturation_isolated": round(float(np.median(h[:, 1])), 4) if n else None,
                         "median_value_isolated": round(float(np.median(h[:, 2])), 4) if n else None,
                         "w1_isolated": {ch: round(float(stats.wasserstein_distance(h[:, j], rh[:, j], w, rw)), 5)
                                         for j, ch in enumerate(("hue", "saturation", "value"))} if n else None,
                         "w1_all_pixels": {ch: round(float(stats.wasserstein_distance(ah[:, j], arh[:, j], aw, arw)), 5)
                                           for j, ch in enumerate(("hue", "saturation", "value"))}}
        v["kid_vs_real"] = qm.kid_pair(name, "real")
        out["sets"][name] = v
        print(name, json.dumps(v), flush=True)
    out["real"] = {c: {"median_saturation_isolated": round(float(np.median(real_iso[c][0][:, 1])), 4),
                       "median_value_isolated": round(float(np.median(real_iso[c][0][:, 2])), 4)} for c in ("red", "blue")}
    kn, kr = out["sets"][NEW_SET]["kid_vs_real"], out["sets"][REF_SET]["kid_vs_real"]
    out["kid_new_over_reference"] = round(kn["kid_x1000"] / kr["kid_x1000"], 4)
    out["reference_kid_on_record"] = {"source": str(D15_QUALITY_FILE),
                                      "kid_vs_real": json.loads(D15_QUALITY_FILE.read_text())["sets"][d15t.NEW_SET]["kid_vs_real"]}
    out["automatic_reads_by_tries_deciding_nothing"] = {
        name: {"source": str(SOURCE_PICK[name] / "summary.json"),
               "by_tries": json.loads((SOURCE_PICK[name] / "summary.json").read_text())["by_tries"]} for name in SETS}
    out["compute"] = compute()
    out["device"] = str(qm.ps.DEV)
    qm.fc.write_json(target, out)
    print(json.dumps({k: out[k] for k in ("kid_new_over_reference",)}), flush=True)


# ---------------------------------------------------------------------------------------------------------------------------------------
# items


def try_settings(s, j, k):
    summ = json.loads(try_summary(s, j, k).read_text())
    b = summ.get("d13", {})
    return summ, b, {"late_weight": summ.get("late_weight"), "placement": b.get("placement"), "guide_weight": b.get("guide_weight"),
                     "guide_steps": b.get("guide_steps")}


def pick_checks(cs):
    problems = []
    for s in SETS:
        summary = json.loads((SOURCE_PICK[s] / "summary.json").read_text())
        if summary.get("cases") != 626 or summary.get("max_tries") != N_TRIES or summary.get("tries_dir") != str(SOURCE_TRIES[s]):
            problems.append(f"{s} pick summary: cases {summary.get('cases')}, max_tries {summary.get('max_tries')}, "
                            f"tries_dir {summary.get('tries_dir')}")
    for k in COUNTS:
        ip = TRY_RUN / f"identity-c{k}-same" / "identity.json"
        r = json.loads(ip.read_text()) if ip.is_file() else {}
        if not r.get("pass") or r.get("identical_first_32") != IDENTITY_REGISTERED:
            problems.append(f"identity count {k}: {ip} says pass {r.get('pass')}, first 32 identical {r.get('identical_first_32')}")
        for j in range(N_TRIES):
            t = Path(str(TRIES).format(j=j)) / f"count-{k}"
            if t.resolve() != (TRY_RUN / f"hist-try{j}-c{k}" / f"count-{k}").resolve():
                problems.append(f"{t} does not resolve to hist-try{j}-c{k}")
            for s in SETS:
                summ, b, got = try_settings(s, j, k)
                if got != D12_SETTINGS:
                    problems.append(f"{s} try {j} count {k} summary: {got}")
                have = {"arm": b.get("arm"), "checkpoint": summ.get("checkpoint"), "layout": b.get("layout"),
                        "mismatches": (b.get("layout_rows") or {}).get("mismatches"), "layout_in_trained": b.get("layout_in_trained")}
                if have != {"arm": "d13", "checkpoint": D11_CHECKPOINT, "layout": "given", "mismatches": 0, "layout_in_trained": True}:
                    problems.append(f"{s} try {j} count {k} summary: {have}")
                if s == NEW_SET and (summ.get("d19") or {}).get("source") != "d19":
                    problems.append(f"hist-try{j}-c{k}: source {(summ.get('d19') or {}).get('source')}")
                if s == REF_SET and (summ.get("d15") or {}).get("source") != "rule":
                    problems.append(f"D15 rule-try{j}-c{k}: source {(summ.get('d15') or {}).get('source')}")
    if problems:
        raise SystemExit("; ".join(problems))
    picks = {s: picks_of(s) for s in SETS}
    if any(sorted(v) != sorted(cs) for v in picks.values()):
        raise SystemExit("picks.json cover: " + ", ".join(f"{s} {len(v)}" for s, v in picks.items()) + f", split {len(cs)}")
    out, bad = {}, []
    for k, s in cs:
        entry = {}
        for x in SETS:
            p = picks[x][(k, s)]
            j = p["try_by_n_both"][str(N_TRIES)]
            ok = [tuple(p["learned"][i]) == (k, k) for i in range(N_TRIES)]
            first_ok = next((i for i in range(N_TRIES) if ok[i]), 0)
            rl = next((i for i in range(N_TRIES) if ok[i] and p["pixel_contact"][i]), first_ok)
            if rl != j:
                bad.append(f"{x} count {k} seed {s}: picked try {j}, rule {rl}")
            path = SOURCE_DIR[x] / f"count-{k}" / f"{s:06d}.png"
            tp = try_path(SOURCE_TRIES[x], k, s, j)
            if path.read_bytes() != tp.read_bytes():
                bad.append(f"{x} count {k} seed {s}: the picked picture differs from try {j}")
            entry[x] = {"try": j, "path": str(path), "try_path": str(tp), "try_seed": s + TRY_OFFSET * j}
        groups = {}
        for x in SETS:
            groups.setdefault(Path(entry[x]["path"]).read_bytes(), []).append(x)
        entry["groups"] = list(groups.values())
        out[(k, s)] = entry
    if bad:
        raise SystemExit(f"{len(bad)} pick checks fail, first: " + "; ".join(bad[:3]))
    return out


def cmd_items(args):
    folder = resolve(args.run)
    if (folder / "items.json").exists():
        raise SystemExit(f"{folder / 'items.json'} exists; refusing to overwrite")
    cs = cx.cases()
    if len(cs) != 626:
        raise SystemExit(f"the split holds {len(cs)} evaluation touching cases, not 626")
    for k in COUNTS:
        want = sorted(f"{s:06d}.png" for kk, s in cs if kk == k)
        got = {x: sorted(p.name for p in (SOURCE_DIR[x] / f"count-{k}").glob("*.png")) for x in SETS}
        if any(v != want for v in got.values()):
            raise SystemExit(f"count {k}: " + ", ".join(f"{x} {len(v)}" for x, v in got.items()) + f", split {len(want)}; names differ")
    picks = pick_checks(cs)
    folder.mkdir(parents=True, exist_ok=True)
    items = []
    for k, s in cs:
        p = picks[(k, s)]
        base = {"seed": s, "count": k, "side": "touching"}
        for group in p["groups"]:
            first = group[0]
            item = {"row": first if len(group) == 1 else SHARED_ROW, "sets": list(group), **base, "path": p[first]["path"],
                    "try": p[first]["try"], "try_seed": p[first]["try_seed"], "try_path": p[first]["try_path"]}
            if len(group) > 1:
                item["also"] = [{"set": x, "path": p[x]["path"], "try_path": p[x]["try_path"], "try_seed": p[x]["try_seed"]}
                                for x in group[1:]]
            items.append(item)
    ctl = cy.controls()
    dd_ctl = sorted(it["path"] for it in json.loads((P1DD / "items.json").read_text())["items"] if it["row"] == CTL)
    if sorted(c["path"] for c in ctl) != dd_ctl:
        raise SystemExit("the 60 controls differ from P1-dd's")
    items += ctl
    missing = [it["path"] for it in items if not Path(it["path"]).is_file()]
    summary = {"items": len(items), **{r: sum(it["row"] == r for it in items) for r in ROWS}, CTL: len(ctl), "cases": len(cs),
               "cases_with_a_shared_picture": sum(len(p["groups"]) < len(SETS) for p in picks.values()),
               "picked_try_histogram": {x: {str(j): sum(p[x]["try"] == j for p in picks.values()) for j in range(N_TRIES)} for x in SETS},
               "rule_for_shared_pictures": "a case where both sets' picked pictures are byte-identical shows one picture; its call "
                                           "counts for each set it stands for",
               "missing_files": len(missing),
               "control": {"source": str(cy.F08_TRUTH), "pictures": str(cy.F08 / "renders-64" / cy.F08_SET),
                           "touching": sum(c["truth_touching"] for c in ctl), "apart": sum(not c["truth_touching"] for c in ctl),
                           "per_count": {k: sum(c["count"] == k for c in ctl) for k in COUNTS}, "seed": cy.CONTROL_SEED,
                           "drawn_by": "paper1_cy_blind.controls()", "same_as_p1dd": True},
               "sources": {**{x: str(SOURCE_DIR[x]) for x in SETS}, **{f"{x}_tries": str(SOURCE_TRIES[x]) for x in SETS},
                           **{f"{x}_picks": str(SOURCE_PICK[x] / "picks.json") for x in SETS}},
               "pick_checks": {"two_pick_summaries": True, "identities_first_32_per_count_against_d15_try0": True,
                               "every_try_records_d12_settings": D12_SETTINGS, "every_try_d11_layout_given_zero_mismatches": True,
                               "d19_tries_source_d19": True, "d15_tries_source_rule": True,
                               "tries_are_d19s": True, "each_pick_follows_the_rule": True,
                               "every_picture_byte_identical_to_its_try": True}}
    (folder / "items.json").write_text(json.dumps({"set": "evaluation", "summary": summary, "items": items}, indent=1) + "\n")
    print(json.dumps(summary), flush=True)
    if missing:
        print("missing, first:", missing[:1])
        raise SystemExit(1)


# ---------------------------------------------------------------------------------------------------------------------------------------
# build, lists, recheck: D15's, with this design's seeds, sets and leak words


def cmd_build(args):
    folder = resolve(args.run)
    sheet, key_path = folder / sh.SHEET_DIR, folder / "key.json"
    if key_path.exists() or (sheet.exists() and any(sheet.iterdir())):
        raise SystemExit(f"{folder} already holds a sheet; never overwrite")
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
        Image.fromarray(pixels.repeat(SCALE, 0).repeat(SCALE, 1), "RGB").save(sheet / name)
        key.append({"picture": name, **item})
    key_path.write_text(json.dumps({"rule": "D19: P1-da's brief (P1-cy contact rule and P1-cx count rules); two sets; a shared "
                                            "picture's call counts for each set it stands for", "scale": SCALE,
                                    "shuffle_seed": SHUFFLE_SEED, "key": key}, indent=1) + "\n")
    print(json.dumps({"pictures": len(key), "sheet": str(sheet), "key": str(key_path), "size": 64 * SCALE,
                      "names_checked_against_earlier_sheets": True}), flush=True)


def leak_patterns(key):
    pats = da.leak_patterns(key)    # paper1_sheets patterns (rows, paths, files, seeds), each try's path, file and seed
    for e in key:
        for a in e.get("also", []):
            pats[f"path {a['path']}"] = re.compile(re.escape(a["path"]))
            pats[f"path {a['try_path']}"] = re.compile(re.escape(a["try_path"]))
            pats[f"file {Path(a['try_path']).name}"] = re.compile(re.escape(Path(a["try_path"]).name))
            pats[f"seed {a['try_seed']}"] = re.compile(rf"(?<!\d){a['try_seed']}(?!\d)")
    for s in SOURCE_NAMES + SETS + ROWS:
        pats[f"source {s}"] = re.compile(rf"(?<![A-Za-z0-9]){re.escape(s)}(?![A-Za-z0-9])", re.I)
    return pats


def cmd_lists(args):
    folder = resolve(args.run)
    sheet, calls = folder / sh.SHEET_DIR, folder / "calls"
    if calls.exists() and any(calls.iterdir()):
        raise SystemExit(f"{calls} is not empty; never overwrite")
    calls.mkdir(exist_ok=True)
    key = json.loads((folder / "key.json").read_text())["key"]
    rng = random.Random(LIST_SEED)
    ctl = sorted(e["picture"] for e in key if e["row"] == CTL)
    main = sorted(e["picture"] for e in key if e["row"] != CTL)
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
    om = sorted(orng.sample(sorted(e["picture"] for e in key if e["row"] != CTL), math.ceil(len(main) * OVERLAP_PERCENT / 100)))
    oc = sorted(orng.sample(sorted(ctl), math.ceil(len(ctl) * OVERLAP_PERCENT / 100)))
    hm, hc = -(-len(om) // 2), -(-len(oc) // 2)
    for tag, part in (("o1", om[:hm] + oc[:hc]), ("o2", om[hm:] + oc[hc:])):
        (calls / f"list-{tag}.txt").write_text("\n".join(sorted(part)) + "\n")
        written[f"list-{tag}"] = sorted(part)
    (calls / "reviewer-brief.md").write_text(BRIEF.format(folder=folder, root=ROOT))
    sets = {}
    for e in key:
        sets.setdefault(e["row"], []).append({"picture": e["picture"], "seed": e["seed"], "count": e["count"], "sets": e["sets"],
                                              **({"truth_touching": e["truth_touching"]} if e["row"] == CTL else {})})
    for v in sets.values():
        v.sort(key=lambda r: (r["count"], r["seed"]))
    (folder / "sets.json").write_text(json.dumps(sets, indent=1) + "\n")
    pats = leak_patterns(key)
    sheet_hits, calls_hits = cy.leak_hits(folder, sh.SHEET_DIR, pats), cy.leak_hits(folder, "calls", pats)
    on_sheet = sorted(p.name for p in sheet.iterdir())
    listed = sorted(x for n, v in written.items() if not n.startswith("list-o") for x in v)
    row_of = {e["picture"]: e["row"] for e in key}
    csv_in_calls = sorted(p.name for p in calls.rglob("*.csv"))
    out = {"lists": {n: {"pictures": len(v), "controls": sum(row_of[x] == CTL for x in v),
                         **{r: sum(row_of[x] == r for x in v) for r in ROWS}} for n, v in written.items()},
           "assignment": written, "pictures_on_sheet": len(on_sheet), "pictures_listed": len(listed),
           "every_picture_once": listed == on_sheet, "sheet_holds_only_png": all(n.endswith(".png") for n in on_sheet),
           "overlap": len(om) + len(oc), "overlap_controls": len(oc), "rows": {k: len(v) for k, v in sets.items()},
           "seeds": {"shuffle": SHUFFLE_SEED, "name_assignment": SHUFFLE_SEED + 1, "overlap": OVERLAP_SEED,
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
           "brief_is_p1da_brief": (folder / "calls" / "reviewer-brief.md").read_text() == BRIEF.format(folder=folder, root=ROOT)}
    out_path.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "source_names"}), flush=True)
    bad = (sheet_hits or calls_hits or csv_in_calls or not out["every_picture_once"] or not out["list_files_match_lists_json"]
           or not out["brief_is_p1da_brief"])
    raise SystemExit(1 if bad else 0)


# ---------------------------------------------------------------------------------------------------------------------------------------
# read


def kid_lines(kid_new, kid_ref):
    """The KID parts of the bar. kid_new, kid_ref: {'kid_x1000', 'ci95_x1000': [low, high]} from the one quality run."""
    fall = (kid_ref["kid_x1000"] - kid_new["kid_x1000"]) / kid_ref["kid_x1000"]
    apart = kid_new["ci95_x1000"][1] < kid_ref["ci95_x1000"][0]
    return {"kid_new": kid_new["kid_x1000"], "kid_ref": kid_ref["kid_x1000"], "kid_ci95_new": kid_new["ci95_x1000"],
            "kid_ci95_ref": kid_ref["ci95_x1000"], "kid_fall_share": round(fall, 4),
            "kid_new_at_most": round((1 - KID_PASS_FALL) * kid_ref["kid_x1000"], 4),
            "pass_kid_fall": fall >= KID_PASS_FALL, "pass_kid_intervals_apart": apart,
            "null_kid_fall_below_10_percent": fall < KID_NULL_FALL}


def outcome(new, ref, copy_share, kid_new, kid_ref):
    """The design's outcome lines, in the registered order (pass, null on quality, fail, inconclusive). new, ref: {'counts_right',
    'contact'} blind numbers on this sheet; copy_share: D19's copying share from the copying read; kid_new, kid_ref: KID x 1000 with
    its 95 percent interval for D19 and D15 from the one quality run."""
    counts_fall = ref["counts_right"] - new["counts_right"]
    contact_fall = ref["contact"] - new["contact"]
    checks = {"counts_fall": counts_fall, "contact_fall": contact_fall, "contact_new": new["contact"], "copy_share": copy_share,
              **kid_lines(kid_new, kid_ref),
              "pass_counts": counts_fall <= PASS_COUNTS_FALL, "pass_contact": contact_fall <= PASS_CONTACT_FALL,
              "pass_copying": copy_share <= COPY_SHARE_MAX,
              "fail_counts": counts_fall > FAIL_COUNTS_FALL, "fail_contact": new["contact"] < FAIL_CONTACT_BELOW}
    passed = (checks["pass_kid_fall"] and checks["pass_kid_intervals_apart"] and checks["pass_counts"] and checks["pass_contact"]
              and checks["pass_copying"])
    null = checks["null_kid_fall_below_10_percent"]
    failed = checks["fail_counts"] or checks["fail_contact"]
    checks["lines_holding"] = [w for w, v in (("pass", passed), ("null on quality", null), ("fail", failed)) if v]
    checks["null_and_fail_both_hold"] = null and failed
    kid_text = (f"KID x1000 {kid_new['kid_x1000']} (95% {kid_new['ci95_x1000']}) against the reference's {kid_ref['kid_x1000']} "
                f"(95% {kid_ref['ci95_x1000']}), a fall of {checks['kid_fall_share']}")
    if passed:
        return "pass", (f"{kid_text} (at least {KID_PASS_FALL}, intervals apart); counts right {new['counts_right']}, {counts_fall} "
                        f"below the reference's {ref['counts_right']} (at most {PASS_COUNTS_FALL}); contact {new['contact']}, "
                        f"{contact_fall} below the reference's {ref['contact']} (at most {PASS_CONTACT_FALL}); copying share "
                        f"{copy_share} (at most {COPY_SHARE_MAX})"), checks
    if null:
        return "null on quality", f"{kid_text} (less than {KID_NULL_FALL})", checks
    if failed:
        why = [f"counts right {new['counts_right']}, {counts_fall} below the reference's (more than {FAIL_COUNTS_FALL})"] \
            if checks["fail_counts"] else []
        why += [f"contact {new['contact']} below {FAIL_CONTACT_BELOW}"] if checks["fail_contact"] else []
        return "fail", "; ".join(why), checks
    return "inconclusive", ("a trade: {k}; counts right {c} ({cf} below the reference's), contact {t} ({tf} below), copying share "
                            "{cs}").format(k=kid_text, c=new["counts_right"], cf=counts_fall, t=new["contact"], tf=contact_fall,
                                           cs=copy_share), checks


def cmd_read(args):
    import exp_f_blind as eb
    import exp_f_common as fc
    import paper1_count_read as pcr
    import paper1_sample as ps
    folder = resolve(args.run)
    out_path = folder / "blind-read.json"
    if out_path.exists():
        raise SystemExit(f"{out_path} exists; refusing to overwrite")
    quality = json.loads(QUALITY_FILE.read_text())
    if quality.get("sources") != {n: str(f) for n, f in SOURCE_DIR.items()}:
        raise SystemExit(f"{QUALITY_FILE} was read on other pictures: {quality.get('sources')}")
    kid = {s: quality["sets"][s]["kid_vs_real"] for s in SETS}
    copying = json.loads(COPY_FILE.read_text())
    if copying["sets"][NEW_SET]["pictures"] != str(SOURCE_DIR[NEW_SET]) or copying["sets"][NEW_SET]["cases"] != 626:
        raise SystemExit(f"{COPY_FILE} was read on other pictures")
    key = json.loads((folder / "key.json").read_text())["key"]
    assignment = json.loads((folder / "lists.json").read_text())["assignment"]
    by_list, problems = {}, []
    for name, pictures in assignment.items():
        path = folder / "calls" / f"calls-{name}.csv"
        if not path.is_file():
            problems.append(f"{path.name} missing")
            continue
        rows = read_csv(path)
        got = [r["picture"] for r in rows]
        if sorted(got) != sorted(pictures) or len(set(got)) != len(got):
            problems.append(f"{path.name}: pictures differ from {name}.txt ({len(got)} rows, {len(pictures)} listed)")
        bad = [r["picture"] for r in rows if not well_formed(r)]
        if bad:
            problems.append(f"{path.name}: {len(bad)} calls not yes/no or not a whole number, first {bad[:3]}")
        by_list[name] = {r["picture"]: r for r in rows if r["picture"] in set(pictures)}
    if problems:
        raise SystemExit("cannot read: " + "; ".join(problems))
    calls = {p: c for n, v in by_list.items() if not n.startswith("list-o") for p, c in v.items()}
    second = {p: c for n, v in by_list.items() if n.startswith("list-o") for p, c in v.items()}
    missing = [e["picture"] for e in key if e["picture"] not in calls]
    if missing:
        raise SystemExit(f"{len(missing)} pictures without a call, first {missing[:3]}")
    cs = cx.cases()
    ent = {s: {(e["count"], e["seed"]): e for e in key if s in e["sets"]} for s in SETS}
    if any(sorted(v) != sorted(cs) for v in ent.values()) or len(cs) != 626:
        raise SystemExit("a set does not cover the 626 cases")
    yes = lambda c, f: c[f] == "yes"  # noqa: E731
    out = {"sheet": str(folder), "cases": len(cs),
           "call_rule": "list reviewer's call; contact = touching yes; counts right = (red_count, blue_count) == (k, k); a picture shared "
                        "by both sets counts for each; overlap calls for agreement and their lists' control accuracy only",
           "sets": {}}
    vec = {}
    for s in SETS:
        c = [calls[ent[s][k]["picture"]] for k in cs]
        kinds = [cx.kind(x, k[0], eb.to_int) for x, k in zip(c, cs)]
        vec[s] = {"contact": [yes(x, "touching") for x in c], "counts": [x == "right" for x in kinds]}
        out["sets"][s] = {"contact": sum(vec[s]["contact"]),
                          "contact_by_count": [sum(t for t, k in zip(vec[s]["contact"], cs) if k[0] == n) for n in COUNTS],
                          "blended": sum(yes(x, "blended") for x in c),
                          "blended_yes_touching_no": sum(yes(x, "blended") and not yes(x, "touching") for x in c),
                          "counts_right": kinds.count("right"),
                          "counts_right_by_count": [sum(x == "right" for x, k in zip(kinds, cs) if k[0] == n) for n in COUNTS],
                          "too_many": kinds.count("too many"), "too_few": kinds.count("too few"),
                          "wrong_split": kinds.count("wrong split"),
                          "counts_right_and_contact": sum(a and b for a, b in zip(vec[s]["counts"], vec[s]["contact"]))}
    n, r = out["sets"][NEW_SET], out["sets"][REF_SET]
    cp = copying["copying"]
    word, why, checks = outcome(n, r, cp["share"], kid[NEW_SET], kid[REF_SET])
    out["outcome"] = {"word": word, "why": why, "checks": checks,
                      "counts_right": {"new": n["counts_right"], "reference": r["counts_right"],
                                       "fall": r["counts_right"] - n["counts_right"]},
                      "contact": {"new": n["contact"], "reference": r["contact"], "fall": r["contact"] - n["contact"]},
                      "copying": {"new_copied": cp["copied"], "cases": cp["cases"], "new_share": cp["share"], "max_share": COPY_SHARE_MAX,
                                  "reference_same_read": cp["d15_same_read"], "source": str(COPY_FILE)},
                      "kid_x1000": {**{s: kid[s] for s in SETS}, "new_over_reference": quality.get("kid_new_over_reference"),
                                    "source": str(QUALITY_FILE)},
                      "bar": {"pass": f"KID (new) at least {KID_PASS_FALL} below the reference's, (ref - new) / ref >= {KID_PASS_FALL}, "
                                      f"with the 95 percent intervals apart (new upper end < reference lower end); counts right (new) >= "
                                      f"reference - {PASS_COUNTS_FALL}; contact (new) >= reference - {PASS_CONTACT_FALL}; copying share "
                                      f"(new) <= {COPY_SHARE_MAX}",
                              "null_on_quality": f"KID (new) less than {KID_NULL_FALL} below the reference's: (ref - new) / ref < "
                                                 f"{KID_NULL_FALL}",
                              "fail": f"counts right (new) < reference - {FAIL_COUNTS_FALL}, or contact (new) < {FAIL_CONTACT_BELOW}",
                              "inconclusive": "anything else, reported as a trade",
                              "order": "pass, null on quality, fail, inconclusive (the design's order); lines_holding and "
                                       "null_and_fail_both_hold are recorded",
                              "comparison": "D19 against D15 on one sheet: only where the centres are drawn from differs",
                              "source": "artifacts/notes/paper-1-investigation/review-experiment-designs.md, D19 (commit eff75023)"},
                      "prediction_deciding_nothing": PREDICTION}
    mc, mn = fc.mcnemar(vec[NEW_SET]["contact"], vec[REF_SET]["contact"]), fc.mcnemar(vec[NEW_SET]["counts"], vec[REF_SET]["counts"])
    out["paired_deciding_nothing"] = {"d19_against_d15": {
        "a": NEW_SET, "b": REF_SET,
        "contact": {"only_a": mc["only_a"], "only_b": mc["only_b"], "p_a_better": mc["p_a_better"], "p_b_better": mc["p_b_better"]},
        "counts_right": {"only_a": mn["only_a"], "only_b": mn["only_b"], "p_a_better": mn["p_a_better"], "p_b_better": mn["p_b_better"]}}}
    ctl = [e for e in key if e["row"] == CTL]
    right = lambda e, c: yes(c, "touching") == e["truth_touching"]  # noqa: E731
    count_right = lambda e, c: cx.kind(c, e["count"], eb.to_int) == "right"  # noqa: E731
    hits = sum(right(e, calls[e["picture"]]) for e in ctl)
    chits = sum(count_right(e, calls[e["picture"]]) for e in ctl)
    tt = [e for e in ctl if e["truth_touching"]]
    ta = [e for e in ctl if not e["truth_touching"]]
    per_list = {}
    ctl_by_pic = {e["picture"]: e for e in ctl}
    for name, pictures in assignment.items():
        here = [ctl_by_pic[p] for p in pictures if p in ctl_by_pic]
        h = sum(right(e, by_list[name][e["picture"]]) for e in here)
        hc = sum(count_right(e, by_list[name][e["picture"]]) for e in here)
        acc = h / len(here) if here else None
        per_list[name] = {"controls": len(here), "right": h, "accuracy": None if acc is None else round(acc, 4),
                          "flagged_below_0_85": acc is not None and acc < CONTROL_FLAG, "counts_right": hc}
    out["control"] = {"source": str(cy.F08_TRUTH), "truth": "truth.json 'touching': paper1_pack.near on the renderer's object masks; "
                      "counts (k, k) by construction", "pictures": len(ctl), "right": hits, "accuracy": round(hits / len(ctl), 4),
                      "interval_exact": cy.interval(hits, len(ctl)),
                      "touching_truth": {"n": len(tt), "called_touching": sum(right(e, calls[e["picture"]]) for e in tt)},
                      "apart_truth": {"n": len(ta), "called_apart": sum(right(e, calls[e["picture"]]) for e in ta)},
                      "wrong_cases": [{"picture": e["picture"], "count": e["count"], "truth_touching": e["truth_touching"],
                                       "mask_gap_px": e["mask_gap_px"], "masks_share_edge": e["masks_share_edge"]}
                                      for e in ctl if not right(e, calls[e["picture"]])],
                      "blended_yes": sum(yes(calls[e["picture"]], "blended") for e in ctl),
                      "counts_right_deciding_nothing": {"right": chits, "accuracy": round(chits / len(ctl), 4),
                                                        "interval_exact": cy.interval(chits, len(ctl)),
                                                        "wrong": [{"picture": e["picture"], "count": e["count"],
                                                                   "called": [calls[e["picture"]][f] for f in NUMBERS]}
                                                                  for e in ctl if not count_right(e, calls[e["picture"]])]},
                      "per_list": per_list, "flagged_lists": [n for n, v in per_list.items() if v["flagged_below_0_85"]],
                      "flag_rule": f"list control contact accuracy below {CONTROL_FLAG}; reported, does not change the outcome"}
    row_of = {e["picture"]: e["row"] for e in key}
    count_of = {e["picture"]: e["count"] for e in key}
    both = sorted(p for p in second if p in calls)
    same = {"touching": lambda p: calls[p]["touching"] == second[p]["touching"],
            "blended": lambda p: calls[p]["blended"] == second[p]["blended"],
            "counts_right": lambda p: (cx.kind(calls[p], count_of[p], eb.to_int) == "right")
            == (cx.kind(second[p], count_of[p], eb.to_int) == "right"),
            "red_blue_pair": lambda p: all(eb.to_int(calls[p][f]) == eb.to_int(second[p][f]) for f in NUMBERS)}
    out["overlap_agreement"] = {"pictures": len(both), **{f"same_{n}": sum(f(p) for p in both) for n, f in same.items()},
                                "per_row": {r: {"pictures": sum(row_of[p] == r for p in both),
                                                **{f"same_{n}": sum(row_of[p] == r and f(p) for p in both) for n, f in same.items()}}
                                            for r in ROWS + (CTL,)}}
    empty = ps.load_mean_empty(pcr.MEAN_EMPTY)
    pix = {}
    for s in SETS:
        p = ps.contact(pcr.load_paths([ent[s][k]["path"] for k in cs]), empty).numpy().astype(bool)
        b = np.asarray(vec[s]["contact"], bool)
        pix[s] = {"pixel_contact": int(p.sum()), "pixel_yes_blind_yes": int((p & b).sum()), "pixel_yes_blind_no": int((p & ~b).sum()),
                  "pixel_no_blind_yes": int((~p & b).sum()), "pixel_no_blind_no": int((~p & ~b).sum())}
    pc = ps.contact(pcr.load_paths([e["path"] for e in ctl]), empty).numpy().astype(bool)
    pix["controls_against_truth"] = {"right": int(sum(bool(x) == e["truth_touching"] for x, e in zip(pc, ctl))), "pictures": len(ctl)}
    out["pixel_rule_for_reference_deciding_nothing"] = pix
    out["automatic_reads_by_tries_deciding_nothing"] = quality.get("automatic_reads_by_tries_deciding_nothing")
    out["network_calls_deciding_nothing"] = {s: quality["compute"][s]["best_of_n_network_calls_per_picture"] for s in SETS}
    out["copying_both_sets_deciding_nothing"] = {s: {k: v for k, v in copying["sets"][s].items() if k != "rows"} for s in SETS}
    out["on_record"] = {**ON_RECORD, "picks": {s: str(SOURCE_PICK[s] / "summary.json") for s in SETS}, "quality": str(QUALITY_FILE),
                        "copying": str(COPY_FILE), "rule_layouts_sheet": str(LAYOUT_RUN / "d19-beside-d15-beside-training.png")}
    fc.write_json(out_path, out)
    print(json.dumps({k: out[k] for k in ("sets", "outcome", "paired_deciding_nothing", "overlap_agreement")}, indent=1), flush=True)
    print(json.dumps({k: out["control"][k] for k in ("right", "accuracy", "interval_exact", "flagged_lists")}), flush=True)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "sample":
        return cmd_sample(argv[1:])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)
    p = sub.add_parser("identity")
    p.add_argument("--run", required=True)
    p.add_argument("--count", type=int, required=True, choices=COUNTS)
    for stage in ("copying", "quality", "items", "build", "lists", "recheck", "read"):
        sub.add_parser(stage).add_argument("--run", required=True)
    args = ap.parse_args(argv)
    {"identity": cmd_identity, "copying": cmd_copying, "quality": cmd_quality, "items": cmd_items, "build": cmd_build,
     "lists": cmd_lists, "recheck": cmd_recheck, "read": cmd_read}[args.stage](args)


if __name__ == "__main__":
    main()
