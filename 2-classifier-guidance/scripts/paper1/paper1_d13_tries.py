#!/usr/bin/env python3
"""Paper 1, D13: the layout input inside the best version (artifacts/notes/paper-1-investigation/review-experiment-designs.md,
section 'D13: the layout input inside the best version', registered 2026-12-06 00:42 UTC, design commit c0790918). Nothing here
changes the design; this file writes down how D13 is checked and read, committed before any try of it is drawn, before any pick, KID or
sheet exists and before any reviewer exists.

What is drawn (launch_d13.sh sample; the sampler is paper1_d13_layout_best.py): D12's pipeline unchanged (late weight 0, P1-ct's
repair at step 14 and removal with look-ahead at step 18, autoguidance placement a, w 1.5, steps 23 to 31), with the correction set by
arm, into paper1-d13-tries-626:
  identity-c<k>     D12's own correction as a layout network (layout input at zero), layouts given, on the first IDENTITY_CASES
                    (128) cases of count k, one batch of 128 as D12 drew; `identity` checks it against D12's try 0.
  d13-try<j>-c<k>   D13: D11's network with the layout given; try 0 from the case seeds in D2's batch layout, tries 1 to 3 from
                    seeds s + 1,000,000 j in seed order, as D12's; each picture <s + 1,000,000 j>.png.
  p1cb-try<j>-c<k>  P1-cb in the same pipeline: P1-cb's network, no layout, the same seeds and batches.
  tries/<arm>/try-<j>/count-<k> link to <arm>-try<j>-c<k>/count-<k> (launch_d13.sh pick).
The picks (launch_d13.sh pick): paper1_d9_pick.py pick, unchanged (as D10 and D12 picked), over each arm's four tries, into
paper1-d13-pick (D13) and paper1-d13-p1cb-pick (P1-cb in the same pipeline).

  identity --run paper1-d13-tries-626/identity-c<k>-same --count k
      The registered identity: identity-c<k>'s pictures against D12's try 0 (paper1-d12-tries-626/try0-c<k>) by file bytes. The first
      IDENTITY_REGISTERED (32) cases of count k must be byte-identical; all 128 are compared and reported. Also required: the identity
      run's summary records arm identity, layout given, layout_in not trained, D12's checkpoint, and 0 layout-row mismatches. Writes
      identity.json; exits 1 on a failure (so the job stops before any try).

The three sets on the sheet (the same 626 evaluation touching cases, the same pick rule over four tries, the same sampler):
  layout_given_four_tries              D13: paper1-d13-pick/both/best-of-4
  no_layout_same_pipeline_four_tries   P1-cb in the same pipeline: paper1-d13-p1cb-pick/both/best-of-4
  best_version_four_tries_reference    D12: paper1-d12-pick/both/best-of-4
  D13 against P1-cb in the same pipeline differs only in the layout (the clean read). D13 against D12 is a mixed comparison (the
  network differs by P1-cb's extra training as well as by the layout); the bar is on it and it answers only whether D13 is the new
  best version. A case where two or three sets' picked pictures are byte-identical shows once, as row same_picture_two_or_more_sets,
  its call counting for each set it stands for.

copying --run paper1-d13-copying (CPU): the copying limit's read, D11's distance read (paper1_d11_layout.cmd_distances' rule, unchanged)
  on each set's 626 picked pictures: root-mean-square pixel distance on the 0 to 1 scale to the training scene whose layout the
  picked try was given (layouts_for(k, s + 1,000,000 j), j the picked try) and to the nearest other training scene (the 6,546 scenes
  the fine-tune trained on). For D13 the given scene is also checked against the scene that try's run recorded. Decides through the
  copying limit only for D13; for the other two sets it is the scene their picked try would have been given (deciding nothing).
  Writes distances.json; refuses to overwrite.

quality --run paper1-d13-quality (GPU, before any call; deciding only through the KID line of the bar): on each set's 626 picked
  pictures, in one run of investigation/qi_measure.py's code unchanged, as paper1_d12_tries.py quality: KID x 1000 against the 728
  held-out joint renders (weighted to the evaluation's count mix) with its 2,000-sample bootstrap 95 percent interval; also counts
  right and pixel contact, ghost share, isolated-object and all-pixel colour against real; network calls per picture for best of 1 to
  4 from every try's summary.json; best of 1, 2 and 3 by the automatic reads (the pick summaries' by_tries). Writes d13-quality.json.

items, build, lists, recheck: D10's sheet (paper1_d10_tries.py, commit ca2c5838) with these three sets: P1-da's brief word for word
(counts and P1-cy's strict contact rule), 8x nearest neighbour to 512 x 512, P1-dd's 60 renderer-known controls, fresh letter-only
names (SHUFFLE_SEED 1400, assignment by random.Random(1401)) checked against every earlier sheet's key.json, N_LISTS = 14 lists of
about 138 (1,938 pictures: 626 x 3 + 60, fewer if pictures are shared) dealt as D10's from LIST_SEED 1404, overlap lists o1 and o2 (10
percent of the non-control pictures and of the controls, OVERLAP_SEED 1402): 16 reviewer lists. 1403 draws nothing. Seeds 1400 to
1404 are used by no earlier sheet (D12 1380 to 1384, D10b 1390 to 1394). The leak check searches sheet/ and calls/ for row and set
names, source paths, file names (each picked copy and the try it came from), case, try and scene numbers, and source folder names; any
hit exits 1.
  items checks, each a stop: each set holds the 626 split names per count; each pick summary says 626 cases, 4 tries and its own
  tries folder; each identity.json says the first 32 identical per count; every D13 try records arm d13, D11's checkpoint, the layout
  given and 0 layout-row mismatches; every P1-cb try records arm p1cb, P1-cb's checkpoint and no layout; every D13 and P1-cb try
  records late weight 0, placement a, w 1.5, steps 23-31; tries/<arm>/try-<j> resolves to that arm's own tries; per case, each set's
  picked try follows the rule on its own picks.json, and each picked picture is byte-identical to the try it names.

read (the bar, review-experiment-designs.md D13, fixed here before any call; new = D13, ref = D12, both called on this one sheet):
  call       each picture's call is its own list's reviewer's; overlap calls only for agreement and their lists' control accuracy;
             malformed or missing calls stop the read.
  contact    touching == yes (the strict contact rule).   counts right   (red_count, blue_count) == (k, k).
  KID        from paper1-d13-quality/d13-quality.json (all three sets' kid_x1000 in one run).
  outcome, in the design's order:
    pass          counts right (new) at least PASS_COUNTS_MIN (606) and at least PASS_COUNTS_GAIN (5) above ref's on the same
                  sheet, contact (new) at least PASS_CONTACT_MIN (600) and not more than PASS_CONTACT_FALL (8) below ref's, and KID
                  (new) not more than KID_PASS_FACTOR (1.15) x KID (ref)
    fail          counts right (new) below ref's on the same sheet, or contact (new) below FAIL_CONTACT_BELOW (595)
    null          counts right (new) within NULL_COUNTS_WITHIN (4) of ref's
    inconclusive  anything else, reported as a trade with every number
  copying limit: if more than half (COPY_SHARE_LIMIT 0.5) of D13's 626 picked pictures are nearest to the training scene their
             layout came from (copying distances.json, given_is_nearest), the result is reported as copying and not claimed as an
             improvement whatever the counts. A fall in KID is not claimed either way.
  Deciding nothing: counts and contact paired between D13 and P1-cb in the same pipeline (exact McNemar both ways), and between D13
  and D12; too many, too few and wrong split for all three sets; per count; best of 1, 2 and 3 by the automatic reads; network calls
  per picture; calibration controls overall, by truth and per list (a list below 0.85 flagged); overlap agreement; the pixel contact
  rule against the calls; the numbers on record. Writes blind-read.json; refuses to overwrite.

  bash launch_d13.sh sample | pick | copying | quality | sheet
  python paper1_d13_tries.py read --run paper1-d13-blind-626
"""
import argparse
import csv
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
import paper1_d12_tries as d12  # noqa: E402
import paper1_sheets as sh  # noqa: E402

ROOT = sh.PAPER1_ROOT
TRY_RUN = ROOT / "paper1-d13-tries-626"
ARMS = ("d13", "p1cb")
TRIES = {a: TRY_RUN / "tries" / a / "try-{j}" for a in ARMS}
PICK_RUN = {"d13": ROOT / "paper1-d13-pick", "p1cb": ROOT / "paper1-d13-p1cb-pick"}
D12_TRY_RUN = ROOT / "paper1-d12-tries-626"
D12_TRIES = D12_TRY_RUN / "tries" / "try-{j}"
D12_PICK = ROOT / "paper1-d12-pick"
QUALITY_RUN = ROOT / "paper1-d13-quality"
QUALITY_FILE = QUALITY_RUN / "d13-quality.json"
COPY_RUN = ROOT / "paper1-d13-copying"
COPY_FILE = COPY_RUN / "distances.json"
D12_QUALITY_FILE = ROOT / "paper1-d12-quality" / "d12-quality.json"
D12_BLIND = ROOT / "paper1-d12-blind-626" / "blind-read.json"
P1DD = ROOT / "paper1-p1dd-blind-626"
CHECKPOINTS = {"d13": str(ROOT / "paper1-d11-layout" / "interaction-final.pt"),
               "p1cb": str(ROOT / "paper1-p1cb-control" / "interaction-final.pt"),
               "identity": str(ROOT / "paper1-methodA-joint4-w192-u48k-centre" / "interaction.pt")}
N_TRIES = 4
TRY_OFFSET = 1_000_000          # try j of case seed s is saved as s + 1,000,000 j
IDENTITY_CASES = 128            # the identity is drawn on the first 128 cases of each count, one batch of 128 as D12 drew
IDENTITY_REGISTERED = 32        # the registered identity: the first 32 cases of each count byte for byte
D12_SETTINGS = {"late_weight": 0.0, "placement": "a", "guide_weight": 1.5, "guide_steps": "23-31"}
NEW_SET, CLEAN_SET, REF_SET = "layout_given_four_tries", "no_layout_same_pipeline_four_tries", "best_version_four_tries_reference"
SHARED_ROW, CTL = "same_picture_two_or_more_sets", cy.CTL
SETS = (NEW_SET, CLEAN_SET, REF_SET)
ROWS = SETS + (SHARED_ROW,)
SET_ARM = {NEW_SET: "d13", CLEAN_SET: "p1cb", REF_SET: "d12"}
SOURCE_PICK = {NEW_SET: PICK_RUN["d13"], CLEAN_SET: PICK_RUN["p1cb"], REF_SET: D12_PICK}
SOURCE_DIR = {s: SOURCE_PICK[s] / "both" / "best-of-4" for s in SETS}
SOURCE_TRIES = {NEW_SET: TRIES["d13"], CLEAN_SET: TRIES["p1cb"], REF_SET: D12_TRIES}
COUNTS = cx.COUNTS
SCALE = da.SCALE                # 8: 64 x 64 shown at 512 x 512, nearest neighbour
SHUFFLE_SEED, OVERLAP_SEED, LIST_SEED = 1400, 1402, 1404
N_LISTS = 14                    # about 1,938 pictures (626 x 3 + 60), 138 or 139 per list; with o1 and o2, 16 reviewer lists
OVERLAP_PERCENT = da.OVERLAP_PERCENT
NUMBERS = da.NUMBERS
YESNO = da.YESNO
FIELDS = NUMBERS + YESNO
CONTROL_FLAG = da.CONTROL_FLAG  # 0.85
# the bar (review-experiment-designs.md, D13, blind round), fixed before any call
PASS_COUNTS_MIN = 606           # pass: counts right (new) at least 606 ...
PASS_COUNTS_GAIN = 5            # ... and at least 5 above the reference's on the same sheet
PASS_CONTACT_MIN = 600          # pass: contact (new) at least 600 ...
PASS_CONTACT_FALL = 8           # ... and not more than 8 below the reference's
KID_PASS_FACTOR = 1.15          # pass: KID (new) not more than 15 percent above the reference's
FAIL_CONTACT_BELOW = 595        # fail: contact (new) below 595 (or counts right (new) below the reference's)
NULL_COUNTS_WITHIN = 4          # null: counts right (new) within 4 of the reference's
COPY_SHARE_LIMIT = 0.5          # copying: more than half of D13's picked pictures nearest to the scene their layout came from
PREDICTION = ("D13: counts right 603 to 612, with too many the main remaining error, contact 605 to 618, KID 220 to 280, copying share "
              "0.25 to 0.4. P1-cb in the same pipeline: counts 595 to 602, contact 600 to 612. A pass has a 0.4 chance. A surprise "
              "would be D13's counts below D12's, which would mean the removal at step 18 and the layout work against each other")
BLIND_ON_RECORD = {REF_SET: {"counts_right_d12_sheet": 601, "contact_strict_d12_sheet": 620, "kid_x1000_d12_quality": 240,
                             "source": str(D12_BLIND), "kid_source": str(D12_QUALITY_FILE)},
                   "d11_screen_given": {"counts_right": 305, "contact": 335, "too_few": 0, "too_many": 79,
                                        "nearest_to_given_scene": "141 of 384",
                                        "source": str(ROOT / "paper1-d11-screen")}}
SOURCE_NAMES = tuple(dict.fromkeys(
    d12.SOURCE_NAMES
    + ("paper1-d13-tries-626", "paper1-d13-pick", "paper1-d13-p1cb-pick", "paper1-d13-quality", "paper1-d13-copying",
       "paper1-d12-tries-626", "paper1-d12-pick", "paper1-d12-quality", "paper1-d11-layout", "paper1-p1cb-control",
       "paper1-methodA-joint4-w192-u48k-centre", "p1cb", "d12", "d11", "identity", "layout_given", "no_layout")
    + tuple(f"identity-c{k}" for k in COUNTS)
    + tuple(f"{a}-try{j}-c{k}" for a in ARMS for j in range(N_TRIES) for k in COUNTS)))
BRIEF = da.BRIEF                # P1-da's brief word for word, as D10's sheet
resolve = cy.resolve
try_path = d10.try_path


def read_csv(path):
    with open(path, newline="") as f:
        return [{"picture": (r.get("picture") or "").strip(), **{k: sh.normalise(r.get(k)) for k in FIELDS}} for r in csv.DictReader(f)]


def well_formed(r):
    return all(r[k] in ("yes", "no") for k in YESNO) and all(re.fullmatch(r"\d+", r[k] or "") for k in NUMBERS)


def try_summary(arm, j, k):
    run = D12_TRY_RUN / f"try{j}-c{k}" if arm == "d12" else TRY_RUN / f"{arm}-try{j}-c{k}"
    return run / "summary.json"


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
    b = D12_TRY_RUN / f"try0-c{k}"
    split = json.loads(cx.SPLIT.read_text())["evaluation"][f"count-{k}"]["touching"]
    seeds = sorted(split)[:IDENTITY_CASES]
    s = json.loads((a / "summary.json").read_text())
    rows = (s.get("d13") or {}).get("layout_rows") or {}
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
              "summary_arm_identity": (s.get("d13") or {}).get("arm") == "identity",
              "summary_layout_given": (s.get("d13") or {}).get("layout") == "given",
              "summary_layout_in_not_trained": (s.get("d13") or {}).get("layout_in_trained") is False,
              "summary_checkpoint_d12s": s.get("checkpoint") == CHECKPOINTS["identity"],
              "summary_d12_settings": {"late_weight": s.get("late_weight"), **{kk: (s.get("d13") or {}).get(kk)
                                                                                for kk in ("placement", "guide_weight", "guide_steps")}}
              == D12_SETTINGS,
              "layout_row_mismatches_zero": rows.get("mismatches") == 0 and rows.get("calls", 0) > 0,
              "first_32_identical": all(same[:IDENTITY_REGISTERED]) and len(same) >= IDENTITY_REGISTERED}
    out = {"rule": f"identity-c{k} (D12's correction as a layout network, layout input at zero, layouts given, one batch of "
                   f"{IDENTITY_CASES}) against D12's try 0 by file bytes; registered: the first {IDENTITY_REGISTERED} cases identical",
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
# copying: D11's distance read on the picked pictures


def picks_of(s):
    return {(p["count"], p["seed"]): p for p in json.loads((SOURCE_PICK[s] / "picks.json").read_text())}


def cmd_copying(args):
    import torch
    import paper1_disc as pdisc
    import paper1_rollout_train as prt
    import paper1_d11_layout as pdl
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
    recorded = {}
    for j in range(N_TRIES):
        for k in COUNTS:
            recorded.update(json.loads(try_summary("d13", j, k).read_text())["d13"]["layout_scenes"])
    out = {"rule": "paper1_d11_layout.cmd_distances' read on each set's picked pictures: root-mean-square pixel distance on the 0 to 1 "
                   "scale over 64 x 64 x 3 to the training scene whose layout the picked try was given (layouts_for(k, s + 1,000,000 j), "
                   "j the picked try; for the sets drawn without a layout, the scene that try would have been given) and to the nearest "
                   "other training scene; given_is_nearest when the first is smaller",
           "copying_limit": f"D13 is reported as copying if given_is_nearest is more than {COPY_SHARE_LIMIT} of its picked pictures",
           "training_scenes": len(train_names), "sets": {}}
    for s in SETS:
        picks, rows = picks_of(s), []
        for k in COUNTS:
            ks = [x for kk, x in cs if kk == k]
            js = [picks[(k, x)]["try_by_n_both"][str(N_TRIES)] for x in ks]
            try_seeds = [x + TRY_OFFSET * j for x, j in zip(ks, js)]
            _, chosen = pdl.layouts_for(k, try_seeds)
            imgs = torch.stack([torch.from_numpy(np.asarray(Image.open(SOURCE_DIR[s] / f"count-{k}" / f"{x:06d}.png").convert("RGB")))
                                .permute(2, 0, 1).float() / 255.0 for x in ks]).flatten(1)
            d = torch.cdist(imgs, train) / math.sqrt(train.shape[1])
            for m, (x, j, ts) in enumerate(zip(ks, js, try_seeds)):
                if s == NEW_SET and recorded.get(f"count-{k}/{ts:06d}") != chosen[m]:
                    raise SystemExit(f"count {k} seed {x} try {j}: layouts_for gives {chosen[m]}, the run recorded "
                                     f"{recorded.get(f'count-{k}/{ts:06d}')}")
                g = where[chosen[m]]
                given = float(d[m, g])
                other = d[m].clone()
                other[g] = float("inf")
                o = int(other.argmin())
                rows.append({"count": k, "seed": int(x), "try": int(j), "try_seed": int(ts), "given_scene": chosen[m],
                             "distance_given": round(given, 5), "nearest_other_scene": train_names[o],
                             "distance_nearest_other": round(float(other[o]), 5), "given_is_nearest": given < float(other[o])})
        dg = np.array([r["distance_given"] for r in rows])
        do = np.array([r["distance_nearest_other"] for r in rows])
        n_near = int(sum(r["given_is_nearest"] for r in rows))
        out["sets"][s] = {"pictures": str(SOURCE_DIR[s]), "layout": "given" if s == NEW_SET else "none (the scene its try would be given)",
                          "cases": len(rows), "given_is_nearest": n_near, "given_is_nearest_share": round(n_near / len(rows), 4),
                          "given_is_nearest_by_count": [sum(r["given_is_nearest"] for r in rows if r["count"] == c) for c in COUNTS],
                          "median_distance_given": round(float(np.median(dg)), 5),
                          "median_distance_nearest_other": round(float(np.median(do)), 5),
                          "median_ratio_given_over_nearest_other": round(float(np.median(dg / do)), 4), "rows": rows}
        print(json.dumps({s: {kk: v for kk, v in out["sets"][s].items() if kk != "rows"}}), flush=True)
    new = out["sets"][NEW_SET]
    out["copying"] = {"given_is_nearest": new["given_is_nearest"], "cases": new["cases"],
                      "share": new["given_is_nearest_share"], "limit_share": COPY_SHARE_LIMIT,
                      "over_limit": new["given_is_nearest"] > COPY_SHARE_LIMIT * new["cases"],
                      "d13_scenes_checked_against_runs": True}
    folder.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out["copying"]), flush=True)


# ---------------------------------------------------------------------------------------------------------------------------------------
# quality


def compute():
    """Network calls per picture for best of 1 to 4, the three sets, from every try's logged summary.json, weighted by cases: each
    summary's network_calls_per_picture (P1-dj's rule: 3 experts and 2 correction calls at every evaluation, 3 guides at evaluations in
    the window); expert + correction calls alone beside it."""
    out = {"rule": "per try, weighted by cases: summary network_calls_per_picture (experts, corrections and guides); best of N draws all "
                   "N tries, so its calls are the sum over tries 0 to N-1", "joint_best_of_5_on_record": d10.JOINT_BEST5_CALLS}
    for s in SETS:
        per_try, sources = {}, []
        for j in range(N_TRIES):
            paths = [try_summary(SET_ARM[s], j, k) for k in COUNTS]
            ss = [json.loads(p.read_text()) for p in paths]
            sources += [str(p) for p in paths]
            n = sum(x["cases"] for x in ss)
            per_try[str(j)] = {"cases": n,
                               "network_calls_per_picture": round(sum(x["cases"] * x["network_calls_per_picture"] for x in ss) / n, 3),
                               "expert_and_correction_calls_per_picture": round(
                                   sum(x["cases"] * (x["expert_calls_per_picture"] + x["delta_calls_per_picture"]) for x in ss) / n, 3),
                               "evaluations_per_picture": round(sum(x["cases"] * x["evaluations_per_picture"] for x in ss) / n, 3)}
        best = {str(n): round(sum(per_try[str(j)]["network_calls_per_picture"] for j in range(n)), 3) for n in range(1, N_TRIES + 1)}
        out[s] = {"per_try": per_try, "best_of_n_network_calls_per_picture": best,
                  "best_of_4_over_joint_best_of_5": round(best[str(N_TRIES)] / d10.JOINT_BEST5_CALLS, 3), "sources": sources}
    return out


def cmd_quality(args):
    import scipy.stats as stats
    import qi_measure as qm
    qm.OUT = resolve(args.run)
    target = qm.OUT / "d13-quality.json"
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
                    "evaluation count mix", "code": "investigation/qi_measure.py unchanged (kid_pair, counts_contact, ghost_split, "
                                                    "colour_iso, hsv_pixels), as paper1_d12_tries.py quality",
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
    out["reference_kid_on_record"] = {"source": str(D12_QUALITY_FILE),
                                      "kid_vs_real": json.loads(D12_QUALITY_FILE.read_text())["sets"][d12.NEW_SET]["kid_vs_real"]}
    out["automatic_reads_by_tries_deciding_nothing"] = {
        name: {"source": str(SOURCE_PICK[name] / "summary.json"),
               "by_tries": json.loads((SOURCE_PICK[name] / "summary.json").read_text())["by_tries"]} for name in SETS}
    out["compute"] = compute()
    out["device"] = str(qm.ps.DEV)
    qm.fc.write_json(target, out)
    print(json.dumps({k: out[k] for k in ("kid_new_over_reference",)}), flush=True)


# ---------------------------------------------------------------------------------------------------------------------------------------
# items


def try_settings(arm, j, k):
    s = json.loads(try_summary(arm, j, k).read_text())
    if arm == "d12":
        b = s.get("d12", {})
    else:
        b = s.get("d13", {})
    return s, b, {"late_weight": s.get("late_weight"), "placement": b.get("placement"), "guide_weight": b.get("guide_weight"),
                  "guide_steps": b.get("guide_steps")}


def pick_checks(cs):
    """The three sets' picks per case, checked against the pick summaries, the identities, every try's record, the picks.json files,
    the rule and the tries."""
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
        for arm in ARMS:
            for j in range(N_TRIES):
                t = Path(str(TRIES[arm]).format(j=j)) / f"count-{k}"
                if t.resolve() != (TRY_RUN / f"{arm}-try{j}-c{k}" / f"count-{k}").resolve():
                    problems.append(f"{t} does not resolve to {arm}-try{j}-c{k}")
                s, b, got = try_settings(arm, j, k)
                if got != D12_SETTINGS:
                    problems.append(f"{arm}-try{j}-c{k} summary: {got}")
                want = {"arm": arm, "checkpoint": CHECKPOINTS[arm], "layout": "given" if arm == "d13" else "none"}
                have = {"arm": b.get("arm"), "checkpoint": s.get("checkpoint"), "layout": b.get("layout")}
                if have != want:
                    problems.append(f"{arm}-try{j}-c{k} summary: {have}")
                if arm == "d13" and ((b.get("layout_rows") or {}).get("mismatches") != 0 or b.get("layout_in_trained") is not True):
                    problems.append(f"d13-try{j}-c{k}: layout rows {(b.get('layout_rows') or {}).get('mismatches')}, "
                                    f"layout_in trained {b.get('layout_in_trained')}")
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
            rule = next((i for i in range(N_TRIES) if ok[i] and p["pixel_contact"][i]), first_ok)
            if rule != j:
                bad.append(f"{x} count {k} seed {s}: picked try {j}, rule {rule}")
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
               "rule_for_shared_pictures": "a case where two or three sets' picked pictures are byte-identical shows one picture; its "
                                           "call counts for each set it stands for",
               "missing_files": len(missing),
               "control": {"source": str(cy.F08_TRUTH), "pictures": str(cy.F08 / "renders-64" / cy.F08_SET),
                           "touching": sum(c["truth_touching"] for c in ctl), "apart": sum(not c["truth_touching"] for c in ctl),
                           "per_count": {k: sum(c["count"] == k for c in ctl) for k in COUNTS}, "seed": cy.CONTROL_SEED,
                           "drawn_by": "paper1_cy_blind.controls()", "same_as_p1dd": True},
               "sources": {**{x: str(SOURCE_DIR[x]) for x in SETS}, **{f"{x}_tries": str(SOURCE_TRIES[x]) for x in SETS},
                           **{f"{x}_picks": str(SOURCE_PICK[x] / "picks.json") for x in SETS}},
               "pick_checks": {"three_pick_summaries": True, "identities_first_32_per_count_against_d12_try0": True,
                               "every_try_records_d12_settings": D12_SETTINGS, "d13_tries_layout_given_zero_mismatches": True,
                               "p1cb_tries_no_layout": True, "tries_are_their_arms": True, "each_pick_follows_the_rule": True,
                               "every_picture_byte_identical_to_its_try": True}}
    (folder / "items.json").write_text(json.dumps({"set": "evaluation", "summary": summary, "items": items}, indent=1) + "\n")
    print(json.dumps(summary), flush=True)
    if missing:
        print("missing, first:", missing[:1])
        raise SystemExit(1)


# ---------------------------------------------------------------------------------------------------------------------------------------
# build, lists, recheck: D10's, with this design's seeds, sets and leak words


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
    key_path.write_text(json.dumps({"rule": "D13: P1-da's brief (P1-cy contact rule and P1-cx count rules); three sets; a shared "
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


def outcome(new, ref, kid_new, kid_ref):
    """The design's outcome lines, in the registered order (pass, fail, null, inconclusive). new, ref: {'counts_right', 'contact'}
    blind numbers on this sheet; kid_*: qi_measure's {'kid_x1000', 'ci95_x1000'} from one quality run."""
    gain = new["counts_right"] - ref["counts_right"]
    contact_fall = ref["contact"] - new["contact"]
    kn, kr = kid_new["kid_x1000"], kid_ref["kid_x1000"]
    checks = {"counts_gain": gain, "counts_new": new["counts_right"], "contact_fall": contact_fall, "contact_new": new["contact"],
              "kid_new_over_reference": round(kn / kr, 4) if kr > 0 else None,
              "pass_counts": new["counts_right"] >= PASS_COUNTS_MIN and gain >= PASS_COUNTS_GAIN,
              "pass_contact": new["contact"] >= PASS_CONTACT_MIN and contact_fall <= PASS_CONTACT_FALL,
              "pass_kid": kr > 0 and kn <= KID_PASS_FACTOR * kr,
              "fail_counts": gain < 0, "fail_contact": new["contact"] < FAIL_CONTACT_BELOW,
              "null_counts": abs(gain) <= NULL_COUNTS_WITHIN}
    if checks["pass_counts"] and checks["pass_contact"] and checks["pass_kid"]:
        return "pass", (f"counts right {new['counts_right']} (at least {PASS_COUNTS_MIN}), {gain} above the reference's (at least "
                        f"{PASS_COUNTS_GAIN}); contact {new['contact']} (at least {PASS_CONTACT_MIN}), {contact_fall} below the "
                        f"reference's (at most {PASS_CONTACT_FALL}); KID {kn} against {kr} ({checks['kid_new_over_reference']} of it, "
                        f"at most {KID_PASS_FACTOR})"), checks
    if checks["fail_counts"] or checks["fail_contact"]:
        why = [f"counts right {new['counts_right']} below the reference's {ref['counts_right']}"] if checks["fail_counts"] else []
        why += [f"contact {new['contact']} below {FAIL_CONTACT_BELOW}"] if checks["fail_contact"] else []
        return "fail", "; ".join(why), checks
    if checks["null_counts"]:
        return "null", f"counts right {new['counts_right']} within {NULL_COUNTS_WITHIN} of the reference's {ref['counts_right']}", checks
    return "inconclusive", ("a trade: counts right {c} (gain {g}), contact {t} (fall {tf}), KID {kn} against {kr} ({q} of it)").format(
        c=new["counts_right"], g=gain, t=new["contact"], tf=contact_fall, kn=kn, kr=kr, q=checks["kid_new_over_reference"]), checks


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
                        "by two or three sets counts for each; overlap calls for agreement and their lists' control accuracy only",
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
    word, why, checks = outcome(n, r, kid[NEW_SET], kid[REF_SET])
    cp = copying["copying"]
    out["outcome"] = {"word": word, "why": why, "checks": checks,
                      "counts_right": {"new": n["counts_right"], "reference": r["counts_right"],
                                       "gain": n["counts_right"] - r["counts_right"]},
                      "contact": {"new": n["contact"], "reference": r["contact"], "fall": r["contact"] - n["contact"]},
                      "kid_x1000": {**{s: kid[s] for s in SETS}, "source": str(QUALITY_FILE)},
                      "copying_limit": {"given_is_nearest": cp["given_is_nearest"], "cases": cp["cases"], "share": cp["share"],
                                        "limit": f"more than {COPY_SHARE_LIMIT} of the picked pictures",
                                        "over_limit": cp["given_is_nearest"] > COPY_SHARE_LIMIT * cp["cases"],
                                        "source": str(COPY_FILE)},
                      "claimable_as_improvement": word == "pass" and not cp["given_is_nearest"] > COPY_SHARE_LIMIT * cp["cases"],
                      "kid_fall_claimed": False,
                      "bar": {"pass": f"counts right (new) >= {PASS_COUNTS_MIN} and >= reference + {PASS_COUNTS_GAIN}; contact (new) >= "
                                      f"{PASS_CONTACT_MIN} and contact fall <= {PASS_CONTACT_FALL}; KID (new) <= {KID_PASS_FACTOR} x KID "
                                      "(reference)",
                              "fail": f"counts right (new) < reference's, or contact (new) < {FAIL_CONTACT_BELOW}",
                              "null": f"counts right (new) within {NULL_COUNTS_WITHIN} of the reference's",
                              "inconclusive": "anything else, reported as a trade",
                              "copying": f"more than {COPY_SHARE_LIMIT} of D13's picked pictures nearest to the training scene their "
                                         "layout came from: reported as copying, not claimed as an improvement whatever the counts",
                              "kid": "a fall in KID is not claimed either way",
                              "order": "pass, fail, null, inconclusive (pass and fail cannot both hold)",
                              "comparison": "D13 against D12 is mixed (network and layout differ); D13 against P1-cb in the same "
                                            "pipeline is the clean read of the layout",
                              "source": "artifacts/notes/paper-1-investigation/review-experiment-designs.md, D13 (commit c0790918)"},
                      "prediction_deciding_nothing": PREDICTION}
    pairs = {"d13_against_p1cb_same_pipeline": (NEW_SET, CLEAN_SET), "d13_against_d12": (NEW_SET, REF_SET),
             "p1cb_same_pipeline_against_d12": (CLEAN_SET, REF_SET)}
    out["paired_deciding_nothing"] = {}
    for label, (a, b) in pairs.items():
        mc, mn = fc.mcnemar(vec[a]["contact"], vec[b]["contact"]), fc.mcnemar(vec[a]["counts"], vec[b]["counts"])
        out["paired_deciding_nothing"][label] = {
            "a": a, "b": b,
            "contact": {"only_a": mc["only_a"], "only_b": mc["only_b"], "p_a_better": mc["p_a_better"], "p_b_better": mc["p_b_better"]},
            "counts_right": {"only_a": mn["only_a"], "only_b": mn["only_b"], "p_a_better": mn["p_a_better"],
                             "p_b_better": mn["p_b_better"]}}
    # calibration control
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
    # overlap agreement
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
    # pixel rule, for reference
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
    out["copying_all_sets_deciding_nothing"] = {s: {k: v for k, v in copying["sets"][s].items() if k != "rows"} for s in SETS}
    out["on_record"] = {"blind_earlier_sheets": BLIND_ON_RECORD, "picks": {s: str(SOURCE_PICK[s] / "summary.json") for s in SETS},
                        "quality": str(QUALITY_FILE), "copying": str(COPY_FILE)}
    fc.write_json(out_path, out)
    print(json.dumps({k: out[k] for k in ("sets", "outcome", "paired_deciding_nothing", "overlap_agreement")}, indent=1), flush=True)
    print(json.dumps({k: out["control"][k] for k in ("right", "accuracy", "interval_exact", "flagged_lists")}), flush=True)


def main(argv=None):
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
