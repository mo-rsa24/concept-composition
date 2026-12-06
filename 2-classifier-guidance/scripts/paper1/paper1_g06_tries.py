#!/usr/bin/env python3
"""Paper 1, EXP-G-06: the joint model given the same layout input, blind round (registered by the supervisor on the owner's yes,
artifacts/notes/progress/setup/supervisor.md, entry 'EXP-G-06 registered (owner's yes ...): the joint model given the same layout
input', 2026-12-06 05:11 UTC). Nothing here changes the registration; this file writes down how the blind round is checked and read,
committed before any training, before any try is drawn, before any pick, KID or sheet exists and before any reviewer exists. The
network, fine-tune and sampler are paper1_g06_joint_layout.py.

What is drawn (launch_g06.sh tries): the fine-tuned joint model's kept snapshot with the layout given (arm 'given' of
paper1_g06_joint_layout.py, EXP-F-05's tuned joint sampler: autoguidance weight 2, repair at step 10) on the 626 evaluation touching
cases, tries j = 0 to 11 from P1-cv's try seeds (case seed + 1,000,000 j), each try's layout from paper1_d11_layout.layouts_for(k, the
try's seeds), in batches of 128 per count, into paper1-g06-tries-626/given-try<j>-c<k>; tries/try-<j>/count-<k> link to them.
The picks: paper1_d9_pick.py pick, unchanged (D9's counts-and-contact rule, as D10, D12 and D13 picked), over tries 0 to 3 into
paper1-g06-pick (the blind set), and over tries 0 to 11 into paper1-g06-pick12 (the registered extra: best of 12 at about D13's
compute, read by the automatic counters only).

The two sets on the sheet (the same 626 evaluation touching cases, the same pick rule over four tries, P1-cv's try seeds):
  joint_layout_given_four_tries       the joint model given the layout, best of 4: paper1-g06-pick/both/best-of-4
  correction_layout_given_four_tries  D13 (the method's best version with the layout): paper1-d13-pick/both/best-of-4
  plus P1-dd's 60 renderer-known controls. A case where both sets' picked pictures are byte-identical shows once, as row
  same_picture_two_or_more_sets, its call counting for both.

copying --run paper1-g06-copying (CPU): D11's distance read (paper1_d11_layout.cmd_distances' rule, unchanged) on both sets' 626
  picked pictures, as paper1_d13_tries.py copying: the root-mean-square pixel distance on the 0 to 1 scale to the training scene whose
  layout the picked try was given (layouts_for(k, s + 1,000,000 j), j the picked try), checked against the scene that try's run
  recorded, and to the nearest other of the 6,546 training scenes. Reported for both; decides nothing. Writes distances.json.

quality --run paper1-g06-quality (GPU): on both sets' 626 picked pictures, in one run of investigation/qi_measure.py's code unchanged,
  as paper1_d13_tries.py quality: KID x 1000 against the 728 held-out joint renders (weighted to the evaluation's count mix) with its
  2,000-sample bootstrap 95 percent interval; counts right and pixel contact; ghost share; isolated-object and all-pixel colour against
  real; network calls per picture for best of 1 to 4 (D13: 3 experts, 2 correction calls and the guides; the joint model: the network
  and its autoguidance guide, 2 per evaluation) from every try's summary.json; best of 1 to 4 by the automatic reads (the pick
  summaries' by_tries); and the registered extra, the joint model's best of 1 to 12 by the automatic reads (paper1-g06-pick12
  summary by_tries) with its network calls per picture. Writes g06-quality.json. Decides nothing.

items, build, lists, recheck: D13's sheet (paper1_d13_tries.py) with these two sets: P1-da's brief word for word (counts and P1-cy's
strict contact rule), 8x nearest neighbour to 512 x 512, P1-dd's 60 renderer-known controls, fresh letter-only names (SHUFFLE_SEED
1410, assignment by random.Random(1411)) checked against every earlier sheet's key.json, N_LISTS = 10 lists of about 131 (1,312
pictures: 626 x 2 + 60, fewer if pictures are shared) dealt as D13's from LIST_SEED 1414, overlap lists o1 and o2 (10 percent of the
non-control pictures and of the controls, OVERLAP_SEED 1412): 12 reviewer lists. 1413 draws nothing. Seeds 1410 to 1414 are used by no
earlier sheet (the highest earlier sheet seed is D13's 1400, D13 1400 to 1404). The leak check searches sheet/ and calls/ for row and
set names, source paths, file names (each picked copy and the try it came from), case, try and scene numbers, and source folder names;
any hit exits 1.
  items checks, each a stop: each set holds the 626 split names per count; each pick summary says 626 cases, 4 tries and its own tries
  folder; every joint try records arm given, the kept snapshot of paper1-g06-layout/train.json, EXP-F-05's chosen setting (guidance
  2, repair 10, hold 8) and 0 layout-row mismatches; every D13 try records arm d13, D11's checkpoint, the layout given and 0
  layout-row mismatches; tries/try-<j> resolves to that set's own tries; per case, each set's picked try follows the rule on its own
  picks.json, and each picked picture is byte-identical to the try it names.

read (the bar, the registration, fixed here before any call; ours = D13, joint = the joint model given the layout, both called on this
one sheet):
  call       each picture's call is its own list's reviewer's; overlap calls only for agreement and their lists' control accuracy;
             malformed or missing calls stop the read.
  contact    touching == yes (the strict contact rule).   counts right   (red_count, blue_count) == (k, k).
  outcome, in this order (no two can hold together):
    claim holds   contact (ours) at least CLAIM_CONTACT_LEAD (10) above the joint's, with counts right (ours) not more than
                  CLAIM_COUNTS_FALL (5) below the joint's
    against       counts right (joint) or contact (joint) more than AGAINST_MARGIN (10) above ours
    null          counts right and contact each within NULL_WITHIN (9) of the joint's
    inconclusive  anything else, reported as a trade with every number
  Deciding nothing: counts and contact paired between the two sets (exact McNemar both ways); too many, too few and wrong split; per
  count; best of 1 to 4 by the automatic reads; network calls per picture for both (D13 about 1,681, the joint model's best of 4 about
  530); the joint model's best of 12 by the automatic counters; the copying read for both; KID for both; calibration controls overall,
  by truth and per list (a list below 0.85 flagged); overlap agreement; the pixel contact rule against the calls; the prediction.
  Writes blind-read.json; refuses to overwrite.

  bash launch_g06.sh ...   (see its header)
  python paper1_g06_tries.py read --run paper1-g06-blind-626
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
import paper1_d13_tries as d13  # noqa: E402
import paper1_sheets as sh  # noqa: E402

ROOT = sh.PAPER1_ROOT
TRAIN_RUN = ROOT / "paper1-g06-layout"
TRY_RUN = ROOT / "paper1-g06-tries-626"
TRIES = TRY_RUN / "tries" / "try-{j}"
PICK_RUN = ROOT / "paper1-g06-pick"
PICK12_RUN = ROOT / "paper1-g06-pick12"
QUALITY_RUN = ROOT / "paper1-g06-quality"
QUALITY_FILE = QUALITY_RUN / "g06-quality.json"
COPY_RUN = ROOT / "paper1-g06-copying"
COPY_FILE = COPY_RUN / "distances.json"
SCREEN = ROOT / "paper1-g06-screen" / "read" / "screen.json"
D13_TRY_RUN = d13.TRY_RUN
D13_TRIES = d13.TRIES["d13"]
D13_PICK = d13.PICK_RUN["d13"]
D13_CHECKPOINT = d13.CHECKPOINTS["d13"]
P1DD = d13.P1DD
N_TRIES = 4
N_TRIES_EXTRA = 12
TRY_OFFSET = 1_000_000
JOINT_SETTINGS = {"guidance": 2.0, "repair_step": 10, "hold": 8}      # EXP-F-05's chosen setting ema0.100-0001003-g2.0-r10
JOINT_SET, OURS_SET = "joint_layout_given_four_tries", "correction_layout_given_four_tries"
SHARED_ROW, CTL = "same_picture_two_or_more_sets", cy.CTL
SETS = (JOINT_SET, OURS_SET)
ROWS = SETS + (SHARED_ROW,)
SOURCE_PICK = {JOINT_SET: PICK_RUN, OURS_SET: D13_PICK}
SOURCE_DIR = {s: SOURCE_PICK[s] / "both" / "best-of-4" for s in SETS}
SOURCE_TRIES = {JOINT_SET: TRIES, OURS_SET: D13_TRIES}
COUNTS = cx.COUNTS
SCALE = da.SCALE                # 8: 64 x 64 shown at 512 x 512, nearest neighbour
SHUFFLE_SEED, OVERLAP_SEED, LIST_SEED = 1410, 1412, 1414
N_LISTS = 10                    # about 1,312 pictures (626 x 2 + 60), 131 or 132 per list; with o1 and o2, 12 reviewer lists
OVERLAP_PERCENT = da.OVERLAP_PERCENT
NUMBERS = da.NUMBERS
YESNO = da.YESNO
FIELDS = NUMBERS + YESNO
CONTROL_FLAG = da.CONTROL_FLAG  # 0.85
# the bar (the registration, blind round), fixed before any call
CLAIM_CONTACT_LEAD = 10         # claim holds: contact (ours) at least 10 above the joint's ...
CLAIM_COUNTS_FALL = 5           # ... with counts right (ours) not more than 5 below the joint's
AGAINST_MARGIN = 10             # against: the joint's counts right or contact more than 10 above ours
NULL_WITHIN = 9                 # null: counts right and contact each within 9
PREDICTION = ("the layout lifts the joint model's single-try counts by 20 to 40 on the 384; blind best of 4, joint counts 610 to 625 "
              "and contact 520 to 565, D13 contact lead 50 to 95 with counts level within 10. A surprise would be the joint model's "
              "contact within 10 of D13's")
COMPUTE_REGISTERED = {"d13_calls_per_picture_about": 1681, "joint_best_of_4_calls_per_picture_about": 530}
ON_RECORD = {"d13_blind_on_its_own_sheet": {"counts_right": 617, "contact_strict": 615, "kid_x1000": 176,
                                            "source": str(ROOT / "paper1-d13-blind-626" / "blind-read.json")}}
SOURCE_NAMES = tuple(dict.fromkeys(
    d13.SOURCE_NAMES
    + ("paper1-g06-layout", "paper1-g06-tries-626", "paper1-g06-pick", "paper1-g06-pick12", "paper1-g06-quality",
       "paper1-g06-copying", "paper1-g06-screen", "paper1-g06-checks", "paper1-joint-rival", "paper1-exp-f05-rival-tuning",
       "paper1-d13-tries-626", "paper1-d13-pick", "d13", "joint", "given", "kept")
    + tuple(f"given-try{j}-c{k}" for j in range(N_TRIES_EXTRA) for k in COUNTS)))
# The bare experiment code is not a leak word: the brief names the sheet's own folder (paper1-g06-blind-626), as D13's brief named
# paper1-d13-blind-626; it says which experiment the sheet belongs to, not which set a picture is in.
BRIEF = da.BRIEF                # P1-da's brief word for word, as D10's and D13's sheets
resolve = cy.resolve


def try_path(tries, k, s, j):
    return Path(str(tries).format(j=j)) / f"count-{k}" / f"{s + TRY_OFFSET * j:06d}.png"


def read_csv(path):
    with open(path, newline="") as f:
        return [{"picture": (r.get("picture") or "").strip(), **{k: sh.normalise(r.get(k)) for k in FIELDS}} for r in csv.DictReader(f)]


def well_formed(r):
    return all(r[k] in ("yes", "no") for k in YESNO) and all(re.fullmatch(r"\d+", r[k] or "") for k in NUMBERS)


def try_summary(s, j, k):
    run = TRY_RUN / f"given-try{j}-c{k}" if s == JOINT_SET else D13_TRY_RUN / f"d13-try{j}-c{k}"
    return run / "summary.json"


def picks_of(s, run=None):
    return {(p["count"], p["seed"]): p for p in json.loads(((run or SOURCE_PICK[s]) / "picks.json").read_text())}


def recorded_scenes(s, n_tries):
    out = {}
    for j in range(n_tries):
        for k in COUNTS:
            summ = json.loads(try_summary(s, j, k).read_text())
            out.update((summ["g06"] if s == JOINT_SET else summ["d13"])["layout_scenes"])
    return out


# ---------------------------------------------------------------------------------------------------------------------------------------
# copying: D11's distance read on the picked pictures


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
    out = {"rule": "paper1_d11_layout.cmd_distances' read on each set's picked pictures: root-mean-square pixel distance on the 0 to 1 "
                   "scale over 64 x 64 x 3 to the training scene whose layout the picked try was given (layouts_for(k, s + 1,000,000 j), "
                   "j the picked try, checked against the scene the try's run recorded) and to the nearest other training scene; "
                   "given_is_nearest when the first is smaller. Reported for both sets, deciding nothing",
           "training_scenes": len(train_names), "sets": {}}
    for s in SETS:
        picks, rows = picks_of(s), []
        recorded = recorded_scenes(s, N_TRIES)
        for k in COUNTS:
            ks = [x for kk, x in cs if kk == k]
            js = [picks[(k, x)]["try_by_n_both"][str(N_TRIES)] for x in ks]
            try_seeds = [x + TRY_OFFSET * j for x, j in zip(ks, js)]
            _, chosen = pdl.layouts_for(k, try_seeds)
            imgs = torch.stack([torch.from_numpy(np.asarray(Image.open(SOURCE_DIR[s] / f"count-{k}" / f"{x:06d}.png").convert("RGB")))
                                .permute(2, 0, 1).float() / 255.0 for x in ks]).flatten(1)
            d = torch.cdist(imgs, train) / math.sqrt(train.shape[1])
            for m, (x, j, ts) in enumerate(zip(ks, js, try_seeds)):
                if recorded.get(f"count-{k}/{ts:06d}") != chosen[m]:
                    raise SystemExit(f"{s} count {k} seed {x} try {j}: layouts_for gives {chosen[m]}, the run recorded "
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
        out["sets"][s] = {"pictures": str(SOURCE_DIR[s]), "cases": len(rows), "given_is_nearest": n_near,
                          "given_is_nearest_share": round(n_near / len(rows), 4),
                          "given_is_nearest_by_count": [sum(r["given_is_nearest"] for r in rows if r["count"] == c) for c in COUNTS],
                          "median_distance_given": round(float(np.median(dg)), 5),
                          "median_distance_nearest_other": round(float(np.median(do)), 5),
                          "median_ratio_given_over_nearest_other": round(float(np.median(dg / do)), 4),
                          "scenes_checked_against_runs": True, "rows": rows}
        print(json.dumps({s: {kk: v for kk, v in out["sets"][s].items() if kk != "rows"}}), flush=True)
    folder.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(out, indent=1) + "\n")


# ---------------------------------------------------------------------------------------------------------------------------------------
# quality


def compute():
    """Network calls per picture for best of N, both sets, from every try's logged summary.json, weighted by cases; best of N draws
    all N tries, so its calls are the sum over tries 0 to N-1. The joint model's to 12 (the registered extra)."""
    out = {"rule": "per try, weighted by cases: summary network_calls_per_picture (D13: experts, corrections and guides; the joint "
                   "model: the network and its guide, 2 per evaluation); best of N is the sum over tries 0 to N-1",
           "registered_about": COMPUTE_REGISTERED}
    for s, n_max in ((JOINT_SET, N_TRIES_EXTRA), (OURS_SET, N_TRIES)):
        per_try, sources = {}, []
        for j in range(n_max):
            paths = [try_summary(s, j, k) for k in COUNTS]
            ss = [json.loads(p.read_text()) for p in paths]
            sources += [str(p) for p in paths]
            n = sum(x["cases"] for x in ss)
            per_try[str(j)] = {"cases": n,
                               "network_calls_per_picture": round(sum(x["cases"] * x["network_calls_per_picture"] for x in ss) / n, 3),
                               "evaluations_per_picture": round(sum(x["cases"] * x["evaluations_per_picture"] for x in ss) / n, 3)}
        best = {str(n): round(sum(per_try[str(j)]["network_calls_per_picture"] for j in range(n)), 3) for n in range(1, n_max + 1)}
        out[s] = {"per_try": per_try, "best_of_n_network_calls_per_picture": best, "sources": sources}
    return out


def cmd_quality(args):
    import scipy.stats as stats
    import qi_measure as qm
    qm.OUT = resolve(args.run)
    target = qm.OUT / "g06-quality.json"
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
                                                    "colour_iso, hsv_pixels), as paper1_d13_tries.py quality",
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
    out["d13_kid_on_record"] = {"source": str(d13.QUALITY_FILE),
                                "kid_vs_real": json.loads(d13.QUALITY_FILE.read_text())["sets"][d13.NEW_SET]["kid_vs_real"]}
    out["automatic_reads_by_tries_deciding_nothing"] = {
        name: {"source": str(SOURCE_PICK[name] / "summary.json"),
               "by_tries": json.loads((SOURCE_PICK[name] / "summary.json").read_text())["by_tries"]} for name in SETS}
    out["compute"] = compute()
    p12 = json.loads((PICK12_RUN / "summary.json").read_text())
    calls = out["compute"][JOINT_SET]["best_of_n_network_calls_per_picture"]
    out["joint_best_of_12_extra_deciding_nothing"] = {
        "rule": "the registered extra: the joint model given the layout, best of N for N = 1 to 12 by D9's pick, read by the automatic "
                "counters (learned counts, pixel contact) only; network calls per picture beside each N",
        "source": str(PICK12_RUN / "summary.json"), "max_tries": p12.get("max_tries"), "cases": p12.get("cases"),
        "by_tries": {n: {**v, "network_calls_per_picture": calls.get(n)} for n, v in p12["by_tries"].items()},
        "d13_best_of_4_automatic": out["automatic_reads_by_tries_deciding_nothing"][OURS_SET]["by_tries"].get(str(N_TRIES)),
        "d13_best_of_4_calls": out["compute"][OURS_SET]["best_of_n_network_calls_per_picture"][str(N_TRIES)]}
    four = json.loads((PICK_RUN / "summary.json").read_text())["by_tries"]
    out["joint_best_of_12_extra_deciding_nothing"]["best_of_1_to_4_same_as_the_blind_pick"] = all(
        p12["by_tries"][str(n)] == four[str(n)] for n in range(1, N_TRIES + 1))
    out["device"] = str(qm.ps.DEV)
    qm.fc.write_json(target, out)
    print(json.dumps({"kid": {s: out["sets"][s]["kid_vs_real"] for s in SETS},
                      "calls": {s: out["compute"][s]["best_of_n_network_calls_per_picture"] for s in SETS}}), flush=True)


# ---------------------------------------------------------------------------------------------------------------------------------------
# items


def pick_checks(cs):
    """The two sets' picks per case, checked against the pick summaries, every try's record, the picks.json files, the rule and the
    tries."""
    problems = []
    for s in SETS:
        summary = json.loads((SOURCE_PICK[s] / "summary.json").read_text())
        if summary.get("cases") != 626 or summary.get("max_tries") != N_TRIES or summary.get("tries_dir") != str(SOURCE_TRIES[s]):
            problems.append(f"{s} pick summary: cases {summary.get('cases')}, max_tries {summary.get('max_tries')}, "
                            f"tries_dir {summary.get('tries_dir')}")
    kept = json.loads((TRAIN_RUN / "train.json").read_text())["kept"]
    for k in COUNTS:
        for j in range(N_TRIES):
            t = Path(str(TRIES).format(j=j)) / f"count-{k}"
            if t.resolve() != (TRY_RUN / f"given-try{j}-c{k}" / f"count-{k}").resolve():
                problems.append(f"{t} does not resolve to given-try{j}-c{k}")
            s = json.loads(try_summary(JOINT_SET, j, k).read_text())
            g = s.get("g06", {})
            got = {"arm": g.get("arm"), "network": g.get("network"), "layout": g.get("layout"),
                   "mismatches": (g.get("layout_rows") or {}).get("mismatches"),
                   **{kk: s.get(kk) for kk in JOINT_SETTINGS}}
            want = {"arm": "given", "network": kept, "layout": "given", "mismatches": 0, **JOINT_SETTINGS}
            if got != want:
                problems.append(f"given-try{j}-c{k} summary: {got}")
            t = Path(str(D13_TRIES).format(j=j)) / f"count-{k}"
            if t.resolve() != (D13_TRY_RUN / f"d13-try{j}-c{k}" / f"count-{k}").resolve():
                problems.append(f"{t} does not resolve to d13-try{j}-c{k}")
            s = json.loads(try_summary(OURS_SET, j, k).read_text())
            b = s.get("d13", {})
            got = {"arm": b.get("arm"), "checkpoint": s.get("checkpoint"), "layout": b.get("layout"),
                   "mismatches": (b.get("layout_rows") or {}).get("mismatches")}
            if got != {"arm": "d13", "checkpoint": D13_CHECKPOINT, "layout": "given", "mismatches": 0}:
                problems.append(f"d13-try{j}-c{k} summary: {got}")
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
               "rule_for_shared_pictures": "a case where both sets' picked pictures are byte-identical shows one picture; its call "
                                           "counts for both",
               "missing_files": len(missing),
               "control": {"source": str(cy.F08_TRUTH), "pictures": str(cy.F08 / "renders-64" / cy.F08_SET),
                           "touching": sum(c["truth_touching"] for c in ctl), "apart": sum(not c["truth_touching"] for c in ctl),
                           "per_count": {k: sum(c["count"] == k for c in ctl) for k in COUNTS}, "seed": cy.CONTROL_SEED,
                           "drawn_by": "paper1_cy_blind.controls()", "same_as_p1dd": True},
               "sources": {**{x: str(SOURCE_DIR[x]) for x in SETS}, **{f"{x}_tries": str(SOURCE_TRIES[x]) for x in SETS},
                           **{f"{x}_picks": str(SOURCE_PICK[x] / "picks.json") for x in SETS}},
               "pick_checks": {"two_pick_summaries": True, "joint_tries_record_the_kept_snapshot_and_f05_setting": JOINT_SETTINGS,
                               "both_sets_layout_given_zero_mismatches": True, "tries_are_their_sets": True,
                               "each_pick_follows_the_rule": True, "every_picture_byte_identical_to_its_try": True}}
    (folder / "items.json").write_text(json.dumps({"set": "evaluation", "summary": summary, "items": items}, indent=1) + "\n")
    print(json.dumps(summary), flush=True)
    if missing:
        print("missing, first:", missing[:1])
        raise SystemExit(1)


# ---------------------------------------------------------------------------------------------------------------------------------------
# build, lists, recheck: D13's, with this design's seeds, sets and leak words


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
    key_path.write_text(json.dumps({"rule": "EXP-G-06: P1-da's brief (P1-cy contact rule and P1-cx count rules); two sets; a shared "
                                            "picture's call counts for both", "scale": SCALE,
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


def outcome(ours, joint):
    """The registration's outcome lines, in order (claim holds, against, null, inconclusive). ours (D13), joint: {'counts_right',
    'contact'} blind numbers on this sheet."""
    contact_lead = ours["contact"] - joint["contact"]
    counts_lead = ours["counts_right"] - joint["counts_right"]
    checks = {"contact_lead_ours_minus_joint": contact_lead, "counts_lead_ours_minus_joint": counts_lead,
              "claim_contact": contact_lead >= CLAIM_CONTACT_LEAD, "claim_counts": counts_lead >= -CLAIM_COUNTS_FALL,
              "against_counts": -counts_lead > AGAINST_MARGIN, "against_contact": -contact_lead > AGAINST_MARGIN,
              "null_counts": abs(counts_lead) <= NULL_WITHIN, "null_contact": abs(contact_lead) <= NULL_WITHIN}
    if checks["claim_contact"] and checks["claim_counts"]:
        return "claim holds", (f"contact {ours['contact']} against the joint's {joint['contact']} ({contact_lead} above, at least "
                               f"{CLAIM_CONTACT_LEAD}); counts right {ours['counts_right']} against {joint['counts_right']} "
                               f"({counts_lead}, not below -{CLAIM_COUNTS_FALL})"), checks
    if checks["against_counts"] or checks["against_contact"]:
        why = [f"the joint's counts right {joint['counts_right']} more than {AGAINST_MARGIN} above ours {ours['counts_right']}"] \
            if checks["against_counts"] else []
        why += [f"the joint's contact {joint['contact']} more than {AGAINST_MARGIN} above ours {ours['contact']}"] \
            if checks["against_contact"] else []
        return "against", "; ".join(why), checks
    if checks["null_counts"] and checks["null_contact"]:
        return "null", (f"counts right {ours['counts_right']} against {joint['counts_right']} and contact {ours['contact']} against "
                        f"{joint['contact']}, each within {NULL_WITHIN}"), checks
    return "inconclusive", (f"a trade: contact {ours['contact']} against {joint['contact']} ({contact_lead}), counts right "
                            f"{ours['counts_right']} against {joint['counts_right']} ({counts_lead})"), checks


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
    copying = json.loads(COPY_FILE.read_text())
    if any(copying["sets"][s]["pictures"] != str(SOURCE_DIR[s]) or copying["sets"][s]["cases"] != 626 for s in SETS):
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
    o, j = out["sets"][OURS_SET], out["sets"][JOINT_SET]
    word, why, checks = outcome(o, j)
    out["outcome"] = {"word": word, "why": why, "checks": checks,
                      "counts_right": {"ours_d13": o["counts_right"], "joint": j["counts_right"],
                                       "ours_minus_joint": o["counts_right"] - j["counts_right"]},
                      "contact": {"ours_d13": o["contact"], "joint": j["contact"], "ours_minus_joint": o["contact"] - j["contact"]},
                      "bar": {"claim_holds": f"contact (D13) >= contact (joint) + {CLAIM_CONTACT_LEAD} and counts right (D13) >= counts "
                                             f"right (joint) - {CLAIM_COUNTS_FALL}",
                              "against": f"counts right (joint) > counts right (D13) + {AGAINST_MARGIN}, or contact (joint) > contact "
                                         f"(D13) + {AGAINST_MARGIN}",
                              "null": f"|counts right difference| <= {NULL_WITHIN} and |contact difference| <= {NULL_WITHIN}",
                              "inconclusive": "anything else, reported as a trade",
                              "order": "claim holds, against, null, inconclusive (no two can hold together)",
                              "comparison": "D13 best of 4 against the joint model given the same layout, best of 4, the same pick rule, "
                                            "the same try seeds, the same 626 cases, on one sheet; the two differ in the model and its "
                                            "sampler (the correction with the experts against one joint network) as registered",
                              "source": "artifacts/notes/progress/setup/supervisor.md, entry 'EXP-G-06 registered (owner's yes ...)'"},
                      "prediction_deciding_nothing": PREDICTION}
    mc, mn = fc.mcnemar(vec[OURS_SET]["contact"], vec[JOINT_SET]["contact"]), fc.mcnemar(vec[OURS_SET]["counts"], vec[JOINT_SET]["counts"])
    out["paired_deciding_nothing"] = {"a": OURS_SET, "b": JOINT_SET,
                                      "contact": {kk: mc[kk] for kk in ("only_a", "only_b", "p_a_better", "p_b_better")},
                                      "counts_right": {kk: mn[kk] for kk in ("only_a", "only_b", "p_a_better", "p_b_better")}}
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
                                                        "interval_exact": cy.interval(chits, len(ctl))},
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
    out["kid_x1000_deciding_nothing"] = {s: quality["sets"][s]["kid_vs_real"] for s in SETS}
    out["automatic_reads_by_tries_deciding_nothing"] = quality.get("automatic_reads_by_tries_deciding_nothing")
    out["network_calls_deciding_nothing"] = {s: quality["compute"][s]["best_of_n_network_calls_per_picture"] for s in SETS}
    out["joint_best_of_12_extra_deciding_nothing"] = quality.get("joint_best_of_12_extra_deciding_nothing")
    out["copying_deciding_nothing"] = {s: {k: v for k, v in copying["sets"][s].items() if k != "rows"} for s in SETS}
    out["screen_on_record"] = json.loads(SCREEN.read_text()) if SCREEN.is_file() else None
    out["on_record"] = {**ON_RECORD, "picks": {s: str(SOURCE_PICK[s] / "summary.json") for s in SETS},
                        "quality": str(QUALITY_FILE), "copying": str(COPY_FILE)}
    fc.write_json(out_path, out)
    print(json.dumps({k: out[k] for k in ("sets", "outcome", "paired_deciding_nothing", "overlap_agreement")}, indent=1), flush=True)
    print(json.dumps({k: out["control"][k] for k in ("right", "accuracy", "interval_exact", "flagged_lists")}), flush=True)


def selftest():
    """The outcome lines on made-up numbers (no data read): each word reached, and the boundaries."""
    def o(cr, ct):
        return {"counts_right": cr, "contact": ct}
    cases = [((610, 615), (612, 560), "claim holds"), ((605, 600), (610, 590), "claim holds"),
             ((604, 600), (610, 590), "inconclusive"), ((600, 600), (611, 595), "against"), ((600, 600), (605, 611), "against"),
             ((600, 600), (609, 591), "null"), ((600, 600), (591, 609), "null"), ((600, 600), (610, 600), "inconclusive"),
             ((600, 609), (600, 600), "null"), ((620, 600), (600, 600), "inconclusive")]
    bad = [(a, b, w, outcome(o(*a), o(*b))[0]) for a, b, w in cases if outcome(o(*a), o(*b))[0] != w]
    print(json.dumps({"cases": len(cases), "wrong": bad}), flush=True)
    if bad:
        raise SystemExit(1)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)
    for stage in ("copying", "quality", "items", "build", "lists", "recheck", "read"):
        sub.add_parser(stage).add_argument("--run", required=True)
    sub.add_parser("selftest")
    args = ap.parse_args(argv)
    if args.stage == "selftest":
        return selftest()
    {"copying": cmd_copying, "quality": cmd_quality, "items": cmd_items, "build": cmd_build, "lists": cmd_lists,
     "recheck": cmd_recheck, "read": cmd_read}[args.stage](args)


if __name__ == "__main__":
    main()
