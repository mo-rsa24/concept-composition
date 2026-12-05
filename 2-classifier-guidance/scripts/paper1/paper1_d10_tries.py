#!/usr/bin/env python3
"""Paper 1, D10's first part: four tries at late weight 0, picked on counts and contact (artifacts/notes/paper-1-investigation/
review-experiment-designs.md, section 'D10, first part, approved by the owner: four tries at late weight 0, picked on counts and
contact', registered 2026-12-05 07:09 UTC, commit 791782f4). Nothing here changes the design; this file writes down how it is read,
committed before any try of it is drawn and before any reviewer exists.

What is drawn (launch_d10.sh sample; no code of its own here). P1-cz's sampler with the late weight at 0, exactly as D2 drew its 626
(paper1_d2_late_weight.py sample --late-weight 0 sample --mode b442-look-undo-both, code unchanged since D2's draw at a390907b):
  identity   try 0 re-drawn on the first IDENTITY_CASES (128) cases of each count, one batch of 128 as D2 drew (split.json evaluation,
             touching, sorted, --limit 128; the supervisor's identity on supervisor.md, set before any try was drawn)
             into paper1-d10-tries-626-b/identity-try0-c<k>, then paper1_look_undo.py same-bytes against D2's saved 626
             (paper1-d2-late-weight-626/rows-c<k>); any difference stops the job before the tries.
  tries      j = 1, 2, 3 on every case of count k from P1-cv's seeds (case seed + 1,000,000 j, in seed order), into
             paper1-d10-tries-626-b/try<j>-c<k>, so each picture is saved as <seed + 1,000,000 j>.png.
  try 0      D2's 626 pictures: paper1-d10-tries-626-b/tries/try-0/count-<k> links to paper1-d2-late-weight-626/rows-c<k>/count-<k>;
             tries/try-<j>/count-<k> links to try<j>-c<k>/count-<k>.
The pick (launch_d10.sh pick): paper1_d9_pick.py pick, unchanged (commit feb80ea2), over paper1-d10-tries-626-b/tries/try-{j}, four
tries, into paper1-d10-pick (both/best-of-<N>, picks.json, summary.json).

The two sets (the same 626 evaluation touching cases, the same pick rule over four tries, only the late weight differs):
  late_weight_0_four_tries            paper1-d10-pick/both/best-of-4 (new)
  late_weight_1_four_tries_reference  paper1-d9-pick/both/best-of-4 (D9's picked pictures over P1-cv's P1-ct tries; the reference)
  A case whose two picked pictures are byte-identical would show once, as row same_picture_both_sets with both sets, its one call
  counting for both; the samplers differ, so none is expected.

quality (GPU, before any call; deciding only through the KID line of the bar): on each set's 626 picked pictures, read in one run of
investigation/qi_measure.py's code unchanged, with its case set at the 626 evaluation touching cases and real = the 728 held-out joint
renders weighted to the evaluation's count mix:
  KID          qi_measure.kid_pair(set, 'real'): KID x 1000 (DINOv2 ViT-B/14 class token, cubic kernel) and its 2,000-sample bootstrap
               95 percent interval, as P1-cz's and D2's reads.
  also         learned counts right and pixel contact (counts_contact), ghost share (ghost_split's faint_patch_rate), isolated-object
               and all-pixel colour against real (median saturation and value per colour, W1 per channel), as screen_reads; and
               network calls per picture for best of 1 to 4 for both samplers from every try's logged summary.json
               (expert_calls_per_picture + delta_calls_per_picture, weighted by cases, as paper1_cx_blind.compute), beside the joint
               model's best of 5 on record (332.665). All deciding nothing except KID.
  Writes paper1-d10-quality/d10-quality.json; refuses to overwrite.

items, build, lists, recheck: D9's blind sheet (paper1_d9_blind.py, commit c9f66ebd) with these two sets: P1-da's brief word for word
(counts and P1-cy's strict contact rule), 8x nearest neighbour to 512 x 512, P1-dd's 60 renderer-known controls, fresh letter-only
names (SHUFFLE_SEED 1360, assignment by random.Random(1361)) checked against every earlier sheet's key.json, N_LISTS = 14 lists of 93
or 94 (1,312 pictures: 626 + 626 + 60) dealt as D9's from LIST_SEED 1364, overlap lists o1 and o2 (10 percent of the set pictures and
of the controls, OVERLAP_SEED 1362): 16 reviewer lists. 1363 draws nothing. Seeds 1360 to 1364 are used by no earlier sheet (P1-dd 1320
to 1324, D2 1340 to 1344, D9 1350 to 1354). The leak check searches sheet/ and calls/ for row and set names, source paths, file names
(each picked copy and the try it came from), case and try seeds, and source folder names; any hit exits 1.
  items checks, each a stop: each set holds the 626 split names per count; paper1-d10-pick/summary.json says 626 cases, 4 tries and
  this tries folder; the identity's same-bytes.json says identical on 128 of 128 per count against D2's rows; tries/try-0 resolves to
  D2's rows; per case, each set's picked try follows the rule on its own picks.json, and each picked picture is byte-identical to the
  try it names.

read (the bar, review-experiment-designs.md D10 first part, fixed here before any call; new = late weight 0, ref = the reference):
  call       each picture's call is its own list's reviewer's; overlap calls only for agreement and their lists' control accuracy;
             malformed or missing calls stop the read, as D9's.
  contact    touching == yes.   counts right   (red_count, blue_count) == (k, k).
  KID        from paper1-d10-quality/d10-quality.json (both sets' kid_x1000 and ci95_x1000).
  outcome, in this order:
    fail          contact (new) below FAIL_CONTACT_BELOW (590), or counts right (new) more than FAIL_COUNTS_FALL (15) below ref's
    pass          counts right (new) not more than PASS_COUNTS_FALL (10) below ref's, contact (new) at least PASS_CONTACT_MIN (600)
                  and not more than PASS_CONTACT_FALL (12) below ref's, and KID (new) at most KID_PASS_FACTOR (0.8) x KID (ref) with
                  the 95 percent intervals apart (new upper bound below ref lower bound), as D2's screen code reads that phrase
    null on quality   KID (new) more than NULL_KID_FACTOR (0.9) x KID (ref): KID less than 10 percent below
    inconclusive  anything else, reported as a trade with every number
  Deciding nothing: exact McNemar on contact and on counts right, both ways; per count; calibration controls overall, by truth and
  per list (a list below 0.85 flagged); overlap agreement; the pixel contact rule against the calls; the numbers on record.
  Writes blind-read.json; refuses to overwrite.

  bash launch_d10.sh sample | pick | quality | sheet
  python paper1_d10_tries.py recheck --run paper1-d10-blind-626
  python paper1_d10_tries.py read --run paper1-d10-blind-626
"""
import argparse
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
import paper1_d9_blind as d9  # noqa: E402
import paper1_sheets as sh  # noqa: E402

ROOT = sh.PAPER1_ROOT
D2_RUN = ROOT / "paper1-d2-late-weight-626"            # try 0: D2's 626 at late weight 0
TRY_RUN = ROOT / "paper1-d10-tries-626-b"
TRIES = TRY_RUN / "tries" / "try-{j}"
PICK_RUN = ROOT / "paper1-d10-pick"
NEW = PICK_RUN / "both" / "best-of-4"
REF_RUN = ROOT / "paper1-d9-pick"
REF = REF_RUN / "both" / "best-of-4"
REF_TRIES = ROOT / "paper1-p1cv-626" / "tries" / "try-{j}"
QUALITY_RUN = ROOT / "paper1-d10-quality"
QUALITY_FILE = QUALITY_RUN / "d10-quality.json"
P1DD = ROOT / "paper1-p1dd-blind-626"
N_TRIES = 4
TRY_OFFSET = 1_000_000          # try j of case seed s is saved as s + 1,000,000 j
IDENTITY_CASES = 128            # the identity: try 0 re-drawn on the first 128 cases of each count, one batch of 128 as D2 drew
NEW_SET, REF_SET, SAME_ROW, CTL = "late_weight_0_four_tries", "late_weight_1_four_tries_reference", "same_picture_both_sets", cy.CTL
SETS = (NEW_SET, REF_SET)
ROWS = (NEW_SET, REF_SET, SAME_ROW)
SOURCE_DIR = {NEW_SET: NEW, REF_SET: REF}
SOURCE_TRIES = {NEW_SET: TRIES, REF_SET: REF_TRIES}
SOURCE_PICKS = {NEW_SET: PICK_RUN / "picks.json", REF_SET: REF_RUN / "picks.json"}
COUNTS = cx.COUNTS
SCALE = da.SCALE                # 8: 64 x 64 shown at 512 x 512, nearest neighbour
SHUFFLE_SEED, OVERLAP_SEED, LIST_SEED = 1360, 1362, 1364
N_LISTS = 14                    # 1,312 pictures (626 + 626 + 60), 93 or 94 per list; with o1 and o2, 16 reviewer lists
OVERLAP_PERCENT = da.OVERLAP_PERCENT
NUMBERS = da.NUMBERS
CONTROL_FLAG = da.CONTROL_FLAG  # 0.85
# the bar (review-experiment-designs.md, D10 first part, blind round), fixed before any call
PASS_COUNTS_FALL = 10           # pass: counts right (new) not more than 10 below the reference's
PASS_CONTACT_MIN = 600          # pass: contact (new) at least 600
PASS_CONTACT_FALL = 12          # pass: contact (new) not more than 12 below the reference's
KID_PASS_FACTOR = 0.8           # pass: KID (new) at least 20 percent below the reference's ...
                                # ... with the 95 percent intervals apart: new upper bound < reference lower bound
FAIL_CONTACT_BELOW = 590        # fail: contact (new) below 590
FAIL_COUNTS_FALL = 15           # fail: counts right (new) more than 15 below the reference's
NULL_KID_FACTOR = 0.9           # null on quality: KID (new) less than 10 percent below the reference's (new > 0.9 x ref)
PREDICTION = ("counts right 585 to 595 (reference 592), contact 605 to 618 (reference 622), KID 30 to 45 percent below the "
              "reference's, body colour at real pictures' level; a pass is likely (0.6); a surprise would be contact below 600")
JOINT_BEST5_CALLS = 332.665     # the joint model's best of 5, network calls per picture on record (paper1_da_blind)
BLIND_ON_RECORD = {REF_SET: {"counts_right_d9_sheet": 592, "contact_strict_d9_sheet": 622,
                             "source": str(ROOT / "paper1-d9-blind-626" / "blind-read.json")},
                   "late_weight_0_single_try_d2_sheet": {"counts_right": 512, "contact_strict": 534,
                                                        "source": str(ROOT / "paper1-d2-blind-626" / "blind-read.json")}}
SOURCE_NAMES = tuple(dict.fromkeys(
    d9.SOURCE_NAMES
    + ("paper1-d10-tries-626-b", "paper1-d10-tries-626", "paper1-d10-pick", "paper1-d10-quality", "paper1-d9-pick", "paper1-d2-late-weight-626",
       "paper1-p1cv-626", "d2", "d9", "d2_w0", "late-weight", "late_weight", "lw0", "lw1", "reference", "rows-c1", "rows-c2",
       "rows-c3", "try1-c1", "try1-c2", "try1-c3", "try2-c1", "try2-c2", "try2-c3", "try3-c1", "try3-c2", "try3-c3")))
BRIEF = da.BRIEF
resolve = cy.resolve


def try_path(tries, k, s, j):
    return Path(str(tries).format(j=j)) / f"count-{k}" / f"{s + TRY_OFFSET * j:06d}.png"


# ---------------------------------------------------------------------------------------------------------------------------------------
# quality


def compute():
    """Network calls per picture for best of 1 to 4, both samplers, from every try's logged summary.json, weighted by cases."""
    logs = {NEW_SET: lambda j, k: (D2_RUN / f"rows-c{k}" if j == 0 else TRY_RUN / f"try{j}-c{k}") / "summary.json",
            REF_SET: lambda j, k: (ROOT / "paper1-p1cu-626" / f"rows-c{k}" if j == 0 else ROOT / "paper1-p1cv-626" / f"try{j}-c{k}")
            / "summary.json"}
    out = {"rule": "per try: expert_calls_per_picture + delta_calls_per_picture per count, weighted by cases (paper1_cx_blind.compute); "
                   "best of N draws all N tries, so its calls are the sum over tries 0 to N-1",
           "joint_best_of_5_on_record": JOINT_BEST5_CALLS}
    for name, log in logs.items():
        per_try, sources = {}, []
        for j in range(N_TRIES):
            ss = [json.loads(log(j, k).read_text()) for k in COUNTS]
            sources += [str(log(j, k)) for k in COUNTS]
            n = sum(s["cases"] for s in ss)
            per_try[str(j)] = {"cases": n,
                               "network_calls_per_picture": round(sum(s["cases"] * (s["expert_calls_per_picture"]
                                                                                    + s["delta_calls_per_picture"]) for s in ss) / n, 3),
                               "evaluations_per_picture": round(sum(s["cases"] * s["evaluations_per_picture"] for s in ss) / n, 3)}
        best = {str(n): round(sum(per_try[str(j)]["network_calls_per_picture"] for j in range(n)), 3) for n in range(1, N_TRIES + 1)}
        out[name] = {"per_try": per_try, "best_of_n_network_calls_per_picture": best,
                     "best_of_4_over_joint_best_of_5": round(best[str(N_TRIES)] / JOINT_BEST5_CALLS, 3), "sources": sources}
    return out


def cmd_quality(args):
    import scipy.stats as stats
    import qi_measure as qm
    qm.OUT = resolve(args.run)
    target = qm.OUT / "d10-quality.json"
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
                                                    "colour_iso, hsv_pixels), as screen_reads without the classifier",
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
    out["kid_intervals_apart_new_below"] = kn["ci95_x1000"][1] < kr["ci95_x1000"][0]
    out["compute"] = compute()
    out["device"] = str(qm.ps.DEV)
    qm.fc.write_json(target, out)
    print(json.dumps({k: out[k] for k in ("kid_new_over_reference", "kid_intervals_apart_new_below")}), flush=True)


# ---------------------------------------------------------------------------------------------------------------------------------------
# items


def pick_checks(cs):
    """Both sets' picks per case, checked against the D10 pick summary, the identity, both picks.json files, the rule and the tries."""
    problems = []
    summary = json.loads((PICK_RUN / "summary.json").read_text())
    if summary.get("cases") != 626 or summary.get("max_tries") != N_TRIES or summary.get("tries_dir") != str(TRIES):
        problems.append(f"D10 pick summary: cases {summary.get('cases')}, max_tries {summary.get('max_tries')}, "
                        f"tries_dir {summary.get('tries_dir')}")
    for k in COUNTS:
        sb = TRY_RUN / f"identity-try0-c{k}-same" / "same-bytes.json"
        r = json.loads(sb.read_text()) if sb.is_file() else {}
        if not r.get("identical") or r.get("pictures") != IDENTITY_CASES or r.get("b") != str(D2_RUN / f"rows-c{k}"):
            problems.append(f"identity count {k}: {sb} says identical {r.get('identical')}, pictures {r.get('pictures')}, b {r.get('b')}")
        t0 = Path(str(TRIES).format(j=0)) / f"count-{k}"
        if t0.resolve() != (D2_RUN / f"rows-c{k}" / f"count-{k}").resolve():
            problems.append(f"{t0} does not resolve to D2's rows-c{k}")
    if problems:
        raise SystemExit("; ".join(problems))
    picks = {s: {(p["count"], p["seed"]): p for p in json.loads(SOURCE_PICKS[s].read_text())} for s in SETS}
    if any(sorted(v) != sorted(cs) for v in picks.values()):
        raise SystemExit(f"picks.json cover: " + ", ".join(f"{s} {len(v)}" for s, v in picks.items()) + f", split {len(cs)}")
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
            if path.read_bytes() != try_path(SOURCE_TRIES[x], k, s, j).read_bytes():
                bad.append(f"{x} count {k} seed {s}: the picked picture differs from try {j}")
            entry[x] = {"try": j, "path": str(path), "try_path": str(try_path(SOURCE_TRIES[x], k, s, j)),
                        "try_seed": s + TRY_OFFSET * j}
        entry["same_bytes"] = Path(entry[NEW_SET]["path"]).read_bytes() == Path(entry[REF_SET]["path"]).read_bytes()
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
        if p["same_bytes"]:
            items.append({"row": SAME_ROW, "sets": list(SETS), **base, "path": p[NEW_SET]["path"], "also_path": p[REF_SET]["path"],
                          "try": p[NEW_SET]["try"], "try_seed": p[NEW_SET]["try_seed"], "try_path": p[NEW_SET]["try_path"]})
        else:
            for x in SETS:
                items.append({"row": x, "sets": [x], **base, "path": p[x]["path"], "try": p[x]["try"], "try_seed": p[x]["try_seed"],
                              "try_path": p[x]["try_path"]})
    ctl = cy.controls()
    dd_ctl = sorted(it["path"] for it in json.loads((P1DD / "items.json").read_text())["items"] if it["row"] == CTL)
    if sorted(c["path"] for c in ctl) != dd_ctl:
        raise SystemExit("the 60 controls differ from P1-dd's")
    items += ctl
    missing = [it["path"] for it in items if not Path(it["path"]).is_file()]
    summary = {"items": len(items), **{r: sum(it["row"] == r for it in items) for r in ROWS}, CTL: len(ctl), "cases": len(cs),
               "cases_same_picture": sum(p["same_bytes"] for p in picks.values()),
               "picked_try_histogram": {x: {str(j): sum(p[x]["try"] == j for p in picks.values()) for j in range(N_TRIES)} for x in SETS},
               "rule_for_shared_pictures": "a case whose two picked pictures are byte-identical shows one picture; its call counts for "
                                           "both sets",
               "controls_same_as_p1dd": True, "missing_files": len(missing),
               "control": {"source": str(cy.F08_TRUTH), "pictures": str(cy.F08 / "renders-64" / cy.F08_SET),
                           "touching": sum(c["truth_touching"] for c in ctl), "apart": sum(not c["truth_touching"] for c in ctl),
                           "per_count": {k: sum(c["count"] == k for c in ctl) for k in COUNTS}, "seed": cy.CONTROL_SEED,
                           "drawn_by": "paper1_cy_blind.controls()"},
               "sources": {NEW_SET: str(NEW), REF_SET: str(REF), "new_tries": str(TRIES), "reference_tries": str(REF_TRIES),
                           "new_picks": str(SOURCE_PICKS[NEW_SET]), "reference_picks": str(SOURCE_PICKS[REF_SET])},
               "pick_checks": {"d10_pick_summary": True, "identity_128_of_128_per_count_against_d2": True, "try0_is_d2": True,
                               "each_pick_follows_the_rule": True, "every_picture_byte_identical_to_its_try": True}}
    (folder / "items.json").write_text(json.dumps({"set": "evaluation", "summary": summary, "items": items}, indent=1) + "\n")
    print(json.dumps(summary), flush=True)
    if missing:
        print("missing, first:", missing[:1])
        raise SystemExit(1)


# ---------------------------------------------------------------------------------------------------------------------------------------
# build, lists, recheck: D9's, with this design's seeds, list count and leak words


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
    key_path.write_text(json.dumps({"rule": "D10 first part: P1-da's brief (P1-cy contact rule and P1-cx count rules); a shared "
                                            "picture's call counts for both sets", "scale": SCALE, "shuffle_seed": SHUFFLE_SEED,
                                    "key": key}, indent=1) + "\n")
    print(json.dumps({"pictures": len(key), "sheet": str(sheet), "key": str(key_path), "size": 64 * SCALE,
                      "names_checked_against_earlier_sheets": True}), flush=True)


def leak_patterns(key):
    pats = da.leak_patterns(key)    # paper1_sheets patterns (rows, paths, files, seeds), each try's path, file and seed
    for e in key:
        if "also_path" in e:
            pats[f"path {e['also_path']}"] = re.compile(re.escape(e["also_path"]))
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
           "brief_is_p1da_brief_word_for_word": (folder / "calls" / "reviewer-brief.md").read_text() == BRIEF.format(folder=folder,
                                                                                                                  root=ROOT)}
    out_path.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "source_names"}), flush=True)
    bad = (sheet_hits or calls_hits or csv_in_calls or not out["every_picture_once"] or not out["list_files_match_lists_json"]
           or not out["brief_is_p1da_brief_word_for_word"])
    raise SystemExit(1 if bad else 0)


# ---------------------------------------------------------------------------------------------------------------------------------------
# read


def outcome(new, ref, kid_new, kid_ref):
    """The design's outcome lines, in the registered order. new, ref: {'counts_right', 'contact'} blind numbers; kid_*: qi_measure's
    {'kid_x1000', 'ci95_x1000'}."""
    counts_fall = ref["counts_right"] - new["counts_right"]
    contact_fall = ref["contact"] - new["contact"]
    kn, (lo_n, hi_n) = kid_new["kid_x1000"], kid_new["ci95_x1000"]
    kr, (lo_r, hi_r) = kid_ref["kid_x1000"], kid_ref["ci95_x1000"]
    checks = {"counts_fall": counts_fall, "contact_fall": contact_fall, "contact_new": new["contact"],
              "kid_new_over_reference": round(kn / kr, 4) if kr > 0 else None,
              "kid_intervals_apart_new_below": hi_n < lo_r,
              "pass_counts": counts_fall <= PASS_COUNTS_FALL,
              "pass_contact": new["contact"] >= PASS_CONTACT_MIN and contact_fall <= PASS_CONTACT_FALL,
              "pass_kid": kr > 0 and kn <= KID_PASS_FACTOR * kr and hi_n < lo_r,
              "fail_contact": new["contact"] < FAIL_CONTACT_BELOW, "fail_counts": counts_fall > FAIL_COUNTS_FALL,
              "null_kid": kn > NULL_KID_FACTOR * kr}
    if checks["fail_contact"] or checks["fail_counts"]:
        why = [f"contact {new['contact']} below {FAIL_CONTACT_BELOW}"] if checks["fail_contact"] else []
        why += [f"counts right {counts_fall} below the reference's, more than {FAIL_COUNTS_FALL}"] if checks["fail_counts"] else []
        return "fail", "; ".join(why), checks
    if checks["pass_counts"] and checks["pass_contact"] and checks["pass_kid"]:
        return "pass", (f"counts right {counts_fall} below the reference's (at most {PASS_COUNTS_FALL}), contact {new['contact']} "
                        f"(at least {PASS_CONTACT_MIN}, {contact_fall} below the reference's, at most {PASS_CONTACT_FALL}), KID "
                        f"{kn} against {kr} ({checks['kid_new_over_reference']} of it, at most {KID_PASS_FACTOR}), intervals apart"), checks
    if checks["null_kid"]:
        return "null on quality", f"KID {kn} against the reference's {kr}: less than 10 percent below", checks
    return "inconclusive", ("a trade: counts right fall {cf}, contact {c} (fall {tf}), KID {kn} against {kr} ({q} of it), intervals "
                            "apart {a}").format(cf=counts_fall, c=new["contact"], tf=contact_fall, kn=kn, kr=kr,
                                                q=checks["kid_new_over_reference"], a=checks["kid_intervals_apart_new_below"]), checks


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
    key = json.loads((folder / "key.json").read_text())["key"]
    assignment = json.loads((folder / "lists.json").read_text())["assignment"]
    by_list, problems = {}, []
    for name, pictures in assignment.items():
        path = folder / "calls" / f"calls-{name}.csv"
        if not path.is_file():
            problems.append(f"{path.name} missing")
            continue
        rows = da.read_csv(path)
        got = [r["picture"] for r in rows]
        if sorted(got) != sorted(pictures) or len(set(got)) != len(got):
            problems.append(f"{path.name}: pictures differ from {name}.txt ({len(got)} rows, {len(pictures)} listed)")
        bad = [r["picture"] for r in rows if not da.well_formed(r)]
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
                        "by both sets counts for both; overlap calls for agreement and their lists' control accuracy only", "sets": {}}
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
    m_contact = fc.mcnemar(vec[NEW_SET]["contact"], vec[REF_SET]["contact"])
    m_counts = fc.mcnemar(vec[NEW_SET]["counts"], vec[REF_SET]["counts"])
    n, r = out["sets"][NEW_SET], out["sets"][REF_SET]
    word, why, checks = outcome(n, r, kid[NEW_SET], kid[REF_SET])
    out["outcome"] = {"word": word, "why": why, "checks": checks,
                      "contact": {"new": n["contact"], "reference": r["contact"], "fall": r["contact"] - n["contact"]},
                      "counts_right": {"new": n["counts_right"], "reference": r["counts_right"],
                                       "fall": r["counts_right"] - n["counts_right"]},
                      "kid_x1000": {NEW_SET: kid[NEW_SET], REF_SET: kid[REF_SET], "source": str(QUALITY_FILE)},
                      "bar": {"fail": f"contact (new) < {FAIL_CONTACT_BELOW}, or counts right fall > {FAIL_COUNTS_FALL}",
                              "pass": f"counts right fall <= {PASS_COUNTS_FALL}; contact (new) >= {PASS_CONTACT_MIN} and contact fall <= "
                                      f"{PASS_CONTACT_FALL}; KID (new) <= {KID_PASS_FACTOR} x KID (reference) and new upper 95% bound "
                                      f"< reference lower bound",
                              "null_on_quality": f"KID (new) > {NULL_KID_FACTOR} x KID (reference): less than 10 percent below",
                              "inconclusive": "anything else, reported as a trade",
                              "order": "fail, pass, null on quality, inconclusive",
                              "source": "artifacts/notes/paper-1-investigation/review-experiment-designs.md, D10 first part "
                                        "(commit 791782f4)"},
                      "prediction_deciding_nothing": PREDICTION}
    out["mcnemar_deciding_nothing"] = {
        "contact": {"only_new": m_contact["only_a"], "only_reference": m_contact["only_b"], "p_new_better": m_contact["p_a_better"],
                    "p_reference_better": m_contact["p_b_better"]},
        "counts_right": {"only_new": m_counts["only_a"], "only_reference": m_counts["only_b"], "p_new_better": m_counts["p_a_better"],
                         "p_reference_better": m_counts["p_b_better"]}}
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
    out["on_record"] = {"blind_earlier_sheets": BLIND_ON_RECORD, "pick_summary": str(PICK_RUN / "summary.json"),
                        "quality": str(QUALITY_FILE)}
    fc.write_json(out_path, out)
    print(json.dumps({k: out[k] for k in ("sets", "outcome", "mcnemar_deciding_nothing", "overlap_agreement")}, indent=1), flush=True)
    print(json.dumps({k: out["control"][k] for k in ("right", "accuracy", "interval_exact", "flagged_lists")}), flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)
    for stage in ("quality", "items", "build", "lists", "recheck", "read"):
        sub.add_parser(stage).add_argument("--run", required=True)
    args = ap.parse_args(argv)
    {"quality": cmd_quality, "items": cmd_items, "build": cmd_build, "lists": cmd_lists, "recheck": cmd_recheck,
     "read": cmd_read}[args.stage](args)


if __name__ == "__main__":
    main()
