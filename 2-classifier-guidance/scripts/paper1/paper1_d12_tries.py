#!/usr/bin/env python3
"""Paper 1, D12: late autoguidance inside the four-try pick at late weight 0 (artifacts/notes/paper-1-investigation/
review-experiment-designs.md, section 'D12: late autoguidance inside the four-try pick at late weight 0', registered 2026-12-05
12:50 UTC, design commit a51c4eff). Nothing here changes the design; this file writes down how it is read, committed before any pick,
KID or sheet of D12 exists and before any reviewer exists.

What is drawn (launch_d12.sh sample, commit 2d924c69; the sampler is paper1_d12_autoguide.py): D10's first part's sampler (late
weight 0, D2's) with P1-dk's autoguidance (placement a, w 1.5, steps 23 to 31, commit 249b5859), settings unchanged:
  identities  on the first IDENTITY_CASES (128) cases of each count, one batch of 128 as D2 and D10 drew, each checked with
              paper1_look_undo.py same-bytes against D10's try 0 (D2's paper1-d2-late-weight-626/rows-c<k>); a difference stops the
              job before any try:
                identity-w1-c<k>    the design's identity: autoguidance weight 1 on steps 23-31 (guides evaluated, torch.lerp at 1)
                identity-none-c<k>  the empty window (w 1.5, no step guided), as P1-dm's identity
  tries       j = 0, 1, 2, 3 on every case of count k, try 0 from the case seeds in D2's batch layout, tries 1 to 3 from P1-cv's seeds
              (case seed + 1,000,000 j, in seed order), as D10's: paper1-d12-tries-626/try<j>-c<k>, each picture <seed + 1,000,000 j>.png;
              tries/try-<j>/count-<k> links to try<j>-c<k>/count-<k>.
The pick (launch_d12.sh pick): paper1_d9_pick.py pick, unchanged (commit feb80ea2), over paper1-d12-tries-626/tries/try-{j}, four
tries, into paper1-d12-pick (both/best-of-<N>, picks.json, summary.json), as D10 picked.

The two sets (the same 626 evaluation touching cases, the same pick rule over four tries at late weight 0, only autoguidance differs):
  autoguidance_four_tries                paper1-d12-pick/both/best-of-4 (new)
  no_autoguidance_four_tries_reference   paper1-d10-pick/both/best-of-4 (D10's first part's picked pictures; the reference)
  A case whose two picked pictures are byte-identical shows once, as row same_picture_both_sets, its call counting for both.
A third row on the sheet, deciding nothing (the design's 'also read'): real_scenes, REAL_PER_COUNT real renders per count (134, 236,
256: the evaluation's count mix, 626 in all) drawn by random.Random(REAL_SEED = 1383) from the touching joint pack
(paper1-pack-joint4-touching/s1/count-<k>, sorted), each with its scene file's materials and colour counts (qi_measure.joint_scene),
so the metal answer is set beside the same answer on 626 real scenes and checked against scenes whose materials are known.

quality (GPU, before any call; deciding only through the KID line of the bar): on each set's 626 picked pictures, read in one run of
investigation/qi_measure.py's code unchanged, as paper1_d10_tries.py quality: KID x 1000 against the 728 held-out joint renders
(weighted to the evaluation's count mix) with its 2,000-sample bootstrap 95 percent interval; also counts right and pixel contact,
ghost share, isolated-object and all-pixel colour against real (body saturation and brightness), network calls per picture for best of
1 to 4 from every try's summary.json, and best of 1, 2 and 3 by the automatic reads (both pick summaries' by_tries). Deciding nothing
except KID. Writes paper1-d12-quality/d12-quality.json; refuses to overwrite.

items, build, lists, recheck: D10's sheet (paper1_d10_tries.py, commit ca2c5838) with these sets, P1-da's brief with one added answer
per picture (metal: yes or no, whether any object looks like shiny metal; the design's 'also read'), 8x nearest neighbour to 512 x 512,
P1-dd's 60 renderer-known controls, fresh letter-only names (SHUFFLE_SEED 1380, assignment by random.Random(1381)) checked against every
earlier sheet's key.json, N_LISTS = 14 lists of 138 or 139 (1,938 pictures: 626 + 626 + 626 real + 60) dealt as D10's from LIST_SEED
1384, overlap lists o1 and o2 (10 percent of the non-control pictures and of the controls, OVERLAP_SEED 1382): 16 reviewer lists.
Seeds 1380 to 1384 are used by no earlier sheet (D10 1360 to 1364, P1-dm 1370 to 1374). The leak check searches sheet/ and calls/ for
row and set names, source paths, file names (each picked copy and the try it came from), case, try and scene numbers, and source folder
names; any hit exits 1.
  items checks, each a stop: each set holds the 626 split names per count; paper1-d12-pick/summary.json says 626 cases, 4 tries and
  this tries folder, and D10's pick its own; both identities' same-bytes.json say identical on 128 of 128 per count against D2's rows;
  every D12 try's summary.json records late weight 0, placement a, w 1.5, steps 23-31; tries/try-<j> resolves to D12's own tries; per
  case, each set's picked try follows the rule on its own picks.json, and each picked picture is byte-identical to the try it names.

read (the bar, review-experiment-designs.md D12, fixed here before any call; new = autoguidance, ref = D10's first part, both called
on this one sheet):
  call       each picture's call is its own list's reviewer's; overlap calls only for agreement and their lists' control accuracy;
             malformed or missing calls (metal included) stop the read, as D10's.
  contact    touching == yes.   counts right   (red_count, blue_count) == (k, k).
  KID        from paper1-d12-quality/d12-quality.json (both sets' kid_x1000 and ci95_x1000).
  outcome, in this order:
    fail          counts right (new) more than FAIL_COUNTS_FALL (10) below ref's, or contact (new) below FAIL_CONTACT_BELOW (595)
    pass          counts right (new) not more than PASS_COUNTS_FALL (5) below ref's, contact (new) at least PASS_CONTACT_MIN (600)
                  and not more than PASS_CONTACT_FALL (8) below ref's, and KID (new) at most KID_PASS_FACTOR (0.75) x KID (ref) with
                  the 95 percent intervals apart (new upper bound below ref lower bound)
    null on quality   KID (new) more than NULL_KID_FACTOR (0.9) x KID (ref): KID less than 10 percent below
    inconclusive  anything else, reported as a trade with every number
  Deciding nothing: the metal answer's share per set and on the real scenes, and against the scene files on the real scenes and the
  controls; exact McNemar on contact and on counts right, both ways; per count; calibration controls overall, by truth and per list (a
  list below 0.85 flagged); the real scenes' count and contact calls against their scene files; overlap agreement; the pixel contact
  rule against the calls; the numbers on record. Writes blind-read.json; refuses to overwrite.

  bash launch_d12.sh sample | pick | quality | sheet
  python paper1_d12_tries.py read --run paper1-d12-blind-626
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
import paper1_d9_blind as d9  # noqa: E402
import paper1_d10_tries as d10  # noqa: E402
import paper1_sheets as sh  # noqa: E402

ROOT = sh.PAPER1_ROOT
D2_RUN = ROOT / "paper1-d2-late-weight-626"            # D10's try 0: D2's 626 at late weight 0 (the identities' reference)
TRY_RUN = ROOT / "paper1-d12-tries-626"
TRIES = TRY_RUN / "tries" / "try-{j}"
PICK_RUN = ROOT / "paper1-d12-pick"
NEW = PICK_RUN / "both" / "best-of-4"
REF_TRY_RUN = ROOT / "paper1-d10-tries-626-b"
REF_TRIES = REF_TRY_RUN / "tries" / "try-{j}"
REF_RUN = ROOT / "paper1-d10-pick"
REF = REF_RUN / "both" / "best-of-4"
QUALITY_RUN = ROOT / "paper1-d12-quality"
QUALITY_FILE = QUALITY_RUN / "d12-quality.json"
REF_QUALITY_FILE = ROOT / "paper1-d10-quality" / "d10-quality.json"
REF_BLIND = ROOT / "paper1-d10-blind-626" / "blind-read.json"
P1DD = ROOT / "paper1-p1dd-blind-626"
REAL_PACK = ROOT / "paper1-pack-joint4-touching" / "s1"
N_TRIES = 4
TRY_OFFSET = 1_000_000          # try j of case seed s is saved as s + 1,000,000 j
IDENTITY_CASES = 128            # the identities: the first 128 cases of each count, one batch of 128 as D2 and D10 drew
IDENTITIES = ("identity-w1", "identity-none")
AUTOGUIDANCE = {"late_weight": 0.0, "placement": "a", "guide_weight": 1.5, "guide_steps": "23-31"}
NEW_SET, REF_SET = "autoguidance_four_tries", "no_autoguidance_four_tries_reference"
SAME_ROW, REAL_ROW, CTL = "same_picture_both_sets", "real_scenes", cy.CTL
SETS = (NEW_SET, REF_SET)
ROWS = (NEW_SET, REF_SET, SAME_ROW, REAL_ROW)
SOURCE_DIR = {NEW_SET: NEW, REF_SET: REF}
SOURCE_TRIES = {NEW_SET: TRIES, REF_SET: REF_TRIES}
SOURCE_PICKS = {NEW_SET: PICK_RUN / "picks.json", REF_SET: REF_RUN / "picks.json"}
COUNTS = cx.COUNTS
SCALE = da.SCALE                # 8: 64 x 64 shown at 512 x 512, nearest neighbour
SHUFFLE_SEED, OVERLAP_SEED, REAL_SEED, LIST_SEED = 1380, 1382, 1383, 1384
N_LISTS = 14                    # 1,938 pictures (626 + 626 + 626 + 60), 138 or 139 per list; with o1 and o2, 16 reviewer lists
OVERLAP_PERCENT = da.OVERLAP_PERCENT
NUMBERS = da.NUMBERS
YESNO = da.YESNO + ("metal",)
FIELDS = NUMBERS + YESNO
CONTROL_FLAG = da.CONTROL_FLAG  # 0.85
# the bar (review-experiment-designs.md, D12, blind round), fixed before any call
PASS_COUNTS_FALL = 5            # pass: counts right (new) not more than 5 below the reference's
PASS_CONTACT_MIN = 600          # pass: contact (new) at least 600
PASS_CONTACT_FALL = 8           # pass: contact (new) not more than 8 below the reference's
KID_PASS_FACTOR = 0.75          # pass: KID (new) at least 25 percent below the reference's ...
                                # ... with the 95 percent intervals apart: new upper bound < reference lower bound
FAIL_COUNTS_FALL = 10           # fail: counts right (new) more than 10 below the reference's
FAIL_CONTACT_BELOW = 595        # fail: contact (new) below 595
NULL_KID_FACTOR = 0.9           # null on quality: KID (new) less than 10 percent below the reference's (new > 0.9 x ref)
PREDICTION = ("counts right 586 to 594, contact 603 to 612, KID 250 to 320 against 402 (20 to 38 percent below); a pass has a 0.45 "
              "chance; a surprise would be no fall in KID, which would mean the earlier gain was repair of the late second "
              "application's damage and nothing more")
BLIND_ON_RECORD = {REF_SET: {"counts_right_d10_sheet": 593, "contact_strict_d10_sheet": 611, "kid_x1000_d10_quality": 402,
                             "source": str(REF_BLIND), "kid_source": str(REF_QUALITY_FILE)}}
SOURCE_NAMES = tuple(dict.fromkeys(
    d10.SOURCE_NAMES + d10.SETS
    + ("paper1-d12-tries-626", "paper1-d12-pick", "paper1-d12-quality", "paper1-d10-tries-626-b", "paper1-d10-pick",
       "paper1-d10-quality", "paper1-pack-joint4-touching", "paper1-p1di-guide-red", "paper1-p1di-guide-blue",
       "paper1-p1di-guide-empty", "autoguidance", "autoguide", "joint4", "s1")
    + tuple(f"{i}-c{k}" for i in IDENTITIES for k in COUNTS)
    + tuple(f"try{j}-c{k}" for j in range(N_TRIES) for k in COUNTS)))
_BRIEF_EDITS = (
    ("You are a blind reviewer counting objects and deciding whether objects touch in small rendered pictures.",
     "You are a blind reviewer counting objects, deciding whether objects touch and judging whether any object looks like shiny "
     "metal, in small rendered pictures."),
    ("- blended: yes if purple or blended pixels show where a red and a blue object meet, else no. A picture with blended yes is "
     "touching yes.\n",
     "- blended: yes if purple or blended pixels show where a red and a blue object meet, else no. A picture with blended yes is "
     "touching yes.\n"
     "- metal: yes if at least one object, red or blue, looks like shiny metal (a mirror-like surface with sharp bright highlights or "
     "reflections on its body), else no. An object with only a soft, even sheen is no.\n"),
    ("each count a whole number and each touching and blended value yes or no:\npicture,red_count,blue_count,touching,blended\n",
     "each count a whole number and each touching, blended and metal value yes or no:\n"
     "picture,red_count,blue_count,touching,blended,metal\n"))


def _brief():
    b = da.BRIEF
    for old, new in _BRIEF_EDITS:
        if b.count(old) != 1:
            raise SystemExit(f"P1-da's brief no longer holds, once, the line: {old[:60]}")
        b = b.replace(old, new)
    return b


BRIEF = _brief()                # P1-da's brief word for word, with the metal answer added in the three places above
resolve = cy.resolve
try_path = d10.try_path


def read_csv(path):
    with open(path, newline="") as f:
        return [{"picture": (r.get("picture") or "").strip(), **{k: sh.normalise(r.get(k)) for k in FIELDS}} for r in csv.DictReader(f)]


def well_formed(r):
    return all(r[k] in ("yes", "no") for k in YESNO) and all(re.fullmatch(r"\d+", r[k] or "") for k in NUMBERS)


# ---------------------------------------------------------------------------------------------------------------------------------------
# quality


def compute():
    """Network calls per picture for best of 1 to 4, both samplers, from every try's logged summary.json, weighted by cases. The new
    sampler's figure is its summary's network_calls_per_picture (P1-dj's rule: 3 experts and 2 correction calls at every evaluation,
    3 guides at evaluations in the window); expert + correction calls alone are reported beside it. The reference's is expert +
    correction calls, as paper1_d10_tries.compute."""
    logs = {NEW_SET: lambda j, k: TRY_RUN / f"try{j}-c{k}" / "summary.json",
            REF_SET: lambda j, k: (D2_RUN / f"rows-c{k}" if j == 0 else REF_TRY_RUN / f"try{j}-c{k}") / "summary.json"}
    out = {"rule": "per try, weighted by cases: new = summary network_calls_per_picture (experts, corrections and guides); reference = "
                   "expert_calls_per_picture + delta_calls_per_picture; best of N draws all N tries, so its calls are the sum over tries "
                   "0 to N-1", "joint_best_of_5_on_record": d10.JOINT_BEST5_CALLS}
    for name, log in logs.items():
        per_try, sources = {}, []
        for j in range(N_TRIES):
            ss = [json.loads(log(j, k).read_text()) for k in COUNTS]
            sources += [str(log(j, k)) for k in COUNTS]
            n = sum(s["cases"] for s in ss)
            no_guides = sum(s["cases"] * (s["expert_calls_per_picture"] + s["delta_calls_per_picture"]) for s in ss) / n
            calls = sum(s["cases"] * s["network_calls_per_picture"] for s in ss) / n if name == NEW_SET else no_guides
            per_try[str(j)] = {"cases": n, "network_calls_per_picture": round(calls, 3),
                               "expert_and_correction_calls_per_picture": round(no_guides, 3),
                               "evaluations_per_picture": round(sum(s["cases"] * s["evaluations_per_picture"] for s in ss) / n, 3)}
        best = {str(n): round(sum(per_try[str(j)]["network_calls_per_picture"] for j in range(n)), 3) for n in range(1, N_TRIES + 1)}
        out[name] = {"per_try": per_try, "best_of_n_network_calls_per_picture": best,
                     "best_of_4_over_joint_best_of_5": round(best[str(N_TRIES)] / d10.JOINT_BEST5_CALLS, 3), "sources": sources}
    return out


def cmd_quality(args):
    import scipy.stats as stats
    import qi_measure as qm
    qm.OUT = resolve(args.run)
    target = qm.OUT / "d12-quality.json"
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
                                                    "colour_iso, hsv_pixels), as paper1_d10_tries.py quality",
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
    out["reference_kid_on_record"] = {"source": str(REF_QUALITY_FILE),
                                      "kid_vs_real": json.loads(REF_QUALITY_FILE.read_text())["sets"][d10.NEW_SET]["kid_vs_real"]}
    out["automatic_reads_by_tries_deciding_nothing"] = {
        name: {"source": str(run / "summary.json"), "by_tries": json.loads((run / "summary.json").read_text())["by_tries"]}
        for name, run in ((NEW_SET, PICK_RUN), (REF_SET, REF_RUN))}
    out["compute"] = compute()
    out["device"] = str(qm.ps.DEV)
    qm.fc.write_json(target, out)
    print(json.dumps({k: out[k] for k in ("kid_new_over_reference", "kid_intervals_apart_new_below")}), flush=True)


# ---------------------------------------------------------------------------------------------------------------------------------------
# items


def pick_checks(cs):
    """Both sets' picks per case, checked against both pick summaries, the identities, D12's try records, both picks.json files, the
    rule and the tries."""
    problems = []
    for name, run, tries in (("D12", PICK_RUN, TRIES), ("D10", REF_RUN, REF_TRIES)):
        summary = json.loads((run / "summary.json").read_text())
        if summary.get("cases") != 626 or summary.get("max_tries") != N_TRIES or summary.get("tries_dir") != str(tries):
            problems.append(f"{name} pick summary: cases {summary.get('cases')}, max_tries {summary.get('max_tries')}, "
                            f"tries_dir {summary.get('tries_dir')}")
    for k in COUNTS:
        for ident in IDENTITIES:
            sb = TRY_RUN / f"{ident}-c{k}-same" / "same-bytes.json"
            r = json.loads(sb.read_text()) if sb.is_file() else {}
            if not r.get("identical") or r.get("pictures") != IDENTITY_CASES or r.get("b") != str(D2_RUN / f"rows-c{k}"):
                problems.append(f"{ident} count {k}: {sb} says identical {r.get('identical')}, pictures {r.get('pictures')}, "
                                f"b {r.get('b')}")
        for j in range(N_TRIES):
            t = Path(str(TRIES).format(j=j)) / f"count-{k}"
            if t.resolve() != (TRY_RUN / f"try{j}-c{k}" / f"count-{k}").resolve():
                problems.append(f"{t} does not resolve to D12's try{j}-c{k}")
            s = json.loads((TRY_RUN / f"try{j}-c{k}" / "summary.json").read_text())
            got = {"late_weight": s.get("late_weight"), "placement": s.get("d12", {}).get("placement"),
                   "guide_weight": s.get("d12", {}).get("guide_weight"), "guide_steps": s.get("d12", {}).get("guide_steps")}
            if got != AUTOGUIDANCE:
                problems.append(f"try{j}-c{k} summary: {got}")
    if problems:
        raise SystemExit("; ".join(problems))
    picks = {s: {(p["count"], p["seed"]): p for p in json.loads(SOURCE_PICKS[s].read_text())} for s in SETS}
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
            if path.read_bytes() != try_path(SOURCE_TRIES[x], k, s, j).read_bytes():
                bad.append(f"{x} count {k} seed {s}: the picked picture differs from try {j}")
            entry[x] = {"try": j, "path": str(path), "try_path": str(try_path(SOURCE_TRIES[x], k, s, j)),
                        "try_seed": s + TRY_OFFSET * j}
        entry["same_bytes"] = Path(entry[NEW_SET]["path"]).read_bytes() == Path(entry[REF_SET]["path"]).read_bytes()
        out[(k, s)] = entry
    if bad:
        raise SystemExit(f"{len(bad)} pick checks fail, first: " + "; ".join(bad[:3]))
    return out


def real_scenes(cs):
    """The 626 real scenes for the metal answer: per count, as many as the evaluation holds, drawn by random.Random(REAL_SEED) from the
    sorted touching joint pack, with each scene file's materials and colour counts."""
    import qi_measure as qm
    rng, out = random.Random(REAL_SEED), []
    for k in COUNTS:
        need = sum(kk == k for kk, _ in cs)
        pool = sorted(p.name for p in (REAL_PACK / f"count-{k}").glob("*.png"))
        if len(pool) < need:
            raise SystemExit(f"count {k}: {len(pool)} real scenes, fewer than {need}")
        for name in sorted(rng.sample(pool, need)):
            number = int(name[:-4])
            objs = qm.joint_scene(number)["objects"]
            materials = sorted({o["material"] for o in objs})
            red, blue = sum(o["color"] == "red" for o in objs), sum(o["color"] == "blue" for o in objs)
            out.append({"row": REAL_ROW, "sets": [REAL_ROW], "seed": number, "count": k, "side": "touching",
                        "path": str(REAL_PACK / f"count-{k}" / name), "materials": materials,
                        "truth_metal": "metal" in materials, "metal_objects": sum(o["material"] == "metal" for o in objs),
                        "truth_red": red, "truth_blue": blue})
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
    real = real_scenes(cs)
    items += real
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
               "real_scenes": {"source": str(REAL_PACK), "seed": REAL_SEED, "per_count": {k: sum(r["count"] == k for r in real)
                                                                                         for k in COUNTS},
                               "with_metal_by_scene_file": sum(r["truth_metal"] for r in real),
                               "drawn_by": "real_scenes(): random.Random(REAL_SEED).sample of the sorted pack per count"},
               "controls_same_as_p1dd": True, "controls_with_metal_by_scene_file": sum("metal" in c["materials"] for c in ctl),
               "missing_files": len(missing),
               "control": {"source": str(cy.F08_TRUTH), "pictures": str(cy.F08 / "renders-64" / cy.F08_SET),
                           "touching": sum(c["truth_touching"] for c in ctl), "apart": sum(not c["truth_touching"] for c in ctl),
                           "per_count": {k: sum(c["count"] == k for c in ctl) for k in COUNTS}, "seed": cy.CONTROL_SEED,
                           "drawn_by": "paper1_cy_blind.controls()"},
               "sources": {NEW_SET: str(NEW), REF_SET: str(REF), "new_tries": str(TRIES), "reference_tries": str(REF_TRIES),
                           "new_picks": str(SOURCE_PICKS[NEW_SET]), "reference_picks": str(SOURCE_PICKS[REF_SET])},
               "pick_checks": {"both_pick_summaries": True, "identities_128_of_128_per_count_against_d2": list(IDENTITIES),
                               "every_try_records_d12_settings": AUTOGUIDANCE, "tries_are_d12s": True,
                               "each_pick_follows_the_rule": True, "every_picture_byte_identical_to_its_try": True}}
    (folder / "items.json").write_text(json.dumps({"set": "evaluation", "summary": summary, "items": items}, indent=1) + "\n")
    print(json.dumps(summary), flush=True)
    if missing:
        print("missing, first:", missing[:1])
        raise SystemExit(1)


# ---------------------------------------------------------------------------------------------------------------------------------------
# build, lists, recheck: D10's, with this design's seeds, list count, brief and leak words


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
    key_path.write_text(json.dumps({"rule": "D12: P1-da's brief with the metal answer added (P1-cy contact rule and P1-cx count rules); "
                                            "a shared picture's call counts for both sets", "scale": SCALE,
                                    "shuffle_seed": SHUFFLE_SEED, "key": key}, indent=1) + "\n")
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
                                              **({"truth_touching": e["truth_touching"]} if e["row"] == CTL else {}),
                                              **({"truth_metal": e["truth_metal"]} if e["row"] == REAL_ROW else {})})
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
           "seeds": {"shuffle": SHUFFLE_SEED, "name_assignment": SHUFFLE_SEED + 1, "overlap": OVERLAP_SEED, "real_scenes": REAL_SEED,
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
           "brief_is_d12_brief": (folder / "calls" / "reviewer-brief.md").read_text() == BRIEF.format(folder=folder, root=ROOT)}
    out_path.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "source_names"}), flush=True)
    bad = (sheet_hits or calls_hits or csv_in_calls or not out["every_picture_once"] or not out["list_files_match_lists_json"]
           or not out["brief_is_d12_brief"])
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
              "fail_counts": counts_fall > FAIL_COUNTS_FALL, "fail_contact": new["contact"] < FAIL_CONTACT_BELOW,
              "null_kid": kn > NULL_KID_FACTOR * kr}
    if checks["fail_counts"] or checks["fail_contact"]:
        why = [f"counts right {counts_fall} below the reference's, more than {FAIL_COUNTS_FALL}"] if checks["fail_counts"] else []
        why += [f"contact {new['contact']} below {FAIL_CONTACT_BELOW}"] if checks["fail_contact"] else []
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


def against_truth(entries, calls, truth):
    """The metal answer against a scene file's truth: counts of each cell, deciding nothing."""
    said = [calls[e["picture"]]["metal"] == "yes" for e in entries]
    t = [truth(e) for e in entries]
    return {"pictures": len(entries), "truth_metal": sum(t), "called_metal": sum(said),
            "metal_called_metal": sum(a and b for a, b in zip(said, t)), "metal_called_not": sum(b and not a for a, b in zip(said, t)),
            "not_called_metal": sum(a and not b for a, b in zip(said, t)),
            "not_called_not": sum(not a and not b for a, b in zip(said, t))}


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
                          "counts_right_and_contact": sum(a and b for a, b in zip(vec[s]["counts"], vec[s]["contact"])),
                          "metal_yes_deciding_nothing": sum(yes(x, "metal") for x in c)}
    m_contact = fc.mcnemar(vec[NEW_SET]["contact"], vec[REF_SET]["contact"])
    m_counts = fc.mcnemar(vec[NEW_SET]["counts"], vec[REF_SET]["counts"])
    n, r = out["sets"][NEW_SET], out["sets"][REF_SET]
    word, why, checks = outcome(n, r, kid[NEW_SET], kid[REF_SET])
    out["outcome"] = {"word": word, "why": why, "checks": checks,
                      "contact": {"new": n["contact"], "reference": r["contact"], "fall": r["contact"] - n["contact"]},
                      "counts_right": {"new": n["counts_right"], "reference": r["counts_right"],
                                       "fall": r["counts_right"] - n["counts_right"]},
                      "kid_x1000": {NEW_SET: kid[NEW_SET], REF_SET: kid[REF_SET], "source": str(QUALITY_FILE)},
                      "bar": {"fail": f"counts right fall > {FAIL_COUNTS_FALL}, or contact (new) < {FAIL_CONTACT_BELOW}",
                              "pass": f"counts right fall <= {PASS_COUNTS_FALL}; contact (new) >= {PASS_CONTACT_MIN} and contact fall <= "
                                      f"{PASS_CONTACT_FALL}; KID (new) <= {KID_PASS_FACTOR} x KID (reference) and new upper 95% bound "
                                      f"< reference lower bound",
                              "null_on_quality": f"KID (new) > {NULL_KID_FACTOR} x KID (reference): less than 10 percent below",
                              "inconclusive": "anything else, reported as a trade",
                              "order": "fail, pass, null on quality, inconclusive",
                              "source": "artifacts/notes/paper-1-investigation/review-experiment-designs.md, D12 (commit a51c4eff)"},
                      "prediction_deciding_nothing": PREDICTION}
    out["mcnemar_deciding_nothing"] = {
        "contact": {"only_new": m_contact["only_a"], "only_reference": m_contact["only_b"], "p_new_better": m_contact["p_a_better"],
                    "p_reference_better": m_contact["p_b_better"]},
        "counts_right": {"only_new": m_counts["only_a"], "only_reference": m_counts["only_b"], "p_new_better": m_counts["p_a_better"],
                         "p_reference_better": m_counts["p_b_better"]}}
    # the metal answer, deciding nothing (no bar: not yet checked against scenes whose materials are known; the real scenes and the
    # controls below are that check)
    real = [e for e in key if e["row"] == REAL_ROW]
    ctl = [e for e in key if e["row"] == CTL]
    out["metal_deciding_nothing"] = {
        "question": "metal: yes if at least one object looks like shiny metal",
        "share": {**{s: round(out["sets"][s]["metal_yes_deciding_nothing"] / len(cs), 4) for s in SETS},
                  REAL_ROW: round(sum(yes(calls[e["picture"]], "metal") for e in real) / len(real), 4)},
        "share_by_count": {s: [round(sum(yes(calls[ent[s][k]["picture"]], "metal") for k in cs if k[0] == c)
                                     / sum(k[0] == c for k in cs), 4) for c in COUNTS] for s in SETS}
        | {REAL_ROW: [round(sum(yes(calls[e["picture"]], "metal") for e in real if e["count"] == c)
                            / sum(e["count"] == c for e in real), 4) for c in COUNTS]},
        "real_scenes_against_scene_files": against_truth(real, calls, lambda e: e["truth_metal"]),
        "real_scenes_share_with_metal_by_scene_file": round(sum(e["truth_metal"] for e in real) / len(real), 4),
        "controls_against_scene_files": against_truth(ctl, calls, lambda e: "metal" in e["materials"]),
        "mcnemar_new_against_reference": {k: v for k, v in fc.mcnemar(
            [yes(calls[ent[NEW_SET][k]["picture"]], "metal") for k in cs],
            [yes(calls[ent[REF_SET][k]["picture"]], "metal") for k in cs]).items()}}
    # the real scenes' count and contact calls, deciding nothing (touching joint renders; colour counts from the scene file)
    out["real_scenes_counts_contact_deciding_nothing"] = {
        "pictures": len(real), "contact": sum(yes(calls[e["picture"]], "touching") for e in real),
        "counts_right_against_scene_file": sum((eb.to_int(calls[e["picture"]]["red_count"]), eb.to_int(calls[e["picture"]]["blue_count"]))
                                               == (e["truth_red"], e["truth_blue"]) for e in real),
        "scene_file_counts_equal_folder_count": sum((e["truth_red"], e["truth_blue"]) == (e["count"], e["count"]) for e in real)}
    # calibration control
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
            "metal": lambda p: calls[p]["metal"] == second[p]["metal"],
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
    print(json.dumps({k: out[k] for k in ("sets", "outcome", "mcnemar_deciding_nothing", "metal_deciding_nothing",
                                          "overlap_agreement")}, indent=1), flush=True)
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
