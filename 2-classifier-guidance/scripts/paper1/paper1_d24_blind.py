#!/usr/bin/env python3
"""Paper 1, D24: the joint model's own five tries, picked with our rule (artifacts/notes/paper-1-investigation/review-experiment-designs.md,
section 'D24: the joint model's own five tries, picked with our rule', design commit 30e73c11). Nothing here changes the design; this file
writes down how D24's picks are checked, shown and read, committed before the sheet exists and before any reviewer exists.

What changes: only the pick. Nothing is sampled.
  The joint model's five saved tries per case: EXP-F-04's default joint model with repair at full data
  (paper1-exp-f04-matched-compute/try-0 to try-4; try j of case seed s saved as s + 1,000,000 j). These are the tries behind P1-da's
  joint best of 5 (blind counts 607, contact 507 on P1-da's sheet), picked there by P1-bv's counts-only rule.
  The re-pick (launch_d24.sh pick): paper1_d9_pick.py pick, unchanged, over the five tries into paper1-d24-pick. Its 'both' rule is D9's:
  the first try whose learned count (paper1-p1ai-counter, the counter our tries are picked with) is (k, k) and whose pixel contact holds
  (paper1_sample.contact, the contact check our tries are picked with); the old rule's pick when none.
  The identity (registered): the same run's old rule (the first try whose learned count is (k, k), try 0 when none) against P1-bv's saved
  picks.json, every N from 1 to 5: 626 of 626 the same. paper1_d9_pick.py exits 1 on any difference, so no sheet is built after a failure.

The two sets on the sheet (the same 626 evaluation touching cases):
  paper_recipe_four_tries     the paper's recipe: D15's picked pictures, paper1-d15-pick/both/best-of-4 (D9's rule over four tries)
  joint_five_tries_both_pick  the joint model's five tries picked with D9's rule: paper1-d24-pick/both/best-of-5
  A case where both picked pictures are byte-identical shows once, as row same_picture_two_or_more_sets, its call counting for both.
Plus the 60 renderer-known contact controls (paper1_cy_blind.controls(), the same 60 as P1-da's and D15's sheets).

items checks, each a stop: each set holds the 626 split names per count; D24's pick summary says 626 cases, 5 tries, EXP-F-04's tries
  folder, P1-bv's picks as its old picks and the identity held on 626 of 626; D15's pick passes paper1_d15_tries.pick_checks unchanged
  (its own summaries, identities, settings, rule and bytes); per case, the joint set's picked try follows D9's rule on paper1-d24-pick's
  picks.json and its picture is byte-identical to the try it names; the 60 controls are D15's sheet's 60 by path.
  Network calls per picture, deciding nothing: the joint five tries from EXP-F-04's repairs.jsonl as P1-da counted them
  (paper1_da_blind.joint_tries: all five tries drawn, mean over cases of their summed evaluations; on record 332.665); the paper's
  recipe's best of 4 from D15's quality file (paper1-d15-quality/d15-quality.json compute, best of 4; on record 1,696.752).

Sheet (fresh): P1-da's brief word for word (counts and P1-cy's strict contact rule), 8x nearest neighbour to 512 x 512, fresh letter-only
  names (SHUFFLE_SEED 1450, assignment by random.Random(1451)) checked against every earlier sheet's key.json, N_LISTS = 14 lists of 93
  or 94 (626 x 2 + 60 = 1,312 pictures, fewer if pictures are shared) dealt from LIST_SEED 1454, overlap lists o1 and o2 (10 percent of
  the non-control pictures and of the controls, OVERLAP_SEED 1452): 16 reviewer lists. 1453 draws nothing. Seeds 1450 to 1454 are used
  by no earlier sheet or script (used: 1400-1404 D13, 1410-1414 EXP-G-06, 1420-1424 D15, 1430-1434 D14, 1440-1444 D19).
  The leak check searches sheet/ and calls/ for row and set names, source paths, file names (each picked copy and the try it came from),
  case and try seeds, and source folder names; any hit exits 1. The sheet folder's own name (paper1-d24-blind-626, which the brief
  carries) is left out of the leak words, as D13 and D15 left theirs out.

read (the decision, review-experiment-designs.md D24, fixed here before any call; ours = the paper's recipe, joint = the re-picked joint
  model, both called on this one sheet):
  call       each picture's call is its own list's reviewer's; overlap calls only for agreement and their lists' control accuracy;
             malformed or missing calls stop the read.
  contact    touching == yes (the strict contact rule).   counts right   (red_count, blue_count) == (k, k).
  lead       ours' contact minus joint's contact, in cases of 626.
  decision, for the paper's sentence:
    the lead stands   lead at least LEAD_STANDS (20)
    no lead           lead at most NO_LEAD_WITHIN (10). 'Within 10' is read as a lead of 10 or less; a joint model more than 10 cases
                      ahead is also no lead for ours, and is flagged joint_ahead_by_more_than_10 (the design's surprise: contact would be
                      a pick effect)
    inconclusive      lead above 10 and below 20
  Deciding nothing: contact and counts paired (exact McNemar both ways, ours as a, joint as b); counts right, too many, too few and wrong
  split; per count; contact on the cases whose D9 pick differs from P1-bv's pick; network calls per picture beside the decision (the
  joint five tries about 333, the paper's recipe's four about 1,700; a matched-call comparison is a later run); the automatic reads of
  D24's pick (old rule against D9's rule, best of 1 to 5); calibration controls overall, by truth and per list (a list below 0.85
  flagged); overlap agreement; the pixel contact rule against the calls; the numbers on record; the prediction. Writes blind-read.json;
  refuses to overwrite.

  bash launch_d24.sh pick | sheet | on-node <pick|sheet>
  python paper1_d24_blind.py read --run paper1-d24-blind-626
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
import paper1_d15_tries as d15  # noqa: E402
import paper1_sheets as sh  # noqa: E402

ROOT = sh.PAPER1_ROOT
PICK_RUN = ROOT / "paper1-d24-pick"
F04 = da.F04
JOINT_TRIES = F04 / "try-{j}"
P1BV_PICKS = da.P1BV / "picks.json"
D15_SHEET = ROOT / "paper1-d15-blind-626"
TRY_OFFSET = 1_000_000
OURS, JOINT = "paper_recipe_four_tries", "joint_five_tries_both_pick"
SHARED_ROW, CTL = "same_picture_two_or_more_sets", cy.CTL
SETS = (OURS, JOINT)
ROWS = SETS + (SHARED_ROW,)
N_TRIES = {OURS: 4, JOINT: 5}
SOURCE_PICK = {OURS: d15.PICK_RUN, JOINT: PICK_RUN}
SOURCE_DIR = {OURS: d15.SOURCE_DIR[d15.NEW_SET], JOINT: PICK_RUN / "both" / "best-of-5"}
SOURCE_TRIES = {OURS: d15.TRIES, JOINT: JOINT_TRIES}
COUNTS = cx.COUNTS
SCALE = da.SCALE                # 8: 64 x 64 shown at 512 x 512, nearest neighbour
SHUFFLE_SEED, OVERLAP_SEED, LIST_SEED = 1450, 1452, 1454
N_LISTS = 14                    # 1,312 pictures (626 x 2 + 60), 93 or 94 per list; with o1 and o2, 16 reviewer lists
OVERLAP_PERCENT = da.OVERLAP_PERCENT
NUMBERS = da.NUMBERS
YESNO = da.YESNO
FIELDS = NUMBERS + YESNO
CONTROL_FLAG = da.CONTROL_FLAG  # 0.85
# the decision (review-experiment-designs.md, D24), fixed before any call
LEAD_STANDS = 20                # the lead stands: ours at least 20 cases ahead on contact on the shared sheet
NO_LEAD_WITHIN = 10             # no lead: ours' lead 10 cases or less; inconclusive: above 10 and below 20
PREDICTION = ("The joint model's contact rises from 507 to between 560 and 600, and our lead falls from about 110 to 15 to 55 cases. A "
              "surprise would be the joint model at or above us, which would make contact a pick effect")
ON_RECORD = {"p1da_sheet_joint_best_of_5_old_pick": {"counts_right": 607, "contact_strict": 507,
                                                      "source": str(ROOT / "paper1-p1da-blind-626" / "blind-read.json")},
             "d15_sheet_paper_recipe": {"counts_right": 614, "contact_strict": 621,
                                        "source": str(D15_SHEET / "blind-read.json")},
             "network_calls_per_picture": {"joint_five_tries": 332.665, "paper_recipe_best_of_4": 1696.752},
             "note": "the 507 and the 621 come from two different sheets and two different pick rules; D24 puts both on one sheet with one "
                     "pick rule"}
SOURCE_NAMES = tuple(dict.fromkeys(
    d15.SOURCE_NAMES + da.SOURCE_NAMES
    + ("d15", "d9", "paper1-d15-tries-626", "paper1-d15-pick", "paper1-d15-quality", "paper1-d15-blind-626", "paper1-d24-pick",
       "paper1-exp-f04-matched-compute", "paper1-p1bv-joint-learned-pick", "best-of-4", "best-of-5", "paper_recipe", "joint_five")
    # not "d24": the brief names the sheet folder paper1-d24-blind-626, as D13's and D15's sheets left theirs out
    + tuple(f"try-{j}" for j in range(5))))
BRIEF = da.BRIEF                # P1-da's brief word for word, as D10's, D13's and D15's sheets
resolve = cy.resolve


def try_path(tries, k, s, j):
    return Path(str(tries).format(j=j)) / f"count-{k}" / f"{s + TRY_OFFSET * j:06d}.png"


def read_csv(path):
    with open(path, newline="") as f:
        return [{"picture": (r.get("picture") or "").strip(), **{k: sh.normalise(r.get(k)) for k in FIELDS}} for r in csv.DictReader(f)]


def well_formed(r):
    return all(r[k] in ("yes", "no") for k in YESNO) and all(re.fullmatch(r"\d+", r[k] or "") for k in NUMBERS)


def picks_of(path):
    return {(p["count"], p["seed"]): p for p in json.loads(Path(path).read_text())}


def both_rule(p, n):
    """D9's rule on a paper1_d9_pick.py picks.json entry over tries 0 to n-1."""
    ok = [tuple(p["learned"][i]) == (p["count"], p["count"]) for i in range(n)]
    first_ok = next((i for i in range(n) if ok[i]), 0)
    return next((i for i in range(n) if ok[i] and p["pixel_contact"][i]), first_ok)


# ---------------------------------------------------------------------------------------------------------------------------------------
# items


def joint_checks(cs):
    summary = json.loads((PICK_RUN / "summary.json").read_text())
    ident = summary.get("identity_old_rule") or {}
    problems = []
    if summary.get("cases") != 626 or summary.get("max_tries") != N_TRIES[JOINT] or summary.get("tries_dir") != str(JOINT_TRIES):
        problems.append(f"D24 pick summary: cases {summary.get('cases')}, max_tries {summary.get('max_tries')}, "
                        f"tries_dir {summary.get('tries_dir')}")
    if ident.get("old_picks") != str(P1BV_PICKS) or not ident.get("holds") or ident.get("cases_with_the_same_old_pick") != 626:
        problems.append(f"D24 identity: {ident}")
    if summary.get("counter_checkpoint") != str(ROOT / "paper1-p1ai-counter" / "counter.pt"):
        problems.append(f"D24 counter {summary.get('counter_checkpoint')}")
    if problems:
        raise SystemExit("; ".join(problems))
    picks = picks_of(PICK_RUN / "picks.json")
    if sorted(picks) != sorted(cs):
        raise SystemExit(f"D24 picks.json covers {len(picks)} cases, the split {len(cs)}")
    old = picks_of(P1BV_PICKS)
    out, bad = {}, []
    n = N_TRIES[JOINT]
    for k, s in cs:
        p = picks[(k, s)]
        j = p["try_by_n_both"][str(n)]
        if both_rule(p, n) != j:
            bad.append(f"count {k} seed {s}: picked try {j}, rule {both_rule(p, n)}")
        if p["try_by_n_old"][str(n)] != old[(k, s)]["try_by_n"][str(n)]:
            bad.append(f"count {k} seed {s}: old pick {p['try_by_n_old'][str(n)]}, P1-bv's {old[(k, s)]['try_by_n'][str(n)]}")
        path = SOURCE_DIR[JOINT] / f"count-{k}" / f"{s:06d}.png"
        tp = try_path(JOINT_TRIES, k, s, j)
        if path.read_bytes() != tp.read_bytes():
            bad.append(f"count {k} seed {s}: the picked picture differs from try {j}")
        out[(k, s)] = {"try": j, "path": str(path), "try_path": str(tp), "try_seed": s + TRY_OFFSET * j,
                       "old_try": old[(k, s)]["try_by_n"][str(n)]}
    if bad:
        raise SystemExit(f"{len(bad)} joint pick checks fail, first: " + "; ".join(bad[:3]))
    return out, summary


def compute():
    _, joint = da.joint_tries(json.loads(P1BV_PICKS.read_text()))
    q = json.loads(d15.QUALITY_FILE.read_text())
    ours = q["compute"][d15.NEW_SET]
    return {OURS: {"network_calls_per_picture": ours["best_of_n_network_calls_per_picture"][str(N_TRIES[OURS])],
                   "best_of_n": ours["best_of_n_network_calls_per_picture"], "source": str(d15.QUALITY_FILE),
                   "rule": "D15's quality file: per try, weighted by cases, summary network_calls_per_picture; best of 4 draws all four"},
            JOINT: {"network_calls_per_picture": joint["network_calls_per_picture"], **{k: v for k, v in joint.items()
                                                                                       if k != "network_calls_per_picture"}}}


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
    ours = d15.pick_checks(cs)                       # D15's own checks, unchanged
    joint, jsum = joint_checks(cs)
    folder.mkdir(parents=True, exist_ok=True)
    items, groups_of = [], {}
    for k, s in cs:
        e = {OURS: {kk: ours[(k, s)][d15.NEW_SET][kk] for kk in ("try", "path", "try_path", "try_seed")}, JOINT: joint[(k, s)]}
        if e[OURS]["path"] != str(SOURCE_DIR[OURS] / f"count-{k}" / f"{s:06d}.png"):
            raise SystemExit(f"count {k} seed {s}: D15's checked path {e[OURS]['path']} is not {SOURCE_DIR[OURS]}")
        groups = {}
        for x in SETS:
            groups.setdefault(Path(e[x]["path"]).read_bytes(), []).append(x)
        groups_of[(k, s)] = list(groups.values())
        base = {"seed": s, "count": k, "side": "touching"}
        for group in groups.values():
            first = group[0]
            item = {"row": first if len(group) == 1 else SHARED_ROW, "sets": list(group), **base, "path": e[first]["path"],
                    "try": e[first]["try"], "try_seed": e[first]["try_seed"], "try_path": e[first]["try_path"]}
            if len(group) > 1:
                item["also"] = [{"set": x, "path": e[x]["path"], "try_path": e[x]["try_path"], "try_seed": e[x]["try_seed"]}
                                for x in group[1:]]
            items.append(item)
    ctl = cy.controls()
    d15_ctl = sorted(it["path"] for it in json.loads((D15_SHEET / "items.json").read_text())["items"] if it["row"] == CTL)
    if sorted(c["path"] for c in ctl) != d15_ctl:
        raise SystemExit("the 60 controls differ from D15's sheet's")
    items += ctl
    missing = [it["path"] for it in items if not Path(it["path"]).is_file()]
    differ = [(k, s) for k, s in cs if joint[(k, s)]["try"] != joint[(k, s)]["old_try"]]
    summary = {"items": len(items), **{r: sum(it["row"] == r for it in items) for r in ROWS}, CTL: len(ctl), "cases": len(cs),
               "cases_with_a_shared_picture": sum(len(g) < len(SETS) for g in groups_of.values()),
               "picked_try_histogram": {OURS: {str(j): sum(ours[c][d15.NEW_SET]["try"] == j for c in cs) for j in range(N_TRIES[OURS])},
                                        JOINT: {str(j): sum(joint[c]["try"] == j for c in cs) for j in range(N_TRIES[JOINT])}},
               "joint_cases_whose_d9_pick_differs_from_p1bv": len(differ),
               "joint_cases_whose_d9_pick_differs_list": [[k, s] for k, s in differ],
               "identity_old_rule": jsum["identity_old_rule"],
               "rule_for_shared_pictures": "a case where both sets' picked pictures are byte-identical shows one picture; its call "
                                           "counts for each set it stands for",
               "missing_files": len(missing),
               "network_calls_deciding_nothing": compute(),
               "control": {"source": str(cy.F08_TRUTH), "pictures": str(cy.F08 / "renders-64" / cy.F08_SET),
                           "touching": sum(c["truth_touching"] for c in ctl), "apart": sum(not c["truth_touching"] for c in ctl),
                           "per_count": {k: sum(c["count"] == k for c in ctl) for k in COUNTS}, "seed": cy.CONTROL_SEED,
                           "drawn_by": "paper1_cy_blind.controls()", "same_as_d15_sheet": True},
               "sources": {**{x: str(SOURCE_DIR[x]) for x in SETS}, **{f"{x}_tries": str(SOURCE_TRIES[x]) for x in SETS},
                           **{f"{x}_picks": str(SOURCE_PICK[x] / "picks.json") for x in SETS}, "p1bv_picks": str(P1BV_PICKS)},
               "pick_checks": {"d15_pick_checks_unchanged": True, "d24_summary_identity_626_of_626": True,
                               "each_joint_pick_follows_d9_rule": True, "each_joint_old_pick_equals_p1bv": True,
                               "every_joint_picture_byte_identical_to_its_try": True}}
    (folder / "items.json").write_text(json.dumps({"set": "evaluation", "summary": summary, "items": items}, indent=1) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "joint_cases_whose_d9_pick_differs_list"}), flush=True)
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
    key_path.write_text(json.dumps({"rule": "D24: P1-da's brief (P1-cy contact rule and P1-cx count rules); two sets; a shared "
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


def decision(ours, joint):
    """The design's decision lines. ours, joint: {'contact'} blind numbers on this sheet."""
    lead = ours["contact"] - joint["contact"]
    checks = {"lead": lead, "stands_at_least": LEAD_STANDS, "no_lead_at_most": NO_LEAD_WITHIN,
              "joint_at_or_above_ours": lead <= 0, "joint_ahead_by_more_than_10": lead < -NO_LEAD_WITHIN}
    if lead >= LEAD_STANDS:
        return "the lead stands", f"ours {ours['contact']} against joint {joint['contact']}: {lead} cases ahead (at least {LEAD_STANDS})", checks
    if lead <= NO_LEAD_WITHIN:
        return "no lead", f"ours {ours['contact']} against joint {joint['contact']}: lead {lead} (at most {NO_LEAD_WITHIN})", checks
    return "inconclusive", (f"ours {ours['contact']} against joint {joint['contact']}: lead {lead} (above {NO_LEAD_WITHIN}, below "
                            f"{LEAD_STANDS})"), checks


def cmd_read(args):
    import exp_f_blind as eb
    import exp_f_common as fc
    import paper1_count_read as pcr
    import paper1_sample as ps
    folder = resolve(args.run)
    out_path = folder / "blind-read.json"
    if out_path.exists():
        raise SystemExit(f"{out_path} exists; refusing to overwrite")
    items = json.loads((folder / "items.json").read_text())["summary"]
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
    o, j = out["sets"][OURS], out["sets"][JOINT]
    word, why, checks = decision(o, j)
    calls_pp = items["network_calls_deciding_nothing"]
    out["decision"] = {"word": word, "why": why, "checks": checks,
                       "contact": {"ours": o["contact"], "joint": j["contact"], "lead": o["contact"] - j["contact"]},
                       "network_calls_per_picture_beside_it": {s: calls_pp[s]["network_calls_per_picture"] for s in SETS},
                       "lines": {"the lead stands": f"ours at least {LEAD_STANDS} cases ahead on contact on this sheet",
                                 "no lead": f"ours' lead {NO_LEAD_WITHIN} cases or less (a joint model further ahead is flagged)",
                                 "inconclusive": f"lead above {NO_LEAD_WITHIN} and below {LEAD_STANDS}",
                                 "comparison": "the paper's recipe (D15, D9's pick over four tries) against the joint model's five "
                                               "tries re-picked with D9's rule, on one sheet; only the joint model's pick changed",
                                 "source": "artifacts/notes/paper-1-investigation/review-experiment-designs.md, D24 (commit 30e73c11)"},
                       "prediction_deciding_nothing": PREDICTION}
    mc, mn = fc.mcnemar(vec[OURS]["contact"], vec[JOINT]["contact"]), fc.mcnemar(vec[OURS]["counts"], vec[JOINT]["counts"])
    out["paired_deciding_nothing"] = {"ours_against_joint": {
        "a": OURS, "b": JOINT,
        "contact": {"only_a": mc["only_a"], "only_b": mc["only_b"], "p_a_better": mc["p_a_better"], "p_b_better": mc["p_b_better"]},
        "counts_right": {"only_a": mn["only_a"], "only_b": mn["only_b"], "p_a_better": mn["p_a_better"], "p_b_better": mn["p_b_better"]}}}
    differ = {tuple(x) for x in items["joint_cases_whose_d9_pick_differs_list"]}
    idx = [i for i, c in enumerate(cs) if c in differ]
    out["joint_on_cases_whose_pick_changed_deciding_nothing"] = {
        "cases": len(idx), "joint_contact": sum(vec[JOINT]["contact"][i] for i in idx),
        "joint_counts_right": sum(vec[JOINT]["counts"][i] for i in idx),
        "ours_contact": sum(vec[OURS]["contact"][i] for i in idx), "ours_counts_right": sum(vec[OURS]["counts"][i] for i in idx)}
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
                      "flag_rule": f"list control contact accuracy below {CONTROL_FLAG}; reported, does not change the decision"}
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
    out["automatic_reads_by_tries_deciding_nothing"] = {
        s: {"source": str(SOURCE_PICK[s] / "summary.json"),
            "by_tries": json.loads((SOURCE_PICK[s] / "summary.json").read_text())["by_tries"]} for s in SETS}
    out["network_calls_deciding_nothing"] = calls_pp
    out["identity_old_rule"] = items["identity_old_rule"]
    out["on_record"] = {**ON_RECORD, "picks": {s: str(SOURCE_PICK[s] / "summary.json") for s in SETS}}
    fc.write_json(out_path, out)
    print(json.dumps({k: out[k] for k in ("sets", "decision", "paired_deciding_nothing", "overlap_agreement")}, indent=1), flush=True)
    print(json.dumps({k: out["control"][k] for k in ("right", "accuracy", "interval_exact", "flagged_lists")}), flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)
    for stage in ("items", "build", "lists", "recheck", "read"):
        sub.add_parser(stage).add_argument("--run", required=True)
    args = ap.parse_args(argv)
    {"items": cmd_items, "build": cmd_build, "lists": cmd_lists, "recheck": cmd_recheck, "read": cmd_read}[args.stage](args)


if __name__ == "__main__":
    main()
