#!/usr/bin/env python3
"""Paper 1, D9's blind round: the old pick against the new pick at best of 4 over P1-cv's four saved P1-ct tries, blind on one sheet of
the 626 evaluation touching cases (artifacts/notes/paper-1-investigation/review-experiment-designs.md, section 'D9: pick among saved
tries on counts and contact together', registered 2026-12-05 before any pick existed; the pick's gate went at 52 contact gained by the
pixel rule and 0 counts lost by the learned counter, paper1-d9-pick/summary.json). No sampling: both picks choose among tries already
saved. The sheet is built as P1-dd's (paper1_dd_blind.py, commits b1d54a68 and f0268252) with two sets in place of three: P1-da's brief
word for word (counts and P1-cy's strict contact rule), 8x nearest-neighbour enlargement, the same 60 renderer-known controls, fresh
names and seeds. Everything below is fixed before any call exists.

The two sets (the same 626 case seeds, the same four tries per case, paper1-p1cv-626/tries/try-<j>, try j of case seed s saved as
s + 1,000,000 j):
  old pick    paper1-p1cv-626/pick-ct/best-of-4 (P1-cv's pick, P1-bt's rule): the first of tries 0 to 3 whose learned count on the
              finished picture is (k, k); try 0 when none.
  new pick    paper1-d9-pick/both/best-of-4 (paper1_d9_pick.py): the first of tries 0 to 3 whose learned count is (k, k) and whose pixel
              contact holds; the old rule's pick when none.
  Where both rules picked the same try (574 of 626 cases on the pick's record; 52 differ), the picture appears on the sheet ONCE, as
  row same_pick_both_rules with sets [old, new], and its one call counts for both sets. So the two sets can differ only on the cases
  whose picks differ, and the McNemar discordant pairs come only from those. A case whose picks differ shows two pictures, one per
  set, each under its own fresh name.
  items checks, each a stop: each folder holds the 626 split names per count; paper1-d9-pick/summary.json says 626 cases, max_tries 4,
  the P1-cv tries, the old-rule identity holding on 626 of 626 and the gate go; per case, D9's old pick equals pick-ct's picks.json at
  4 tries; the new pick follows its rule on picks.json's learned counts and pixel contact; each picture is byte-identical to the try
  it names; same try if and only if the two pictures are byte-identical.
  network calls: both picks read the same four saved tries, so the calls per picture are equal by construction (P1-ct's four tries);
  nothing is counted here.

The calibration control (renderer_control): paper1_cy_blind.controls(), the same 60 EXP-F-08 renders P1-cy, P1-da, P1-dc and P1-dd used
(30 touching, 30 apart, k red and k blue for k = 1, 2, 3); items checks they are P1-dd's 60 by path.

Sheet (fresh, nothing reused from an earlier sheet):
  pictures   64 by 64 enlarged 8 times by nearest neighbour to 512 by 512, saved from pixels (no text chunk travels) under a fresh
             letter-only name (paper1_sheets.neutral_names with SHUFFLE_SEED 1350; which item gets which name by
             random.Random(SHUFFLE_SEED + 1)); names are checked against every earlier sheet's key.json and must not repeat one.
             sheet/ holds the PNGs and nothing else; key.json, items.json, lists.json and sets.json sit outside it.
  lists      N_LISTS = 8 lists of 92 or 93 (738 pictures on the pick's record: 574 shared, 52 + 52 that differ, 60 controls): the
             controls, shuffled by random.Random(LIST_SEED), dealt in turn to lists 1 to 8, then the set pictures, shuffled by the same
             generator, dealt on from where the controls stopped; each list in name order. Every picture is on exactly one list.
  overlap    o1 and o2: random.Random(OVERLAP_SEED) samples 10 percent (rounded up) of the set pictures and of the controls; each
             overlap list takes half of each, in name order. 8 + 2 = 10 reviewer lists. (The design's cost line said 16 lists; that
             assumed every case shown twice. Showing a shared picture once leaves 10.)
  brief      calls/reviewer-brief.md: P1-da's BRIEF word for word (paper1_da_blind.BRIEF); CSV header
             picture,red_count,blue_count,touching,blended.
  leaks      every file name, file text and PNG text chunk under sheet/ and calls/ searched for row and set names, source paths and file
             names (each picked copy and the try it came from), seeds as 6-digit stems and as numbers (case seeds and try seeds), and
             the source folder names; check.json holds hit counts per folder; any hit exits 1. calls/ must hold no CSV. This sheet's own
             folder name (paper1-d9-blind-626) names no set and is not a source name (P1-dd's lesson, commit f0268252).
  Seeds SHUFFLE_SEED 1350 (and 1351), OVERLAP_SEED 1352, LIST_SEED 1354: none used by an earlier sheet (P1-dd used 1320 to 1324, D2's
  blind round reserves 1340 to 1344). 1353 draws nothing: the controls are P1-cy's draw.

read (choices fixed here before any call exists):
  call       each picture's call is its own list's reviewer's (calls-list-NN.csv); the overlap calls (calls-list-oN.csv) are used only
             for agreement and for those lists' control accuracy. A missing file, pictures that differ from the list, a touching or
             blended value outside yes/no, or a count that is not a whole number stops the read (exit 1) naming the file. A shared
             picture's call is the call of both sets for that case.
  contact    touching == yes; blended reported beside it, and blended yes with touching no (read as written, not corrected).
  counts     right when red_count == k and blue_count == k; misses split as P1-cx's reader does (paper1_cx_blind.kind).
  outcome    the design's, judged on the new pick against the old pick, in this order:
               fail     counts right (new) below counts right (old) minus MAX_COUNTS_FALL (5): counts more than 5 below
               pass     contact (new) at least contact (old) + MIN_CONTACT_GAIN (10), counts not more than 5 below, and the one-sided
                        exact McNemar on contact (exp_f_common.mcnemar, new as a, old as b) p_a_better below MAX_P (0.05), as every
                        Paper 1 blind round
               null     contact (new) within NULL_BAND (9) of contact (old), either way
               otherwise the design names no word: "not a pass" with the reason (contact gain of 10 or more with McNemar p not below
                        0.05, or contact 10 or more below the old pick's), both numbers reported
  counts     the exact McNemar on counts right both ways (p that the new pick is better, p that the old pick is better), reported.
  differ     the cases whose picks differ, each set's counts right and contact on them alone, reported, deciding nothing.
  control    accuracy of the touching call against the renderer truth: overall with an exact binomial interval, on touching truth
             and apart truth separately, and per list (8 main lists and o1, o2); a list below CONTROL_FLAG (0.85) is flagged;
             flags are reported and change nothing. Counts right on the controls reported the same way.
  overlap    agreement between the two reviewers of each overlap picture: same touching, same blended, same counts right, same
             (red, blue) pair, per row.
  pixel      for reference, deciding nothing: paper1_sample.contact on each set's 626 pictures (on the pick's record: old 571, new 623)
             and its 2 by 2 against this read's call; on the controls, the pixel rule against the truth.
  on record  the pick's learned and pixel read (old 626 counts right, 571 contact; new 626, 623); the old pick's earlier blind read on
             P1-cv's sheet under the older contact rule (592 counts right, 571 contact); the prediction (8 to 18 contact gained blind).
  Writes blind-read.json; refuses to overwrite.

recheck    the leak check of the lists stage run again over the existing sheet/ and calls/, written to check-recheck.json beside
           check.json (refuses to overwrite); exits 1 on any hit, a CSV in calls/, or a picture not on exactly one main list.

  bash launch_d9_blind.sh               (items, build, lists)
  python paper1_d9_blind.py recheck --run paper1-d9-blind-626
  python paper1_d9_blind.py read --run paper1-d9-blind-626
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
import paper1_dd_blind as dd  # noqa: E402
import paper1_sheets as sh  # noqa: E402

ROOT = sh.PAPER1_ROOT
CV_RUN = ROOT / "paper1-p1cv-626"
TRIES = CV_RUN / "tries" / "try-{j}"
OLD = CV_RUN / "pick-ct" / "best-of-4"
OLD_PICKS = CV_RUN / "pick-ct" / "picks.json"
D9_RUN = ROOT / "paper1-d9-pick"
NEW = D9_RUN / "both" / "best-of-4"
P1DD = ROOT / "paper1-p1dd-blind-626"
N_TRIES = 4
TRY_OFFSET = 1_000_000          # try j of case seed s is saved as s + 1,000,000 j
OLD_SET, NEW_SET, SAME_ROW, CTL = "old_pick_counts", "new_pick_counts_and_contact", "same_pick_both_rules", cy.CTL
SETS = (OLD_SET, NEW_SET)
ROWS = (OLD_SET, NEW_SET, SAME_ROW)
SOURCE_DIR = {OLD_SET: OLD, NEW_SET: NEW}
COUNTS = cx.COUNTS
SCALE = da.SCALE                # 8: 64 x 64 shown at 512 x 512, nearest neighbour
SHUFFLE_SEED, OVERLAP_SEED, LIST_SEED = 1350, 1352, 1354
N_LISTS = 8                     # 738 pictures on the pick's record, 92 or 93 per list
OVERLAP_PERCENT = da.OVERLAP_PERCENT
NUMBERS = da.NUMBERS
CONTROL_FLAG = da.CONTROL_FLAG  # 0.85: a list whose control contact accuracy is below this is flagged
# the bar (review-experiment-designs.md, D9, blind round), fixed before any call
MIN_CONTACT_GAIN = 10           # pass: contact (new) at least contact (old) + 10
MAX_COUNTS_FALL = 5             # pass needs counts right (new) >= counts right (old) - 5; fail when more than 5 below
NULL_BAND = 9                   # null: contact (new) within 9 of contact (old), either way
MAX_P = 0.05                    # pass also needs the one-sided exact McNemar on contact, new better, p below 0.05
PREDICTION = "the new pick gains 8 to 18 contact blind, so the pass is an even chance (design D9)"
PICK_ON_RECORD = {OLD_SET: {"counts_right_learned": 626, "contact_pixel": 571},
                  NEW_SET: {"counts_right_learned": 626, "contact_pixel": 623}, "picks_that_differ": 52,
                  "source": str(D9_RUN / "summary.json")}
BLIND_ON_RECORD = {OLD_SET: {"counts_right_p1cv_sheet": 592, "contact_p1cv_sheet_older_rule": 571,
                             "source": str(ROOT / "paper1-p1cv-blind-626" / "blind-read.json")}}
SOURCE_NAMES = tuple(dict.fromkeys(
    dd.SOURCE_NAMES
    + ("paper1-p1cv-626", "paper1-d9-pick", "pick-ct", "best-of-4", "try-0", "try-1", "try-2", "try-3", "tries", "p1cv", "p1ct",
       "pick", "picked", "old", "new", "both", "d9_pick", "d9-pick")))
BRIEF = da.BRIEF
resolve = cy.resolve


# ---------------------------------------------------------------------------------------------------------------------------------------
# items


def try_path(k, s, j):
    return Path(str(TRIES).format(j=j)) / f"count-{k}" / f"{s + TRY_OFFSET * j:06d}.png"


def pick_checks(cs):
    """Both picks per case, checked against the D9 summary, both picks.json files, the rules and the saved tries."""
    summary = json.loads((D9_RUN / "summary.json").read_text())
    ident, gate = summary.get("identity_old_rule") or {}, summary.get("gate_to_blind_round") or {}
    problems = []
    if summary.get("cases") != 626 or summary.get("max_tries") != N_TRIES or summary.get("tries_dir") != str(TRIES):
        problems.append(f"D9 summary: cases {summary.get('cases')}, max_tries {summary.get('max_tries')}, "
                        f"tries_dir {summary.get('tries_dir')}")
    if not ident.get("holds") or ident.get("cases_with_the_same_old_pick") != 626 or ident.get("old_picks") != str(OLD_PICKS):
        problems.append(f"D9 old-rule identity: {ident}")
    if not gate.get("go"):
        problems.append(f"D9 gate did not go: {gate}")
    if problems:
        raise SystemExit("; ".join(problems))
    old = {(p["count"], p["seed"]): p for p in json.loads(OLD_PICKS.read_text())}
    new = {(p["count"], p["seed"]): p for p in json.loads((D9_RUN / "picks.json").read_text())}
    if sorted(old) != sorted(cs) or sorted(new) != sorted(cs):
        raise SystemExit(f"picks.json cover: old {len(old)}, new {len(new)}, split {len(cs)}")
    out, bad = {}, []
    for k, s in cs:
        o, n = old[(k, s)], new[(k, s)]
        jo, jn = o["try_by_n"][str(N_TRIES)], n["try_by_n_both"][str(N_TRIES)]
        ok = [tuple(n["learned"][j]) == (k, k) for j in range(N_TRIES)]
        touch = n["pixel_contact"]
        first_ok = next((j for j in range(N_TRIES) if ok[j]), 0)
        rule_new = next((j for j in range(N_TRIES) if ok[j] and touch[j]), first_ok)
        if n["try_by_n_old"][str(N_TRIES)] != jo or o["counter"] != "learned-finished" or first_ok != jo:
            bad.append(f"count {k} seed {s}: old pick {jo}, D9's old {n['try_by_n_old'][str(N_TRIES)]}, rule {first_ok}")
        if rule_new != jn:
            bad.append(f"count {k} seed {s}: new pick {jn}, rule {rule_new}")
        po, pn = OLD / f"count-{k}" / f"{s:06d}.png", NEW / f"count-{k}" / f"{s:06d}.png"
        bo, bn = po.read_bytes(), pn.read_bytes()
        if bo != try_path(k, s, jo).read_bytes() or bn != try_path(k, s, jn).read_bytes():
            bad.append(f"count {k} seed {s}: a picked picture differs from its try")
        if (jo == jn) != (bo == bn):
            bad.append(f"count {k} seed {s}: tries {jo}, {jn} but bytes identical {bo == bn}")
        out[(k, s)] = {"old_try": jo, "new_try": jn, "old_path": str(po), "new_path": str(pn)}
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
        if p["old_try"] == p["new_try"]:
            j = p["old_try"]
            items.append({"row": SAME_ROW, "sets": [OLD_SET, NEW_SET], **base, "path": p["old_path"], "also_path": p["new_path"],
                          "try": j, "try_seed": s + TRY_OFFSET * j, "try_path": str(try_path(k, s, j))})
        else:
            for row, j, path in ((OLD_SET, p["old_try"], p["old_path"]), (NEW_SET, p["new_try"], p["new_path"])):
                items.append({"row": row, "sets": [row], **base, "path": path, "try": j, "try_seed": s + TRY_OFFSET * j,
                              "try_path": str(try_path(k, s, j))})
    ctl = cy.controls()
    dd_ctl = sorted(it["path"] for it in json.loads((P1DD / "items.json").read_text())["items"] if it["row"] == CTL)
    if sorted(c["path"] for c in ctl) != dd_ctl:
        raise SystemExit("the 60 controls differ from P1-dd's")
    items += ctl
    missing = [it["path"] for it in items if not Path(it["path"]).is_file()]
    differ = [v for v in picks.values() if v["old_try"] != v["new_try"]]
    summary = {"items": len(items), **{r: sum(it["row"] == r for it in items) for r in ROWS}, CTL: len(ctl),
               "cases": len(cs), "cases_same_pick": len(cs) - len(differ), "cases_picks_differ": len(differ),
               "rule_for_shared_pictures": "a case whose two rules picked the same try shows one picture; its call counts for both sets",
               "new_try_when_differ": {str(j): sum(v["new_try"] == j for v in differ) for j in range(N_TRIES)},
               "old_try_when_differ": {str(j): sum(v["old_try"] == j for v in differ) for j in range(N_TRIES)},
               "controls_same_as_p1dd_p1dc_p1da_p1cy": True, "missing_files": len(missing),
               "control": {"source": str(cy.F08_TRUTH), "pictures": str(cy.F08 / "renders-64" / cy.F08_SET),
                           "touching": sum(c["truth_touching"] for c in ctl), "apart": sum(not c["truth_touching"] for c in ctl),
                           "per_count": {k: sum(c["count"] == k for c in ctl) for k in COUNTS}, "seed": cy.CONTROL_SEED,
                           "drawn_by": "paper1_cy_blind.controls()"},
               "sources": {OLD_SET: str(OLD), NEW_SET: str(NEW), "tries": str(TRIES), "old_picks": str(OLD_PICKS),
                           "new_picks": str(D9_RUN / "picks.json")},
               "pick_checks": {"d9_summary_identity_and_gate": True, "old_pick_equals_pick_ct_at_4": True,
                               "new_pick_follows_its_rule": True, "every_picture_byte_identical_to_its_try": True,
                               "same_try_iff_byte_identical": True},
               "compute": "both picks read the same four saved P1-ct tries per case (paper1-p1cv-626/tries); network calls per picture "
                          "are equal by construction"}
    (folder / "items.json").write_text(json.dumps({"set": "evaluation", "summary": summary, "items": items}, indent=1) + "\n")
    print(json.dumps(summary), flush=True)
    if missing:
        print("missing, first:", missing[:1])
        raise SystemExit(1)


# ---------------------------------------------------------------------------------------------------------------------------------------
# build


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
    key_path.write_text(json.dumps({"rule": "D9: P1-da's brief (P1-cy contact rule and P1-cx count rules); a shared picture's call "
                                            "counts for both sets", "scale": SCALE, "shuffle_seed": SHUFFLE_SEED, "key": key},
                                   indent=1) + "\n")
    print(json.dumps({"pictures": len(key), "sheet": str(sheet), "key": str(key_path), "size": 64 * SCALE,
                      "names_checked_against_earlier_sheets": True}), flush=True)


# ---------------------------------------------------------------------------------------------------------------------------------------
# lists


def leak_patterns(key):
    pats = da.leak_patterns(key)    # paper1_sheets patterns (rows, paths, files, seeds), each try's path, file and seed, P1-da's names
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


def outcome(old, new, p_contact):
    """The design's outcome lines, in the registered order. old, new: {'counts_right', 'contact'} blind numbers."""
    gain = new["contact"] - old["contact"]
    fall = old["counts_right"] - new["counts_right"]
    if fall > MAX_COUNTS_FALL:
        return "fail", f"counts right {fall} below the old pick's, more than {MAX_COUNTS_FALL}"
    if gain >= MIN_CONTACT_GAIN and p_contact < MAX_P:
        return "pass", f"contact {gain} above the old pick's (at least {MIN_CONTACT_GAIN}), McNemar p {p_contact:.4g} below {MAX_P}"
    if abs(gain) <= NULL_BAND:
        return "null", f"contact {gain:+d} against the old pick's, within {NULL_BAND} either way"
    if gain >= MIN_CONTACT_GAIN:
        return "not a pass", f"contact {gain} above the old pick's but McNemar p {p_contact:.4g} not below {MAX_P}"
    return "not a pass", f"contact {gain:+d} against the old pick's, {MIN_CONTACT_GAIN} or more below; the design names no word"


def cmd_read(args):
    import exp_f_blind as eb
    import exp_f_common as fc
    import paper1_count_read as pcr
    import paper1_sample as ps
    folder = resolve(args.run)
    out_path = folder / "blind-read.json"
    if out_path.exists():
        raise SystemExit(f"{out_path} exists; refusing to overwrite")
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
    differ = [i for i, c in enumerate(cs) if ent[OLD_SET][c]["picture"] != ent[NEW_SET][c]["picture"]]
    yes = lambda c, f: c[f] == "yes"  # noqa: E731
    out = {"sheet": str(folder), "cases": len(cs), "cases_picks_differ": len(differ),
           "call_rule": "list reviewer's call; contact = touching yes; counts right = (red_count, blue_count) == (k, k); a case whose two "
                        "rules picked the same try shows one picture, and its call counts for both sets; overlap calls for agreement and "
                        "their lists' control accuracy only", "sets": {}}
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
                          "wrong_split": kinds.count("wrong split")}
    m_contact = fc.mcnemar(vec[NEW_SET]["contact"], vec[OLD_SET]["contact"])
    m_counts = fc.mcnemar(vec[NEW_SET]["counts"], vec[OLD_SET]["counts"])
    o, n = out["sets"][OLD_SET], out["sets"][NEW_SET]
    word, why = outcome(o, n, m_contact["p_a_better"])
    out["outcome"] = {"word": word, "why": why,
                      "contact": {"new": n["contact"], "old": o["contact"], "gain": n["contact"] - o["contact"],
                                  "only_new": m_contact["only_a"], "only_old": m_contact["only_b"],
                                  "p_new_better": m_contact["p_a_better"], "p_old_better": m_contact["p_b_better"]},
                      "counts_right": {"new": n["counts_right"], "old": o["counts_right"], "fall": o["counts_right"] - n["counts_right"],
                                       "only_new": m_counts["only_a"], "only_old": m_counts["only_b"],
                                       "p_new_better": m_counts["p_a_better"], "p_old_better": m_counts["p_b_better"]},
                      "bar": {"pass": f"contact gain >= {MIN_CONTACT_GAIN}, counts fall <= {MAX_COUNTS_FALL}, one-sided exact McNemar "
                                      f"on contact (new better) p < {MAX_P}",
                              "null": f"contact within {NULL_BAND} either way", "fail": f"counts fall > {MAX_COUNTS_FALL}",
                              "order": "fail, pass, null, otherwise not a pass with the reason",
                              "source": "artifacts/notes/paper-1-investigation/review-experiment-designs.md, D9"},
                      "prediction_deciding_nothing": PREDICTION}
    out["cases_picks_differ_deciding_nothing"] = {
        s: {"cases": len(differ), "contact": sum(vec[s]["contact"][i] for i in differ),
            "counts_right": sum(vec[s]["counts"][i] for i in differ)} for s in SETS}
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
        pix[s] = {"pixel_contact": int(p.sum()), "pixel_contact_on_record": PICK_ON_RECORD[s]["contact_pixel"],
                  "pixel_yes_blind_yes": int((p & b).sum()), "pixel_yes_blind_no": int((p & ~b).sum()),
                  "pixel_no_blind_yes": int((~p & b).sum()), "pixel_no_blind_no": int((~p & ~b).sum())}
    pc = ps.contact(pcr.load_paths([e["path"] for e in ctl]), empty).numpy().astype(bool)
    pix["controls_against_truth"] = {"right": int(sum(bool(x) == e["truth_touching"] for x, e in zip(pc, ctl))), "pictures": len(ctl)}
    pix["rule"] = (f"paper1_sample.contact: red R - B > {ps.COLOUR_MARGIN}, blue B - R > {ps.COLOUR_MARGIN} among foreground pixels "
                   f"(any channel > {ps.MASK_THRESHOLD} from the mean empty scene); some blue pixel within 1 pixel (3 x 3) of a red one")
    out["pixel_rule_for_reference_deciding_nothing"] = pix
    out["on_record"] = {"pick_learned_and_pixel": PICK_ON_RECORD, "blind_earlier_sheets": BLIND_ON_RECORD}
    fc.write_json(out_path, out)
    print(json.dumps({k: out[k] for k in ("sets", "outcome", "cases_picks_differ_deciding_nothing", "overlap_agreement")}, indent=1),
          flush=True)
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
