#!/usr/bin/env python3
"""Paper 1, P1-dd: P1-cz's single try against the joint model, at equal tries and at equal network calls, blind on one sheet of the
626 evaluation touching cases (supervisor page, entry 'P1-dd registered', 2026-12-04 15:24 UTC; registered before any sheet existed;
no sampling, all three sets already drawn). The sheet is built as P1-da's (paper1_da_blind.py, launch_p1da_blind.sh, commit 2748e721)
extended to three sets: P1-da's brief word for word (counts and P1-cy's strict contact rule), 8x nearest-neighbour enlargement, the
same 60 renderer-known controls, fresh names and seeds.

The three sets (the same 626 case seeds):
  P1-cz single try        paper1-p1dc-626/rows (paper1_dc_blind.CZ): P1-ct with the second application of the correction at 0.5 on
                          steps 16 to 31; items checks its run records and weight-1 identities as P1-dc's items did
                          (paper1_dc_blind.cz_checks); network calls per picture expert_calls_per_picture + delta_calls_per_picture
                          per count from rows-c1..c3/summary.json, weighted by cases.
  tuned joint, 1 try      paper1-exp-f05-rival-tuning/final/ema0.100-0001003-g2.0-r10 (paper1_cx_blind.JT, EXP-F-05's chosen
                          setting, as P1-cx used it); network calls per picture as its summary.json recorded them
                          (paper1_cx_blind.compute(): main network and its autoguidance guide, 2 per evaluation).
  joint best of 5         paper1-p1bv-joint-learned-pick/best-of-5 (paper1_da_blind.JB, P1-bv's learned-counter pick over EXP-F-04's
                          five saved default joint tries, as P1-da used it); every pick and file check of
                          paper1_da_blind.joint_tries is a stop here too; network calls per picture the five tries' logged evaluations
                          summed per case, mean over cases (P1-da's registered figure).
  items checks, each a stop: each folder holds the 626 split names per count; the tuned joint summary.json says 626 cases; the 60
  controls are P1-dc's (and so P1-da's and P1-cy's) by path. Cases whose pictures are byte-identical between any two sets are counted.

The calibration control (renderer_control): paper1_cy_blind.controls(), the same 60 EXP-F-08 renders P1-cy, P1-da and P1-dc used (30
touching, 30 apart, k red and k blue for k = 1, 2, 3). Count accuracy on them is reported beside contact accuracy.

Sheet (fresh, nothing reused from an earlier sheet):
  pictures   64 by 64 enlarged 8 times by nearest neighbour to 512 by 512, saved from pixels (no text chunk travels) under a fresh
             letter-only name (paper1_sheets.neutral_names with SHUFFLE_SEED 1320; which item gets which name by
             random.Random(SHUFFLE_SEED + 1)); names are checked against every earlier sheet's key.json and must not repeat one.
             sheet/ holds the PNGs and nothing else; key.json, items.json, lists.json and sets.json sit outside it.
  lists      N_LISTS = 21 lists of 92 or 93 (1,938 pictures): the 60 controls, shuffled by random.Random(LIST_SEED), dealt in turn to
             lists 1 to 21, then the 1,878 set pictures, shuffled by the same generator, dealt on from where the controls stopped;
             each list in name order. Every picture is on exactly one list.
  overlap    o1 and o2, 194 pictures in all (10 percent): random.Random(OVERLAP_SEED) samples 188 of the 1,878 set pictures and 6
             of the 60 controls; each overlap list takes half of each, in name order.
  brief      calls/reviewer-brief.md: P1-da's BRIEF word for word (paper1_da_blind.BRIEF); CSV header
             picture,red_count,blue_count,touching,blended.
  leaks      every file name, file text and PNG text chunk under sheet/ and calls/ searched for row names, source paths and file
             names (the best-of-5 copy and the try it came from), seeds as 6-digit stems and as numbers (case seeds and try seeds),
             and the source folder names; check.json holds hit counts per folder; any hit exits 1. calls/ must hold no CSV.
  Seeds SHUFFLE_SEED 1320 (and 1321), OVERLAP_SEED 1322, LIST_SEED 1324: none used by an earlier sheet (P1-dc used 1310 to 1314;
  every key.json under paper1/ holds a shuffle seed of 1310 or below, or 20261203). 1323 is reserved for symmetry with P1-cy, P1-da
  and P1-dc and draws nothing: the controls are P1-cy's draw.

read (choices fixed here before any call exists):
  call       each picture's call is its own list's reviewer's (calls-list-NN.csv); the overlap calls (calls-list-oN.csv) are used only
             for agreement and for those lists' control accuracy. A missing file, pictures that differ from the list, a touching or
             blended value outside yes/no, or a count that is not a whole number stops the read (exit 1) naming the file.
  contact    touching == yes; blended reported beside it, and blended yes with touching no (read as written, not corrected).
  counts     right when red_count == k and blue_count == k; misses split as P1-cx's reader does (paper1_cx_blind.kind): too many
             (red + blue > 2k), too few (< 2k), wrong split (= 2k, not (k, k)).
  claims     the three registered claims, each judged on its own, none depends on another; each holds when P1-cz's number is
             higher and the one-sided exact McNemar (exp_f_common.mcnemar, P1-cz as a) p_a_better is below MAX_P (0.05):
               1  counts right higher for P1-cz than the tuned joint single try
               2  contact higher for P1-cz than the tuned joint single try
               3  contact higher for P1-cz than the joint best of 5
  counts     against the joint best of 5: counts right per set and the exact McNemar both ways (p that P1-cz is better, p that the
             joint best of 5 is better), reported with no bar.
  paired     the tuned joint single try against the joint best of 5, counts right and contact, reported, deciding nothing.
  compute    network calls per picture for each set (items.json's summary, from the run logs).
  control    accuracy of the touching call against the renderer truth: overall with an exact binomial interval, on touching truth
             and apart truth separately, and per list (21 main lists and o1, o2); a list below CONTROL_FLAG (0.85) is flagged;
             flags are reported and change nothing. Counts right on the controls ((k, k) by the renderer) reported the same way.
  overlap    agreement between the two reviewers of each overlap picture: same touching, same blended, same counts right, same
             (red, blue) pair, per row.
  pixel      for reference, deciding nothing: paper1_sample.contact on each set's 626 pictures and its 2 by 2 against this read's
             call; on the controls, the pixel rule against the truth.
  on record  the learned counter's read of P1-cz (paper1-p1dc-626/read-learned/count-read.json, copied in), of the tuned joint (454
             counts right, contact 524) and of the joint best of 5 (617, 501); earlier blind reads of each set; the predictions.
  Writes blind-read.json; refuses to overwrite.

recheck    the leak check of the lists stage run again over the existing sheet/ and calls/ with this file's patterns, written to
           check-recheck.json beside check.json (refuses to overwrite; check.json stays as the lists stage wrote it); exits 1 on any
           hit, a CSV in calls/, or a picture not on exactly one main list. The sheet's first build (commit b1d54a68) listed this
           sheet's own name, p1dd, as a source name, which matched the folder path in the brief; p1dd names no set or source and was
           dropped from SOURCE_NAMES, and recheck is the check of record.

  bash launch_p1dd_blind.sh             (items, build, lists)
  python paper1_dd_blind.py recheck --run paper1-p1dd-blind-626
  python paper1_dd_blind.py read --run paper1-p1dd-blind-626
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
import paper1_dc_blind as dc  # noqa: E402
import paper1_sheets as sh  # noqa: E402

ROOT = sh.PAPER1_ROOT
CZ_RUN, CZ = dc.CZ_RUN, dc.CZ
JT = cx.JT
JB, P1BV = da.JB, da.P1BV
P1DC = ROOT / "paper1-p1dc-blind-626"
CZ_SET, JT_SET, JB_SET, CTL = dc.CZ_SET, cx.JT_SET, da.JB_SET, cy.CTL
SETS = (CZ_SET, JT_SET, JB_SET)
SOURCE_DIR = {CZ_SET: CZ, JT_SET: JT, JB_SET: JB}
COUNTS = cx.COUNTS
SCALE = da.SCALE                # 8: 64 x 64 shown at 512 x 512, nearest neighbour
SHUFFLE_SEED, OVERLAP_SEED, LIST_SEED = 1320, 1322, 1324
N_LISTS = 21                    # 1,938 pictures, 92 or 93 per list
OVERLAP_PERCENT = da.OVERLAP_PERCENT
YESNO, NUMBERS, FIELDS = da.YESNO, da.NUMBERS, da.FIELDS
MAX_P = 0.05                    # each claim: higher for P1-cz with one-sided exact McNemar p below 0.05
CONTROL_FLAG = da.CONTROL_FLAG  # 0.85: a list whose control contact accuracy is below this is flagged
CLAIMS = (("1_counts_right_higher_for_p1cz_than_tuned_joint_single", "counts", JT_SET),
          ("2_contact_higher_for_p1cz_than_tuned_joint_single", "contact", JT_SET),
          ("3_contact_higher_for_p1cz_than_joint_best5", "contact", JB_SET))
PREDICTION = {"1": "holds by 50 to 80", "2": "holds by 5 to 20", "3": "holds by 30 to 45",
              "counts_against_joint_best5": "the joint best of 5 leads by 70 to 100"}
LEARNED_ON_RECORD = {JT_SET: {"counts_right": 454, "contact_pixel": 524}, JB_SET: {"counts_right": 617, "contact_pixel": 501}}
BLIND_ON_RECORD = {CZ_SET: {"counts_right_p1dc_sheet": 521, "contact_strict_p1dc_sheet": 546},
                   JT_SET: {"counts_right_p1cx_sheet": 450, "contact_p1cx_sheet_older_rule": 554, "contact_strict_p1cy_sheet": 538},
                   JB_SET: {"counts_right_p1da_sheet": 607, "contact_strict_p1da_sheet": 507}}
SOURCE_NAMES = tuple(dict.fromkeys(
    dc.SOURCE_NAMES + da.SOURCE_NAMES + cy.SOURCE_NAMES
    + ("paper1-p1dc-626", "paper1-exp-f05-rival-tuning", "ema0.100-0001003-g2.0-r10", "exp_f05", "tuned", "p1dc")))
BRIEF = da.BRIEF
resolve = cy.resolve


# ---------------------------------------------------------------------------------------------------------------------------------------
# items


def cmd_items(args):
    folder = resolve(args.run)
    if (folder / "items.json").exists():
        raise SystemExit(f"{folder / 'items.json'} exists; refusing to overwrite")
    cs = cx.cases()
    if len(cs) != 626:
        raise SystemExit(f"the split holds {len(cs)} evaluation touching cases, not 626")
    for k in COUNTS:
        want = sorted(f"{s:06d}.png" for kk, s in cs if kk == k)
        got = {s: sorted(p.name for p in (SOURCE_DIR[s] / f"count-{k}").glob("*.png")) for s in SETS}
        if any(v != want for v in got.values()):
            raise SystemExit(f"count {k}: " + ", ".join(f"{s} {len(v)}" for s, v in got.items()) + f", split {len(want)}; names differ")
    cz_compute = dc.cz_checks()
    jt_compute = cx.compute()[JT_SET]
    if jt_compute["cases"] != 626:
        raise SystemExit(f"tuned joint summary.json: {jt_compute['cases']} cases, expected 626")
    picks = json.loads((P1BV / "picks.json").read_text())
    tries, jb_compute = da.joint_tries(picks)
    if sorted(tries) != sorted(cs):
        raise SystemExit("P1-bv picks.json does not cover the 626 cases")
    folder.mkdir(parents=True, exist_ok=True)
    items = []
    identical = {f"{a}__{b}": 0 for i, a in enumerate(SETS) for b in SETS[i + 1:]}
    for k, s in cs:
        paths = {x: SOURCE_DIR[x] / f"count-{k}" / f"{s:06d}.png" for x in SETS}
        data = {x: p.read_bytes() for x, p in paths.items()}
        for pair in identical:
            a, b = pair.split("__")
            identical[pair] += int(data[a] == data[b])
        items.append({"row": CZ_SET, "sets": [CZ_SET], "seed": s, "count": k, "side": "touching", "path": str(paths[CZ_SET])})
        items.append({"row": JT_SET, "sets": [JT_SET], "seed": s, "count": k, "side": "touching", "path": str(paths[JT_SET])})
        items.append({"row": JB_SET, "sets": [JB_SET], "seed": s, "count": k, "side": "touching", "path": str(paths[JB_SET]),
                      **tries[(k, s)]})
    ctl = cy.controls()
    dc_ctl = sorted(it["path"] for it in json.loads((P1DC / "items.json").read_text())["items"] if it["row"] == CTL)
    if sorted(c["path"] for c in ctl) != dc_ctl:
        raise SystemExit("the 60 controls differ from P1-dc's")
    items += ctl
    missing = [it["path"] for it in items if not Path(it["path"]).is_file()]
    summary = {"items": len(items), **{x: sum(it["row"] == x for it in items) for x in SETS}, CTL: len(ctl),
               "controls_same_as_p1dc_p1da_p1cy": True, "cases_byte_identical": identical, "missing_files": len(missing),
               "control": {"source": str(cy.F08_TRUTH), "pictures": str(cy.F08 / "renders-64" / cy.F08_SET),
                           "touching": sum(c["truth_touching"] for c in ctl), "apart": sum(not c["truth_touching"] for c in ctl),
                           "per_count": {k: sum(c["count"] == k for c in ctl) for k in COUNTS}, "seed": cy.CONTROL_SEED,
                           "drawn_by": "paper1_cy_blind.controls()"},
               "sources": {CZ_SET: str(CZ), JT_SET: str(JT), JB_SET: str(JB), "joint_tries": str(da.F04 / "try-{j}")},
               "pick_checks": {"picks_json_cases": len(picks), "counter": "learned-finished", "every_pick_follows_the_rule": True,
                               "every_picture_byte_identical_to_its_try": True},
               "compute": {CZ_SET: cz_compute, JT_SET: jt_compute, JB_SET: jb_compute}}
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
    key_path.write_text(json.dumps({"rule": "P1-dd: P1-da's brief (P1-cy contact rule and P1-cx count rules)",
                                    "scale": SCALE, "shuffle_seed": SHUFFLE_SEED, "key": key}, indent=1) + "\n")
    print(json.dumps({"pictures": len(key), "sheet": str(sheet), "key": str(key_path), "size": 64 * SCALE,
                      "names_checked_against_earlier_sheets": True}), flush=True)


# ---------------------------------------------------------------------------------------------------------------------------------------
# lists


def leak_patterns(key):
    pats = da.leak_patterns(key)    # paper1_sheets patterns, the best-of-5 try paths, files and seeds, P1-da's source names
    for s in SOURCE_NAMES:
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
        sets.setdefault(e["row"], []).append({"picture": e["picture"], "seed": e["seed"], "count": e["count"],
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
                         **{s: sum(row_of[x] == s for x in v) for s in SETS}} for n, v in written.items()},
           "assignment": written, "pictures_on_sheet": len(on_sheet), "pictures_listed": len(listed),
           "every_picture_once": listed == on_sheet, "sheet_holds_only_png": all(n.endswith(".png") for n in on_sheet),
           "overlap": len(om) + len(oc), "overlap_controls": len(oc), "sets": {k: len(v) for k, v in sets.items()},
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
    (out_path).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "source_names"}), flush=True)
    bad = (sheet_hits or calls_hits or csv_in_calls or not out["every_picture_once"] or not out["list_files_match_lists_json"]
           or not out["brief_is_p1da_brief_word_for_word"])
    raise SystemExit(1 if bad else 0)


# ---------------------------------------------------------------------------------------------------------------------------------------
# read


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
    ent = {s: {(e["count"], e["seed"]): e for e in key if e["row"] == s} for s in SETS}
    if any(sorted(v) != sorted(cs) for v in ent.values()) or len(cs) != 626:
        raise SystemExit("a set does not cover the 626 cases")
    yes = lambda c, f: c[f] == "yes"  # noqa: E731
    out = {"sheet": str(folder), "cases": len(cs), "call_rule": "list reviewer's call; contact = touching yes; counts right = "
           "(red_count, blue_count) == (k, k); overlap calls for agreement and their lists' control accuracy only", "sets": {}}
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
    field = {"counts": "counts_right", "contact": "contact"}
    out["claims"] = {}
    for name, what, other in CLAIMS:
        m = fc.mcnemar(vec[CZ_SET][what], vec[other][what])
        a, b = out["sets"][CZ_SET][field[what]], out["sets"][other][field[what]]
        out["claims"][name] = {"measure": field[what], "p1cz": a, other: b, "difference": a - b, "only_p1cz": m["only_a"],
                               f"only_{other}": m["only_b"], "p_p1cz_better": m["p_a_better"], "max_p": MAX_P,
                               "holds": a > b and m["p_a_better"] < MAX_P,
                               "prediction_deciding_nothing": PREDICTION[name[0]]}
    m = fc.mcnemar(vec[CZ_SET]["counts"], vec[JB_SET]["counts"])
    a, b = out["sets"][CZ_SET]["counts_right"], out["sets"][JB_SET]["counts_right"]
    out["counts_against_joint_best5_both_ways_no_bar"] = {"p1cz": a, JB_SET: b, "difference": a - b, "only_p1cz": m["only_a"],
                                                          f"only_{JB_SET}": m["only_b"], "p_p1cz_better": m["p_a_better"],
                                                          f"p_{JB_SET}_better": m["p_b_better"],
                                                          "prediction_deciding_nothing": PREDICTION["counts_against_joint_best5"]}
    out["paired_tuned_joint_vs_joint_best5_deciding_nothing"] = {}
    for what in ("counts", "contact"):
        m = fc.mcnemar(vec[JT_SET][what], vec[JB_SET][what])
        out["paired_tuned_joint_vs_joint_best5_deciding_nothing"][field[what]] = {
            JT_SET: m["a_right"], JB_SET: m["b_right"], f"only_{JT_SET}": m["only_a"], f"only_{JB_SET}": m["only_b"],
            f"p_{JT_SET}_better": m["p_a_better"], f"p_{JB_SET}_better": m["p_b_better"]}
    out["network_calls_per_picture"] = json.loads((folder / "items.json").read_text())["summary"]["compute"]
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
                      "flag_rule": f"list control contact accuracy below {CONTROL_FLAG}; reported, does not change any claim"}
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
                                            for r in SETS + (CTL,)}}
    # pixel rule, for reference
    empty = ps.load_mean_empty(pcr.MEAN_EMPTY)
    pix = {}
    for s in SETS:
        p = ps.contact(pcr.load_paths([ent[s][k]["path"] for k in cs]), empty).numpy().astype(bool)
        b = np.asarray(vec[s]["contact"], bool)
        pix[s] = {"pixel_contact": int(p.sum()),
                  "pixel_yes_blind_yes": int((p & b).sum()), "pixel_yes_blind_no": int((p & ~b).sum()),
                  "pixel_no_blind_yes": int((~p & b).sum()), "pixel_no_blind_no": int((~p & ~b).sum())}
    pc = ps.contact(pcr.load_paths([e["path"] for e in ctl]), empty).numpy().astype(bool)
    pix["controls_against_truth"] = {"right": int(sum(bool(x) == e["truth_touching"] for x, e in zip(pc, ctl))), "pictures": len(ctl)}
    pix["rule"] = (f"paper1_sample.contact: red R - B > {ps.COLOUR_MARGIN}, blue B - R > {ps.COLOUR_MARGIN} among foreground pixels "
                   f"(any channel > {ps.MASK_THRESHOLD} from the mean empty scene); some blue pixel within 1 pixel (3 x 3) of a red one")
    out["pixel_rule_for_reference_deciding_nothing"] = pix
    learned = CZ_RUN / "read-learned" / "count-read.json"
    out["on_record"] = {"learned_counter": {CZ_SET: {"source": str(learned),
                                                     "read": json.loads(learned.read_text()) if learned.is_file() else None},
                                            **LEARNED_ON_RECORD},
                        "blind_earlier_sheets": BLIND_ON_RECORD}
    fc.write_json(out_path, out)
    print(json.dumps({k: out[k] for k in ("sets", "claims", "counts_against_joint_best5_both_ways_no_bar", "overlap_agreement")},
                     indent=1), flush=True)
    print(json.dumps({s: v["network_calls_per_picture"] for s, v in out["network_calls_per_picture"].items()}), flush=True)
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
