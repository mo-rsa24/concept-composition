#!/usr/bin/env python3
"""Paper 1, P1-dm: P1-dk's single try against P1-cz's single try, blind on one sheet of the 626 evaluation touching cases (supervisor
page, 2026-12-05 07:40 UTC, entry 'P1-dk PASSES its screen ... P1-dm registered (blind round, bar fixed now)'; registered before any
P1-dk picture on the 626 existed). The sheet is built as P1-dc's, P1-dd's and D9's (paper1_dc_blind.py, paper1_dd_blind.py,
paper1_d9_blind.py): P1-da's brief word for word (counts and P1-cy's strict contact rule), 8x nearest-neighbour enlargement, the same
60 renderer-known controls, fresh names and seeds. Everything below is fixed before any call exists.

The two sets (the same 626 case seeds, P1-cu's, P1-dc's):
  P1-cz single try   paper1-p1dc-626/rows (paper1_dc_blind.CZ): paper1_halved_look_undo.py --late-weight 0.5, launch_p1dc.sh (commit
                     33432df7); items checks its run records and weight-1 identities as P1-dc's items did (paper1_dc_blind.cz_checks).
  P1-dk single try   paper1-p1dm-626/rows: paper1_autoguide_look_undo.py --placement a --guide-weight 1.5 --guide-steps 23-31
                     --late-weight 0.5 (P1-cz with autoguidance on sampler steps 23 to 31), launch_p1dm.sh (commit 7f4119d6, sampler
                     code unchanged since 249b5859), one count per job, batches of 128, as P1-dc drew P1-cz.
  items checks, each a stop: both folders hold the 626 split names per count; P1-dk's rows-c<k>/summary.json say mode
  b442-look-undo-both, late weight 0.5, placement a, guide weight 1.5, guide steps 23-31 (window 23 to 31), the evaluation split's
  touching side with no limit, and each count's case number; every count's identity passed: identity-c<k>/summary.json says guide
  steps none on the first 128 cases, and identity-c<k>-same/same-bytes.json is identical on 128 of 128 against P1-cz's 626 rows.
  Cases whose two pictures are byte-identical are counted.
  network calls per picture, from what the runs logged: P1-cz expert_calls_per_picture + delta_calls_per_picture per count weighted by
  cases (paper1_dc_blind.cz_checks); P1-dk network_calls_per_picture per count (the autoguide wrapper's counted rule) weighted by cases.

The calibration control (renderer_control): paper1_cy_blind.controls(), the same 60 EXP-F-08 renders P1-cy, P1-da, P1-dc, P1-dd and D9
used (30 touching, 30 apart, k red and k blue for k = 1, 2, 3); items checks they are D9's 60 by path.

Sheet (fresh, nothing reused from an earlier sheet):
  pictures   64 by 64 enlarged 8 times by nearest neighbour to 512 by 512, saved from pixels (no text chunk travels) under a fresh
             letter-only name (paper1_sheets.neutral_names with SHUFFLE_SEED 1370; which item gets which name by
             random.Random(SHUFFLE_SEED + 1)); names are checked against every earlier sheet's key.json, at paper1/<run>/key.json and
             one folder deeper (paper1/<run>/<part>/key.json, where the screen sheets keep theirs), and must not repeat one; the
             build also stops if any of those key.json files records a shuffle seed in SEEDS_USED_HERE (1370 to 1374).
             sheet/ holds the PNGs and nothing else; key.json, items.json, lists.json and sets.json sit outside it.
  lists      N_LISTS = 14 lists of 93 or 94 (1,312 pictures: 626 + 626 + 60, the size of P1-dc's sheet): the 60 controls, shuffled by
             random.Random(LIST_SEED), dealt in turn to lists 1 to 14, then the 1,252 set pictures, shuffled by the same generator,
             dealt on from where the controls stopped; each list in name order. Every picture is on exactly one list.
  overlap    o1 and o2, 132 pictures in all (10 percent): random.Random(OVERLAP_SEED) samples 126 of the 1,252 set pictures and 6 of
             the 60 controls; each overlap list takes half of each, in name order. 14 + 2 = 16 reviewer lists.
  brief      calls/reviewer-brief.md: P1-da's BRIEF word for word (paper1_da_blind.BRIEF); CSV header
             picture,red_count,blue_count,touching,blended.
  leaks      every file name, file text and PNG text chunk under sheet/ and calls/ searched for row names, source paths and file names,
             seeds as 6-digit stems and as numbers, and the source folder names; check.json holds hit counts per folder; any hit exits
             1. calls/ must hold no CSV. This sheet's own folder name (paper1-p1dm-blind-626) names no set and is not listed as a
             source name (P1-dd's lesson, commit f0268252); P1-dk's source folder paper1-p1dm-626 is listed and does not match it.
  Seeds SHUFFLE_SEED 1370 (and 1371), OVERLAP_SEED 1372, LIST_SEED 1374: none used by an earlier sheet (every key.json under paper1/
  holds a shuffle seed of 1350 or below, or 20261203; P1-dd used 1320 to 1324, D2 1340 to 1344, D9 1350 to 1354, D10 reserves 1360 to
  1364). 1373 is reserved for symmetry and draws nothing: the controls are P1-cy's draw.

read (the registered bar, in code here before any call exists):
  call       each picture's call is its own list's reviewer's (calls-list-NN.csv); the overlap calls (calls-list-oN.csv) are used only
             for agreement and for those lists' control accuracy. A missing file, pictures that differ from the list, a touching or
             blended value outside yes/no, or a count that is not a whole number stops the read (exit 1) naming the file.
  contact    touching == yes (P1-cy's strict rule in the brief); blended reported beside it, and blended yes with touching no (read as
             written, not corrected).
  counts     right when red_count == k and blue_count == k; misses split as P1-cx's reader does (paper1_cx_blind.kind): too many
             (red + blue > 2k), too few (< 2k), wrong split (= 2k, not (k, k)).
  KID        from paper1-p1dm-626/quality/p1dm-quality.json (investigation/p1dm_measure.py quality: qi_measure.kid_pair, KID x1000
             against real with its 2,000-sample bootstrap 95 percent interval, both sets read in one job); the read stops if the file
             is missing.
  outcome    judged in this order:
               fail      P1-dk's blind counts right below P1-cz's minus COUNTS_MARGIN (10), or P1-dk's blind contact below P1-cz's
                         minus CONTACT_MARGIN (10): counts or contact more than 10 below
               pass      counts right (P1-dk) >= counts right (P1-cz) - 10, and contact (P1-dk) >= contact (P1-cz) - 10, and KID x1000
                         on the 626 (P1-dk) <= (1 - KID_MIN_DROP) x KID (P1-cz), KID_MIN_DROP 0.25 (at least 25 percent below), and
                         the two 95 percent intervals apart (P1-dk's upper end below P1-cz's lower end)
               otherwise the registration names no word: "not a pass" with the reason (counts and contact within 10, KID less than
                         25 percent below or intervals touching), every number reported
             A pass makes P1-dk the single try; then it is compared blind with the tuned joint model.
  paired     one-sided exact McNemar both ways (exp_f_common.mcnemar, P1-dk as a, P1-cz as b) on counts right and on contact: cases
             only P1-dk gets right, only P1-cz, p that P1-dk is better, p that P1-cz is better; reported, deciding nothing.
  compute    network calls per picture for each side (items.json's summary, from the run logs).
  control    accuracy of the touching call against the renderer truth: overall with an exact binomial interval, on touching truth and
             apart truth separately, and per list (14 main lists and o1, o2); a list below CONTROL_FLAG (0.85) is flagged; flags are
             reported and change nothing. Counts right on the controls ((k, k) by the renderer) reported the same way.
  overlap    agreement between the two reviewers of each overlap picture: same touching, same blended, same counts right, same
             (red, blue) pair, per row.
  pixel      for reference, deciding nothing: paper1_sample.contact on each set's 626 pictures and its 2 by 2 against this read's call;
             on the controls, the pixel rule against the truth.
  learned    for reference, deciding nothing: the learned counter's read of both sets from paper1-p1dm-626/read-learned
             (count-read.json), copied in as written.
  on record  P1-cz's earlier blind reads on the 626 (P1-dc's sheet 521 counts right, 546 contact; P1-dd's 520, 548); P1-dk's screen on
             the 384 (learned counts right 322, pixel contact 338, KID x1000 298 [268, 332], against P1-cz's 323, 346, 647 [602, 695]);
             the prediction.
  Writes blind-read.json; refuses to overwrite.

recheck    the leak check of the lists stage run again over the existing sheet/ and calls/, written to check-recheck.json beside
           check.json (refuses to overwrite); exits 1 on any hit, a CSV in calls/, or a picture not on exactly one main list.

  bash launch_p1dm_blind.sh             (items, build, lists, recheck)
  python paper1_dm_blind.py read --run paper1-p1dm-blind-626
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
import paper1_dd_blind as dd  # noqa: E402
import paper1_sheets as sh  # noqa: E402

ROOT = sh.PAPER1_ROOT
CZ_RUN, CZ = dc.CZ_RUN, dc.CZ
DK_RUN = ROOT / "paper1-p1dm-626"
DK = DK_RUN / "rows"
QUALITY = DK_RUN / "quality" / "p1dm-quality.json"
D9 = ROOT / "paper1-d9-blind-626"
CZ_SET, DK_SET, CTL = dc.CZ_SET, "p1dk_single", cy.CTL
SETS = (CZ_SET, DK_SET)
SOURCE_DIR = {CZ_SET: CZ, DK_SET: DK}
COUNTS = cx.COUNTS
SCALE = da.SCALE                # 8: 64 x 64 shown at 512 x 512, nearest neighbour
SHUFFLE_SEED, OVERLAP_SEED, LIST_SEED = 1370, 1372, 1374
SEEDS_USED_HERE = range(1370, 1375)
N_LISTS = 14                    # 1,312 pictures, 93 or 94 per list
IDENTITY_CASES = 128            # the identity: the empty window on the first 128 cases of each count (one batch of 128)
OVERLAP_PERCENT = da.OVERLAP_PERCENT
NUMBERS = da.NUMBERS
CONTROL_FLAG = da.CONTROL_FLAG  # 0.85: a list whose control contact accuracy is below this is flagged
# the bar (supervisor page, 2026-12-05 07:40 UTC, P1-dm registered), fixed before any call
COUNTS_MARGIN = 10              # pass needs counts right (P1-dk) >= counts right (P1-cz) - 10; fail when more than 10 below
CONTACT_MARGIN = 10             # pass needs contact (P1-dk) >= contact (P1-cz) - 10; fail when more than 10 below
KID_MIN_DROP = 0.25             # pass needs KID on the 626 (P1-dk) at least 25 percent below P1-cz's ...
# ... with the two 95 percent intervals apart (P1-dk's upper end below P1-cz's lower end)
PREDICTION = "counts within 5, contact -2 to -10, KID about 300 against about 650 (P1-dm registration)"
GUIDE = {"placement": "a", "guide_weight": 1.5, "guide_steps": "23-31", "window": [23, 31]}
BLIND_ON_RECORD = {CZ_SET: {"p1dc_sheet": {"counts_right": 521, "contact": 546}, "p1dd_sheet": {"counts_right": 520, "contact": 548}}}
SCREEN_ON_RECORD = {"cases": "384 tuning touching cases, paper1-p1dk-screen (commit 249b5859)",
                    DK_SET: {"counts_right_learned": 322, "contact_pixel": 338, "kid_x1000": 298, "ci95_x1000": [268, 332]},
                    CZ_SET: {"counts_right_learned": 323, "contact_pixel": 346, "kid_x1000": 647, "ci95_x1000": [602, 695]}}
SOURCE_NAMES = tuple(dict.fromkeys(
    dc.SOURCE_NAMES + dd.SOURCE_NAMES
    + ("paper1-p1dc-626", "paper1-p1dm-626", "paper1-p1dk-screen", "paper1-p1di-guide-red", "paper1-p1di-guide-blue",
       "paper1-p1di-guide-empty", "identity-c1", "identity-c2", "identity-c3", "p1dk", "p1dj", "p1di", "p1cz_single", "p1dk_single",
       "autoguide", "autoguidance", "guide", "guided", "unguided", "s23-31", "23-31")))
BRIEF = da.BRIEF
resolve = cy.resolve


# ---------------------------------------------------------------------------------------------------------------------------------------
# items


def dk_checks():
    """P1-dk's run records per count (mode, late weight, guidance, split, cases) and its empty-window identity against P1-cz's rows."""
    sums, problems = [], []
    for k in COUNTS:
        n = sum(kk == k for kk, _ in cx.cases())
        s = json.loads((DK_RUN / f"rows-c{k}" / "summary.json").read_text())
        ag = s.get("autoguidance") or {}
        sc = s.get("seed_choice") or {}
        got = {"mode": s.get("mode"), "late_weight": s.get("late_weight"), "placement": ag.get("placement"),
               "guide_weight": ag.get("guide_weight"), "guide_steps": ag.get("guide_steps"), "window": ag.get("window"),
               "set": sc.get("set"), "side": sc.get("side"), "limit": sc.get("limit"), "cases": s.get("cases")}
        want = {"mode": "b442-look-undo-both", "late_weight": dc.LATE_WEIGHT, **GUIDE, "set": "evaluation", "side": "touching",
                "limit": None, "cases": n}
        problems += [f"rows-c{k} {f} {got[f]} (want {want[f]})" for f in want if got[f] != want[f]]
        i = json.loads((DK_RUN / f"identity-c{k}" / "summary.json").read_text())
        ia, isc = i.get("autoguidance") or {}, i.get("seed_choice") or {}
        if (ia.get("guide_steps"), ia.get("window"), ia.get("placement"), ia.get("guide_weight"), isc.get("limit"), i.get("cases")) \
                != ("none", [], "a", 1.5, IDENTITY_CASES, IDENTITY_CASES):
            problems.append(f"identity-c{k}: guide steps {ia.get('guide_steps')}, window {ia.get('window')}, limit {isc.get('limit')}, "
                            f"cases {i.get('cases')}")
        same = json.loads((DK_RUN / f"identity-c{k}-same" / "same-bytes.json").read_text())
        if not same.get("identical") or same.get("pictures") != IDENTITY_CASES or Path(same["b"]).resolve() != CZ.resolve():
            problems.append(f"identity count {k}: identical {same.get('identical')}, pictures {same.get('pictures')}, b {same.get('b')}")
        sums.append(s)
    if problems:
        raise SystemExit("P1-dk run records: " + "; ".join(problems))
    n = sum(s["cases"] for s in sums)
    return {"cases": n,
            "network_calls_per_picture": round(sum(s["cases"] * s["network_calls_per_picture"] for s in sums) / n, 3),
            "evaluations_per_picture": round(sum(s["cases"] * s["evaluations_per_picture"] for s in sums) / n, 3),
            "source": [str(DK_RUN / f"rows-c{k}" / "summary.json") for k in COUNTS],
            "rule": "network_calls_per_picture per count (the autoguide wrapper's counted rule: evaluations per picture x (5 + 3 x the "
                    "counted share of evaluations in the window)), weighted by cases",
            "identity_empty_window_first_128": [str(DK_RUN / f"identity-c{k}-same" / "same-bytes.json") for k in COUNTS]}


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
    cz_compute = dc.cz_checks()
    dk_compute = dk_checks()
    folder.mkdir(parents=True, exist_ok=True)
    items, identical = [], 0
    for k, s in cs:
        paths = {x: SOURCE_DIR[x] / f"count-{k}" / f"{s:06d}.png" for x in SETS}
        identical += int(paths[CZ_SET].read_bytes() == paths[DK_SET].read_bytes())
        for x in SETS:
            items.append({"row": x, "sets": [x], "seed": s, "count": k, "side": "touching", "path": str(paths[x])})
    ctl = cy.controls()
    d9_ctl = sorted(it["path"] for it in json.loads((D9 / "items.json").read_text())["items"] if it["row"] == CTL)
    if sorted(c["path"] for c in ctl) != d9_ctl:
        raise SystemExit("the 60 controls differ from D9's")
    items += ctl
    missing = [it["path"] for it in items if not Path(it["path"]).is_file()]
    summary = {"items": len(items), **{x: sum(it["row"] == x for it in items) for x in SETS}, CTL: len(ctl),
               "controls_same_as_d9_p1dd_p1dc_p1da_p1cy": True, "cases_byte_identical": identical, "missing_files": len(missing),
               "control": {"source": str(cy.F08_TRUTH), "pictures": str(cy.F08 / "renders-64" / cy.F08_SET),
                           "touching": sum(c["truth_touching"] for c in ctl), "apart": sum(not c["truth_touching"] for c in ctl),
                           "per_count": {k: sum(c["count"] == k for c in ctl) for k in COUNTS}, "seed": cy.CONTROL_SEED,
                           "drawn_by": "paper1_cy_blind.controls()"},
               "sources": {CZ_SET: str(CZ), DK_SET: str(DK)},
               "compute": {CZ_SET: cz_compute, DK_SET: dk_compute}}
    (folder / "items.json").write_text(json.dumps({"set": "evaluation", "summary": summary, "items": items}, indent=1) + "\n")
    print(json.dumps(summary), flush=True)
    if missing:
        print("missing, first:", missing[:1])
        raise SystemExit(1)


# ---------------------------------------------------------------------------------------------------------------------------------------
# build


def earlier_keys(folder):
    """Every earlier sheet's key.json under paper1/: at paper1/<run>/key.json and one folder deeper."""
    return [kp for pattern in ("*/key.json", "*/*/key.json") for kp in sorted(ROOT.glob(pattern)) if folder not in kp.parents]


def earlier_names_and_seeds(folder):
    names, seeds = set(), {}
    for kp in earlier_keys(folder):
        try:
            d = json.loads(kp.read_text())
        except ValueError:
            continue
        if not isinstance(d, dict):
            continue
        names |= {e["picture"] for e in d.get("key", []) if isinstance(e, dict) and "picture" in e}
        if isinstance(d.get("shuffle_seed"), int):
            seeds[str(kp)] = d["shuffle_seed"]
    return names, seeds


def cmd_build(args):
    folder = resolve(args.run)
    sheet, key_path = folder / sh.SHEET_DIR, folder / "key.json"
    if key_path.exists() or (sheet.exists() and any(sheet.iterdir())):
        raise SystemExit(f"{folder} already holds a sheet; never overwrite")
    items = json.loads((folder / "items.json").read_text())["items"]
    earlier, seeds = earlier_names_and_seeds(folder)
    reused = {p: s for p, s in seeds.items() if s in SEEDS_USED_HERE}
    if reused:
        raise SystemExit(f"an earlier sheet used a seed of {SEEDS_USED_HERE.start} to {SEEDS_USED_HERE.stop - 1}: {reused}")
    names = [f"{n}.png" for n in sh.neutral_names(len(items), SHUFFLE_SEED)]
    clash = sorted(set(names) & (earlier | cy.earlier_names(folder)))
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
    key_path.write_text(json.dumps({"rule": "P1-dm: P1-da's brief (P1-cy contact rule and P1-cx count rules)",
                                    "scale": SCALE, "shuffle_seed": SHUFFLE_SEED, "key": key}, indent=1) + "\n")
    print(json.dumps({"pictures": len(key), "sheet": str(sheet), "key": str(key_path), "size": 64 * SCALE,
                      "earlier_key_files_checked": len(earlier_keys(folder)), "earlier_names": len(earlier),
                      "earlier_shuffle_seeds": sorted(set(seeds.values())), "names_checked_against_earlier_sheets": True}), flush=True)


# ---------------------------------------------------------------------------------------------------------------------------------------
# lists


def leak_patterns(key):
    pats = sh.leak_patterns(key)    # paper1_sheets patterns: row names, source paths and file names, seeds as stems and numbers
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
    out_path.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "source_names"}), flush=True)
    bad = (sheet_hits or calls_hits or csv_in_calls or not out["every_picture_once"] or not out["list_files_match_lists_json"]
           or not out["brief_is_p1da_brief_word_for_word"])
    raise SystemExit(1 if bad else 0)


# ---------------------------------------------------------------------------------------------------------------------------------------
# read


def kid_numbers():
    q = json.loads(QUALITY.read_text())
    cz, dk = q["sets"]["p1cz_626"]["kid_vs_real"], q["sets"]["p1dk_626"]["kid_vs_real"]
    return {CZ_SET: {"kid_x1000": cz["kid_x1000"], "ci95_x1000": cz["ci95_x1000"]},
            DK_SET: {"kid_x1000": dk["kid_x1000"], "ci95_x1000": dk["ci95_x1000"]}, "source": str(QUALITY)}


def outcome(cz, dk, kid):
    """The registered outcome, in order. cz, dk: {'counts_right', 'contact'} blind numbers; kid: kid_numbers()."""
    counts_fall = cz["counts_right"] - dk["counts_right"]
    contact_fall = cz["contact"] - dk["contact"]
    kz, kd = kid[CZ_SET], kid[DK_SET]
    kid_drop = 1 - kd["kid_x1000"] / kz["kid_x1000"]
    kid_ok = kid_drop >= KID_MIN_DROP
    apart = kd["ci95_x1000"][1] < kz["ci95_x1000"][0]
    if counts_fall > COUNTS_MARGIN or contact_fall > CONTACT_MARGIN:
        why = [f"counts right {counts_fall} below P1-cz's" if counts_fall > COUNTS_MARGIN else None,
               f"contact {contact_fall} below P1-cz's" if contact_fall > CONTACT_MARGIN else None]
        return "fail", "; ".join(w for w in why if w) + f" (more than {COUNTS_MARGIN} / {CONTACT_MARGIN})"
    if kid_ok and apart:
        return "pass", (f"counts right {-counts_fall:+d} and contact {-contact_fall:+d} against P1-cz's (within {COUNTS_MARGIN} and "
                        f"{CONTACT_MARGIN}); KID {100 * kid_drop:.1f} percent below P1-cz's (at least {100 * KID_MIN_DROP:.0f}), "
                        f"intervals apart")
    return "not a pass", (f"counts right {-counts_fall:+d} and contact {-contact_fall:+d} within the margins, but KID "
                          f"{100 * kid_drop:.1f} percent below P1-cz's (needs {100 * KID_MIN_DROP:.0f}) and intervals "
                          f"{'apart' if apart else 'not apart'}; the registration names no word")


def cmd_read(args):
    import exp_f_blind as eb
    import exp_f_common as fc
    import paper1_count_read as pcr
    import paper1_sample as ps
    folder = resolve(args.run)
    out_path = folder / "blind-read.json"
    if out_path.exists():
        raise SystemExit(f"{out_path} exists; refusing to overwrite")
    if not QUALITY.is_file():
        raise SystemExit(f"{QUALITY} missing: the KID condition cannot be judged")
    kid = kid_numbers()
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
    cz, dk = out["sets"][CZ_SET], out["sets"][DK_SET]
    word, why = outcome(cz, dk, kid)
    kid_drop = 1 - kid[DK_SET]["kid_x1000"] / kid[CZ_SET]["kid_x1000"]
    out["outcome"] = {
        "word": word, "why": why,
        "counts_right": {"p1dk": dk["counts_right"], "p1cz": cz["counts_right"], "difference": dk["counts_right"] - cz["counts_right"],
                         "floor": cz["counts_right"] - COUNTS_MARGIN, "holds": dk["counts_right"] >= cz["counts_right"] - COUNTS_MARGIN},
        "contact": {"p1dk": dk["contact"], "p1cz": cz["contact"], "difference": dk["contact"] - cz["contact"],
                    "floor": cz["contact"] - CONTACT_MARGIN, "holds": dk["contact"] >= cz["contact"] - CONTACT_MARGIN},
        "kid": {**kid, "percent_below_p1cz": round(100 * kid_drop, 2), "needs_percent_below": 100 * KID_MIN_DROP,
                "intervals_apart": kid[DK_SET]["ci95_x1000"][1] < kid[CZ_SET]["ci95_x1000"][0],
                "holds": kid_drop >= KID_MIN_DROP and kid[DK_SET]["ci95_x1000"][1] < kid[CZ_SET]["ci95_x1000"][0]},
        "bar": {"pass": f"counts right (P1-dk) >= P1-cz's - {COUNTS_MARGIN}, contact (P1-dk) >= P1-cz's - {CONTACT_MARGIN}, KID on the "
                        f"626 at least {100 * KID_MIN_DROP:.0f} percent below P1-cz's with the 95 percent intervals apart",
                "fail": f"counts right or contact more than {COUNTS_MARGIN} below P1-cz's",
                "order": "fail, pass, otherwise not a pass with the reason",
                "pass_means": "P1-dk becomes the single try; then it is compared blind with the tuned joint model",
                "source": "artifacts/notes/progress/setup/supervisor.md, 2026-12-05 07:40 UTC, P1-dm registered"},
        "prediction_deciding_nothing": PREDICTION}
    m_counts = fc.mcnemar(vec[DK_SET]["counts"], vec[CZ_SET]["counts"])
    m_contact = fc.mcnemar(vec[DK_SET]["contact"], vec[CZ_SET]["contact"])
    out["paired_p1dk_vs_p1cz_deciding_nothing"] = {
        name: {"only_p1dk": m["only_a"], "only_p1cz": m["only_b"], "p_p1dk_better": m["p_a_better"], "p_p1cz_better": m["p_b_better"],
               "difference": d, "test": "one-sided exact McNemar, each way (exp_f_common.mcnemar)"}
        for name, m, d in (("counts_right", m_counts, dk["counts_right"] - cz["counts_right"]),
                           ("contact", m_contact, dk["contact"] - cz["contact"]))}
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
    learned = DK_RUN / "read-learned" / "count-read.json"
    out["learned_counter_read_deciding_nothing"] = {"source": str(learned),
                                                    "read": json.loads(learned.read_text()) if learned.is_file() else None}
    out["on_record"] = {"blind": BLIND_ON_RECORD, "screen": SCREEN_ON_RECORD}
    fc.write_json(out_path, out)
    print(json.dumps({k: out[k] for k in ("sets", "outcome", "paired_p1dk_vs_p1cz_deciding_nothing", "overlap_agreement")}, indent=1),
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
