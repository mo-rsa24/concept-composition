#!/usr/bin/env python3
"""Paper 1, P1-dc: P1-cz's single try against P1-ct's single try, blind on the 626 evaluation touching cases (supervisor page, entry
'P1-cz PASSES its screen', 2026-12-04 14:31 UTC; registered there before any P1-cz picture on the 626 existed). The sheet is built
as P1-da's (paper1_da_blind.py, commit 2748e721): counts and P1-cy's strict contact rule in P1-da's brief word for word, 8x
nearest-neighbour enlargement, the same 60 renderer-known controls, fresh names and seeds.

The two sets (the same 626 case seeds, P1-cu's):
  P1-ct single try   paper1-p1cu-626/rows (paper1_cx_blind.CT): paper1_look_undo.py --mode b442-look-undo-both, launch_p1cu.sh
  P1-cz single try   paper1-p1dc-626/rows: paper1_halved_look_undo.py --late-weight 0.5 (P1-ct with the second application of the
                     correction at 0.5 on steps 16 to 31), launch_p1dc.sh
  items checks, each a stop: both folders hold the 626 split names per count; P1-cz's rows-c<k>/summary.json say mode
  b442-look-undo-both, late weight 0.5, the evaluation split, and each count's case number; the weight-1 identity of every count
  passed (identity-c<k>-same/same-bytes.json identical against P1-ct's rows).
  network calls per picture, from what the runs logged: expert_calls_per_picture + delta_calls_per_picture per count, weighted by
  cases (paper1_cx_blind.compute()'s rule, applied to both).

The calibration control (renderer_control): paper1_cy_blind.controls(), the same 60 EXP-F-08 renders P1-cy and P1-da used (30
touching, 30 apart, k red and k blue for k = 1, 2, 3); items checks they are P1-da's 60 by path. Count accuracy on them is
reported beside contact accuracy.

Sheet (fresh, nothing reused from an earlier sheet):
  pictures   64 by 64 enlarged 8 times by nearest neighbour to 512 by 512, saved from pixels (no text chunk travels) under a fresh
             letter-only name (paper1_sheets.neutral_names with SHUFFLE_SEED 1310; which item gets which name by
             random.Random(SHUFFLE_SEED + 1)); names are checked against every earlier sheet's key.json and must not repeat one.
             sheet/ holds the PNGs and nothing else; key.json, items.json, lists.json and sets.json sit outside it.
  lists      N_LISTS = 14 lists of 93 or 94: the 60 controls, shuffled by random.Random(LIST_SEED), dealt in turn to lists 1 to 14,
             then the 1,252 set pictures, shuffled by the same generator, dealt on from where the controls stopped; each list in
             name order. Every picture is on exactly one list.
  overlap    o1 and o2, 132 pictures in all: random.Random(OVERLAP_SEED) samples 126 of the 1,252 set pictures and 6 of the 60
             controls; each overlap list takes half of each, in name order.
  brief      calls/reviewer-brief.md: P1-da's BRIEF word for word (paper1_da_blind.BRIEF); CSV header
             picture,red_count,blue_count,touching,blended.
  leaks      every file name, file text and PNG text chunk under sheet/ and calls/ searched for row names, source paths and file
             names, seeds as 6-digit stems and as numbers, and the source folder names; check.json holds hit counts per folder; any
             hit exits 1. calls/ must hold no CSV.
  Seeds SHUFFLE_SEED 1310 (and 1311), OVERLAP_SEED 1312, LIST_SEED 1314: none used by an earlier sheet (P1-da used 1300 to 1304).
  1313 is reserved for symmetry with P1-cy and P1-da and draws nothing: the controls are P1-cy's draw.

read (choices fixed here before any call exists):
  call       each picture's call is its own list's reviewer's (calls-list-NN.csv); the overlap calls (calls-list-oN.csv) are used only
             for agreement and for those lists' control accuracy. A missing file, pictures that differ from the list, a touching or
             blended value outside yes/no, or a count that is not a whole number stops the read (exit 1) naming the file.
  contact    touching == yes; blended reported beside it, and blended yes with touching no (read as written, not corrected).
  counts     right when red_count == k and blue_count == k; misses split as P1-cx's reader does (paper1_cx_blind.kind): too many
             (red + blue > 2k), too few (< 2k), wrong split (= 2k, not (k, k)).
  bar        (the registered bar, both must hold for a pass; a pass makes P1-cz the single-try sampler)
               counts   blind counts right of P1-cz >= blind counts right of P1-ct - COUNTS_MARGIN (10)
               contact  blind contact of P1-cz >= blind contact of P1-ct - CONTACT_MARGIN (16)
  paired     exact McNemar both ways (exp_f_common.mcnemar, P1-cz as a, P1-ct as b) on counts right and on contact: cases only P1-cz
             gets right, only P1-ct, and p each way; reported, deciding nothing beyond the bar.
  compute    network calls per picture for each side (items.json's summary, from the run logs).
  control    accuracy of the touching call against the renderer truth: overall with an exact binomial interval, on touching truth
             and apart truth separately, and per list (14 main lists and o1, o2); a list below CONTROL_FLAG (0.85) is flagged;
             flags are reported and change nothing. Counts right on the controls ((k, k) by the renderer) reported the same way.
  overlap    agreement between the two reviewers of each overlap picture: same touching, same blended, same counts right, same
             (red, blue) pair, per row.
  pixel      for reference, deciding nothing: paper1_sample.contact on each set's 626 pictures and its 2 by 2 against this read's
             call; on the controls, the pixel rule against the truth.
  learned    for reference, deciding nothing: the learned counter's read of both sets from paper1-p1dc-626/read-learned
             (count-read.json), copied in as written.
  on record  P1-ct's earlier blind reads on the 626: counts 500 (P1-cu's sheet), 499 (P1-cx's), 505 (P1-da's); contact 557
             (P1-cy's strict rule), 555 (P1-da's).
  Writes blind-read.json; refuses to overwrite.

  bash launch_p1dc_blind.sh             (items, build, lists)
  python paper1_dc_blind.py read --run paper1-p1dc-blind-626
"""
import argparse
import json
import math
import random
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
import paper1_sheets as sh  # noqa: E402

ROOT = sh.PAPER1_ROOT
CZ_RUN = ROOT / "paper1-p1dc-626"
CZ = CZ_RUN / "rows"
P1DA = ROOT / "paper1-p1da-blind-626"
CT_SET, CZ_SET, CTL = cx.CT_SET, "p1cz_single", cy.CTL
COUNTS = cx.COUNTS
SCALE = da.SCALE                # 8: 64 x 64 shown at 512 x 512, nearest neighbour
SHUFFLE_SEED, OVERLAP_SEED, LIST_SEED = 1310, 1312, 1314
N_LISTS = da.N_LISTS            # 14: 1,312 pictures, 93 or 94 per list
OVERLAP_PERCENT = da.OVERLAP_PERCENT
YESNO, NUMBERS, FIELDS = da.YESNO, da.NUMBERS, da.FIELDS
COUNTS_MARGIN = 10              # the bar: blind counts right of P1-cz not below P1-ct's minus 10
CONTACT_MARGIN = 16             # the bar: blind contact of P1-cz not below P1-ct's minus 16
CONTROL_FLAG = da.CONTROL_FLAG
LATE_WEIGHT = 0.5
BLIND_ON_RECORD = {"p1ct_counts_right": {"p1cu_sheet": 500, "p1cx_sheet": 499, "p1da_sheet": 505},
                   "p1ct_contact_strict_rule": {"p1cy_sheet": 557, "p1da_sheet": 555}}
SOURCE_NAMES = ("paper1-p1cu-626", "paper1-p1dc-626", "paper1-exp-f08-evaluator", cy.F08_SET, "renders-64", "rows-c1", "rows-c2",
                "rows-c3", "p1ct", "p1cz", "p1cu", "p1cm", "exp-f08", "exp_f08", "halved", "late", "look-undo", "control")
BRIEF = da.BRIEF
resolve = cy.resolve


# ---------------------------------------------------------------------------------------------------------------------------------------
# items


def cz_checks():
    """P1-cz's run records: mode, weight, split and cases per count; the weight-1 identity of every count passed."""
    sums, problems = [], []
    for k in COUNTS:
        s = json.loads((CZ_RUN / f"rows-c{k}" / "summary.json").read_text())
        corr = s.get("correction") if isinstance(s.get("correction"), dict) else {}
        weight = corr.get("late_weight", s.get("late_weight"))
        if s.get("mode") != "b442-look-undo-both":
            problems.append(f"rows-c{k} mode {s.get('mode')}")
        if weight != LATE_WEIGHT:
            problems.append(f"rows-c{k} late weight {weight}")
        n = sum(kk == k for kk, _ in cx.cases())
        if s.get("cases") != n:
            problems.append(f"rows-c{k} cases {s.get('cases')}, split {n}")
        same = json.loads((CZ_RUN / f"identity-c{k}-same" / "same-bytes.json").read_text())
        if not same.get("identical") or same.get("pictures") != n or Path(same["b"]).resolve() != cx.CT.resolve():
            problems.append(f"identity count {k}: identical {same.get('identical')}, pictures {same.get('pictures')}, b {same.get('b')}")
        sums.append(s)
    if problems:
        raise SystemExit("P1-cz run records: " + "; ".join(problems))
    n = sum(s["cases"] for s in sums)
    return {"cases": n,
            "network_calls_per_picture": round(sum(s["cases"] * (s["expert_calls_per_picture"] + s["delta_calls_per_picture"])
                                                   for s in sums) / n, 3),
            "evaluations_per_picture": round(sum(s["cases"] * s["evaluations_per_picture"] for s in sums) / n, 3),
            "source": [str(CZ_RUN / f"rows-c{k}" / "summary.json") for k in COUNTS],
            "rule": "expert_calls_per_picture + delta_calls_per_picture per count, weighted by cases",
            "identity_weight_1": [str(CZ_RUN / f"identity-c{k}-same" / "same-bytes.json") for k in COUNTS]}


def cmd_items(args):
    folder = resolve(args.run)
    if (folder / "items.json").exists():
        raise SystemExit(f"{folder / 'items.json'} exists; refusing to overwrite")
    cs = cx.cases()
    for k in COUNTS:
        ct_names = sorted(p.name for p in (cx.CT / f"count-{k}").glob("*.png"))
        cz_names = sorted(p.name for p in (CZ / f"count-{k}").glob("*.png"))
        want = sorted(f"{s:06d}.png" for kk, s in cs if kk == k)
        if ct_names != want or cz_names != want:
            raise SystemExit(f"count {k}: P1-ct {len(ct_names)}, P1-cz {len(cz_names)}, split {len(want)}; names differ")
    cz_compute = cz_checks()
    folder.mkdir(parents=True, exist_ok=True)
    items, identical = [], 0
    for k, s in cs:
        ct, cz = cx.CT / f"count-{k}" / f"{s:06d}.png", CZ / f"count-{k}" / f"{s:06d}.png"
        identical += int(ct.read_bytes() == cz.read_bytes())
        items.append({"row": CT_SET, "sets": [CT_SET], "seed": s, "count": k, "side": "touching", "path": str(ct)})
        items.append({"row": CZ_SET, "sets": [CZ_SET], "seed": s, "count": k, "side": "touching", "path": str(cz)})
    ctl = cy.controls()
    da_ctl = sorted(it["path"] for it in json.loads((P1DA / "items.json").read_text())["items"] if it["row"] == CTL)
    if sorted(c["path"] for c in ctl) != da_ctl:
        raise SystemExit("the 60 controls differ from P1-da's")
    items += ctl
    missing = [it["path"] for it in items if not Path(it["path"]).is_file()]
    summary = {"items": len(items), CT_SET: sum(it["row"] == CT_SET for it in items), CZ_SET: sum(it["row"] == CZ_SET for it in items),
               CTL: len(ctl), "controls_same_as_p1da": True, "cases_byte_identical": identical, "missing_files": len(missing),
               "control": {"source": str(cy.F08_TRUTH), "pictures": str(cy.F08 / "renders-64" / cy.F08_SET),
                           "touching": sum(c["truth_touching"] for c in ctl), "apart": sum(not c["truth_touching"] for c in ctl),
                           "per_count": {k: sum(c["count"] == k for c in ctl) for k in COUNTS}, "seed": cy.CONTROL_SEED,
                           "drawn_by": "paper1_cy_blind.controls()"},
               "sources": {CT_SET: str(cx.CT), CZ_SET: str(CZ)},
               "compute": {CT_SET: cx.compute()[CT_SET], CZ_SET: cz_compute}}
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
    key_path.write_text(json.dumps({"rule": "P1-dc: P1-da's brief (P1-cy contact rule and P1-cx count rules)",
                                    "scale": SCALE, "shuffle_seed": SHUFFLE_SEED, "key": key}, indent=1) + "\n")
    print(json.dumps({"pictures": len(key), "sheet": str(sheet), "key": str(key_path), "size": 64 * SCALE,
                      "names_checked_against_earlier_sheets": True}), flush=True)


# ---------------------------------------------------------------------------------------------------------------------------------------
# lists


def leak_patterns(key):
    import re
    pats = sh.leak_patterns(key)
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
    out = {"lists": {n: {"pictures": len(v), "controls": sum(row_of[x] == CTL for x in v), CT_SET: sum(row_of[x] == CT_SET for x in v),
                         CZ_SET: sum(row_of[x] == CZ_SET for x in v)} for n, v in written.items()},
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
    ent = {s: {(e["count"], e["seed"]): e for e in key if e["row"] == s} for s in (CT_SET, CZ_SET)}
    if any(sorted(v) != sorted(cs) for v in ent.values()) or len(cs) != 626:
        raise SystemExit("a set does not cover the 626 cases")
    yes = lambda c, f: c[f] == "yes"  # noqa: E731
    out = {"sheet": str(folder), "cases": len(cs), "call_rule": "list reviewer's call; contact = touching yes; counts right = "
           "(red_count, blue_count) == (k, k); overlap calls for agreement and their lists' control accuracy only", "sets": {}}
    vec = {}
    for s in (CT_SET, CZ_SET):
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
    m_counts = fc.mcnemar(vec[CZ_SET]["counts"], vec[CT_SET]["counts"])
    m_contact = fc.mcnemar(vec[CZ_SET]["contact"], vec[CT_SET]["contact"])
    cz, ct = out["sets"][CZ_SET], out["sets"][CT_SET]
    counts_ok = cz["counts_right"] >= ct["counts_right"] - COUNTS_MARGIN
    contact_ok = cz["contact"] >= ct["contact"] - CONTACT_MARGIN
    out["bar"] = {"counts": {"p1cz": cz["counts_right"], "p1ct": ct["counts_right"], "difference": cz["counts_right"] - ct["counts_right"],
                             "floor": ct["counts_right"] - COUNTS_MARGIN, "rule": f"P1-cz >= P1-ct - {COUNTS_MARGIN}", "holds": counts_ok},
                  "contact": {"p1cz": cz["contact"], "p1ct": ct["contact"], "difference": cz["contact"] - ct["contact"],
                              "floor": ct["contact"] - CONTACT_MARGIN, "rule": f"P1-cz >= P1-ct - {CONTACT_MARGIN}", "holds": contact_ok},
                  "passes": counts_ok and contact_ok,
                  "pass_means": "P1-cz becomes the single-try sampler"}
    out["paired_p1cz_vs_p1ct_deciding_nothing"] = {
        name: {"only_p1cz": m["only_a"], "only_p1ct": m["only_b"], "p_p1cz_better": m["p_a_better"], "p_p1ct_better": m["p_b_better"],
               "difference": d} for name, m, d in (("counts_right", m_counts, cz["counts_right"] - ct["counts_right"]),
                                                   ("contact", m_contact, cz["contact"] - ct["contact"]))}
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
                      "flag_rule": f"list control contact accuracy below {CONTROL_FLAG}; reported, does not change the bar"}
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
                                            for r in (CT_SET, CZ_SET, CTL)}}
    # pixel rule, for reference
    empty = ps.load_mean_empty(pcr.MEAN_EMPTY)
    pix = {}
    for s in (CT_SET, CZ_SET):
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
    out["learned_counter_read_deciding_nothing"] = {"source": str(learned),
                                                    "read": json.loads(learned.read_text()) if learned.is_file() else None}
    out["on_record"] = {"blind": BLIND_ON_RECORD}
    fc.write_json(out_path, out)
    print(json.dumps({k: out[k] for k in ("sets", "bar", "paired_p1cz_vs_p1ct_deciding_nothing", "overlap_agreement")}, indent=1),
          flush=True)
    print(json.dumps({k: out["control"][k] for k in ("right", "accuracy", "interval_exact", "flagged_lists")}), flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)
    for stage in ("items", "build", "lists", "read"):
        sub.add_parser(stage).add_argument("--run", required=True)
    args = ap.parse_args(argv)
    {"items": cmd_items, "build": cmd_build, "lists": cmd_lists, "read": cmd_read}[args.stage](args)


if __name__ == "__main__":
    main()
