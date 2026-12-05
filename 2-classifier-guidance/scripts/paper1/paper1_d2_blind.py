#!/usr/bin/env python3
"""Paper 1, D2's blind round: the lowest-KID late-weight arm that passed D2's screen, on the 626 evaluation touching cases, read blind
(artifacts/notes/paper-1-investigation/review-experiment-designs.md, "D2: the late weight under P1-ct, read blind"; kept 2026-12-05
05:19 UTC, commit 95dee0cd). Strict contact rule, 8 times enlargement, renderer-known calibration pictures, as P1-cy; the sheet is
built as P1-dc's (paper1_dc_blind.py) with one set instead of two. Everything below is fixed before any picture of the arm on the 626
exists and before any call.

The set: the arm named by paper1-d2-late-weight/screen/d2-screen.json ("to_blind_round"), sampled by launch_d2_blind.sh into
paper1-d2-late-weight-626/rows-c<k> (paper1_d2_late_weight.py sample, P1-cz's code path with the arm's late weight, on the 626 seeds
P1-cu and P1-dc used: --split split.json --set evaluation --side touching, one count per job), rows/count-<k> linking to them.
  items checks, each a stop: rows hold the 626 split names per count; rows-c<k>/summary.json say mode b442-look-undo-both, the arm's
  late weight, and each count's case number; the arm equals the screen's choice. Network calls per picture from the run logs as
  P1-dc's rule.

Controls: paper1_cy_blind.controls(), the same 60 EXP-F-08 renders P1-cy, P1-da and P1-dc used (30 touching, 30 apart); checked
against P1-da's 60 by path.

Sheet: 64 by 64 enlarged 8 times by nearest neighbour; fresh letter-only names (paper1_sheets.neutral_names, SHUFFLE_SEED 1340; item
to name by random.Random(1341)), checked against every earlier sheet's key.json. Lists: N_LISTS 14 lists of 49 (controls dealt
first, then the 626, from random.Random(LIST_SEED 1344)), plus overlap lists o1 and o2 drawn by random.Random(OVERLAP_SEED 1342),
P1-da's OVERLAP_PERCENT of the set pictures and of the controls: 16 reviewer lists. Brief: P1-da's BRIEF word for word. Leak check
over sheet/ and calls/ as P1-dc's, with this run's folder names added; calls/ must hold no CSV.

read (fixed now):
  call      each picture's call is its own list's reviewer's; overlap calls for agreement and their lists' control accuracy only. A
            missing file, pictures that differ from the list, a yes/no field outside yes/no or a count that is not a whole number
            stops the read.
  contact   touching == yes. counts right: (red_count, blue_count) == (k, k); misses split as paper1_cx_blind.kind.
  outcome   the design's, in this order:
              pass           counts right >= 510 (P1-cz's 520 minus 10) and contact >= 538 (548 minus 10)
              fail           contact < 528
              inconclusive   contact 528 to 537: the arm is reported as a trade and P1-cz stays
              not a pass     contact >= 538 and counts right < 510: the design names no word for this; reported as "not a pass
                             (counts below 510)" with both numbers
  reported, deciding nothing: control accuracy (overall with exact interval, per list, flag below 0.85), overlap agreement, the
  pixel rule on the arm's 626 against the blind call, P1-cz's blind numbers on record (counts 520 on P1-dd's round and 521 on
  P1-dc's; contact 548 on P1-dd's and 546 on P1-dc's).
  Writes blind-read.json; refuses to overwrite.

  python paper1_d2_blind.py items --run paper1-d2-blind-626
  python paper1_d2_blind.py build --run paper1-d2-blind-626
  python paper1_d2_blind.py lists --run paper1-d2-blind-626
  python paper1_d2_blind.py read --run paper1-d2-blind-626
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
import paper1_sheets as sh  # noqa: E402

ROOT = sh.PAPER1_ROOT
SCREEN = ROOT / "paper1-d2-late-weight" / "screen" / "d2-screen.json"
ARM_RUN = ROOT / "paper1-d2-late-weight-626"
ARM = ARM_RUN / "rows"
P1DA = ROOT / "paper1-p1da-blind-626"
ARM_SET, CTL = "d2_arm", cy.CTL
COUNTS = cx.COUNTS
SCALE = da.SCALE
SHUFFLE_SEED, OVERLAP_SEED, LIST_SEED = 1340, 1342, 1344
N_LISTS = 14
OVERLAP_PERCENT = da.OVERLAP_PERCENT
NUMBERS = da.NUMBERS
CONTROL_FLAG = da.CONTROL_FLAG
PASS_COUNTS, PASS_CONTACT, FAIL_CONTACT = 510, 538, 528
P1CZ_ON_RECORD = {"counts_right": {"p1dd_round": 520, "p1dc_round": 521}, "contact_strict_rule": {"p1dd_round": 548, "p1dc_round": 546}}
SOURCE_NAMES = ("paper1-d2-late-weight", "paper1-d2-late-weight-626", "paper1-exp-f08-evaluator", cy.F08_SET, "renders-64", "rows-c1",
                "rows-c2", "rows-c3", "d2_arm", "p1cz", "p1ct", "late", "weight", "control", "exp-f08", "exp_f08")
BRIEF = da.BRIEF
resolve = cy.resolve


def arm_weight():
    s = json.loads(SCREEN.read_text())
    name = s.get("to_blind_round")
    if not name:
        raise SystemExit(f"{SCREEN}: no arm passed the screen; there is no blind round")
    return name, float(name.split("_w", 1)[1])


def arm_checks(weight):
    sums, problems = [], []
    for k in COUNTS:
        s = json.loads((ARM_RUN / f"rows-c{k}" / "summary.json").read_text())
        if s.get("mode") != "b442-look-undo-both":
            problems.append(f"rows-c{k} mode {s.get('mode')}")
        if s.get("late_weight") != weight:
            problems.append(f"rows-c{k} late weight {s.get('late_weight')}, screen chose {weight}")
        n = sum(kk == k for kk, _ in cx.cases())
        if s.get("cases") != n:
            problems.append(f"rows-c{k} cases {s.get('cases')}, split {n}")
        sums.append(s)
    if problems:
        raise SystemExit("arm run records: " + "; ".join(problems))
    n = sum(s["cases"] for s in sums)
    return {"cases": n, "late_weight": weight,
            "network_calls_per_picture": round(sum(s["cases"] * (s["expert_calls_per_picture"] + s["delta_calls_per_picture"])
                                                   for s in sums) / n, 3),
            "source": [str(ARM_RUN / f"rows-c{k}" / "summary.json") for k in COUNTS],
            "rule": "expert_calls_per_picture + delta_calls_per_picture per count, weighted by cases"}


def cmd_items(args):
    folder = resolve(args.run)
    if (folder / "items.json").exists():
        raise SystemExit(f"{folder / 'items.json'} exists; refusing to overwrite")
    name, weight = arm_weight()
    cs = cx.cases()
    for k in COUNTS:
        got = sorted(p.name for p in (ARM / f"count-{k}").glob("*.png"))
        want = sorted(f"{s:06d}.png" for kk, s in cs if kk == k)
        if got != want:
            raise SystemExit(f"count {k}: arm has {len(got)} pictures, split {len(want)}; names differ")
    compute = arm_checks(weight)
    folder.mkdir(parents=True, exist_ok=True)
    items = [{"row": ARM_SET, "sets": [ARM_SET], "seed": s, "count": k, "side": "touching",
              "path": str(ARM / f"count-{k}" / f"{s:06d}.png")} for k, s in cs]
    ctl = cy.controls()
    da_ctl = sorted(it["path"] for it in json.loads((P1DA / "items.json").read_text())["items"] if it["row"] == CTL)
    if sorted(c["path"] for c in ctl) != da_ctl:
        raise SystemExit("the 60 controls differ from P1-da's")
    items += ctl
    missing = [it["path"] for it in items if not Path(it["path"]).is_file()]
    summary = {"items": len(items), ARM_SET: len(cs), CTL: len(ctl), "arm": name, "late_weight": weight,
               "controls_same_as_p1da": True, "missing_files": len(missing), "source": str(ARM), "compute": compute}
    (folder / "items.json").write_text(json.dumps({"set": "evaluation", "summary": summary, "items": items}, indent=1) + "\n")
    print(json.dumps(summary), flush=True)
    if missing:
        raise SystemExit(f"missing files, first {missing[:1]}")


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
            raise SystemExit(f"{item['path']}: shape {pixels.shape}")
        Image.fromarray(pixels.repeat(SCALE, 0).repeat(SCALE, 1), "RGB").save(sheet / name)
        key.append({"picture": name, **item})
    key_path.write_text(json.dumps({"rule": "D2 blind round: P1-da's brief (P1-cy contact rule and P1-cx count rules)", "scale": SCALE,
                                    "shuffle_seed": SHUFFLE_SEED, "key": key}, indent=1) + "\n")
    print(json.dumps({"pictures": len(key), "sheet": str(sheet), "size": 64 * SCALE}), flush=True)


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
    om = sorted(orng.sample(sorted(main), math.ceil(len(main) * OVERLAP_PERCENT / 100)))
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
    pats = sh.leak_patterns(key)
    for s in SOURCE_NAMES:
        pats[f"source {s}"] = re.compile(rf"(?<![A-Za-z0-9]){re.escape(s)}(?![A-Za-z0-9])", re.I)
    sheet_hits, calls_hits = cy.leak_hits(folder, sh.SHEET_DIR, pats), cy.leak_hits(folder, "calls", pats)
    on_sheet = sorted(p.name for p in sheet.iterdir())
    listed = sorted(x for n, v in written.items() if not n.startswith("list-o") for x in v)
    row_of = {e["picture"]: e["row"] for e in key}
    csv_in_calls = sorted(p.name for p in calls.rglob("*.csv"))
    out = {"lists": {n: {"pictures": len(v), "controls": sum(row_of[x] == CTL for x in v), ARM_SET: sum(row_of[x] == ARM_SET for x in v)}
                     for n, v in written.items()},
           "assignment": written, "pictures_on_sheet": len(on_sheet), "pictures_listed": len(listed),
           "every_picture_once": listed == on_sheet, "sheet_holds_only_png": all(n.endswith(".png") for n in on_sheet),
           "overlap": len(om) + len(oc), "overlap_controls": len(oc), "sets": {k: len(v) for k, v in sets.items()},
           "seeds": {"shuffle": SHUFFLE_SEED, "name_assignment": SHUFFLE_SEED + 1, "overlap": OVERLAP_SEED, "list": LIST_SEED,
                     "control": f"{cy.CONTROL_SEED} (P1-cy's draw, reused)"},
           "leak_patterns": len(pats), "sheet_leak_hit_count": len(sheet_hits), "calls_leak_hit_count": len(calls_hits),
           "sheet_leak_hits": sheet_hits[:20], "calls_leak_hits": calls_hits[:20], "csv_in_calls": csv_in_calls}
    (folder / "lists.json").write_text(json.dumps(out, indent=1) + "\n")
    (folder / "check.json").write_text(json.dumps({k: out[k] for k in ("leak_patterns", "sheet_leak_hit_count", "calls_leak_hit_count",
                                                                       "sheet_leak_hits", "calls_leak_hits", "csv_in_calls")},
                                                  indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "assignment"}), flush=True)
    bad = sheet_hits or calls_hits or csv_in_calls or not out["every_picture_once"] or not out["sheet_holds_only_png"]
    raise SystemExit(1 if bad else 0)


def outcome(counts_right, contact):
    if counts_right >= PASS_COUNTS and contact >= PASS_CONTACT:
        return "pass"
    if contact < FAIL_CONTACT:
        return "fail"
    if contact < PASS_CONTACT:
        return "inconclusive: reported as a trade, P1-cz stays"
    return "not a pass (counts below 510)"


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
    ent = {(e["count"], e["seed"]): e for e in key if e["row"] == ARM_SET}
    if sorted(ent) != sorted(cs) or len(cs) != 626:
        raise SystemExit("the arm does not cover the 626 cases")
    yes = lambda c, f: c[f] == "yes"  # noqa: E731
    c = [calls[ent[k]["picture"]] for k in cs]
    kinds = [cx.kind(x, k[0], eb.to_int) for x, k in zip(c, cs)]
    contact = [yes(x, "touching") for x in c]
    items = json.loads((folder / "items.json").read_text())["summary"]
    res = {"sheet": str(folder), "arm": items["arm"], "late_weight": items["late_weight"], "cases": len(cs),
           "call_rule": "list reviewer's call; contact = touching yes; counts right = (red_count, blue_count) == (k, k)",
           "arm_read": {"contact": sum(contact), "contact_by_count": [sum(t for t, k in zip(contact, cs) if k[0] == n) for n in COUNTS],
                        "blended": sum(yes(x, "blended") for x in c),
                        "blended_yes_touching_no": sum(yes(x, "blended") and not yes(x, "touching") for x in c),
                        "counts_right": kinds.count("right"),
                        "counts_right_by_count": [sum(x == "right" for x, k in zip(kinds, cs) if k[0] == n) for n in COUNTS],
                        "too_many": kinds.count("too many"), "too_few": kinds.count("too few"), "wrong_split": kinds.count("wrong split")}}
    a = res["arm_read"]
    res["outcome"] = {"result": outcome(a["counts_right"], a["contact"]), "counts_right": a["counts_right"], "contact": a["contact"],
                      "rule": {"pass": f"counts right >= {PASS_COUNTS} and contact >= {PASS_CONTACT}", "fail": f"contact < {FAIL_CONTACT}",
                               "inconclusive": f"contact {FAIL_CONTACT} to {PASS_CONTACT - 1}"}}
    res["network_calls_per_picture"] = items["compute"]
    ctl = [e for e in key if e["row"] == CTL]
    right = lambda e, cc: yes(cc, "touching") == e["truth_touching"]  # noqa: E731
    count_right = lambda e, cc: cx.kind(cc, e["count"], eb.to_int) == "right"  # noqa: E731
    hits = sum(right(e, calls[e["picture"]]) for e in ctl)
    chits = sum(count_right(e, calls[e["picture"]]) for e in ctl)
    ctl_by_pic = {e["picture"]: e for e in ctl}
    per_list = {}
    for name, pictures in assignment.items():
        here = [ctl_by_pic[p] for p in pictures if p in ctl_by_pic]
        h = sum(right(e, by_list[name][e["picture"]]) for e in here)
        acc = h / len(here) if here else None
        per_list[name] = {"controls": len(here), "right": h, "accuracy": None if acc is None else round(acc, 4),
                          "flagged_below_0_85": acc is not None and acc < CONTROL_FLAG}
    res["control"] = {"pictures": len(ctl), "right": hits, "accuracy": round(hits / len(ctl), 4), "interval_exact": cy.interval(hits, len(ctl)),
                      "touching_truth": {"n": sum(e["truth_touching"] for e in ctl),
                                         "called_touching": sum(right(e, calls[e["picture"]]) for e in ctl if e["truth_touching"])},
                      "apart_truth": {"n": sum(not e["truth_touching"] for e in ctl),
                                      "called_apart": sum(right(e, calls[e["picture"]]) for e in ctl if not e["truth_touching"])},
                      "counts_right_deciding_nothing": {"right": chits, "accuracy": round(chits / len(ctl), 4)},
                      "per_list": per_list, "flagged_lists": [n for n, v in per_list.items() if v["flagged_below_0_85"]]}
    count_of = {e["picture"]: e["count"] for e in key}
    both = sorted(p for p in second if p in calls)
    same = {"touching": lambda p: calls[p]["touching"] == second[p]["touching"],
            "blended": lambda p: calls[p]["blended"] == second[p]["blended"],
            "counts_right": lambda p: (cx.kind(calls[p], count_of[p], eb.to_int) == "right")
            == (cx.kind(second[p], count_of[p], eb.to_int) == "right"),
            "red_blue_pair": lambda p: all(eb.to_int(calls[p][f]) == eb.to_int(second[p][f]) for f in NUMBERS)}
    res["overlap_agreement"] = {"pictures": len(both), **{f"same_{n}": sum(f(p) for p in both) for n, f in same.items()}}
    empty = ps.load_mean_empty(pcr.MEAN_EMPTY)
    p = ps.contact(pcr.load_paths([ent[k]["path"] for k in cs]), empty).numpy().astype(bool)
    b = np.asarray(contact, bool)
    res["pixel_rule_for_reference_deciding_nothing"] = {"pixel_contact": int(p.sum()), "pixel_yes_blind_yes": int((p & b).sum()),
                                                        "pixel_yes_blind_no": int((p & ~b).sum()), "pixel_no_blind_yes": int((~p & b).sum()),
                                                        "pixel_no_blind_no": int((~p & ~b).sum())}
    res["p1cz_on_record"] = P1CZ_ON_RECORD
    fc.write_json(out_path, res)
    print(json.dumps({k: res[k] for k in ("arm", "arm_read", "outcome")}, indent=1), flush=True)
    print(json.dumps({k: res["control"][k] for k in ("right", "accuracy", "interval_exact", "flagged_lists")}), flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)
    for stage in ("items", "build", "lists", "read"):
        sub.add_parser(stage).add_argument("--run", required=True)
    args = ap.parse_args(argv)
    {"items": cmd_items, "build": cmd_build, "lists": cmd_lists, "read": cmd_read}[args.stage](args)


if __name__ == "__main__":
    main()
