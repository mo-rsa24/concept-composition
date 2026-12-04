#!/usr/bin/env python3
"""Paper 1, P1-cw: the blind count of P1-cw's picked pictures (P1-ct best of 3, the learned-counter pick on the finished picture over
P1-ct's tries 0 to 2) against P1-bt's picked pictures (B442 best of 4, the same pick) on the 626 evaluation touching cases
(supervisor page, entry 'P1-cv PASSES'; P1-cw registered there before any P1-cw pick existed; bar there: blind counts right not below
P1-bt's minus 10, blind contact not below P1-bt's minus 16, both by the same call rule on the same sheet).

Built exactly as P1-cv's sheet (paper1_cv_blind.py): this file's items stage, paper1_sheets.py build, pages and check, then
paper1_tuning_blind.py's lists stage with the reviewer brief copied from paper1-p1bu-blind-bt, folder swapped. Fresh picture names
and seeds never used by an earlier sheet (shuffle 1270, overlap 1271; launch_p1cw_blind.sh). The set names (p1ct_three_try_pick,
p1bt_four_try_pick) do not appear in the sheet's folder name (paper1-p1cw-blind-626). Every case is recounted, both pictures in
this one round, so the comparison never crosses rounds.

  items   items.json: P1-cw's picked picture (paper1-p1cw-626/rows, links to pick-ct-3/best-of-3: P1-cv's P1-ct tries 0 to 2, picked
          by paper1_improved_sampler.py pick-saved --max-tries 3; launch_p1cw.sh) and P1-bt's picked picture
          (paper1-p1bt-learned-pick-626/rows) of every one of the 626 cases, plus every anchor_repair picture of P1-aq (126) with its
          P1-aq and P1-af names; the number of cases whose two pictures are byte-identical is recorded (each appears twice under
          two names)
  lists   paper1_tuning_blind.py's lists stage with the brief from paper1-p1bu-blind-bt
  read    after the calls (choices stated before any call exists, as P1-cv's reader paper1_cv_blind.py):
            call      each picture's call is its list reviewer's (calls-list-NN.csv); the overlap's second call (calls-list-oN.csv)
                      only for the agreement numbers
            counts    right: red = blue = asked count; too many: red + blue above 2k; too few: below 2k; wrong split: 2k, not (k, k);
                      unreadable: a count that is not a whole number (counted apart, in none of the four)
            contact   the brief's definition: occlusion_correct not empty (exp_f_blind.touching); occlusion 'no' and blended band
                      'yes' reported beside it
            paired    one-sided exact McNemar per case (exp_f_common.mcnemar), P1-cw as a against P1-bt as b, on counts right and
                      contact (reported; the bar does not use them)
            bar       fixed in code below before any call exists; passes only if both hold, same-round figures:
                        counts    P1-cw counts right at least P1-bt counts right minus MAX_COUNTS_FALL (10)
                        contact   P1-cw contact at least P1-bt contact minus MAX_CONTACT_FALL (16)
                      P1-bt's earlier blind figures reported beside (P1-bu with P1-aq's calls: 585 counts right, 578 touching;
                      P1-cv's sheet: 587 counts right, 574 contact)
            anchors   the 126 anchor_repair pictures: (red, blue) and counts-right agreement with their P1-aq calls
          Writes blind-read.json; refuses to overwrite; exits 1 if any picture lacks a call.

  bash launch_p1cw_blind.sh             (items, build, pages, check, lists)
  python paper1_cw_blind.py read --run paper1-p1cw-blind-626
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "investigation"))
import paper1_sheets as sh  # noqa: E402
import paper1_tuning_blind as tb  # noqa: E402

ROOT = sh.PAPER1_ROOT
CW = ROOT / "paper1-p1cw-626" / "rows"
BT = ROOT / "paper1-p1bt-learned-pick-626" / "rows"
AQ = ROOT / "paper1-p1aq-blind-626"
BRIEF_ROUND = ROOT / "paper1-p1bu-blind-bt"
SPLIT = ROOT / "paper1-first-lone-red" / "split.json"
COUNTS = (1, 2, 3)
CW_SET, BT_SET = "p1ct_three_try_pick", "p1bt_four_try_pick"
MAX_COUNTS_FALL = 10           # blind counts right not below P1-bt's minus 10
MAX_CONTACT_FALL = 16          # blind contact not below P1-bt's minus 16
BT_PRIOR = {"p1bu_with_p1aq_calls": {"counts_right": 585, "touching": 578},   # P1-bt blind, P1-bu with P1-aq's calls
            "p1cv_sheet": {"counts_right": 587, "contact": 574}}               # P1-bt blind on P1-cv's sheet


def resolve(path):
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def cases():
    split = json.loads(SPLIT.read_text())["evaluation"]
    return [(k, s) for k in COUNTS for s in sorted(split[f"count-{k}"]["touching"])]


def cmd_items(args):
    folder = resolve(args.run)
    folder.mkdir(parents=True, exist_ok=True)
    items, identical = [], 0
    for k, s in cases():
        cw, bt = CW / f"count-{k}" / f"{s:06d}.png", BT / f"count-{k}" / f"{s:06d}.png"
        identical += int(cw.is_file() and bt.is_file() and cw.read_bytes() == bt.read_bytes())
        items.append({"row": CW_SET, "sets": [CW_SET], "seed": s, "count": k, "side": "touching", "path": str(cw.resolve())})
        items.append({"row": BT_SET, "sets": [BT_SET], "seed": s, "count": k, "side": "touching", "path": str(bt)})
    aq_key = json.loads((AQ / "key.json").read_text())["key"]
    anchors = sorted((e for e in aq_key if e["row"] == tb.ANCHOR_ROW), key=lambda e: (e["count"], e["seed"]))
    for e in anchors:
        items.append({"row": tb.ANCHOR_ROW, "sets": [tb.ANCHOR_ROW], "seed": e["seed"], "count": e["count"], "side": "touching",
                      "path": e["path"], "p1aq_picture": e["picture"],
                      **({"p1af_picture": e["p1af_picture"]} if "p1af_picture" in e else {})})
    missing = [it["path"] for it in items if not Path(it["path"]).is_file()]
    summary = {"items": len(items), CW_SET: sum(it["row"] == CW_SET for it in items), BT_SET: sum(it["row"] == BT_SET for it in items),
               "cases_byte_identical": identical, "anchors": len(anchors),
               "anchors_per_count": {k: sum(e["count"] == k for e in anchors) for k in COUNTS},
               "anchor_rule": f"every {tb.ANCHOR_ROW} picture blind-called in {AQ.name}",
               "case_rule": "every evaluation touching case, P1-cw's and P1-bt's picked pictures", "missing_files": len(missing),
               "sources": {CW_SET: str(CW) + " (links to pick-ct-3/best-of-3)", BT_SET: str(BT)}}
    (folder / "items.json").write_text(json.dumps({"set": "evaluation", "summary": summary, "items": items}, indent=1) + "\n")
    print(json.dumps(summary), flush=True)
    if missing:
        print("missing, first:", missing[:1])
        raise SystemExit(1)


def cmd_lists(args):
    tb.LAST_ROUND = BRIEF_ROUND
    tb.cmd_lists(args)


def kind(call, k, to_int):
    r, b = to_int(call["red_count"]), to_int(call["blue_count"])
    if r is None or b is None:
        return "unreadable"
    if (r, b) == (k, k):
        return "right"
    return "too many" if r + b > 2 * k else "too few" if r + b < 2 * k else "wrong split"


def cmd_read(args):
    import exp_f_blind as eb
    import exp_f_common as fc
    folder = resolve(args.run)
    out_path = folder / "blind-read.json"
    if out_path.exists():
        raise SystemExit(f"{out_path} exists; refusing to overwrite")
    key = json.loads((folder / "key.json").read_text())["key"]
    calls = eb.read_list_calls(folder / "calls", "main")
    second = eb.read_list_calls(folder / "calls", "overlap")
    missing = [e["picture"] for e in key if e["picture"] not in calls]
    if missing:
        raise SystemExit(f"{len(missing)} pictures without a call, first {missing[:3]}")
    cs = cases()
    by = {s: {(e["count"], e["seed"]): calls[e["picture"]] for e in key if e["row"] == s} for s in (CW_SET, BT_SET)}
    if any(sorted(v) != sorted(cs) for v in by.values()) or len(cs) != 626:
        raise SystemExit("a set does not cover the 626 cases")
    out = {"sheet": str(folder), "cases": len(cs), "call_rule": "list reviewer's call; overlap second calls for agreement only",
           "sets": {}, "paired_p1cw_vs_p1bt": {}}
    vec = {}
    for s in (CW_SET, BT_SET):
        kinds = [kind(by[s][c], c[0], eb.to_int) for c in cs]
        touch = [eb.touching(by[s][c]) for c in cs]
        vec[s] = {"counts": [x == "right" for x in kinds], "contact": touch}
        out["sets"][s] = {"counts_right": kinds.count("right"),
                          "by_count": [sum(x == "right" for x, c in zip(kinds, cs) if c[0] == k) for k in COUNTS],
                          "too_many": kinds.count("too many"), "too_few": kinds.count("too few"),
                          "wrong_split": kinds.count("wrong split"), "unreadable": kinds.count("unreadable"), "contact": sum(touch),
                          "occlusion_yes": sum(by[s][c]["occlusion_correct"] == "yes" for c in cs),
                          "occlusion_no": sum(by[s][c]["occlusion_correct"] == "no" for c in cs),
                          "blended_yes": sum(by[s][c]["blended_band"] == "yes" for c in cs)}
    for what in ("counts", "contact"):
        m = fc.mcnemar(vec[CW_SET][what], vec[BT_SET][what])
        out["paired_p1cw_vs_p1bt"][what] = {**m, "difference": m["a_right"] - m["b_right"]}
    cw, bt = out["sets"][CW_SET], out["sets"][BT_SET]
    checks = {"counts_right_not_below_p1bt_minus": {"p1cw": cw["counts_right"], "p1bt": bt["counts_right"],
                                                    "fall": bt["counts_right"] - cw["counts_right"], "limit": MAX_COUNTS_FALL,
                                                    "holds": cw["counts_right"] >= bt["counts_right"] - MAX_COUNTS_FALL},
              "contact_not_below_p1bt_minus": {"p1cw": cw["contact"], "p1bt": bt["contact"], "fall": bt["contact"] - cw["contact"],
                                               "limit": MAX_CONTACT_FALL,
                                               "holds": cw["contact"] >= bt["contact"] - MAX_CONTACT_FALL}}
    out["bar"] = {"checks": checks, "passes": all(v["holds"] for v in checks.values()), "p1bt_prior_blind": BT_PRIOR}
    aq = eb.merged_calls(AQ)
    anchors = [e for e in key if e["row"] == tb.ANCHOR_ROW]
    rb = lambda c: (c["red_count"], c["blue_count"])  # noqa: E731
    out["anchors"] = {"pictures": len(anchors),
                      "same_red_blue_as_p1aq": sum(rb(calls[e["picture"]]) == rb(aq[e["p1aq_picture"]]) for e in anchors),
                      "same_counts_right_as_p1aq": sum(eb.right(calls[e["picture"]], e["count"]) == eb.right(aq[e["p1aq_picture"]], e["count"])
                                                       for e in anchors),
                      "right_now": sum(eb.right(calls[e["picture"]], e["count"]) for e in anchors),
                      "right_p1aq": sum(eb.right(aq[e["p1aq_picture"]], e["count"]) for e in anchors)}
    count_of = {e["picture"]: e["count"] for e in key}
    both = [p for p in second if p in calls]
    out["overlap_agreement"] = {"pictures": len(both), "same_red_blue": sum(rb(calls[p]) == rb(second[p]) for p in both),
                                "same_counts_right": sum(eb.right(calls[p], count_of[p]) == eb.right(second[p], count_of[p]) for p in both),
                                "same_contact": sum(eb.touching(calls[p]) == eb.touching(second[p]) for p in both)}
    fc.write_json(out_path, out)
    print(json.dumps(out, indent=1), flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)
    for stage in ("items", "lists", "read"):
        sub.add_parser(stage).add_argument("--run", required=True)
    args = ap.parse_args(argv)
    {"items": cmd_items, "lists": cmd_lists, "read": cmd_read}[args.stage](args)


if __name__ == "__main__":
    main()
