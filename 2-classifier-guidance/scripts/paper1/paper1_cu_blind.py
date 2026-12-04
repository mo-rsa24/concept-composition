#!/usr/bin/env python3
"""Paper 1, P1-cu: the blind count of P1-ct's single try against B442's single try on the 626 evaluation touching cases
(supervisor page, entry 'P1-cu registered'; bar there, written before any picture existed: blind both-counts-right higher for P1-ct
with one-sided exact McNemar p below 0.05; blind too few rises by at most 8; blind contact falls by at most 16).

Built exactly as P1-cr's sheet (paper1_cr_blind.py): this file's items stage, paper1_sheets.py build, pages and check, then
paper1_tuning_blind.py's lists stage with the reviewer brief copied from paper1-p1bu-blind-bt, folder swapped. Fresh picture names
and seeds (shuffle 1250, overlap 1251; launch_p1cu_blind.sh). Every case is recounted, both pictures in this one round.

  items   items.json: P1-ct's single try (paper1-p1cu-626/rows, paper1_look_undo.py --mode b442-look-undo-both at commit c2a4ffff)
          and B442's single try (paper1-p1bt-learned-pick-626/b442-626, which links to paper1-p1af-centre-repair-c<k>/rows) of every
          one of the 626 cases, plus every anchor_repair picture of P1-aq (126) with its P1-aq and P1-af names; the number of cases
          whose two pictures are byte-identical is recorded (each appears twice under two names)
  lists   paper1_tuning_blind.py's lists stage with the brief from paper1-p1bu-blind-bt
  read    after the calls (choices stated before any call exists, as P1-cs's reader investigation/p1cs_blind_read.py):
            call      each picture's call is its list reviewer's (calls-list-NN.csv); the overlap's second call (calls-list-oN.csv)
                      only for the agreement numbers
            counts    right: red = blue = asked count; too many: red + blue above 2k; too few: below 2k; wrong split: 2k, not (k, k);
                      unreadable: a count that is not a whole number (counted apart, in none of the four)
            contact   the brief's definition: occlusion_correct not empty (exp_f_blind.touching); occlusion 'no' and blended band
                      'yes' reported beside it
            paired    one-sided exact McNemar per case (exp_f_common.mcnemar), P1-ct as a against B442 as b, on counts right and
                      contact
            bar       fixed in code below before any call exists; passes only if all three hold:
                        counts    P1-ct counts right above B442's and p_a_better below MAX_P (0.05)
                        too few   P1-ct too few minus B442 too few at most MAX_TOO_FEW_RISE (8)
                        contact   B442 contact minus P1-ct contact at most MAX_CONTACT_FALL (16)
            anchors   the 126 anchor_repair pictures: (red, blue) and counts-right agreement with their P1-aq calls
          Writes blind-read.json; refuses to overwrite; exits 1 if any picture lacks a call.

  bash launch_p1cu_blind.sh             (items, build, pages, check, lists)
  python paper1_cu_blind.py read --run paper1-p1cu-blind-626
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
CT = ROOT / "paper1-p1cu-626" / "rows"
B442 = ROOT / "paper1-p1bt-learned-pick-626" / "b442-626"
AQ = ROOT / "paper1-p1aq-blind-626"
BRIEF_ROUND = ROOT / "paper1-p1bu-blind-bt"
SPLIT = ROOT / "paper1-first-lone-red" / "split.json"
COUNTS = (1, 2, 3)
CT_SET, B442_SET = "p1ct_single", "b442_single"
MAX_P = 0.05
MAX_TOO_FEW_RISE = 8           # the 384 bar's +5 scaled to 626
MAX_CONTACT_FALL = 16          # the 384 bar's 10 scaled to 626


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
        ct, b4 = CT / f"count-{k}" / f"{s:06d}.png", B442 / f"count-{k}" / f"{s:06d}.png"
        identical += int(ct.is_file() and b4.is_file() and ct.read_bytes() == b4.read_bytes())
        items.append({"row": CT_SET, "sets": [CT_SET], "seed": s, "count": k, "side": "touching", "path": str(ct)})
        items.append({"row": B442_SET, "sets": [B442_SET], "seed": s, "count": k, "side": "touching", "path": str(b4)})
    aq_key = json.loads((AQ / "key.json").read_text())["key"]
    anchors = sorted((e for e in aq_key if e["row"] == tb.ANCHOR_ROW), key=lambda e: (e["count"], e["seed"]))
    for e in anchors:
        items.append({"row": tb.ANCHOR_ROW, "sets": [tb.ANCHOR_ROW], "seed": e["seed"], "count": e["count"], "side": "touching",
                      "path": e["path"], "p1aq_picture": e["picture"],
                      **({"p1af_picture": e["p1af_picture"]} if "p1af_picture" in e else {})})
    missing = [it["path"] for it in items if not Path(it["path"]).is_file()]
    summary = {"items": len(items), CT_SET: sum(it["row"] == CT_SET for it in items), B442_SET: sum(it["row"] == B442_SET for it in items),
               "cases_byte_identical": identical, "anchors": len(anchors),
               "anchors_per_count": {k: sum(e["count"] == k for e in anchors) for k in COUNTS},
               "anchor_rule": f"every {tb.ANCHOR_ROW} picture blind-called in {AQ.name}",
               "case_rule": "every evaluation touching case, P1-ct's and B442's single-try pictures", "missing_files": len(missing),
               "sources": {CT_SET: str(CT), B442_SET: str(B442.resolve()) + " (via " + str(B442) + ")"}}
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
    by = {s: {(e["count"], e["seed"]): calls[e["picture"]] for e in key if e["row"] == s} for s in (CT_SET, B442_SET)}
    if any(sorted(v) != sorted(cs) for v in by.values()) or len(cs) != 626:
        raise SystemExit("a set does not cover the 626 cases")
    out = {"sheet": str(folder), "cases": len(cs), "call_rule": "list reviewer's call; overlap second calls for agreement only",
           "sets": {}, "paired_p1ct_vs_b442": {}}
    vec = {}
    for s in (CT_SET, B442_SET):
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
        m = fc.mcnemar(vec[CT_SET][what], vec[B442_SET][what])
        out["paired_p1ct_vs_b442"][what] = {**m, "difference": m["a_right"] - m["b_right"]}
    ct, b4 = out["sets"][CT_SET], out["sets"][B442_SET]
    cm = out["paired_p1ct_vs_b442"]["counts"]
    checks = {"counts_right_higher_with_p_below": {"p1ct": ct["counts_right"], "b442": b4["counts_right"],
                                                    "p_p1ct_better": cm["p_a_better"], "max_p": MAX_P,
                                                    "holds": ct["counts_right"] > b4["counts_right"] and cm["p_a_better"] < MAX_P},
              "too_few_rise_at_most": {"p1ct": ct["too_few"], "b442": b4["too_few"], "rise": ct["too_few"] - b4["too_few"],
                                       "limit": MAX_TOO_FEW_RISE, "holds": ct["too_few"] - b4["too_few"] <= MAX_TOO_FEW_RISE},
              "contact_fall_at_most": {"p1ct": ct["contact"], "b442": b4["contact"], "fall": b4["contact"] - ct["contact"],
                                       "limit": MAX_CONTACT_FALL, "holds": b4["contact"] - ct["contact"] <= MAX_CONTACT_FALL}}
    out["bar"] = {"checks": checks, "passes": all(v["holds"] for v in checks.values())}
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
