#!/usr/bin/env python3
"""Paper 1, P1-cr: the blind count of P1-cq's picked pictures against P1-bt's picked pictures on the 626 evaluation touching cases
(supervisor page, entry 'P1-cq blind round'; bar there: blind both-counts-right not below 575 (P1-bt's 585 minus 10), blind contact
not below P1-bt's blind contact minus 10, read by the same call rule).

Built as P1-bu's sheet was (paper1_bt_blind.py): paper1_sheets.py build, pages and check, then paper1_tuning_blind.py's lists stage
with the reviewer brief copied from paper1-p1bu-blind-bt, folder swapped. P1-bu recounted only the cases whose picks differed, because
the rest were byte-identical; here the two pictures come from different samplers, so every case is recounted, both pictures in this
one round, so the comparison never crosses rounds.

  items   items.json: P1-cq's picture (paper1-p1cq-626/rows) and P1-bt's picture (paper1-p1bt-learned-pick-626/rows) of every one of
          the 626 cases, plus every anchor_repair picture of P1-aq (126) with its P1-aq and P1-af names; the number of cases whose two
          pictures are byte-identical is recorded (each appears twice under two names)
  lists   paper1_tuning_blind.py's lists stage with the brief from paper1-p1bu-blind-bt
  read    after the calls (choices stated before any call is read): each picture's call is its list reviewer's (calls-list-NN.csv),
          as P1-aq, P1-br, P1-bu and P1-cq's round; the overlap's second call (calls-list-oN.csv) only for agreement. Counts right:
          red = blue = asked count; too many / too few / wrong split by red + blue against 2k. Contact: the brief's, occlusion_correct
          not empty. One-sided exact McNemar per case, P1-cq as a against P1-bt as b (same round), on counts right and contact. The bar
          numbers: P1-cq's blind counts right against 575 and its blind contact against P1-bt's same-round blind contact minus 10;
          P1-bt's P1-bu/P1-aq figures (585 counts right, 578 touching) reported beside its same-round ones. Anchors against P1-aq.
          Writes blind-read.json; refuses to overwrite.

  python paper1_cr_blind.py items --run paper1-p1cr-blind-626
  python paper1_sheets.py build --run paper1-p1cr-blind-626 --items paper1-p1cr-blind-626/items.json --rubric without-shadows \\
      --shuffle-seed 1232
  python paper1_sheets.py pages --run paper1-p1cr-blind-626 --per-page 128 --overlap-percent 10 --overlap-seed 1233
  python paper1_sheets.py check --run paper1-p1cr-blind-626
  python paper1_cr_blind.py lists --run paper1-p1cr-blind-626
  python paper1_cr_blind.py read --run paper1-p1cr-blind-626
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
CQ = ROOT / "paper1-p1cq-626" / "rows"
BT = ROOT / "paper1-p1bt-learned-pick-626" / "rows"
AQ = ROOT / "paper1-p1aq-blind-626"
BRIEF_ROUND = ROOT / "paper1-p1bu-blind-bt"
SPLIT = ROOT / "paper1-first-lone-red" / "split.json"
COUNTS = (1, 2, 3)
CQ_SET, BT_SET = "p1cq_halved_pick", "p1bt_learned_pick"
BAR_COUNTS = 575                 # P1-bt's blind 585 minus 10
BT_PRIOR = {"counts_right": 585, "touching": 578}   # P1-bt's blind figures from P1-bu with P1-aq's calls for the unchanged cases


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
        cq, bt = CQ / f"count-{k}" / f"{s:06d}.png", BT / f"count-{k}" / f"{s:06d}.png"
        identical += int(cq.is_file() and bt.is_file() and cq.read_bytes() == bt.read_bytes())
        items.append({"row": CQ_SET, "sets": [CQ_SET], "seed": s, "count": k, "side": "touching", "path": str(cq)})
        items.append({"row": BT_SET, "sets": [BT_SET], "seed": s, "count": k, "side": "touching", "path": str(bt)})
    aq_key = json.loads((AQ / "key.json").read_text())["key"]
    anchors = sorted((e for e in aq_key if e["row"] == tb.ANCHOR_ROW), key=lambda e: (e["count"], e["seed"]))
    for e in anchors:
        items.append({"row": tb.ANCHOR_ROW, "sets": [tb.ANCHOR_ROW], "seed": e["seed"], "count": e["count"], "side": "touching",
                      "path": e["path"], "p1aq_picture": e["picture"],
                      **({"p1af_picture": e["p1af_picture"]} if "p1af_picture" in e else {})})
    missing = [it["path"] for it in items if not Path(it["path"]).is_file()]
    summary = {"items": len(items), CQ_SET: sum(it["row"] == CQ_SET for it in items), BT_SET: sum(it["row"] == BT_SET for it in items),
               "cases_byte_identical": identical, "anchors": len(anchors),
               "anchors_per_count": {k: sum(e["count"] == k for e in anchors) for k in COUNTS},
               "anchor_rule": f"every {tb.ANCHOR_ROW} picture blind-called in {AQ.name}",
               "case_rule": "every evaluation touching case, P1-cq's and P1-bt's picked pictures", "missing_files": len(missing),
               "sources": {CQ_SET: str(CQ), BT_SET: str(BT)}}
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
    by = {s: {(e["count"], e["seed"]): calls[e["picture"]] for e in key if e["row"] == s} for s in (CQ_SET, BT_SET)}
    if any(sorted(v) != sorted(cs) for v in by.values()):
        raise SystemExit("a set does not cover the 626 cases")
    out = {"sheet": str(folder), "cases": len(cs), "call_rule": "list reviewer's call; overlap second calls for agreement only",
           "sets": {}, "paired_p1cq_vs_p1bt": {}}
    vec = {}
    for s in (CQ_SET, BT_SET):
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
        m = fc.mcnemar(vec[CQ_SET][what], vec[BT_SET][what])
        out["paired_p1cq_vs_p1bt"][what] = {**m, "difference": m["a_right"] - m["b_right"]}
    cq, bt = out["sets"][CQ_SET], out["sets"][BT_SET]
    out["bar"] = {"counts_right": cq["counts_right"], "counts_limit": BAR_COUNTS, "counts_met": cq["counts_right"] >= BAR_COUNTS,
                  "contact": cq["contact"], "contact_limit_same_round": bt["contact"] - 10,
                  "contact_met_same_round": cq["contact"] >= bt["contact"] - 10,
                  "contact_limit_p1bu": BT_PRIOR["touching"] - 10, "contact_met_p1bu": cq["contact"] >= BT_PRIOR["touching"] - 10,
                  "p1bt_prior_blind": BT_PRIOR}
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
