#!/usr/bin/env python3
"""Paper 1, the blind read of the halved single try against B442's single try on the 384 tuning touching cases (sheet
paper1-p1cq-blind-halved-384, built by launch_p1cq.sh blind; supervisor page, entry 'P1-cm (QI10): BOTH arms PASS'; bar there: neither
counts right nor contact down more than 10 by the blind call).

Choices, stated before any call is read:
  call      each picture's call is its list reviewer's (calls-list-NN.csv), as in P1-aq, P1-br and P1-bu (exp_f_blind.read_list_calls);
            the second reviewer's call on the overlap (calls-list-oN.csv) is used only for the agreement numbers
  counts    right: red_count = blue_count = asked count; too many: red + blue above 2k; too few: below 2k; wrong split: 2k, not (k, k);
            unreadable: a count that is not a whole number (counted apart)
  contact   the brief's definition: a red object meets a blue one, i.e. occlusion_correct is not empty (exp_f_blind.touching);
            occlusion_correct 'no' and blended_band 'yes' reported beside it
  paired    one-sided exact McNemar per case (exp_f_common.mcnemar), halved as a against B442 as b, on counts right and on contact;
            the difference halved minus B442 is the number the bar reads
  anchors   the 126 anchor_repair pictures: exact (red, blue) call and counts-right agreement with their P1-aq calls

Writes <sheet folder>/blind-read.json; refuses to overwrite; exits 1 if any picture lacks a call.

  python p1cq_blind_read.py --run paper1-p1cq-blind-halved-384
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import exp_f_blind as eb  # noqa: E402
import exp_f_common as fc  # noqa: E402

SETS = ("p1cm_halved", "b442")


def kind(call, k):
    r, b = eb.to_int(call["red_count"]), eb.to_int(call["blue_count"])
    if r is None or b is None:
        return "unreadable"
    if (r, b) == (k, k):
        return "right"
    return "too many" if r + b > 2 * k else "too few" if r + b < 2 * k else "wrong split"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    a = ap.parse_args(argv)
    folder = fc.ROOT / a.run
    out_path = folder / "blind-read.json"
    if out_path.exists():
        raise SystemExit(f"{out_path} exists; refusing to overwrite")
    key = json.loads((folder / "key.json").read_text())["key"]
    calls = eb.read_list_calls(folder / "calls", "main")
    second = eb.read_list_calls(folder / "calls", "overlap")
    missing = [e["picture"] for e in key if e["picture"] not in calls]
    if missing:
        raise SystemExit(f"{len(missing)} pictures without a call, first {missing[:3]}")
    by = {s: {(e["count"], e["seed"]): calls[e["picture"]] for e in key if e["row"] == s} for s in SETS}
    cases = sorted(by[SETS[0]])
    if sorted(by[SETS[1]]) != cases or len(cases) != 384:
        raise SystemExit("the two sets do not cover the same 384 cases")
    out = {"sheet": str(folder), "cases": len(cases), "call_rule": "list reviewer's call; overlap second calls for agreement only",
           "sets": {}, "paired_halved_vs_b442": {}}
    vec = {}
    for s in SETS:
        kinds = [kind(by[s][c], c[0]) for c in cases]
        touch = [eb.touching(by[s][c]) for c in cases]
        vec[s] = {"counts": [x == "right" for x in kinds], "contact": touch}
        out["sets"][s] = {"counts_right": kinds.count("right"),
                          "by_count": [sum(x == "right" for x, c in zip(kinds, cases) if c[0] == k) for k in (1, 2, 3)],
                          "too_many": kinds.count("too many"), "too_few": kinds.count("too few"),
                          "wrong_split": kinds.count("wrong split"), "unreadable": kinds.count("unreadable"),
                          "contact": sum(touch),
                          "occlusion_no": sum(by[s][c]["occlusion_correct"] == "no" for c in cases),
                          "blended_yes": sum(by[s][c]["blended_band"] == "yes" for c in cases)}
    for what in ("counts", "contact"):
        m = fc.mcnemar(vec["p1cm_halved"][what], vec["b442"][what])
        out["paired_halved_vs_b442"][what] = {**m, "difference": m["a_right"] - m["b_right"]}
    aq = eb.merged_calls(eb.P1AQ)
    anchors = [e for e in key if e["row"] == "anchor_repair"]
    rb = lambda c: (c["red_count"], c["blue_count"])  # noqa: E731
    out["anchors"] = {"pictures": len(anchors),
                      "same_red_blue_as_p1aq": sum(rb(calls[e["picture"]]) == rb(aq[e["p1aq_picture"]]) for e in anchors),
                      "same_counts_right_as_p1aq": sum(eb.right(calls[e["picture"]], e["count"]) == eb.right(aq[e["p1aq_picture"]], e["count"])
                                                       for e in anchors),
                      "right_now": sum(eb.right(calls[e["picture"]], e["count"]) for e in anchors),
                      "right_p1aq": sum(eb.right(aq[e["p1aq_picture"]], e["count"]) for e in anchors)}
    both = [p for p in second if p in calls]
    out["overlap_agreement"] = {"pictures": len(both),
                                "same_red_blue": sum(rb(calls[p]) == rb(second[p]) for p in both),
                                "same_counts_right": sum(
                                    eb.right(calls[p], e["count"]) == eb.right(second[p], e["count"])
                                    for e in key for p in [e["picture"]] if p in second),
                                "same_contact": sum(eb.touching(calls[p]) == eb.touching(second[p]) for p in both)}
    fc.write_json(out_path, out)
    print(json.dumps(out, indent=1), flush=True)


if __name__ == "__main__":
    main()
