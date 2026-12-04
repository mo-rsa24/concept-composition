#!/usr/bin/env python3
"""Paper 1, P1-cx: the blind count of P1-ct's single try against the joint model's tuned single try on the 626 evaluation touching
cases (supervisor page, entry 'P1-cw PASSES'; P1-cx registered there before this sheet existed; no sampling, both sets already drawn).

The two sets:
  P1-ct single try      paper1-p1cu-626/rows (paper1_look_undo.py --mode b442-look-undo-both at commit c2a4ffff; training seed 0)
  tuned joint, 1 try    paper1-exp-f05-rival-tuning/final/ema0.100-0001003-g2.0-r10 (EXP-F-05's chosen setting by its rule fixed
                        before any picture: EMA 0.100, the 1,003 kimg snapshot, autoguidance weight 2 with the 250 kimg snapshot as
                        guide, repair at step 10, hold 8; the one joint-model training run, paper1-joint-rival)

Built exactly as P1-cw's sheet (paper1_cw_blind.py): this file's items stage, paper1_sheets.py build, pages and check, then
paper1_tuning_blind.py's lists stage with the reviewer brief copied from paper1-p1bu-blind-bt, folder swapped. Fresh picture names
and seeds never used by an earlier sheet (shuffle 1280, overlap 1281; launch_p1cx_blind.sh). The set names (p1ct_single,
joint_tuned_single) do not appear in the sheet's folder name (paper1-p1cx-blind-626). Every case is recounted, both pictures in this
one round, so the comparison never crosses rounds.

  items   items.json: P1-ct's single try and the tuned joint single try of every one of the 626 cases, plus every anchor_repair
          picture of P1-aq (126) with its P1-aq and P1-af names; the number of cases whose two pictures are byte-identical is
          recorded (each appears twice under two names); the network calls per picture each run recorded
  lists   paper1_tuning_blind.py's lists stage with the brief from paper1-p1bu-blind-bt
  read    after the calls (choices stated before any call exists, as P1-cw's reader paper1_cw_blind.py):
            call      each picture's call is its list reviewer's (calls-list-NN.csv); the overlap's second call (calls-list-oN.csv)
                      only for the agreement numbers
            counts    right: red = blue = asked count; too many: red + blue above 2k; too few: below 2k; wrong split: 2k, not (k, k);
                      unreadable: a count that is not a whole number (counted apart, in none of the four)
            contact   the brief's definition: occlusion_correct not empty (exp_f_blind.touching); occlusion 'no' and blended band
                      'yes' reported beside it
            claims    fixed in code below before any call exists; each judged on its own, neither depends on the other:
                        counts    P1-ct counts right above the tuned joint's, and the one-sided exact McNemar p (exp_f_common.mcnemar,
                                  P1-ct as a, tuned joint as b) p_a_better below MAX_P (0.05)
                        contact   P1-ct contact above the tuned joint's, and p_a_better below MAX_P (0.05)
            compute   network calls per picture for each side as its run recorded them (summary.json, weighted by cases):
                      P1-ct expert_calls_per_picture + delta_calls_per_picture (3 experts and 2 correction calls per evaluation);
                      tuned joint network_calls_per_picture (main network and its autoguidance guide, 2 per evaluation); the
                      evaluations per picture beside each. Reported; decides nothing.
            learned   the learned-counter read already on record (deciding nothing): P1-ct 494 counts right, contact 555; tuned
                      joint 454, 524
            anchors   the 126 anchor_repair pictures: (red, blue) and counts-right agreement with their P1-aq calls
          Writes blind-read.json; refuses to overwrite; exits 1 if any picture lacks a call.

  bash launch_p1cx_blind.sh             (items, build, pages, check, lists)
  python paper1_cx_blind.py read --run paper1-p1cx-blind-626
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
CT_RUN = ROOT / "paper1-p1cu-626"
CT = CT_RUN / "rows"
JT = ROOT / "paper1-exp-f05-rival-tuning" / "final" / "ema0.100-0001003-g2.0-r10"
AQ = ROOT / "paper1-p1aq-blind-626"
BRIEF_ROUND = ROOT / "paper1-p1bu-blind-bt"
SPLIT = ROOT / "paper1-first-lone-red" / "split.json"
COUNTS = (1, 2, 3)
CT_SET, JT_SET = "p1ct_single", "joint_tuned_single"
MAX_P = 0.05                   # each claim: higher for P1-ct with one-sided exact McNemar p below 0.05
LEARNED_ON_RECORD = {CT_SET: {"counts_right": 494, "contact": 555}, JT_SET: {"counts_right": 454, "contact": 524}}


def resolve(path):
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def cases():
    split = json.loads(SPLIT.read_text())["evaluation"]
    return [(k, s) for k in COUNTS for s in sorted(split[f"count-{k}"]["touching"])]


def compute():
    """Network calls and evaluations per picture as each run recorded them, weighted by cases."""
    ct = [json.loads((CT_RUN / f"rows-c{k}" / "summary.json").read_text()) for k in COUNTS]
    n = sum(s["cases"] for s in ct)
    jt = json.loads((JT / "summary.json").read_text())
    return {CT_SET: {"cases": n,
                     "network_calls_per_picture": round(sum(s["cases"] * (s["expert_calls_per_picture"] + s["delta_calls_per_picture"])
                                                            for s in ct) / n, 3),
                     "evaluations_per_picture": round(sum(s["cases"] * s["evaluations_per_picture"] for s in ct) / n, 3),
                     "source": [str(CT_RUN / f"rows-c{k}" / "summary.json") for k in COUNTS],
                     "rule": "expert_calls_per_picture + delta_calls_per_picture per count, weighted by cases"},
            JT_SET: {"cases": jt["cases"], "network_calls_per_picture": jt["network_calls_per_picture"],
                     "evaluations_per_picture": jt["evaluations_per_picture"], "source": [str(JT / "summary.json")],
                     "rule": "network_calls_per_picture (2 per evaluation: main network and autoguidance guide)"}}


def cmd_items(args):
    folder = resolve(args.run)
    folder.mkdir(parents=True, exist_ok=True)
    items, identical = [], 0
    for k, s in cases():
        ct, jt = CT / f"count-{k}" / f"{s:06d}.png", JT / f"count-{k}" / f"{s:06d}.png"
        identical += int(ct.is_file() and jt.is_file() and ct.read_bytes() == jt.read_bytes())
        items.append({"row": CT_SET, "sets": [CT_SET], "seed": s, "count": k, "side": "touching", "path": str(ct)})
        items.append({"row": JT_SET, "sets": [JT_SET], "seed": s, "count": k, "side": "touching", "path": str(jt)})
    aq_key = json.loads((AQ / "key.json").read_text())["key"]
    anchors = sorted((e for e in aq_key if e["row"] == tb.ANCHOR_ROW), key=lambda e: (e["count"], e["seed"]))
    for e in anchors:
        items.append({"row": tb.ANCHOR_ROW, "sets": [tb.ANCHOR_ROW], "seed": e["seed"], "count": e["count"], "side": "touching",
                      "path": e["path"], "p1aq_picture": e["picture"],
                      **({"p1af_picture": e["p1af_picture"]} if "p1af_picture" in e else {})})
    missing = [it["path"] for it in items if not Path(it["path"]).is_file()]
    summary = {"items": len(items), CT_SET: sum(it["row"] == CT_SET for it in items), JT_SET: sum(it["row"] == JT_SET for it in items),
               "cases_byte_identical": identical, "anchors": len(anchors),
               "anchors_per_count": {k: sum(e["count"] == k for e in anchors) for k in COUNTS},
               "anchor_rule": f"every {tb.ANCHOR_ROW} picture blind-called in {AQ.name}",
               "case_rule": "every evaluation touching case, P1-ct's single try and the tuned joint single try", "missing_files": len(missing),
               "sources": {CT_SET: str(CT), JT_SET: str(JT)}, "compute": compute()}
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
    by = {s: {(e["count"], e["seed"]): calls[e["picture"]] for e in key if e["row"] == s} for s in (CT_SET, JT_SET)}
    if any(sorted(v) != sorted(cs) for v in by.values()) or len(cs) != 626:
        raise SystemExit("a set does not cover the 626 cases")
    out = {"sheet": str(folder), "cases": len(cs), "call_rule": "list reviewer's call; overlap second calls for agreement only",
           "sets": {}, "paired_p1ct_vs_joint_tuned": {}}
    vec = {}
    for s in (CT_SET, JT_SET):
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
        m = fc.mcnemar(vec[CT_SET][what], vec[JT_SET][what])
        out["paired_p1ct_vs_joint_tuned"][what] = {**m, "difference": m["a_right"] - m["b_right"]}
    ct, jt = out["sets"][CT_SET], out["sets"][JT_SET]
    pc, pk = out["paired_p1ct_vs_joint_tuned"]["counts"], out["paired_p1ct_vs_joint_tuned"]["contact"]
    out["claims"] = {
        "counts_right_higher_for_p1ct": {"p1ct": ct["counts_right"], "joint_tuned": jt["counts_right"],
                                         "difference": ct["counts_right"] - jt["counts_right"], "p_p1ct_better": pc["p_a_better"],
                                         "max_p": MAX_P, "holds": ct["counts_right"] > jt["counts_right"] and pc["p_a_better"] < MAX_P},
        "contact_higher_for_p1ct": {"p1ct": ct["contact"], "joint_tuned": jt["contact"], "difference": ct["contact"] - jt["contact"],
                                    "p_p1ct_better": pk["p_a_better"], "max_p": MAX_P,
                                    "holds": ct["contact"] > jt["contact"] and pk["p_a_better"] < MAX_P},
        "rule": "each claim judged on its own; no combined verdict"}
    out["compute"] = compute()
    out["learned_read_on_record_deciding_nothing"] = LEARNED_ON_RECORD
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
