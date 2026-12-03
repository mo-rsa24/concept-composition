#!/usr/bin/env python3
"""Paper 1, P1-bu: the blind count of P1-bt's learned-counter picks where they differ from P1-aj's blob-counter picks.

Why (supervisor page, P1-bt): on the 626 evaluation touching cases, P1-aj picked one of 4 tries per case with the colour-blob
counter, and those pictures were blind-counted in paper1-p1aq-blind-626 (row b442_best_of_4). P1-bt re-picked among the same 4
saved tries with the learned counter. Where both picked the same try the picture is the same file, byte for byte, so its P1-aq call
stands. Only the cases where the picks differ need new calls, and both picks of those cases are counted in this one round (P1-bt's
pick and, as the same-round control, P1-aj's) so the comparison never crosses rounds.

  cases   cases.json: per case, P1-aj's try and P1-bt's try; the differing cases by count; for every case with the same try, a
          byte comparison of the two picked pictures; for every case, a byte comparison of each picked picture against its saved
          try, so each folder is shown to hold the try its picks file names
  items   items.json: the P1-bt picture and the P1-aj picture of every differing case, each P1-aj picture carrying its neutral name
          in P1-aq, plus every anchor_repair picture of P1-aq (126) with its P1-aq and P1-af names, as paper1_tuning_blind.py does
  lists   paper1_tuning_blind.py's lists stage (list-NN.txt per page, the overlap split in two as list-o1 and list-o2, sets.json,
          lists.json and the leak search over calls/), with the reviewer brief copied from paper1-p1br-blind-tuning, folder swapped

  python paper1_bt_blind.py cases --run paper1-p1bu-blind-bt
  python paper1_bt_blind.py items --run paper1-p1bu-blind-bt
  python paper1_sheets.py build --run paper1-p1bu-blind-bt --items paper1-p1bu-blind-bt/items.json \\
      --rubric without-shadows --shuffle-seed 1205
  python paper1_sheets.py pages --run paper1-p1bu-blind-bt --per-page 128 --overlap-percent 10 --overlap-seed 1206
  python paper1_sheets.py check --run paper1-p1bu-blind-bt
  python paper1_bt_blind.py lists --run paper1-p1bu-blind-bt
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paper1_sheets as sh  # noqa: E402
import paper1_tuning_blind as tb  # noqa: E402

ROOT = sh.PAPER1_ROOT
AJ = ROOT / "paper1-p1aj-n4-626"                       # c<k>/picks.json (counter blob is what rows/ holds), c<k>/tries/try-<t>/
BT = ROOT / "paper1-p1bt-learned-pick-626" / "rows"    # picks.json and count-<k>/<seed:06d>.png
AQ = ROOT / "paper1-p1aq-blind-626"                    # key.json: row b442_best_of_4 is AJ/rows; row anchor_repair the anchors
AQ_ROW = "b442_best_of_4"
BRIEF_ROUND = ROOT / "paper1-p1br-blind-tuning"
TRY_OFFSET = 1_000_000                                  # try t of seed s is saved as <s + t * TRY_OFFSET:06d>.png
COUNTS = (1, 2, 3)
BT_SET, AJ_SET = "p1bt_learned_pick", "p1aj_blob_pick"


def resolve(path):
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def same_bytes(a, b):
    return Path(a).read_bytes() == Path(b).read_bytes()


def try_path(k, seed, t):
    return AJ / f"c{k}" / "tries" / f"try-{t}" / f"count-{k}" / f"{seed + t * TRY_OFFSET:06d}.png"


def cmd_cases(args):
    folder = resolve(args.run)
    folder.mkdir(parents=True, exist_ok=True)
    aj = {(p["count"], p["seed"]): p["try"] for k in COUNTS
          for p in json.loads((AJ / f"c{k}" / "picks.json").read_text()) if p["counter"] == "blob"}
    bt = {(p["count"], p["seed"]): p["try"] for p in json.loads((BT / "picks.json").read_text())}
    if set(aj) != set(bt):
        raise SystemExit(f"the two picks files cover different cases: {len(set(aj) ^ set(bt))} not shared")
    differ, same, problems = [], [], []
    for (k, seed) in sorted(aj):
        aj_png, bt_png = AJ / "rows" / f"count-{k}" / f"{seed:06d}.png", BT / f"count-{k}" / f"{seed:06d}.png"
        row = {"seed": seed, "count": k, "p1aj_try": aj[k, seed], "p1bt_try": bt[k, seed]}
        if not same_bytes(aj_png, try_path(k, seed, aj[k, seed])):
            problems.append({**row, "problem": "P1-aj picture is not its picked try"})
        if not same_bytes(bt_png, try_path(k, seed, bt[k, seed])):
            problems.append({**row, "problem": "P1-bt picture is not its picked try"})
        identical = same_bytes(aj_png, bt_png)
        if aj[k, seed] == bt[k, seed]:
            same.append({**row, "byte_identical": identical})
            if not identical:
                problems.append({**row, "problem": "same try, pictures differ"})
        else:
            differ.append({**row, "byte_identical": identical})
            if identical:
                problems.append({**row, "problem": "different tries, pictures byte-identical"})
    summary = {"cases": len(aj), "differing": len(differ), "same_try": len(same),
               "differing_per_count": {k: sum(r["count"] == k for r in differ) for k in COUNTS},
               "same_try_per_count": {k: sum(r["count"] == k for r in same) for k in COUNTS},
               "same_try_byte_identical": sum(r["byte_identical"] for r in same),
               "differing_byte_identical": sum(r["byte_identical"] for r in differ),
               "every_picture_is_its_picked_try": not any("is not its picked try" in p["problem"] for p in problems),
               "problems": len(problems),
               "sources": {"p1aj_picks": str(AJ / "c<k>" / "picks.json") + " (counter blob)", "p1aj_pictures": str(AJ / "rows"),
                           "p1bt_picks": str(BT / "picks.json"), "p1bt_pictures": str(BT),
                           "tries": str(AJ / "c<k>" / "tries" / "try-<t>" / "count-<k>")}}
    out = {"summary": summary, "problems": problems, "differing": differ, "same_try": same}
    (folder / "cases.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(summary), flush=True)
    raise SystemExit(1 if problems else 0)


def cmd_items(args):
    folder = resolve(args.run)
    cases = json.loads((folder / "cases.json").read_text())
    if cases["problems"]:
        raise SystemExit("cases.json lists problems; resolve them before building items")
    aq_key = json.loads((AQ / "key.json").read_text())["key"]
    aq_name = {(e["count"], e["seed"]): e["picture"] for e in aq_key if e["row"] == AQ_ROW}
    items = []
    for c in cases["differing"]:
        k, seed = c["count"], c["seed"]
        items.append({"row": BT_SET, "sets": [BT_SET], "seed": seed, "count": k, "side": "touching", "try": c["p1bt_try"],
                      "path": str(BT / f"count-{k}" / f"{seed:06d}.png")})
        aj_path = AJ / "rows" / f"count-{k}" / f"{seed:06d}.png"
        aq_entry = next(e for e in aq_key if e["row"] == AQ_ROW and e["count"] == k and e["seed"] == seed)
        if Path(aq_entry["path"]) != aj_path:
            raise SystemExit(f"P1-aq's {AQ_ROW} picture for count {k} seed {seed} is not {aj_path}")
        items.append({"row": AJ_SET, "sets": [AJ_SET], "seed": seed, "count": k, "side": "touching", "try": c["p1aj_try"],
                      "path": str(aj_path), "p1aq_picture": aq_name[k, seed]})
    anchors = sorted((e for e in aq_key if e["row"] == tb.ANCHOR_ROW), key=lambda e: (e["count"], e["seed"]))
    for e in anchors:
        items.append({"row": tb.ANCHOR_ROW, "sets": [tb.ANCHOR_ROW], "seed": e["seed"], "count": e["count"], "side": "touching",
                      "path": e["path"], "p1aq_picture": e["picture"],
                      **({"p1af_picture": e["p1af_picture"]} if "p1af_picture" in e else {})})
    missing = [it["path"] for it in items if not Path(it["path"]).is_file()]
    summary = {"items": len(items), BT_SET: sum(it["row"] == BT_SET for it in items),
               AJ_SET: sum(it["row"] == AJ_SET for it in items),
               "per_count": {s: {k: sum(it["row"] == s and it["count"] == k for it in items) for k in COUNTS} for s in (BT_SET, AJ_SET)},
               "anchors": len(anchors), "anchors_per_count": {k: sum(e["count"] == k for e in anchors) for k in COUNTS},
               "anchor_rule": f"every {tb.ANCHOR_ROW} picture blind-called in {AQ.name}",
               "case_rule": "every evaluation touching case where P1-bt's try differs from P1-aj's, both pictures (cases.json)",
               "missing_files": len(missing)}
    (folder / "items.json").write_text(json.dumps({"set": "evaluation", "summary": summary, "items": items}, indent=1) + "\n")
    print(json.dumps(summary), flush=True)
    if missing:
        print("missing, first:", missing[:1])
        raise SystemExit(1)


def cmd_lists(args):
    tb.LAST_ROUND = BRIEF_ROUND        # the brief to copy, with its folder swapped for this one; the rest of the stage is unchanged
    tb.cmd_lists(args)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)
    for stage in ("cases", "items", "lists"):
        sub.add_parser(stage).add_argument("--run", required=True)
    args = ap.parse_args(argv)
    {"cases": cmd_cases, "items": cmd_items, "lists": cmd_lists}[args.stage](args)


if __name__ == "__main__":
    main()
