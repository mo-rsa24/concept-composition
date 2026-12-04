#!/usr/bin/env python3
"""Paper 1, QI12: the learned counter's saved reads against the blind reviewer calls on two sheets (supervisor page, entry
'P1-ct (CT6d revision 2): FAILS its screen on counts right; CT6d is closed', which registers QI12 with no bar). CPU, saved files only:
no picture is re-read by any counter here.

Sheets and sets (each sheet holds B442 and one method on the same 384 tuning touching cases, plus 126 anchor pictures):
  paper1-p1cq-blind-halved-384   p1cm_halved (learned read: paper1-p1cm-screen/read-learned, entry rows-halved) and b442
  paper1-p1cs-blind-384          p1cs        (learned read: paper1-p1cs-screen/read-learned, entry rows) and b442
  b442's learned read is the paper1-p1ah-screen-b442/rows entry of the same screen read file; the script checks the B442 entries
  in the two screens' files agree seed by seed and that each key's picture path sits in the read's pictures folder.

Choices, as in p1cq_blind_read.py and p1cs_blind_read.py:
  blind call   each picture's list reviewer's call (exp_f_blind.read_list_calls 'main'); the overlap second calls are used only for
               the reviewer-against-reviewer agreement on the overlap pictures, reported beside the counter's agreement on the same
  outcome      right: (red, blue) = (k, k); too many: red + blue above 2k; too few: below 2k; wrong split: 2k, not (k, k);
               unreadable (blind only): a count that is not a whole number, reported apart from the 4x4 table
  table        rows the counter's outcome, columns the blind outcome
  recall       of blind too few: share of blind too-few cases the counter also calls too few (same for too many); precision beside it
  B442         counted once per sheet (the two sheets have independent blind calls on the same 384 B442 pictures), and the two sheets'
               blind calls on B442 compared with each other
  anchors      the 126 anchor_repair pictures (paper1-p1x-eval-r14-h8-c*/rows) have blind calls on both sheets and in P1-aq, but no
               saved learned-counter read covers them (only the blob read in their read/ folders), so the counter is not compared on
               them; the script records the search result and the blind-against-P1-aq numbers already in each blind-read.json

Writes /datasets/mmolefe/poe_repair_min/paper1/paper1-qi12-counter-vs-blind/{counter-vs-blind.json, per-case.csv}; refuses to
overwrite.

  python qi12_counter_vs_blind.py
"""
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import exp_f_blind as eb  # noqa: E402
import exp_f_common as fc  # noqa: E402

OUT = fc.ROOT / "paper1-qi12-counter-vs-blind"
B442_ROWS = str(fc.ROOT / "paper1-p1ah-screen-b442" / "rows")
SHEETS = {
    "paper1-p1cq-blind-halved-384": {"method": "p1cm_halved", "read": fc.ROOT / "paper1-p1cm-screen" / "read-learned" / "count-read.json",
                                     "rows": str(fc.ROOT / "paper1-p1cm-screen" / "rows-halved")},
    "paper1-p1cs-blind-384": {"method": "p1cs", "read": fc.ROOT / "paper1-p1cs-screen" / "read-learned" / "count-read.json",
                              "rows": str(fc.ROOT / "paper1-p1cs-screen" / "rows")},
}
KINDS = ("right", "too many", "too few", "wrong split")


def kind(r, b, k):
    r, b = eb.to_int(r), eb.to_int(b)
    if r is None or b is None:
        return "unreadable"
    if (r, b) == (k, k):
        return "right"
    return "too many" if r + b > 2 * k else "too few" if r + b < 2 * k else "wrong split"


def learned(read_path, rows):
    d = json.loads(Path(read_path).read_text())[rows]
    if d["settings"]["counter"] != "learned":
        raise SystemExit(f"{read_path} {rows} is not a learned read")
    return {(int(c.split("-")[1]), s["seed"]): s for c, v in d["per_count"].items() for s in v["per_seed"]}


def compare(cases, counter, blind):
    """cases: list of (k, seed); counter: case -> per-seed read; blind: case -> call."""
    table = {ck: {bk: 0 for bk in KINDS + ("unreadable",)} for ck in KINDS}
    exact = red = blue = 0
    rows = []
    for c in cases:
        k = c[0]
        ck = kind(counter[c]["red_count"], counter[c]["blue_count"], k)
        bk = kind(blind[c]["red_count"], blind[c]["blue_count"], k)
        table[ck][bk] += 1
        cr, cb = int(counter[c]["red_count"]), int(counter[c]["blue_count"])
        br, bb = eb.to_int(blind[c]["red_count"]), eb.to_int(blind[c]["blue_count"])
        red += cr == br
        blue += cb == bb
        exact += (cr, cb) == (br, bb)
        rows.append((k, c[1], cr, cb, ck, blind[c]["red_count"], blind[c]["blue_count"], bk))
    col = {bk: sum(table[ck][bk] for ck in KINDS) for bk in KINDS + ("unreadable",)}
    row = {ck: sum(table[ck].values()) for ck in KINDS}
    per_kind = {bk: {"blind": col[bk], "counter": row[bk], "both": table[bk][bk],
                     "recall": round(table[bk][bk] / col[bk], 3) if col[bk] else None,
                     "precision": round(table[bk][bk] / row[bk], 3) if row[bk] else None} for bk in KINDS}
    return {"cases": len(cases), "table_counter_rows_blind_columns": table, "blind_totals": col, "counter_totals": row,
            "outcome_agreement": sum(table[x][x] for x in KINDS), "exact_red_and_blue": exact, "red_same": red, "blue_same": blue,
            "per_kind": per_kind}, rows


def main():
    OUT.mkdir(parents=False, exist_ok=True)
    out_json, out_csv = OUT / "counter-vs-blind.json", OUT / "per-case.csv"
    for p in (out_json, out_csv):
        if p.exists():
            raise SystemExit(f"{p} exists; refusing to overwrite")
    result = {"call_rule": "list reviewer's call; overlap second calls for reviewer agreement only",
              "counter": "learned (paper1-p1ai-counter/counter.pt, threshold 0.5), saved screen reads", "sheets": {}}
    b442_reads = {}
    b442_blind = {}
    csv_rows = []
    for name, cfg in SHEETS.items():
        folder = fc.ROOT / name
        key = json.loads((folder / "key.json").read_text())["key"]
        calls = eb.read_list_calls(folder / "calls", "main")
        second = eb.read_list_calls(folder / "calls", "overlap")
        reads = {cfg["method"]: learned(cfg["read"], cfg["rows"]), "b442": learned(cfg["read"], B442_ROWS)}
        b442_reads[name] = reads["b442"]
        roots = {cfg["method"]: cfg["rows"], "b442": B442_ROWS}
        sheet = {"read_file": str(cfg["read"]), "sets": {}}
        for s in (cfg["method"], "b442"):
            ents = [e for e in key if e["row"] == s]
            for e in ents:
                if not e["path"].startswith(roots[s] + "/"):
                    raise SystemExit(f"{name} {e['picture']} path {e['path']} is not under {roots[s]}")
            blind = {(e["count"], e["seed"]): calls[e["picture"]] for e in ents}
            cases = sorted(blind)
            if len(cases) != 384 or any(c not in reads[s] for c in cases):
                raise SystemExit(f"{name} {s}: {len(cases)} cases, or some lack a learned read")
            res, rows = compare(cases, reads[s], blind)
            # overlap: same pictures, reviewer against reviewer and counter against each reviewer
            ov = [e for e in ents if e["picture"] in second]
            ovb = {(e["count"], e["seed"]): second[e["picture"]] for e in ov}
            ovc = sorted(ovb)
            if ovc:
                rr = sum(kind(blind[c]["red_count"], blind[c]["blue_count"], c[0]) == kind(ovb[c]["red_count"], ovb[c]["blue_count"], c[0])
                         for c in ovc)
                rx = sum((blind[c]["red_count"], blind[c]["blue_count"]) == (ovb[c]["red_count"], ovb[c]["blue_count"]) for c in ovc)
                cm, _ = compare(ovc, reads[s], blind)
                cs, _ = compare(ovc, reads[s], ovb)
                res["overlap"] = {"pictures": len(ovc),
                                  "reviewer_vs_reviewer": {"outcome_agreement": rr, "exact_red_and_blue": rx},
                                  "counter_vs_list_reviewer": {"outcome_agreement": cm["outcome_agreement"],
                                                               "exact_red_and_blue": cm["exact_red_and_blue"]},
                                  "counter_vs_second_reviewer": {"outcome_agreement": cs["outcome_agreement"],
                                                                 "exact_red_and_blue": cs["exact_red_and_blue"]}}
            sheet["sets"][s] = res
            csv_rows += [(name, s) + r for r in rows]
            if s == "b442":
                b442_blind[name] = blind
        bl = json.loads((folder / "blind-read.json").read_text())
        sheet["anchors_blind_vs_p1aq_from_blind_read"] = bl.get("anchors")
        result["sheets"][name] = sheet
    n1, n2 = list(SHEETS)
    same_read = sorted(b442_reads[n1]) == sorted(b442_reads[n2]) and all(
        (b442_reads[n1][c]["red_count"], b442_reads[n1][c]["blue_count"]) == (b442_reads[n2][c]["red_count"], b442_reads[n2][c]["blue_count"])
        for c in b442_reads[n1])
    cases = sorted(b442_blind[n1])
    kk = lambda call, k: kind(call["red_count"], call["blue_count"], k)  # noqa: E731
    cross = {bk: {bk2: 0 for bk2 in KINDS + ("unreadable",)} for bk in KINDS + ("unreadable",)}
    for c in cases:
        cross[kk(b442_blind[n1][c], c[0])][kk(b442_blind[n2][c], c[0])] += 1
    result["b442_two_sheets"] = {
        "learned_reads_identical": same_read,
        "blind_exact_red_and_blue_same": sum((b442_blind[n1][c]["red_count"], b442_blind[n1][c]["blue_count"]) ==
                                             (b442_blind[n2][c]["red_count"], b442_blind[n2][c]["blue_count"]) for c in cases),
        "blind_outcome_same": sum(cross[x][x] for x in cross),
        "blind_outcome_table_rows_" + n1 + "_columns_" + n2: cross}
    result["anchors"] = ("no saved learned-counter read covers the 126 anchor pictures (paper1-p1x-eval-r14-h8-c1/2/3 rows): a search of "
                         "every */*/count-read.json and */*/*/count-read.json under the paper1 root for a learned entry resolving there "
                         "found none; their read/ folders hold the blob read only. Counter against P1-aq not computed.")
    fc.write_json(out_json, result)
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sheet", "set", "count", "seed", "counter_red", "counter_blue", "counter_outcome", "blind_red", "blind_blue",
                    "blind_outcome"])
        w.writerows(csv_rows)
    print(json.dumps(result, indent=1), flush=True)


if __name__ == "__main__":
    main()
