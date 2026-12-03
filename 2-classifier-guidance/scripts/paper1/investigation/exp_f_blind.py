#!/usr/bin/env python3
"""The shared blind sheet of EXP-F-02, EXP-F-04 and EXP-F-08 (registered at commit 85829943), and its read once the calls are in.

One sheet, because the rows ask for it: F-02 calls the best version's training seeds 1 and 2 "on one sheet with seed 0", with "same
sheet, same reviewers, same rubric, hidden controls from EXP-F-08"; F-04 is evaluated "blind on one sheet with the best version";
F-08's controls are hidden among real pictures. It lives in paper1-exp-f02-blind-seeds/ (F-02's registered output folder).

Sets on the sheet (row names never reach the sheet folder; key.json sits beside it):
  b442_s0, b442_s1, b442_s2   the best version with layout repair, training seeds 0 (P1-af, re-called), 1 and 2 (P1-am), the 626
  joint_repair_tries          the joint model with repair, each distinct try that best of N picks for N = 1 to 5 (EXP-F-04); a picture
                              picked by several N appears once, its sets listing every N it stands for (best_of_1 is try 0)
  anchor_repair               the 126 anchors of the last round (P1-aq), which P1-af called first: layout repair on Method A
  control_*                   EXP-F-08's four hidden controls, 40 each (exp_f08_evaluator.py controls)
Built with paper1_sheets.py's own build and check (shuffled, neutral letter names, 4 times size from pixels, key outside the sheet),
rubric v1 without shadows as in P1-af and P1-aq. Reviewer lists of about 125 pictures in file order (calls/list-NN.txt), and a 10
percent overlap drawn by a seeded generator over the neutral names (calls/list-oN.txt). The reviewer brief is P1-aq's word for word
with this sheet's paths.

Subcommands:
  items   items.json in --run from the sources above (F-04's picks.json and F-08's controls.json must exist)
  build   paper1_sheets build, the lists, the brief and paper1_sheets check (exit 1 on a leak)
  read    after the calls: blind-read.json here (F-02's numbers against its row) and in paper1-exp-f04-matched-compute/ (F-04's)
"""
import argparse
import csv
import hashlib
import json
import math
import random
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import exp_f_common as fc  # noqa: E402
import paper1_sample as ps  # noqa: E402
import paper1_sheets as sh  # noqa: E402

ROOT = ps.PAPER1_ROOT
RUN = "paper1-exp-f02-blind-seeds"
F04 = ROOT / "paper1-exp-f04-matched-compute"
F08 = ROOT / "paper1-exp-f08-evaluator"
P1AQ = ROOT / "paper1-p1aq-blind-626"
P1AF = ROOT / "paper1-p1af-blind-626"
SEED_ROWS = {"b442_s0": "paper1-p1af-centre-repair-c{k}", "b442_s1": "paper1-p1am-centre-s1-repair-c{k}",
             "b442_s2": "paper1-p1am-centre-s2-repair-c{k}"}
TRY_OFFSET = 1_000_000
NS = (1, 2, 3, 4, 5)
SHUFFLE_SEED = 20261203
OVERLAP_SEED = 20261207
PER_LIST = 125
OVERLAP_PERCENT = 10
RUBRIC = "without-shadows"


def sha(path):
    return hashlib.sha256(np.asarray(Image.open(path).convert("RGB")).tobytes()).hexdigest()


def cmd_items(args):
    folder = ps.run_dir(args)
    items = []
    for row, pattern in SEED_ROWS.items():
        for k in ps.COUNTS:
            for s in fc.split_seeds(k):
                items.append({"row": row, "sets": [row], "seed": s, "count": k, "side": "touching",
                              "path": str(ROOT / pattern.format(k=k) / "rows" / f"count-{k}" / f"{s:06d}.png")})
    picks = json.loads((F04 / "picks.json").read_text())["cases"]
    for k in ps.COUNTS:
        for r in picks[f"count-{k}"]:
            by_try = {}
            for n in NS:
                by_try.setdefault(r[f"best_of_{n}"]["try"], []).append(f"joint_best_of_{n}")
            for j, sets in sorted(by_try.items()):
                items.append({"row": "joint_repair_tries", "sets": sets, "seed": r["seed"], "count": k, "side": "touching", "try": j,
                              "path": str(F04 / f"try-{j}" / f"count-{k}" / f"{r['seed'] + j * TRY_OFFSET:06d}.png")})
    for e in json.loads((P1AQ / "key.json").read_text())["key"]:
        if e["row"] == "anchor_repair":
            items.append({"row": "anchor_repair", "sets": ["anchor_repair"], "seed": e["seed"], "count": e["count"], "side": "touching",
                          "path": e["path"], "p1af_picture": e["p1af_picture"], "p1aq_picture": e["picture"]})
    controls = json.loads((F08 / "controls" / "controls.json").read_text())["items"]
    items += controls
    missing = [it["path"] for it in items if not Path(it["path"]).is_file()]
    hashes = {}
    for it in items:
        hashes.setdefault(sha(it["path"]), []).append(it["row"])
    dup = {h: rows for h, rows in hashes.items() if len(rows) > 1}
    summary = {"items": len(items), **{r: sum(it["row"] == r for it in items) for r in sorted({it["row"] for it in items})},
               "joint_cases_per_set": {f"joint_best_of_{n}": sum(f"joint_best_of_{n}" in it["sets"] for it in items) for n in NS},
               "pixel_duplicates": len(dup), "duplicate_rows": sorted({" & ".join(sorted(v)) for v in dup.values()}),
               "missing_files": len(missing), "shuffle_seed": SHUFFLE_SEED, "overlap_seed": OVERLAP_SEED}
    fc.write_json(folder / "items.json", {"set": "evaluation", "summary": summary, "items": items})
    print(json.dumps(summary), flush=True)
    if missing:
        raise SystemExit(f"missing, first: {missing[0]}")


BRIEF_SOURCE = P1AQ / "calls" / "reviewer-brief.md"


def cmd_build(args):
    folder = ps.run_dir(args)
    common = SimpleNamespace(root=args.root, run=args.run)
    sh.cmd_build(SimpleNamespace(**vars(common), items=str(folder / "items.json"), rubric=RUBRIC, shuffle_seed=SHUFFLE_SEED,
                                 reviewers="a,b,c"))
    names = sorted(p.name for p in (folder / sh.SHEET_DIR).glob("*.png"))
    calls = folder / "calls"
    calls.mkdir(exist_ok=True)
    n_lists = max(1, round(len(names) / PER_LIST))
    bounds = np.linspace(0, len(names), n_lists + 1).round().astype(int)
    lists = {}
    for i in range(n_lists):
        lists[f"list-{i + 1:02d}"] = names[bounds[i]:bounds[i + 1]]
    k = math.ceil(len(names) * OVERLAP_PERCENT / 100)
    overlap = sorted(random.Random(OVERLAP_SEED).sample(names, k))
    n_o = max(1, round(len(overlap) / PER_LIST))
    ob = np.linspace(0, len(overlap), n_o + 1).round().astype(int)
    for i in range(n_o):
        lists[f"list-o{i + 1}"] = overlap[ob[i]:ob[i + 1]]
    for name, members in lists.items():
        (calls / f"{name}.txt").write_text("\n".join(members) + "\n")
    brief = BRIEF_SOURCE.read_text().replace(str(P1AQ), str(folder))
    if str(P1AQ) in brief or str(folder) not in brief:
        raise SystemExit("the brief's paths did not carry over")
    (calls / "reviewer-brief.md").write_text(brief)
    fc.write_json(folder / "lists.json", {"lists": {n: len(m) for n, m in lists.items()}, "per_list": PER_LIST,
                                          "overlap_percent": OVERLAP_PERCENT, "overlap_seed": OVERLAP_SEED, "pictures": len(names)})
    print(json.dumps({"pictures": len(names), "lists": {n: len(m) for n, m in lists.items()}}), flush=True)
    try:
        sh.cmd_check(common)
    except SystemExit as e:
        if e.code:
            raise


# ---------------------------------------------------------------------------------------------------------------------------------------
# reading the calls


def read_list_calls(calls_dir, which):
    """picture -> call, from calls-list-NN.csv (which='main') or calls-list-oN.csv (which='overlap')."""
    out = {}
    for path in sorted(calls_dir.glob("calls-list-*.csv")):
        is_overlap = re.match(r"calls-list-o\d+\.csv", path.name) is not None
        if (which == "overlap") != is_overlap:
            continue
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                out[r["picture"].strip()] = {k: (r.get(k) or "").strip().lower() for k in sh.FIELDS}
    return out


def merged_calls(run_folder):
    return read_list_calls(Path(run_folder) / "calls", "main")


def to_int(v):
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def right(call, k):
    return call is not None and to_int(call["red_count"]) == k and to_int(call["blue_count"]) == k


def touching(call):
    return call is not None and call["occlusion_correct"] != ""


def cmd_read(args):
    folder = ps.run_dir(args)
    key = json.loads((folder / "key.json").read_text())["key"]
    calls = merged_calls(folder)
    second = read_list_calls(folder / "calls", "overlap")
    missing = [e["picture"] for e in key if e["picture"] not in calls]
    by_set = {}
    for e in key:
        for s in e.get("sets", [e["row"]]):
            by_set.setdefault(s, {})[(e["count"], e["seed"])] = e
    cases = [(k, s) for k in ps.COUNTS for s in fc.split_seeds(k)]
    clusters = [c[1] for c in cases]

    def vec(name, what):
        f = right if what == "counts" else (lambda c, k: touching(c))
        return [f(calls.get(by_set[name][c]["picture"]), c[0]) for c in cases]

    sets = {}
    for name in sorted(by_set):
        if name.startswith("control_") or name == "anchor_repair":
            continue
        es = [by_set[name][c] for c in cases if c in by_set[name]]
        cs = [calls.get(e["picture"]) for e in es]
        sets[name] = {"cases": len(es), "counts_right": sum(right(c, e["count"]) for c, e in zip(cs, es)),
                      "touching": sum(touching(c) for c in cs), "blended_yes": sum(c is not None and c["blended_band"] == "yes" for c in cs),
                      "occlusion_no": sum(c is not None and c["occlusion_correct"] == "no" for c in cs),
                      "by_count": [sum(right(c, e["count"]) for c, e in zip(cs, es) if e["count"] == k) for k in ps.COUNTS],
                      "calls_missing": sum(c is None for c in cs)}
    af = merged_calls(P1AF)
    aq = merged_calls(P1AQ)
    anchors = [e for e in key if e["row"] == "anchor_repair"]
    anc = {"pictures": len(anchors),
           "same_counts_right_as_p1af": sum(right(calls.get(e["picture"]), e["count"]) == right(af.get(e["p1af_picture"]), e["count"]) for e in anchors),
           "same_counts_right_as_p1aq": sum(right(calls.get(e["picture"]), e["count"]) == right(aq.get(e["p1aq_picture"]), e["count"]) for e in anchors),
           "same_red_blue_as_p1af": sum(calls.get(e["picture"]) is not None and af.get(e["p1af_picture"]) is not None and
                                        (calls[e["picture"]]["red_count"], calls[e["picture"]]["blue_count"]) ==
                                        (af[e["p1af_picture"]]["red_count"], af[e["p1af_picture"]]["blue_count"]) for e in anchors),
           "right_now": sum(right(calls.get(e["picture"]), e["count"]) for e in anchors),
           "right_p1af": sum(right(af.get(e["p1af_picture"]), e["count"]) for e in anchors),
           "right_p1aq": sum(right(aq.get(e["p1aq_picture"]), e["count"]) for e in anchors)}
    both = [p for p in second if p in calls]
    agree = {"pictures": len(both),
             "same_red_blue": sum((calls[p]["red_count"], calls[p]["blue_count"]) == (second[p]["red_count"], second[p]["blue_count"]) for p in both),
             "same_touching": sum(touching(calls[p]) == touching(second[p]) for p in both),
             "same_blended": sum(calls[p]["blended_band"] == second[p]["blended_band"] for p in both)}
    common = {"pictures": len(key), "calls_missing": len(missing), "anchors": anc, "overlap_agreement": agree, "sets": sets}
    # EXP-F-02: seed mean against the row's own bands
    seeds = [sets[f"b442_s{i}"]["counts_right"] for i in range(3)]
    mean = float(np.mean(seeds))
    f02 = {"row": "EXP-F-02", **common, "seed_counts_right": seeds, "seed_mean": round(mean, 3), "seed_range": [min(seeds), max(seeds)],
           "band": "success (seed mean above 420)" if mean > 420 else ("failure (at or below 407)" if mean <= 407 else "inconclusive (408 to 420)"),
           "per_seed_against_joint_repair_try0": {
               f"b442_s{i}": {"counts": {**fc.mcnemar(vec(f"b442_s{i}", "counts"), vec("joint_best_of_1", "counts")),
                                         "sign_flip": fc.sign_flip(vec(f"b442_s{i}", "counts"), vec("joint_best_of_1", "counts"), clusters)},
                              "contact": fc.mcnemar(vec(f"b442_s{i}", "touching"), vec("joint_best_of_1", "touching"))} for i in range(3)},
           "seed0_recalled_against_p1af_442": {"now": seeds[0], "p1af": 442}}
    fc.write_json(folder / "blind-read.json", f02)
    # EXP-F-04: best version single try against the joint model's best of N, on blind contact
    compute = json.loads((F04 / "compute.json").read_text())
    f04 = {"row": "EXP-F-04", **common, "best_version": "b442_s0 (re-called on this sheet)", "against": {}}
    for n in NS:
        name = f"joint_best_of_{n}"
        a_t, b_t = vec("b442_s0", "touching"), vec(name, "touching")
        mc = fc.mcnemar(a_t, b_t)
        p = mc["p_a_better"]
        f04["against"][name] = {
            "network_calls_as_run": compute["best_of_n"][str(n)]["as_run"]["network_calls"],
            "network_calls_stop_at_first_match": compute["best_of_n"][str(n)]["stop_at_first_match"]["network_calls"],
            "joint_counts_right": sets[name]["counts_right"], "joint_touching": sets[name]["touching"],
            "contact": {**mc, "sign_flip": fc.sign_flip(a_t, b_t, clusters)},
            "counts": {**fc.mcnemar(vec("b442_s0", "counts"), vec(name, "counts")),
                       "sign_flip": fc.sign_flip(vec("b442_s0", "counts"), vec(name, "counts"), clusters)},
            "band_on_contact": ("failure (joint at or above on contact)" if mc["b_right"] >= mc["a_right"] else
                                "success (p below 0.05)" if p < 0.05 else "inconclusive (p 0.05 to 0.2)" if p <= 0.2 else
                                "best version above, p above 0.2 (no band in the row)"),
            "primary_hypothesis_below_442_and_562": {"counts_below_442": sets[name]["counts_right"] < 442,
                                                     "touching_below_562": sets[name]["touching"] < 562}}
    fc.write_json(F04 / "blind-read.json", f04)
    print(json.dumps({"f02": {k: f02[k] for k in ("seed_counts_right", "seed_mean", "band")}, "anchors": anc, "agreement": agree,
                      "f04": {n: {"calls": v["network_calls_as_run"], "contact": [v["contact"]["a_right"], v["contact"]["b_right"]],
                                  "p": v["contact"]["p_a_better"], "band": v["band_on_contact"]} for n, v in f04["against"].items()}}),
          flush=True)


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)
    for name in ("items", "build", "read"):
        p = sub.add_parser(name)
        p.add_argument("--run", default=RUN)
        p.add_argument("--root", default=str(ROOT))
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    {"items": cmd_items, "build": cmd_build, "read": cmd_read}[args.stage](args)


if __name__ == "__main__":
    main()
