#!/usr/bin/env python3
"""Paper 1, P1-cw's picker check and compute (supervisor page, entry 'P1-cv PASSES'; P1-cw registered there: P1-ct best of 3 against
P1-bt best of 4, blind on the 626; the pick is the learned-counter rule exactly as P1-bt, over P1-ct's tries 0 to 2 only; bar there,
carried in code by paper1_cw_blind.py). Nothing new is sampled: the tries are P1-cv's (paper1-p1cv-626/tries/try-<j>, links to
P1-cu's try 0 and P1-cv's draws of tries 1 to 3).

The pick is paper1_improved_sampler.py pick-saved, the code that reproduced P1-bt on 626 of 626 in P1-cv
(paper1-p1cv-626/checks/picker-identity.json), run twice by launch_p1cw.sh over P1-cv's tries:
  pick-ct-3   --max-tries 3: reads tries 0, 1, 2 only; its best-of-3 is P1-cw's picked picture (rows/count-<k> link to it)
  pick-ct-4   --max-tries 4: tries 0 to 3, only for the check below

  picker    holds when, on all 626 cases, (a) pick-ct-4's chosen try for N = 4 equals P1-cv's (paper1-p1cv-626/pick-ct/picks.json)
            and its best-of-4 picture is byte-identical to P1-cv's picked picture (paper1-p1cv-626/rows), and (b) pick-ct-3's
            best-of-3 chosen try equals pick-ct-4's chosen try for N = 3 and the two best-of-3 pictures are byte-identical.
            Also reported, not required: P1-cv's own best-of-3 (pick-ct/best-of-3) against pick-ct-3's. Writes
            picker-identity.json; exits 1 if (a) or (b) fails.
  compute   network evaluations per picture of P1-cw (the sum of tries 0 to 2, every try finished as in P1-bt) from P1-cv's
            compute.json per-try figures, against P1-bt's 266.1 and P1-cv's; P1-cw's pick histogram. Writes compute.json.

Outputs in /datasets/mmolefe/poe_repair_min/paper1/<--run>/. Refuses to overwrite.

  python p1cw_measure.py picker --run paper1-p1cw-626/checks
  python p1cw_measure.py compute --run paper1-p1cw-626/checks
"""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path("/datasets/mmolefe/poe_repair_min/paper1")
RUN = ROOT / "paper1-p1cw-626"
CV = ROOT / "paper1-p1cv-626"
SPLIT = ROOT / "paper1-first-lone-red" / "split.json"
COUNTS = (1, 2, 3)
BT_EVALS = 266.1              # P1-bt's network evaluations per picture (supervisor page, 'P1-bt PASSES')


def seeds(k):
    return sorted(json.loads(SPLIT.read_text())["evaluation"][f"count-{k}"]["touching"])


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).digest()


def write(args, name, out, ok):
    folder = ROOT / args.run
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    if path.exists():
        raise SystemExit(f"{path} exists; refusing to overwrite")
    out["holds"] = ok
    path.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1)[:4000], flush=True)
    if not ok:
        raise SystemExit(f"{name}: check failed")


def by_case(path):
    return {(p["count"], p["seed"]): p for p in json.loads(Path(path).read_text())}


def cmd_picker(args):
    cv, four, three = by_case(CV / "pick-ct" / "picks.json"), by_case(RUN / "pick-ct-4" / "picks.json"), by_case(RUN / "pick-ct-3" / "picks.json")
    out, ok = {"rule": "pick-saved over P1-cv's tries 0 to 3 reproduces P1-cv's chosen try and picture on every case; pick-saved over "
                       "tries 0 to 2 picks the same try and picture as the 0-to-3 run's best of 3", "counts": {}}, True
    for k in COUNTS:
        ev = seeds(k)
        c = {"cases": len(ev),
             "best_of_4_try_equals_p1cv": sum(four[(k, s)]["try_by_n"]["4"] == cv[(k, s)]["try_by_n"]["4"] for s in ev),
             "best_of_4_picture_equals_p1cv": sum(digest(RUN / "pick-ct-4" / "best-of-4" / f"count-{k}" / f"{s:06d}.png")
                                                  == digest(CV / "rows" / f"count-{k}" / f"{s:06d}.png") for s in ev),
             "every_n_try_equals_p1cv": sum(four[(k, s)]["try_by_n"] == cv[(k, s)]["try_by_n"] for s in ev),
             "learned_reads_equal_p1cv": sum(four[(k, s)]["learned"] == cv[(k, s)]["learned"] for s in ev),
             "three_try_pick_equals_four_try_run_best_of_3": sum(three[(k, s)]["try_by_n"]["3"] == four[(k, s)]["try_by_n"]["3"]
                                                                 for s in ev),
             "three_try_picture_equals_four_try_run_best_of_3": sum(
                 digest(RUN / "pick-ct-3" / "best-of-3" / f"count-{k}" / f"{s:06d}.png")
                 == digest(RUN / "pick-ct-4" / "best-of-3" / f"count-{k}" / f"{s:06d}.png") for s in ev),
             "three_try_picture_equals_p1cv_best_of_3": sum(
                 digest(RUN / "pick-ct-3" / "best-of-3" / f"count-{k}" / f"{s:06d}.png")
                 == digest(CV / "pick-ct" / "best-of-3" / f"count-{k}" / f"{s:06d}.png") for s in ev)}
        out["counts"][str(k)] = c
        ok = ok and all(c[f] == len(ev) for f in ("best_of_4_try_equals_p1cv", "best_of_4_picture_equals_p1cv",
                                                  "three_try_pick_equals_four_try_run_best_of_3",
                                                  "three_try_picture_equals_four_try_run_best_of_3"))
    out["total"] = {f: sum(c[f] for c in out["counts"].values()) for f in out["counts"]["1"]}
    write(args, "picker-identity.json", out, ok)


def cmd_compute(args):
    cvc = json.loads((CV / "checks" / "compute.json").read_text())
    per_try = {j: cvc["per_try"][j] for j in ("0", "1", "2")}
    total = sum(v["evaluations_per_picture"] for v in per_try.values())
    picks = json.loads((RUN / "pick-ct-3" / "picks.json").read_text())
    out = {"source": str(CV / "checks" / "compute.json"), "per_try": per_try,
           "p1cw_evaluations_per_picture": round(total, 1), "p1bt_evaluations_per_picture": BT_EVALS,
           "ratio_to_p1bt": round(total / BT_EVALS, 3), "p1cv_evaluations_per_picture": cvc["p1cv_evaluations_per_picture"],
           "ratio_to_p1cv": round(total / cvc["p1cv_evaluations_per_picture"], 3),
           "p1cw_pick_try_histogram": {str(j): sum(p["try_by_n"]["3"] == j for p in picks) for j in range(3)}, "cases": len(picks)}
    write(args, "compute.json", out, True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)
    for stage in ("picker", "compute"):
        sub.add_parser(stage).add_argument("--run", required=True)
    args = ap.parse_args(argv)
    {"picker": cmd_picker, "compute": cmd_compute}[args.stage](args)


if __name__ == "__main__":
    main()
