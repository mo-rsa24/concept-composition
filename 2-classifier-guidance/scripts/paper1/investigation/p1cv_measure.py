#!/usr/bin/env python3
"""Paper 1, P1-cv's checks and compute (supervisor page, entry 'P1-cu PASSES'; P1-cv registered there: P1-ct inside the best
version on the 626, 4 P1-ct tries per case with the seeds P1-bt used, the learned-counter pick exactly as P1-bt, read blind against
P1-bt's picked pictures; bar there, carried in code by paper1_cv_blind.py).

How P1-cv's tries are drawn, stated before any P1-cv picture exists. paper1_best_sampler.py sample --tries 4 (P1-aj) runs try j of a
batch of base seeds as one full sampler run from the seeds s + 1,000,000 j, in the same batch of 128, and saves it as
tries/try-<j>/count-<k>/<s + 1,000,000 j>.png. P1-ct's driver (paper1_look_undo.py --mode b442-look-undo-both, unchanged since
commit c2a4ffff) is a single-try driver; P1-cv runs it once per try j = 1, 2, 3 with --seeds set to the base seeds of count k plus
1,000,000 j in the same order, so each try starts from P1-bt's starting noise for that try in P1-aj's batch composition and is
saved under P1-aj's file name. Try 0 is P1-cu's P1-ct single try (paper1-p1cu-626/rows-c<k>), reused because its seeds are P1-bt's
try-0 seeds ('try0' below checks it).

  try0      holds when, per asked count, the evaluation split's touching seeds, the seeds of P1-bt's picks.json, the file names of
            P1-aj's try 0 and the file names of P1-cu's rows-c<k> are the same list, P1-aj's try j holds exactly s + 1,000,000 j,
            P1-cu's removal-off identity equalled B442's 626 byte for byte (identity-c<k>-same/same-bytes.json) and P1-aj's try 0
            equalled B442's 626 (paper1-p1bt-learned-pick-626/try0-same-c<k>/same.json). Writes try0-check.json; exits 1 if not.
  identity  holds when, per asked count, for tries 1, 2 and 3, P1-ct's driver with every step-18 removal undone (mode
            b442-undo-all) on the first 128 cases (one sampler batch; count 1's first 128 of 134) is byte- and pixel-identical to
            P1-aj's saved try (identity-try<j>-c<k>-same/same-bytes.json, written by paper1_look_undo.py same-bytes in the draw job).
            Writes identity.json; exits 1 if not.
  picker    holds when paper1_improved_sampler.py pick-saved (the P1-bt rule: the first try whose learned (red, blue) count on the
            finished picture is (k, k), else try 0) over P1-aj's four tries reproduces P1-bt on all 626 cases: best-of-4's picture
            byte-identical to P1-bt's, its chosen try equal to P1-bt's picks.json try, and best-of-1 byte-identical to B442's 626.
            Writes picker-identity.json; exits 1 if not.
  compute   network evaluations per picture: per try from each draw's repairs.jsonl (try 0 from P1-cu), P1-cv as the sum of its 4
            tries per case (all four are finished, as P1-bt), against P1-bt's 266.1; P1-cv's pick histogram. Writes compute.json.

Outputs in /datasets/mmolefe/poe_repair_min/paper1/<--run>/. Refuses to overwrite.

  python p1cv_measure.py try0 --run paper1-p1cv-626/checks
  python p1cv_measure.py identity --run paper1-p1cv-626/checks
  python p1cv_measure.py picker --run paper1-p1cv-626/checks
  python p1cv_measure.py compute --run paper1-p1cv-626/checks
"""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path("/datasets/mmolefe/poe_repair_min/paper1")
RUN = ROOT / "paper1-p1cv-626"
SPLIT = ROOT / "paper1-first-lone-red" / "split.json"
AJ = ROOT / "paper1-p1aj-n4-626"
BT = ROOT / "paper1-p1bt-learned-pick-626"
CU = ROOT / "paper1-p1cu-626"
COUNTS = (1, 2, 3)
TRIES = 4
TRY_OFFSET = 1_000_000
IDENTITY_CASES = 128
MIN_IDENTITY_CASES = 64       # the registered floor: at least the first 64 cases of each count
BT_EVALS = 266.1              # P1-bt's network evaluations per picture (supervisor page, 'P1-bt PASSES')


def seeds(k):
    return sorted(json.loads(SPLIT.read_text())["evaluation"][f"count-{k}"]["touching"])


def names(folder):
    return sorted(int(p.stem) for p in Path(folder).glob("*.png"))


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


def cmd_try0(args):
    out, ok = {"rule": "per count: split touching seeds = P1-bt picks seeds = P1-aj try-0 names = P1-cu rows-c<k> names; P1-aj try j "
                       "= s + 1,000,000 j; P1-cu removal-off identity and P1-aj try 0 both byte-identical to B442's 626",
               "counts": {}}, True
    picks = json.loads((BT / "rows" / "picks.json").read_text())
    for k in COUNTS:
        ev = seeds(k)
        c = {"cases": len(ev),
             "p1bt_picks_seeds_equal": sorted(p["seed"] for p in picks if p["count"] == k) == ev,
             "p1aj_try0_names_equal": names(AJ / f"c{k}" / "tries" / "try-0" / f"count-{k}") == ev,
             "p1cu_rows_names_equal": names(CU / f"rows-c{k}" / f"count-{k}") == ev,
             "p1aj_try_j_is_seed_plus_offset": all(names(AJ / f"c{k}" / "tries" / f"try-{j}" / f"count-{k}")
                                                   == [s + TRY_OFFSET * j for s in ev] for j in range(TRIES))}
        cu_same = json.loads((CU / f"identity-c{k}-same" / "same-bytes.json").read_text())
        aj_same = json.loads((BT / f"try0-same-c{k}" / "same.json").read_text())["total"]
        c["p1cu_removal_off_equals_b442"] = bool(cu_same["identical"]) and cu_same["pictures"] == len(ev)
        c["p1aj_try0_equals_b442"] = aj_same["pictures"] == aj_same["identical"] == len(ev)
        out["counts"][str(k)] = c
        ok = ok and all(v for key, v in c.items() if key != "cases")
    write(args, "try0-check.json", out, ok)


def cmd_identity(args):
    out, ok = {"rule": f"per count, tries 1 to 3: mode b442-undo-all on the first {IDENTITY_CASES} cases byte- and pixel-identical to "
                       "P1-aj's saved try (try 0: P1-cu's identity on all 626)", "counts": {}}, True
    for k in COUNTS:
        c = {}
        for j in (1, 2, 3):
            r = json.loads((RUN / f"identity-try{j}-c{k}-same" / "same-bytes.json").read_text())
            expect = min(IDENTITY_CASES, len(seeds(k)))
            c[f"try-{j}"] = {key: r[key] for key in ("pictures", "bytes_identical", "pixels_identical", "missing", "identical")}
            ok = ok and r["identical"] and r["pictures"] == expect >= MIN_IDENTITY_CASES
        out["counts"][str(k)] = c
    write(args, "identity.json", out, ok)


def cmd_picker(args):
    out, ok = {"rule": "pick-saved over P1-aj's four tries: best-of-4 byte-identical to P1-bt's picture with P1-bt's try, best-of-1 "
                       "byte-identical to B442's 626", "counts": {}}, True
    bt_try = {(p["count"], p["seed"]): p["try"] for p in json.loads((BT / "rows" / "picks.json").read_text())}
    mine = {(p["count"], p["seed"]): p["try_by_n"] for p in json.loads((RUN / "pick-b442" / "picks.json").read_text())}
    for k in COUNTS:
        ev = seeds(k)
        pic4 = sum(digest(RUN / "pick-b442" / "best-of-4" / f"count-{k}" / f"{s:06d}.png")
                   == digest(BT / "rows" / f"count-{k}" / f"{s:06d}.png") for s in ev)
        try4 = sum(mine[(k, s)]["4"] == bt_try[(k, s)] for s in ev)
        pic1 = sum(digest(RUN / "pick-b442" / "best-of-1" / f"count-{k}" / f"{s:06d}.png")
                   == digest(BT / "b442-626" / f"count-{k}" / f"{s:06d}.png") for s in ev)
        out["counts"][str(k)] = {"cases": len(ev), "best_of_4_picture_equals_p1bt": pic4, "best_of_4_try_equals_p1bt": try4,
                                 "best_of_1_equals_b442": pic1}
        ok = ok and pic4 == try4 == pic1 == len(ev)
    write(args, "picker-identity.json", out, ok)


def cmd_compute(args):
    per_try = {}
    for j in range(TRIES):
        evals = []
        for k in COUNTS:
            src = CU / f"rows-c{k}" if j == 0 else RUN / f"try{j}-c{k}"
            evals += [r["evaluations"] for r in map(json.loads, (src / "repairs.jsonl").read_text().splitlines())]
        per_try[str(j)] = {"pictures": len(evals), "evaluations_per_picture": round(sum(evals) / len(evals), 3)}
    picks = json.loads((RUN / "pick-ct" / "picks.json").read_text())
    hist = {n: {str(j): sum(p["try_by_n"][n] == j for p in picks) for j in range(int(n))} for n in ("1", "2", "3", "4")}
    total = sum(v["evaluations_per_picture"] for v in per_try.values())
    out = {"per_try": per_try,
           "p1cv_evaluations_per_picture": round(total, 1),
           "best_of_n_evaluations_per_picture": {str(n): round(sum(per_try[str(j)]["evaluations_per_picture"] for j in range(n)), 1)
                                                 for n in range(1, TRIES + 1)},
           "p1bt_evaluations_per_picture": BT_EVALS, "ratio_to_p1bt": round(total / BT_EVALS, 3),
           "p1cv_pick_try_histogram_by_n": hist, "cases": len(picks)}
    write(args, "compute.json", out, True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)
    for stage in ("try0", "identity", "picker", "compute"):
        sub.add_parser(stage).add_argument("--run", required=True)
    args = ap.parse_args(argv)
    {"try0": cmd_try0, "identity": cmd_identity, "picker": cmd_picker, "compute": cmd_compute}[args.stage](args)


if __name__ == "__main__":
    main()
