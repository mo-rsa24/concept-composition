#!/usr/bin/env python3
"""EXP-F-09: contact-transfer floor, paste and plain sum on the unseen count pairs (registered at commit 85829943, used verbatim).

Question: is regime A's 0.86 contact on unseen pairs above what pasting the lone pictures gives with no learning?
Primary hypothesis: normalised transfer (A - paste)/(C - paste) is at least 0.5 on count-right cases. Competing: what transfers is
"do not blend at the overlap", normalised transfer under 0.2. Independent variable: regime (A, B, C) against floors (paste, plain
sum). Dependent: contact, normalised, on all and on count-right cases. Controlled: the 1,833 unseen cases. Baseline: paste.
Positive control: regime C. Negative control: plain sum. Data: unequal seeds 40,000 to 40,255. Existing P1-aa models, one training
seed per regime (stated limitation). Evaluation: pixel rule, learned counter. Success: at least 0.5. Failure: under 0.2.
Inconclusive: 0.2 to 0.5. Statistics: bootstrap intervals over cases.

The 1,833 cases are regime A's unseen pairs exactly as P1-aa read them (paper1-p1aa-reuse-a/summary/summary.md): the six unequal
pairs at the seeds 40,000 to 40,255 whose lone red picture (told r) and lone blue picture (told b) touch (paper1_sample.apart, the
split rule), and the equal pairs (2, 2) and (3, 3) at the 626's touching evaluation seeds. Every picture already exists:
  regimes A, B, C   paper1-p1aa-reuse-<x>/mixed/methodA-twice/red<r>-blue<b>/ (unequal) and paper1-p1aa-reuse-<x>/rows/count-<k>/
  paste             paper1-mixed-counts/paste/red<r>-blue<b>/ (lower object on top) and paper1-first-row-paste-lower/count-<k>/
  plain sum         paper1-mixed-counts/plainsum/red<r>-blue<b>/ and paper1-first-row-plainsum/count-<k>/
No sampling is needed; the "minutes of sampling" the row allows were not used.

Contact: paper1_sample.contact (some red pixel within 1 pixel of some blue pixel). Count-right: the learned counter (P1-ai) reads
(r, b). "On count-right cases" is each picture set's contact rate over the cases where that set's own picture has its counts right;
the normalised value divides differences of those rates. Intervals: 10,000 case resamples, the same resample for every set.

  read   <run>/floor.json and floor.md
"""
import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import exp_f_common as fc  # noqa: E402
import paper1_sample as ps  # noqa: E402
import paper1_count_read as pcr  # noqa: E402

ROOT = ps.PAPER1_ROOT
UNEQUAL = ((1, 2), (1, 3), (2, 1), (2, 3), (3, 1), (3, 2))
EQUAL_UNSEEN_A = (2, 3)
SEEDS = list(range(40000, 40256))
MIXED = ROOT / "paper1-mixed-counts"
UNSEEN_B = {(1, 3), (2, 3), (3, 1), (3, 2), (3, 3)}


def sources(name):
    if name in ("A", "B", "C"):
        base = ROOT / f"paper1-p1aa-reuse-{name.lower()}"
        return base / "mixed" / "methodA-twice", base / "rows"
    if name == "paste":
        return MIXED / "paste", ROOT / "paper1-first-row-paste-lower"
    if name == "plainsum":
        return MIXED / "plainsum", ROOT / "paper1-first-row-plainsum"
    raise SystemExit(name)


def unseen_cases(empty):
    cases = []
    for r, b in UNEQUAL:
        red = ps.load_pictures(MIXED / "lone-red" / f"count-{r}", SEEDS)
        blue = ps.load_pictures(MIXED / "lone-blue" / f"count-{b}", SEEDS)
        touch = (~ps.apart(red, blue, empty)).tolist()
        cases += [(r, b, s) for s, t in zip(SEEDS, touch) if t]
    for k in EQUAL_UNSEEN_A:
        cases += [(k, k, s) for s in fc.split_seeds(k)]
    return cases


def read_set(name, cases, empty):
    mixed, rows_dir = sources(name)
    rows = []
    for (r, b) in sorted({(c[0], c[1]) for c in cases}):
        sub = [c for c in cases if (c[0], c[1]) == (r, b)]
        if r == b:
            rows += fc.read_folder(rows_dir, sub, empty, name=lambda kr, kb, s: f"count-{kr}/{s:06d}.png")
        else:
            rows += fc.read_folder(mixed, sub, empty, name=lambda kr, kb, s: f"red{kr}-blue{kb}/{s:06d}.png")
    order = {tuple(r["case"]): r for r in rows}
    return [order[tuple(c)] for c in cases]


def arrays(rows):
    return np.array([r["contact"] for r in rows], bool), np.array([r["right_learned"] for r in rows], bool)


def rates(arr, idx):
    c, right = arr[0][idx], arr[1][idx]
    all_rate = float(c.mean()) if len(c) else None
    return all_rate, (float(c[right].mean()) if right.any() else None), int(right.sum())


def normalised(x, floor, top):
    if x is None or floor is None or top is None or top == floor:
        return None
    return (x - floor) / (top - floor)


def cmd_read(args):
    folder = ps.run_dir(args)
    empty = ps.load_mean_empty(pcr.MEAN_EMPTY)
    cases = unseen_cases(empty)
    n = len(cases)
    reads = {m: read_set(m, cases, empty) for m in ("A", "B", "C", "paste", "plainsum")}
    arr = {m: arrays(rows) for m, rows in reads.items()}
    every = np.arange(n)
    out = {"cases": n, "per_pair_cases": {f"{r},{b}": sum((c[0], c[1]) == (r, b) for c in cases)
                                         for r, b in sorted({(c[0], c[1]) for c in cases})},
           "sets": {}, "normalised": {}, "rule": "contact: paper1_sample.contact; count-right: learned counter reads (r, b)"}
    for m, rows in reads.items():
        a, rt, nr = rates(arr[m], every)
        out["sets"][m] = {"contact": sum(r["contact"] for r in rows), "contact_rate_all": round(a, 4),
                          "count_right_cases_learned": nr, "count_right_cases_blob": sum(r["right_blob"] for r in rows),
                          "contact_rate_on_count_right": None if rt is None else round(rt, 4)}

    def stat(m, which, idx):
        vals = {x: rates(arr[x], idx) for x in (m, "paste", "C")}
        pos = 0 if which == "all" else 1
        return normalised(vals[m][pos], vals["paste"][pos], vals["C"][pos])

    for m in ("A", "B", "plainsum"):
        for which in ("all", "count_right"):
            point = stat(m, which, every)
            ci = fc.bootstrap(lambda idx, m=m, which=which: stat(m, which, idx), n)
            out["normalised"][f"{m}_{which}"] = {"point": None if point is None else round(point, 4),
                                                 "ci95": None if ci is None else [round(ci[0], 4), round(ci[1], 4)],
                                                 "resamples_defined": None if ci is None else ci[2]}
    idx_b = np.array([i for i, c in enumerate(cases) if (c[0], c[1]) in UNSEEN_B])
    for which in ("all", "count_right"):
        point = stat("B", which, idx_b)
        sub = idx_b

        def stat_b(i, which=which):
            return stat("B", which, sub[i])
        ci = fc.bootstrap(stat_b, len(sub))
        out["normalised"][f"B_on_its_unseen_{which}"] = {"cases": int(len(sub)), "point": None if point is None else round(point, 4),
                                                         "ci95": None if ci is None else [round(ci[0], 4), round(ci[1], 4)]}
    fc.write_json(folder / "floor.json", out)
    lines = [f"{n} unseen cases (regime A's). Contact rate on all cases and on each set's own count-right cases (learned counter).", "",
             "| set | contact rate, all | count-right cases | contact rate, count-right |", "|---|---:|---:|---:|"]
    for m, v in out["sets"].items():
        lines.append(f"| {m} | {v['contact_rate_all']} | {v['count_right_cases_learned']} | {v['contact_rate_on_count_right']} |")
    lines += ["", "| normalised (x - paste) / (C - paste) | point | 95% interval |", "|---|---:|---|"]
    for k, v in out["normalised"].items():
        lines.append(f"| {k} | {v['point']} | {v['ci95']} |")
    (folder / "floor.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)
    p = sub.add_parser("read")
    p.add_argument("--run", required=True)
    p.add_argument("--root", default=str(ROOT))
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    {"read": cmd_read}[args.stage](args)


if __name__ == "__main__":
    main()
