#!/usr/bin/env python3
"""Paper 1, P1-dj's quality reads (supervisor page, 2026-12-05 06:44 UTC, entry 'P1-di FAILS its screen ... Revision 1, P1-dj,
registered: autoguidance on the late steps only'; bar unchanged from P1-di: KID at least 25 percent below P1-cz's with intervals
not overlapping, or QI6's classifier at least 0.10 below; ghost share not above 0.02; counts right and contact each not more than
10 below P1-cz's). P1-di's reads (p1di_measure.py) unchanged, the same qi_measure.screen_reads and qi_measure.classify_guarded,
written to p1dj-quality.json and p1dj-classifier-guarded.json in --run.

Sets (launch_p1dj.sh): P1-cz's screen rows (paper1-p1cz-screen/rows, read again in this run), P1-dj's rows, and P1-di's chosen rows
(paper1-p1di-screen/rows-a-w1.5, every step guided) as a reference read beside them, all on the 384 tuning touching cases.

Usage (co3 python):
  python p1dj_measure.py quality --run paper1-p1dj-screen/quality --sets p1cz_screen=paper1-p1cz-screen/rows,p1dj=...
  python p1dj_measure.py classifier --run paper1-p1dj-screen/quality --sets ...
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import p1di_measure as pdm  # noqa: E402

qm = pdm.qm
FILES = {"quality": "p1dj-quality.json", "classifier": "p1dj-classifier-guarded.json"}


def classifier(names):
    """p1di_measure.classifier line for line, written to FILES['classifier']."""
    qm.CASE_SET.update({"set": "tuning", "limit": 128})
    qm._cache.clear()
    out = {"rule": "classify_guarded: QI6's classifier, a fold predicting one class for every held-out picture retrained (at most 3 "
                   "attempts); the whole 5-fold read repeated 3 times with shifted seeds", "sets": {}}
    for name in names:
        reps = [qm.classify_guarded("real", name, r) for r in range(3)]
        out["sets"][name] = {"repeats": reps, "mean_balanced_accuracy": round(float(np.mean([r["balanced_accuracy"] for r in reps])), 4)}
        print(name, json.dumps(out["sets"][name]), flush=True)
    qm.CASE_SET.update({"set": "evaluation", "limit": None})
    qm._cache.clear()
    return qm.fc.write_json(qm.OUT / FILES["classifier"], out), out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=list(FILES))
    ap.add_argument("--run", required=True)
    ap.add_argument("--sets", required=True)
    a = ap.parse_args(argv)
    sets = pdm.parse_sets(a.sets)
    qm.TUNING_SETS.update(sets)
    qm.OUT = qm.ROOT / a.run
    target = qm.OUT / FILES[a.what]
    if target.exists():
        raise SystemExit(f"{target} exists; refusing to overwrite")
    qm.OUT.mkdir(parents=True, exist_ok=True)
    if a.what == "quality":
        path, _ = qm.screen_reads(list(sets), FILES["quality"][:-len(".json")])
    else:
        path, _ = classifier(list(sets))
    print("wrote", path, flush=True)


if __name__ == "__main__":
    main()
