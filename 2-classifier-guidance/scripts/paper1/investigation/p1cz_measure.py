#!/usr/bin/env python3
"""Paper 1, P1-cz's quality reads (QI15; supervisor page, 2026-12-04 14:05 UTC, entry 'the owner asked whether we can beat P1-ct';
bar there, against P1-ct's screen: KID at least 25 percent lower with intervals apart, ghost share at least 0.02 lower, counts right
not below 298, contact not below 343). The same reads as P1-cm (p1cm_measure.py), with qi_measure.py's code unchanged:
qi_measure.screen_reads (learned counts right, pixel contact, failure types, QI2's ghosts with the edge-strip / floating split,
QI8's isolated-object colour and QI4's all-pixel colour against real, QI5's KID with cached DINOv2 features and its 2,000-sample
bootstrap 95 percent interval) and qi_measure.classify_guarded (QI6's classifier with the one-class collapse guard, 3 repeats).

Choices, stated before any P1-cz picture exists:
  sets      B442's screen rows, P1-cm's halved arm (paper1-p1cm-screen/rows-halved, for reference), P1-ct's screen rows
            (paper1-p1ct-screen/rows) and P1-cz's rows (paper1-p1cz-screen/rows), all on the 384 tuning touching cases (split.json
            tuning, the first 128 per count); real = the 728 held-out joint renders weighted to equal thirds, as P1-ck and P1-cm.
  rerun     all four sets are read here in one run of the same code, so P1-ct's KID and ghosts are measured in the same read as
            P1-cz's, as the bar asks. P1-cm's own files are kept and not touched. The guarded classifier is not deterministic on the
            GPU, so B442's and P1-cm's values here may differ slightly from P1-cm's file.
  counts    mostly purple and the failure-types table come from paper1_improved_sampler.py read-learned, paper1_count_read.py read
            and paper1_improved_sampler.py table, run in the sampling job (launch_p1cz.sh), as P1-ct's were.

Outputs in /datasets/mmolefe/poe_repair_min/<--run>/: p1cz-quality.json, p1cz-classifier-guarded.json. Refuses to overwrite.

Usage (co3 python):
  python p1cz_measure.py quality --run paper1-p1cz-screen/quality
  python p1cz_measure.py classifier --run paper1-p1cz-screen/quality
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import qi_measure as qm  # noqa: E402

qm.TUNING_SETS.update({"p1cm_halved": "paper1-p1cm-screen/rows-halved/count-{k}",
                       "p1ct_screen": "paper1-p1ct-screen/rows/count-{k}",
                       "p1cz_screen": "paper1-p1cz-screen/rows/count-{k}"})
NAMES = ["b442_screen", "p1cm_halved", "p1ct_screen", "p1cz_screen"]


def quality():
    return qm.screen_reads(NAMES, "p1cz-quality")


def classifier():
    qm.CASE_SET.update({"set": "tuning", "limit": 128})
    qm._cache.clear()
    out = {"rule": "classify_guarded: QI6's classifier, a fold predicting one class for every held-out picture retrained (at most 3 "
                   "attempts); the whole 5-fold read repeated 3 times with shifted seeds", "sets": {}}
    for name in NAMES:
        reps = [qm.classify_guarded("real", name, r) for r in range(3)]
        out["sets"][name] = {"repeats": reps, "mean_balanced_accuracy": round(float(np.mean([r["balanced_accuracy"] for r in reps])), 4)}
        print(name, json.dumps(out["sets"][name]), flush=True)
    qm.CASE_SET.update({"set": "evaluation", "limit": None})
    qm._cache.clear()
    return qm.fc.write_json(qm.OUT / "p1cz-classifier-guarded.json", out), out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["quality", "classifier"])
    ap.add_argument("--run", required=True)
    a = ap.parse_args(argv)
    qm.OUT = qm.ROOT / a.run
    target = qm.OUT / {"quality": "p1cz-quality.json", "classifier": "p1cz-classifier-guarded.json"}[a.what]
    if target.exists():
        raise SystemExit(f"{target} exists; refusing to overwrite")
    qm.OUT.mkdir(parents=True, exist_ok=True)
    path, _ = {"quality": quality, "classifier": classifier}[a.what]()
    print("wrote", path, flush=True)


if __name__ == "__main__":
    main()
