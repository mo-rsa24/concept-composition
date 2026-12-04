#!/usr/bin/env python3
"""Paper 1, P1-cm's quality reads (supervisor page, entry 'P1-ck (QI9), twice early and once late'; bar there: P1-ck's bar against
B442). The same reads as P1-ck, with P1-ck's code: qi_measure.screen_reads (learned counts right, pixel contact, failure types,
QI2's ghosts with the edge-strip / floating split, QI8's isolated-object colour and QI4's all-pixel colour against real, QI5's KID
with its 2,000-sample bootstrap interval) and qi_measure.classify_guarded (QI6's classifier with the one-class collapse guard, 3
repeats). Nothing in qi_measure.py is changed: this file adds P1-cm's two arms to its tuning sets and points its output folder at
P1-cm's screen.

Choices, stated before any P1-cm picture exists:
  sets      B442's screen rows, P1-ck's arms 0-15 and 0-21, P1-cm's band arm and halved arm (paper1-p1cm-screen/rows-band,
            rows-halved), all on the 384 tuning touching cases (split.json tuning, the first 128 per count), real = the 728
            held-out joint renders weighted to equal thirds, as P1-ck.
  rerun     B442 and P1-ck's arms are read again here beside P1-cm's arms, so all five sets come from one run of the same code;
            P1-ck's own files (paper1-qi-measure/p1ck-quality.json, p1ck-classifier-guarded.json) are kept and not touched.
            The guarded classifier is not deterministic on the GPU, so its B442 and P1-ck values here may differ slightly from
            P1-ck's file; the bar is read against the values in this run.
  counts    learned counts, blob counts (labelled extra), contact, mostly purple and the failure types table come from
            paper1_improved_sampler.py read-learned, paper1_count_read.py read and paper1_improved_sampler.py table, run in the
            sampling job (launch_p1cm.sh), as P1-ck's were.

Outputs in /datasets/mmolefe/poe_repair_min/<--run>/: p1cm-quality.json, p1cm-classifier-guarded.json. Refuses to overwrite.

Usage (co3 python):
  python p1cm_measure.py quality --run paper1-p1cm-screen/quality
  python p1cm_measure.py classifier --run paper1-p1cm-screen/quality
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

qm.TUNING_SETS.update({"p1cm_band": "paper1-p1cm-screen/rows-band/count-{k}",
                       "p1cm_halved": "paper1-p1cm-screen/rows-halved/count-{k}"})
NAMES = ["b442_screen", "p1ck_0_15", "p1ck_0_21", "p1cm_band", "p1cm_halved"]


def quality():
    return qm.screen_reads(NAMES, "p1cm-quality")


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
    return qm.fc.write_json(qm.OUT / "p1cm-classifier-guarded.json", out), out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["quality", "classifier"])
    ap.add_argument("--run", required=True)
    a = ap.parse_args(argv)
    qm.OUT = qm.ROOT / a.run
    target = qm.OUT / {"quality": "p1cm-quality.json", "classifier": "p1cm-classifier-guarded.json"}[a.what]
    if target.exists():
        raise SystemExit(f"{target} exists; refusing to overwrite")
    qm.OUT.mkdir(parents=True, exist_ok=True)
    path, _ = {"quality": quality, "classifier": classifier}[a.what]()
    print("wrote", path, flush=True)


if __name__ == "__main__":
    main()
