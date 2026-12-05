#!/usr/bin/env python3
"""Paper 1, P1-di's quality reads (supervisor page, 2026-12-05 03:55 UTC, entry 'P1-di registered (owner's choice): autoguidance
for our experts under P1-cz'; bar there, against P1-cz read in the same run: KID at least 25 percent below P1-cz's with intervals
not overlapping, or QI6's classifier at least 0.10 below; ghost share not above 0.02; counts right and contact each not more than
10 below P1-cz's). The same reads as P1-cz's (p1cz_measure.py), with qi_measure.py's code unchanged: qi_measure.screen_reads
(learned counts right, pixel contact, QI2's ghosts with the edge-strip / floating split, QI8's isolated-object colour (median
saturation and value) and QI4's all-pixel colour against real, QI5's KID with cached DINOv2 features and its 2,000-sample bootstrap
95 percent interval) and qi_measure.classify_guarded (QI6's classifier with the one-class collapse guard, 3 repeats).

Choices, stated before any P1-di picture exists:
  sets      P1-cz's screen rows (paper1-p1cz-screen/rows, read again here so its KID, ghosts and classifier are measured in the same
            read as P1-di's), the chosen P1-di setting's rows and the other placement's rows at its own chosen w (labelled extra),
            all on the 384 tuning touching cases (split.json tuning, the first 128 per count); real = the 728 held-out joint renders
            weighted to equal thirds, as P1-cz. Given as --sets name=<folder under paper1/>,... in the launcher.
  counts    mostly purple, the failure types and the blob read (extra) come from paper1_improved_sampler.py read-learned,
            paper1_count_read.py read and paper1_improved_sampler.py table, run in the screen jobs (launch_p1di.sh), as P1-cz's were.

Outputs in /datasets/mmolefe/poe_repair_min/<--run>/: p1di-quality.json, p1di-classifier-guarded.json. Refuses to overwrite.

Usage (co3 python):
  python p1di_measure.py quality --run paper1-p1di-screen/quality --sets p1cz_screen=paper1-p1cz-screen/rows,p1di_a_w2=...
  python p1di_measure.py classifier --run paper1-p1di-screen/quality --sets ...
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


def parse_sets(text):
    sets = {}
    for item in text.split(","):
        name, folder = item.split("=", 1)
        if not (qm.ROOT / folder / "count-1").is_dir():
            raise SystemExit(f"{name}: no pictures at {qm.ROOT / folder}/count-1")
        sets[name] = folder.rstrip("/") + "/count-{k}"
    return sets


def quality(names):
    return qm.screen_reads(names, "p1di-quality")


def classifier(names):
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
    return qm.fc.write_json(qm.OUT / "p1di-classifier-guarded.json", out), out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["quality", "classifier"])
    ap.add_argument("--run", required=True)
    ap.add_argument("--sets", required=True)
    a = ap.parse_args(argv)
    sets = parse_sets(a.sets)
    qm.TUNING_SETS.update(sets)
    qm.OUT = qm.ROOT / a.run
    target = qm.OUT / {"quality": "p1di-quality.json", "classifier": "p1di-classifier-guarded.json"}[a.what]
    if target.exists():
        raise SystemExit(f"{target} exists; refusing to overwrite")
    qm.OUT.mkdir(parents=True, exist_ok=True)
    path, _ = {"quality": quality, "classifier": classifier}[a.what](list(sets))
    print("wrote", path, flush=True)


if __name__ == "__main__":
    main()
