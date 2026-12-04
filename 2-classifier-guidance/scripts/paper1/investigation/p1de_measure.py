#!/usr/bin/env python3
"""Paper 1, P1-de's quality reads (supervisor page, 2026-12-04 15:56 UTC, entry 'the owner chose P1-cz as the paper's method; P1-de
registered to recover its contact, before any build'; bar there, against P1-cz read in the same run: contact at least 352, counts
right at least 318, KID not above P1-cz's by more than 10 percent with P1-cz's interval, ghost share not above 0.02). The same reads
as P1-cz's screen (p1cz_measure.py), with qi_measure.py's code unchanged: qi_measure.screen_reads (learned counts right, pixel
contact, failure types, QI2's ghosts with the edge-strip / floating split, QI8's isolated-object colour and QI4's all-pixel colour
against real, QI5's KID with cached DINOv2 features and its 2,000-sample bootstrap 95 percent interval, QI6's unguarded classifier)
and qi_measure.classify_guarded (QI6's classifier with the one-class collapse guard, 3 repeats).

Choices, stated before any P1-de picture exists:
  sets      B442's screen rows (reference), P1-ct's screen rows (paper1-p1ct-screen/rows), P1-cz's screen rows
            (paper1-p1cz-screen/rows) and P1-de's rows (paper1-p1de-screen/rows), all on the 384 tuning touching cases (split.json
            tuning, the first 128 per count); real = the 728 held-out joint renders weighted to equal thirds, as P1-ck, P1-cm, P1-cz.
  rerun     all four sets are read here in one run of the same code, so P1-cz's KID and ghosts are measured in the same read as
            P1-de's, as the bar asks. P1-cz's own files are kept and not touched. The guarded classifier is not deterministic on the
            GPU, so P1-cz's and P1-ct's values here may differ slightly from P1-cz's file.
  counts    mostly purple and the failure-types table come from paper1_improved_sampler.py read-learned, paper1_count_read.py read
            and paper1_improved_sampler.py table, run in the sampling job (launch_p1de.sh), as P1-cz's were.
  band      the mean band area per step 16 to 31 is written by the sampler (paper1-p1de-screen/rows/mask_area.json); this file
            copies its per-step means into p1de-quality.json under 'band_area' for the read.

Outputs in /datasets/mmolefe/poe_repair_min/<--run>/: p1de-quality.json, p1de-classifier-guarded.json. Refuses to overwrite.

Usage (co3 python):
  python p1de_measure.py quality --run paper1-p1de-screen/quality
  python p1de_measure.py classifier --run paper1-p1de-screen/quality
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

qm.TUNING_SETS.update({"p1ct_screen": "paper1-p1ct-screen/rows/count-{k}",
                       "p1cz_screen": "paper1-p1cz-screen/rows/count-{k}",
                       "p1de_screen": "paper1-p1de-screen/rows/count-{k}"})
NAMES = ["b442_screen", "p1ct_screen", "p1cz_screen", "p1de_screen"]
BAND_AREA = "paper1-p1de-screen/rows/mask_area.json"


def quality():
    path, out = qm.screen_reads(NAMES, "p1de-quality")
    area = json.loads((qm.ROOT / BAND_AREA).read_text())
    out["band_area"] = {"source": BAND_AREA, "rule": area["rule"],
                        "mean_area_first_by_step": {s: r["mean_area_first"] for s, r in area["steps"].items()},
                        "mean_area_all_by_step": {s: r["mean_area_all"] for s, r in area["steps"].items()}}
    Path(path).write_text(json.dumps(out, indent=1) + "\n")
    return path, out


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
    return qm.fc.write_json(qm.OUT / "p1de-classifier-guarded.json", out), out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["quality", "classifier"])
    ap.add_argument("--run", required=True)
    a = ap.parse_args(argv)
    qm.OUT = qm.ROOT / a.run
    target = qm.OUT / {"quality": "p1de-quality.json", "classifier": "p1de-classifier-guarded.json"}[a.what]
    if target.exists():
        raise SystemExit(f"{target} exists; refusing to overwrite")
    qm.OUT.mkdir(parents=True, exist_ok=True)
    path, _ = {"quality": quality, "classifier": classifier}[a.what]()
    print("wrote", path, flush=True)


if __name__ == "__main__":
    main()
