#!/usr/bin/env python3
"""Paper 1, P1-dc's quality reads on the 626 evaluation touching cases (supervisor page, entry 'P1-cz PASSES its screen'; the
registered bar is blind and lives in paper1_dc_blind.py; these reads are reported beside it and decide nothing).

The reads are P1-cz's screen reads (p1cz_measure.py) with qi_measure.py's code unchanged, moved from the 384 tuning cases to the 626
evaluation cases: qi_measure.screen_reads's body is repeated below with the case set held at the evaluation set (split.json
evaluation, count-1/2/3 touching, 134, 236, 256), because screen_reads itself switches to the 384 tuning cases. Every measure is the
qi_measure function screen_reads calls: counts_contact (learned counts right, pixel contact, failure types), ghost_split (QI2's
ghosts with the edge-strip / floating split), colour_iso (QI8's isolated-object colour), hsv_pixels (QI4's all-pixel colour against
real), kid_pair (QI5's KID with cached DINOv2 features and its 2,000-sample bootstrap 95 percent interval), and
classify_guarded (QI6's classifier with the one-class collapse guard, 3 repeats).

Choices, stated before any P1-cz picture on the 626 exists:
  sets   P1-ct's single try on the 626 (paper1-p1cu-626/rows) and P1-cz's single try on the 626 (paper1-p1dc-626/rows), the same
         case seeds; real = the 728 held-out joint renders weighted to the evaluation's count mix (qi_measure.real_weights, as QI5).
  both   read in one run of the same code, so P1-ct's numbers here are measured in the same read as P1-cz's.

Outputs in /datasets/mmolefe/poe_repair_min/paper1/<--run>/: p1dc-quality.json, p1dc-classifier-guarded.json. Refuses to overwrite.

Usage (co3 python):
  python p1dc_measure.py quality --run paper1-p1dc-626/quality
  python p1dc_measure.py classifier --run paper1-p1dc-626/quality
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import qi_measure as qm  # noqa: E402

qm.TUNING_SETS.update({"p1ct_626": "paper1-p1cu-626/rows/count-{k}",
                       "p1cz_626": "paper1-p1dc-626/rows/count-{k}"})
NAMES = ["p1ct_626", "p1cz_626"]
EVALUATION = {"set": "evaluation", "limit": None}


def evaluation_cases():
    qm.CASE_SET.update(EVALUATION)
    qm._cache.clear()
    cs = qm.cases()
    if len(cs) != 626 or [sum(k == n for k, _ in cs) for n in (1, 2, 3)] != [134, 236, 256]:
        raise SystemExit(f"expected the 626 evaluation cases (134, 236, 256); got {len(cs)}")


def quality():
    """qi_measure.screen_reads's body, on the 626."""
    evaluation_cases()
    real_iso = qm.colour_iso("real")
    real_all = {c: qm.hsv_pixels("real")[c] for c in ("red", "blue")}
    out = {"cases": "626 evaluation touching cases (split.json evaluation, count-1/2/3 touching: 134, 236, 256); real = the 728 "
                    "held-out joint renders weighted to the evaluation count mix", "sets": {}}
    for name in NAMES:
        v = {"counts_contact": qm.counts_contact(name), "ghosts": qm.ghost_split(name)}
        iso, allp = qm.colour_iso(name), qm.hsv_pixels(name)
        for colour in ("red", "blue"):
            h, w, n = iso[colour]
            rh, rw, _ = real_iso[colour]
            ah, aw = allp[colour]
            arh, arw = real_all[colour]
            v[colour] = {"isolated_objects": n,
                         "median_saturation_isolated": round(float(np.median(h[:, 1])), 4) if n else None,
                         "median_value_isolated": round(float(np.median(h[:, 2])), 4) if n else None,
                         "w1_isolated": {ch: round(float(stats.wasserstein_distance(h[:, j], rh[:, j], w, rw)), 5)
                                         for j, ch in enumerate(("hue", "saturation", "value"))} if n else None,
                         "w1_all_pixels": {ch: round(float(stats.wasserstein_distance(ah[:, j], arh[:, j], aw, arw)), 5)
                                           for j, ch in enumerate(("hue", "saturation", "value"))}}
        v["kid_vs_real"] = qm.kid_pair(name, "real")
        v["classifier_vs_real"] = qm.classify("real", name)
        out["sets"][name] = v
        print(name, json.dumps(v), flush=True)
    out["real"] = {c: {"median_saturation_isolated": round(float(np.median(real_iso[c][0][:, 1])), 4),
                       "median_value_isolated": round(float(np.median(real_iso[c][0][:, 2])), 4)} for c in ("red", "blue")}
    return qm.fc.write_json(qm.OUT / "p1dc-quality.json", out), out


def classifier():
    evaluation_cases()
    out = {"cases": "626 evaluation touching cases; per count min(real, generated) pictures of each class (76, 236, 256)",
           "rule": "classify_guarded: QI6's classifier, a fold predicting one class for every held-out picture retrained (at most 3 "
                   "attempts); the whole 5-fold read repeated 3 times with shifted seeds", "sets": {}}
    for name in NAMES:
        reps = [qm.classify_guarded("real", name, r) for r in range(3)]
        out["sets"][name] = {"repeats": reps, "mean_balanced_accuracy": round(float(np.mean([r["balanced_accuracy"] for r in reps])), 4)}
        print(name, json.dumps(out["sets"][name]), flush=True)
    return qm.fc.write_json(qm.OUT / "p1dc-classifier-guarded.json", out), out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["quality", "classifier"])
    ap.add_argument("--run", required=True)
    a = ap.parse_args(argv)
    qm.OUT = qm.ROOT / a.run
    target = qm.OUT / {"quality": "p1dc-quality.json", "classifier": "p1dc-classifier-guarded.json"}[a.what]
    if target.exists():
        raise SystemExit(f"{target} exists; refusing to overwrite")
    qm.OUT.mkdir(parents=True, exist_ok=True)
    path, _ = {"quality": quality, "classifier": classifier}[a.what]()
    print("wrote", path, flush=True)


if __name__ == "__main__":
    main()
