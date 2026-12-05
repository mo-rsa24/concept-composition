#!/usr/bin/env python3
"""Paper 1, P1-dm's quality reads on the 626 evaluation touching cases (supervisor page, 2026-12-05 07:40 UTC, entry 'P1-dk PASSES its
screen ... P1-dm registered (blind round, bar fixed now)'). The bar's KID condition (KID on the 626 at least 25 percent below P1-cz's,
intervals apart) is judged by paper1_dm_blind.py read from the p1dm-quality.json this file writes; nothing here decides anything.

The reads are p1dc_measure.py's (qi_measure.screen_reads's body held at the 626 evaluation cases, qi_measure's code unchanged), with
the sets changed: counts_contact (learned counts right, pixel contact, failure types), ghost_split (QI2's ghosts with the edge-strip /
floating split), colour_iso (QI8's isolated-object colour), hsv_pixels (QI4's all-pixel colour against real), kid_pair (QI5's KID x1000
with DINOv2 features and its 2,000-sample bootstrap 95 percent interval), classify (QI6), and classify_guarded (3 repeats).

Sets, fixed before any P1-dk picture on the 626 exists:
  p1cz_626   P1-cz's single try on the 626 (paper1-p1dc-626/rows; KID x1000 695 [652, 736] in P1-dc's read)
  p1dk_626   P1-dk's single try on the 626 (paper1-p1dm-626/rows, launch_p1dm.sh), the same case seeds
  real       the 728 held-out joint renders weighted to the evaluation's count mix (qi_measure.real_weights, as QI5)
  Both sets are read in one process of one job, so P1-cz's numbers here are measured in the same read as P1-dk's.

Outputs in /datasets/mmolefe/poe_repair_min/paper1/<--run>/: p1dm-quality.json (with kid_comparison: P1-dk's KID against P1-cz's as a
percent change and whether the two 95 percent intervals overlap, numbers only), p1dm-classifier-guarded.json. Refuses to overwrite.

Usage (co3 python):
  python p1dm_measure.py quality --run paper1-p1dm-626/quality
  python p1dm_measure.py classifier --run paper1-p1dm-626/quality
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

qm.TUNING_SETS.update({"p1cz_626": "paper1-p1dc-626/rows/count-{k}",
                       "p1dk_626": "paper1-p1dm-626/rows/count-{k}"})
NAMES = ["p1cz_626", "p1dk_626"]
EVALUATION = {"set": "evaluation", "limit": None}
FILES = {"quality": "p1dm-quality.json", "classifier": "p1dm-classifier-guarded.json"}


def evaluation_cases():
    qm.CASE_SET.update(EVALUATION)
    qm._cache.clear()
    cs = qm.cases()
    if len(cs) != 626 or [sum(k == n for k, _ in cs) for n in (1, 2, 3)] != [134, 236, 256]:
        raise SystemExit(f"expected the 626 evaluation cases (134, 236, 256); got {len(cs)}")


def quality():
    """p1dc_measure.quality's body (qi_measure.screen_reads on the 626), on P1-cz's and P1-dk's 626."""
    evaluation_cases()
    real_iso = qm.colour_iso("real")
    real_all = {c: qm.hsv_pixels("real")[c] for c in ("red", "blue")}
    out = {"cases": "626 evaluation touching cases (split.json evaluation, count-1/2/3 touching: 134, 236, 256); real = the 728 "
                    "held-out joint renders weighted to the evaluation count mix",
           "sources": {n: str(qm.ROOT / qm.TUNING_SETS[n]) for n in NAMES}, "sets": {}}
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
    cz, dk = out["sets"]["p1cz_626"]["kid_vs_real"], out["sets"]["p1dk_626"]["kid_vs_real"]
    out["kid_comparison"] = {"p1cz_626_kid_x1000": cz["kid_x1000"], "p1cz_626_ci95_x1000": cz["ci95_x1000"],
                             "p1dk_626_kid_x1000": dk["kid_x1000"], "p1dk_626_ci95_x1000": dk["ci95_x1000"],
                             "percent_change_p1dk_against_p1cz": round(100 * (dk["kid_x1000"] / cz["kid_x1000"] - 1), 2),
                             "intervals_overlap": not (dk["ci95_x1000"][1] < cz["ci95_x1000"][0]
                                                       or cz["ci95_x1000"][1] < dk["ci95_x1000"][0])}
    print("kid_comparison", json.dumps(out["kid_comparison"]), flush=True)
    return qm.fc.write_json(qm.OUT / FILES["quality"], out), out


def classifier():
    evaluation_cases()
    out = {"cases": "626 evaluation touching cases; per count min(real, generated) pictures of each class (76, 236, 256)",
           "rule": "classify_guarded: QI6's classifier, a fold predicting one class for every held-out picture retrained (at most 3 "
                   "attempts); the whole 5-fold read repeated 3 times with shifted seeds", "sets": {}}
    for name in NAMES:
        reps = [qm.classify_guarded("real", name, r) for r in range(3)]
        out["sets"][name] = {"repeats": reps, "mean_balanced_accuracy": round(float(np.mean([r["balanced_accuracy"] for r in reps])), 4)}
        print(name, json.dumps(out["sets"][name]), flush=True)
    return qm.fc.write_json(qm.OUT / FILES["classifier"], out), out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["quality", "classifier"])
    ap.add_argument("--run", required=True)
    a = ap.parse_args(argv)
    qm.OUT = qm.ROOT / a.run
    target = qm.OUT / FILES[a.what]
    if target.exists():
        raise SystemExit(f"{target} exists; refusing to overwrite")
    qm.OUT.mkdir(parents=True, exist_ok=True)
    path, _ = {"quality": quality, "classifier": classifier}[a.what]()
    print("wrote", path, flush=True)


if __name__ == "__main__":
    main()
