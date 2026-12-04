#!/usr/bin/env python3
"""Paper 1, P1-cq's identity check and quality reads (supervisor page, entry 'P1-cm (QI10): BOTH arms PASS'; bar there: counts right
(learned) at least 606, contact (pixel) at least 566, KID at least 25 percent below B442 single try on the 626 with intervals apart,
ghost share at least 0.02 lower). Nothing in qi_measure.py is changed: this file adds P1-cq's sets and reads them on the 626
evaluation touching cases with qi_measure's own functions.

Choices, stated before any P1-cq picture exists:
  sets      on the 626 evaluation touching cases (split.json evaluation, count-1/2/3 touching: 134, 236, 256), in case order:
              ours_s0        B442 single try (qi_measure's set: paper1-p1af-centre-repair-c<k>/rows)
              ours_b4_s0     P1-bt, B442 best of 4 with the learned pick on the finished picture (qi_measure's set)
              p1cq           P1-cq, the halved schedule best of 4 with the same pick (paper1-p1cq-626/rows)
              p1cq_try0      a labelled extra: P1-cq's try 0, the halved schedule's single try on the 626
                             (paper1-p1cq-626/c<k>/tries/try-0); P1-aj's try 0 equals B442's 626 pictures, so this is the halved
                             single try's like-for-like partner of ours_s0
  real      the 728 held-out joint renders, each weighted by (evaluation share of its count) / (real share of its count), so the real
            distribution has the 626 cases' count mix (134, 236, 256). This is QI5's rule on the 626; P1-cm's 'equal thirds' is the
            same rule on the 384 tuning cases, whose mix is equal thirds.
  reads     qi_measure's: counts_contact (learned counts right, pixel contact, failure types; the GPU counter here, the CPU read of
            paper1_improved_sampler.py read-learned is the one reported for counts); ghost_split (QI2's faint-patch share with the
            edge-strip / floating split); colour_iso (QI8's isolated-object colour: median saturation and value, Wasserstein-1 per
            channel to real); hsv_pixels (QI4's all-solid-pixel Wasserstein-1 to real); kid_pair (QI5's KID x1000, DINOv2 ViT-B/14
            with registers from the local cache, 2,000-sample bootstrap 95 percent interval); classify_guarded (QI6's classifier,
            group norm, real against the set, per count the smaller side's number: 76, 236, 256, so 568 per class; 5 folds; a
            fold that predicts one class for every held-out picture retrained, at most 3 attempts; the whole read repeated 3 times
            with shifted seeds; the mean of the 3 balanced accuracies is the number reported). The unguarded classifier is not run.
  identity  'identity' below: P1-cq's driver with mode 'ones' (paper1_late_band.py) drawn per asked count on the first 128 cases
            (one sampler batch of 128, the batch P1-aj drew those cases in), 4 tries each, picked on the CPU by paper1_improved_
            sampler.py pick-finished. Holds when, on all 384 cases, every one of the 4 tries is byte-identical to P1-aj's saved try,
            the picked try equals P1-bt's picks.json and the picked picture is byte-identical to P1-bt's picture.

Outputs in /datasets/mmolefe/poe_repair_min/<--run>/: identity.json; p1cq-quality.json; p1cq-classifier-guarded.json. Refuses to
overwrite.

Usage (co3 python):
  python p1cq_measure.py identity --run paper1-p1cq-626/identity
  python p1cq_measure.py quality --run paper1-p1cq-626/quality
  python p1cq_measure.py classifier --run paper1-p1cq-626/quality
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

RUN = "paper1-p1cq-626"
qm.SETS.update({
    "p1cq": (f"{RUN}/rows/count-{{k}}", (f"{RUN}/c{{k}}/repairs.jsonl", f"{RUN}/rows/picks.json")),
    "p1cq_try0": (f"{RUN}/c{{k}}/tries/try-0/count-{{k}}", None),
})
NAMES = ["ours_s0", "ours_b4_s0", "p1cq", "p1cq_try0"]
IDENTITY_CASES = 128          # per asked count: the first 128 evaluation touching cases, one sampler batch
TRIES = 4
TRY_OFFSET = 1_000_000
AJ = qm.ROOT / "paper1-p1aj-n4-626"
BT = qm.ROOT / "paper1-p1bt-learned-pick-626" / "rows"


def identity():
    out = {"rule": f"per asked count, the first {IDENTITY_CASES} evaluation touching cases: each of the {TRIES} tries of mode 'ones' "
                   "byte-identical to P1-aj's saved try; the CPU learned pick's try equal to P1-bt's picks.json; the picked picture "
                   "byte-identical to P1-bt's", "counts": {}}
    bt_try = {(p["count"], p["seed"]): p["try"] for p in json.loads((BT / "picks.json").read_text())}
    bad = []
    for k in (1, 2, 3):
        seeds = qm.fc.split_seeds(k)[:IDENTITY_CASES]
        src = qm.ROOT / RUN / f"identity-ones-c{k}"
        pick_dir = qm.ROOT / RUN / f"identity-pick-c{k}"
        mine = {(p["count"], p["seed"]): p["try"] for p in json.loads((pick_dir / "picks.json").read_text())}
        tries_same = pick_same = pic_same = 0
        for s in seeds:
            for j in range(TRIES):
                name = f"try-{j}/count-{k}/{s + TRY_OFFSET * j:06d}.png"
                a, b = src / "tries" / name, AJ / f"c{k}" / "tries" / name
                if a.read_bytes() == b.read_bytes():
                    tries_same += 1
                else:
                    bad.append(f"count {k} seed {s} try {j}: try differs from P1-aj")
            if mine.get((k, s)) == bt_try[(k, s)]:
                pick_same += 1
            else:
                bad.append(f"count {k} seed {s}: picked try {mine.get((k, s))}, P1-bt {bt_try[(k, s)]}")
            if (pick_dir / f"count-{k}" / f"{s:06d}.png").read_bytes() == (BT / f"count-{k}" / f"{s:06d}.png").read_bytes():
                pic_same += 1
            else:
                bad.append(f"count {k} seed {s}: picked picture differs from P1-bt's")
        out["counts"][str(k)] = {"cases": len(seeds), "tries_checked": len(seeds) * TRIES, "tries_byte_identical": tries_same,
                                 "picked_try_equal": pick_same, "picked_picture_byte_identical": pic_same}
    out["cases_checked"] = sum(v["cases"] for v in out["counts"].values())
    out["holds"] = not bad
    out["problems"] = bad[:50]
    out["problem_count"] = len(bad)
    return qm.fc.write_json(qm.OUT / "identity.json", out), out


def quality():
    qm.CASE_SET.update({"set": "evaluation", "limit": None})
    qm._cache.clear()
    real_iso = qm.colour_iso("real")
    real_all = {c: qm.hsv_pixels("real")[c] for c in ("red", "blue")}
    out = {"cases": "626 evaluation touching cases (split.json evaluation: 134, 236, 256); real = the 728 held-out joint renders "
                    "weighted to the evaluation count mix", "sets": {}}
    for name in NAMES:
        v = {"counts_contact_gpu_counter": qm.counts_contact(name), "ghosts": qm.ghost_split(name)}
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
        out["sets"][name] = v
        print(name, json.dumps(v), flush=True)
    out["real"] = {c: {"median_saturation_isolated": round(float(np.median(real_iso[c][0][:, 1])), 4),
                       "median_value_isolated": round(float(np.median(real_iso[c][0][:, 2])), 4)} for c in ("red", "blue")}
    return qm.fc.write_json(qm.OUT / "p1cq-quality.json", out), out


def classifier():
    qm.CASE_SET.update({"set": "evaluation", "limit": None})
    qm._cache.clear()
    out = {"rule": "classify_guarded: QI6's classifier, a fold predicting one class for every held-out picture retrained (at most 3 "
                   "attempts); the whole 5-fold read repeated 3 times with shifted seeds; 626 evaluation cases", "sets": {}}
    for name in NAMES:
        reps = [qm.classify_guarded("real", name, r) for r in range(3)]
        out["sets"][name] = {"repeats": reps, "mean_balanced_accuracy": round(float(np.mean([r["balanced_accuracy"] for r in reps])), 4)}
        print(name, json.dumps(out["sets"][name]), flush=True)
    return qm.fc.write_json(qm.OUT / "p1cq-classifier-guarded.json", out), out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["identity", "quality", "classifier"])
    ap.add_argument("--run", required=True)
    a = ap.parse_args(argv)
    qm.OUT = qm.ROOT / a.run
    target = qm.OUT / {"identity": "identity.json", "quality": "p1cq-quality.json", "classifier": "p1cq-classifier-guarded.json"}[a.what]
    if target.exists():
        raise SystemExit(f"{target} exists; refusing to overwrite")
    qm.OUT.mkdir(parents=True, exist_ok=True)
    path, res = {"identity": identity, "quality": quality, "classifier": classifier}[a.what]()
    print("wrote", path, flush=True)
    if a.what == "identity" and not res["holds"]:
        raise SystemExit(f"IDENTITY FAILED: {res['problem_count']} problems, first {res['problems'][:3]}")


if __name__ == "__main__":
    main()
