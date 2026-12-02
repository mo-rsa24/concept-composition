"""Step 4 of the X-ray detector check: the unchanged gap test, run on the fine-tuned detectors' test scores.

Reads <root>/chex/ and <root>/mimic/ (written by finetune.py). If either detector's overall test AUC is below
finetune.STRONG_ENOUGH_AUC, the gap is NOT computed and the result says the detector was not strong enough.
Otherwise it applies score_gap.py's matching, bootstrap, SUPPORT_GAP / NULL_POINT / NULL_CI and verdict() unchanged
(primary extractor chex, second extractor mimic, label Nodule, official test list).

Not run here: the patient-grouped cross-validation, because it would need five trainings per detector. The frozen-feature
cross-validation stays as reported; this check has the official test list only.

WHAT THIS CANNOT TELL APART (unchanged): a lower AUC with effusion can be the effusion hiding the nodule in the pixels or
the detector learning that these labels travel together. Only generated films with matched noise separate the two.
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import score_gap as sg  # noqa: E402
from finetune import STRONG_ENOUGH_AUC  # noqa: E402


def test_table(names, scores):
    meta = pd.read_csv(f"{sg.NIH}/Data_Entry_2017.csv", usecols=[0, 1, 3, 6])
    meta.columns = ["name", "labels", "patient", "view"]
    df = pd.DataFrame({"name": names, "score": scores}).merge(meta, on="name", how="left")
    assert df["labels"].notna().all()
    sets = df["labels"].str.split("|").map(set)
    df["nodule"] = sets.map(lambda s: "Nodule" in s)
    df["eff"] = sets.map(lambda s: "Effusion" in s)
    df["other"] = sets.map(lambda s: bool(s - sg.OTHER_IGNORED))
    df["ap"] = df["view"].eq("AP")
    df["stratum"] = df["ap"].astype(int) * 2 + df["other"].astype(int)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    a = ap.parse_args()
    rng = np.random.default_rng(sg.SEED)
    res, train = {}, {}
    for m in ("chex", "mimic"):
        train[m] = json.load(open(f"{a.root}/{m}/train-result.json"))
        print(f"[{m}] overall test AUC {train[m]['test_auc_overall']:.4f} (bar {STRONG_ENOUGH_AUC})", flush=True)
    res["training"] = train
    weak = [m for m in train if train[m]["test_auc_overall"] < STRONG_ENOUGH_AUC]
    if weak:
        res["verdict"] = {"result": "DETECTOR NOT STRONG ENOUGH, GAP NOT READ", "weak": weak, "bar": STRONG_ENOUGH_AUC}
        json.dump(res, open(f"{a.root}/gap-result-ft.json", "w"), indent=1)
        print("VERDICT: detector not strong enough; gap not read:", weak)
        return 0
    out = {}
    for m in ("chex", "mimic"):
        z = np.load(f"{a.root}/{m}/test-scores.npz")
        t = test_table(z["names"], z["scores"])
        y = t["nodule"].astype(int).values
        r = sg.summarise(t, y, t["score"].values, rng)
        out[m] = r
        p = r["point"]
        print(f"[ft/{m}] AUC effusion cell {p['auc_eff']:.3f} | no-effusion raw {p['auc_noeff_raw']:.3f}, matched {p['auc_noeff_matched']:.3f} | "
              f"gap raw {p['gap_raw']:+.3f} [{r['ci_raw'][0]:+.3f},{r['ci_raw'][1]:+.3f}], matched {p['gap_matched']:+.3f} "
              f"[{r['ci_matched'][0]:+.3f},{r['ci_matched'][1]:+.3f}]  base {r['base_rates']}", flush=True)
    v = sg.verdict(out["chex"], out["mimic"])
    res["gap"] = out
    res["verdict"] = {"label": "nodule", "primary": "chex", "second": "mimic", "result": v,
                      "bars": {"SUPPORT_GAP": sg.SUPPORT_GAP, "NULL_POINT": sg.NULL_POINT, "NULL_CI": sg.NULL_CI,
                               "BOOT": sg.BOOT, "STRONG_ENOUGH_AUC": STRONG_ENOUGH_AUC}}
    json.dump(res, open(f"{a.root}/gap-result-ft.json", "w"), indent=1)
    print("VERDICT (fine-tuned detectors; primary chex, second mimic, official test list):", v)
    return 0


if __name__ == "__main__":
    sys.exit(main())
