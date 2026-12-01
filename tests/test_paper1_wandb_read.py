"""Paper 1 sampling-read logger (2-classifier-guidance/scripts/paper1/paper1_wandb_read.py), without W&B: the numbers equal the
count read's own pooled numbers, and repaired and broken cases against a reference are counted on the shared cases only.

  python -m pytest tests/test_paper1_wandb_read.py
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "2-classifier-guidance" / "scripts" / "paper1"))
import paper1_wandb_read as pw  # noqa: E402


def _read(root, name, rows_by_count):
    pics = root / name / "rows"
    per_count = {}
    for k, rows in rows_by_count.items():
        (pics / f"count-{k}").mkdir(parents=True, exist_ok=True)
        per_seed = []
        for seed, rc, bc, touch in rows:
            Image.fromarray(np.full((64, 64, 3), 100, np.uint8), "RGB").save(pics / f"count-{k}" / f"{seed:06d}.png")
            ok = rc == k and bc == k
            per_seed.append({"seed": seed, "red_count": rc, "blue_count": bc, "counts_right": ok, "contact": touch,
                             "purple_share": 0.0, "mostly_purple": False, "right": ok and touch})
        per_count[f"count-{k}"] = {"seeds": len(per_seed), "per_seed": per_seed}
    (root / name / "read").mkdir(parents=True, exist_ok=True)
    path = root / name / "read" / "count-read.json"
    path.write_text(json.dumps({str(pics): {"pictures": str(pics), "per_count": per_count}}))
    return path


def test_numbers_and_repairs(tmp_path):
    mine = _read(tmp_path, "a", {1: [(10, 1, 1, True), (11, 1, 2, True)], 2: [(10, 2, 2, False), (12, 2, 2, True)]})
    ref = _read(tmp_path, "b", {1: [(10, 1, 2, True), (11, 1, 1, True)], 2: [(10, 2, 2, True), (99, 2, 2, True)]})
    pw.main(["--root", str(tmp_path), "--run", "out", "--read", str(mine), "--reference", str(ref), "--no-wandb"])
    out = json.loads((tmp_path / "out" / "wandb-read.json").read_text())
    assert out["pooled"]["cases"] == 4 and out["pooled"]["counts_right"] == 3 and out["pooled"]["contact"] == 3
    assert out["pooled"]["both_right"] == 2
    v = out["vs_reference"]["pooled"]
    assert v["shared_cases"] == 3                                  # seed 12 (count 2) and 99 are in only one read
    assert (v["counts_right_repaired"], v["counts_right_broken"]) == (1, 1)
    assert (v["contact_repaired"], v["contact_broken"]) == (0, 1)
    assert out["reference"]["pooled"]["cases"] == 3 and out["reference"]["pooled_all_its_cases"]["cases"] == 4
    assert (tmp_path / "out" / "grid.png").exists() and out["wandb_run"] is None
    # a run folder works in place of --read
    pw.main(["--root", str(tmp_path), "--run", "out2", "--run-folder", str(tmp_path / "a"), "--no-wandb"])
    assert json.loads((tmp_path / "out2" / "wandb-read.json").read_text())["pooled"] == out["pooled"]
