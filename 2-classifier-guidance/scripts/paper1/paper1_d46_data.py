#!/usr/bin/env python3
"""Paper 1, design D46, the data step: CelebA at 64 pixels with the Smiling and Male labels (artifacts/notes/paper-1-investigation/
review-experiment-designs.md, section "D46: CelebA, smiling male held out", commit db150dd2; the owner's yes in commit 497c21d7).
This file holds no bar of D46 and writes no verdict.

Source. The flwrlabs/celeba parquet shards already on the cluster (/datasets/mmolefe/raw/celeba/flwrlabs-celeba/
img_align+identity+attr/: 19 train, 3 valid, 3 test shards; the official partition). The labels are the parquet's own boolean
attribute columns `Smiling` and `Male`, which carry CelebA's list_attr_celeba values (no list_attr_celeba.txt is on the cluster).
Nothing is downloaded.

Decode. Exactly /datasets/mmolefe/raw/celeba/code/prep.py's recipe, the design's "rerun of its code/prep.py with Smiling in place of
Blond_Hair": each aligned 178 x 218 face, RGB, cropped to the 148 x 148 box from (15, 40), resized to 64 x 64 bicubic, uint8. The
`check-old` subcommand compares the result with that script's arrays64/ output (images and Male byte for byte), so the recipe is
shown to be the same one, not assumed.

Outputs, under /datasets/mmolefe/poe_repair_min/paper1/paper1-d46-data/ (refused if the folder already holds any of them):
  train.npz, valid.npz, test.npz  the official splits whole: images (N, 64, 64, 3) uint8, smiling (N,), male (N,), celeb_id (N,),
                                   row (N,) = the face's position in its split's shards read in name order
  seen-train.npz                   the generative models' training set: train.npz minus every smiling male (the design's "Seen")
  heldout-real.npz                 the real reference for the held-out pair: the smiling males of valid and test, with split (N,)
                                   naming which ('valid' or 'test') and row as above
  counts.json                      faces per (smiling, male) combination per split and per set, and the checks below
  manifest.json                    each npz file's size and sha256
  sheet-<combination>.png          4 x 8 example faces per combination, each face drawn at 2x; the three seen combinations from
                                   seen-train, smiling male from heldout-real; draws fixed by SHEET_SEED

Checks written into counts.json (each a pass or fail; prep exits 1 on any fail, after writing what it has):
  heldout_absent_from_training     seen-train holds 0 faces that are smiling and male
  heldout_present_in_reference     heldout-real holds more than 0 faces, all smiling and male, from valid and test only
  seen_is_train_minus_heldout      seen-train's count = train's count minus train's smiling males, and every seen-train face is
                                   the train face at the same row
  split_sizes                      162,770 / 19,867 / 19,962 faces, the sizes storage.md records for these shards

    python paper1_d46_data.py prep --out /datasets/mmolefe/poe_repair_min/paper1/paper1-d46-data --workers 16
    python paper1_d46_data.py check-old --out /datasets/mmolefe/poe_repair_min/paper1/paper1-d46-data
    python paper1_d46_data.py sheets --out /datasets/mmolefe/poe_repair_min/paper1/paper1-d46-data
"""
import argparse
import glob
import hashlib
import io
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

PARQUET = Path("/datasets/mmolefe/raw/celeba/flwrlabs-celeba/img_align+identity+attr")
OLD_ARRAYS = Path("/datasets/mmolefe/raw/celeba/arrays64")       # prep.py's output with Male and Blond_Hair
RES = 64
CROP = (15, 40, 163, 188)                                        # prep.py's 148 x 148 box
SPLITS = ("train", "valid", "test")
SPLIT_SIZES = {"train": 162770, "valid": 19867, "test": 19962}   # environment/storage.md, counted 2026-11-04
SHEET_SEED = 46
SHEET_ROWS, SHEET_COLS, SHEET_SCALE = 4, 8, 2
COMBINATIONS = [  # (name, smiling, male), in the order counts.json and the sheets use
    ("not-smiling-not-male", False, False),
    ("smiling-not-male", True, False),
    ("not-smiling-male", False, True),
    ("smiling-male", True, True),               # the held-out combination
]


def shard(path):
    import pyarrow.parquet as pq
    from PIL import Image
    t = pq.read_table(path, columns=["image", "celeb_id", "Smiling", "Male"]).to_pydict()
    imgs = np.empty((len(t["image"]), RES, RES, 3), np.uint8)
    for i, im in enumerate(t["image"]):
        p = Image.open(io.BytesIO(im["bytes"])).convert("RGB").crop(CROP)
        imgs[i] = np.asarray(p.resize((RES, RES), Image.BICUBIC))
    return imgs, np.asarray(t["Smiling"], bool), np.asarray(t["Male"], bool), np.asarray(t["celeb_id"], np.int64)


def combo_counts(smiling, male):
    return {name: int(((smiling == s) & (male == m)).sum()) for name, s, m in COMBINATIONS}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def cmd_prep(args):
    out = Path(args.out)
    names = [f"{s}.npz" for s in SPLITS] + ["seen-train.npz", "heldout-real.npz", "counts.json", "manifest.json"]
    clash = [n for n in names if (out / n).exists()]
    if clash:
        raise SystemExit(f"REFUSED: {out} already holds {clash}; never overwrite")
    out.mkdir(parents=True, exist_ok=True)
    data, record = {}, {"design": "D46", "source": str(PARQUET),
                        "labels": "the parquet's boolean attribute columns Smiling and Male (CelebA's list_attr_celeba values)",
                        "decode": f"RGB, crop {CROP}, bicubic to {RES} x {RES}, uint8 (raw/celeba/code/prep.py's recipe)",
                        "splits": {}, "sets": {}, "checks": {}}
    for split in SPLITS:
        t0 = time.time()
        files = sorted(glob.glob(str(PARQUET / f"{split}-*.parquet")))
        if not files:
            raise SystemExit(f"ABORT: no {split} shards under {PARQUET}")
        with Pool(min(args.workers, len(files))) as pool:
            parts = pool.map(shard, files)
        imgs, smiling, male, cid = (np.concatenate([p[k] for p in parts]) for k in range(4))
        row = np.arange(len(imgs), dtype=np.int64)
        np.savez(out / f"{split}.npz", images=imgs, smiling=smiling, male=male, celeb_id=cid, row=row)
        data[split] = dict(images=imgs, smiling=smiling, male=male, celeb_id=cid, row=row)
        record["splits"][split] = {"faces": int(len(imgs)), "shards": len(files), "combinations": combo_counts(smiling, male),
                                   "seconds": round(time.time() - t0, 1)}
        print(f"{split}: {len(imgs)} faces from {len(files)} shards, {record['splits'][split]['combinations']}, "
              f"{time.time() - t0:.0f}s", flush=True)

    tr = data["train"]
    keep = ~(tr["smiling"] & tr["male"])
    seen = {k: v[keep] for k, v in tr.items()}
    np.savez(out / "seen-train.npz", **seen)
    held_parts = []
    for split in ("valid", "test"):
        d = data[split]
        sel = d["smiling"] & d["male"]
        held_parts.append({**{k: v[sel] for k, v in d.items()}, "split": np.array([split] * int(sel.sum()))})
    held = {k: np.concatenate([p[k] for p in held_parts]) for k in held_parts[0]}
    np.savez(out / "heldout-real.npz", **held)
    record["sets"]["seen-train"] = {"faces": int(len(seen["images"])), "combinations": combo_counts(seen["smiling"], seen["male"]),
                                    "rule": "train split minus every face with Smiling and Male both true"}
    record["sets"]["heldout-real"] = {"faces": int(len(held["images"])), "combinations": combo_counts(held["smiling"], held["male"]),
                                      "from_valid": int((held["split"] == "valid").sum()),
                                      "from_test": int((held["split"] == "test").sum()),
                                      "rule": "valid and test faces with Smiling and Male both true"}

    c = record["checks"]
    n_seen_sm = int((seen["smiling"] & seen["male"]).sum())
    c["heldout_absent_from_training"] = {"seen_train_smiling_male": n_seen_sm, "passed": n_seen_sm == 0}
    ok_held = len(held["images"]) > 0 and bool((held["smiling"] & held["male"]).all()) and set(held["split"]) <= {"valid", "test"}
    c["heldout_present_in_reference"] = {"heldout_real_faces": int(len(held["images"])), "all_smiling_and_male":
                                         bool((held["smiling"] & held["male"]).all()), "passed": ok_held}
    n_tr_sm = int((tr["smiling"] & tr["male"]).sum())
    same_rows = bool(np.array_equal(seen["images"], tr["images"][seen["row"]]))
    c["seen_is_train_minus_heldout"] = {"train": int(len(tr["images"])), "train_smiling_male": n_tr_sm,
                                        "seen_train": int(len(seen["images"])), "rows_match_train": same_rows,
                                        "passed": len(seen["images"]) == len(tr["images"]) - n_tr_sm and same_rows}
    sizes = {s: int(len(data[s]["images"])) for s in SPLITS}
    c["split_sizes"] = {"found": sizes, "expected": SPLIT_SIZES, "passed": sizes == SPLIT_SIZES}
    passed = all(v["passed"] for v in c.values())
    record["all_checks_passed"] = passed
    (out / "counts.json").write_text(json.dumps(record, indent=1))
    manifest = {n: {"bytes": (out / n).stat().st_size, "sha256": sha256(out / n)}
                for n in [f"{s}.npz" for s in SPLITS] + ["seen-train.npz", "heldout-real.npz"]}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(json.dumps(record["sets"], indent=1))
    print(json.dumps(c, indent=1))
    print("CHECKS", "PASSED" if passed else "FAILED", flush=True)
    return 0 if passed else 1


def cmd_check_old(args):
    """The decode is prep.py's: images and Male equal to raw/celeba/arrays64 (prep.py's output) byte for byte, every split."""
    out = Path(args.out)
    res = {}
    for split in SPLITS:
        new, old = np.load(out / f"{split}.npz"), np.load(OLD_ARRAYS / f"{split}.npz")
        res[split] = {"images_equal": bool(np.array_equal(new["images"], old["images"])),
                      "male_equal": bool(np.array_equal(new["male"], old["male"])),
                      "celeb_id_equal": bool(np.array_equal(new["celeb_id"], old["celeb_id"]))}
        print(split, res[split], flush=True)
    passed = all(all(v.values()) for v in res.values())
    (out / "check-old.json").write_text(json.dumps({"against": str(OLD_ARRAYS), "splits": res, "passed": passed}, indent=1))
    print("CHECK-OLD", "PASSED" if passed else "FAILED", flush=True)
    return 0 if passed else 1


def cmd_sheets(args):
    from PIL import Image, ImageDraw
    out = Path(args.out)
    seen, held = np.load(out / "seen-train.npz"), np.load(out / "heldout-real.npz")
    rng = np.random.default_rng(SHEET_SEED)
    n = SHEET_ROWS * SHEET_COLS
    cell, head = RES * SHEET_SCALE, 22
    written = {}
    for name, s, m in COMBINATIONS:
        src, where = (held, "heldout-real.npz") if (s and m) else (seen, "seen-train.npz")
        idx = np.flatnonzero((src["smiling"] == s) & (src["male"] == m))
        pick = np.sort(rng.choice(idx, size=n, replace=False))
        sheet = Image.new("RGB", (SHEET_COLS * cell, head + SHEET_ROWS * cell), "white")
        ImageDraw.Draw(sheet).text((4, 5), f"Smiling={'yes' if s else 'no'}  Male={'yes' if m else 'no'}  "
                                   f"({len(idx)} faces in {where}; 32 drawn, seed {SHEET_SEED})", fill="black")
        for k, i in enumerate(pick):
            face = Image.fromarray(src["images"][i]).resize((cell, cell), Image.NEAREST)
            sheet.paste(face, ((k % SHEET_COLS) * cell, head + (k // SHEET_COLS) * cell))
        path = out / f"sheet-{name}.png"
        if path.exists():
            raise SystemExit(f"REFUSED: {path} exists; never overwrite")
        sheet.save(path)
        written[name] = {"file": path.name, "from": where, "faces_available": int(len(idx)), "indices": pick.tolist()}
        print(f"wrote {path}", flush=True)
    (out / "sheets.json").write_text(json.dumps({"seed": SHEET_SEED, "grid": f"{SHEET_ROWS} x {SHEET_COLS}",
                                                 "scale": SHEET_SCALE, "sheets": written}, indent=1))
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("prep"); a.add_argument("--out", required=True); a.add_argument("--workers", type=int, default=16)
    a = sub.add_parser("check-old"); a.add_argument("--out", required=True)
    a = sub.add_parser("sheets"); a.add_argument("--out", required=True)
    args = p.parse_args(argv)
    return {"prep": cmd_prep, "check-old": cmd_check_old, "sheets": cmd_sheets}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
