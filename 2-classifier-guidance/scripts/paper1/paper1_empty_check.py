#!/usr/bin/env python3
"""Paper 1, P1-bl: does the empty-scene expert draw empty scenes?

The expert is the one paper1_interaction.py loads as empty (paper1_sample.EMPTY_NET, the M7 run's final 0.100 snapshot). Its draws
come from paper1_sample.py lone --expert empty at seeds 31,000,000 to 31,000,255 (no other run uses them; the 1,024 draws at seeds 0 to
1,023 that paper1-first-lone-red/mean-empty.pt averages are the same expert's, not true renders). The true empty renders are the 5,000
64-pixel pictures the expert was trained on (loop-6/m7/full/data/empty.zip, which m7_train.sbatch passes as --data for the empty set;
rendered by Blender from seed base 4,000,000). Two disjoint sets of true renders, A (zip entries 0 to 255) and B (256 to 511), give
the yardstick: how far two independent true renders, or two independent means, sit from each other.

Numbers (grey levels 0 to 255, every channel of every pixel):
  pairs      draw i against true A_i, and true A_i against true B_i: mean absolute difference per picture, and the largest
             per-pixel difference per picture; reported as the mean over the 256 pairs and the largest over them
  means      the mean of the 256 draws against the mean of A, and the mean of A against the mean of B: the mean absolute difference
             of the two mean pictures and its largest pixel
  reader     mean-empty.pt (the expert's own 1,024-draw mean, which paper1_count_read and the learned counter use as the empty scene)
             against the mean of all 5,000 true renders
  objects    the share of pictures where the learned counter (paper1-p1ai-counter/counter.pt) finds any red or blue object; the
             same with the colour-blob counter (paper1_count_read.count_objects); and a colour-blind check: a connected group of at
             least 4 pixels differing from the 5,000-render mean by more than 0.1 on some channel (0 to 1 scale). Each on the draws
             and on true A and B.
Outputs: empty-check.json, sheet.png (16 draws over 16 true renders), mean-difference.png (|mean draws - mean A|, scaled by 8).

  python paper1_empty_check.py compare --run paper1-p1bl-empty --draws /datasets/mmolefe/poe_repair_min/paper1/paper1-p1bl-empty/draws/empty
"""
import argparse
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy import ndimage

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paper1_sample as ps  # noqa: E402
import paper1_count_read as pcr  # noqa: E402
import paper1_best_sampler as pbs  # noqa: E402

TRUE_ZIP = Path("/datasets/mmolefe/poe_repair_min/loop-6/m7/full/data/empty.zip")
N = 256


def load_zip(path, start, n):
    z = zipfile.ZipFile(path)
    names = sorted(nm for nm in z.namelist() if nm.endswith(".png"))
    return np.stack([np.asarray(Image.open(io.BytesIO(z.read(nm))).convert("RGB")) for nm in names[start:start + n]]).astype(np.float64)


def pair_stats(a, b):
    d = np.abs(a - b)
    per_mean, per_max = d.mean((1, 2, 3)), d.max((1, 2, 3))
    return {"mean_abs_diff_mean_over_pairs": round(float(per_mean.mean()), 3), "mean_abs_diff_largest_pair": round(float(per_mean.max()), 3),
            "largest_pixel_diff_mean_over_pairs": round(float(per_max.mean()), 2), "largest_pixel_diff_largest_pair": round(float(per_max.max()), 2)}


def mean_stats(a, b):
    d = np.abs(a.mean(0) - b.mean(0))
    return {"mean_abs_diff": round(float(d.mean()), 4), "largest_pixel_diff": round(float(d.max()), 3)}, d


def colour_blind_objects(pics01, ref01, thr=0.1, min_size=pcr.MIN_SIZE):
    fg = np.abs(pics01 - ref01[None]).max(-1) > thr
    out = []
    for m in fg:
        lab, n = ndimage.label(m, structure=np.ones((3, 3), bool))
        sizes = ndimage.sum(m, lab, range(1, n + 1)) if n else []
        out.append(int(sum(1 for s in sizes if s >= min_size)))
    return np.array(out)


def cmd_compare(args):
    folder = ps.run_dir(args)
    draws = np.stack([np.asarray(Image.open(f).convert("RGB")) for f in sorted(Path(args.draws).glob("*.png"))]).astype(np.float64)
    if len(draws) != N:
        raise SystemExit(f"{args.draws} holds {len(draws)} pictures, expected {N}")
    A, B = load_zip(args.true_zip, 0, N), load_zip(args.true_zip, N, N)
    every = load_zip(args.true_zip, 0, 100000)
    true_mean01 = every.mean(0) / 255.0
    res = {"draws": str(args.draws), "true_zip": str(args.true_zip), "true_renders_total": len(every),
           "pairs": {"draw_vs_true": pair_stats(draws, A), "true_vs_true": pair_stats(A, B)}}
    m1, dmap = mean_stats(draws, A)
    m2, _ = mean_stats(A, B)
    m3, _ = mean_stats(draws, every)
    res["means"] = {"draws_vs_true_A": m1, "true_A_vs_true_B": m2, "draws_vs_all_true": m3}
    me = ps.load_mean_empty(pcr.MEAN_EMPTY).numpy().astype(np.float64)
    d = np.abs(me - true_mean01) * 255.0
    res["reader_empty_scene"] = {"file": str(pcr.MEAN_EMPTY), "made_from": "1,024 empty-expert draws, seeds 0 to 1,023 (paper1-first-lone-red/empty)",
                                 "vs_mean_of_all_true": {"mean_abs_diff": round(float(d.mean()), 4), "largest_pixel_diff": round(float(d.max()), 3)}}
    counter = pbs.LearnedCounter(args.counter)
    empty01 = ps.load_mean_empty(pcr.MEAN_EMPTY)
    objects = {}
    for name, pics in (("draws", draws), ("true_A", A), ("true_B", B)):
        p01 = pics / 255.0
        rc, bc = counter.counts(p01.astype(np.float32))
        lc = np.array(rc) + np.array(bc)
        brc, bbc = pcr.count_objects(torch.from_numpy(p01).float(), empty01)
        blob = np.array(brc) + np.array(bbc)
        cb = colour_blind_objects(p01, true_mean01)
        objects[name] = {"pictures": len(pics), "learned_any": int((lc > 0).sum()), "learned_any_share": round(float((lc > 0).mean()), 4),
                         "learned_objects_total": int(lc.sum()), "blob_any": int((blob > 0).sum()),
                         "blob_any_share": round(float((blob > 0).mean()), 4), "colour_blind_any": int((cb > 0).sum()),
                         "colour_blind_any_share": round(float((cb > 0).mean()), 4)}
        if name == "draws":
            res["draws_with_learned_objects"] = [int(i) for i in np.nonzero(lc > 0)[0]]
            res["draws_with_colour_blind_objects"] = [int(i) for i in np.nonzero(cb > 0)[0]]
    res["objects"] = objects
    res["flag_lines_written_before_the_run"] = "objects in more than 2 percent of draws; mean difference above the run-to-run difference between two empty renders"
    (folder / "empty-check.json").write_text(json.dumps(res, indent=1) + "\n")
    tiles = [Image.fromarray(p.astype(np.uint8)) for p in list(draws[:16]) + list(A[:16])]
    sheet = Image.new("RGB", (16 * 66, 2 * 66), "white")
    for i, tile in enumerate(tiles):
        sheet.paste(tile, ((i % 16) * 66, (i // 16) * 66))
    sheet.resize((sheet.width * 2, sheet.height * 2), Image.NEAREST).save(folder / "sheet.png")
    Image.fromarray(np.clip(dmap * 8, 0, 255).astype(np.uint8)).resize((256, 256), Image.NEAREST).save(folder / "mean-difference.png")
    print(json.dumps(res, indent=1))


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)
    p = sub.add_parser("compare")
    p.add_argument("--run", required=True)
    p.add_argument("--root", default=str(ps.PAPER1_ROOT))
    p.add_argument("--draws", required=True)
    p.add_argument("--true-zip", default=str(TRUE_ZIP))
    p.add_argument("--counter", default=str(pbs.COUNTER_DIR / "counter.pt"))
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    {"compare": cmd_compare}[args.stage](args)


if __name__ == "__main__":
    main()
