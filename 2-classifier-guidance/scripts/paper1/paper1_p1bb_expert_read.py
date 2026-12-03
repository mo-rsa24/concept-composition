#!/usr/bin/env python3
"""Paper 1, stage 1 of the staged big run (P1-bb, supervisor page 2026-12-03 06:17 UTC): do the bigger experts draw their own count?

Bar (written before any run): on the 626 touching evaluation seeds, the red and the blue expert alone both draw their own count
right on the same seed on at least 470 of 626, against 411 for the current edm2-img64-xs experts
(paper1-expert-count-ceiling/count-read.json). Prediction: 440 to 500. Below 470, stage 2 on the bigger experts is cancelled.

This is the read that gave 411, run with one tool on both sets of experts:
  pictures   each expert alone at count k on the evaluation seeds whose current lone red and blue touch (split.json from
             paper1-first-lone-red, set evaluation, side touching: 134, 236 and 256 seeds at counts 1, 2, 3), drawn exactly as
             paper1_sample.py lone draws them (EDM2's per-seed starting noise at sigma 80, the 32-step Heun sampler, the network's
             0.100 averaged weights, the one-hot count label). The current experts' pictures are the stored folders
             paper1-first-lone-red and paper1-first-lone-blue, which gave 411; the bigger experts' are drawn here.
  counter    paper1_count_read.count_objects with its settings unchanged (fg 0.06, margin 0.1, close 0, min size 4) against the
             same mean empty scene (paper1-first-lone-red/mean-empty.pt), as paper1_count_adapter.py both reads it.
  own right  red's picture shows k red objects (paper1_count_adapter.own_right: own count equals the asked k); blue likewise.
  both right red right and blue right on the same seed. The number judged is both right, pooled over the three counts.

Subcommands (outputs under /datasets/mmolefe/poe_repair_min/paper1/<run>, default paper1-p1bb-read):
  draw   --colour red|blue --net <pkl>: lone-<colour>/count-<k>/<seed:06d>.png on the touching evaluation seeds, and timing.jsonl
  both   (CPU) the stored current lone folders and the drawn bigger lone folders: per count and pooled, red right, blue right and
         both right, the bar, per-seed rows; count-read.json and a 16-seed sheet per colour (sheet-<colour>.png: current row
         above bigger row, counts 1 to 3)
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paper1_sample as ps  # noqa: E402
import paper1_count_read as pcr  # noqa: E402
import paper1_count_adapter as pca  # noqa: E402

P = ps.PAPER1_ROOT
SPLIT = P / "paper1-first-lone-red" / "split.json"
CURRENT = {"red": P / "paper1-first-lone-red", "blue": P / "paper1-first-lone-blue"}
CURRENT_BOTH = 411           # paper1-expert-count-ceiling/count-read.json and paper1-count-adapter-read/both.json
BAR_BOTH = 470
PREDICTION = (440, 500)
NETS = {"red": P / "paper1-p1bb-expert-red" / "network-snapshot-0002000-0.100.pkl",
        "blue": P / "paper1-p1bb-expert-blue" / "network-snapshot-0002000-0.100.pkl"}


@torch.no_grad()
def cmd_draw(a):
    ps.use_edm2(a.edm2)
    folder = ps.run_dir(a) / f"lone-{a.colour}"
    net_path = Path(a.net or NETS[a.colour])
    if not net_path.is_file():
        raise SystemExit(f"no {a.colour} expert at {net_path}")
    net, encoder = ps.load_net(str(net_path))
    t = ps.sigmas()
    begin = time.time()
    n = 0
    for k in ps.COUNTS:
        seeds = pca.seeds_of(a.split, "evaluation", k)[:a.limit]
        for batch in ps.batches(seeds, a.batch):
            x, _ = ps.starting_noise(batch)
            labels = ps.one_hot(k, len(batch))
            x = ps.heun(lambda z, s, step, second: net(z, s.expand(len(z)), labels), x, t)   # paper1_sample.cmd_lone's call
            ps.save(ps.to_uint8(encoder, x), folder / f"count-{k}", batch)
        n += len(seeds)
    ps.log_json(folder, "timing", {"stage": "draw", "colour": a.colour, "net": str(net_path), "pictures": n,
                                    "seconds": round(time.time() - begin, 1), "device": torch.cuda.get_device_name(0)
                                    if torch.cuda.is_available() else "cpu"})


def sheet(folder_a, folder_b, seeds_by_k, path):
    """Two rows per count (folder_a's pictures, then the same seeds from folder_b), 64 by 64 each with 2 pixel white gaps, rows padded
    white to the widest, shown at twice the size."""
    rows = []
    for k, seeds in seeds_by_k.items():
        for f in (folder_a, folder_b):
            tiles = [np.pad(np.asarray(Image.open(Path(f) / f"count-{k}" / f"{s:06d}.png").convert("RGB")), ((2, 2), (2, 2), (0, 0)),
                            constant_values=255) for s in seeds]
            rows.append(np.concatenate(tiles, 1))
    width = max(r.shape[1] for r in rows)
    rows = [np.pad(r, ((0, 0), (0, width - r.shape[1]), (0, 0)), constant_values=255) for r in rows]
    grid = np.concatenate(rows, 0)
    Image.fromarray(grid).resize((grid.shape[1] * 2, grid.shape[0] * 2), Image.NEAREST).save(path)


def cmd_both(a):
    empty = ps.load_mean_empty(a.mean_empty)
    folder = ps.run_dir(a)
    sets = (("current experts, edm2-img64-xs (paper1-first-lone-red and -blue)", CURRENT["red"], CURRENT["blue"]),
            ("bigger experts, edm2-img64-s (paper1-p1bb-expert-*)", folder / "lone-red", folder / "lone-blue"))
    rows, per_seed = {}, {}
    for label, red_dir, blue_dir in sets:
        row = {}
        for k in ps.COUNTS:
            seeds = pca.seeds_of(a.split, "evaluation", k)
            r, r_own, _ = pca.own_right("red", red_dir / f"count-{k}", k, seeds, empty)
            b, b_own, _ = pca.own_right("blue", blue_dir / f"count-{k}", k, seeds, empty)
            row[f"count-{k}"] = {"seeds": len(seeds), "red_right": sum(r), "blue_right": sum(b),
                                 "both_right": sum(x and y for x, y in zip(r, b))}
            per_seed[f"{label}|{k}"] = [[s, x, y, int(ro), int(bo)] for s, x, y, ro, bo in zip(seeds, r, b, r_own, b_own)]
        for key in ("seeds", "red_right", "blue_right", "both_right"):
            row[key] = sum(row[f"count-{k}"][key] for k in ps.COUNTS)
        rows[label] = row
        print(label, json.dumps({k: row[k] for k in ("seeds", "red_right", "blue_right", "both_right")}), flush=True)
    current, bigger = (rows[s[0]]["both_right"] for s in sets)
    out = {"item": "P1-bb, stage 1 of the staged big run",
           "bar": f"both bigger experts alone draw their own count right on the same seed on at least {BAR_BOTH} of the 626 touching "
                  f"evaluation seeds, against {CURRENT_BOTH} for the current experts",
           "prediction": f"{PREDICTION[0]} to {PREDICTION[1]}",
           "counter": {"settings": {"fg": pcr.FG, "margin": pcr.MARGIN, "close": pcr.CLOSE, "min_size": pcr.MIN_SIZE},
                       "mean_empty": str(a.mean_empty), "split": str(a.split)},
           "rows": rows,
           "current_matches_stored_411": current == CURRENT_BOTH,
           "both_right_bigger": bigger, "bar_met": bigger >= BAR_BOTH,
           "columns_per_seed": ["seed", "red right", "blue right", "red's own count", "blue's own count"],
           "per_seed": per_seed}
    (folder / "count-read.json").write_text(json.dumps(out, indent=1) + "\n")
    pick16 = {k: pca.seeds_of(a.split, "evaluation", k)[:6 if k < 3 else 4] for k in ps.COUNTS}
    for colour in ("red", "blue"):
        sheet(CURRENT[colour], folder / f"lone-{colour}", pick16, folder / f"sheet-{colour}.png")
    print(json.dumps({"both_right_current": current, "both_right_bigger": bigger, "bar": BAR_BOTH, "met": bigger >= BAR_BOTH}),
          flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["draw", "both"])
    ap.add_argument("--run", default="paper1-p1bb-read")
    ap.add_argument("--root", default=str(P))
    ap.add_argument("--colour", choices=["red", "blue"])
    ap.add_argument("--net", default=None, help="the expert's pickle; default the P1-bb final 0.100 snapshot for --colour")
    ap.add_argument("--split", default=str(SPLIT))
    ap.add_argument("--mean-empty", default=str(pcr.MEAN_EMPTY))
    ap.add_argument("--edm2", default=str(ps.EDM2_DIR))
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--limit", type=int, default=None, help="draw: only the first N seeds per count (a check, not the read)")
    a = ap.parse_args()
    if a.stage == "draw" and not a.colour:
        ap.error("draw needs --colour")
    {"draw": cmd_draw, "both": cmd_both}[a.stage](a)


if __name__ == "__main__":
    main()
