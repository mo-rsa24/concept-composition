#!/usr/bin/env python3
"""Paper 1, P1-di step 1 (supervisor page, 2026-12-05 03:55 UTC, entry 'P1-di registered (owner's choice): autoguidance for our
experts under P1-cz'): the sample grid of one retrained guide.

The guide (the 250-kimg 0.100 snapshot p1di_guide.sbatch trains) and the full expert it guides (the 2,000-kimg 0.100 snapshot the
P1-cz sampler loads) each draw the same 16 seeds (0 to 15) with EDM2's deterministic 32-step Heun sampler (paper1_sample.heun, the
sampler every Paper 1 method uses), each network alone, no guidance. For red and blue: one row per count label (1, 2, 3), the
guide's 16 pictures above the full expert's 16. For the empty-scene model (no labels): the guide's row above the full model's.

Output in /datasets/mmolefe/poe_repair_min/paper1/<--run>/: grid.png (each picture at 2x, nearest neighbour) and grid.json (what
each row is). Refuses to overwrite.

Usage (co3 python):
  python paper1_p1di_guides.py grid --which red --guide <pkl> --main <pkl> --run paper1-p1di-guide-red
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paper1_sample as ps  # noqa: E402

SEEDS = list(range(16))
SCALE, GAP = 2, 2


@torch.no_grad()
def draw(net, encoder, k):
    labels = None if k is None else ps.one_hot(k, len(SEEDS))

    def denoise(x, s, step, second=False):
        return net(x, s.expand(len(x)), labels).float()
    x, _ = ps.starting_noise(SEEDS)
    return ps.to_uint8(encoder, ps.heun(denoise, x, ps.sigmas()))


def cmd_grid(a):
    folder = ps.PAPER1_ROOT / a.run
    target = folder / "grid.png"
    if target.exists():
        raise SystemExit(f"{target} exists; refusing to overwrite")
    ps.use_edm2(ps.EDM2_DIR)
    guide, encoder = ps.load_net(a.guide)
    main, _ = ps.load_net(a.main)
    counts = [None] if a.which == "empty" else [1, 2, 3]
    rows, names = [], []
    for k in counts:
        for name, net in (("guide 250 kimg", guide), ("full 2,000 kimg", main)):
            rows.append(draw(net, encoder, k))
            names.append(f"{name}" + ("" if k is None else f", count label {k}"))
    h = w = 64 * SCALE
    out = Image.new("RGB", (len(SEEDS) * (w + GAP), len(rows) * (h + GAP)), "white")
    for r, pics in enumerate(rows):
        for c, pic in enumerate(pics):
            out.paste(Image.fromarray(pic, "RGB").resize((w, h), Image.NEAREST), (c * (w + GAP), r * (h + GAP)))
    folder.mkdir(parents=True, exist_ok=True)
    out.save(target)
    diffs = [float(np.abs(rows[i].astype(np.int16) - rows[i + 1].astype(np.int16)).mean()) for i in range(0, len(rows), 2)]
    info = {"which": a.which, "guide": str(a.guide), "main": str(a.main), "seeds": SEEDS, "sampler": "paper1_sample.heun, 32 steps",
            "rows_top_to_bottom": names, "scale": SCALE,
            "mean_abs_grey_difference_guide_vs_full_per_count": [round(d, 2) for d in diffs], "device": ps.device_name()}
    (folder / "grid.json").write_text(json.dumps(info, indent=1) + "\n")
    print(json.dumps(info), flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("grid")
    g.add_argument("--which", choices=["red", "blue", "empty"], required=True)
    g.add_argument("--guide", required=True)
    g.add_argument("--main", required=True)
    g.add_argument("--run", required=True)
    a = ap.parse_args(argv)
    cmd_grid(a)


if __name__ == "__main__":
    main()
