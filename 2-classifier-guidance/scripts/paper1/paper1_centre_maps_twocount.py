#!/usr/bin/env python3
"""Paper 1, P1-ak: the object-centre maps for the two-count pack (paper1_mixed_pack.py pack: the equal scenes count-<k>/ copied from
paper1-pack-joint4-touching/s1 and the unequal scenes count-<r>-<b>/), so the two-count correction can be trained with the
object-centre head (paper1_twocount_centre.py train --two-count --centre-weight 10 --centre-maps <this file's output>).

Equal scenes keep the maps paper1_centre_maps.py already built for them (same names, the file is copied entry by entry, every name
must be there). Unequal scenes are built the same way from the mixed renders: the pack number is NUMBER_BASE + (10 r + b) * 10,000 +
render index (paper1_mixed_pack.py), each object's visible mask at 64 by 64 (paper1_pack.read_scene, covered at least half) gives
its centre, the mean row and column of its visible pixels, and each colour's map is the maximum over its objects of a Gaussian bump
of paper1_centre_maps.BLOB pixels with peak 1. The check: the scene holds r red and b blue objects, and the union of each colour's
object masks equals the pack's own masks/count-<r>-<b>/<number>-<colour>.png.

    python paper1_centre_maps_twocount.py --run <run> --pack <two-count pack> \\
        --sets 1:2=paper1-render-mixed-r1b2/renders/mixed-r1b2,...       writes <root>/<run>/centre-maps.pt and centre-maps.png
Exits 1 if any scene fails the check.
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
import paper1_centre_maps as pcm  # noqa: E402  BLOB, COVER, OUT (the equal pack's maps)
import paper1_mixed_pack as pmp  # noqa: E402  NUMBER_BASE, NUMBER_SPAN, parse_sets
import paper1_pack as pp  # noqa: E402  read_scene, resolve, PAPER1_ROOT


def bumps(colours, masks):
    """(2, 64, 64) red and blue centre maps, as paper1_centre_maps.build; also the objects with no visible pixel."""
    yy, xx = np.mgrid[0:64, 0:64]
    m, hidden = np.zeros((2, 64, 64), np.float32), 0
    for c, colour in enumerate(("red", "blue")):
        for col, mask in zip(colours, masks):
            if col != colour:
                continue
            if not mask.any():
                hidden += 1
                continue
            cy, cx = np.argwhere(mask).mean(0)
            m[c] = np.maximum(m[c], np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * pcm.BLOB ** 2)))
    return m, hidden


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--run", required=True, help="outputs go to <root>/<run>/")
    ap.add_argument("--root", default=str(pp.PAPER1_ROOT))
    ap.add_argument("--pack", required=True, help="the two-count pack folder (count-<k>/ and count-<r>-<b>/, with masks/)")
    ap.add_argument("--sets", required=True, help="r:b=<render set folder>, comma-separated, as paper1_mixed_pack.py pack")
    ap.add_argument("--equal-maps", default=str(pcm.OUT), help="paper1_centre_maps.py's maps for the equal scenes")
    ap.add_argument("--number-base", type=int, default=pmp.NUMBER_BASE)
    args = ap.parse_args(argv)
    folder = Path(args.root) / args.run
    folder.mkdir(parents=True, exist_ok=True)
    pack = pp.resolve(args.root, args.pack)
    renders = {(r, b): pp.resolve(args.root, path) for r, b, path in pmp.parse_sets(args.sets)}

    equal = torch.load(args.equal_maps)
    where = {n: i for i, n in enumerate(equal["names"])}
    names, maps, hidden, bad, missing = [], [], int(equal.get("hidden_objects", 0)), [], []
    for k in (1, 2, 3):
        for f in sorted((pack / f"count-{k}").glob("*.png")):
            name = f"count-{k}/{f.name}"
            if name not in where:
                missing.append(name)
                continue
            names.append(name)
            maps.append(equal["maps"][where[name]].float().numpy())
    equal_bad = list(equal["mask_check"]["mismatched"])
    equal_count = len(names)
    for (r, b), src in sorted(renders.items()):
        sub = f"count-{r}-{b}"
        for f in sorted((pack / sub).glob("*.png")):
            num = int(f.stem)
            index = num - args.number_base - (10 * r + b) * pmp.NUMBER_SPAN
            if not 0 <= index < pmp.NUMBER_SPAN:
                raise SystemExit(f"{sub}/{f.name}: number does not decode to a render index of set {r}:{b}")
            _, scene, masks = pp.read_scene(src, src.name, index)
            colours = [o["color"] for o in scene["objects"]]
            m, h = bumps(colours, masks)
            hidden += h
            ok = colours.count("red") == r and colours.count("blue") == b
            for colour in ("red", "blue"):
                union = np.zeros((64, 64), bool)
                for col, mask in zip(colours, masks):
                    if col == colour:
                        union |= mask
                ok &= bool((union == (np.asarray(Image.open(pack / "masks" / sub / f"{num:06d}-{colour}.png")) > 0)).all())
            if not ok:
                bad.append(f"{sub}/{f.name}")
            names.append(f"{sub}/{f.name}")
            maps.append(m)
    unequal_sets = sorted(f"count-{r}-{b}" for r, b in renders)
    unexpected = sorted(d.name for d in pack.glob("count-*-*") if d.is_dir() and d.name not in unequal_sets)
    stack = torch.from_numpy(np.stack(maps))
    out = folder / "centre-maps.pt"
    torch.save({"names": names, "maps": stack.half(), "blob_pixels": pcm.BLOB, "mask_cover": pcm.COVER, "hidden_objects": hidden,
                "equal_maps": str(args.equal_maps), "pack": str(pack),
                "mask_check": {"scenes": len(names) - equal_count + int(equal["mask_check"]["scenes"]),
                               "mismatched": equal_bad + bad}}, out)
    record = {"out": str(out), "scenes": len(names), "equal_scenes": equal_count, "unequal_scenes": len(names) - equal_count,
              "equal_missing_from_equal_maps": len(missing), "unequal_mismatched": len(bad), "equal_mismatched": len(equal_bad),
              "hidden_objects": hidden, "unexpected_folders": unexpected}
    (folder / "centre-maps.json").write_text(json.dumps({**record, "first_missing": missing[:5], "first_mismatched": bad[:5]},
                                                        indent=1) + "\n")
    print(json.dumps(record), flush=True)
    sheet(pack, names, stack, folder / "centre-maps.png")
    return 1 if (bad or missing or unexpected) else 0


def sheet(pack, names, maps, path):
    """16 scenes spread over the names (equal first, then unequal), each beside its maps over the picture (red into R, blue into B)."""
    rows = []
    for i in np.linspace(0, len(names) - 1, 16).round().astype(int):
        pic = np.asarray(Image.open(pack / names[i]).convert("RGB")).astype(np.float32)
        over = pic.copy()
        over[..., 0] = np.maximum(over[..., 0], 255 * maps[i, 0].numpy())
        over[..., 2] = np.maximum(over[..., 2], 255 * maps[i, 1].numpy())
        rows.append(np.concatenate([pic, over], 1))
    grid = np.concatenate([np.concatenate(rows[j:j + 4], 1) for j in range(0, 16, 4)], 0).astype(np.uint8)
    Image.fromarray(grid).resize((grid.shape[1] * 3, grid.shape[0] * 3), Image.NEAREST).save(path)


if __name__ == "__main__":
    sys.exit(main())
