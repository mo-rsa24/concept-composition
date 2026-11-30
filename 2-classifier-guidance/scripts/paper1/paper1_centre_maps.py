#!/usr/bin/env python3
"""Paper 1, queue item P1-n: the object-centre maps the auxiliary head is trained to predict, one pair (red, blue) per scene of the
joint pack paper1-pack-joint4-touching/s1 (7,274 touching scenes), built from the renders' own per-object masks.

Where a pack picture comes from. The pack's file numbers carry their render set (the renumbering in launch/p1-methodA-joint2.sh,
p1-methodA-joint3.sh and p1-methodA-joint4-u48k.sh): 400,000 and above are paper1-render-joint4 index (number - 400,000); 200,000 and
above paper1-render-joint3 (number - 200,000); 100,000 and above paper1-first-render-joint (number - 100,000, the 384-scene pack);
below 100,000 paper1-render-joint2 (number). check confirms the mapping: the union of each colour's object masks must equal the
source pack's own masks/<count>/<index>-<colour>.png, and the scene must hold k red and k blue objects.

Each object's visible mask at 64 by 64 (the render's masks/<scene>.npz, a pixel belongs to an object when at least half covered,
paper1_pack.MASK_COVER) gives its centre, the mean row and column of its visible pixels; an object with no visible pixel has no
centre. Each colour's map is the maximum over its objects of a Gaussian bump of BLOB pixels with peak 1 at the centre.

    python paper1_centre_maps.py build    writes <pack>/../centre-maps.pt: {"names": [...], "maps": float16 (n, 2, 64, 64), ...}
    python paper1_centre_maps.py check    the mask check on every scene, and a sheet of 16 scenes with their maps
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

P = Path("/datasets/mmolefe/poe_repair_min/paper1")
PACK = P / "paper1-pack-joint4-touching" / "s1"
OUT = P / "paper1-pack-joint4-touching" / "centre-maps.pt"
SOURCES = [(400000, P / "paper1-render-joint4/renders/joint", P / "paper1-pack-joint4/k5400-s1"),
           (200000, P / "paper1-render-joint3/renders/joint", P / "paper1-pack-joint3/k5400-s1"),
           (100000, P / "paper1-first-render-joint/renders/joint", P / "paper1-diag-pack-k384/k384-s1"),
           (0, P / "paper1-render-joint2/renders/joint", P / "paper1-pack-joint2/k2700-s1")]
BLOB = 1.5
COVER = 0.5


def objects(num):
    off, renders, pack = next(s for s in SOURCES if num >= s[0])
    idx = num - off
    scene = json.loads((renders / "scenes" / f"joint_{idx:06d}.json").read_text())
    masks = np.load(renders / "masks" / f"joint_{idx:06d}.npz")["masks"].astype(np.float32) / 255.0 >= COVER
    return [o["color"] for o in scene["objects"]], masks, pack, idx


def build():
    yy, xx = np.mgrid[0:64, 0:64]
    names, maps, hidden, checked, bad = [], [], 0, 0, []
    for k in (1, 2, 3):
        for f in sorted((PACK / f"count-{k}").glob("*.png")):
            cols, masks, pack, idx = objects(int(f.stem))
            m = np.zeros((2, 64, 64), np.float32)
            ok = cols.count("red") == k and cols.count("blue") == k
            for c, colour in enumerate(("red", "blue")):
                union = np.zeros((64, 64), bool)
                for col, mask in zip(cols, masks):
                    if col != colour:
                        continue
                    union |= mask
                    if not mask.any():
                        hidden += 1
                        continue
                    cy, cx = np.argwhere(mask).mean(0)
                    m[c] = np.maximum(m[c], np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * BLOB ** 2)))
                ok &= bool((union == (np.asarray(Image.open(pack / "masks" / f"count-{k}" / f"{idx:06d}-{colour}.png")) > 0)).all())
            checked += 1
            if not ok:
                bad.append(f"count-{k}/{f.name}")
            names.append(f"count-{k}/{f.name}")
            maps.append(m)
    torch.save({"names": names, "maps": torch.from_numpy(np.stack(maps)).half(), "blob_pixels": BLOB, "mask_cover": COVER,
                "hidden_objects": hidden, "mask_check": {"scenes": checked, "mismatched": bad}}, OUT)
    print(json.dumps({"scenes": checked, "mismatched": len(bad), "hidden_objects": hidden, "out": str(OUT)}))
    sheet(names, torch.from_numpy(np.stack(maps)))
    return 1 if bad else 0


def sheet(names, maps):
    rows = []
    for name in names[::max(1, len(names) // 16)][:16]:
        pic = np.asarray(Image.open(PACK / name).convert("RGB")).astype(np.float32)
        i = names.index(name)
        over = pic.copy()
        over[..., 0] = np.maximum(over[..., 0], 255 * maps[i, 0].numpy())
        over[..., 2] = np.maximum(over[..., 2], 255 * maps[i, 1].numpy())
        rows.append(np.concatenate([pic, over], 1))
    grid = np.concatenate([np.concatenate(rows[j:j + 4], 1) for j in range(0, 16, 4)], 0).astype(np.uint8)
    Image.fromarray(grid).resize((grid.shape[1] * 3, grid.shape[0] * 3), Image.NEAREST).save(OUT.with_suffix(".png"))


if __name__ == "__main__":
    sys.exit(build())
