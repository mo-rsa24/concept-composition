#!/usr/bin/env python3
"""Sheets for dial probe D5: one per preference pair of paper2-oracle-test/pairs.json, the pair's seed drawn at strengths 0 (CO3,
no adapter), 0.5, 1, 2 and 3 side by side, then the preference pair's own good and failed pictures (branches from its branch step,
so they share the seed but not the trajectory) for reference. 256 by 256 tiles with a label line. CPU only.

  python paper2_dial_probe_sheets.py --d5 /datasets/mmolefe/poe_repair_min/dial-probes/d5
Writes <d5>/sheets/<split>-<nn>-<slug>-seed-<seed>.png and <d5>/sheets/index.json.
"""
import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw

STRENGTHS = ("0", "0.5", "1", "2", "3")
TILE = 256


def slug(a, b):
    """The folder draw_rows writes (paper2_identity_dial.slug_of): each name with its own article, so "an_oryx"."""
    art = lambda w: ("an_" if w[0] in "aeiou" else "a_") + w.replace(" ", "_")
    return f"{art(a)}__x__{art(b)}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d5", type=Path, required=True)
    ap.add_argument("--pairs", type=Path, default=Path("/datasets/mmolefe/poe_repair_min/paper2/paper2-oracle-test/pairs.json"))
    a = ap.parse_args()
    out = a.d5 / "sheets"
    out.mkdir(exist_ok=True)
    index = []
    entries = json.loads(a.pairs.read_text())
    for split in ("train", "heldout"):
        for n, e in enumerate([e for e in entries if e["split"] == split], 1):
            tiles = [(f"strength {s}" + (" (CO3)" if s == "0" else ""), a.d5 / f"s-{s}" / slug(e["a"], e["b"]) / f"seed-{e['seed']}.png")
                     for s in STRENGTHS]
            tiles += [("reference: good", Path(e["winner_picture"])), ("reference: failed", Path(e["loser_picture"]))]
            img = Image.new("RGB", (len(tiles) * (TILE + 4), TILE + 36), "white")
            d = ImageDraw.Draw(img)
            d.text((4, 2), f"{split} {n}: {e['a']} and {e['b']}, seed {e['seed']}; references branch at step {e['branch_step']}; "
                           f"calls: {e['calls']}", fill="black")
            for i, (lab, p) in enumerate(tiles):
                d.text((i * (TILE + 4) + 4, 18), lab, fill="black")
                if p.exists():
                    img.paste(Image.open(p).convert("RGB").resize((TILE, TILE)), (i * (TILE + 4), 34))
            name = f"{split}-{n:02d}-{slug(e['a'], e['b'])}-seed-{e['seed']}.png"
            img.save(out / name)
            index.append({"sheet": str(out / name), "split": split, "pair": e["pair"], "seed": e["seed"], "id": e["id"],
                          "calls": e["calls"]})
    (out / "index.json").write_text(json.dumps(index, indent=1) + "\n")
    print(len(index), "sheets in", out)


if __name__ == "__main__":
    main()
