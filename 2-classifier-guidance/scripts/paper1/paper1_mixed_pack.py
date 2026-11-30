#!/usr/bin/env python3
"""Paper 1, queue item P1-s: touching joint scenes with unequal counts (r red, b blue, r not equal to b), packed beside the equal pack.

Two subcommands.

touching: how many scenes of one render set are rendered so far, and how many of those touch (some red mask pixel within 1 pixel
of some blue mask pixel at 64 pixels, paper1_pack.near on the masks paper1_pack.read_scene reads, the rule every pack uses). Prints
"<rendered> <touching>" on one line; paper1_render_until.sbatch reads it to decide whether to render another chunk. Only an
unbroken run of indices from 0 is counted, so the count is the one the pack below will see.

pack: the first --per-combination touching scenes of each set, in render-index order, squashed to 64 pixels with the experts' own
Lanczos squash (clevr_data.to_64, as paper1_pack.py), written as
  <run>/count-<r>-<b>/<number:06d>.png               number = --number-base + (10 r + b) * 10,000 + render index
  <run>/masks/count-<r>-<b>/<number:06d>-red.png     the union of the red objects' masks (and -blue.png), as paper1_pack.py
and, with --equal, the equal pack's count-<k>/ pictures copied in unchanged, so the run folder is the training folder of
paper1_interaction.py train --two-count. The numbers start above every number in the equal pack, so the held-out rule (every tenth
scene in number order) holds out exactly the equal scenes it held out before, and a tenth of the unequal ones after them.
Also writes touching.json (per file), composition.txt (per combination: rendered, touching, share, taken; object sizes), and
leakage.txt; exits 1 if any 64-pixel picture is shared between the unequal and the equal scenes (SHA-256), if a scene's colours do
not match its set's counts, or if a set has fewer touching scenes than asked.

  python paper1_mixed_pack.py touching --renders paper1-render-mixed-r1b2/renders/mixed-r1b2
  python paper1_mixed_pack.py pack --run <run>/pack --per-combination 1213 --equal paper1-pack-joint4-touching/s1 \\
      --sets 1:2=paper1-render-mixed-r1b2/renders/mixed-r1b2,1:3=...
"""
import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paper1_pack as pp  # noqa: E402  read_scene, near, to_64, MASK_COVER

PAPER1_ROOT = pp.PAPER1_ROOT
NUMBER_BASE = 600000          # above every number in paper1-pack-joint4-touching (largest 405,399)
NUMBER_SPAN = 10000           # render indices per set stay below this


def rendered_indices(renders):
    """Indices 0, 1, 2, ... whose image, scene file and masks all exist, stopping at the first gap."""
    name = renders.name
    out, i = [], 0
    while all((renders / sub / ("%s_%06d.%s" % (name, i, ext))).exists()
              for sub, ext in (("images", "png"), ("scenes", "json"), ("masks", "npz"))):
        out.append(i)
        i += 1
    return out


def scene_masks(renders, index):
    """(red mask, blue mask, colours, per-object visible pixels) of one scene at 64 pixels."""
    stem, scene, masks = pp.read_scene(renders, renders.name, index)
    colours = [o["color"] for o in scene["objects"]]
    red = np.any([m for m, c in zip(masks, colours) if c == "red"], axis=0)
    blue = np.any([m for m, c in zip(masks, colours) if c == "blue"], axis=0)
    return red, blue, colours, [int(m.sum()) for m in masks]


def cmd_touching(args):
    renders = pp.resolve(args.root, args.renders)
    done = rendered_indices(renders) if renders.is_dir() else []
    touching = sum(pp.near(*scene_masks(renders, i)[:2]) for i in done)
    print(f"{len(done)} {touching}", flush=True)


def parse_sets(text):
    sets = []
    for part in text.split(","):
        rb, path = part.split("=", 1)
        r, b = (int(v) for v in rb.split(":"))
        if r == b or r not in (1, 2, 3) or b not in (1, 2, 3):
            raise SystemExit(f"{rb}: unequal counts among 1 to 3 only")
        sets.append((r, b, path))
    return sets


def cmd_pack(args):
    folder = pp.resolve(args.root, args.run)
    folder.mkdir(parents=True, exist_ok=True)
    flags, lines, hashes, short = {}, ["Paper 1 P1-s pack: touching scenes with unequal counts, first "
                                       f"{args.per_combination} per combination in render-index order", ""], {}, []
    for r, b, path in parse_sets(args.sets):
        renders = pp.resolve(args.root, path)
        sub = f"count-{r}-{b}"
        (folder / sub).mkdir(parents=True, exist_ok=True)
        (folder / "masks" / sub).mkdir(parents=True, exist_ok=True)
        done = rendered_indices(renders)
        if done and done[-1] >= NUMBER_SPAN:
            raise SystemExit(f"{renders}: render index {done[-1]} does not fit the numbering")
        taken, touching, pixels = 0, 0, []
        for i in done:
            red, blue, colours, px = scene_masks(renders, i)
            if (colours.count("red"), colours.count("blue")) != (r, b):
                raise SystemExit(f"{renders.name}_{i:06d}: {colours.count('red')} red and {colours.count('blue')} blue, set is {r}:{b}")
            if not pp.near(red, blue):
                continue
            touching += 1
            if taken >= args.per_combination:
                continue
            number = args.number_base + (10 * r + b) * NUMBER_SPAN + i
            small = np.clip(np.round(pp.to_64(renders / "images" / ("%s_%06d.png" % (renders.name, i))) * 255), 0, 255).astype(np.uint8)
            rel = f"{sub}/{number:06d}.png"
            Image.fromarray(small, "RGB").save(folder / rel)
            Image.fromarray(red.astype(np.uint8) * 255, "L").save(folder / "masks" / sub / f"{number:06d}-red.png")
            Image.fromarray(blue.astype(np.uint8) * 255, "L").save(folder / "masks" / sub / f"{number:06d}-blue.png")
            flags[rel] = True
            hashes[rel] = hashlib.sha256(small.tobytes()).hexdigest()
            pixels += px
            taken += 1
        if taken < args.per_combination:
            short.append(f"{sub}: {taken} touching of {args.per_combination} asked")
        px = np.array(pixels) if pixels else np.zeros(1)
        lines.append(f"red {r} blue {b}: {len(done)} rendered (seed base from the render log), {touching} touching "
                     f"(share {touching / max(1, len(done)):.4f}), {taken} taken; object pixels at 64 (visible, covered >= "
                     f"{pp.MASK_COVER}): median {int(np.median(px))}, 10th percentile {int(np.percentile(px, 10))}, "
                     f"90th percentile {int(np.percentile(px, 90))}")
    equal = 0
    shared = []
    if args.equal:
        src = pp.resolve(args.root, args.equal)
        equal_hashes = set()
        for k in (1, 2, 3):
            (folder / f"count-{k}").mkdir(parents=True, exist_ok=True)
            for f in sorted((src / f"count-{k}").glob("*.png")):
                shutil.copy2(f, folder / f"count-{k}" / f.name)
                equal_hashes.add(hashlib.sha256(np.asarray(Image.open(f).convert("RGB")).tobytes()).hexdigest())
                equal += 1
        shared = [rel for rel, h in hashes.items() if h in equal_hashes]
        lines.append(f"equal scenes copied from {args.equal}: {equal}")
    lines.append(f"unequal scenes taken: {len(hashes)}")
    (folder / "composition.txt").write_text("\n".join(lines) + "\n")
    (folder / "touching.json").write_text(json.dumps({"rule": "some red mask pixel within 1 pixel of some blue mask pixel, masks at "
                                                              f"64 pixels, object pixel = covered >= {pp.MASK_COVER}; only touching "
                                                              "scenes are packed", "files": flags}, indent=1) + "\n")
    (folder / "leakage.txt").write_text(f"unequal {len(hashes)} pictures, equal {equal}\n64-pixel pictures shared by SHA-256: "
                                        f"{len(shared)}\n")
    print("\n".join(lines), flush=True)
    if shared or short:
        print(json.dumps({"shared_with_equal": shared[:5], "short": short}), flush=True)
        raise SystemExit(1)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)
    p = sub.add_parser("touching")
    p.add_argument("--root", default=str(PAPER1_ROOT))
    p.add_argument("--renders", required=True, help="one render set's folder, holding images/, scenes/ and masks/")
    p = sub.add_parser("pack")
    p.add_argument("--run", required=True)
    p.add_argument("--root", default=str(PAPER1_ROOT))
    p.add_argument("--sets", required=True, help="r:b=<render set folder>, comma-separated")
    p.add_argument("--per-combination", type=int, required=True, help="touching scenes taken per set, first in render-index order")
    p.add_argument("--number-base", type=int, default=NUMBER_BASE)
    p.add_argument("--equal", help="the equal pack's folder holding count-<k>/, copied in unchanged")
    args = ap.parse_args(argv)
    {"touching": cmd_touching, "pack": cmd_pack}[args.stage](args)


if __name__ == "__main__":
    main()
