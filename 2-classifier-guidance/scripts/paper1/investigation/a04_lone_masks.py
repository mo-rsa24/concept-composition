"""EXP-A-04, step 1: per-object masks at 64 pixels for the lone expert training renders, which were rendered without masks.

Runs inside Blender 2.78c (Python 3.5), as m7_render.sbatch ran the renders. The lone sets r1 to r3 and b1 to b3
(/datasets/mmolefe/poe_repair_min/loop-6/m7/s2/renders/<set>/, the first 5,000 of each are the experts' training data) were drawn by
clevr_render.py's colour mode with random.seed(seed base + index), seed base 6,000,000 + 100,000 x len(colour name) + 10,000 x k
(m7_render.sbatch). This file replays that exact scene for each index: the same generator render_scene, the same colour_objects
placement, the same visibility check, so every random draw (camera and light jitter, shapes, sizes, positions, materials, the
visibility check's colours) comes out as it did. Two changes, neither of which draws from the random stream:
  1. right after the scene passes the visibility check, clevr_render.write_masks runs, the mask pass of Paper 1's joint mode (one
     shadeless render, each object's visible share per pixel box-averaged to 64 by 64), writing masks/<stem>.npz;
  2. the final Cycles render of the picture is skipped (the picture already exists; nothing in /renders is touched).
The replayed scene file goes to scenes/<stem>.json in the new folder and is compared field by field with the saved one
(check.jsonl: every object's shape, size, material, colour, rotation, 3d_coords and pixel_coords equal); a scene that differs is
reported and its masks are not trusted.

Dictionary order. colour_objects draws a size, shape and material with random.choice over list(properties[...].items()), and Blender's
Python 3.5 orders those dictionaries by a per-process string hash seed, so the same random draw picks a different size in another
process. The draws themselves do not depend on the order. The properties are therefore handed to colour_objects in an explicit order
(sizes, shapes, materials: 2 x 6 x 2 = 24 orders), and each scene is replayed under the order that last reproduced a saved scene first,
then the others, until the replayed scene equals the saved one; the order used is recorded in check.jsonl.

  CLEVR_GEN=<image_generation> blender --background --python a04_lone_masks.py -- --set r2 --start 0 --count 1000 \
      --renders /datasets/mmolefe/poe_repair_min/loop-6/m7/s2/renders --out /datasets/mmolefe/poe_repair_min/loop-6/m7/s2/lone-masks
"""
from __future__ import print_function

import argparse
import json
import os
import random
import sys
import time
from collections import OrderedDict
from itertools import permutations

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "method_search"))
import clevr_render as cr  # noqa: E402  (changes into CLEVR_GEN and imports the generator)
import bpy as real_bpy  # noqa: E402

generator = cr.generator
SKIP = [False]
MASK_PATH = [None]


class _Forward(object):
    def __init__(self, real):
        self._real = real

    def __getattr__(self, name):
        return getattr(self._real, name)


class _Render(_Forward):
    def render(self, **kw):
        if SKIP[0]:
            return {"FINISHED"}
        return self._real.render(**kw)


class _Ops(_Forward):
    def __init__(self, real):
        _Forward.__init__(self, real)
        self.render = _Render(real.render)


class _Bpy(_Forward):
    def __init__(self, real):
        _Forward.__init__(self, real)
        self.ops = _Ops(real.ops)


generator.bpy = _Bpy(real_bpy)           # render_scene's final render is skipped; every shadeless render still runs


ORDER = [None]


class _Json(object):
    """json for clevr_render: load() returns the properties with sizes, shapes and materials in ORDER[0]'s order."""

    def __init__(self, real):
        self._real = real

    def __getattr__(self, name):
        return getattr(self._real, name)

    def load(self, f, *a, **kw):
        out = self._real.load(f, *a, **kw)
        if ORDER[0] is not None and "sizes" in out:
            for key, keys in zip(("sizes", "shapes", "materials"), ORDER[0]):
                out[key] = OrderedDict((name, out[key][name]) for name in keys)
        return out


cr.json = _Json(json)


def all_orders(properties_json):
    with open(properties_json) as f:
        p = json.load(f)
    return [(a, b, c) for a in permutations(sorted(p["sizes"])) for b in permutations(sorted(p["shapes"]))
            for c in permutations(sorted(p["materials"]))]


def placed_then_masked(scene_struct, num_objects, args, camera):
    objects, blender_objects = cr.colour_objects(scene_struct, num_objects, args, camera)
    cr.write_masks(blender_objects, MASK_PATH[0], args)
    SKIP[0] = True
    return objects, blender_objects


def same_objects(a, b):
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        for key in ("shape", "size", "material", "color"):
            if x[key] != y[key]:
                return False
        for key in ("rotation", "3d_coords", "pixel_coords"):
            u = x[key] if isinstance(x[key], list) else [x[key]]
            v = y[key] if isinstance(y[key], list) else [y[key]]
            if len(u) != len(v) or any(abs(float(p) - float(q)) > 1e-6 for p, q in zip(u, v)):
                return False
    return True


def main():
    argv = sys.argv[sys.argv.index("--") + 1:]
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--count", type=int, required=True)
    ap.add_argument("--renders", required=True)
    ap.add_argument("--out", required=True)
    ours = ap.parse_args(argv)
    k = int(ours.set[1:])
    colour = {"r": "red", "b": "blue"}[ours.set[0]]
    base = 6000000 + len(colour) * 100000 + k * 10000            # m7_render.sbatch
    cr.MASK_SIZE = 64
    cr.COLOURS[:] = [colour] * k
    generator.add_random_objects = placed_then_masked
    args = generator.parser.parse_args(["--use_gpu", "0", "--render_tile_size", "32"])
    folder = os.path.join(ours.out, ours.set)
    for sub in ("masks", "scenes"):
        os.makedirs(os.path.join(folder, sub), exist_ok=True)
    check = os.path.join(folder, "check-%06d.jsonl" % ours.start)
    begun, done = time.time(), 0
    orders = all_orders(args.properties_json)
    last = [orders[0]]
    for index in range(ours.start, ours.start + ours.count):
        stem = "%s_%06d" % (ours.set, index)
        mask_path = os.path.join(folder, "masks", stem + ".npz")
        scene_path = os.path.join(folder, "scenes", stem + ".json")
        if os.path.exists(mask_path) and os.path.exists(scene_path):
            continue
        with open(os.path.join(ours.renders, ours.set, "scenes", stem + ".json")) as f:
            saved = json.load(f)
        tries, ok = 0, False
        for order in [last[0]] + [o for o in orders if o != last[0]]:
            ORDER[0] = order
            SKIP[0] = False
            MASK_PATH[0] = mask_path
            random.seed(base + index)
            generator.render_scene(args, num_objects=k, output_index=index, output_split=ours.set,
                                   output_image=os.path.join(folder, "skipped-" + stem + ".png"), output_scene=scene_path)
            tries += 1
            with open(scene_path) as f:
                replayed = json.load(f)
            ok = same_objects(saved["objects"], replayed["objects"])
            if ok:
                last[0] = order
                break
        if not ok:
            os.rename(mask_path, mask_path[:-len(".npz")] + "-unmatched.npz")
        with open(check, "a") as f:
            f.write(json.dumps({"stem": stem, "seed": base + index, "same_scene": ok, "tries": tries,
                                "order": list(map(list, ORDER[0]))}) + "\n")
        done += 1
        print("A04MASK %s %d same=%s done=%d seconds_per_scene=%.2f" % (ours.set, index, ok, done, (time.time() - begun) / done),
              flush=True)
    print("A04MASK finished %s %d-%d done=%d" % (ours.set, ours.start, ours.start + ours.count - 1, done), flush=True)


if __name__ == "__main__":
    main()
