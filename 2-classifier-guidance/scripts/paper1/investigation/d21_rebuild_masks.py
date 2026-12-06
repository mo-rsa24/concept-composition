"""Paper 1, D21 step 1: each object's full mask (drawn alone, nothing in front of it) beside its visible mask, for the single-colour
renders and the joint training scenes (the design: artifacts/notes/paper-1-investigation/review-experiment-designs.md, section 'D21:
how often objects of one colour touch or hide each other in the single-colour renders', design commit 5c51dcfb).

Why a rebuild. The saved masks (lone-masks/<set>/masks/<stem>.npz for the single-colour renders, renders/joint/masks/joint_<i>.npz for
the joint ones) are visible masks only: clevr_render.write_masks gives each pixel to the one object whose surface is nearest the
camera, so a part of an object hidden behind another is in no mask. Whether one object hides part of another needs the object's whole
outline as well, which no saved file holds.

How a scene is rebuilt. Runs inside Blender 2.78c (Python 3.5), the binary that drew the renders. The generator's render_scene is called
unchanged after random.seed(<the scene's own seed>): its first random draws are the camera jitter (3) and the three lamps' jitter (9),
taken before any object is placed, so the camera and lamps come out as they were. The object placement step is replaced by one that
reads the saved scene file and adds each object with the generator's own utils.add_object (shape, size, ground position from
3d_coords, rotation) and its material and colour; it draws nothing from the random stream. The final Cycles render is skipped.

Three checks per scene, written to the row and never used to drop silently:
  pixel_check   every object's projected pixel_coords (x, y) equal the saved ones and the depth agrees within 1e-4 (the camera and the
                positions are the saved scene's);
  mask_check    the rebuilt visible masks, computed exactly as clevr_render.write_masks computes them (uint8 at 64 by 64), against the
                saved npz: number of differing entries and the largest difference;
  levels        the all-objects render shows one flat colour per object (write_masks' own condition).

What is written per scene, in <out>/<group>/:
  masks/<stem>.npz   visible (n, 64, 64) uint8 and full (n, 64, 64) uint8, both the covered share times 255, box-averaged as
                     write_masks does (rows repeated 4 times, 15 by 5 blocks);
  rows-<start>.jsonl one line: key, seed, colours, shapes, sizes, visible_px and full_px (each object's pixel count at 320 by 240),
                     hidden_by (n by n: hidden_by[a][b] is the count of object b's full-outline pixels where object a is the visible
                     surface), and the three checks.
The full mask is drawn with every other object hidden from the render (hide_render), the lamps and ground moved off as in
render_shadeless, so the frame's edge still cuts it as it cuts the visible mask.

  CLEVR_GEN=<image_generation> blender --background --python d21_rebuild_masks.py -- --list <list.jsonl> --start 0 --count 1000 \
      --out /datasets/mmolefe/poe_repair_min/paper1/paper1-d21-contact/rebuild
Each list line is JSON: {"group": "r2", "stem": "r2_000000", "scene": <saved scene file>, "masks": <saved visible masks>, "seed": int}.
"""
from __future__ import print_function

import argparse
import json
import math
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "method_search"))
import clevr_render as cr  # noqa: E402  (changes into CLEVR_GEN and imports the generator)
import bpy as real_bpy  # noqa: E402
import numpy  # noqa: E402

generator = cr.generator
utils = cr.utils
SKIP = [False]
SAVED = [None]
RESULT = [None]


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


generator.bpy = _Bpy(real_bpy)           # render_scene's final Cycles render is skipped; the shadeless renders below still run


def flat_render(blender_objects, path):
    """One shadeless render of blender_objects (others must already be hidden), each in clevr_render's known flat colour. Returns
    (h, w) int labels: -1 background, else the index into blender_objects, assigned as write_masks assigns them (sorted red levels
    follow object order), and the number of distinct levels seen."""
    real_random = generator.random
    generator.random = cr._KnownColours(len(blender_objects))
    try:
        generator.render_shadeless(blender_objects, path=path)
    finally:
        generator.random = real_random
    image = real_bpy.data.images.load(path)
    w, h = image.size
    px = numpy.array(image.pixels[:]).reshape(h, w, 4)[::-1]
    real_bpy.data.images.remove(image)
    os.remove(path)
    is_object = px[..., 1] > 0.75
    red_level = numpy.round(px[..., 0] * 255).astype(int)
    levels = sorted(set(red_level[is_object].tolist()))
    labels = numpy.full((h, w), -1, int)
    if len(levels) == len(blender_objects):
        for i, level in enumerate(levels):
            labels[is_object & (red_level == level)] = i
    elif len(blender_objects) == 1 and levels:
        labels[is_object] = 0
    return labels, len(levels)


def to_64(mask):
    """write_masks' box average: rows repeated 4 times (240 to 960), then 15-row by 5-column blocks averaged to 64 by 64."""
    h, w = mask.shape
    m = mask.astype(float).repeat(4, axis=0)
    bh, bw = (4 * h) // 64, w // 64
    return m.reshape(64, bh, 64, bw).mean(axis=(1, 3))


def rebuild_objects(scene_struct, num_objects, args, camera):
    saved = SAVED[0]
    with open(args.properties_json, "r") as f:
        properties = json.load(f)
    colours = {name: [float(c) / 255.0 for c in rgb] + [1.0] for name, rgb in properties["colors"].items()}
    bpy = real_bpy
    bpy.context.scene.update()
    objects, blender_objects = [], []
    for o in saved["objects"]:
        r = properties["sizes"][o["size"]]
        obj_name = properties["shapes"][o["shape"]]
        if obj_name == "Cube":
            r /= math.sqrt(2)
        x, y = float(o["3d_coords"][0]), float(o["3d_coords"][1])
        utils.add_object(args.shape_dir, obj_name, r, (x, y), theta=o["rotation"])
        obj = bpy.context.object
        blender_objects.append(obj)
        utils.add_material(properties["materials"][o["material"]], Color=colours[o["color"]])
        objects.append({"shape": o["shape"], "size": o["size"], "material": o["material"], "3d_coords": tuple(obj.location),
                        "rotation": o["rotation"], "pixel_coords": utils.get_camera_coords(camera, obj.location),
                        "color": o["color"]})
    bpy.context.scene.update()
    folder = os.path.dirname(RESULT[0]["mask_path"])
    stem = RESULT[0]["stem"]
    vis_labels, n_levels = flat_render(blender_objects, os.path.join(folder, stem + "-all-flat.png"))
    n = len(blender_objects)
    full = []
    for i, obj in enumerate(blender_objects):
        for j, other in enumerate(blender_objects):
            other.hide_render = (j != i)
        lab, _ = flat_render([obj], os.path.join(folder, "%s-alone-%d-flat.png" % (stem, i)))
        full.append(lab == 0)
    for other in blender_objects:
        other.hide_render = False
    vis = [vis_labels == i for i in range(n)]
    hidden_by = [[int((full[b] & (vis_labels == a)).sum()) if a != b else 0 for b in range(n)] for a in range(n)]
    RESULT[0].update({
        "objects": objects, "levels": n_levels,
        "visible": numpy.round(numpy.stack([to_64(m) for m in vis]) * 255).astype(numpy.uint8),
        "full": numpy.round(numpy.stack([to_64(m) for m in full]) * 255).astype(numpy.uint8),
        "visible_px": [int(m.sum()) for m in vis], "full_px": [int(m.sum()) for m in full], "hidden_by": hidden_by,
    })
    SKIP[0] = True
    return objects, blender_objects


def main():
    argv = sys.argv[sys.argv.index("--") + 1:]
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", required=True)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--count", type=int, required=True)
    ap.add_argument("--out", required=True)
    ours = ap.parse_args(argv)
    with open(ours.list) as f:
        items = [json.loads(line) for line in f if line.strip()][ours.start:ours.start + ours.count]
    generator.add_random_objects = rebuild_objects
    args = generator.parser.parse_args(["--use_gpu", "0", "--render_tile_size", "32"])
    begun, done, failed = time.time(), 0, 0
    rows_by_group = {}
    for item in items:
        group, stem = item["group"], item["stem"]
        folder = os.path.join(ours.out, group)
        mask_dir = os.path.join(folder, "masks")
        if not os.path.isdir(mask_dir):
            os.makedirs(mask_dir)
        mask_path = os.path.join(mask_dir, stem + ".npz")
        rows_path = os.path.join(folder, "rows-%s-%06d.jsonl" % (os.path.basename(ours.list).split(".")[0], ours.start))
        if os.path.exists(mask_path):
            continue
        with open(item["scene"]) as f:
            SAVED[0] = json.load(f)
        RESULT[0] = {"stem": stem, "mask_path": mask_path}
        SKIP[0] = False
        random.seed(item["seed"])
        generator.render_scene(args, num_objects=len(SAVED[0]["objects"]), output_index=0, output_split=group,
                               output_image=os.path.join(folder, "skipped-" + stem + ".png"),
                               output_scene=os.path.join(folder, "replayed-scene.json"))
        res = RESULT[0]
        saved_objs = SAVED[0]["objects"]
        pixel_ok = len(saved_objs) == len(res["objects"]) and all(
            int(a["pixel_coords"][0]) == int(b["pixel_coords"][0]) and int(a["pixel_coords"][1]) == int(b["pixel_coords"][1])
            and abs(float(a["pixel_coords"][2]) - float(b["pixel_coords"][2])) <= 1e-4
            for a, b in zip(saved_objs, res["objects"]))
        saved_vis = numpy.load(item["masks"])["masks"]
        if saved_vis.shape == res["visible"].shape:
            diff = numpy.abs(saved_vis.astype(int) - res["visible"].astype(int))
            mask_diff, mask_max = int((diff > 0).sum()), int(diff.max())
        else:
            mask_diff, mask_max = -1, -1
        numpy.savez_compressed(mask_path, visible=res["visible"], full=res["full"])
        row = {"group": group, "stem": stem, "seed": item["seed"], "scene": item["scene"],
               "colours": [o["color"] for o in saved_objs], "shapes": [o["shape"] for o in saved_objs],
               "sizes": [o["size"] for o in saved_objs], "depth": [float(o["pixel_coords"][2]) for o in saved_objs],
               "visible_px": res["visible_px"], "full_px": res["full_px"], "hidden_by": res["hidden_by"],
               "levels": res["levels"], "pixel_check": bool(pixel_ok), "mask_diff_entries": mask_diff, "mask_max_diff": mask_max}
        with open(rows_path, "a") as f:
            f.write(json.dumps(row) + "\n")
        done += 1
        failed += int(not pixel_ok or mask_diff != 0 or res["levels"] != len(saved_objs))
        if done % 250 == 0 or not pixel_ok:
            print("D21REBUILD %s done=%d not_matching=%d seconds_per_scene=%.2f pixel_ok=%s" % (
                stem, done, failed, (time.time() - begun) / done, pixel_ok), flush=True)
    print("D21REBUILD finished list=%s start=%d done=%d not_matching=%d" % (ours.list, ours.start, done, failed), flush=True)


if __name__ == "__main__":
    main()
