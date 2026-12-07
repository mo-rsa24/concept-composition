"""Paper 1, D37: one saved three-object scene re-rendered four times with only the colours changed (the design:
artifacts/notes/paper-1-investigation/review-experiment-designs.md, section 'D37: the count condition, with geometry held fixed',
design commit 465652b1).

Runs inside Blender 2.78c (Python 3.5), the binary that drew the joint renders, through the path D21 proved (d21_rebuild_masks.py,
commit 04b49ee4): the generator's render_scene is called unchanged after random.seed(<the scene's own seed>), so its camera jitter
(3 draws) and lamp jitter (9 draws), taken before any object is placed, come out as they were. The object step is replaced by one that
reads the saved scene file and adds each object with the generator's own utils.add_object (shape, size, ground position from
3d_coords, rotation) and utils.add_material (material), drawing nothing from the random stream. Unlike D21, the final Cycles render
runs (same settings as the joint renders: 512 samples, 320 by 240, CPU, tile 32).

What changes between the four versions, and nothing else: each object's colour. The saved joint scenes list their red objects first
(clevr_render.joint_objects places JOINT = red ones then blue ones), and version <k red> colours objects 0 .. k-1 red and the rest blue:
  r3b0  3 red          r2b1  2 red, 1 blue          r1b2  1 red, 2 blue          r0b3  3 blue
So the version whose colours equal the saved ones is r2b1 for a mixed-r2b1 scene and r1b2 for a mixed-r1b2 scene; its render is
compared with the saved picture by the co3 side (d37_colour_counts.py check).

Written per version, in <out>/:
  images/<stem>-<v>.png   the Cycles render, 320 by 240
  scenes/<stem>-<v>.json  the generator's scene file, plus 'd37_rig': the camera's world matrix, lens and sensor, each lamp's world
                          location and energy, each object's mesh, location, rotation, scale and dimensions and its material's group
                          node and colour input, and the Cycles settings; the co3 side diffs these across the four versions
  masks/<stem>-<v>.npz    masks (n, 64, 64) uint8 visible masks exactly as clevr_render.write_masks makes them (object order), and
                          labels (240, 320) int8: the full-size visible label map (-1 floor, else object index) they come from
A version whose three files exist is skipped; nothing is overwritten.

  CLEVR_GEN=<image_generation> blender --background --python d37_recolour_render.py -- --list <list.jsonl> --start 0 --count 1 \
      --out /datasets/mmolefe/poe_repair_min/paper1/paper1-d37-renders/renders
Each list line is JSON with at least: {"stem": "d37_000", "scene": <saved scene file>, "seed": int}.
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
import bpy  # noqa: E402
import numpy  # noqa: E402

generator = cr.generator
utils = cr.utils
VERSIONS = (("r3b0", 3), ("r2b1", 2), ("r1b2", 1), ("r0b3", 0))   # (name, red objects); objects 0 .. k-1 red, the rest blue
SAVED = [None]
STATE = {}


def flat_labels(blender_objects, path):
    """D21's flat render: one shadeless render with clevr_render's known flat colour per object; (h, w) int labels, -1 floor."""
    real_random = generator.random
    generator.random = cr._KnownColours(len(blender_objects))
    try:
        generator.render_shadeless(blender_objects, path=path)
    finally:
        generator.random = real_random
    image = bpy.data.images.load(path)
    w, h = image.size
    px = numpy.array(image.pixels[:]).reshape(h, w, 4)[::-1]
    bpy.data.images.remove(image)
    os.remove(path)
    is_object = px[..., 1] > 0.75
    red_level = numpy.round(px[..., 0] * 255).astype(int)
    levels = sorted(set(red_level[is_object].tolist()))
    if len(levels) != len(blender_objects):
        raise RuntimeError("flat render shows %d flat colours for %d objects" % (len(levels), len(blender_objects)))
    labels = numpy.full((h, w), -1, numpy.int8)
    for i, level in enumerate(levels):
        labels[is_object & (red_level == level)] = i
    return labels


def to_64(mask):
    """write_masks' box average: rows repeated 4 times (240 to 960), then 15-row by 5-column blocks averaged to 64 by 64."""
    h, w = mask.shape
    m = mask.astype(float).repeat(4, axis=0)
    return m.reshape(64, (4 * h) // 64, 64, w // 64).mean(axis=(1, 3))


def vec(v):
    return [float(x) for x in v]


def rig(camera, blender_objects):
    scene = bpy.context.scene
    lamps = {}
    for name in ("Lamp_Key", "Lamp_Fill", "Lamp_Back"):
        o = bpy.data.objects[name]
        lamps[name] = {"location": vec(o.matrix_world.to_translation()), "energy": float(o.data.energy)
                       if hasattr(o.data, "energy") else None,
                       "emission": [float(n.inputs["Strength"].default_value) for n in (o.data.node_tree.nodes if o.data.node_tree
                                                                                       else []) if n.type == "EMISSION"]}
    objs = []
    for o in blender_objects:
        mat = o.data.materials[0]
        group = [n for n in mat.node_tree.nodes if n.type == "GROUP"][0]
        colour = [vec(i.default_value) for i in group.inputs if i.name == "Color"]
        objs.append({"mesh": o.data.name, "location": vec(o.location), "rotation_euler": vec(o.rotation_euler), "scale": vec(o.scale),
                     "dimensions": vec(o.dimensions), "material_group": group.node_tree.name, "colour_input": colour})
    ground = bpy.data.objects["Ground"]
    return {"camera": {"matrix_world": [vec(r) for r in camera.matrix_world], "lens": float(camera.data.lens),
                       "sensor_width": float(camera.data.sensor_width)},
            "lamps": lamps, "objects": objs, "ground": {"matrix_world": [vec(r) for r in ground.matrix_world],
                                                         "material": ground.data.materials[0].name if ground.data.materials else None},
            "cycles": {"samples": int(scene.cycles.samples), "seed": int(scene.cycles.seed), "blur_glossy": float(scene.cycles.blur_glossy),
                       "max_bounces": int(scene.cycles.max_bounces), "min_bounces": int(scene.cycles.min_bounces),
                       "transparent_min_bounces": int(scene.cycles.transparent_min_bounces),
                       "transparent_max_bounces": int(scene.cycles.transparent_max_bounces), "device": scene.cycles.device,
                       "resolution": [int(scene.render.resolution_x), int(scene.render.resolution_y)],
                       "tile": [int(scene.render.tile_x), int(scene.render.tile_y)]}}


def recoloured_objects(scene_struct, num_objects, args, camera):
    """Stands in for the generator's add_random_objects: the saved objects, unchanged but for colour; no random draw."""
    saved = SAVED[0]
    with open(args.properties_json, "r") as f:
        properties = json.load(f)
    colours = {name: [float(c) / 255.0 for c in rgb] + [1.0] for name, rgb in properties["colors"].items()}
    bpy.context.scene.update()
    objects, blender_objects = [], []
    for i, o in enumerate(saved["objects"]):
        colour = "red" if i < STATE["n_red"] else "blue"
        r = properties["sizes"][o["size"]]
        obj_name = properties["shapes"][o["shape"]]
        if obj_name == "Cube":
            r /= math.sqrt(2)
        utils.add_object(args.shape_dir, obj_name, r, (float(o["3d_coords"][0]), float(o["3d_coords"][1])), theta=o["rotation"])
        obj = bpy.context.object
        blender_objects.append(obj)
        utils.add_material(properties["materials"][o["material"]], Color=colours[colour])
        objects.append({"shape": o["shape"], "size": o["size"], "material": o["material"], "3d_coords": tuple(obj.location),
                        "rotation": o["rotation"], "pixel_coords": utils.get_camera_coords(camera, obj.location), "color": colour,
                        "saved_color": o["color"]})
    bpy.context.scene.update()
    labels = flat_labels(blender_objects, STATE["mask_path"][:-len(".npz")] + "-flat.png")
    n = len(blender_objects)
    masks = numpy.round(numpy.stack([to_64(labels == i) for i in range(n)]) * 255).astype(numpy.uint8)
    numpy.savez_compressed(STATE["mask_path"], masks=masks, labels=labels)
    scene_struct["d37_rig"] = rig(camera, blender_objects)
    scene_struct["d37_version"] = STATE["version"]
    scene_struct["d37_source"] = STATE["source"]
    return objects, blender_objects


def main():
    argv = sys.argv[sys.argv.index("--") + 1:]
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", required=True)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--count", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--versions", default=",".join(v for v, _ in VERSIONS))
    ours = ap.parse_args(argv)
    wanted = [v for v in VERSIONS if v[0] in ours.versions.split(",")]
    with open(ours.list) as f:
        items = [json.loads(line) for line in f if line.strip()][ours.start:ours.start + ours.count]
    generator.add_random_objects = recoloured_objects
    args = generator.parser.parse_args(["--use_gpu", "0", "--render_tile_size", "32"])
    for sub in ("images", "scenes", "masks"):
        if not os.path.isdir(os.path.join(ours.out, sub)):
            os.makedirs(os.path.join(ours.out, sub))
    begun, done = time.time(), 0
    for item in items:
        with open(item["scene"]) as f:
            SAVED[0] = json.load(f)
        cols = [o["color"] for o in SAVED[0]["objects"]]
        if len(cols) != 3 or cols != sorted(cols, key=lambda c: c != "red"):
            raise SystemExit("%s: expected 3 objects with the red ones first, got %s" % (item["scene"], cols))
        for version, n_red in wanted:
            stem = "%s-%s" % (item["stem"], version)
            image_path = os.path.join(ours.out, "images", stem + ".png")
            scene_path = os.path.join(ours.out, "scenes", stem + ".json")
            mask_path = os.path.join(ours.out, "masks", stem + ".npz")
            if all(os.path.exists(p) for p in (image_path, scene_path, mask_path)):
                continue
            if any(os.path.exists(p) for p in (image_path, scene_path, mask_path)):
                raise SystemExit("%s is partly written; refusing to overwrite" % stem)
            STATE.update({"n_red": n_red, "mask_path": mask_path, "version": version,
                          "source": {k: item[k] for k in item if k != "stem"}})
            random.seed(item["seed"])
            generator.render_scene(args, num_objects=3, output_index=0, output_split="d37", output_image=image_path,
                                   output_scene=scene_path)
            done += 1
            print("D37RENDER %s done=%d seconds_per_render=%.1f" % (stem, done, (time.time() - begun) / done), flush=True)
    print("D37RENDER finished list=%s start=%d count=%d rendered=%d" % (ours.list, ours.start, ours.count, done), flush=True)


if __name__ == "__main__":
    main()
