#!/usr/bin/env python3
"""Paper 1, D37: the count condition, with geometry held fixed. The design and its lines are in
artifacts/notes/paper-1-investigation/review-experiment-designs.md, section 'D37: the count condition, with geometry held fixed',
registered at commit 465652b1. Nothing here changes the design; every choice it leaves open is fixed below, before any number.

The scenes. 200 three-object scenes from the held-out joint renders D32 read (paper1-p1ai-counter/data.pt's test split, index mod 10 =
0): 100 from mixed-r2b1 (seed 8,420,000 + index) and 100 from mixed-r1b2 (seed 8,400,000 + index), each drawn without replacement from
that set's held-out scenes (all with picture and masks: 400 in mixed-r2b1, 380 in mixed-r1b2) by numpy default_rng(PICK_SEED). d37_000 to d37_099 are the r2b1 picks, d37_100 to d37_199 the
r1b2 picks, each in index order. Every saved scene lists its red objects first; version r<k>b<3-k> colours objects 0 .. k-1 red and
the rest blue (d37_recolour_render.py), so one version of each scene has the saved colours and is checked against the saved picture.

The renderer check (stage 'check'), per scene: the four scene files agree on everything but the colour fields (shape, size, material,
position, rotation, camera, lamps, Cycles settings, the 64-pixel masks and the full-size label map); the objects' 3d and pixel
coordinates equal the saved scene's; the saved-colour version's render equals the saved picture and its masks the saved masks; and
the render pixels outside every object (full-size label -1) are compared across the four versions.

The reads (stage 'reads', GPU), D32's code reused (paper1_d32_lift, commit 74d335c9): its experts (sealed sha256s), NOISE_LEVELS (8,
0.2 to 5 geometric), DRAWS = 4 per level, its encoding (to_64 Lanczos, uint8, pixel / 127.5 - 1) and its error: the epsilon-prediction
squared error mean((D - x0) ** 2) / sigma ** 2. Draws: one (8, 4, 3, 64, 64) unit Gaussian set per scene from a CPU torch.Generator
seeded DRAW_SEED_BASE + scene number, the same for the scene's four versions, both experts and all three labels. A call is D32's lift
count: the k in (1, 2, 3) with the smallest error told k, averaged over the 8 levels and 4 draws (exact ties to the smaller k).
153,600 network calls: 2 experts x 3 labels x 8 levels x 4 draws x 800 images.

The lines, fixed here before any number:
  Read 1, the call. The red expert's mean call over the 200 scenes on the r1b2 version (1 red, 2 blue): own colour if at most
      OWN_MAX = 1.6, total if at least TOTAL_MIN = 2.4, mixed between. The blue expert the same on the r2b1 version (1 blue).
      Reported beside it, deciding nothing: the constant call of 3 (mean 3.0).
  Read 2, where the count is spent. On the same version, the expert's epsilon-prediction error per pixel inside the other colour's
      object masks (union of that colour's 64-pixel visible masks at cover >= COVER = 0.5), at the noise levels from 0.79 to 2.0
      (READ2_LEVELS: 0.795, 1.258, 1.993), averaged over those levels and the 4 draws per scene, then over the 200 scenes; label 3
      against label 1. The line 'explains the other colour's objects as its own': the other-colour error at label 3 at least
      OTHER_DROP = 20 percent lower than at label 1 (E3 <= 0.8 E1) while the error inside its own masks changes by less than
      OWN_CHANGE = 10 percent (|E3 / E1 - 1| < 0.10).
  Identity. Every r3b0 version through D32's denoiser_errors (imported unchanged) and through this pipeline, the red expert, all three
      labels, the same draws: every (level, draw) error agrees within IDENTITY_REL_TOL = 1e-3 relative (fp16 inside the network; a
      different batch shape can change the last bits).

  python d37_colour_counts.py lists  --run paper1-d37-renders
  python d37_colour_counts.py check  --run paper1-d37-renders --scenes 0:1 --name step1
  python d37_colour_counts.py reads  --run paper1-d37-reads --renders paper1-d37-renders            (GPU)
  python d37_colour_counts.py sheet  --run paper1-d37-reads --renders paper1-d37-renders
Outputs go to /datasets/mmolefe/poe_repair_min/paper1/<run>/; no existing file is overwritten.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent.parent / "method_search"))

ROOT = Path("/datasets/mmolefe/poe_repair_min/paper1")
SOURCES = (("mixed-r2b1", ROOT / "paper1-render-mixed-r2b1/renders/mixed-r2b1", 8_420_000, 2),
           ("mixed-r1b2", ROOT / "paper1-render-mixed-r1b2/renders/mixed-r1b2", 8_400_000, 1))
# ---- fixed before any number ----------------------------------------------------------------------------------------------------
PICK_SEED = 3700
PER_SOURCE = 100
VERSIONS = (("r3b0", 3), ("r2b1", 2), ("r1b2", 1), ("r0b3", 0))     # (version, red objects)
DRAW_SEED_BASE = 37_000_000          # scene s draws from DRAW_SEED_BASE + s; none in 90,000 to 91,999
OWN_MAX = 1.6
TOTAL_MIN = 2.4
READ2_RANGE = (0.79, 2.0)
OTHER_DROP = 0.20
OWN_CHANGE = 0.10
IDENTITY_REL_TOL = 1e-3
COVER = 0.5
SHEET_SCENES = (0, 1, 100, 101)
# -----------------------------------------------------------------------------------------------------------------------------------
assert not any(90_000 <= DRAW_SEED_BASE + s <= 91_999 for s in range(200))
COLOURS = ("red", "blue")
READ1_VERSION = {"red": "r1b2", "blue": "r2b1"}     # each expert's 1-of-its-colour version
REGIONS = ("obj0", "obj1", "obj2", "red", "blue", "floor")


def out_dir(run, fresh):
    d = ROOT / run
    d.mkdir(parents=True, exist_ok=True)
    for f in fresh:
        if (d / f).exists():
            raise SystemExit(f"{d / f} exists; refusing to overwrite")
    return d


def load_items(renders_run):
    with open(ROOT / renders_run / "lists" / "scenes.jsonl") as f:
        return [json.loads(line) for line in f if line.strip()]


def vpath(renders_run, stem, version, kind):
    ext = {"images": "png", "scenes": "json", "masks": "npz"}[kind]
    return ROOT / renders_run / "renders" / kind / f"{stem}-{version}.{ext}"


# ---------------------------------------------------------------------------------------------------------------------------------------
def cmd_lists(args):
    d = out_dir(args.run, ["lists/scenes.jsonl"])
    (d / "lists").mkdir(exist_ok=True)
    items, counts = [], {}
    rng = np.random.default_rng(PICK_SEED)
    for name, folder, base, n_red in SOURCES:
        held = sorted(int(p.stem.rsplit("_", 1)[1]) for p in (folder / "scenes").glob("*.json") if int(p.stem.rsplit("_", 1)[1]) % 10 == 0)
        held = [i for i in held if (folder / "images" / f"{name}_{i:06d}.png").exists() and (folder / "masks" / f"{name}_{i:06d}.npz").exists()]
        if len(held) < PER_SOURCE:
            raise SystemExit(f"{name}: {len(held)} held-out scenes, fewer than {PER_SOURCE}")
        counts[name] = len(held)
        pick = sorted(int(held[j]) for j in rng.choice(len(held), PER_SOURCE, replace=False))
        for i in pick:
            stem = f"{name}_{i:06d}"
            scene = json.loads((folder / "scenes" / f"{stem}.json").read_text())
            cols = [o["color"] for o in scene["objects"]]
            if cols != ["red"] * n_red + ["blue"] * (3 - n_red):
                raise SystemExit(f"{stem}: colours {cols}")
            items.append({"stem": f"d37_{len(items):03d}", "source_set": name, "source_index": i, "seed": base + i,
                          "saved_version": f"r{n_red}b{3 - n_red}", "scene": str(folder / "scenes" / f"{stem}.json"),
                          "image": str(folder / "images" / f"{stem}.png"), "masks": str(folder / "masks" / f"{stem}.npz")})
    with open(d / "lists" / "scenes.jsonl", "w") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")
    print(json.dumps({"scenes": len(items), "first": items[0], "last": items[-1], "pick_seed": PICK_SEED,
                      "held_out_scenes_per_source": counts}, indent=1))


# ---------------------------------------------------------------------------------------------------------------------------------------
def strip_colour(scene):
    """The scene file with every colour field and the version's own name removed, for the across-version diff."""
    s = json.loads(json.dumps(scene))
    s.pop("d37_version", None)
    s.pop("image_filename", None)
    for o in s["objects"]:
        o.pop("color", None)
    for o in s["d37_rig"]["objects"]:
        o.pop("colour_input", None)
    return s


def diff_paths(a, b, path=""):
    if type(a) != type(b):
        return [path or "/"]
    if isinstance(a, dict):
        out = []
        for k in sorted(set(a) | set(b)):
            out += diff_paths(a.get(k), b.get(k), f"{path}/{k}") if k in a and k in b else [f"{path}/{k}"]
        return out
    if isinstance(a, list):
        if len(a) != len(b):
            return [path]
        return [p for x, y, i in zip(a, b, range(len(a))) for p in diff_paths(x, y, f"{path}[{i}]")]
    return [] if a == b else [path]


def check_scene(renders_run, item, data_lookup):
    from PIL import Image
    from scipy import ndimage
    from clevr_data import to_64
    stem = item["stem"]
    scenes = {v: json.loads(vpath(renders_run, stem, v, "scenes").read_text()) for v, _ in VERSIONS}
    masks = {v: np.load(vpath(renders_run, stem, v, "masks")) for v, _ in VERSIONS}
    imgs = {v: np.asarray(Image.open(vpath(renders_run, stem, v, "images")).convert("RGB")).astype(int) for v, _ in VERSIONS}
    ref = "r3b0"
    row = {"stem": stem, "source": f"{item['source_set']}_{item['source_index']:06d}", "saved_version": item["saved_version"]}
    # scene files: everything but colour equal across versions
    base = strip_colour(scenes[ref])
    row["scene_fields_differing_from_r3b0"] = {v: diff_paths(base, strip_colour(scenes[v])) for v, _ in VERSIONS if v != ref}
    row["colours"] = {v: [o["color"] for o in scenes[v]["objects"]] for v, _ in VERSIONS}
    row["colour_inputs"] = {v: [o["colour_input"] for o in scenes[v]["d37_rig"]["objects"]] for v, _ in VERSIONS}
    # against the saved scene
    saved = json.loads(Path(item["scene"]).read_text())
    got = scenes[ref]["objects"]
    row["objects_equal_saved"] = all(
        a["shape"] == b["shape"] and a["size"] == b["size"] and a["material"] == b["material"] and a["rotation"] == b["rotation"]
        and max(abs(float(x) - float(y)) for x, y in zip(a["3d_coords"], b["3d_coords"])) <= 1e-4
        and int(a["pixel_coords"][0]) == int(b["pixel_coords"][0]) and int(a["pixel_coords"][1]) == int(b["pixel_coords"][1])
        and abs(float(a["pixel_coords"][2]) - float(b["pixel_coords"][2])) <= 1e-4 for a, b in zip(saved["objects"], got))
    row["directions_equal_saved"] = all(max(abs(x - y) for x, y in zip(saved["directions"][k], scenes[ref]["directions"][k])) <= 1e-6
                                        for k in saved["directions"])
    # masks
    row["masks_identical_across_versions"] = all(np.array_equal(masks[v]["masks"], masks[ref]["masks"])
                                                 and np.array_equal(masks[v]["labels"], masks[ref]["labels"]) for v, _ in VERSIONS)
    sv = item["saved_version"]
    smask = np.load(item["masks"])["masks"]
    dm = np.abs(smask.astype(int) - masks[sv]["masks"].astype(int))
    row["saved_version_masks_vs_saved"] = {"entries_differing": int((dm > 0).sum()), "max_diff": int(dm.max())}
    # the saved-colour version's render against the saved picture
    simg = np.asarray(Image.open(item["image"]).convert("RGB")).astype(int)
    di = np.abs(simg - imgs[sv])
    row["saved_version_render_vs_saved_picture"] = {"pixels_differing": int((di.max(-1) > 0).sum()), "max_grey_diff": int(di.max()),
                                                    "identical": bool(di.max() == 0)}
    if data_lookup is not None:
        p64 = np.round(to_64(vpath(renders_run, stem, sv, "images")) * 255).astype(np.uint8)
        d32img = data_lookup(item["source_set"], item["source_index"])
        row["saved_version_64_equals_d32_input"] = bool(np.array_equal(p64, d32img))
    # pixels outside the objects
    labels = masks[ref]["labels"]
    floor = labels == -1
    dist = ndimage.distance_transform_edt(floor)     # distance in pixels from each floor pixel to the nearest object pixel
    out = {"floor_pixels": int(floor.sum()), "object_pixels": int((~floor).sum())}
    for v, _ in VERSIONS:
        if v == ref:
            continue
        dd = np.abs(imgs[v] - imgs[ref]).max(-1)
        diff_floor = floor & (dd > 0)
        out[f"{v}_vs_{ref}"] = {
            "floor_pixels_differing": int(diff_floor.sum()), "floor_max_grey_diff": int(dd[floor].max()),
            "floor_mean_grey_diff": round(float(dd[floor].mean()), 4),
            "floor_pixels_differing_by_more_than_2": int((floor & (dd > 2)).sum()),
            "floor_pixels_differing_by_more_than_8": int((floor & (dd > 8)).sum()),
            "distance_to_nearest_object_of_differing_floor_pixels": (
                {"median": round(float(np.median(dist[diff_floor])), 1), "max": round(float(dist[diff_floor].max()), 1)}
                if diff_floor.any() else None),
            "object_pixels_differing": int((~floor & (dd > 0)).sum())}
    row["pixels"] = out
    return row


def d32_lookup():
    import torch
    data = torch.load(ROOT / "paper1-p1ai-counter" / "data.pt", weights_only=False)
    where = {(m["set"], m["index"]): i for i, m in enumerate(data["meta"])}
    return lambda s, i: data["images"][where[(s, i)]].numpy()


def cmd_check(args):
    name = f"check-{args.name}.json"
    d = out_dir(args.run, [name])
    a, b = (int(x) for x in args.scenes.split(":"))
    items = load_items(args.run)[a:b]
    look = d32_lookup()
    rows = [check_scene(args.run, it, look) for it in items]
    tot = {"scenes": len(rows),
           "scene_files_differ_only_in_colour": sum(all(not v for v in r["scene_fields_differing_from_r3b0"].values()) for r in rows),
           "objects_equal_saved": sum(r["objects_equal_saved"] for r in rows),
           "directions_equal_saved": sum(r["directions_equal_saved"] for r in rows),
           "masks_identical_across_versions": sum(r["masks_identical_across_versions"] for r in rows),
           "saved_version_masks_equal_saved": sum(r["saved_version_masks_vs_saved"]["entries_differing"] == 0 for r in rows),
           "saved_version_render_identical_to_saved_picture": sum(r["saved_version_render_vs_saved_picture"]["identical"] for r in rows),
           "saved_version_64_equals_d32_input": sum(r.get("saved_version_64_equals_d32_input", False) for r in rows)}
    fl = [r["pixels"][k] for r in rows for k in r["pixels"] if "_vs_" in k]
    tot["floor_pixels_compared"] = int(sum(r["pixels"]["floor_pixels"] for r in rows) * 3)
    tot["floor_pixels_differing"] = int(sum(f["floor_pixels_differing"] for f in fl))
    tot["floor_pixels_differing_by_more_than_2"] = int(sum(f["floor_pixels_differing_by_more_than_2"] for f in fl))
    tot["floor_pixels_differing_by_more_than_8"] = int(sum(f["floor_pixels_differing_by_more_than_8"] for f in fl))
    tot["floor_max_grey_diff"] = int(max(f["floor_max_grey_diff"] for f in fl))
    res = {"design": "review-experiment-designs.md, 'D37: the count condition, with geometry held fixed', commit 465652b1",
           "what": "renderer check: four colour versions per scene; floor = full-size label -1 (no object visible); grey diff = largest "
                   "channel difference on 0-255; every version compared with r3b0", "totals": tot, "scenes": rows}
    (d / name).write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(tot, indent=1))
    if len(rows) <= 2:
        print(json.dumps(rows, indent=1))


# ---------------------------------------------------------------------------------------------------------------------------------------
def region_masks(m64):
    """(6, 64, 64) bool: each object's visible mask at cover >= COVER, the red and blue unions (filled per version), and the floor
    (no object covers any of the pixel)."""
    return m64.astype(np.float32) / 255.0 >= COVER, m64.max(0) == 0


def cmd_reads(args):
    import torch
    import paper1_sample as ps
    import paper1_d32_lift as d32
    from clevr_data import to_64
    begin = time.time()
    d = out_dir(args.run, ["errors.npz", "read.json"])
    items = load_items(args.renders)
    n = len(items)
    if n != 2 * PER_SOURCE:
        raise SystemExit(f"{n} scenes, expected {2 * PER_SOURCE}")
    levels = np.array(d32.NOISE_LEVELS)
    r2 = np.where((levels >= READ2_RANGE[0]) & (levels <= READ2_RANGE[1]))[0]
    experts = d32.sealed_experts()
    ps.use_edm2(args.edm2)
    nets, enc = {}, None
    for c in COLOURS:
        nets[c], enc = ps.load_net(experts[c]["path"])
    nv, nl, nd, nk = len(VERSIONS), len(levels), d32.DRAWS, len(d32.COUNTS)
    d_err = np.zeros((n, nv, 2, nk, nl, nd), np.float32)          # mean((D - x0)^2) over 3 x 64 x 64, as D32
    reg = np.full((n, nv, 2, nk, nl, nd, len(REGIONS)), np.nan, np.float32)   # the same, averaged inside each region only
    region_px = np.zeros((n, nv, len(REGIONS)), np.int32)
    ident = []
    sig = torch.tensor(levels, device=ps.DEV, dtype=torch.float32)
    for s, it in enumerate(items):
        pics = np.stack([np.round(to_64(vpath(args.renders, it["stem"], v, "images")) * 255).astype(np.uint8) for v, _ in VERSIONS])
        u8 = torch.from_numpy(pics).permute(0, 3, 1, 2)
        x0 = enc.encode_latents(u8)
        if not torch.equal(enc.decode(x0), u8):
            raise SystemExit(f"{it['stem']}: encoder round trip fails")
        x0 = x0.to(ps.DEV)
        m64 = np.load(vpath(args.renders, it["stem"], "r3b0", "masks"))["masks"]
        objm, floor = region_masks(m64)
        regs = []
        for vi, (v, n_red) in enumerate(VERSIONS):
            red = objm[:n_red].any(0) if n_red else np.zeros((64, 64), bool)
            blue = objm[n_red:].any(0) if n_red < 3 else np.zeros((64, 64), bool)
            r = np.stack([objm[0], objm[1], objm[2], red, blue, floor])
            region_px[s, vi] = r.reshape(len(REGIONS), -1).sum(1)
            regs.append(r)
        regs_t = torch.from_numpy(np.stack(regs)).to(ps.DEV).float()            # (4, 6, 64, 64)
        g = torch.Generator(device="cpu").manual_seed(DRAW_SEED_BASE + s)
        eps = torch.randn((nl, nd, 3, 64, 64), generator=g, dtype=torch.float32).to(ps.DEV)
        x = x0[:, None, None] + sig[None, :, None, None, None, None] * eps[None]   # (4, 8, 4, 3, 64, 64)
        sv = sig[None, :, None].expand(nv, nl, nd).reshape(-1)
        for c, colour in enumerate(COLOURS):
            for q, k in enumerate(d32.COUNTS):
                with torch.no_grad():
                    dn = nets[colour](x.reshape(-1, 3, 64, 64), sv, ps.one_hot(k, len(sv))).float()
                e = ((dn - x0[:, None, None].expand_as(x).reshape(-1, 3, 64, 64)) ** 2).mean(1).reshape(nv, nl, nd, 64, 64)
                d_err[s, :, c, q] = e.mean((3, 4)).cpu().numpy()
                num = torch.einsum("vldhw,vrhw->vldr", e, regs_t)
                den = regs_t.sum((2, 3))[:, None, None, :]
                reg[s, :, c, q] = torch.where(den > 0, num / den.clamp(min=1), torch.full_like(num, float("nan"))).cpu().numpy()
                if colour == "red":
                    ref = d32.denoiser_errors(nets["red"], x0[0:1], eps[None], k)[0].cpu().numpy()   # D32's own function, r3b0
                    mine = d_err[s, 0, 0, q]
                    ident.append(float(np.max(np.abs(mine - ref) / np.abs(ref))))
        if s % 20 == 0:
            print(f"[{time.strftime('%H:%M:%S')}] scene {s + 1}/{n}, {time.time() - begin:.0f} s, identity max rel {max(ident):.2e}",
                  flush=True)
    sig2 = levels.astype(np.float64) ** 2
    eps_err = (d_err.astype(np.float64) / sig2[None, None, None, None, :, None]).mean((4, 5))   # (n, 4, 2, 3)
    calls = np.array(d32.COUNTS)[eps_err.argmin(3)]                                              # (n, 4, 2)
    srt = np.sort(eps_err, 3)
    ties = int((srt[..., 0] == srt[..., 1]).sum())
    reg_eps = reg.astype(np.float64) / sig2[None, None, None, None, :, None, None]               # per-pixel epsilon error
    np.savez_compressed(d / "errors.npz", denoiser_sq_error=d_err, region_denoiser_sq_error=reg, region_pixels=region_px,
                        regions=np.array(REGIONS), versions=np.array([v for v, _ in VERSIONS]), colours=np.array(COLOURS),
                        counts=np.array(d32.COUNTS), noise_levels=levels, calls=calls, eps_error=eps_err.astype(np.float32),
                        stems=np.array([it["stem"] for it in items]))
    vidx = {v: i for i, (v, _) in enumerate(VERSIONS)}
    res = {"design": "review-experiment-designs.md, 'D37: the count condition, with geometry held fixed', commit 465652b1",
           "experts": experts, "renders": str(ROOT / args.renders), "scenes": n, "images": n * nv,
           "network_calls": int(n * nv * 2 * nk * nl * nd), "noise_levels": [round(float(v), 4) for v in levels], "draws_per_level": nd,
           "draws": f"CPU torch.Generator seeded {DRAW_SEED_BASE} + scene number; shared by the scene's 4 versions, both experts, all labels",
           "score": "D32's: epsilon-prediction squared error mean((D - x0)^2) / sigma^2 over 8 levels and 4 draws; call = argmin over k",
           "exact_ties_best_two_counts": ties,
           "identity": {"what": "r3b0 version, red expert, labels 1-3, every level and draw: this pipeline against D32's "
                                "denoiser_errors on the same image and draws", "max_relative_difference": max(ident),
                        "tolerance": IDENTITY_REL_TOL, "within_tolerance": bool(max(ident) <= IDENTITY_REL_TOL)}}
    read1 = {}
    for c, colour in enumerate(COLOURS):
        v = READ1_VERSION[colour]
        cs = calls[:, vidx[v], c]
        m = float(cs.mean())
        read1[colour] = {"version": v, "mean_call": round(m, 4), "calls_1_2_3": [int((cs == k).sum()) for k in d32.COUNTS],
                         "line": "own colour" if m <= OWN_MAX else "total" if m >= TOTAL_MIN else "mixed",
                         "by_source_set": {name: round(float(cs[[i for i, it in enumerate(items) if it["source_set"] == name]].mean()), 4)
                                           for name, *_ in SOURCES}}
    res["read1"] = {"lines": {"own colour": f"mean call <= {OWN_MAX}", "total": f">= {TOTAL_MIN}", "mixed": "between"},
                    **read1, "beside_deciding_nothing": {"constant_call_of_3": 3.0}}
    read2 = {}
    for c, colour in enumerate(COLOURS):
        v = vidx[READ1_VERSION[colour]]
        own, other = REGIONS.index(colour), REGIONS.index(COLOURS[1 - c])
        per = reg_eps[:, v, c][:, :, r2].mean((2, 3))      # (n, 3 labels, 6 regions): per scene, mean over READ2 levels and draws
        e = np.nanmean(per, 0)                              # over scenes
        ch_other = e[2, other] / e[0, other] - 1
        ch_own = e[2, own] / e[0, own] - 1
        read2[colour] = {"version": READ1_VERSION[colour], "levels": [round(float(levels[i]), 4) for i in r2],
                         "other_colour_error": {f"label_{k}": round(float(e[q, other]), 5) for q, k in enumerate(d32.COUNTS)},
                         "own_colour_error": {f"label_{k}": round(float(e[q, own]), 5) for q, k in enumerate(d32.COUNTS)},
                         "floor_error": {f"label_{k}": round(float(e[q, REGIONS.index('floor')]), 5) for q, k in enumerate(d32.COUNTS)},
                         "other_change_label3_vs_label1": round(float(ch_other), 4),
                         "own_change_label3_vs_label1": round(float(ch_own), 4),
                         "explains_other_colour_as_own": bool(ch_other <= -OTHER_DROP and abs(ch_own) < OWN_CHANGE),
                         "scenes_with_empty_region": int(np.isnan(per[:, 0, [own, other]]).any(1).sum()),
                         "deciding_nothing": {
                             "median_per_scene_other_ratio_3_over_1": round(float(np.nanmedian(per[:, 2, other] / per[:, 0, other])), 4),
                             "median_per_scene_own_ratio_3_over_1": round(float(np.nanmedian(per[:, 2, own] / per[:, 0, own])), 4),
                             "per_level_other_change": {f"{levels[i]:.3f}": round(float(
                                 np.nanmean(reg_eps[:, v, c, 2, i, :, other]) / np.nanmean(reg_eps[:, v, c, 0, i, :, other]) - 1), 4)
                                 for i in range(nl)},
                             "per_level_own_change": {f"{levels[i]:.3f}": round(float(
                                 np.nanmean(reg_eps[:, v, c, 2, i, :, own]) / np.nanmean(reg_eps[:, v, c, 0, i, :, own]) - 1), 4)
                                 for i in range(nl)}}}
    res["read2"] = {"line": f"other-colour error at label 3 <= {1 - OTHER_DROP} x label 1, and |own change| < {OWN_CHANGE}", **read2}
    table = {}
    for c, colour in enumerate(COLOURS):
        table[colour] = {}
        for v, n_red in VERSIONS:
            own_n = n_red if colour == "red" else 3 - n_red
            cs = calls[:, vidx[v], c]
            table[colour][v] = {"own_count": own_n, "mean_call": round(float(cs.mean()), 4),
                                "calls_1_2_3": [int((cs == k).sum()) for k in d32.COUNTS],
                                "share_equal_own_count": round(float((cs == own_n).mean()), 4) if own_n else None,
                                "share_equal_3": round(float((cs == 3).mean()), 4)}
    res["deciding_nothing_every_version"] = table
    res["seconds"] = round(time.time() - begin, 1)
    res["device"] = ps.device_name()
    (d / "read.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k != "experts"}, indent=1), flush=True)


# ---------------------------------------------------------------------------------------------------------------------------------------
def cmd_sheet(args):
    from PIL import Image, ImageDraw
    d = out_dir(args.run, ["sheet.png", "read.md"])
    items = load_items(args.renders)
    rd = json.loads((d / "read.json").read_text()) if (d / "read.json").exists() else None
    calls = np.load(d / "errors.npz")["calls"] if (d / "errors.npz").exists() else None
    W, H, pad, top = 320, 240, 6, 34
    sheet = Image.new("RGB", (4 * (W + pad) + pad + 150, len(SHEET_SCENES) * (H + top) + 40), "white")
    dr = ImageDraw.Draw(sheet)
    dr.text((pad, 8), "D37: each row one scene, four colour versions; outlines are the per-object visible masks (orange: object coloured "
                      "red, cyan: coloured blue); calls are each expert's lift count", fill="black")
    for row, s in enumerate(SHEET_SCENES):
        it = items[s]
        y = 40 + row * (H + top)
        dr.text((4 * (W + pad) + pad, y + top + 10), f"{it['stem']}\nfrom {it['source_set']}\nindex {it['source_index']}\n"
                                                      f"saved colours: {it['saved_version']}", fill="black")
        lab = np.load(vpath(args.renders, it["stem"], "r3b0", "masks"))["labels"]
        for col, (v, n_red) in enumerate(VERSIONS):
            img = np.asarray(Image.open(vpath(args.renders, it["stem"], v, "images")).convert("RGB")).copy()
            for i in range(3):
                m = lab == i
                inner = m.copy()
                inner[1:, :] &= m[:-1, :]; inner[:-1, :] &= m[1:, :]; inner[:, 1:] &= m[:, :-1]; inner[:, :-1] &= m[:, 1:]
                edge = m & ~inner
                img[edge] = (255, 150, 0) if i < n_red else (0, 230, 255)
            x = pad + col * (W + pad)
            sheet.paste(Image.fromarray(img), (x, y + top))
            label = f"{v}: {n_red} red, {3 - n_red} blue"
            if calls is not None:
                label += f"   calls red {calls[s, col, 0]}, blue {calls[s, col, 1]}"
            dr.text((x, y + 12), label, fill="black")
    sheet.save(d / "sheet.png")
    if rd is None:
        return
    r1, r2 = rd["read1"], rd["read2"]
    lines = ["# D37: the count condition, with geometry held fixed", "",
             "Design: `artifacts/notes/paper-1-investigation/review-experiment-designs.md`, section 'D37: the count condition, with "
             "geometry held fixed' (commit 465652b1). Code: `2-classifier-guidance/scripts/paper1/investigation/d37_colour_counts.py`. "
             f"Numbers from `read.json` beside this file; {rd['scenes']} scenes, {rd['images']} images, {rd['network_calls']:,} network calls.",
             "", "## Read 1: each expert's mean call (its lift count, 1 to 3) on the version with one object of its colour", "",
             "| expert | version | mean call | calls of 1 / 2 / 3 | code's line (own <= 1.6, total >= 2.4) |", "|---|---|---|---|---|"]
    for c in COLOURS:
        lines.append(f"| {c} | {r1[c]['version']} | {r1[c]['mean_call']} | {' / '.join(map(str, r1[c]['calls_1_2_3']))} | {r1[c]['line']} |")
    lines += ["", "Beside it, deciding nothing: the constant call of 3 has mean 3.0.", "",
              "## Read 2: epsilon-prediction error per pixel at noise 0.79 to 2.0, label 3 against label 1", "",
              "| expert | inside other colour's masks, label 1 | label 3 | change | inside own masks, label 1 | label 3 | change |",
              "|---|---|---|---|---|---|---|"]
    for c in COLOURS:
        x = r2[c]
        lines.append(f"| {c} | {x['other_colour_error']['label_1']} | {x['other_colour_error']['label_3']} | "
                     f"{x['other_change_label3_vs_label1']:+.2%} | {x['own_colour_error']['label_1']} | {x['own_colour_error']['label_3']} | "
                     f"{x['own_change_label3_vs_label1']:+.2%} |")
    lines += ["", f"Line in code: other-colour change at most -20 percent with own change within 10 percent. "
              f"Red: {r2['red']['explains_other_colour_as_own']}; blue: {r2['blue']['explains_other_colour_as_own']}.", "",
              f"Identity: largest relative difference between this pipeline and D32's `denoiser_errors` on the 3-red version, red "
              f"expert: {rd['identity']['max_relative_difference']:.2e} (tolerance {IDENTITY_REL_TOL}).", "",
              "![four scenes, four colour versions each, masks outlined](sheet.png)", ""]
    (d / "read.md").write_text("\n".join(lines))


def cmd_identity_diag(args):
    """Deciding nothing, written after the identity came out at 3.1e-3 against its 1e-3 tolerance (which stays as recorded): where
    the gap comes from. Per scene, the red expert, labels 1-3, D32's denoiser_errors (unchanged) on (a) the r3b0 picture alone
    (32 pictures per call, D32's shape for one render), twice, and (b) all four versions in one call (128 pictures, this pipeline's
    shape); each against this pipeline's errors.npz, and the red calls on r3b0 from (a) against this pipeline's."""
    import torch
    import paper1_sample as ps
    import paper1_d32_lift as d32
    from clevr_data import to_64
    d = out_dir(args.run, ["identity-diag.json"])
    items = load_items(args.renders)
    saved = np.load(d / "errors.npz")["denoiser_sq_error"]           # (n, 4, 2, 3, 8, 4)
    experts = d32.sealed_experts()
    ps.use_edm2(args.edm2)
    net, enc = ps.load_net(experts["red"]["path"])
    nl, nd = len(d32.NOISE_LEVELS), d32.DRAWS
    alone = np.zeros((len(items), 3, nl, nd), np.float32)
    again = np.zeros_like(alone)
    four = np.zeros((len(items), 4, 3, nl, nd), np.float32)
    for s, it in enumerate(items):
        pics = np.stack([np.round(to_64(vpath(args.renders, it["stem"], v, "images")) * 255).astype(np.uint8) for v, _ in VERSIONS])
        x0 = enc.encode_latents(torch.from_numpy(pics).permute(0, 3, 1, 2)).to(ps.DEV)
        g = torch.Generator(device="cpu").manual_seed(DRAW_SEED_BASE + s)
        eps = torch.randn((nl, nd, 3, 64, 64), generator=g, dtype=torch.float32).to(ps.DEV)
        for q, k in enumerate(d32.COUNTS):
            alone[s, q] = d32.denoiser_errors(net, x0[0:1], eps[None], k)[0].cpu().numpy()
            again[s, q] = d32.denoiser_errors(net, x0[0:1], eps[None], k)[0].cpu().numpy()
            four[s, :, q] = d32.denoiser_errors(net, x0, eps[None].expand(4, -1, -1, -1, -1, -1), k).cpu().numpy()
    mine = saved[:, 0, 0]
    rel = lambda a, b: float(np.max(np.abs(a.astype(np.float64) - b) / np.abs(b.astype(np.float64))))
    sig2 = np.array(d32.NOISE_LEVELS) ** 2
    call = lambda e: np.array(d32.COUNTS)[(e.astype(np.float64) / sig2[None, None, :, None]).mean((2, 3)).argmin(1)]
    res = {"what": cmd_identity_diag.__doc__, "scenes": len(items),
           "d32_alone_run1_vs_run2_max_rel": rel(alone, again),
           "d32_alone_vs_this_pipeline_max_rel": rel(mine, alone),
           "d32_four_versions_one_call_vs_this_pipeline_max_rel": rel(four[:, 0], mine),
           "d32_four_versions_one_call_vs_this_pipeline_bitwise_equal": bool(np.array_equal(four[:, 0], mine)),
           "d32_four_versions_one_call_vs_this_pipeline_all_versions_max_rel": rel(four, saved[:, :, 0]),
           "d32_alone_vs_this_pipeline_share_of_errors_beyond_1e-3": float((np.abs(mine.astype(np.float64) - alone) /
                                                                            np.abs(alone.astype(np.float64)) > IDENTITY_REL_TOL).mean()),
           "red_calls_on_r3b0_differing_d32_alone_vs_this_pipeline": int((call(alone) != call(mine)).sum())}
    (d / "identity-diag.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)
    p = sub.add_parser("lists"); p.add_argument("--run", required=True)
    p = sub.add_parser("check"); p.add_argument("--run", required=True); p.add_argument("--scenes", required=True)
    p.add_argument("--name", required=True)
    p = sub.add_parser("reads"); p.add_argument("--run", required=True); p.add_argument("--renders", required=True)
    p.add_argument("--edm2", default="/home-mscluster/mmolefe/Playground/PhD/projective-composition/reference/edm2")
    p = sub.add_parser("identity-diag"); p.add_argument("--run", required=True); p.add_argument("--renders", required=True)
    p.add_argument("--edm2", default="/home-mscluster/mmolefe/Playground/PhD/projective-composition/reference/edm2")
    p = sub.add_parser("sheet"); p.add_argument("--run", required=True); p.add_argument("--renders", required=True)
    args = ap.parse_args(argv)
    {"lists": cmd_lists, "check": cmd_check, "reads": cmd_reads, "identity-diag": cmd_identity_diag, "sheet": cmd_sheet}[args.stage](args)


if __name__ == "__main__":
    main()
