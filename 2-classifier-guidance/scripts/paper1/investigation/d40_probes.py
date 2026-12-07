#!/usr/bin/env python3
"""Paper 1, D40: does an expert know which objects are its own (linear probes). The design and its lines are in
artifacts/notes/paper-1-investigation/review-experiment-designs.md, section 'D40: does an expert know which objects are its own (linear
probes)', and the paragraph 'D40, one more read: do the two experts see objects alike' (design commit 465652b1, approved 2026-12-07).
Nothing here changes the design; every choice it leaves open is fixed below, in this file, before any number exists.

The images. D37's renders (paper1-d37-renders; d37_recolour_render.py and d37_colour_counts.py, commits d1bc95bf and 200cd19d): 200
three-object scenes, each in four colour versions with geometry held fixed, r3b0 (3 red), r2b1, r1b2, r0b3 (3 blue): 800 images,
image i = 4 * scene + version index. Encoded as D37 encodes them (clevr_data.to_64 Lanczos to 64 x 64, uint8, the experts'
StandardRGBEncoder: pixel / 127.5 - 1, round trip checked). Every one of the 200 scenes has 3 visible objects (each object's 64-pixel
visible mask has at least one pixel at cover >= 0.5; checked on the host 2026-12-07, and again by this file).

The noise. Levels LEVEL_INDEX of D32's NOISE_LEVELS (0.2 * 25 ** (i / 7)): i = 2, 4, 6, sigma 0.5017, 1.2585, 3.1569 (the design's
0.5, 1.26 and 3.16). Fixed draws: D37's own, so this pipeline can be checked against D37's saved errors: scene s's unit Gaussian set is
torch.randn((8, 4, 3, 64, 64)) from a CPU torch.Generator seeded D37_DRAW_SEED_BASE + s (37,000,000 + s; none in 90,000 to 91,999),
and D40 uses draw DRAW_INDEX (0) at each of the three levels, the same for the scene's four versions. x = x0 + sigma * eps.

Batch size. D37's identity found that the fp16 network's outputs move slightly with batch shape. Every network call here is on
BATCH (32) images: scenes 8b to 8b + 7, each with its four versions in VERSIONS order, at one noise level. 25 batches per level.

What is read (features), every network in eval mode with no gradients:
  The red expert (sealed recipe's expert_red, sha256 checked), told label LABEL (1: the one-hot with its one at position 0), and the
  same for the blue expert (for the correspondence read). Its UNet is EDM2's (model_channels 128, channel_mult 1,2,3,4, 3 blocks per
  resolution); three forward hooks read block outputs, each 512 channels at 8 x 8, fp16 as the network computes them:
    enc_end     net.unet.enc['8x8_block2'] output: the last encoder block
    bottleneck  net.unet.dec['8x8_in1'] output: the second of the two middle blocks (8x8_in0 with attention, 8x8_in1), before any
                skip connection joins
    dec_start   net.unet.dec['8x8_block0'] output: the first decoder block, the one that joins the encoder end's skip
  The correction: D13's network (sealed recipe's correction_with_layout_fine_tune, paper1-d11-layout/interaction-final.pt, sha256
  checked) as paper1_d11_layout.load_layout builds it, a LayoutNet. Its last hidden layer is the input of InteractionNet.conv_out (the
  output of the last decoder block dec[1], 192 channels at 64 x 64), read by a forward pre-hook on conv_out, as D35 recorded it
  (paper1_d35_where.HIDDEN_LAYER). Stored fp16 (D35 stored it fp16 too).
  How the correction is called, and why it cannot be exactly D13's sampler call. D13 calls it inside its sampler as
  paper1_interaction.interaction_denoiser does: delta(x, sigma, count k, D_red(x, sigma, k), D_blue(x, sigma, k), D_empty(x, sigma)),
  with the layout of a training scene of count k (k red and k blue) held on the network, two applications at steps 0 to 15, and
  autoguided expert guesses at steps 23 to 31. D37's images have unequal colour counts (no training scene of D11 has them) and no
  sampler step, so D40 calls the network once (the first application, the one D35 recorded) on each noisy image with the same
  operations: count LABEL (1), the three experts' plain guesses at x with red and blue told LABEL and the empty-scene expert (sealed
  expert_empty, sha256 checked) unconditioned, and the image's own layout, built by paper1_centre_maps.py's rule from its own masks
  (centre = mean row and column of the object's visible pixels at cover >= COVER; each colour's map the maximum over its objects of a
  Gaussian bump of BLOB = 1.5 pixels with peak 1; red objects are objects 0 .. n_red - 1, D37's colouring). This is the layout D11
  was trained with (each scene's own maps). Because that layout's red channel holds one bump per red object, the red count is in the
  correction's input directly; so the correction is also read with the layout withheld (net.layout = None, the path D11 trained on 3
  scenes in 10), deciding nothing.
  The noisy picture x itself (float32), for the picture control.
  Random-weight controls ("the same network with random weights"):
    red expert   EDM2's Precond built from the red expert's own constructor arguments (type(net)(*init_args, **init_kwargs)) after
                 torch.manual_seed(RANDOM_EXPERT_SEED): EDM2's own initialisation (unit Gaussian convolution weights, zero gains)
    correction   a LayoutNet of the same width built after torch.manual_seed(RANDOM_CORRECTION_SEED), its zero-initialised
                 layout_in and conv_out then redrawn with PyTorch's default Conv2d initialisation (reset_parameters), so the layout
                 reaches the random network as it reaches the trained one. Called exactly as the trained correction (same expert
                 guesses, layout given and withheld).

The labels.
  red_count_1to3   the version's red objects, 3, 2 or 1 (versions r3b0, r2b1, r1b2: 600 images, 200 per class). The registered
                   probe. How 0 is handled: the r0b3 version (0 red) is left out of this probe, which keeps the design's classes 1
                   to 3; chance is 1/3.
  red_count_0to3   the same with r0b3 kept as class 0 (800 images, 4 classes, chance 1/4). Reported beside, deciding nothing.
  total_capped_3   the visible objects capped at 3. On D37's renders every image has 3 visible objects, so the label has one value
                   and no probe can be fitted; it is reported as not readable on these images, with the class counts.
  pixel map        per position, floor, red or blue. At 64 x 64: each pixel's plurality among floor cover (1 minus the objects'
                   covers, from D37's 64-pixel visible masks) and each object's cover, the object's colour by version. At 8 x 8
                   (the expert layers' grid): each 8 x 8 block's plurality of those 64-pixel labels, ties to floor, then red. All
                   800 images. Read as balanced accuracy (mean over the three classes of the share of that class's positions called
                   right), since the floor holds most positions; chance 1/3; plain accuracy beside.

The probe, one rule for every feature set. A linear ridge classifier: each feature z-scored with the fitting rows' own mean and
standard deviation (a feature constant on them is zero), one-hot targets centred, weights W = argmin |Z W - Y|^2 + lambda |W|^2,
the call is the class with the largest output. lambda = a * (number of fitting rows), a from A_GRID (1e-4 to 1e3), chosen by 5-fold
cross-validation over the training scenes (folds by scene, from numpy default_rng(FOLD_SEED)), by pooled validation accuracy
(balanced accuracy for the pixel map); ties to the larger a. Then fitted on all training scenes and read once on the held-out scenes.
  Count probes read an 8 x 8 grid: the expert layers as they are (512 x 8 x 8 = 32,768 values), the correction's hidden layer
      averaged over 8 x 8 pixel blocks (192 x 8 x 8 = 12,288), the noisy picture averaged over 8 x 8 blocks (3 x 8 x 8 = 192). Fitted
      in kernel form (Z Z^T), the same estimator.
  Pixel probes read one position's channels: an expert layer at its 8 x 8 grid with the noisy picture averaged to 8 x 8 as its
      picture control; the correction at 64 x 64 with the noisy picture itself (3 values per pixel) as its picture control.
The split. Scenes, never pixels or noise levels: numpy default_rng(SPLIT_SEED).permutation(200), the first TRAIN_SCENES (160) to
train (cross-validation inside them), the other 40 held out; all four versions of a scene, every pixel and all three noise levels on
the same side. Each noise level is its own probe, fitted and read at that level.
Controls, per probe, layer and noise level: the same probe on the noisy picture at the layer's grid, and on the same layer of the
same network with random weights. 'The better control' is the higher held-out accuracy of the two.

The lines, fixed here before any number (the design's):
  The decision read is the red_count_1to3 probe on the red expert's bottleneck at sigma 1.2585, held-out accuracy acc, against the
  better control's accuracy ctl at the same level.
    knows but does not use    acc >= KNOWS_ACC_MIN (0.80) and acc - ctl >= KNOWS_MARGIN (0.15)
    does not represent it     |acc - ctl| <= NOT_REPRESENTED_WITHIN (0.05)
    inconclusive              otherwise
  The design's prediction: knows but does not use.
Correspondence between the experts (reported, deciding nothing): linear centred kernel alignment (CKA, 0 to 1) between the red and the
blue expert's bottleneck features, every one of the 800 images flattened (512 x 8 x 8), per noise level; against the red expert with
random weights: CKA(red, random red) and CKA(blue, random red).
Wiring check (this file's, not the design's): the red expert's guess at label 1 here, mean((D - x0)^2) over 3 x 64 x 64 per image,
against D37's saved errors.npz (denoiser_sq_error[scene, version, red, label 1, level, draw 0]) on the same image and draw: largest
relative difference at most WIRING_REL_TOL (1e-2; D37 measured 3.1e-3 between batch shapes). probe refuses to run if it failed.

  python d40_probes.py selftest                     CPU, synthetic: the probe's two fitting forms agree and the per-scene sums
                                                    reproduce a direct fit
  python d40_probes.py extract --run paper1-d40-probes      GPU: features/, extract.json
  python d40_probes.py probe   --run paper1-d40-probes      CPU: read.json, read.md, d40-probes.png
Outputs go to /datasets/mmolefe/poe_repair_min/paper1/<run>/; no existing file is overwritten.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent.parent / "method_search"))

ROOT = Path("/datasets/mmolefe/poe_repair_min/paper1")
RENDERS = "paper1-d37-renders"
D37_READS = "paper1-d37-reads"
RECIPE = HERE.parent / "paper1-sealed-recipe.json"
EDM2 = "/home-mscluster/mmolefe/Playground/PhD/projective-composition/reference/edm2"
# ---- fixed before any number ----------------------------------------------------------------------------------------------------
VERSIONS = (("r3b0", 3), ("r2b1", 2), ("r1b2", 1), ("r0b3", 0))     # (version, red objects); objects 0 .. n_red - 1 are red
N_SCENES = 200
LEVEL_INDEX = (2, 4, 6)                   # D32's NOISE_LEVELS[i]: 0.5017, 1.2585, 3.1569
D37_DRAW_SEED_BASE = 37_000_000           # D37's draws: scene s from D37_DRAW_SEED_BASE + s, shape (8 levels, 4 draws, 3, 64, 64)
DRAW_INDEX = 0                            # D40 uses D37's draw 0 at each level
BATCH = 32                                # every network call: 8 scenes x 4 versions, one noise level
LABEL = 1                                 # the experts' count label, and the correction's count
SPLIT_SEED = 40_001
TRAIN_SCENES = 160
FOLDS = 5
FOLD_SEED = 40_002
A_GRID = tuple(float(10.0 ** e) for e in range(-4, 4))
RANDOM_EXPERT_SEED = 40_003
RANDOM_CORRECTION_SEED = 40_004
COVER = 0.5
BLOB = 1.5
GRID = 8                                  # count probes read an 8 x 8 grid; expert layers are 8 x 8
WIRING_REL_TOL = 1e-2
KNOWS_ACC_MIN = 0.80
KNOWS_MARGIN = 0.15
NOT_REPRESENTED_WITHIN = 0.05
DECISION = {"probe": "red_count_1to3", "layer": "bottleneck", "level_index": 4}
PREDICTION = ("knows but does not use: colour is visible in the input, and the expert's count condition, trained only on scenes "
              "where its count was the total, has no reason to read it")
EXPERT_LAYERS = (("enc_end", "enc", "8x8_block2"), ("bottleneck", "dec", "8x8_in1"), ("dec_start", "dec", "8x8_block0"))
CORRECTION_LAYER = "InteractionNet.conv_out input = output of dec[1], the last decoder block (192 x 64 x 64), first application"
# -----------------------------------------------------------------------------------------------------------------------------------
assert not any(90_000 <= D37_DRAW_SEED_BASE + s <= 91_999 for s in range(N_SCENES))
assert BATCH % len(VERSIONS) == 0 and N_SCENES % (BATCH // len(VERSIONS)) == 0
NOISE_LEVELS = [0.2 * 25.0 ** (i / 7) for i in range(8)]    # D32's, recomputed; extract checks it equals paper1_d32_lift's
LEVELS = [NOISE_LEVELS[i] for i in LEVEL_INDEX]
N_IMAGES = N_SCENES * len(VERSIONS)
CLASSES_PIXEL = ("floor", "red", "blue")
# feature files: features/<name>-L<level index>.npy
EXPERT_SETS = [f"{who}_{layer}" for who in ("red", "blue", "randred") for layer, _, _ in EXPERT_LAYERS]
CORRECTION_SETS = ("corr_given", "corr_withheld", "randcorr_given", "randcorr_withheld")
# the layers the probes read: (name, trained set, random-weight set, grid of its pixel probe)
PROBE_LAYERS = (("enc_end", "red_enc_end", "randred_enc_end", 8),
                ("bottleneck", "red_bottleneck", "randred_bottleneck", 8),
                ("dec_start", "red_dec_start", "randred_dec_start", 8),
                ("correction, layout given", "corr_given", "randcorr_given", 64),
                ("correction, layout withheld", "corr_withheld", "randcorr_withheld", 64))


def out_dir(run, fresh):
    d = ROOT / run
    d.mkdir(parents=True, exist_ok=True)
    for f in fresh:
        if (d / f).exists():
            raise SystemExit(f"{d / f} exists; refusing to overwrite")
    return d


def load_items():
    with open(ROOT / RENDERS / "lists" / "scenes.jsonl") as f:
        items = [json.loads(line) for line in f if line.strip()]
    if len(items) != N_SCENES:
        raise SystemExit(f"{len(items)} scenes in {RENDERS}, expected {N_SCENES}")
    return items


def vpath(stem, version, kind):
    ext = {"images": "png", "scenes": "json", "masks": "npz"}[kind]
    return ROOT / RENDERS / "renders" / kind / f"{stem}-{version}.{ext}"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def sealed(name):
    entry = json.loads(RECIPE.read_text())["checkpoints"][name]
    got = sha256(entry["path"])
    if got != entry["sha256"]:
        raise SystemExit(f"{name} {entry['path']} sha256 {got} != sealed {entry['sha256']}")
    return entry


def split():
    """(train scenes, held-out scenes, fold of each training scene)."""
    perm = np.random.default_rng(SPLIT_SEED).permutation(N_SCENES)
    train, test = np.sort(perm[:TRAIN_SCENES]), np.sort(perm[TRAIN_SCENES:])
    fold_order = np.random.default_rng(FOLD_SEED).permutation(len(train))
    fold = np.empty(N_SCENES, np.int64)
    fold[:] = -1
    fold[train[fold_order]] = np.arange(len(train)) % FOLDS
    return train, test, fold


# ---------------------------------------------------------------------------------------------------------------------------------------
# labels and layouts, from D37's 64-pixel visible masks (identical across a scene's four versions, D37's check)


def scene_masks(stem):
    m = np.load(vpath(stem, "r3b0", "masks"))["masks"].astype(np.float32) / 255.0      # (3, 64, 64) cover
    if m.shape != (3, 64, 64):
        raise SystemExit(f"{stem}: masks {m.shape}")
    return m


def labels_and_layouts(items):
    """Per image: red count, visible total, 64 x 64 and 8 x 8 pixel labels (0 floor, 1 red, 2 blue), and the (2, 64, 64) layout."""
    yy, xx = np.mgrid[0:64, 0:64]
    red = np.zeros(N_IMAGES, np.int64)
    visible = np.zeros(N_IMAGES, np.int64)
    pix64 = np.zeros((N_IMAGES, 64, 64), np.int64)
    pix8 = np.zeros((N_IMAGES, GRID, GRID), np.int64)
    layout = np.zeros((N_IMAGES, 2, 64, 64), np.float32)
    for s, it in enumerate(items):
        cover = scene_masks(it["stem"])
        seen = cover >= COVER
        floor = np.clip(1.0 - cover.sum(0), 0.0, 1.0)
        owner = np.argmax(np.concatenate([floor[None], cover]), 0) - 1                    # -1 floor, else object index
        bumps = []
        for j in range(3):
            if seen[j].any():
                cy, cx = np.argwhere(seen[j]).mean(0)
                bumps.append(np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * BLOB ** 2)))
            else:
                bumps.append(None)
        for v, (_, n_red) in enumerate(VERSIONS):
            i = 4 * s + v
            red[i] = n_red
            visible[i] = int(seen.reshape(3, -1).any(1).sum())
            colour = np.array([1 if j < n_red else 2 for j in range(3)])
            lab = np.where(owner < 0, 0, colour[np.clip(owner, 0, 2)])
            pix64[i] = lab
            blocks = lab.reshape(GRID, 64 // GRID, GRID, 64 // GRID).transpose(0, 2, 1, 3).reshape(GRID, GRID, -1)
            counts = np.stack([(blocks == c).sum(-1) for c in range(3)], -1)
            pix8[i] = np.argmax(counts, -1)                                                 # ties to floor, then red
            for j in range(3):
                if bumps[j] is not None:
                    c = 0 if j < n_red else 1
                    layout[i, c] = np.maximum(layout[i, c], bumps[j])
    return {"red": red, "visible": visible, "pix64": pix64, "pix8": pix8, "layout": layout}


# ---------------------------------------------------------------------------------------------------------------------------------------
# extract (GPU)


def cmd_extract(args):
    import torch
    import paper1_sample as ps
    import paper1_d32_lift as d32
    import paper1_interaction as pi
    import paper1_d11_layout as pdl
    from clevr_data import to_64
    begin = time.time()
    d = out_dir(args.run, ["extract.json"])
    fdir = d / "features"
    if fdir.exists() and any(fdir.iterdir()):
        raise SystemExit(f"{fdir} holds files; never overwrite")
    fdir.mkdir(exist_ok=True)
    if not np.allclose(NOISE_LEVELS, d32.NOISE_LEVELS, rtol=0, atol=1e-12):
        raise SystemExit("NOISE_LEVELS differ from paper1_d32_lift's")
    items = load_items()
    lab = labels_and_layouts(items)
    ps.use_edm2(args.edm2)
    experts = d32.sealed_experts()
    empty_entry = sealed("expert_empty")
    corr_entry = sealed("correction_with_layout_fine_tune")
    nets = {}
    for c in ("red", "blue"):
        nets[c], enc = ps.load_net(experts[c]["path"])
    nets["empty"], _ = ps.load_net(empty_entry["path"])
    torch.manual_seed(RANDOM_EXPERT_SEED)
    base = nets["red"]
    nets["randred"] = type(base)(*base.init_args, **base.init_kwargs).to(ps.DEV).eval().requires_grad_(False)
    corr, record = pdl.load_layout(corr_entry["path"])
    if not record.get("layout_in_trained"):
        raise SystemExit("the D13 correction checkpoint has no trained layout_in")
    torch.manual_seed(RANDOM_CORRECTION_SEED)
    rcorr = pdl.LayoutNet(record["width"], record.get("groups", pi.GROUPS))
    rcorr.layout_in.reset_parameters()
    rcorr.conv_out.reset_parameters()
    rcorr = rcorr.to(pi.DEV).eval().requires_grad_(False)

    grabbed = {}
    hooks = []
    for who in ("red", "blue", "randred"):
        unet = nets[who].unet
        for layer, part, key in EXPERT_LAYERS:
            mod = getattr(unet, part)[key]
            if mod.out_channels != 512:
                raise SystemExit(f"{who} {part}[{key}] has {mod.out_channels} channels")
            hooks.append(mod.register_forward_hook(
                lambda m, i, o, name=f"{who}_{layer}": grabbed.__setitem__(name, o.detach())))
    for net, name in ((corr, "corr"), (rcorr, "randcorr")):
        hooks.append(net.conv_out.register_forward_pre_hook(lambda m, i, name=name: grabbed.__setitem__(name, i[0].detach())))

    shapes = {**{n: (N_IMAGES, 512, 8, 8) for n in EXPERT_SETS}, **{n: (N_IMAGES, 192, 64, 64) for n in CORRECTION_SETS}}
    files = {}
    for li in LEVEL_INDEX:
        for n, shp in shapes.items():
            files[(n, li)] = np.lib.format.open_memmap(fdir / f"{n}-L{li}.npy", mode="w+", dtype=np.float16, shape=shp)
        files[("noisy", li)] = np.lib.format.open_memmap(fdir / f"noisy-L{li}.npy", mode="w+", dtype=np.float32,
                                                         shape=(N_IMAGES, 3, 64, 64))
    np.savez_compressed(fdir / "labels.npz", **lab, stems=np.array([it["stem"] for it in items]),
                        versions=np.array([v for v, _ in VERSIONS]))

    d37 = np.load(ROOT / D37_READS / "errors.npz")
    if list(d37["versions"]) != [v for v, _ in VERSIONS] or list(d37["colours"])[0] != "red" or int(d37["counts"][0]) != LABEL:
        raise SystemExit("D37's errors.npz is not ordered as expected")
    d37_err = d37["denoiser_sq_error"]                     # (200, 4, 2, 3, 8, 4)
    wiring = []
    n_per = BATCH // len(VERSIONS)
    layout_t = torch.from_numpy(lab["layout"])
    label = lambda n: ps.one_hot(LABEL, n)
    for b in range(N_SCENES // n_per):
        scenes = range(b * n_per, (b + 1) * n_per)
        pics = np.stack([np.round(to_64(vpath(items[s]["stem"], v, "images")) * 255).astype(np.uint8)
                         for s in scenes for v, _ in VERSIONS])
        u8 = torch.from_numpy(pics).permute(0, 3, 1, 2)
        x0 = enc.encode_latents(u8)
        if not torch.equal(enc.decode(x0), u8):
            raise SystemExit(f"batch {b}: encoder round trip fails")
        x0 = x0.to(ps.DEV).float()
        draws = []
        for s in scenes:
            g = torch.Generator(device="cpu").manual_seed(D37_DRAW_SEED_BASE + s)
            draws.append(torch.randn((8, 4, 3, 64, 64), generator=g, dtype=torch.float32))
        rows = slice(b * BATCH, (b + 1) * BATCH)
        lay = layout_t[rows].to(pi.DEV)
        for li in LEVEL_INDEX:
            eps = torch.stack([draws[k][li, DRAW_INDEX] for k in range(n_per) for _ in VERSIONS]).to(ps.DEV)
            sigma = NOISE_LEVELS[li]
            x = x0 + sigma * eps
            sv = torch.full((BATCH,), sigma, device=ps.DEV, dtype=torch.float32)
            grabbed.clear()
            with torch.no_grad():
                d_r = nets["red"](x, sv, label(BATCH))
                d_b = nets["blue"](x, sv, label(BATCH))
                d_e = nets["empty"](x, sv, None)
                nets["randred"](x, sv, label(BATCH))
                count = torch.full((BATCH,), LABEL, device=pi.DEV)
                for net, tag in ((corr, "corr"), (rcorr, "randcorr")):
                    for given, name in ((lay, f"{tag}_given"), (None, f"{tag}_withheld")):
                        with pdl.conditioned(net, given):
                            net(x, sv, count, d_r, d_b, d_e)
                        grabbed[name] = grabbed.pop(tag)
            for n in shapes:
                files[(n, li)][rows] = grabbed[n].float().cpu().numpy().astype(np.float16)
            files[("noisy", li)][rows] = x.float().cpu().numpy()
            err = ((d_r.float() - x0) ** 2).mean((1, 2, 3)).cpu().numpy()
            ref = np.array([d37_err[s, v, 0, 0, li, DRAW_INDEX] for s in scenes for v in range(len(VERSIONS))], np.float64)
            wiring.append(float(np.max(np.abs(err - ref) / np.abs(ref))))
        if b % 5 == 0:
            print(f"[{time.strftime('%H:%M:%S')}] batch {b + 1}/{N_SCENES // n_per}, {time.time() - begin:.0f} s, "
                  f"wiring max rel {max(wiring):.2e}", flush=True)
    for h in hooks:
        h.remove()
    nonfinite = {}
    for key, arr in files.items():
        arr.flush()
        nonfinite[f"{key[0]}-L{key[1]}"] = int(sum((~np.isfinite(np.asarray(arr[i:i + BATCH], np.float32))).sum()
                                                   for i in range(0, N_IMAGES, BATCH)))
    res = {"design": "review-experiment-designs.md, 'D40: does an expert know which objects are its own (linear probes)', "
                     "commit 465652b1",
           "renders": str(ROOT / RENDERS), "scenes": N_SCENES, "images": N_IMAGES,
           "noise_levels": {f"L{i}": NOISE_LEVELS[i] for i in LEVEL_INDEX},
           "draws": f"D37's: CPU torch.Generator seeded {D37_DRAW_SEED_BASE} + scene, (8, 4, 3, 64, 64), draw {DRAW_INDEX} at each "
                    "level, shared by the scene's four versions",
           "batch": f"{BATCH} images per call (8 scenes x 4 versions), every network",
           "experts": experts, "expert_empty": empty_entry, "correction": corr_entry,
           "correction_record": {k: (v if isinstance(v, (int, float, str, bool, type(None))) else str(v)) for k, v in record.items()},
           "expert_layers": {layer: f"net.unet.{part}['{key}'] output, 512 x 8 x 8" for layer, part, key in EXPERT_LAYERS},
           "correction_layer": CORRECTION_LAYER,
           "correction_call": f"one application; count {LABEL}; D_red, D_blue told label {LABEL}; D_empty unconditioned; layout given "
                              "(the image's own centre maps) or withheld (None)",
           "random_weights": {"red expert": f"type(net)(*init_args, **init_kwargs) after torch.manual_seed({RANDOM_EXPERT_SEED})",
                              "correction": f"LayoutNet after torch.manual_seed({RANDOM_CORRECTION_SEED}), layout_in and conv_out "
                                            "reset_parameters()"},
           "wiring": {"what": "red expert, label 1: mean((D - x0)^2) per image against D37's errors.npz on the same image and draw",
                      "max_relative_difference": max(wiring), "tolerance": WIRING_REL_TOL,
                      "within_tolerance": bool(max(wiring) <= WIRING_REL_TOL)},
           "nonfinite_values": nonfinite,
           "visible_objects_per_image": {str(k): int((lab["visible"] == k).sum()) for k in range(4)},
           "seconds": round(time.time() - begin, 1), "device": ps.device_name()}
    (d / "extract.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k not in ("experts", "correction_record")}, indent=1), flush=True)
    if not res["wiring"]["within_tolerance"] or any(nonfinite.values()):
        raise SystemExit("wiring check failed or non-finite features; probe will refuse")


# ---------------------------------------------------------------------------------------------------------------------------------------
# the probe


def onehot(y, classes):
    return (y[:, None] == np.asarray(classes)[None, :]).astype(np.float64)


def kernel_ridge_all(Xtr, Ytr, Xte, a_grid):
    """Ridge classifier in kernel form for every a: z-score with Xtr's statistics, centred one-hot targets, lambda = a * n.
    Returns the (len(a_grid), n_te, classes) outputs."""
    mu = Xtr.mean(0)
    sd = Xtr.std(0)
    sd[sd < 1e-8] = np.inf
    Ztr = (Xtr - mu) / sd
    Zte = (Xte - mu) / sd
    ybar = Ytr.mean(0)
    K = Ztr @ Ztr.T
    Kte = Zte @ Ztr.T
    lam_e, Q = np.linalg.eigh(K)
    QtY = Q.T @ (Ytr - ybar)
    n = len(Xtr)
    out = []
    for a in a_grid:
        alpha = Q @ (QtY / (lam_e + a * n)[:, None])
        out.append(Kte @ alpha + ybar)
    return np.stack(out)


def balanced(y, pred, classes):
    rec = [float((pred[y == c] == c).mean()) for c in classes if (y == c).any()]
    return float(np.mean(rec))


def count_probe(X, y, scene, classes, train, test, fold):
    """Grouped 5-fold choice of a on the training scenes, then one fit on all of them read on the held-out scenes."""
    X = X.astype(np.float64)
    tr = np.isin(scene, train)
    te = np.isin(scene, test)
    correct = np.zeros(len(A_GRID))
    total = 0
    for f in range(FOLDS):
        fit = tr & (fold[scene] != f)
        val = tr & (fold[scene] == f)
        out = kernel_ridge_all(X[fit], onehot(y[fit], classes), X[val], A_GRID)
        pred = np.asarray(classes)[out.argmax(-1)]
        correct += (pred == y[val][None]).sum(1)
        total += int(val.sum())
    cv = correct / total
    best = max(range(len(A_GRID)), key=lambda j: (cv[j], j))          # ties to the larger a
    out = kernel_ridge_all(X[tr], onehot(y[tr], classes), X[te], [A_GRID[best]])[0]
    pred = np.asarray(classes)[out.argmax(-1)]
    conf = [[int(((y[te] == t) & (pred == p)).sum()) for p in classes] for t in classes]
    return {"held_out_accuracy": round(float((pred == y[te]).mean()), 4), "a": A_GRID[best],
            "cv_accuracy": round(float(cv[best]), 4), "n_train": int(tr.sum()), "n_held_out": int(te.sum()),
            "confusion_rows_true_cols_called": conf}


class SceneSums:
    """Per scene sums for the pixel probe in primal form: n, sum x, sum x x^T, sum x y^T, sum y (x with the channels of one position,
    y the one-hot class)."""

    def __init__(self, n_scenes, c, k):
        self.n = np.zeros(n_scenes)
        self.sx = np.zeros((n_scenes, c))
        self.sxx = np.zeros((n_scenes, c, c))
        self.sxy = np.zeros((n_scenes, c, k))
        self.sy = np.zeros((n_scenes, k))

    def add(self, s, X, Y):
        self.n[s] += len(X)
        self.sx[s] += X.sum(0)
        self.sxx[s] += X.T @ X
        self.sxy[s] += X.T @ Y
        self.sy[s] += Y.sum(0)

    def fit(self, scenes, a_grid):
        """(mu, sd, [W per a], ybar) from the scenes' rows: z-scored ridge, lambda = a * n."""
        n = self.n[scenes].sum()
        mu = self.sx[scenes].sum(0) / n
        ybar = self.sy[scenes].sum(0) / n
        cov = self.sxx[scenes].sum(0) / n - np.outer(mu, mu)
        sd = np.sqrt(np.clip(np.diag(cov), 0, None))
        ok = sd > 1e-8
        sd_safe = np.where(ok, sd, 1.0)
        ztz = n * cov / np.outer(sd_safe, sd_safe)
        zty = (self.sxy[scenes].sum(0) - n * np.outer(mu, ybar)) / sd_safe[:, None]
        ztz[~ok, :] = 0
        ztz[:, ~ok] = 0
        zty[~ok] = 0
        lam_e, Q = np.linalg.eigh(ztz)
        QtY = Q.T @ zty
        Ws = [Q @ (QtY / (lam_e + a * n)[:, None]) for a in a_grid]
        return mu, sd_safe, Ws, ybar


def pixel_rows(feat, s, grid):
    """(4 * grid * grid, channels) float64 rows of scene s's four images, positions in row-major order."""
    x = np.asarray(feat[4 * s:4 * s + 4], dtype=np.float64)
    if x.shape[-1] != grid:
        f = x.shape[-1] // grid
        x = x.reshape(4, x.shape[1], grid, f, grid, f).mean((3, 5))
    return x.transpose(0, 2, 3, 1).reshape(-1, x.shape[1])


def pixel_probe(feat, labels, grid, train, test, fold):
    k = len(CLASSES_PIXEL)
    classes = list(range(k))
    sums = SceneSums(N_SCENES, feat.shape[1], k)
    for s in range(N_SCENES):
        sums.add(s, pixel_rows(feat, s, grid), onehot(labels[4 * s:4 * s + 4].reshape(-1), classes))
    conf_cv = np.zeros((len(A_GRID), k, k))
    fits = {f: sums.fit(train[fold[train] != f], A_GRID) for f in range(FOLDS)}
    for s in train:
        mu, sd, Ws, ybar = fits[fold[s]]
        z = (pixel_rows(feat, s, grid) - mu) / sd
        y = labels[4 * s:4 * s + 4].reshape(-1)
        for j, W in enumerate(Ws):
            p = (z @ W + ybar).argmax(1)
            np.add.at(conf_cv[j], (y, p), 1)
    bal_cv = [float(np.mean([c[t, t] / c[t].sum() for t in classes if c[t].sum() > 0])) for c in conf_cv]
    best = max(range(len(A_GRID)), key=lambda j: (bal_cv[j], j))
    mu, sd, Ws, ybar = sums.fit(train, [A_GRID[best]])
    conf = np.zeros((k, k), np.int64)
    for s in test:
        z = (pixel_rows(feat, s, grid) - mu) / sd
        y = labels[4 * s:4 * s + 4].reshape(-1)
        np.add.at(conf, (y, (z @ Ws[0] + ybar).argmax(1)), 1)
    bal = float(np.mean([conf[t, t] / conf[t].sum() for t in classes if conf[t].sum() > 0]))
    return {"held_out_balanced_accuracy": round(bal, 4), "held_out_accuracy": round(float(np.trace(conf) / conf.sum()), 4),
            "a": A_GRID[best], "cv_balanced_accuracy": round(bal_cv[best], 4), "grid": grid,
            "positions_held_out": int(conf.sum()), "confusion_rows_true_cols_called_floor_red_blue": conf.tolist()}


def grid_flat(feat, grid=GRID, chunk=BATCH):
    """(N, channels * grid * grid) float32: the feature map averaged over blocks to grid x grid, flattened."""
    out = []
    for i in range(0, len(feat), chunk):
        x = np.asarray(feat[i:i + chunk], dtype=np.float32)
        if x.shape[-1] != grid:
            f = x.shape[-1] // grid
            x = x.reshape(len(x), x.shape[1], grid, f, grid, f).mean((3, 5))
        out.append(x.reshape(len(x), -1))
    return np.concatenate(out)


def linear_cka(X, Y):
    X = X.astype(np.float64)
    Y = Y.astype(np.float64)
    X = X - X.mean(0)
    Y = Y - Y.mean(0)
    K, L = X @ X.T, Y @ Y.T
    return float((K * L).sum() / np.sqrt((K * K).sum() * (L * L).sum()))


def cmd_probe(args):
    begin = time.time()
    d = out_dir(args.run, ["read.json", "read.md", "d40-probes.png"])
    ex = json.loads((d / "extract.json").read_text())
    if not ex["wiring"]["within_tolerance"] or any(ex["nonfinite_values"].values()):
        raise SystemExit("extract.json's wiring check failed or features are non-finite; no probe is read")
    fdir = d / "features"
    lab = np.load(fdir / "labels.npz")
    train, test, fold = split()
    scene = np.arange(N_IMAGES) // 4
    feats = lambda n, li: np.load(fdir / f"{n}-L{li}.npy", mmap_mode="r")
    red, visible = lab["red"], lab["visible"]
    keep = red >= 1
    totals = np.minimum(visible, 3)
    res = {"design": ex["design"], "extract": "extract.json beside this file", "split_seed": SPLIT_SEED, "fold_seed": FOLD_SEED,
           "train_scenes": train.tolist(), "held_out_scenes": test.tolist(), "a_grid": list(A_GRID),
           "noise_levels": {f"L{li}": round(NOISE_LEVELS[li], 4) for li in LEVEL_INDEX},
           "probes": {"red_count_1to3": {}, "red_count_0to3": {}, "pixel_map": {}},
           "total_capped_3": {"classes_present": {str(k): int((totals == k).sum()) for k in range(4)},
                              "readable": bool(len(np.unique(totals)) > 1),
                              "note": "every D37 image has 3 visible objects; a one-class label cannot be probed"}}
    if res["total_capped_3"]["readable"]:
        res["probes"]["total_capped_3"] = {}
    for li in LEVEL_INDEX:
        L = f"L{li}"
        pic = feats("noisy", li)
        pic8 = grid_flat(pic)
        for name, trained, rand, pgrid in PROBE_LAYERS:
            Xt, Xr = grid_flat(feats(trained, li)), grid_flat(feats(rand, li))
            row = {}
            for probe, sel, y, classes in (("red_count_1to3", keep, red, [1, 2, 3]), ("red_count_0to3", np.ones(N_IMAGES, bool), red,
                                                                                      [0, 1, 2, 3])):
                row[probe] = {who: count_probe(X[sel], y[sel], scene[sel], classes, train, test, fold)
                              for who, X in (("trained", Xt), ("random_weights", Xr), ("picture", pic8))}
            if "total_capped_3" in res["probes"]:
                cl = sorted(np.unique(totals).tolist())
                row["total_capped_3"] = {who: count_probe(X, totals, scene, cl, train, test, fold)
                                         for who, X in (("trained", Xt), ("random_weights", Xr), ("picture", pic8))}
            del Xt, Xr
            plab = lab["pix8"] if pgrid == 8 else lab["pix64"]
            row["pixel_map"] = {who: pixel_probe(F, plab, pgrid, train, test, fold)
                                for who, F in (("trained", feats(trained, li)), ("random_weights", feats(rand, li)), ("picture", pic))}
            for probe in row:
                res["probes"][probe].setdefault(name, {})[L] = row[probe]
            print(f"[{time.strftime('%H:%M:%S')}] {L} {name}: red 1-3 "
                  f"{row['red_count_1to3']['trained']['held_out_accuracy']} / random "
                  f"{row['red_count_1to3']['random_weights']['held_out_accuracy']} / picture "
                  f"{row['red_count_1to3']['picture']['held_out_accuracy']}; pixel "
                  f"{row['pixel_map']['trained']['held_out_balanced_accuracy']}, {time.time() - begin:.0f} s", flush=True)
    # the decision read
    li = DECISION["level_index"]
    r = res["probes"][DECISION["probe"]][DECISION["layer"]][f"L{li}"]
    acc = r["trained"]["held_out_accuracy"]
    ctl_name = max(("picture", "random_weights"), key=lambda w: r[w]["held_out_accuracy"])
    ctl = r[ctl_name]["held_out_accuracy"]
    line = ("knows but does not use" if acc >= KNOWS_ACC_MIN and acc - ctl >= KNOWS_MARGIN
            else "does not represent it" if abs(acc - ctl) <= NOT_REPRESENTED_WITHIN else "inconclusive")
    res["decision_read"] = {"what": f"red_count_1to3 probe, red expert bottleneck (net.unet.dec['8x8_in1']), sigma "
                                    f"{NOISE_LEVELS[li]:.4f}, held-out accuracy against the better control",
                            "accuracy": acc, "better_control": ctl_name, "better_control_accuracy": ctl,
                            "margin": round(acc - ctl, 4), "line_in_code": line,
                            "lines": {"knows but does not use": f"acc >= {KNOWS_ACC_MIN} and acc - control >= {KNOWS_MARGIN}",
                                      "does not represent it": f"|acc - control| <= {NOT_REPRESENTED_WITHIN}",
                                      "inconclusive": "otherwise"},
                            "prediction": PREDICTION, "held_out_images": r["trained"]["n_held_out"], "chance": round(1 / 3, 4)}
    # correspondence (deciding nothing)
    cka = {}
    for li in LEVEL_INDEX:
        rb, bb, nb = (grid_flat(feats(n, li)) for n in ("red_bottleneck", "blue_bottleneck", "randred_bottleneck"))
        cka[f"L{li}"] = {"red_vs_blue": round(linear_cka(rb, bb), 4), "red_vs_random_red": round(linear_cka(rb, nb), 4),
                         "blue_vs_random_red": round(linear_cka(bb, nb), 4)}
    res["correspondence_cka_bottleneck"] = {"what": "linear CKA over the 800 images, bottleneck features flattened (512 x 8 x 8), "
                                                    "deciding nothing", **cka}
    res["seconds"] = round(time.time() - begin, 1)
    (d / "read.json").write_text(json.dumps(res, indent=1) + "\n")
    figure(res, d / "d40-probes.png")
    write_md(res, ex, d / "read.md")
    print(json.dumps(res["decision_read"], indent=1))
    print(json.dumps(res["correspondence_cka_bottleneck"], indent=1))


def figure(res, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    probes = [("red_count_1to3", "red count, 1 to 3", "held_out_accuracy", 1 / 3),
              ("red_count_0to3", "red count, 0 to 3 (beside)", "held_out_accuracy", 1 / 4),
              ("pixel_map", "pixel map: floor, red, blue", "held_out_balanced_accuracy", 1 / 3)]
    layers = [p[0] for p in PROBE_LAYERS]
    sig = [NOISE_LEVELS[li] for li in LEVEL_INDEX]
    fig, axes = plt.subplots(len(probes), len(layers), figsize=(3.1 * len(layers), 2.8 * len(probes)), sharey=True, squeeze=False)
    styles = (("trained", "network as trained", "-", "#1f5aa6"), ("random_weights", "same network, random weights", "--", "#c0392b"),
              ("picture", "noisy picture at the layer's grid", ":", "#555555"))
    for r, (probe, title, metric, chance) in enumerate(probes):
        for c, layer in enumerate(layers):
            ax = axes[r, c]
            for who, label, ls, col in styles:
                ys = [res["probes"][probe][layer][f"L{li}"][who][metric] for li in LEVEL_INDEX]
                ax.plot(sig, ys, ls, marker="o", color=col, label=label)
            ax.axhline(chance, color="#aaaaaa", lw=0.8)
            ax.set_xscale("log")
            ax.set_xticks(sig)
            ax.set_xticklabels([f"{s:.2f}" for s in sig])
            ax.set_ylim(0, 1.02)
            if r == 0:
                ax.set_title(layer, fontsize=9)
            if c == 0:
                ax.set_ylabel(f"{title}\n" + ("held-out balanced accuracy" if metric.endswith("balanced_accuracy")
                                              else "held-out accuracy"), fontsize=8)
            if r == len(probes) - 1:
                ax.set_xlabel("noise level sigma", fontsize=8)
            if probe == DECISION["probe"] and layer == DECISION["layer"]:
                dr = res["decision_read"]
                ax.plot([NOISE_LEVELS[DECISION["level_index"]]], [dr["accuracy"]], "s", ms=11, mfc="none", mec="black")
    axes[0, 0].legend(fontsize=7, loc="lower left")
    fig.suptitle("D40: linear probes on D37's renders, 40 held-out scenes. Columns: the red expert's layers at label 1 (8 x 8), "
                 "the correction's last hidden layer (64 x 64; count probes average it to 8 x 8). Grey line: chance. "
                 "Black square: the decision read.", fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def write_md(res, ex, path):
    dr = res["decision_read"]
    lines = ["# D40: does an expert know which objects are its own (linear probes)", "",
             "Design: `artifacts/notes/paper-1-investigation/review-experiment-designs.md`, section 'D40: does an expert know which "
             "objects are its own (linear probes)' (commit 465652b1). Code: `2-classifier-guidance/scripts/paper1/investigation/"
             "d40_probes.py`. Numbers from `read.json` and `extract.json` beside this file. D37's 800 renders (200 scenes x 4 colour "
             "versions); 160 scenes train the probes, 40 are held out (split seed 40001, all versions of a scene on one side).", "",
             f"Wiring check: red expert at label 1 against D37's saved errors on the same image and draw, largest relative "
             f"difference {ex['wiring']['max_relative_difference']:.2e} (tolerance {WIRING_REL_TOL}).", "",
             "## The decision read", "",
             f"Red count (1 to 3) probe on the red expert's bottleneck (`net.unet.dec['8x8_in1']`) at sigma "
             f"{NOISE_LEVELS[DECISION['level_index']]:.4f}: held-out accuracy {dr['accuracy']} on {dr['held_out_images']} images "
             f"(chance 0.3333); better control {dr['better_control']} {dr['better_control_accuracy']}; margin {dr['margin']:+.4f}. "
             f"Code's line: {dr['line_in_code']} (knows: acc >= {KNOWS_ACC_MIN} and margin >= {KNOWS_MARGIN}; does not represent: "
             f"|margin| <= {NOT_REPRESENTED_WITHIN}).", ""]
    for probe, title, metric in (("red_count_1to3", "Red count, 1 to 3 (600 images; held-out accuracy)", "held_out_accuracy"),
                                 ("red_count_0to3", "Red count, 0 to 3, beside (800 images; held-out accuracy)", "held_out_accuracy"),
                                 ("pixel_map", "Pixel map, floor / red / blue (held-out balanced accuracy)",
                                  "held_out_balanced_accuracy")):
        lines += [f"## {title}", "", "| layer | sigma | as trained | random weights | noisy picture |", "|---|---|---|---|---|"]
        for layer, *_ in PROBE_LAYERS:
            for li in LEVEL_INDEX:
                x = res["probes"][probe][layer][f"L{li}"]
                lines.append(f"| {layer} | {NOISE_LEVELS[li]:.4f} | {x['trained'][metric]} | {x['random_weights'][metric]} | "
                             f"{x['picture'][metric]} |")
        lines.append("")
    t = res["total_capped_3"]
    lines += ["## Total capped at 3", "", f"Visible objects per image: {t['classes_present']}. Readable: {t['readable']}. {t['note']}.",
              "", "## Do the two experts see objects alike (linear CKA, bottleneck, 800 images; deciding nothing)", "",
              "| sigma | red vs blue | red vs random-weight red | blue vs random-weight red |", "|---|---|---|---|"]
    for li in LEVEL_INDEX:
        c = res["correspondence_cka_bottleneck"][f"L{li}"]
        lines.append(f"| {NOISE_LEVELS[li]:.4f} | {c['red_vs_blue']} | {c['red_vs_random_red']} | {c['blue_vs_random_red']} |")
    lines += ["", "The correction with its layout given has the red count in its input (one bump per red object in the layout's red "
              "channel); the layout-withheld rows read the same network without it.", "",
              "![held-out accuracy per probe, layer and noise level beside the two controls](d40-probes.png)", ""]
    path.write_text("\n".join(lines))


# ---------------------------------------------------------------------------------------------------------------------------------------
def cmd_selftest(args):
    rng = np.random.default_rng(0)
    # kernel form and primal form give the same outputs
    n, c, k = 60, 7, 3
    X = rng.normal(size=(n, c)) * rng.uniform(0.5, 3, size=c) + rng.normal(size=c)
    y = rng.integers(0, k, n)
    Y = onehot(y, list(range(k)))
    Xte = rng.normal(size=(20, c))
    out_k = kernel_ridge_all(X, Y, Xte, A_GRID)
    sums = SceneSums(1, c, k)
    sums.add(0, X, Y)
    mu, sd, Ws, ybar = sums.fit(np.array([0]), A_GRID)
    out_p = np.stack([((Xte - mu) / sd) @ W + ybar for W in Ws])
    gap = float(np.abs(out_k - out_p).max())
    # sums over several scenes equal one sum over their rows
    sums2 = SceneSums(3, c, k)
    for s, idx in enumerate(np.array_split(np.arange(n), 3)):
        sums2.add(s, X[idx], Y[idx])
    _, _, Ws2, _ = sums2.fit(np.array([0, 1, 2]), A_GRID)
    gap2 = float(max(np.abs(a - b).max() for a, b in zip(Ws, Ws2)))
    # a feature constant on the fitting rows changes nothing
    Xc = np.concatenate([X, np.full((n, 1), 4.0)], 1)
    out_c = kernel_ridge_all(Xc, Y, np.concatenate([Xte, np.full((20, 1), 9.0)], 1), A_GRID)
    gap3 = float(np.abs(out_c - out_k).max())
    tr, te, fold = split()
    ok = gap < 1e-8 and gap2 < 1e-8 and gap3 < 1e-8 and len(set(tr) & set(te)) == 0 and len(tr) == TRAIN_SCENES \
        and sorted(np.bincount(fold[tr]).tolist()) == [32] * 5
    print(json.dumps({"kernel_vs_primal": gap, "scene_sums_vs_one_sum": gap2, "constant_feature": gap3,
                      "train": len(tr), "held_out": len(te), "fold_sizes": np.bincount(fold[tr]).tolist(), "ok": ok}, indent=1))
    sys.exit(0 if ok else 1)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)
    p = sub.add_parser("extract"); p.add_argument("--run", required=True); p.add_argument("--edm2", default=EDM2)
    p = sub.add_parser("probe"); p.add_argument("--run", required=True)
    sub.add_parser("selftest")
    args = ap.parse_args(argv)
    {"extract": cmd_extract, "probe": cmd_probe, "selftest": cmd_selftest}[args.stage](args)


if __name__ == "__main__":
    main()
