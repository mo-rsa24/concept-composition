#!/usr/bin/env python3
"""Paper 1, D20 stage 1: a counter trained only on single-colour renders (artifacts/notes/paper-1-investigation/
review-experiment-designs.md, section 'D20: a counter trained only on single-colour renders', design commit 5c51dcfb). Nothing here
changes the design; every choice the design leaves open is fixed below, in this file, before the counter is trained. Stage 2 (inside
the best version, on D14's 500-scene set) is not in this file.

What is trained (the design's words, made exact).
  The network. ColourCounter below: P1-ai's small U-Net (paper1_best_sampler.CentreCounter) at width WIDTH = 24, with the asked colour
      as two extra constant input planes (one-hot: red, blue) and one output map, the asked colour's object centres. 434,041 weights
      (the design: 100,000 to 500,000). The picture enters as P1-ai's does: the picture on -1 to 1 and its difference from the mean
      empty scene (paper1_count_read.MEAN_EMPTY, made from lone-red renders, no joint scene) times 4.
  The data. Single-colour renders the experts train on: loop-6/m10/data/r-full.zip and b-full.zip (zip picture i is set
      <colour><1 + i // 5000>, render i mod 5000; checked byte for byte against the renders squashed with clevr_data.to_64 on
      2026-12-06), and loop-6/m7/full/data/empty.zip (picture i is empty_<i>, scene file with no objects). Object centres come from
      each render's own per-object visible masks at 64 pixels, loop-6/m7/s2/lone-masks/<set>/masks/<set>_<index>.npz, as
      paper1_centre_maps.py draws them: a mask pixel is an object's when at least COVER = 0.5 covered, the centre is the mean row and
      column of its visible pixels, an object with no visible pixel has no centre. The scene file (loop-6/m7/s2/renders/<set>/scenes)
      gives each object's colour and is checked to hold as many objects as the mask file.
      Training renders, drawn once with numpy default_rng(SELECT_SEED) as a permutation of each set's 5,000 indices: the first
      TRAIN_PER_SET = 1,000 of each of r1, r2, r3 (3,000 red), b1, b2, b3 (3,000 blue), and the first TRAIN_EMPTY = 500 of the
      5,000 empty renders. Validation renders (for choosing the checkpoint and the peak threshold): the next VAL_PER_SET = 200 of
      each set (600 red, 600 blue) and the next VAL_EMPTY = 100 empty renders. No render is in both.
  The targets. Each training picture is asked both colours. Asked its own colour, the target is P1-ai's centre map
      (paper1_best_sampler.centre_targets: a Gaussian bump of 1.5 pixels with peak 1 at each object's rounded centre, which
      CenterNet's focal loss needs, flipped with the picture). Asked the other colour, or any colour for an empty render, the target
      is all zero: the other colour's renders are the examples with no object of the asked colour.
  The noise. "Gaussian noise at the preview noise levels": P1-ai's preview-like damage, paper1_best_sampler.augment, unchanged
      (blur of random width on 70 percent of pictures, additive Gaussian noise of standard deviation uniform on 0 to 0.04, contrast
      0.85 to 1.15), the same damage the joint-trained counter was trained with, so the training data is the main thing that
      differs between the two counters (the size and the colour input also differ).
  Training. P1-ai's settings: AdamW, learning rate LR = 2e-3 on a one-cycle schedule, weight decay 1e-4, batches of BATCH = 128
      pictures (256 examples, each picture asked both colours), random horizontal flips, CenterNet's focal loss. EPOCHS = 60 passes
      over the 6,500 training pictures (3,000 updates, against P1-ai's 2,448).

How the checkpoint is chosen, with single-colour data only (fixed before training).
  After every epoch the network reads the validation renders twice: clean, and with one fixed draw of the same damage
  (generator VAL_NOISE_SEED). For each threshold on the grid 0.10, 0.15, ..., 0.80 the per-colour agreement with the true counts
  is computed (P1-ai's agreement: the share of (picture, colour) pairs whose peak count equals the true count, over both reads).
  The epoch kept is the one with the highest best-threshold agreement; a tie goes to the lower validation focal loss (both reads).
  Its peak threshold is the best on its grid, a tie going to the one nearest 0.4 (P1-ai's rule). No joint scene is read by `data`
  or `train`; `train` reads only this run's data.pt.

The count (P1-ai's rule, paper1_best_sampler.peaks): the asked colour's map through a sigmoid, its 3 by 3 local maxima above the
threshold. heat() reads both colours and stacks them as P1-ai's two maps, so peaks() and agreement() are P1-ai's own functions.

Stage 1's read (`check`), the design's go bar in code: per-colour agreement with the true counts on the 3,273 held-out joint renders
(P1-ai's test split of paper1-p1ai-counter/data.pt: index mod 10 = 0; truth: visible objects, as P1-ai's 0.9988), at least GO_BAR =
0.95 for red and for blue. Reported beside it, deciding nothing: the same read for P1-ai's counter and the blob counter (recomputed
here, so the two counters are read by the same code), the agreement against all objects including fully hidden ones, per render
set, and where the errors fall: each held-out render's red-blue contact from its own visible masks (some red mask pixel within one
pixel, 8-neighbour, of some blue mask pixel).

`d13` (deciding nothing): D20's counts on D13's 626 picked pictures (paper1-d13-pick/both/best-of-4, the blind sheet's row
layout_given_four_tries) against the D13 reviewers' counts (paper1-d13-blind-626: the list reviewer's call, as blind-read.json reads
it; the overlap lists o1 and o2 are not used) and against P1-ai's counter on the same pictures, with where the disagreements fall:
the reviewer's touching call and the number of red pixels 8-adjacent to a blue pixel (paper1_count_read.colour_pixels).

  python paper1_d20_counter.py data  --run paper1-d20-counter     the arrays (CPU, about a minute)
  python paper1_d20_counter.py train --run paper1-d20-counter     train, choose the checkpoint on the validation renders (GPU)
  python paper1_d20_counter.py check --run paper1-d20-counter     the 3,273 held-out joint renders; check.json, heldout-errors.png
  python paper1_d20_counter.py d13   --run paper1-d20-counter     D13's picked pictures; d13-read.json, d13-disagreements.png
Outputs go to /datasets/mmolefe/poe_repair_min/paper1/<run>/; no existing file is overwritten.
"""
import argparse
import csv
import hashlib
import io
import json
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw
from scipy import ndimage

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paper1_best_sampler as bs  # noqa: E402
import paper1_count_read as pcr  # noqa: E402
import paper1_sample as ps  # noqa: E402

DEV = ps.DEV
ROOT = ps.PAPER1_ROOT
LOOP6 = Path("/datasets/mmolefe/poe_repair_min/loop-6")
ZIPS = {"red": LOOP6 / "m10/data/r-full.zip", "blue": LOOP6 / "m10/data/b-full.zip", "empty": LOOP6 / "m7/full/data/empty.zip"}
SETS = {"red": ("r1", "r2", "r3"), "blue": ("b1", "b2", "b3")}
LONE_MASKS = LOOP6 / "m7/s2/lone-masks"
SCENES = LOOP6 / "m7/s2/renders"
EMPTY_SCENES = LOOP6 / "m7/full/renders/empty/scenes"
PER_SET = 5000
N_EMPTY = 5000
COVER = 0.5                    # paper1_centre_maps.COVER
# ---- fixed before training ----------------------------------------------------------------------------------------------------
SELECT_SEED = 2020
TRAIN_PER_SET, VAL_PER_SET = 1000, 200     # 3,000 red and 3,000 blue to train (the design), 600 and 600 to choose the checkpoint
TRAIN_EMPTY, VAL_EMPTY = 500, 100          # 500 empty to train (the design), 100 to choose the checkpoint
WIDTH = 24                                 # 434,041 weights (design: 100,000 to 500,000)
EPOCHS, BATCH, LR, WEIGHT_DECAY, TRAIN_SEED = 60, 128, 2e-3, 1e-4, 0
VAL_NOISE_SEED = 7
THRESHOLDS = [round(float(v), 2) for v in np.arange(0.1, 0.81, 0.05)]
GO_BAR = 0.95                              # the design's stage-1 go: per-colour agreement on the 3,273 held-out joint renders
HELDOUT_N = 3273
P1AI = ROOT / "paper1-p1ai-counter"
D13_PICK = ROOT / "paper1-d13-pick" / "both" / "best-of-4"
D13_BLIND = ROOT / "paper1-d13-blind-626"
D13_ROW = "layout_given_four_tries"
# -------------------------------------------------------------------------------------------------------------------------------


class ColourCounter(nn.Module):
    """P1-ai's CentreCounter with the asked colour as two one-hot input planes and one output map (the asked colour's centres)."""

    def __init__(self, w=WIDTH):
        super().__init__()

        def block(a, b):
            return nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.GroupNorm(8, b), nn.SiLU(),
                                 nn.Conv2d(b, b, 3, padding=1), nn.GroupNorm(8, b), nn.SiLU())
        self.e1, self.e2, self.e3 = block(8, w), block(w, 2 * w), block(2 * w, 4 * w)
        self.mid = block(4 * w, 4 * w)
        self.d2, self.d1 = block(6 * w, 2 * w), block(3 * w, w)
        self.out = nn.Conv2d(w, 1, 1)
        nn.init.constant_(self.out.bias, -4.0)
        self.register_buffer("empty", torch.zeros(3, 64, 64))

    def forward(self, img, colour):
        """img (n, 3, 64, 64) on 0 to 1; colour (n,) long, 0 red, 1 blue. Logits (n, 1, 64, 64)."""
        plane = F.one_hot(colour, 2).float()[:, :, None, None].expand(-1, -1, 64, 64)
        x = torch.cat([img * 2 - 1, (img - self.empty) * 4, plane], 1)
        a = self.e1(x)
        b = self.e2(F.avg_pool2d(a, 2))
        c = self.mid(self.e3(F.avg_pool2d(b, 2)))
        b = self.d2(torch.cat([F.interpolate(c, scale_factor=2), b], 1))
        a = self.d1(torch.cat([F.interpolate(b, scale_factor=2), a], 1))
        return self.out(a)


@torch.no_grad()
def heat(net, imgs, batch=512):
    """imgs (n, 3, 64, 64) on 0 to 1 -> (n, 2, 64, 64) on 0 to 1: the red map and the blue map, P1-ai's layout."""
    hs = []
    for i in range(0, len(imgs), batch):
        x = imgs[i:i + batch].to(DEV)
        n = len(x)
        r = torch.sigmoid(net(x, torch.zeros(n, dtype=torch.long, device=DEV)))
        b = torch.sigmoid(net(x, torch.ones(n, dtype=torch.long, device=DEV)))
        hs.append(torch.cat([r, b], 1).cpu())
    return torch.cat(hs)


class D20Counter:
    def __init__(self, path):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        self.net = ColourCounter(ck["width"])
        self.net.load_state_dict(ck["net"])
        self.net = self.net.to(DEV).eval().requires_grad_(False)
        self.thr = ck["threshold"]

    def read(self, p01):
        """p01 (n, 64, 64, 3) on 0 to 1 -> per picture [[red peaks], [blue peaks]] (P1-ai's peaks())."""
        x = torch.as_tensor(np.asarray(p01), dtype=torch.float32).permute(0, 3, 1, 2)
        return bs.peaks(heat(self.net, x), self.thr)

    def counts(self, p01):
        pk = self.read(p01)
        return [(len(p[0]), len(p[1])) for p in pk]


def run_dir(run):
    d = ROOT / run
    d.mkdir(parents=True, exist_ok=True)
    return d


def refuse(path):
    if path.exists():
        raise SystemExit(f"{path} exists; refusing to overwrite")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---------------------------------------------------------------------------------------------------------------------------------------
# data


def selection():
    """{set: (train indices, val indices)} for r1..r3, b1..b3 and 'empty'."""
    rng = np.random.default_rng(SELECT_SEED)
    out = {}
    for s in SETS["red"] + SETS["blue"]:
        p = rng.permutation(PER_SET)
        out[s] = (sorted(int(v) for v in p[:TRAIN_PER_SET]), sorted(int(v) for v in p[TRAIN_PER_SET:TRAIN_PER_SET + VAL_PER_SET]))
    p = rng.permutation(N_EMPTY)
    out["empty"] = (sorted(int(v) for v in p[:TRAIN_EMPTY]), sorted(int(v) for v in p[TRAIN_EMPTY:TRAIN_EMPTY + VAL_EMPTY]))
    return out


def one_render(z, colour, s, idx):
    """(image uint8 (64, 64, 3), centres [[red], [blue]], objects) of single-colour set s, render idx."""
    k = int(s[1:])
    i = (k - 1) * PER_SET + idx
    img = np.asarray(Image.open(io.BytesIO(z.read(f"{i // 1000:05d}/img{i:08d}.png"))).convert("RGB"))
    scene = json.loads((SCENES / s / "scenes" / f"{s}_{idx:06d}.json").read_text())
    masks = np.load(LONE_MASKS / s / "masks" / f"{s}_{idx:06d}.npz")["masks"].astype(np.float32) / 255.0 >= COVER
    cols = [o["color"] for o in scene["objects"]]
    if len(cols) != k or len(masks) != k or set(cols) != {colour}:
        raise SystemExit(f"{s}_{idx:06d}: scene holds {cols}, mask file {len(masks)} objects; expected {k} {colour}")
    centres = [[], []]
    c = 0 if colour == "red" else 1
    for m in masks:
        if m.any():
            cy, cx = np.argwhere(m).mean(0)
            centres[c].append((float(cy), float(cx)))
    return img, centres, k


def cmd_data(args):
    out = run_dir(args.run)
    target = out / "data.pt"
    refuse(target)
    sel = selection()
    imgs, centres, meta, hidden = [], [], [], 0
    for colour in ("red", "blue"):
        z = zipfile.ZipFile(ZIPS[colour])
        for s in SETS[colour]:
            for split, ids in zip(("train", "val"), sel[s]):
                for idx in ids:
                    img, c, k = one_render(z, colour, s, idx)
                    hidden += k - len(c[0]) - len(c[1])
                    imgs.append(img)
                    centres.append(c)
                    meta.append({"set": s, "index": idx, "split": split, "colour": colour})
    z = zipfile.ZipFile(ZIPS["empty"])
    for split, ids in zip(("train", "val"), sel["empty"]):
        for idx in ids:
            if json.loads((EMPTY_SCENES / f"empty_{idx:06d}.json").read_text())["objects"]:
                raise SystemExit(f"empty_{idx:06d} has objects")
            imgs.append(np.asarray(Image.open(io.BytesIO(z.read(f"{idx:05d}/img{idx:08d}.png"))).convert("RGB")))
            centres.append([[], []])
            meta.append({"set": "empty", "index": idx, "split": split, "colour": "none"})
    data = {"images": torch.from_numpy(np.stack(imgs)), "centres": centres, "meta": meta,
            "sources": {k: str(v) for k, v in ZIPS.items()} | {"masks": str(LONE_MASKS), "scenes": str(SCENES)},
            "zip_sha256": {k: sha256(v) for k, v in ZIPS.items()}}
    torch.save(data, target)
    per = {}
    for m in meta:
        per.setdefault(m["set"], {"train": 0, "val": 0})[m["split"]] += 1
    summary = {"pictures": len(meta), "per_set": per, "hidden_objects": hidden, "selection_seed": SELECT_SEED,
               "joint_scenes_read": 0, "zip_sha256": data["zip_sha256"]}
    (out / "data.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary))


# ---------------------------------------------------------------------------------------------------------------------------------------
# train


def targets_for(centres, flips, colour):
    """(n, 1, 64, 64): the asked colour's centre map per picture (zero when the picture holds none of it)."""
    return torch.from_numpy(np.stack([bs.centre_targets(c, f)[k:k + 1] for c, f, k in zip(centres, flips, colour)]))


def val_reads(net, x_clean, x_noisy, centres):
    """Per-threshold agreement and focal loss on the validation renders, clean and damaged reads pooled."""
    truth = bs.true_counts(centres) * 2
    h = torch.cat([heat(net, x_clean), heat(net, x_noisy)])
    grid = {}
    for thr in THRESHOLDS:
        pk = bs.peaks(h, thr)
        grid[thr] = bs.agreement([(len(p[0]), len(p[1])) for p in pk], truth)["per_colour"]
    with torch.no_grad():
        tgt = torch.from_numpy(np.stack([bs.centre_targets(c, False) for c in centres]))
        tgt = torch.cat([tgt, tgt])
        logit = torch.logit(h.clamp(1e-6, 1 - 1e-6))
        loss = float(bs.focal(logit, tgt))
    return grid, loss


def cmd_train(args):
    out = run_dir(args.run)
    target = out / "counter.pt"
    refuse(target)
    torch.manual_seed(TRAIN_SEED)
    gen = torch.Generator().manual_seed(TRAIN_SEED)
    data = torch.load(out / "data.pt", weights_only=False)
    assert all(m["set"] in SETS["red"] + SETS["blue"] + ("empty",) for m in data["meta"]), "only single-colour and empty renders"
    imgs = data["images"].permute(0, 3, 1, 2).float() / 255.0
    split = np.array([m["split"] for m in data["meta"]])
    tr, va = np.nonzero(split == "train")[0], np.nonzero(split == "val")[0]
    empty01 = ps.load_mean_empty(pcr.MEAN_EMPTY)
    net = ColourCounter(WIDTH)
    net.empty.copy_(torch.as_tensor(empty01).permute(2, 0, 1))
    net = net.to(DEV)
    weights = sum(p.numel() for p in net.parameters())
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    per_epoch = len(tr) // BATCH
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=EPOCHS * per_epoch, pct_start=0.05)
    vgen = torch.Generator().manual_seed(VAL_NOISE_SEED)
    x_clean = imgs[va]
    x_noisy = bs.augment(x_clean.clone(), vgen)
    v_centres = [data["centres"][i] for i in va]
    log, best, begin = [], None, time.time()
    for ep in range(EPOCHS):
        perm = tr[torch.randperm(len(tr), generator=gen).numpy()]
        net.train()
        for b in range(per_epoch):
            ids = perm[b * BATCH:(b + 1) * BATCH]
            flips = (torch.rand(len(ids), generator=gen) < 0.5).numpy()
            x = imgs[ids].clone()
            x[flips] = x[flips].flip(-1)
            x = bs.augment(x.to(DEV), gen)
            n = len(ids)
            colour = np.concatenate([np.zeros(n, int), np.ones(n, int)])
            cs = [data["centres"][i] for i in ids] * 2
            y = targets_for(cs, np.concatenate([flips, flips]), colour)
            loss = bs.focal(net(torch.cat([x, x]), torch.as_tensor(colour, device=DEV)), y.to(DEV))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
        net.eval()
        grid, vloss = val_reads(net, x_clean, x_noisy, v_centres)
        thr = max(grid, key=lambda v: (grid[v], -abs(v - 0.4)))
        row = {"epoch": ep, "updates": (ep + 1) * per_epoch, "train_loss": round(float(loss), 4), "val_loss": round(vloss, 5),
               "val_per_colour": grid[thr], "val_threshold": thr, "seconds": round(time.time() - begin, 1)}
        print(json.dumps(row), flush=True)
        log.append(row)
        if best is None or (grid[thr], -vloss) > (best["val_per_colour"], -best["val_loss"]):
            best = dict(row, grid=grid, state={k: v.detach().cpu().clone() for k, v in net.state_dict().items()})
    rule = ("epoch with the highest validation per-colour agreement at its best threshold (clean and one damaged read of 600 red, "
            "600 blue, 100 empty single-colour renders), tie to the lower validation focal loss; threshold: best on that epoch's "
            "grid, tie nearest 0.4")
    torch.save({"net": best["state"], "width": WIDTH, "threshold": best["val_threshold"], "threshold_grid_val": best["grid"],
                "epoch": best["epoch"], "log": log, "weights": weights, "choice_rule": rule,
                "settings": {"epochs": EPOCHS, "batch": BATCH, "lr": LR, "weight_decay": WEIGHT_DECAY, "seed": TRAIN_SEED,
                             "select_seed": SELECT_SEED, "val_noise_seed": VAL_NOISE_SEED,
                             "train_pictures": int(len(tr)), "val_pictures": int(len(va))}}, target)
    res = {"weights": weights, "chosen_epoch": best["epoch"], "threshold": best["val_threshold"],
           "val_per_colour": best["val_per_colour"], "val_loss": best["val_loss"], "choice_rule": rule,
           "seconds": round(time.time() - begin, 1), "log": log}
    (out / "train.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k != "log"}))


# ---------------------------------------------------------------------------------------------------------------------------------------
# check: the 3,273 held-out joint renders


def render_folders():
    return dict(bs.RENDER_SETS)


def contact_of(meta_row, folders, cache={}):
    """(red-blue contact, red objects touching blue, blue objects touching red) for one held-out render, from its visible masks."""
    folder = folders[meta_row["set"]]
    if folder not in cache:
        cache[folder] = {int(p.stem.rsplit("_", 1)[1]): p.stem for p in (folder / "scenes").glob("*.json")}
    stem = cache[folder][meta_row["index"]]
    scene = json.loads((folder / "scenes" / f"{stem}.json").read_text())
    masks = np.load(folder / "masks" / f"{stem}.npz")["masks"].astype(np.float32) / 255.0 >= COVER
    cols = [o["color"] for o in scene["objects"]]
    red = [m for c, m in zip(cols, masks) if c == "red" and m.any()]
    blue = [m for c, m in zip(cols, masks) if c == "blue" and m.any()]
    eight = np.ones((3, 3), bool)
    ru = np.any(red, 0) if red else np.zeros((64, 64), bool)
    bu = np.any(blue, 0) if blue else np.zeros((64, 64), bool)
    rt = sum(bool((ndimage.binary_dilation(m, eight) & bu).any()) for m in red)
    bt = sum(bool((ndimage.binary_dilation(m, eight) & ru).any()) for m in blue)
    return bool(rt), rt, bt


def split_by(flags, pred, truth):
    out = {}
    for name, want in (("contact", True), ("no_contact", False)):
        sel = [i for i, f in enumerate(flags) if f == want]
        out[name] = bs.agreement([pred[i] for i in sel], [truth[i] for i in sel]) if sel else {"n": 0}
    return out


def sheet(pics, rows, path, scale=4, cols=8):
    """Pictures (n, 64, 64, 3) uint8 with D20's peaks marked (white ring on red peaks, yellow ring on blue) and a caption each."""
    tiles = []
    for p, (caption, pk) in zip(pics, rows):
        im = Image.fromarray(p).resize((64 * scale, 64 * scale), Image.NEAREST)
        d = ImageDraw.Draw(im)
        for c, colr in ((0, (255, 255, 255)), (1, (255, 230, 0))):
            for y, x in pk[c]:
                cy, cx = (y + 0.5) * scale, (x + 0.5) * scale
                d.ellipse([cx - 5, cy - 5, cx + 5, cy + 5], outline=colr, width=2)
        canvas = Image.new("RGB", (64 * scale, 64 * scale + 30), (255, 255, 255))
        canvas.paste(im, (0, 30))
        ImageDraw.Draw(canvas).text((4, 2), caption, fill=(0, 0, 0))
        tiles.append(canvas)
    if not tiles:
        return
    w, h = tiles[0].size
    grid = Image.new("RGB", (cols * (w + 4), ((len(tiles) + cols - 1) // cols) * (h + 4)), (255, 255, 255))
    for i, t in enumerate(tiles):
        grid.paste(t, ((i % cols) * (w + 4), (i // cols) * (h + 4)))
    grid.save(path)


def cmd_check(args):
    out = run_dir(args.run)
    target = out / "check.json"
    refuse(target)
    d20 = D20Counter(out / "counter.pt")
    p1ai = bs.LearnedCounter(P1AI / "counter.pt")
    empty01 = ps.load_mean_empty(pcr.MEAN_EMPTY)
    data = torch.load(P1AI / "data.pt", weights_only=False)
    te = [i for i, m in enumerate(data["meta"]) if m["split"] == "test"]
    if len(te) != HELDOUT_N:
        raise SystemExit(f"{len(te)} held-out renders, expected {HELDOUT_N}")
    p01 = data["images"][te].float() / 255.0
    truth = bs.true_counts([data["centres"][i] for i in te])
    asked = [tuple(data["asked"][i]) for i in te]
    pk = d20.read(p01)
    dc = [(len(p[0]), len(p[1])) for p in pk]
    pc = list(zip(*p1ai.counts(p01)))
    bc = bs.blob_counts(p01, empty01)
    a = bs.agreement(dc, truth)
    res = {"counter": str(out / "counter.pt"), "threshold": d20.thr, "heldout": str(P1AI / "data.pt"),
           "go_bar": f"per-colour agreement with true (visible) counts >= {GO_BAR}, red and blue each",
           "d20_vs_visible": a,
           "d20_red_at_least_bar": a["red"] >= GO_BAR, "d20_blue_at_least_bar": a["blue"] >= GO_BAR,
           "p1ai_vs_visible": bs.agreement(pc, truth), "blob_vs_visible": bs.agreement(bc, truth),
           "d20_vs_all_objects": bs.agreement(dc, asked), "p1ai_vs_all_objects": bs.agreement(pc, asked),
           "d20_vs_p1ai": bs.agreement(dc, pc)}
    per_set = {}
    for name in sorted({data["meta"][i]["set"] for i in te}):
        sel = [j for j, i in enumerate(te) if data["meta"][i]["set"] == name]
        per_set[name] = {"d20": bs.agreement([dc[j] for j in sel], [truth[j] for j in sel])["per_colour"],
                         "p1ai": bs.agreement([pc[j] for j in sel], [truth[j] for j in sel])["per_colour"], "n": len(sel)}
    res["per_set_per_colour"] = per_set
    # where the errors fall
    folders = render_folders()
    con = [contact_of(data["meta"][i], folders) for i in te]
    flags = [c[0] for c in con]
    res["by_red_blue_contact"] = {"renders_with_contact": int(sum(flags)), "renders": len(flags),
                                  "d20": split_by(flags, dc, truth), "p1ai": split_by(flags, pc, truth)}
    errs = []
    for j, i in enumerate(te):
        for c, name in ((0, "red"), (1, "blue")):
            if dc[j][c] != truth[j][c]:
                errs.append({"render": f"{data['meta'][i]['set']}/{data['meta'][i]['index']}", "colour": name,
                             "true": truth[j][c], "d20": dc[j][c], "p1ai": pc[j][c], "contact": con[j][0],
                             "objects_of_this_colour_touching_the_other": con[j][1 + c]})
    res["d20_errors"] = {"n": len(errs), "over": sum(e["d20"] > e["true"] for e in errs),
                         "under": sum(e["d20"] < e["true"] for e in errs),
                         "in_renders_with_contact": sum(e["contact"] for e in errs),
                         "colour_has_an_object_touching_the_other": sum(e["objects_of_this_colour_touching_the_other"] > 0
                                                                         for e in errs),
                         "list": errs}
    (out / "check.json").write_text(json.dumps(res, indent=1) + "\n")
    bad = sorted({j for j, i in enumerate(te) if dc[j] != truth[j]})
    shown = bad[:48]
    sheet((p01[shown].numpy() * 255).round().astype(np.uint8),
          [(f"true {truth[j][0]},{truth[j][1]} D20 {dc[j][0]},{dc[j][1]} P1ai {pc[j][0]},{pc[j][1]}", pk[j]) for j in shown],
          out / "heldout-errors.png")
    print(json.dumps({k: v for k, v in res.items() if k != "d20_errors"} | {"d20_errors": {k: v for k, v in res["d20_errors"].items()
                                                                                         if k != "list"}}, indent=1))


# ---------------------------------------------------------------------------------------------------------------------------------------
# d13: D13's picked pictures against the blind reviewers


def d13_calls():
    """{picture: (red, blue, touching)} from the list reviewers' calls (calls-list-NN.csv; overlap lists o1, o2 left out)."""
    out = {}
    for f in sorted((D13_BLIND / "calls").glob("calls-list-*.csv")):
        if f.stem.split("-")[-1].startswith("o"):
            continue
        with open(f) as fh:
            for r in csv.DictReader(fh):
                if r["red_count"].strip() and r["blue_count"].strip():
                    out[r["picture"]] = (int(r["red_count"]), int(r["blue_count"]), r["touching"].strip() == "yes")
    return out


def cmd_d13(args):
    out = run_dir(args.run)
    target = out / "d13-read.json"
    refuse(target)
    d20 = D20Counter(out / "counter.pt")
    p1ai = bs.LearnedCounter(P1AI / "counter.pt")
    empty01 = ps.load_mean_empty(pcr.MEAN_EMPTY)
    key = [e for e in json.loads((D13_BLIND / "key.json").read_text())["key"] if D13_ROW in e["sets"]]
    calls = d13_calls()
    key = sorted(key, key=lambda e: (e["count"], e["seed"]))
    missing = [e["picture"] for e in key if e["picture"] not in calls]
    paths = [Path(e["path"]) for e in key]
    if any(p.parent.parent != D13_PICK for p in paths):
        raise SystemExit("a D13 key path is not under " + str(D13_PICK))
    keep = [i for i, e in enumerate(key) if e["picture"] in calls]
    key, paths = [key[i] for i in keep], [paths[i] for i in keep]
    pics = pcr.load_paths(paths)
    truth = [calls[e["picture"]][:2] for e in key]
    touching = [calls[e["picture"]][2] for e in key]
    pk = d20.read(pics)
    dc = [(len(p[0]), len(p[1])) for p in pk]
    pc = list(zip(*p1ai.counts(pics)))
    bc = bs.blob_counts(pics, empty01)
    red, blue = pcr.colour_pixels(pics, empty01)
    eight = np.ones((3, 3), bool)
    boundary = [int((r & ndimage.binary_dilation(b, eight)).sum()) for r, b in zip(red, blue)]
    k = [e["count"] for e in key]
    right = lambda cs: sum(c == (kk, kk) for c, kk in zip(cs, k))  # noqa: E731
    dis = [j for j in range(len(key)) if dc[j] != truth[j]]
    agr = [j for j in range(len(key)) if dc[j] == truth[j]]
    p1dis = [j for j in range(len(key)) if pc[j] != truth[j]]
    res = {"pictures": len(key), "row": D13_ROW, "folder": str(D13_PICK), "calls_missing": missing,
           "truth": "the list reviewer's (red_count, blue_count) per picture (calls-list-NN.csv, overlap lists o1 and o2 left out)",
           "d20_vs_reviewers": bs.agreement(dc, truth), "p1ai_vs_reviewers": bs.agreement(pc, truth),
           "blob_vs_reviewers": bs.agreement(bc, truth), "d20_vs_p1ai": bs.agreement(dc, pc),
           "counts_right_k_k": {"reviewers": right(truth), "d20": right(dc), "p1ai": right(pc), "blob": right(bc)},
           "d20_disagreements": {
               "pictures": len(dis), "red_over": sum(dc[j][0] > truth[j][0] for j in dis),
               "red_under": sum(dc[j][0] < truth[j][0] for j in dis), "blue_over": sum(dc[j][1] > truth[j][1] for j in dis),
               "blue_under": sum(dc[j][1] < truth[j][1] for j in dis),
               "reviewer_touching_yes": sum(touching[j] for j in dis),
               "p1ai_also_disagrees": sum(pc[j] != truth[j] for j in dis),
               "red_pixels_next_to_blue_median": float(np.median([boundary[j] for j in dis])) if dis else None,
               "by_count": {kk: sum(k[j] == kk for j in dis) for kk in (1, 2, 3)}},
           "d20_agreements": {"pictures": len(agr), "reviewer_touching_yes": sum(touching[j] for j in agr),
                              "red_pixels_next_to_blue_median": float(np.median([boundary[j] for j in agr])) if agr else None},
           "p1ai_disagreements": {"pictures": len(p1dis), "red_pixels_next_to_blue_median":
                                  float(np.median([boundary[j] for j in p1dis])) if p1dis else None},
           "by_red_pixels_next_to_blue": {}}
    qs = np.quantile(boundary, [1 / 3, 2 / 3]).tolist()
    for name, lo, hi in (("lowest third", -1, qs[0]), ("middle third", qs[0], qs[1]), ("highest third", qs[1], 1e9)):
        sel = [j for j in range(len(key)) if lo < boundary[j] <= hi]
        res["by_red_pixels_next_to_blue"][name] = {
            "red_pixels_next_to_blue": [int(min(boundary[j] for j in sel)), int(max(boundary[j] for j in sel))] if sel else None,
            "d20": bs.agreement([dc[j] for j in sel], [truth[j] for j in sel]) if sel else {"n": 0},
            "p1ai": bs.agreement([pc[j] for j in sel], [truth[j] for j in sel]) if sel else {"n": 0}}
    res["list"] = [{"picture": key[j]["picture"], "path": str(paths[j]), "count": k[j], "reviewers": truth[j], "d20": dc[j],
                    "p1ai": pc[j], "blob": bc[j], "touching": touching[j], "red_pixels_next_to_blue": boundary[j]}
                   for j in range(len(key))]
    (out / "d13-read.json").write_text(json.dumps(res, indent=1) + "\n")
    shown = dis[:64]
    sheet((pics[shown].numpy() * 255).round().astype(np.uint8),
          [(f"k{k[j]} rev {truth[j][0]},{truth[j][1]} D20 {dc[j][0]},{dc[j][1]} P1ai {pc[j][0]},{pc[j][1]}", pk[j]) for j in shown],
          out / "d13-disagreements.png")
    print(json.dumps({kk: v for kk, v in res.items() if kk != "list"}, indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("stage", choices=["data", "train", "check", "d13"])
    ap.add_argument("--run", required=True)
    args = ap.parse_args(argv)
    {"data": cmd_data, "train": cmd_train, "check": cmd_check, "d13": cmd_d13}[args.stage](args)


if __name__ == "__main__":
    main()
