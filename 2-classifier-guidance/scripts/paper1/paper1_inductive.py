#!/usr/bin/env python3
"""Paper 1, queue items P1-ar, P1-as, P1-at and P1-au: four inductive-bias changes on the centre-head correction.

The base (supervisor page, 2026-12-02 07:48 UTC entry, "the owner chose five inductive-bias experiments"): the centre-head correction
paper1-methodA-joint4-w192-u48k-centre, trained by paper1_interaction.py train --centre-weight 10 on the 7,274 equal joint touching
scenes (paper1-pack-joint4-touching/s1), seed 0, width 192, batch 64, Adam 2e-4 (0.9, 0.99), 48,000 updates asked, patience 8,000,
the in-training monitor every 1,000 updates. Each variant here keeps every one of those settings and the centre head's loss (weight
10, the same 1 by 1 head on delta's last 64 by 64 block, the same maps), and adds one thing. This file imports paper1_interaction.py
and changes nothing in it: the denoising loss is paper1_interaction.training_loss itself (P1-at's weighted copy of it is the one
exception, and is exactly it when the weight map is all ones), validation is paper1_interaction.validation_loss, the kept-checkpoint
rule and the patience rule are the base trainer's.

  P1-ar count loss (--variant ar). A head on delta's bottleneck (the 32 by 32 map of 2w = 384 channels after the two middle blocks):
      a 1 by 1 convolution to 128, SiLU, two 3 by 3 stride-2 convolutions to 16 by 16 and 8 by 8 (SiLU after each), the mean over the
      64 positions, a linear layer to 2 x 5 logits: red's and blue's object counts as classes 0 to 4. Cross-entropy per colour,
      averaged over the two colours, at every noise level of the batch, times COUNT_WEIGHT (0.1). The target is each colour's
      number of objects with at least one visible pixel in the render. In this pack that is the count delta is already told (k red
      and k blue) on every scene; train.json records that share.
  P1-as mask and depth-order loss (--variant as). Two heads on delta's last 64 by 64 block (the centre head's features): a 3 by 3
      convolution to 64, SiLU, a 1 by 1 convolution to 2 maps, each colour's object mask; and the same shape to 1 map, which colour
      is in front. Mask term: binary cross-entropy against each colour's mask over every pixel, times MASK_WEIGHT (1.0). Order term:
      binary cross-entropy (1 = red in front) over the pixels where a red and a blue object meet, times ORDER_WEIGHT (0.5).
      What the renders hold (targets subcommand, checked there): the per-object masks are VISIBLE masks (no pixel lies in two
      objects' masks and the per-pixel coverage never sums above 1), so no hidden parts exist to predict and the mask target is the
      visible mask. Since visible masks never overlap, "where red and blue overlap" is read as where they meet: pixels within one
      pixel of both a red object's and a blue object's visible mask. Depth is from the scene files: each object's camera depth (the
      third value of CLEVR's pixel_coords, the object centre's distance along the camera's view axis); at a meeting band of red
      object r and blue object b the target is 1 when r's depth is smaller. A pixel two pairs label differently is left out.
  P1-at boundary-weighted denoising loss (--variant at). EDM2's loss lambda / exp(u) * (D_new - x0)^2 + u with the squared error
      multiplied by a per-pixel weight: BOUNDARY_FACTOR (4) within BOUNDARY_PIXELS (2) pixels (square neighbourhood) of a red-blue
      boundary, 1 elsewhere. A boundary pixel is a red pixel with a blue pixel among its 8 neighbours, or the reverse, read from the
      target scene's colour masks (the union of each colour's visible object masks, at least half covered).
  P1-au red-to-blue cross-attention (--variant au). The frozen red expert's and blue expert's own decoder features at 16 by 16
      (EDM2 block 16x16_block3, the last 16 by 16 decoder block, 384 channels), captured by forward hooks during the expert calls
      delta already makes (no extra expert pass). Each is normalised (GroupNorm with a scale and shift from delta's conditioning,
      SiLU) and projected to CROSS_DIM (128) channels at 256 positions, with DETR's fixed 2-D sine position code added to queries
      and keys. Red attends to blue (red queries, blue keys and values) and blue attends to red, each a CROSS_HEADS (4) head
      attention; the two outputs are joined, a 1 by 1 convolution (starting at zero) maps them to 2w channels, a nearest upsample
      takes them to 32 by 32, and they are added to delta's bottleneck, where --attention16 adds its block. At the start the block
      adds exactly 0. Under twice-per-step sampling the second pass reads the same expert features (the experts are not called
      again). The checkpoint records cross_attention; paper1_interaction.load_interaction refuses it (unknown weights), and the
      screen subcommand here loads it for paper1_best_sampler.py.

  P1-ax count loss on the predicted picture (--variant ax). On the training examples whose sigma lies in COUNTER_WINDOW (2.2 to
      16.6, the sampler's steps 8 to 16, where counts form), the frozen learned counter of P1-ai (paper1-p1ai-counter/counter.pt,
      paper1_best_sampler.CentreCounter, in eval mode, weights never trained) reads the correction's denoised prediction D_new as
      the decoder would show it: (D_new * 127.5 + 128) / 255 clamped to 0 to 1 (EDM2's encoder decode before 8-bit rounding, the
      0-to-1 picture the counter was trained on; the counter itself adds its mean-empty-scene difference). The term is the mean
      squared difference between the sigmoid of its two centre heatmaps (red, blue) and the scene's true centre maps in the
      counter's own convention (counter-maps subcommand: Gaussian bumps of 1.5 pixels with peak exactly 1 at each object's centre
      rounded to a pixel, the centre being the mean of its visible mask pixels, as both paper1_centre_maps.py and the counter's
      data use; the centre head's maps are the same bumps at the unrounded centre). Averaged over the windowed examples (0 when the
      batch holds none), times COUNTER_WEIGHT (0.1). Gradients reach delta only through D_new.

The identity check (check). For each variant, at the same seed and on the same batch, one update of this trainer with the new term's
weight at 0 (P1-at: factor 1; P1-au: the block at its zero start) against one update of the base trainer's own lines (InteractionNet,
the centre head, paper1_interaction.training_loss plus 10 times the centre term): the loss, every gradient of the shared weights and
every weight after the Adam step must agree to float tolerance. The base is also run twice, which measures the floor.

Every head is built after the centre head, and the cross-attention block after them, so delta and the centre head start with the base
run's weights at the same seed. The heads are trained with delta, saved beside interaction.pt, and never used when sampling.

Usage (cluster; folders absolute or under /datasets/mmolefe/poe_repair_min/paper1/):
  python paper1_inductive.py targets --run paper1-inductive-targets
  python paper1_inductive.py check --run paper1-inductive-smoke/check --batch 16
  python paper1_inductive.py train --variant ar --run paper1-p1ar-count-loss --positives paper1-pack-joint4-touching/s1 \\
      --seed 0 --updates 48000 --width 192 --patience 8000 --gpu-hours-stop 20 --eval-every 1000
  python paper1_inductive.py screen --run paper1-p1au-cross-attn/screen-rows --checkpoint paper1-p1au-cross-attn/interaction.pt \\
      --split paper1-first-lone-red/split.json --set tuning --side touching --counts 1,2,3 --limit 128
      (every argument after "screen" goes to paper1_best_sampler.py sample; a plain checkpoint passes straight through)
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paper1_sample as ps  # noqa: E402
import paper1_disc as pdisc  # noqa: E402
import paper1_interaction as pi  # noqa: E402

DEV = ps.DEV
VARIANTS = ("ar", "as", "at", "au", "ax")
CODES = {"ar": "P1-ar", "as": "P1-as", "at": "P1-at", "au": "P1-au", "ax": "P1-ax"}
TARGETS = ps.PAPER1_ROOT / "paper1-inductive-targets" / "targets.pt"
POSITIVES = ps.PAPER1_ROOT / "paper1-pack-joint4-touching" / "s1"
CENTRE_WEIGHT = 10.0          # the base run's
COUNT_WEIGHT = 0.1            # P1-ar, fixed before training
COUNT_CLASSES = 5             # counts 0 to 4
COUNT_HEAD_DIM = 128
MASK_WEIGHT, ORDER_WEIGHT = 1.0, 0.5   # P1-as, fixed before training
MASK_HEAD_DIM = 64
BOUNDARY_FACTOR, BOUNDARY_PIXELS = 4.0, 2   # P1-at, fixed before training
CROSS_DIM, CROSS_HEADS = 128, 4             # P1-au
EXPERT_BLOCK = "16x16_block3"               # the last 16 by 16 decoder block of the EDM2 experts (384 channels)
EXPERT_CHANNELS = 384
GRID = 16
COVER = 0.5
COUNTER = ps.PAPER1_ROOT / "paper1-p1ai-counter" / "counter.pt"     # P1-ai's learned counter (paper1_best_sampler.CentreCounter)
COUNTER_MAPS = ps.PAPER1_ROOT / "paper1-inductive-targets" / "counter-maps.pt"
COUNTER_WEIGHT = 0.1                        # P1-ax, fixed before training
COUNTER_WINDOW = (2.2, 16.6)                # P1-ax: sigma range read, the sampler's steps 8 to 16
COUNTER_BLOB = 1.5                          # the counter's own target bump (paper1_best_sampler.BLOB)                   # a pixel belongs to an object when at least half covered (paper1_centre_maps.COVER)


# ---------------------------------------------------------------------------------------------------------------------------------------
# Heads and the cross-attention block


class CountHead(nn.Module):
    """P1-ar: delta's 32 by 32 bottleneck (c channels) to (n, 2, COUNT_CLASSES) logits, red's and blue's counts."""

    def __init__(self, c, d=COUNT_HEAD_DIM):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(c, d, 1), nn.SiLU(), nn.Conv2d(d, d, 3, stride=2, padding=1), nn.SiLU(),
                                 nn.Conv2d(d, d, 3, stride=2, padding=1), nn.SiLU())
        self.lin = nn.Linear(d, 2 * COUNT_CLASSES)

    def forward(self, h):
        return self.lin(self.net(h).mean((2, 3))).view(-1, 2, COUNT_CLASSES)


class MapHead(nn.Module):
    """P1-as: delta's last 64 by 64 block (c channels) to `out` maps: a 3 by 3 convolution, SiLU, a 1 by 1 convolution."""

    def __init__(self, c, out, d=MASK_HEAD_DIM):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(c, d, 3, padding=1), nn.SiLU(), nn.Conv2d(d, out, 1))

    def forward(self, h):
        return self.net(h)


def sine_positions(n=GRID, d=CROSS_DIM, temperature=10000.0):
    """DETR's fixed 2-D sine position code for an n by n grid, (n * n, d): half the channels code the row, half the column
    (paper1_global_branch.sine_positions, copied so this file does not import that one)."""
    half = d // 2
    freq = temperature ** (2 * (torch.arange(half // 2, dtype=torch.float32)) / half)
    rows, cols = torch.meshgrid(torch.arange(n, dtype=torch.float32), torch.arange(n, dtype=torch.float32), indexing="ij")
    out = []
    for coord in (rows.flatten(), cols.flatten()):
        a = (coord + 0.5)[:, None] / n * 2 * math.pi / freq[None]
        out += [a.sin(), a.cos()]
    return torch.cat(out, 1)


class CrossAttention(nn.Module):
    """P1-au: red-expert features attend to blue-expert features and the reverse at 16 by 16; output (n, c_out, 16, 16), starting 0."""

    def __init__(self, c_out, c_exp=EXPERT_CHANNELS, d=CROSS_DIM, heads=CROSS_HEADS, emb=pi.EMB, groups=pi.GROUPS):
        super().__init__()
        self.norm_r, self.norm_b = nn.GroupNorm(groups, c_exp), nn.GroupNorm(groups, c_exp)
        self.film = nn.Linear(emb, 4 * c_exp)
        self.in_r, self.in_b = nn.Conv2d(c_exp, d, 1), nn.Conv2d(c_exp, d, 1)
        self.red_to_blue = nn.MultiheadAttention(d, heads, batch_first=True)    # red queries, blue keys and values
        self.blue_to_red = nn.MultiheadAttention(d, heads, batch_first=True)    # blue queries, red keys and values
        self.out = nn.Conv2d(2 * d, c_out, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.register_buffer("pos", sine_positions(GRID, d), persistent=False)

    def forward(self, f_red, f_blue, e):
        n = len(f_red)
        s_r, b_r, s_b, b_b = self.film(e)[:, :, None, None].chunk(4, 1)
        r = self.in_r(F.silu(self.norm_r(f_red) * (1 + s_r) + b_r)).flatten(2).transpose(1, 2)    # (n, 256, d)
        b = self.in_b(F.silu(self.norm_b(f_blue) * (1 + s_b) + b_b)).flatten(2).transpose(1, 2)
        pos = self.pos[None].to(r.dtype)
        r2, _ = self.red_to_blue(r + pos, b + pos, b, need_weights=False)
        b2, _ = self.blue_to_red(b + pos, r + pos, r, need_weights=False)
        y = torch.cat([r2, b2], 2).transpose(1, 2).reshape(n, -1, GRID, GRID)
        return self.out(y)


class CrossNet(pi.InteractionNet):
    """Method A's delta with the P1-au block added to its bottleneck through a forward hook on the last middle block, so
    InteractionNet.raw runs unchanged. add_cross() builds the block (after every head, so the base layers and the centre head start
    as the base run's); attach(nets) hooks the red and blue experts' EXPERT_BLOCK, whose outputs the block reads at the next call."""

    def __init__(self, width=pi.WIDTH, groups=pi.GROUPS):
        super().__init__(width, groups)
        self.__dict__["_e"] = None
        self.__dict__["_expert"] = {}
        self.cond.register_forward_hook(lambda m, i, o: self.__dict__.__setitem__("_e", o))
        self.mid[-1].register_forward_hook(self._add_cross)

    def add_cross(self, c_exp=EXPERT_CHANNELS, block=EXPERT_BLOCK):
        self.cross = CrossAttention(2 * self.width, c_exp)
        self.cross_record = {"expert_block": block, "expert_channels": c_exp, "dim": CROSS_DIM, "heads": CROSS_HEADS,
                             "grid": GRID, "where": "added to delta's 32 by 32 bottleneck after the middle blocks, upsampled"}
        return self

    def attach(self, nets, block=EXPERT_BLOCK):
        """Forward hooks on red's and blue's EXPERT_BLOCK; every expert call stores its output for this network to read."""
        handles = []
        for name, net in zip(("red", "blue"), list(nets)[:2]):
            handles.append(net.unet.dec[block].register_forward_hook(
                lambda m, i, o, name=name: self.__dict__["_expert"].__setitem__(name, o)))
        return handles

    def _add_cross(self, module, inputs, out):
        if not hasattr(self, "cross"):
            return out
        f_r, f_b = self._expert.get("red"), self._expert.get("blue")
        if f_r is None or f_b is None or len(f_r) != len(out) or len(f_b) != len(out):
            raise RuntimeError("P1-au: no expert features from this batch's expert call (attach(nets) first, and call the "
                               "experts before delta)")
        return out + F.interpolate(self.cross(f_r.float(), f_b.float(), self._e), scale_factor=2, mode="nearest")


def load_cross(path, nets):
    """A P1-au interaction.pt to a CrossNet on DEV in eval mode, hooked to `nets`, and its record."""
    ckpt = torch.load(path, map_location="cpu")
    rec = ckpt["cross_attention"]
    model = CrossNet(ckpt["width"], ckpt.get("groups", pi.GROUPS)).add_cross(rec["expert_channels"], rec["expert_block"])
    model.load_state_dict(ckpt["delta"])
    model = model.to(DEV).eval().requires_grad_(False)
    model.attach(nets, rec["expert_block"])
    return model, {k: v for k, v in ckpt.items() if k != "delta"}


def save_checkpoint(path, model, settings, update, val):
    """paper1_interaction.save_checkpoint's record, plus cross_attention for a P1-au network."""
    torch.save({"delta": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, "width": model.width,
                "groups": pi.GROUPS, "update": update, "validation_loss": val, "settings": settings,
                **({"cross_attention": model.cross_record} if hasattr(model, "cross") else {})}, path)


# ---------------------------------------------------------------------------------------------------------------------------------------
# Targets


def cmd_targets(args):
    """Each pack scene's colour masks, visible counts and depth-order map, from the renders' per-object masks and scene files."""
    import paper1_centre_maps as pcm
    from scipy import ndimage
    folder = ps.run_dir(args)
    pos_dir = pdisc.resolve(args.root, args.positives)
    ring = np.ones((3, 3), bool)
    names, masks, orders, counts = [], [], [], []
    stats = {"scenes": 0, "pixels_in_two_object_masks": 0, "max_coverage_sum": 0.0, "hidden_objects": 0,
             "scenes_with_meeting": 0, "meeting_pixels": 0, "conflict_pixels": 0, "pairs_meeting": 0,
             "pairs_nearer_lower_in_frame": 0, "count_equals_told": 0}
    for k in ps.COUNTS:
        for f in sorted((pos_dir / f"count-{k}").glob("*.png")):
            num = int(f.stem)
            off, renders, _ = next(s for s in pcm.SOURCES if num >= s[0])
            idx = num - off
            scene = json.loads((renders / "scenes" / f"joint_{idx:06d}.json").read_text())
            raw = np.load(renders / "masks" / f"joint_{idx:06d}.npz")["masks"].astype(np.float32) / 255.0
            obj = raw >= COVER
            cols = [o["color"] for o in scene["objects"]]
            depth = [float(o["pixel_coords"][2]) for o in scene["objects"]]
            stats["pixels_in_two_object_masks"] += int((obj.sum(0) >= 2).sum())
            stats["max_coverage_sum"] = max(stats["max_coverage_sum"], float(raw.sum(0).max()))
            m = np.zeros((2, 64, 64), np.uint8)
            c = np.zeros(2, np.uint8)
            for ci, colour in enumerate(("red", "blue")):
                mine = [j for j, col in enumerate(cols) if col == colour]
                for j in mine:
                    m[ci] |= obj[j]
                    stats["hidden_objects"] += int(not obj[j].any())
                c[ci] = min(COUNT_CLASSES - 1, sum(int(obj[j].any()) for j in mine))
            stats["count_equals_told"] += int(c[0] == k and c[1] == k)
            order = np.full((64, 64), -1, np.int8)
            conflict = np.zeros((64, 64), bool)
            reds = [j for j, col in enumerate(cols) if col == "red" and obj[j].any()]
            blues = [j for j, col in enumerate(cols) if col == "blue" and obj[j].any()]
            for r in reds:
                dr = ndimage.binary_dilation(obj[r], ring)
                for b in blues:
                    band = dr & ndimage.binary_dilation(obj[b], ring)
                    if not band.any():
                        continue
                    lab = 1 if depth[r] < depth[b] else 0
                    conflict |= band & (order >= 0) & (order != lab)
                    order[band & (order < 0)] = lab
                    stats["pairs_meeting"] += 1
                    near, far = (r, b) if lab == 1 else (b, r)          # in CLEVR's raised camera a nearer object sits lower
                    stats["pairs_nearer_lower_in_frame"] += int(np.argwhere(obj[near])[:, 0].max() >= np.argwhere(obj[far])[:, 0].max())
            order[conflict] = -1
            stats["conflict_pixels"] += int(conflict.sum())
            stats["meeting_pixels"] += int((order >= 0).sum())
            stats["scenes_with_meeting"] += int((order >= 0).any())
            stats["scenes"] += 1
            names.append(f"count-{k}/{f.name}")
            masks.append(m)
            orders.append(order)
            counts.append(c)
    out = folder / "targets.pt"
    stats.update({"masks_are": "visible" if stats["pixels_in_two_object_masks"] == 0 and stats["max_coverage_sum"] <= 1 + 2 / 255   # 8-bit coverage rounding
                  else "overlapping (amodal or mixed)", "depth_source": "scene file objects[i].pixel_coords[2], CLEVR's camera depth of "
                  "the object centre", "positives": str(pos_dir), "out": str(out)})
    torch.save({"names": names, "masks": torch.from_numpy(np.stack(masks)), "order": torch.from_numpy(np.stack(orders)),
                "counts": torch.from_numpy(np.stack(counts)), "record": stats}, out)
    (folder / "targets.json").write_text(json.dumps(stats, indent=1) + "\n")
    print(json.dumps(stats), flush=True)
    sheet(pos_dir, names, torch.from_numpy(np.stack(masks)), torch.from_numpy(np.stack(orders)), folder / "targets-sheet.png")


def boundary_band(masks):
    """(n, 2, 64, 64) colour masks of 0 and 1 to (n, 1, 64, 64): 1 within BOUNDARY_PIXELS of a red-blue boundary pixel."""
    r, b = masks[:, :1], masks[:, 1:2]
    edge = ((r * F.max_pool2d(b, 3, 1, 1) + b * F.max_pool2d(r, 3, 1, 1)) > 0).float()
    return F.max_pool2d(edge, 2 * BOUNDARY_PIXELS + 1, 1, BOUNDARY_PIXELS)


def sheet(pos_dir, names, masks, orders, out, n=12):
    """Rows of: the scene, its colour masks (red, blue), the depth-order band (red where red is in front, blue where blue is), and
    the boundary band P1-at weights (white), each 64 by 64, shown 3 times larger."""
    meeting = [i for i in range(len(names)) if (orders[i] >= 0).any()]
    picks = meeting[::max(1, len(meeting) // n)][:n]                   # spread over the pack, so every count shows
    band = boundary_band(masks[picks].float())
    rows = []
    for j, i in enumerate(picks):
        pic = np.asarray(Image.open(pos_dir / names[i]).convert("RGB"))
        mk = np.zeros((64, 64, 3), np.uint8)
        mk[..., 0], mk[..., 2] = masks[i, 0].numpy() * 255, masks[i, 1].numpy() * 255
        od = np.zeros((64, 64, 3), np.uint8)
        od[..., 0] = (orders[i] == 1).numpy() * 255
        od[..., 2] = (orders[i] == 0).numpy() * 255
        bd = np.repeat((band[j, 0].numpy() * 255).astype(np.uint8)[..., None], 3, 2)
        rows.append(np.concatenate([pic, mk, od, bd], 1))
    half = (len(rows) + 1) // 2
    left, right = rows[:half], rows[half:] + [np.zeros_like(rows[0])] * (half - len(rows[half:]))
    grid = np.concatenate([np.concatenate(left, 0), np.full((64 * half, 8, 3), 255, np.uint8), np.concatenate(right, 0)], 1)
    Image.fromarray(grid).resize((grid.shape[1] * 3, grid.shape[0] * 3), Image.NEAREST).save(out)


def load_targets(path, names):
    saved = torch.load(path)
    where = {n: i for i, n in enumerate(saved["names"])}
    missing = [n for n in names if n not in where]
    if missing:
        raise SystemExit(f"{len(missing)} training scenes have no targets in {path}, first {missing[0]}")
    idx = [where[n] for n in names]
    return {"masks": saved["masks"][idx], "order": saved["order"][idx], "counts": saved["counts"][idx]}, saved["record"]


# ---------------------------------------------------------------------------------------------------------------------------------------
# The variant's network, heads and loss


def build(variant, width, nets):
    """At the current global seed: delta, the centre head (the base run's order), then this variant's heads, then (P1-au) the
    cross-attention block. Returns (delta, centre head, extra heads (a ModuleDict), features dict filled by forward hooks)."""
    model = (CrossNet(width) if variant == "au" else pi.InteractionNet(width)).to(DEV).train()
    head = nn.Conv2d(width, 2, 1).to(DEV).train()           # the base run's centre head, built right after delta
    feats = {}
    model.dec[-1].register_forward_hook(lambda m, i, o: feats.__setitem__("h", o))
    extra = nn.ModuleDict()
    if variant == "ar":
        extra["count"] = CountHead(2 * width)
        model.mid[-1].register_forward_hook(lambda m, i, o: feats.__setitem__("mid", o))
    if variant == "as":
        extra["mask"] = MapHead(width, 2)
        extra["order"] = MapHead(width, 1)
    extra = extra.to(DEV).train()
    if variant == "ax":                                       # frozen, eval mode, built after everything delta and the heads use
        extra["counter"] = load_counter()
    if variant == "au":
        model.add_cross()
        model.cross.to(DEV).train()
        model.attach(nets)
    return model, head, extra, feats


def load_counter(path=COUNTER):
    """P1-ai's counter (paper1_best_sampler.LearnedCounter's loading lines) as a frozen module in eval mode."""
    import paper1_best_sampler as pbs
    ck = torch.load(path, map_location="cpu")
    net = pbs.CentreCounter(ck["width"])
    net.load_state_dict(ck["net"])
    return net.to(DEV).eval().requires_grad_(False)


def to_counter_input(d):
    """D on the -1 to 1 scale to the counter's 0-to-1 picture: EDM2's decode (x * 127.5 + 128, clipped) / 255, unrounded."""
    return ((d.float() * 127.5 + 128) / 255).clamp(0, 1)


def weighted_training_loss(nets, model, x0, count, sigma, noise, weight_map):
    """paper1_interaction.training_loss with the squared error multiplied by weight_map (n, 1, 64, 64); all ones gives the same
    numbers, since a product with 1.0 is exact."""
    s4 = sigma.view(-1, 1, 1, 1)
    xt = x0 + s4 * noise
    with torch.no_grad():
        d_r, d_b, d_e = pi.expert_guesses(nets, xt, sigma, *pi.count_labels(count))
    d_new = pi.combined(d_r, d_b, d_e, model(xt, sigma, count, d_r, d_b, d_e))
    logvar = model.logvar(sigma)
    return ((pi.loss_weight(s4) / logvar.exp()) * weight_map * (d_new - x0) ** 2 + logvar).mean()


def variant_loss(nets, model, head, extra, feats, x0, count, sigma, noise, maps, tgt, variant, w):
    """The base trainer's loss (denoising plus CENTRE_WEIGHT times the centre term, its own lines) plus this variant's term.
    w: {"count": .., "mask": .., "order": .., "boundary": ..}; a weight of 0 (boundary 1) leaves the base loss exactly."""
    d_new = None
    if variant == "at":
        band = boundary_band(tgt["masks"].float())
        loss = weighted_training_loss(nets, model, x0, count, sigma, noise, 1 + (w["boundary"] - 1) * band)
    elif variant == "ax":
        loss, d_new = pi.training_loss(nets, model, x0, count, sigma, noise, return_d=True)
    else:
        loss = pi.training_loss(nets, model, x0, count, sigma, noise)
    c_term = ((head(feats["h"]) - maps) ** 2).mean()
    loss = loss + w["centre"] * c_term
    log = {"centre_term": float(c_term.detach())}
    if variant == "at":
        log["boundary_share"] = float(band.mean())
    if variant == "ar":
        logits = extra["count"](feats["mid"])
        target = tgt["counts"].long()
        ce = (F.cross_entropy(logits[:, 0], target[:, 0]) + F.cross_entropy(logits[:, 1], target[:, 1])) / 2
        loss = loss + w["count"] * ce
        log.update({"count_term": float(ce.detach()),
                    "count_accuracy": float((logits.detach().argmax(2) == target).float().mean())})
    if variant == "ax":
        win = (sigma >= COUNTER_WINDOW[0]) & (sigma <= COUNTER_WINDOW[1])
        counter = extra["counter"]
        counter.eval()
        if win.any():
            heat = torch.sigmoid(counter(to_counter_input(d_new[win])))
            k_term = ((heat - tgt["cmaps"][win].float()) ** 2).mean()
        else:
            k_term = d_new.sum() * 0
        loss = loss + w["counter"] * k_term
        log.update({"counter_term": float(k_term.detach()) if win.any() else float("nan"), "counter_examples": int(win.sum())})
    if variant == "as":
        m_logits = extra["mask"](feats["h"])
        m_term = F.binary_cross_entropy_with_logits(m_logits, tgt["masks"].float())
        o_logits = extra["order"](feats["h"])[:, 0]
        valid = tgt["order"] >= 0
        if valid.any():
            o_term = F.binary_cross_entropy_with_logits(o_logits[valid], tgt["order"][valid].float())
            o_acc = float(((o_logits.detach()[valid] > 0).long() == tgt["order"][valid].long()).float().mean())
        else:
            o_term, o_acc = o_logits.sum() * 0, float("nan")
        loss = loss + w["mask"] * m_term + w["order"] * o_term
        log.update({"mask_term": float(m_term.detach()), "order_term": float(o_term.detach()), "order_accuracy": o_acc,
                    "order_pixels": int(valid.sum())})
    return loss, log


def batch_targets(targets, idx):
    return {k: v[idx].to(DEV) for k, v in targets.items()}


def weights_of(args):
    return {"centre": args.centre_weight, "count": args.count_weight, "mask": args.mask_weight, "order": args.order_weight,
            "boundary": args.boundary_factor, "counter": args.counter_weight}


# ---------------------------------------------------------------------------------------------------------------------------------------
# train


def cmd_train(args):
    """paper1_interaction.cmd_train's centre-head path (the base run's lines in the base run's order) with the variant's term."""
    folder = ps.run_dir(args)
    pos_dir = pdisc.resolve(args.root, args.positives)
    pics, counts, names = pdisc.load_folder(pos_dir)
    train_idx, val_idx = pi.split_scenes(pics, names)
    shared = {names[i] for i in train_idx} & {names[i] for i in val_idx}
    if shared:
        raise SystemExit(f"{len(shared)} scenes on both sides of the split")
    tr_x, tr_c = pics[train_idx], counts[train_idx]
    val = pi.validation_set(pics[val_idx], counts[val_idx])
    nets, encoder = ps.load_three(args)
    if args.centre_weight <= 0:
        raise SystemExit("every variant keeps the centre head: --centre-weight must be above 0 (the base run's 10)")

    torch.manual_seed(args.seed)
    model, head, extra, feats = build(args.variant, args.width, nets)
    maps, saved_maps = pi.centre_maps([names[i] for i in train_idx], args.centre_maps)
    targets, t_record = load_targets(pdisc.resolve(args.root, args.targets), [names[i] for i in train_idx])
    if args.variant == "ax":
        targets["cmaps"], c_record = load_counter_maps(pdisc.resolve(args.root, args.counter_maps), [names[i] for i in train_idx])
    opt = torch.optim.Adam(list(model.parameters()) + list(head.parameters()) + trainable(extra), lr=args.lr, betas=pi.BETAS)
    w = weights_of(args)
    base_weights = sum(p.numel() for n, p in model.named_parameters() if not n.startswith(("logvar_linear", "cross.")))
    settings = {"positives": args.positives, "positives_count": len(names), "train_scenes": len(train_idx),
                "validation_scenes": len(val_idx), "validation_names": [names[i] for i in val_idx],
                "split_rule": f"identical pictures grouped; groups in render-index order; every {pi.VAL_NTH}th group (ranks 0, {pi.VAL_NTH}, ...) held out",
                "updates": args.updates, "batch": args.batch, "lr": args.lr, "betas": list(pi.BETAS), "seed": args.seed,
                "width": args.width, "groups": pi.GROUPS, "P_mean": pi.P_MEAN, "P_std": pi.P_STD, "sigma_data": pi.SIGMA_DATA,
                "loss_source": pi.LOSS_SOURCE, "val_every": args.val_every, "val_draws": pi.VAL_DRAWS, "val_seed": pi.VAL_SEED,
                "delta_weights": pi.weight_count(model), "delta_weights_base_layers": base_weights,
                "uncertainty_weights": pi.weight_count(model, True) - pi.weight_count(model),
                "red_net": args.red_net, "blue_net": args.blue_net, "empty_net": args.empty_net,
                "centre_weight": args.centre_weight,
                "centre_head": f"a 1 by 1 convolution from delta's last 64 by 64 block ({args.width} channels) to 2 maps, red's and blue's "
                               "object centres; trained with delta, not saved in interaction.pt, never used when sampling",
                "centre_loss": "centre_weight times the mean squared error of the two maps over pixels and scenes, at every noise level "
                               "of the batch",
                "centre_maps": args.centre_maps, "centre_blob_pixels": saved_maps["blob_pixels"],
                "centre_maps_mask_check": {"scenes": saved_maps["mask_check"]["scenes"],
                                           "mismatched": len(saved_maps["mask_check"]["mismatched"])},
                "inductive_variant": CODES[args.variant], "inductive_targets": args.targets,
                "inductive_targets_record": {k: t_record[k] for k in ("masks_are", "depth_source", "hidden_objects",
                                                                      "scenes_with_meeting", "count_equals_told", "scenes")},
                "head_weights": sum(p.numel() for p in trainable(extra)),
                "cross_attention_weights": sum(p.numel() for p in model.cross.parameters()) if args.variant == "au" else 0}
    if args.variant == "ar":
        settings.update({"count_weight": args.count_weight, "count_head": "on delta's 32 by 32 bottleneck (2w channels): 1x1 conv "
                         f"to {COUNT_HEAD_DIM}, SiLU, two 3x3 stride-2 convs (SiLU), mean over 8x8, linear to 2 x {COUNT_CLASSES}",
                         "count_target": "each colour's number of objects with a visible pixel (classes 0 to 4); cross-entropy averaged "
                                         "over the two colours, every noise level",
                         "count_target_equals_told_share": t_record["count_equals_told"] / max(1, t_record["scenes"])})
    if args.variant == "as":
        settings.update({"mask_weight": args.mask_weight, "order_weight": args.order_weight,
                         "mask_head": f"3x3 conv from delta's last 64x64 block to {MASK_HEAD_DIM}, SiLU, 1x1 conv to 2 maps",
                         "order_head": f"3x3 conv to {MASK_HEAD_DIM}, SiLU, 1x1 conv to 1 map (1 = red in front)",
                         "mask_target": "each colour's visible object mask (renders hold visible masks only; no hidden parts)",
                         "order_target": "pixels within 1 of both a red and a blue object's visible mask; 1 where the red object's "
                                         "camera depth (scene pixel_coords[2]) is smaller; pixels two pairs disagree on left out"})
    if args.variant == "at":
        settings.update({"boundary_factor": args.boundary_factor, "boundary_pixels": BOUNDARY_PIXELS,
                         "boundary_rule": "squared error times the factor within 2 pixels (5x5 square) of a red pixel next to a blue "
                                          "one (8 neighbours) or the reverse, from the target scene's colour masks; 1 elsewhere; "
                                          "validation unweighted, as the base"})
    if args.variant == "au":
        settings.update({"cross_attention": model.cross_record})
    if args.variant == "ax":
        settings.update({"counter_weight": args.counter_weight, "counter": args.counter, "counter_window": list(COUNTER_WINDOW),
                         "counter_weights_frozen": sum(p.numel() for p in extra["counter"].parameters()),
                         "counter_input": "(D_new * 127.5 + 128) / 255 clamped to 0-1, unrounded (EDM2 decode); the counter adds its "
                                          "own mean-empty difference",
                         "counter_target": "counter-maps.pt: Gaussian bumps of 1.5 pixels, peak 1 at each object's visible-mask mean "
                                           "centre rounded to a pixel (the counter's training convention)",
                         "counter_maps": args.counter_maps, "counter_maps_record": c_record,
                         "counter_loss": "mean squared error of sigmoid heatmaps against the maps over the examples with sigma in the "
                                         "window (0 if none), times counter_weight; gradients reach delta through D_new only"})
    print(json.dumps({k: v for k, v in settings.items() if k != "validation_names"}), flush=True)
    wb = None
    if args.wandb:
        try:
            import wandb
            wb = wandb.init(entity=pi.WANDB_ENTITY, project=pi.WANDB_PROJECT, job_type="paper1-methodA",
                            config={k: v for k, v in settings.items() if k != "validation_names"}, **pi.wandb_labels(args))
            if getattr(args, "wandb_title", None):
                wb.config.update({"code_name": args.run})
        except Exception as error:   # the curves still go to train.json
            print(json.dumps({"wandb": f"not logging: {error}"}), flush=True)
    monitor = None
    if args.eval_every > 0:
        import paper1_monitor
        monitor = paper1_monitor.MethodAMonitor(nets, encoder, folder, wb, seeds=args.eval_seeds, split=args.eval_split,
                                                reference=args.eval_reference)
        if wb is not None:
            wb.config.update({"eval_every": args.eval_every, "eval_seeds": args.eval_seeds, "eval_split": args.eval_split,
                              "eval_reference": args.eval_reference, "eval_applications": paper1_monitor.APPLICATIONS})

    val_curve, best = [], {"update": None, "validation_loss": math.inf}

    def validate(update):
        model.eval()
        v = pi.validation_loss(nets, model, val)
        model.train()
        val_curve.append({"update": update, "validation_loss": round(v, 6)})
        if v < best["validation_loss"]:
            best.update(update=update, validation_loss=v)
            save_checkpoint(folder / "interaction.pt", model, settings, update, v)
        print(json.dumps({"update": update, "validation_loss": round(v, 6), "best_update": best["update"]}), flush=True)
        if wb is not None:
            wb.log({"validation_loss": v}, step=update)

    validate(0)
    if monitor is not None:
        monitor.evaluate(model, 0)
    gen = torch.Generator().manual_seed(args.seed)
    losses, logs, begin, rate, stopped_at = [], [], time.time(), None, None
    if args.patience < 0:
        raise SystemExit("--patience must be 0 or more")
    if args.patience > 0:
        settings.update({"patience": args.patience,
                         "patience_rule": "training stops at a validation reading that comes this many updates or more after the "
                                          "lowest validation loss so far; the kept checkpoint's rule is unchanged"})
        if wb is not None:
            wb.config.update({"patience": args.patience})
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    for update in range(1, args.updates + 1):
        idx = torch.randint(len(tr_x), (args.batch,), generator=gen)                 # positives with replacement
        sigma = pi.draw_sigma(args.batch, gen)
        noise = torch.randn((args.batch, 3, 64, 64), generator=gen)
        loss, log = variant_loss(nets, model, head, extra, feats, tr_x[idx].to(DEV), tr_c[idx].to(DEV), sigma.to(DEV),
                                 noise.to(DEV), maps[idx].to(DEV), batch_targets(targets, idx), args.variant, w)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
        logs.append(log)
        if wb is not None and update % 10 == 0:
            wb.log({"loss": float(np.mean(losses[-10:])),
                    **{k: float(np.nanmean([l[k] for l in logs[-10:]])) for k in log}}, step=update)
        if update == pdisc.TIMING_UPDATES:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            rate = (time.time() - begin) / update
            pdisc.stop_if_over(folder, {"stage": "methodA-train", "seconds_per_update": round(rate, 5),
                                        "hours_per_1000_updates": round(rate * 1000 / 3600, 4), "updates": args.updates,
                                        "already_gpu_hours": args.already_gpu_hours, "other_gpu_hours": args.other_gpu_hours,
                                        "projected_gpu_hours": pdisc.projection(rate, args.updates, args.already_gpu_hours,
                                                                                args.other_gpu_hours),
                                        "peak_gpu_mib": (round(torch.cuda.max_memory_allocated() / 2 ** 20)
                                                         if torch.cuda.is_available() else None)},
                               stop_override=args.gpu_hours_stop)
        if update % args.val_every == 0 or update == args.updates:
            validate(update)
        stop_now = (args.patience > 0 and val_curve[-1]["update"] == update and best["update"] is not None
                    and update - best["update"] >= args.patience)
        if monitor is not None and (update % args.eval_every == 0 or update == args.updates or stop_now):
            monitor.evaluate(model, update)
        if stop_now:
            stopped_at = update
            print(json.dumps({"stopped_early_at": update, "best_update": best["update"], "patience": args.patience}), flush=True)
            break
        if update % 1000 == 0 or update <= 3:
            print(json.dumps({"update": update, "loss": round(losses[-1], 6),
                              **{k: round(float(np.nanmean([l[k] for l in logs[-50:]])), 6) for k in log}}), flush=True)
    seconds = time.time() - begin
    every = pi.LOSS_CURVE_EVERY
    result = {"updates": stopped_at if stopped_at is not None else args.updates, "updates_asked": args.updates,
              "stopped_early_at": stopped_at, "seconds": round(seconds, 1), "seconds_per_update_first_200": rate,
              "peak_gpu_mib": round(torch.cuda.max_memory_allocated() / 2 ** 20) if torch.cuda.is_available() else None,
              "loss_curve_every": every,
              "loss_curve": [round(float(np.mean(losses[i:i + every])), 6) for i in range(0, len(losses), every)],
              "validation_curve": val_curve, "validation_loss_plain_sum": val_curve[0]["validation_loss"],
              "best_update": best["update"], "best_validation_loss": round(best["validation_loss"], 6),
              "checkpoint": str(folder / "interaction.pt"), "settings": settings, "device": ps.device_name(),
              "wandb_run": wb.url if wb is not None else None,
              "term_curves": {k: [round(float(np.nanmean([l[k] for l in logs[i:i + every]])), 6) for i in range(0, len(logs), every)]
                              for k in (logs[0] if logs else {})}}
    if monitor is not None:
        result["monitor"] = monitor.summary(seconds)
    result["centre_curve"] = result["term_curves"].get("centre_term", [])
    torch.save(head.state_dict(), folder / "centre-head.pt")
    heads = {k: v for k, v in extra.state_dict().items() if not k.startswith("counter.")}
    if heads:
        torch.save(heads, folder / f"{args.variant}-heads.pt")
    (folder / "train.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({k: result[k] for k in ("updates", "seconds", "best_update", "best_validation_loss", "validation_loss_plain_sum")}),
          flush=True)
    if wb is not None:
        wb.finish()


# ---------------------------------------------------------------------------------------------------------------------------------------
# check: one update with the new term off equals the base trainer's update


def cmd_check(args):
    folder = ps.run_dir(args)
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    pos_dir = pdisc.resolve(args.root, args.positives)
    pics, counts, names = pdisc.load_folder(pos_dir)
    train_idx, _ = pi.split_scenes(pics, names)
    tr_x, tr_c = pics[train_idx], counts[train_idx]
    nets, _ = ps.load_three(args)
    maps, _ = pi.centre_maps([names[i] for i in train_idx], args.centre_maps)
    targets, t_record = load_targets(pdisc.resolve(args.root, args.targets), [names[i] for i in train_idx])
    targets["cmaps"], _ = load_counter_maps(pdisc.resolve(args.root, args.counter_maps), [names[i] for i in train_idx])
    gen = torch.Generator().manual_seed(args.seed)                   # the first update's draws, as the trainer makes them
    idx = torch.randint(len(tr_x), (args.batch,), generator=gen)
    sigma = pi.draw_sigma(args.batch, gen)
    noise = torch.randn((args.batch, 3, 64, 64), generator=gen)
    x0, cb, sg, nz, mp = tr_x[idx].to(DEV), tr_c[idx].to(DEV), sigma.to(DEV), noise.to(DEV), maps[idx].to(DEV)
    tg = batch_targets(targets, idx)

    def base_update():
        """paper1_interaction.cmd_train's lines for --centre-weight 10 (model, head, hook, Adam, the loss, the step)."""
        torch.manual_seed(args.seed)
        model = pi.InteractionNet(args.width).to(DEV).train()
        head = nn.Conv2d(args.width, 2, 1).to(DEV).train()
        feats = {}
        model.dec[-1].register_forward_hook(lambda m, i, o: feats.__setitem__("h", o))
        opt = torch.optim.Adam(list(model.parameters()) + list(head.parameters()), lr=args.lr, betas=pi.BETAS)
        loss = pi.training_loss(nets, model, x0, cb, sg, nz)
        c_term = ((head(feats["h"]) - mp) ** 2).mean()
        loss = loss + CENTRE_WEIGHT * c_term
        opt.zero_grad()
        loss.backward()
        grads = {**{f"delta.{n}": p.grad.detach().clone() for n, p in model.named_parameters()},
                 **{f"centre.{n}": p.grad.detach().clone() for n, p in head.named_parameters()}}
        opt.step()
        after = {**{f"delta.{n}": p.detach().clone() for n, p in model.named_parameters()},
                 **{f"centre.{n}": p.detach().clone() for n, p in head.named_parameters()}}
        return float(loss.detach()), grads, after

    def variant_update(variant, w):
        torch.manual_seed(args.seed)
        model, head, extra, feats = build(variant, args.width, nets)
        opt = torch.optim.Adam(list(model.parameters()) + list(head.parameters()) + trainable(extra), lr=args.lr, betas=pi.BETAS)
        loss, log = variant_loss(nets, model, head, extra, feats, x0, cb, sg, nz, mp, tg, variant, w)
        opt.zero_grad()
        loss.backward()
        grads = {**{f"delta.{n}": p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None},
                 **{f"centre.{n}": p.grad.detach().clone() for n, p in head.named_parameters()}}
        opt.step()
        after = {**{f"delta.{n}": p.detach().clone() for n, p in model.named_parameters()},
                 **{f"centre.{n}": p.detach().clone() for n, p in head.named_parameters()}}
        counts_ = {"delta_weights": pi.weight_count(model),
                   "delta_base_layers": sum(p.numel() for n, p in model.named_parameters() if not n.startswith(("logvar_linear", "cross."))),
                   "cross_attention": sum(p.numel() for p in model.cross.parameters()) if variant == "au" else 0,
                   "heads": sum(p.numel() for p in trainable(extra)),
                   "counter_frozen": sum(p.numel() for p in extra["counter"].parameters()) if "counter" in extra else 0,
                   "centre_head": sum(p.numel() for p in head.parameters())}
        if hasattr(model, "_expert"):
            model._expert.clear()
        return float(loss.detach()), grads, after, log, counts_

    def compare(a, b):
        la, ga, aa = a[:3]
        lb, gb, ab = b[:3]
        shared = [k for k in ga if k in gb]
        missing = [k for k in ga if k not in gb]
        g = max(float((ga[k] - gb[k]).abs().max()) for k in shared)
        g_rel = max(float((ga[k] - gb[k]).abs().max() / (ga[k].abs().max() + 1e-30)) for k in shared)
        p = max(float((aa[k] - ab[k]).abs().max()) for k in shared)
        return {"loss_base": la, "loss_variant": lb, "loss_abs_diff": abs(la - lb), "grad_max_abs_diff": g,
                "grad_max_rel_diff": g_rel, "weights_after_step_max_abs_diff": p, "shared_tensors": len(shared),
                "base_tensors_missing": len(missing)}

    base = base_update()
    floor = compare(base, base_update())
    off = {"centre": CENTRE_WEIGHT, "count": 0.0, "mask": 0.0, "order": 0.0, "boundary": 1.0, "counter": 0.0}
    on = {"centre": CENTRE_WEIGHT, "count": COUNT_WEIGHT, "mask": MASK_WEIGHT, "order": ORDER_WEIGHT, "boundary": BOUNDARY_FACTOR,
          "counter": COUNTER_WEIGHT}
    if args.variants:
        variants = [v for v in args.variants.split(",")]
    else:
        variants = list(VARIANTS)
    out = {"batch": args.batch, "seed": args.seed, "device": ps.device_name(), "base_run_twice": floor, "variants": {}}
    tol = {"loss_abs_diff": 1e-6, "grad_max_rel_diff": 1e-5, "weights_after_step_max_abs_diff": 1e-6}
    ok_all = True
    for v in variants:
        z = variant_update(v, off)
        c = compare(base, z)
        ok = all(c[k] <= t for k, t in tol.items()) and c["base_tensors_missing"] == 0
        ok_all &= ok
        live = variant_update(v, on)
        out["variants"][CODES[v]] = {"new_term_off": c, "identical_within_tolerance": ok, "terms_off": z[3],
                                     "loss_with_term_on": live[0], "terms_on": live[3], "weights": z[4]}
        print(json.dumps({CODES[v]: out["variants"][CODES[v]]}), flush=True)
    out.update({"tolerance": tol, "all_identical": ok_all, "targets_record": t_record})
    (folder / "check.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({"all_identical": ok_all}), flush=True)
    return 0 if ok_all else 1


def trainable(extra):
    return [p for p in extra.parameters() if p.requires_grad]


# ---------------------------------------------------------------------------------------------------------------------------------------
# P1-ax's targets: the true centre maps in the counter's convention


def cmd_counter_maps(args):
    """For each pack scene, red's and blue's centre maps as the counter was trained on them (paper1_best_sampler.centre_targets:
    bumps of 1.5 pixels, peak 1 at the rounded centre; centre = mean of the object's visible mask pixels, cover >= 0.5), and the
    counter's own error on the clean pack pictures against these maps and against the centre head's unrounded maps."""
    import paper1_centre_maps as pcm
    import paper1_best_sampler as pbs
    folder = ps.run_dir(args)
    pos_dir = pdisc.resolve(args.root, args.positives)
    names, maps = [], []
    for k in ps.COUNTS:
        for f in sorted((pos_dir / f"count-{k}").glob("*.png")):
            cols, masks, _, _ = pcm.objects(int(f.stem))
            centres = [[], []]
            for col, m in zip(cols, masks):
                if col in ("red", "blue") and m.any():
                    cy, cx = np.argwhere(m).mean(0)
                    centres[0 if col == "red" else 1].append((float(cy), float(cx)))
            names.append(f"count-{k}/{f.name}")
            maps.append(pbs.centre_targets(centres, False))
    maps = torch.from_numpy(np.stack(maps))
    pics, _, pnames = pdisc.load_folder(pos_dir)
    assert pnames == names
    head_maps, _ = pi.centre_maps(names, args.centre_maps)
    net = load_counter(args.counter)
    with torch.no_grad():
        heat = torch.cat([torch.sigmoid(net(to_counter_input(pics[i:i + 256].to(DEV)))).cpu() for i in range(0, len(pics), 256)])
    record = {"scenes": len(names), "blob_pixels": COUNTER_BLOB, "peak": "1 at the rounded centre", "counter": str(args.counter),
              "clean_pack_counter_mse_vs_these_maps": round(float(((heat - maps) ** 2).mean()), 6),
              "clean_pack_counter_mse_vs_centre_head_maps": round(float(((heat - head_maps) ** 2).mean()), 6),
              "max_abs_diff_these_vs_centre_head_maps": round(float((maps - head_maps).abs().max()), 4),
              "mean_sq_of_these_maps": round(float((maps ** 2).mean()), 6),
              "rule": "paper1_best_sampler.centre_targets on visible-mask mean centres (cover >= 0.5)"}
    torch.save({"names": names, "maps": maps.half(), "record": record}, folder / "counter-maps.pt")
    (folder / "counter-maps.json").write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps(record), flush=True)


def load_counter_maps(path, names):
    saved = torch.load(path)
    where = {n: i for i, n in enumerate(saved["names"])}
    missing = [n for n in names if n not in where]
    if missing:
        raise SystemExit(f"{len(missing)} training scenes have no counter maps in {path}, first {missing[0]}")
    return saved["maps"][[where[n] for n in names]], saved["record"]


# ---------------------------------------------------------------------------------------------------------------------------------------
# screen: paper1_best_sampler.py sample, able to load a P1-au checkpoint


def cmd_screen(argv):
    import paper1_best_sampler as pbs
    import paper1_layout_repair as lr
    plain = pbs.load_correction

    def load_correction(args, nets):
        if args.correction != "centre" or "cross_attention" not in torch.load(args.checkpoint, map_location="cpu"):
            return plain(args, nets)
        model, rec = load_cross(args.checkpoint, nets)
        return (lambda k, n: pi.interaction_denoiser(nets, model, k, n, applications=lr.APPLICATIONS)), \
            {"correction": "centre", "checkpoint": str(args.checkpoint), "checkpoint_update": rec.get("update"),
             "cross_attention": rec["cross_attention"]}

    pbs.load_correction = load_correction
    return pbs.main(["sample"] + list(argv))


# ---------------------------------------------------------------------------------------------------------------------------------------


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)

    def common(p):
        p.add_argument("--run", required=True)
        p.add_argument("--root", default=str(ps.PAPER1_ROOT))
        p.add_argument("--positives", default=str(POSITIVES))
        return p

    def nets_args(p):
        p.add_argument("--red-net", default=str(ps.RED_NET))
        p.add_argument("--blue-net", default=str(ps.BLUE_NET))
        p.add_argument("--empty-net", default=str(ps.EMPTY_NET))
        p.add_argument("--edm2", default=str(ps.EDM2_DIR))
        p.add_argument("--centre-maps", default=str(pi.CENTRE_MAPS))
        p.add_argument("--targets", default=str(TARGETS))
        p.add_argument("--counter", default=str(COUNTER))
        p.add_argument("--counter-maps", default=str(COUNTER_MAPS))
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--width", type=int, default=192, help="delta's base width (the base run's 192)")
        p.add_argument("--lr", type=float, default=pi.LR)
        return p

    common(sub.add_parser("targets"))
    p = common(sub.add_parser("counter-maps"))
    p.add_argument("--centre-maps", default=str(pi.CENTRE_MAPS))
    p.add_argument("--counter", default=str(COUNTER))

    p = nets_args(common(sub.add_parser("check")))
    p.add_argument("--batch", type=int, default=16, help="the batch of the one update compared (default 16: fits a 12 GB card)")
    p.add_argument("--variants", default=None, help="comma-separated variants to check (default: all)")

    p = nets_args(common(sub.add_parser("train")))
    p.add_argument("--variant", choices=VARIANTS, required=True)
    p.add_argument("--batch", type=int, default=pi.BATCH)
    p.add_argument("--updates", type=int, default=48000)
    p.add_argument("--val-every", type=int, default=pi.VAL_EVERY)
    p.add_argument("--centre-weight", type=float, default=CENTRE_WEIGHT)
    p.add_argument("--count-weight", type=float, default=COUNT_WEIGHT)
    p.add_argument("--mask-weight", type=float, default=MASK_WEIGHT)
    p.add_argument("--order-weight", type=float, default=ORDER_WEIGHT)
    p.add_argument("--boundary-factor", type=float, default=BOUNDARY_FACTOR)
    p.add_argument("--counter-weight", type=float, default=COUNTER_WEIGHT)
    p.add_argument("--patience", type=int, default=8000)
    p.add_argument("--already-gpu-hours", type=float, default=0.0)
    p.add_argument("--other-gpu-hours", type=float, default=0.0)
    p.add_argument("--gpu-hours-stop", type=float, default=None)
    p.add_argument("--no-wandb", dest="wandb", action="store_false")
    p.add_argument("--wandb-title", default=None)
    p.add_argument("--wandb-notes", default=None)
    p.add_argument("--wandb-tags", default=None)
    p.add_argument("--wandb-group", default=None)
    p.add_argument("--eval-every", type=int, default=0)
    p.add_argument("--eval-seeds", type=int, default=48)
    p.add_argument("--eval-split", default=str(ps.PAPER1_ROOT / "paper1-first-lone-red" / "split.json"))
    p.add_argument("--eval-reference", default=str(ps.PAPER1_ROOT / "paper1-methodA-joint4-w192-u48k" / "interaction.pt"))
    return ap


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv and argv[0] == "screen":
        return cmd_screen(argv[1:])
    args = build_parser().parse_args(argv)
    return {"targets": cmd_targets, "counter-maps": cmd_counter_maps, "check": cmd_check, "train": cmd_train}[args.stage](args)


if __name__ == "__main__":
    sys.exit(main() or 0)
