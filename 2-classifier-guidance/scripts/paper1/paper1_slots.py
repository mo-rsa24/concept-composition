#!/usr/bin/env python3
"""Paper 1, queue item P1-y: one slot per asked object inside the correction network, after DETR (Carion et al., ECCV 2020) and
OcclusionFormer (arXiv 2605.21343, ICML 2026).

What changes from Method A (paper1_interaction.py, InteractionNet at width 192), and nothing else:
  delta keeps every Method A layer, built first in the same order, so at the same seed those layers start with Method A's weights.
  After the two residual blocks at 32 by 32 (2w channels), a slot block is added:
    1. the 32 by 32 map is average-pooled to 16 by 16, normalised (GroupNorm with the conditioning's scale and shift, SiLU) and
       projected by a 1 by 1 convolution to SLOT_DIM (128) channels: 256 positions, each given DETR's fixed 2-D sine position code;
    2. six slot queries, learned vectors, three for red objects and three for blue (slot j of a colour is "object j"), each plus a
       linear map of the conditioning vector (noise level and asked count); only the first k slots of each colour are active when
       the asked count is k, so there is one slot per asked object;
    3. SLOT_LAYERS (2) DETR decoder layers: self-attention among the active slots, cross-attention from the slots to the 256
       positions, a small MLP (pre-norm, residual), SLOT_HEADS (4) heads;
    4. each slot predicts a coarse mask at 16 by 16 (the dot product of its projected vector with each projected position, as
       DETR's and MaskFormer's mask heads do) and a centre, the soft-argmax of that mask's logits over the 16 by 16 cell centres,
       so the centre and the mask cannot disagree;
    5. feedback into the convolutional decoder: the active slots' sigmoid masks (6 maps, inactive slots zero) and the slots'
       painted features (each slot's projected vector spread over its own sigmoid mask, summed over slots: 128 channels) are joined,
       passed through a 1 by 1 convolution to 2w channels that starts at zero, upsampled to 32 by 32 and added to the 32 by 32 map,
       just before Method A's upsample and skip join. At the start the block adds exactly 0, so the untrained network is Method A's.
  Weights: Method A at width 192 has 9,935,939; the slot block adds the count printed by `train` (settings.slot_weights).

The auxiliary loss (DETR's set loss). For every training example, per colour, the k active slots are matched one to one with the
renderer's k objects of that colour by the lowest total cost over all k! assignments (k is at most 3, so all 6 orderings are tried,
which is the Hungarian answer exactly), the cost of slot s for object o being
    CENTRE_L1_WEIGHT * mean |centre_s - centre_o| (row and column on 0 to 1)  +  MASK_BCE_WEIGHT * BCE(mask logits_s, coverage_o),
coverage_o the share of each 4 by 4 pixel cell covered by the object's visible mask. The matched costs averaged over objects form the
slot term, added to Method A's denoising loss times AUX_WEIGHT (0.1). An object with no visible pixel (none in the 7,274 training
scenes) would keep its mask term against an empty mask and lose its centre term. The slot term is computed at every noise level of
the batch, without the denoising term's lambda(sigma) weighting. Its size is logged beside the denoising term's weighted error so it
can be seen that the denoising term dominates.

The targets (the targets subcommand). For each scene of the joint pack, paper1_centre_maps.objects gives the render's per-object
visible masks at 64 by 64 (a pixel belongs to an object when at least half covered) and colours; each object's centre is the mean row
and column of its visible pixels, as (index + 0.5) / 64; its coverage is the 4 by 4 average of its mask. Written to
paper1-p1y-slot-targets/targets.pt with the pack names, so training reads the same scenes in the same order.

Training is Method A's (paper1_interaction.cmd_train) for every draw: the same pack, the same held-out tenth, the same generator
seeded with --seed drawing the same positives, sigmas and noise in the same order, Adam at the same rate and betas, the same
validation loss on the same fixed draws, the same rule for the kept checkpoint (lowest validation loss, interaction.pt). The
differences are the slot block and the slot term. Options Method A has and this file does not: the adversarial term, the presence
term, the high-noise draws, attention16, the two-count input, EMA, the centre head; none were in the candidate's run.

Resuming after a node failure. Every --resume-every updates (default 1000) the trainer writes resume.pt atomically: delta's weights,
Adam's state, the training generator's state, the update, the loss and slot logs, the validation curve and best reading, the
monitor's cost counters and the W&B run id. A train command whose run folder holds resume.pt continues from it (the validation at
update 0 and the cost stop are not repeated), and the kept interaction.pt from before the failure stays. --fresh ignores it.

Sampling (sample) is Method A's (paper1_interaction.interaction_denoiser, Heun at 32 steps, paper1_sample.starting_noise at each
seed), with --delta-applications 2 (twice per step) as the current default: the slot block is part of delta and runs on every call.

Usage (cluster, through paper1_gpu.sbatch; folders absolute or under /datasets/mmolefe/poe_repair_min/paper1/):
  python paper1_slots.py targets --run paper1-p1y-slot-targets
  python paper1_slots.py train --run paper1-p1y-slots --positives paper1-pack-joint4-touching/s1 --seed 0 --updates 48000 --width 192
  python paper1_slots.py sample --run paper1-p1y-slots/rows --checkpoint paper1-p1y-slots/interaction.pt --delta-applications 2 \
      --split paper1-first-lone-red/split.json --set tuning --side touching --counts 1,2,3 --limit 128
  python paper1_slots.py sheet --run paper1-p1y-slots --checkpoint paper1-p1y-slots/interaction.pt --positives ...
"""
import argparse
import itertools
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paper1_sample as ps  # noqa: E402
import paper1_disc as pdisc  # noqa: E402
import paper1_interaction as pi  # noqa: E402

DEV = ps.DEV
SLOT_DIM = 128
SLOT_HEADS = 4
SLOT_LAYERS = 2
MAX_SLOTS = 3                 # per colour; slot j of a colour is active when the asked count is above j
COLOURS = ("red", "blue")
GRID = 16                     # the slots read and predict at 16 by 16
AUX_WEIGHT = 0.1              # the slot term's weight against the denoising term
CENTRE_L1_WEIGHT = 5.0        # DETR's box L1 weight, used for the centre
MASK_BCE_WEIGHT = 1.0
HIT_PIXELS = 4.0              # a matched slot "finds" its object when its centre is within this many pixels (of 64)
RESUME_EVERY = 1000
TARGETS = ps.PAPER1_ROOT / "paper1-p1y-slot-targets" / "targets.pt"
METHOD_A_WEIGHTS_W192 = 9935939   # paper1-methodA-joint4-w192-u48k/train.json settings.delta_weights


# ---------------------------------------------------------------------------------------------------------------------------------------
# The slot block


def sine_positions(n=GRID, d=SLOT_DIM, temperature=10000.0):
    """DETR's fixed 2-D sine position code for an n by n grid: d/2 channels for the row, d/2 for the column; (n * n, d)."""
    half = d // 2
    freqs = temperature ** (2 * (torch.arange(half) // 2) / half)
    rows, cols = torch.meshgrid(torch.arange(n).float() + 0.5, torch.arange(n).float() + 0.5, indexing="ij")
    out = []
    for coord in (rows, cols):
        a = coord.flatten()[:, None] / n * 2 * math.pi / freqs
        out.append(torch.stack([a[:, 0::2].sin(), a[:, 1::2].cos()], 2).flatten(1))
    return torch.cat(out, 1)


def cell_centres(n=GRID):
    """(n * n, 2) row and column of each cell's centre on 0 to 1: ((i + 0.5) / n, (j + 0.5) / n), in raster order."""
    rows, cols = torch.meshgrid(torch.arange(n).float(), torch.arange(n).float(), indexing="ij")
    return torch.stack([(rows.flatten() + 0.5) / n, (cols.flatten() + 0.5) / n], 1)


class SlotLayer(nn.Module):
    """One DETR decoder layer, pre-norm: self-attention among the active slots, cross-attention to the grid, an MLP."""

    def __init__(self, d=SLOT_DIM, heads=SLOT_HEADS):
        super().__init__()
        self.n1, self.self_attn = nn.LayerNorm(d), nn.MultiheadAttention(d, heads, batch_first=True)
        self.n2, self.cross = nn.LayerNorm(d), nn.MultiheadAttention(d, heads, batch_first=True)
        self.n3, self.mlp = nn.LayerNorm(d), nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, q, mem, pos, inactive):
        h = self.n1(q)
        q = q + self.self_attn(h, h, h, key_padding_mask=inactive, need_weights=False)[0]
        q = q + self.cross(self.n2(q), mem + pos, mem, need_weights=False)[0]
        return q + self.mlp(self.n3(q))


class SlotNet(pi.InteractionNet):
    """Method A's delta with the slot block (module docstring). After every forward, self.last holds the slots' outputs:
    logits (n, 6, 256) mask logits, centres (n, 6, 2) row and column on 0 to 1, active (n, 6)."""

    def __init__(self, width=pi.WIDTH, groups=pi.GROUPS):
        super().__init__(width, groups)                     # Method A's layers first, in Method A's order
        w2, d, s = 2 * width, SLOT_DIM, len(COLOURS) * MAX_SLOTS
        self.slot_norm, self.slot_film = nn.GroupNorm(groups, w2), nn.Linear(pi.EMB, 2 * w2)
        self.slot_in = nn.Conv2d(w2, d, 1)
        self.slot_queries = nn.Parameter(torch.randn(s, d) * 0.02)
        self.slot_cond = nn.Linear(pi.EMB, d)
        self.slot_layers = nn.ModuleList([SlotLayer(d) for _ in range(SLOT_LAYERS)])
        self.slot_out_norm = nn.LayerNorm(d)
        self.mask_q, self.mask_k = nn.Linear(d, d), nn.Linear(d, d)
        self.slot_value = nn.Linear(d, d)
        self.feedback = nn.Conv2d(d + s, w2, 1)
        nn.init.zeros_(self.feedback.weight)
        nn.init.zeros_(self.feedback.bias)
        self.register_buffer("pos16", sine_positions(), persistent=False)
        self.register_buffer("cells", cell_centres(), persistent=False)
        self.register_buffer("slot_index", torch.arange(MAX_SLOTS).repeat(len(COLOURS)), persistent=False)
        self.last = None

    def slots(self, h32, e, count):
        n, d = len(h32), SLOT_DIM
        sc, sh = self.slot_film(e)[:, :, None, None].chunk(2, 1)
        mem = self.slot_in(F.silu(self.slot_norm(F.avg_pool2d(h32, 2)) * (1 + sc) + sh)).flatten(2).transpose(1, 2)  # (n, 256, d)
        active = self.slot_index[None] < count.long()[:, None]                                                       # (n, 6)
        q = self.slot_queries[None] + self.slot_cond(e)[:, None]
        for layer in self.slot_layers:
            q = layer(q, mem, self.pos16[None], ~active)
        q = self.slot_out_norm(q)
        logits = torch.einsum("nsd,npd->nsp", self.mask_q(q), self.mask_k(mem + self.pos16[None])) / math.sqrt(d)
        centres = logits.softmax(-1) @ self.cells                                                                    # (n, 6, 2)
        heat = logits.sigmoid() * active[:, :, None].float()
        painted = torch.einsum("nsp,nsd->ndp", heat, self.slot_value(q))
        fb = self.feedback(torch.cat([painted, heat], 1).view(n, d + heat.shape[1], GRID, GRID))
        self.last = {"logits": logits, "centres": centres, "active": active}
        return fb

    def raw(self, x, sigma, count, d_red, d_blue, d_empty):
        if count.dim() != 1:
            raise SystemExit("the slot correction is told one count (as many red as blue objects)")
        s4 = sigma.float().view(-1, 1, 1, 1)
        e = self.cond(torch.cat([pi.fourier(sigma.float()), F.one_hot(count.long() - 1, 3).float()], 1))
        h = self.conv_in(torch.cat([pi.c_in(s4) * x.float(), d_red.float(), d_blue.float(), d_empty.float()], 1))
        for blk in self.enc:
            h = blk(h, e)
        skip = h
        h = F.avg_pool2d(h, 2)
        for blk in self.mid:
            h = blk(h, e)
        h = h + F.interpolate(self.slots(h, e, count), scale_factor=2, mode="nearest")
        h = torch.cat([F.interpolate(h, scale_factor=2, mode="nearest"), skip], 1)
        for blk in self.dec:
            h = blk(h, e)
        return self.conv_out(h)


def slot_weight_count(model):
    return sum(p.numel() for name, p in model.named_parameters()
               if name.startswith(("slot_", "mask_", "feedback")))


# ---------------------------------------------------------------------------------------------------------------------------------------
# Matching and the slot term


PERMS = {k: torch.tensor(list(itertools.permutations(range(k)))) for k in (1, 2, 3)}


def slot_term(last, count, t_centres, t_masks, t_valid):
    """The matched slot term (module docstring). Targets for the batch: t_centres (n, 2, 3, 2), t_masks (n, 2, 3, 256) coverage,
    t_valid (n, 2, 3) True for an object that exists and has visible pixels. Returns (term with its graph, numbers for the log)."""
    logits, centres = last["logits"], last["centres"]
    cost_sum, objects = 0.0, 0
    log = {"centre_l1": 0.0, "mask_bce": 0.0, "hits": 0, "pixel_error": 0.0, "valid": 0, "reordered": 0, "matched": 0}
    for k in (1, 2, 3):
        rows = (count == k).nonzero()[:, 0]
        if len(rows) == 0:
            continue
        perm = PERMS[k].to(logits.device)
        ar = torch.arange(k, device=logits.device)
        for c in range(len(COLOURS)):
            pl, pc = logits[rows, c * MAX_SLOTS:c * MAX_SLOTS + k], centres[rows, c * MAX_SLOTS:c * MAX_SLOTS + k]
            tc, tm, tv = t_centres[rows, c, :k], t_masks[rows, c, :k], t_valid[rows, c, :k].float()
            cl1 = (pc[:, :, None] - tc[:, None]).abs().mean(-1) * tv[:, None]                     # (m, slot, object)
            cbce = F.binary_cross_entropy_with_logits(pl[:, :, None].expand(-1, -1, k, -1), tm[:, None].expand(-1, k, -1, -1),
                                                      reduction="none").mean(-1)
            cost = CENTRE_L1_WEIGHT * cl1 + MASK_BCE_WEIGHT * cbce
            per = cost[:, ar[None], perm]                                                         # (m, orderings, k)
            best = per.sum(-1).detach().argmin(1)
            m = len(rows)
            chosen = per[torch.arange(m, device=logits.device), best]                             # (m, k)
            cost_sum = cost_sum + chosen.sum()
            objects += m * k
            with torch.no_grad():
                order = perm[best]                                                                # slot s -> object order[s]
                gi = torch.arange(m, device=logits.device)[:, None]
                log["centre_l1"] += float(cl1[gi, ar[None], order].sum())
                log["mask_bce"] += float(cbce[gi, ar[None], order].sum())
                px = ((pc - tc[gi, order]) * 64).norm(dim=-1)
                v = tv[gi, order] > 0
                log["hits"] += int(((px <= HIT_PIXELS) & v).sum())
                log["pixel_error"] += float((px * v).sum())
                log["valid"] += int(v.sum())
                log["reordered"] += int((order != ar[None]).any(1).sum())
                log["matched"] += m
    term = cost_sum / max(1, objects)
    numbers = {"slot_term": float(term.detach()), "centre_l1": log["centre_l1"] / max(1, objects),
               "mask_bce": log["mask_bce"] / max(1, objects), "hit_rate": log["hits"] / max(1, log["valid"]),
               "pixel_error": log["pixel_error"] / max(1, log["valid"]),
               "reordered_share": log["reordered"] / max(1, log["matched"])}
    return term, numbers


# ---------------------------------------------------------------------------------------------------------------------------------------
# targets


def cmd_targets(args):
    import paper1_centre_maps as pcm
    folder = ps.run_dir(args)
    pos_dir = pdisc.resolve(args.root, args.positives)
    names, centres, masks, valid, bad = [], [], [], [], []
    for k in ps.COUNTS:
        for f in sorted((pos_dir / f"count-{k}").glob("*.png")):
            cols, obj_masks, _, _ = pcm.objects(int(f.stem))
            c = np.zeros((2, MAX_SLOTS, 2), np.float32)
            m = np.zeros((2, MAX_SLOTS, GRID, GRID), np.float32)
            v = np.zeros((2, MAX_SLOTS), bool)
            for ci, colour in enumerate(COLOURS):
                mine = [mk for col, mk in zip(cols, obj_masks) if col == colour]
                if len(mine) != k:
                    bad.append(f"count-{k}/{f.name}")
                for j, mk in enumerate(mine[:MAX_SLOTS]):
                    m[ci, j] = mk.reshape(GRID, 64 // GRID, GRID, 64 // GRID).mean((1, 3))
                    if mk.any():
                        c[ci, j] = (np.argwhere(mk).mean(0) + 0.5) / 64
                        v[ci, j] = True
            names.append(f"count-{k}/{f.name}")
            centres.append(c)
            masks.append(m)
            valid.append(v)
    out = folder / "targets.pt"
    torch.save({"names": names, "centres": torch.from_numpy(np.stack(centres)), "masks": torch.from_numpy(np.stack(masks)).half(),
                "valid": torch.from_numpy(np.stack(valid)), "positives": str(pos_dir), "grid": GRID, "mask_cover": pcm.COVER,
                "wrong_object_count": bad}, out)
    record = {"scenes": len(names), "objects": int(np.stack(valid).sum()), "wrong_object_count": len(bad), "out": str(out)}
    (folder / "targets.json").write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps(record), flush=True)
    return 1 if bad else 0


def load_targets(path, names):
    saved = torch.load(path)
    where = {n: i for i, n in enumerate(saved["names"])}
    missing = [n for n in names if n not in where]
    if missing:
        raise SystemExit(f"{len(missing)} scenes have no slot targets in {path}, first {missing[0]}")
    idx = [where[n] for n in names]
    return saved["centres"][idx].float(), saved["masks"][idx].float().flatten(3), saved["valid"][idx]


# ---------------------------------------------------------------------------------------------------------------------------------------
# Checkpoints


def save_checkpoint(path, model, settings, update, val):
    torch.save({"delta": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, "width": model.width,
                "groups": pi.GROUPS, "update": update, "validation_loss": val, "settings": settings, "slots": True,
                "slot_dim": SLOT_DIM, "slot_layers": SLOT_LAYERS, "slot_heads": SLOT_HEADS}, path)


def load_slots(path):
    ckpt = torch.load(path, map_location="cpu")
    if not ckpt.get("slots"):
        raise SystemExit(f"{path} is not a slot checkpoint (paper1_slots.py train)")
    model = SlotNet(ckpt["width"], ckpt.get("groups", pi.GROUPS))
    model.load_state_dict(ckpt["delta"])
    return model.to(DEV).eval().requires_grad_(False), {k: v for k, v in ckpt.items() if k != "delta"}


def atomic_save(obj, path):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------------------------------------------------------------------
# train


@torch.no_grad()
def validate_all(nets, model, val, vt, batch=128):
    """paper1_interaction.validation_loss's number (the same arithmetic) and the slot term's numbers on the same draws."""
    x0, counts, sigma, noise = val
    tc, tm, tv = vt
    total, n, slot_sums, slot_n = 0.0, 0, {}, 0
    for i in range(0, len(x0), batch):
        xb, cb, sb = x0[i:i + batch].to(DEV), counts[i:i + batch].to(DEV), sigma[i:i + batch].to(DEV)
        xt = xb + sb.view(-1, 1, 1, 1) * noise[i:i + batch].to(DEV)
        d_r, d_b, d_e = pi.expert_guesses(nets, xt, sb, *pi.count_labels(cb))
        d_new = pi.combined(d_r, d_b, d_e, model(xt, sb, cb, d_r, d_b, d_e))
        total += float((pi.loss_weight(sb.view(-1, 1, 1, 1)) * (d_new - xb) ** 2).sum())
        n += xb.numel()
        _, nums = slot_term(model.last, cb, tc[i:i + batch].to(DEV), tm[i:i + batch].to(DEV), tv[i:i + batch].to(DEV))
        for key, v in nums.items():
            slot_sums[key] = slot_sums.get(key, 0.0) + v * len(xb)
        slot_n += len(xb)
    return total / max(1, n), {key: round(v / max(1, slot_n), 5) for key, v in slot_sums.items()}


def cmd_train(args):
    folder = ps.run_dir(args)
    pos_dir = pdisc.resolve(args.root, args.positives)
    pics, counts, names = pdisc.load_folder(pos_dir)
    train_idx, val_idx = pi.split_scenes(pics, names)
    if {names[i] for i in train_idx} & {names[i] for i in val_idx}:
        raise SystemExit("scenes on both sides of the split")
    t_c, t_m, t_v = load_targets(pdisc.resolve(args.root, args.targets), names)
    tr_x, tr_c = pics[train_idx], counts[train_idx]
    tr_t = (t_c[train_idx], t_m[train_idx], t_v[train_idx])
    val = pi.validation_set(pics[val_idx], counts[val_idx])
    vt = tuple(t[val_idx].repeat(pi.VAL_DRAWS, *([1] * (t.dim() - 1))) for t in (t_c, t_m, t_v))
    nets, encoder = ps.load_three(args)

    torch.manual_seed(args.seed)
    model = SlotNet(args.width).to(DEV).train()
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, betas=pi.BETAS)
    settings = {"positives": args.positives, "positives_count": len(names), "train_scenes": len(train_idx),
                "validation_scenes": len(val_idx), "validation_names": [names[i] for i in val_idx],
                "split_rule": "paper1_interaction.split_scenes, unchanged", "updates": args.updates, "batch": args.batch,
                "lr": args.lr, "betas": list(pi.BETAS), "seed": args.seed, "width": args.width, "groups": pi.GROUPS,
                "P_mean": pi.P_MEAN, "P_std": pi.P_STD, "sigma_data": pi.SIGMA_DATA, "loss_source": pi.LOSS_SOURCE,
                "val_every": args.val_every, "val_draws": pi.VAL_DRAWS, "val_seed": pi.VAL_SEED,
                "delta_weights": pi.weight_count(model), "slot_weights": slot_weight_count(model),
                "method_a_weights_same_width": pi.weight_count(pi.InteractionNet(args.width)),
                "uncertainty_weights": pi.weight_count(model, True) - pi.weight_count(model),
                "slots": {"dim": SLOT_DIM, "heads": SLOT_HEADS, "layers": SLOT_LAYERS, "per_colour": MAX_SLOTS, "grid": GRID,
                          "aux_weight": args.aux_weight, "centre_l1_weight": CENTRE_L1_WEIGHT, "mask_bce_weight": MASK_BCE_WEIGHT,
                          "matching": "per colour, the k active slots against the k renderer objects, lowest total cost over all k! "
                                      "orderings (exact Hungarian)", "targets": args.targets, "hit_pixels": HIT_PIXELS},
                "red_net": args.red_net, "blue_net": args.blue_net, "empty_net": args.empty_net}
    resume_path = folder / "resume.pt"
    state = None
    if resume_path.is_file() and not args.fresh:
        state = torch.load(resume_path, map_location="cpu")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        print(json.dumps({"resumed_from_update": state["update"], "best_update": state["best"]["update"]}), flush=True)
    print(json.dumps({k: v for k, v in settings.items() if k != "validation_names"}), flush=True)
    wb = None
    if args.wandb:
        try:
            import wandb
            wb = wandb.init(entity=pi.WANDB_ENTITY, project=pi.WANDB_PROJECT, name=args.run, job_type="paper1-slots",
                            id=state.get("wandb_id") if state else None, resume="allow",
                            config={k: v for k, v in settings.items() if k != "validation_names"})
        except Exception as error:
            print(json.dumps({"wandb": f"not logging: {error}"}), flush=True)
    monitor = None
    if args.eval_every > 0:
        import paper1_monitor
        monitor = paper1_monitor.MethodAMonitor(nets, encoder, folder, wb, seeds=args.eval_seeds, split=args.eval_split,
                                                reference=args.eval_reference)
        if state and "monitor" in state:
            monitor.seconds, monitor.evaluations = state["monitor"]

    gen = torch.Generator().manual_seed(args.seed)
    if state:
        gen.set_state(state["gen"])
        val_curve, best, losses, slot_log = state["val_curve"], state["best"], state["losses"], state["slot_log"]
        start, rate, elapsed = state["update"] + 1, state["rate"], state["elapsed"]
        resumes = state.get("resumes", 0) + 1
    else:
        val_curve, best, losses, slot_log = [], {"update": None, "validation_loss": math.inf}, [], []
        start, rate, elapsed, resumes = 1, None, 0.0, 0

    def validate(update):
        model.eval()
        v, sv = validate_all(nets, model, val, vt)
        model.train()
        val_curve.append({"update": update, "validation_loss": round(v, 6), "slots": sv})
        if v < best["validation_loss"]:
            best.update(update=update, validation_loss=v)
            save_checkpoint(folder / "interaction.pt", model, settings, update, v)
        print(json.dumps({"update": update, "validation_loss": round(v, 6), "best_update": best["update"], "val_slots": sv}),
              flush=True)
        if wb is not None:
            wb.log({"validation_loss": v, **{f"val_slots/{k}": x for k, x in sv.items()}}, step=update)

    if not state:
        validate(0)
        if monitor is not None:
            monitor.evaluate(model, 0)
    begin = time.time() - elapsed
    update = start - 1
    for update in range(start, args.updates + 1):
        idx = torch.randint(len(tr_x), (args.batch,), generator=gen)                 # Method A's draws, in Method A's order
        sigma = pi.draw_sigma(args.batch, gen)
        noise = torch.randn((args.batch, 3, 64, 64), generator=gen)
        x0, cb, s = tr_x[idx].to(DEV), tr_c[idx].to(DEV), sigma.to(DEV)
        s4 = s.view(-1, 1, 1, 1)
        xt = x0 + s4 * noise.to(DEV)
        with torch.no_grad():
            d_r, d_b, d_e = pi.expert_guesses(nets, xt, s, *pi.count_labels(cb))
        d_new = pi.combined(d_r, d_b, d_e, model(xt, s, cb, d_r, d_b, d_e))
        logvar = model.logvar(s)
        weighted = (pi.loss_weight(s4) / logvar.exp()) * (d_new - x0) ** 2
        denoising = (weighted + logvar).mean()
        term, nums = slot_term(model.last, cb, *(t[idx].to(DEV) for t in tr_t))
        loss = denoising + args.aux_weight * term
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(denoising.detach()))
        slot_log.append([float(weighted.detach().mean()), nums["slot_term"], nums["centre_l1"], nums["mask_bce"],
                         nums["hit_rate"], nums["pixel_error"], nums["reordered_share"]])
        if wb is not None and update % 10 == 0:
            last = np.mean(slot_log[-10:], 0)
            wb.log({"loss": float(np.mean(losses[-10:])), "denoising_weighted_error": last[0], "slot_term": last[1],
                    "slot_term_weighted": args.aux_weight * last[1], "centre_l1": last[2], "mask_bce": last[3],
                    "hit_rate": last[4], "pixel_error": last[5], "reordered_share": last[6]}, step=update)
        if update % args.print_every == 0:
            last = np.mean(slot_log[-args.print_every:], 0)
            print(json.dumps({"update": update, "denoising_loss": round(float(np.mean(losses[-args.print_every:])), 5),
                              "denoising_weighted_error": round(last[0], 5), "slot_term_x_weight": round(args.aux_weight * last[1], 5),
                              "centre_l1": round(last[2], 5), "mask_bce": round(last[3], 5), "hit_rate": round(last[4], 4),
                              "pixel_error": round(last[5], 3), "reordered_share": round(last[6], 3)}), flush=True)
        if update == pdisc.TIMING_UPDATES and resumes == 0:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            rate = (time.time() - begin) / update
            pdisc.stop_if_over(folder, {"stage": "p1y-slots-train", "seconds_per_update": round(rate, 5),
                                        "hours_per_1000_updates": round(rate * 1000 / 3600, 4), "updates": args.updates,
                                        "already_gpu_hours": 0.0, "other_gpu_hours": 0.0,
                                        "projected_gpu_hours": pdisc.projection(rate, args.updates, 0.0, 0.0)},
                               stop_override=args.gpu_hours_stop)
        if update % args.val_every == 0 or update == args.updates:
            validate(update)
        if monitor is not None and (update % args.eval_every == 0 or update == args.updates):
            monitor.evaluate(model, update)
        if update % args.resume_every == 0 and update < args.updates:
            atomic_save({"model": model.state_dict(), "opt": opt.state_dict(), "gen": gen.get_state(), "update": update,
                         "losses": losses, "slot_log": slot_log, "val_curve": val_curve, "best": best, "rate": rate,
                         "elapsed": time.time() - begin, "resumes": resumes,
                         "wandb_id": wb.id if wb is not None else None,
                         "monitor": (monitor.seconds, monitor.evaluations) if monitor is not None else None}, resume_path)
        if args.stop_after and update >= args.stop_after:              # test only: imitate a node failure
            print(json.dumps({"stopped_for_test_at": update}), flush=True)
            return
    seconds = time.time() - begin
    every = pi.LOSS_CURVE_EVERY
    result = {"updates": args.updates, "seconds": round(seconds, 1), "seconds_per_update_first_200": rate, "resumes": resumes,
              "loss_curve_every": every,
              "loss_curve": [round(float(np.mean(losses[i:i + every])), 6) for i in range(0, len(losses), every)],
              "slot_curve_columns": ["denoising weighted error (lambda / exp(u) times squared error)", "slot term", "centre L1",
                                     "mask BCE", "hit rate", "pixel error", "share of matches not in slot order"],
              "slot_curve": [[round(float(v), 6) for v in np.mean(slot_log[i:i + every], 0)] for i in range(0, len(slot_log), every)],
              "validation_curve": val_curve, "validation_loss_plain_sum": val_curve[0]["validation_loss"],
              "best_update": best["update"], "best_validation_loss": round(best["validation_loss"], 6),
              "checkpoint": str(folder / "interaction.pt"), "settings": settings, "device": ps.device_name(),
              "wandb_run": wb.url if wb is not None else None}
    if monitor is not None:
        result["monitor"] = monitor.summary(seconds)
    save_checkpoint(folder / "interaction-final.pt", model, settings, args.updates, val_curve[-1]["validation_loss"])
    (folder / "train.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({k: result[k] for k in ("updates", "seconds", "best_update", "best_validation_loss",
                                             "validation_loss_plain_sum")}), flush=True)
    if wb is not None:
        wb.finish()


# ---------------------------------------------------------------------------------------------------------------------------------------
# sample


@torch.no_grad()
def cmd_sample(args):
    folder = ps.run_dir(args)
    nets, encoder = ps.load_three(args)
    model, record = load_slots(pdisc.resolve(args.root, args.checkpoint))
    t = ps.sigmas()
    pictures, begin = 0, time.time()
    for k in ps.parse_counts(args.counts):
        for batch in ps.batches(ps.seeds_for(args, k), args.batch):
            x, _ = ps.starting_noise(batch)
            denoise = pi.interaction_denoiser(nets, model, k, len(batch), applications=args.delta_applications)
            ps.save(ps.to_uint8(encoder, ps.heun(denoise, x, t)), folder / f"count-{k}", batch)
            pictures += len(batch)
    seconds = time.time() - begin
    ps.log_json(folder, "timing", {"stage": "p1y-slots-sample", "checkpoint": args.checkpoint, "checkpoint_update": record.get("update"),
                                   "width": record.get("width"), "counts": args.counts, "delta_applications": args.delta_applications,
                                   "seed_choice": {"seeds": args.seeds, "split": args.split, "set": args.set, "side": args.side,
                                                   "limit": args.limit},
                                   "pictures": pictures, "seconds": round(seconds, 1),
                                   "seconds_per_picture": round(seconds / max(1, pictures), 4), "device": ps.device_name()})


# ---------------------------------------------------------------------------------------------------------------------------------------
# sheet: the slots against the renderer's objects on held-out scenes


@torch.no_grad()
def cmd_sheet(args):
    """Rows: held-out scenes (the first --scenes of the validation tenth, spread over the counts). Columns: the clean scene, then
    for each --sigmas level the scene with the renderer's centres (white dots) and the active slots' centres (yellow for red slots,
    cyan for blue), and beside it the slots' masks (red channel: red slots' largest sigmoid, blue channel: blue slots')."""
    folder = ps.run_dir(args)
    pos_dir = pdisc.resolve(args.root, args.positives)
    pics, counts, names = pdisc.load_folder(pos_dir)
    _, val_idx = pi.split_scenes(pics, names)
    picks = [i for k in ps.COUNTS for i in [j for j in val_idx if int(counts[j]) == k][:args.scenes // len(ps.COUNTS)]]
    t_c, t_m, t_v = load_targets(pdisc.resolve(args.root, args.targets), [names[i] for i in picks])
    nets, _ = ps.load_three(args)
    model, _ = load_slots(pdisc.resolve(args.root, args.checkpoint))
    gen = torch.Generator().manual_seed(args.seed)
    x0, cb = pics[picks].to(DEV), counts[picks].to(DEV)
    S, rows = 4, []
    sigmas = [float(v) for v in args.sigmas.split(",")]
    tiles = {i: [Image.fromarray(((pics[j].permute(1, 2, 0).numpy() + 1) * 127.5).clip(0, 255).astype(np.uint8)).resize((64 * S, 64 * S), Image.NEAREST)]
             for i, j in enumerate(picks)}
    stats = {}
    for sg in sigmas:
        s = torch.full((len(picks),), sg, device=DEV)
        xt = x0 + sg * torch.randn(x0.shape, generator=gen).to(DEV)
        d_r, d_b, d_e = pi.expert_guesses(nets, xt, s, *pi.count_labels(cb))
        model(xt, s, cb, d_r, d_b, d_e)
        last = model.last
        _, nums = slot_term(last, cb, t_c.to(DEV), t_m.to(DEV), t_v.to(DEV))
        stats[str(sg)] = {k: round(v, 4) for k, v in nums.items()}
        heat = last["logits"].sigmoid() * last["active"][:, :, None].float()
        for i in range(len(picks)):
            img = tiles[i][0].copy()
            draw = ImageDraw.Draw(img)
            for ci in range(2):
                for j in range(int(cb[i])):
                    ty, tx = (t_c[i, ci, j] * 64 * S).tolist()
                    draw.ellipse([tx - 3, ty - 3, tx + 3, ty + 3], fill="white")
                    py, px = (last["centres"][i, ci * MAX_SLOTS + j] * 64 * S).tolist()
                    draw.rectangle([px - 4, py - 4, px + 4, py + 4], outline="yellow" if ci == 0 else "cyan", width=2)
            hm = np.zeros((GRID, GRID, 3), np.float32)
            hm[..., 0] = heat[i, :MAX_SLOTS].amax(0).view(GRID, GRID).cpu().numpy()
            hm[..., 2] = heat[i, MAX_SLOTS:].amax(0).view(GRID, GRID).cpu().numpy()
            tiles[i] += [img, Image.fromarray((hm * 255).astype(np.uint8)).resize((64 * S, 64 * S), Image.NEAREST)]
    gap = 4
    cols = 1 + 2 * len(sigmas)
    out = Image.new("RGB", (cols * (64 * S + gap), len(picks) * (64 * S + gap)), "white")
    for i in range(len(picks)):
        for c, tile in enumerate(tiles[i]):
            out.paste(tile, (c * (64 * S + gap), i * (64 * S + gap)))
    out.save(folder / "slots-sheet.png")
    record = {"scenes": [names[i] for i in picks], "sigmas": sigmas, "columns": "scene, then per sigma: centres overlay, slot masks",
              "slot_numbers_per_sigma": stats, "checkpoint": args.checkpoint}
    (folder / "slots-sheet.json").write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps(record), flush=True)


# ---------------------------------------------------------------------------------------------------------------------------------------


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)

    def common(p, batch):
        p.add_argument("--run", required=True, help="outputs go to <root>/<run>/")
        p.add_argument("--root", default=str(ps.PAPER1_ROOT))
        p.add_argument("--red-net", default=str(ps.RED_NET))
        p.add_argument("--blue-net", default=str(ps.BLUE_NET))
        p.add_argument("--empty-net", default=str(ps.EMPTY_NET))
        p.add_argument("--edm2", default=str(ps.EDM2_DIR))
        p.add_argument("--batch", type=int, default=batch)
        return p

    p = sub.add_parser("targets")
    p.add_argument("--run", required=True)
    p.add_argument("--root", default=str(ps.PAPER1_ROOT))
    p.add_argument("--positives", default=str(ps.PAPER1_ROOT / "paper1-pack-joint4-touching" / "s1"))

    p = common(sub.add_parser("train"), pi.BATCH)
    p.add_argument("--positives", required=True)
    p.add_argument("--targets", default=str(TARGETS))
    p.add_argument("--updates", type=int, default=pi.UPDATES)
    p.add_argument("--lr", type=float, default=pi.LR)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--width", type=int, default=pi.WIDTH)
    p.add_argument("--aux-weight", type=float, default=AUX_WEIGHT, help="the slot term's weight (default %(default)s)")
    p.add_argument("--val-every", type=int, default=pi.VAL_EVERY)
    p.add_argument("--print-every", type=int, default=250)
    p.add_argument("--resume-every", type=int, default=RESUME_EVERY)
    p.add_argument("--fresh", action="store_true", help="ignore an existing resume.pt and start from update 0")
    p.add_argument("--stop-after", type=int, default=0, help="test only: stop after this update, as a node failure would")
    p.add_argument("--gpu-hours-stop", type=float, default=None)
    p.add_argument("--no-wandb", dest="wandb", action="store_false")
    p.add_argument("--eval-every", type=int, default=1000 if os.environ.get("TRAIN_MONITOR") == "1" else 0)
    p.add_argument("--eval-seeds", type=int, default=48)
    p.add_argument("--eval-split", default=str(ps.PAPER1_ROOT / "paper1-first-lone-red" / "split.json"))
    p.add_argument("--eval-reference", default=str(ps.PAPER1_ROOT / "paper1-methodA-joint4-w192-u48k" / "interaction.pt"))

    p = common(sub.add_parser("sample"), ps.BATCH)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--delta-applications", type=int, default=2)
    p.add_argument("--counts", default="1,2,3")
    p.add_argument("--seeds")
    p.add_argument("--split")
    p.add_argument("--set", choices=ps.SEED_SETS)
    p.add_argument("--side", choices=["touching", "apart"], default="touching")
    p.add_argument("--limit", type=int)

    p = common(sub.add_parser("sheet"), 64)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--positives", required=True)
    p.add_argument("--targets", default=str(TARGETS))
    p.add_argument("--scenes", type=int, default=6)
    p.add_argument("--sigmas", default="0.3,2.0,8.0")
    p.add_argument("--seed", type=int, default=0)
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    return {"targets": cmd_targets, "train": cmd_train, "sample": cmd_sample, "sheet": cmd_sheet}[args.stage](args)


if __name__ == "__main__":
    sys.exit(main() or 0)
