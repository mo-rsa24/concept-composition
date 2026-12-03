#!/usr/bin/env python3
"""Paper 1, P1-bq: the correction as low-rank adapters (LoRA) on a frozen copy of the red expert's own network.

The design (supervisor page, 2026-12-03 11:44 UTC entry, "P1-bq"): P1-bi's correction (paper1_copy_correction.CopyCorrection, a copy
of the red expert's EDM2 edm2-img64-xs U-Net fed the three experts' predictions through a zero-initialised 1 by 1 convolution and
returning its correction through a zero-initialised 3 by 3 convolution), with every copied weight FROZEN and rank-16 adapters trained on
its convolution and attention layers, plus P1-bi's zero-initialised input and output layers and the centre head (weight 10). Same joint
pack (7,274 scenes), seed 0, batch 64, Adam (0.9, 0.99) at 2e-4, 48,000 updates, weights averaged at 0.999, resumable; sampled as B442
(twice per step, layout repair at step 14 held 8).

The network (LoRACopyCorrection below), from input to output, is P1-bi's with these changes:
  - every weight of the copied U-Net is frozen (requires_grad off, left out of the optimiser and of the averaging): its convolutions,
    attention projections, the noise and count embedding layers, the per-block embedding gains, and the Fourier features' buffers;
  - each of the copy's 122 convolutions and attention projections gets a low-rank adapter beside it, y = W x + (alpha / r) B(A(x)) with
    rank r = 16 and alpha = 16 (so the adapter's output is scaled by 1):
      the first 3 by 3 convolution (enc["64x64_conv"], 1 layer), each block's two 3 by 3 residual convolutions (conv_res0, conv_res1,
      36 each), each block's 1 by 1 channel-changing convolution (conv_skip, 19), and the two 1 by 1 attention projections of each of
      the 15 attention blocks (attn_qkv, which makes queries, keys and values, and attn_proj, which maps the attended values back);
    A is a convolution with the base layer's own kernel (3 by 3 or 1 by 1) from the layer's input channels to 16 channels, initialised
    as PyTorch initialises a convolution (Kaiming uniform with a = sqrt 5, as the peft library initialises its LoRA A), and B is a 1 by
    1 convolution from 16 channels to the layer's output channels, initialised to ZERO, so before the first update every adapter adds
    exactly 0 and the copy computes exactly what P1-bi's untrained copy computes;
  - why a low-rank-factorised convolution (A with the base kernel, then a 1 by 1 B) and not a low-rank 1 by 1 pair: B A is then a
    rank-16 change to the whole 3 by 3 weight, read as a matrix of (output channels) by (input channels times 9), which is what LoRA
    means for a convolution (the form peft's Conv2d LoRA and LoCon use). A 1 by 1 pair beside a 3 by 3 convolution could only change
    the centre tap of each kernel, so it would adapt a layer the copy uses spatially with no spatial reach of its own;
  - left without adapters, on purpose: the fully connected layers that read the noise and count embedding (emb_noise, emb_label and each
    block's emb_linear). They are neither convolutions nor attention, which is what the design names. The count therefore still reaches
    every block through the red expert's own frozen class embedding, which already reads a count of 1, 2 or 3;
  - the frozen copy is always run in evaluation mode. EDM2's MPConv rewrites its own weight in place on every training-mode forward
    (forced weight normalisation, networks_edm2.py MPConv.forward), which would move "frozen" weights without any gradient; in evaluation
    mode it computes the same normalised weight without writing it back. The expert's blocks have dropout 0, so evaluation mode changes
    nothing else. The adapters, the feed and out layers, the uncertainty layer and the head have no training-mode behaviour;
  - P1-bi's zero-initialised input layer (feed: D_red, D_blue, D_empty, 9 channels, through a 1 by 1 convolution to 128 channels added to
    the first feature map) and zero-initialised output layer (out: the last 64 by 64 decoder block's 128 channels to 3, times
    c_out(sigma)), the learned loss uncertainty (33 weights, loss only), and the centre head (a 1 by 1 convolution from the last decoder
    block to the two object-centre maps, trained with the copy, never used when sampling) are trained in full.
  Because out starts at zero, delta is exactly 0 before the first update and D_new is the plain sum exactly (subcommand check).

Learning rate: P1-bi's 2e-4 for every trained weight, also a usual LoRA rate (peft's examples train adapters at 1e-4 to 2e-4).

Precision: the adapters hold fp32 weights and run at the copy's activation dtype (fp16 on a GPU), as MPConv casts its weight to the
activation dtype; EDM2's nan_to_num is applied to every gradient before the Adam step, as in P1-bi.

Weights averaged: only the trained weights are averaged (the frozen copy is identical in both). Checkpoints hold only the trained
weights, the red expert's path, and a fingerprint of the frozen copy (the float64 sum of its weights and buffers and their count);
loading rebuilds the copy from the red expert and refuses a checkpoint whose fingerprint does not match.

Subcommands (P1-bi's, adapted):
  check   (1) On one batch at the experts' noise draw and at every one of the sampler's 32 noise levels, counts 1, 2 and 3, in training
          and in evaluation mode: delta has no nonzero element and D_new equals the plain sum exactly (torch.equal); the adapted copy's
          last decoder features equal P1-bi's untrained copy's exactly (the adapters add exactly 0); the sampler twice per step writes
          pictures byte-identical to the plain sum on a few seeds per count. (2) One Adam update, then a second, on the training path
          (loss, nan_to_num, Adam, weight averaging): every frozen tensor of the copy, in the trained model and in its average, is
          bit-identical to before; which trained groups moved (update 1: out, feed, every adapter B, the head and the uncertainty
          layer, since A's gradient is B times something and B is 0; update 2: the adapter A's as well). Writes check.json; exit 1
          when any identity fails.
  speed   paper1_copy_correction's speed with this network (seconds per update and peak GPU memory at the training batch on this card,
          Method A's rate on the same card with --method-a, the projected GPU-hours and the cost guard).
  train   paper1_copy_correction's resumable training loop with this network: resume.pt every 1,000 updates, clean pause with exit 75
          after --stop-after-hours, at --stop-at-update or on SIGTERM or SIGUSR1, done.json at the end, the cost guard at the 200th
          update of every job.
  screen  paper1_best_sampler.py sample, able to load this file's checkpoints (twice per step, as B442 runs its correction).
  compare Two training folders' final raw weights (the stop-and-resume smoke against an unbroken run): the largest difference.

Usage (cluster, through paper1_gpu.sbatch; folders absolute or under /datasets/mmolefe/poe_repair_min/paper1/):
  python paper1_lora_copy_correction.py check --run paper1-p1bq-smoke/check --batch 16
  python paper1_lora_copy_correction.py speed --run paper1-p1bq-lora-copy/speed-3090
  python paper1_lora_copy_correction.py train --run paper1-p1bq-lora-copy --eval-every 1000 --stop-after-hours 21 \\
      --gpu-hours-stop-from paper1-p1bq-lora-copy/speed-3090/speed.json
  python paper1_lora_copy_correction.py screen --run paper1-p1bq-lora-copy/screen-rows \\
      --checkpoint paper1-p1bq-lora-copy/interaction-final.pt \\
      --split paper1-first-lone-red/split.json --set tuning --side touching --counts 1,2,3 --limit 128
"""
import argparse
import copy
import json
import math
import os
import signal
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paper1_sample as ps  # noqa: E402
import paper1_disc as pdisc  # noqa: E402
import paper1_interaction as pi  # noqa: E402
import paper1_combined as pc  # noqa: E402
import paper1_copy_correction as pcc  # noqa: E402

DEV = ps.DEV
ROOT = ps.PAPER1_ROOT
KIND = "p1bq-lora-copy-correction"
RANK = 16
ALPHA = 16
ADAPTED = ("conv_res0", "conv_res1", "conv_skip", "attn_qkv", "attn_proj")   # per block; plus enc["64x64_conv"]
TRAINED_TOP = ("feed", "out", "logvar_linear")                              # trained in full, besides the adapters
PAUSED = pc.PAUSED


# ---------------------------------------------------------------------------------------------------------------------------------------
# The network


class LoRAConv(nn.Module):
    """One copied MPConv, frozen and run as in evaluation mode, plus a rank-r adapter: y = MPConv(x) + (alpha / r) B(A(x))."""

    def __init__(self, base, rank=RANK, alpha=ALPHA):
        super().__init__()
        self.base = base.requires_grad_(False).eval()
        out_c, in_c, k = base.weight.shape[0], base.weight.shape[1], base.weight.shape[-1]
        self.out_channels = base.out_channels
        self.kernel = k
        self.scale = alpha / rank
        self.lora_A = nn.Parameter(torch.empty(rank, in_c, k, k))
        self.lora_B = nn.Parameter(torch.zeros(out_c, rank, 1, 1))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x, gain=1):
        y = self.base(x, gain=gain)                       # MPConv's evaluation-mode path: no in-place weight rewrite
        a = F.conv2d(x, self.lora_A.to(x.dtype), padding=(self.kernel // 2,))
        return y + self.scale * F.conv2d(a, self.lora_B.to(x.dtype))


def wrap(unet, rank, alpha):
    """Replaces each convolution and attention projection of the copied U-Net with a LoRAConv. Returns the wrapped names."""
    names = []
    unet.enc["64x64_conv"] = LoRAConv(unet.enc["64x64_conv"], rank, alpha)
    names.append("enc.64x64_conv")
    for side in ("enc", "dec"):
        for bname, block in getattr(unet, side).items():
            if type(block).__name__ != "Block":
                continue
            for attr in ADAPTED:
                if getattr(block, attr, None) is not None:
                    setattr(block, attr, LoRAConv(getattr(block, attr), rank, alpha))
                    names.append(f"{side}.{bname}.{attr}")
    return names


def is_trained_name(name):
    return "lora_" in name or name.split(".")[0] in TRAINED_TOP


class LoRACopyCorrection(pcc.CopyCorrection):
    """P1-bi's CopyCorrection with the copy frozen and rank-16 adapters on its convolutions and attention projections."""

    def __init__(self, expert, rank=RANK, alpha=ALPHA):
        super().__init__(expert)
        self.unet.requires_grad_(False)
        self.rank, self.alpha = rank, alpha
        self.adapted = wrap(self.unet, rank, alpha)
        self.unet.eval()
        trained = {n for n, p in self.named_parameters() if p.requires_grad}
        named = {n for n, _ in self.named_parameters() if is_trained_name(n)}
        if trained != named:
            raise SystemExit(f"trained weights and the trained-name rule disagree: {sorted(trained ^ named)[:5]}")

    def train(self, mode=True):
        super().train(mode)
        self.unet.eval()          # the frozen copy never runs MPConv's training-mode forced weight normalisation
        return self


def trained_state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if is_trained_name(k)}


def frozen_tensors(model):
    """Every frozen tensor of the copy (weights and buffers), by name."""
    return {k: v for k, v in model.state_dict().items() if not is_trained_name(k)}


def fingerprint(model):
    vals = frozen_tensors(model)
    return {"tensors": len(vals), "elements": int(sum(v.numel() for v in vals.values())),
            "sum_float64": float(sum(v.detach().cpu().double().sum().item() for v in vals.values()))}   # on the CPU: one order


def load_trained(model, sd):
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if unexpected or any(is_trained_name(k) for k in missing):
        raise SystemExit(f"trained-weight load mismatch: unexpected {unexpected[:5]}, missing trained "
                         f"{[k for k in missing if is_trained_name(k)][:5]}")


def weight_breakdown(model):
    groups = {"copied_unet_frozen": 0, "adapters_lora": 0, "feed_zero_1x1": 0, "out_zero_3x3": 0, "uncertainty_loss_only": 0}
    for n, p in model.named_parameters():
        if "lora_" in n:
            groups["adapters_lora"] += p.numel()
        elif n.startswith("unet."):
            groups["copied_unet_frozen"] += p.numel()
        elif n.startswith("feed."):
            groups["feed_zero_1x1"] += p.numel()
        elif n.startswith("out."):
            groups["out_zero_3x3"] += p.numel()
        else:
            groups["uncertainty_loss_only"] += p.numel()
    head = 2 * model.width + 2
    groups.update({"adapted_layers": len(model.adapted), "rank": model.rank, "alpha": model.alpha,
                   "centre_head_training_only": head,
                   "trained_used_when_sampling": groups["adapters_lora"] + groups["feed_zero_1x1"] + groups["out_zero_3x3"],
                   "total_used_when_sampling": (groups["copied_unet_frozen"] + groups["adapters_lora"] + groups["feed_zero_1x1"]
                                                + groups["out_zero_3x3"])})
    groups["trained_in_training"] = groups["trained_used_when_sampling"] + groups["uncertainty_loss_only"] + head
    return groups


def build(expert, centre_weight):
    """At the current global seed: the adapted copy, then (centre weight above 0) the centre head. Returns (copy, head or None)."""
    model = LoRACopyCorrection(expert).to(DEV).train()
    head = nn.Conv2d(model.width, 2, 1).to(DEV).train() if centre_weight > 0 else None
    return model, head


def params(model, head):
    return [p for p in model.parameters() if p.requires_grad] + (list(head.parameters()) if head is not None else [])


def make_ema(model):
    model.last_h = None
    return copy.deepcopy(model).requires_grad_(False).eval()


def ema_pairs(ema, model):
    pe = dict(ema.named_parameters())
    return [(pe[n], p) for n, p in model.named_parameters() if p.requires_grad]


def ema_step(pairs, decay):
    """paper1_combined.ema_step over the trained weights only (the frozen copy is the same in both)."""
    with torch.no_grad():
        for pe, pm in pairs:
            pe.lerp_(pm, 1 - decay)


# ---------------------------------------------------------------------------------------------------------------------------------------
# Checkpoints


def save_checkpoint(path, model, settings, update, val):
    torch.save({"kind": KIND, "trained": trained_state(model), "frozen_fingerprint": fingerprint(model), "rank": model.rank,
                "alpha": model.alpha, "red_net": settings["red_net"], "weights": weight_breakdown(model), "update": update,
                "validation_loss": val, "settings": settings}, path)


def is_lora_checkpoint(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False).get("kind") == KIND
    except Exception:
        return False


def load_lora(path, edm2_dir=ps.EDM2_DIR):
    """A checkpoint written here to a LoRACopyCorrection on DEV in evaluation mode with no gradients, and its record."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if ckpt.get("kind") != KIND:
        raise SystemExit(f"{path} is not a {KIND} checkpoint")
    ps.use_edm2(edm2_dir)
    expert, _ = ps.load_net(ckpt["red_net"])
    model = LoRACopyCorrection(expert, ckpt["rank"], ckpt["alpha"])
    del expert
    if fingerprint(model) != ckpt["frozen_fingerprint"]:
        raise SystemExit(f"{path}: the rebuilt frozen copy does not match the one trained ({fingerprint(model)} against "
                         f"{ckpt['frozen_fingerprint']})")
    load_trained(model, ckpt["trained"])
    return model.to(DEV).eval().requires_grad_(False), {k: v for k, v in ckpt.items() if k != "trained"}


def use_lora_in_pcc():
    """paper1_copy_correction's speed runs on its module-level build, params and weight_breakdown; point them here."""
    pcc.build, pcc.params, pcc.weight_breakdown = build, params, weight_breakdown


# ---------------------------------------------------------------------------------------------------------------------------------------
# check


def cmd_check(args):
    folder = ps.run_dir(args)
    pics, counts, names, train_idx, _ = pcc.load_data(args)
    tr_x, tr_c = pics[train_idx], counts[train_idx]
    nets, encoder = ps.load_three(args)
    red = nets[0]
    torch.manual_seed(args.seed)
    model, head = build(red, pcc.CENTRE_WEIGHT)
    plain_copy = pcc.CopyCorrection(red).to(DEV).eval().requires_grad_(False)      # P1-bi's untrained copy, the reference
    out = {"device": ps.device_name(), "batch": args.batch, "weights": weight_breakdown(model), "adapted_layers": model.adapted,
           "expert_weights": sum(p.numel() for p in red.parameters()),
           "method_a_weights_width_192": pi.weight_count(pi.InteractionNet(192)), "frozen_fingerprint": fingerprint(model)}

    gen = torch.Generator().manual_seed(args.seed)
    idx, sigma, noise = pcc.draw(gen, len(tr_x), args.batch)
    x0 = tr_x[idx].to(DEV)

    # (1) delta exactly 0, D_new the plain sum exactly, and the adapted copy's features equal P1-bi's untrained copy's exactly
    rows = []
    levels = [("training draw", sigma.to(DEV))] + [(f"sampler step {i}", torch.full((args.batch,), float(t), device=DEV))
                                                   for i, t in enumerate(ps.sigmas()[:ps.STEPS].tolist())]
    with torch.no_grad():
        for mode in ("train", "eval"):
            model.train(mode == "train")
            for name, sg in levels:
                xt = x0 + sg.view(-1, 1, 1, 1) * noise.to(DEV)
                for k in ps.COUNTS:
                    cnt = torch.full((args.batch,), k, device=DEV)
                    d_r, d_b, d_e = pi.expert_guesses(nets, xt, sg, *pi.count_labels(cnt))
                    delta = model(xt, sg, cnt, d_r, d_b, d_e)
                    same_features = bool(torch.equal(model.last_h, plain_copy.features(xt, sg, cnt, d_r, d_b, d_e)))
                    rows.append({"mode": mode, "level": name, "count": k, "delta_nonzero": int(torch.count_nonzero(delta)),
                                 "equal_plain_sum": bool(torch.equal(pi.combined(d_r, d_b, d_e, delta), pi.combined(d_r, d_b, d_e))),
                                 "features_equal_p1bi_copy": same_features})
    out["zero_at_start"] = {"cases": len(rows), "delta_nonzero_elements": sum(r["delta_nonzero"] for r in rows),
                            "all_equal_plain_sum": all(r["equal_plain_sum"] for r in rows),
                            "all_features_equal_p1bi_untrained_copy": all(r["features_equal_p1bi_copy"] for r in rows),
                            "levels": len(levels), "modes": ["train", "eval"], "counts": list(ps.COUNTS)}
    del plain_copy
    seeds = list(range(args.sampler_seeds))
    same = {}
    with torch.no_grad():
        model.eval()
        for k in ps.COUNTS:
            x, _ = ps.starting_noise(seeds)
            mine = ps.to_uint8(encoder, ps.heun(pi.interaction_denoiser(nets, model, k, len(seeds), applications=2), x, ps.sigmas()))
            x, _ = ps.starting_noise(seeds)
            plain = ps.to_uint8(encoder, ps.heun(ps.plainsum_denoiser(nets, ps.one_hot(k, len(seeds)), ps.one_hot(k, len(seeds))),
                                                 x, ps.sigmas()))
            same[f"count-{k}"] = {"seeds": len(seeds), "byte_identical": bool(np.array_equal(mine, plain)),
                                  "max_abs_diff": int(np.abs(mine.astype(int) - plain.astype(int)).max())}
    out["sampler_twice_per_step_vs_plain_sum"] = same

    # (2) one and two updates on the training path: frozen tensors bit-identical, which trained groups moved
    model.train()
    ema = make_ema(model)
    pairs = ema_pairs(ema, model)
    frozen0 = {k: v.detach().clone() for k, v in frozen_tensors(model).items()}
    plist = params(model, head)
    opt = torch.optim.Adam(plist, lr=pcc.LR, betas=pi.BETAS)
    maps, _ = pi.centre_maps([names[i] for i in train_idx], args.centre_maps)
    before = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
    hb = {n: p.detach().clone() for n, p in head.named_parameters()}

    def group(n):
        if "lora_A" in n:
            return "adapter_A"
        if "lora_B" in n:
            return "adapter_B"
        return n.split(".")[0]
    moved = []
    for step in (1, 2):
        idx, sigma, noise = pcc.draw(gen, len(tr_x), args.batch)
        loss, log = pcc.update_loss(nets, model, head, tr_x[idx].to(DEV), tr_c[idx].to(DEV), sigma.to(DEV), noise.to(DEV),
                                    maps[idx].to(DEV), pcc.CENTRE_WEIGHT)
        finite = pcc.adam_step(opt, plist, loss)
        ema_step(pairs, pcc.EMA_DECAY)
        frozen_grads = sum(1 for n, p in model.named_parameters() if not p.requires_grad and p.grad is not None)
        totals, moved_n = {}, {}
        for n, p in model.named_parameters():
            if not p.requires_grad:
                continue
            g = group(n)
            totals[g] = totals.get(g, 0) + 1
            moved_n[g] = moved_n.get(g, 0) + int(not torch.equal(p.detach(), before[n]))
        model_frozen = frozen_tensors(model)
        ema_frozen = frozen_tensors(ema)
        moved.append({"update": step, "loss": float(loss.detach()), "loss_finite": finite, **log,
                      "trained_tensors_moved_of_total": {g: f"{moved_n[g]} of {totals[g]}" for g in sorted(totals)},
                      "head_moved": any(not torch.equal(p.detach(), hb[n]) for n, p in head.named_parameters()),
                      "frozen_tensors_with_a_gradient": frozen_grads,
                      "frozen_tensors_bit_identical": f"{sum(torch.equal(model_frozen[k], frozen0[k]) for k in frozen0)} of {len(frozen0)}",
                      "frozen_tensors_bit_identical_in_average": f"{sum(torch.equal(ema_frozen[k], frozen0[k]) for k in frozen0)} of {len(frozen0)}",
                      "frozen_all_identical": all(torch.equal(model_frozen[k], frozen0[k]) and torch.equal(ema_frozen[k], frozen0[k])
                                                  for k in frozen0)})
        before = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
        hb = {n: p.detach().clone() for n, p in head.named_parameters()}
    out["first_updates"] = moved
    ok = (out["zero_at_start"]["delta_nonzero_elements"] == 0 and out["zero_at_start"]["all_equal_plain_sum"]
          and out["zero_at_start"]["all_features_equal_p1bi_untrained_copy"]
          and all(v["byte_identical"] for v in same.values()) and all(m["frozen_all_identical"] for m in moved)
          and all(m["frozen_tensors_with_a_gradient"] == 0 for m in moved))
    out["identities_hold"] = ok
    (folder / "check.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "adapted_layers"}), flush=True)
    return 0 if ok else 1


# ---------------------------------------------------------------------------------------------------------------------------------------
# train (paper1_copy_correction.cmd_train's resumable loop; the changes: this network, only trained weights in the optimiser, the
# average and the checkpoints, and P1-bq's labels)


def settings_key(args):
    return {k: getattr(args, k) for k in ("positives", "seed", "batch", "lr", "updates", "centre_weight", "ema_decay", "red_net",
                                          "blue_net", "empty_net")} | {"rank": RANK, "alpha": ALPHA, "kind": KIND}


def cmd_train(args):
    folder = ps.run_dir(args)
    if (folder / "done.json").is_file():
        print(json.dumps({"done": True, "folder": str(folder), "record": json.loads((folder / "done.json").read_text())}), flush=True)
        return 0
    job_begin = time.time()
    stop_flag = {"signal": None}

    def on_signal(signum, frame):
        stop_flag["signal"] = signal.Signals(signum).name
    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGUSR1, on_signal)

    gpu_stop, guard_from = args.gpu_hours_stop, None
    if args.gpu_hours_stop_from:
        guard_from = pdisc.resolve(args.root, args.gpu_hours_stop_from)
        if not Path(guard_from).is_file():
            raise SystemExit(f"--gpu-hours-stop-from: no {guard_from}")
        gpu_stop = json.loads(Path(guard_from).read_text())["cost_guard_gpu_hours"]
    if args.centre_weight < 0 or not 0 <= args.ema_decay < 1:
        raise SystemExit("--centre-weight must be 0 or more and --ema-decay in [0, 1)")

    pics, counts, names, train_idx, val_idx = pcc.load_data(args)
    tr_x, tr_c = pics[train_idx], counts[train_idx]
    val = pi.validation_set(pics[val_idx], counts[val_idx])
    nets, encoder = ps.load_three(args)

    torch.manual_seed(args.seed)
    model, head = build(nets[0], args.centre_weight)
    train_names = [names[i] for i in train_idx]
    maps, saved_maps = (pi.centre_maps(train_names, args.centre_maps) if head is not None else (None, None))
    plist = params(model, head)
    opt = torch.optim.Adam(plist, lr=args.lr, betas=pi.BETAS)
    use_ema = args.ema_decay > 0
    ema = make_ema(model) if use_ema else None
    pairs = ema_pairs(ema, model) if use_ema else None
    judged = ema if use_ema else model
    settings = {"item": "P1-bq", "recipe": "the correction as rank-16 LoRA adapters on a frozen copy of the red expert's EDM2-xs U-Net, "
                                           "P1-bi's zero-initialised input and output layers trained, centre head at weight 10, "
                                           "weights averaged at 0.999",
                "positives": args.positives, "positives_count": len(names), "train_scenes": len(train_idx),
                "validation_scenes": len(val_idx), "validation_names": [names[i] for i in val_idx],
                "split_rule": f"identical pictures grouped; groups in render-index order; every {pi.VAL_NTH}th group held out",
                "updates": args.updates, "batch": args.batch, "lr": args.lr, "betas": list(pi.BETAS), "seed": args.seed,
                "lr_reason": "P1-bi's and Method A's rate, kept so P1-bq differs from P1-bi only in what is trained; also a usual LoRA rate",
                "P_mean": pi.P_MEAN, "P_std": pi.P_STD, "sigma_data": pi.SIGMA_DATA, "loss_source": pi.LOSS_SOURCE,
                "val_every": args.val_every, "val_draws": pi.VAL_DRAWS, "val_seed": pi.VAL_SEED,
                "weights": weight_breakdown(model), "frozen_fingerprint": fingerprint(model), "rank": RANK, "alpha": ALPHA,
                "red_net": args.red_net, "blue_net": args.blue_net, "empty_net": args.empty_net,
                "network": "P1-bi's copy of the red expert's U-Net with every copied weight frozen and run in evaluation mode; rank-16 "
                           "adapters (A with the layer's kernel, B a zero-initialised 1x1, scale alpha/r = 1) on its 122 convolutions "
                           "and attention projections; D_red, D_blue, D_empty through a zero 1x1 convolution added to the first feature "
                           "map; count through the expert's frozen class embedding; last 64x64 decoder block through a zero 3x3 "
                           "convolution to 3 channels, times c_out(sigma), added to the plain sum",
                "adapted_layers": model.adapted,
                "precision": "the copy runs at the expert's dtype (fp16 activations on a GPU); adapters hold fp32 weights cast to the "
                             "activation dtype; nan_to_num on every gradient",
                "centre_weight": args.centre_weight,
                "centre_head": (f"a 1 by 1 convolution from the copy's last 64 by 64 decoder block ({model.width} channels) to 2 maps; "
                                "trained with the copy, never used when sampling") if head is not None else "none",
                "centre_maps": args.centre_maps if head is not None else None,
                "ema_decay": args.ema_decay, "judged": "interaction-final.pt: the averaged weights at the last update (screened); "
                                                      "interaction.pt: the averaged weights with the lowest validation loss",
                "save_every": args.save_every, "resume_every": args.resume_every, "patience": "none",
                "gpu_hours_stop": gpu_stop, "gpu_hours_stop_from": str(guard_from) if guard_from else None}
    if saved_maps is not None:
        settings["centre_blob_pixels"] = saved_maps["blob_pixels"]
    print(json.dumps({k: v for k, v in settings.items() if k not in ("validation_names", "adapted_layers")}), flush=True)

    gen = torch.Generator().manual_seed(args.seed)
    state = {"update": 0, "best": {"update": None, "validation_loss": math.inf}, "val_curve": [], "losses": [], "logs": [],
             "train_seconds": 0.0, "monitor_seconds": 0.0, "monitor_evaluations": 0, "wandb_id": None, "segments": [],
             "rate": None, "nonfinite_updates": 0}
    resume_path = folder / "resume.pt"
    resumed = resume_path.is_file()
    if resumed:
        r = torch.load(resume_path, map_location="cpu", weights_only=False)
        if r["settings_key"] != settings_key(args):
            raise SystemExit(f"resume.pt was written by a run with other settings: {r['settings_key']} against {settings_key(args)}")
        if r["frozen_fingerprint"] != fingerprint(model):
            raise SystemExit("resume.pt: the rebuilt frozen copy does not match the one trained")
        load_trained(model, r["model"])
        if head is not None:
            head.load_state_dict(r["head"])
        if use_ema:
            load_trained(ema, r["ema"])
        opt.load_state_dict(r["opt"])
        gen.set_state(r["gen"])
        pc.set_rng_state(r["rng"])
        state.update(r["state"])
        print(json.dumps({"resumed_from": state["update"], "best_update": state["best"]["update"],
                          "train_seconds_so_far": round(state["train_seconds"], 1)}), flush=True)
    state["segments"].append({"job": os.environ.get("SLURM_JOB_ID"), "node": os.uname().nodename, "device": ps.device_name(),
                              "start_update": state["update"], "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})

    wb = None
    if args.wandb:
        try:
            import wandb
            if state["wandb_id"] is None:
                state["wandb_id"] = wandb.util.generate_id()
            wb = wandb.init(entity=pi.WANDB_ENTITY, project=pi.WANDB_PROJECT, job_type="paper1-lora-copy-correction",
                            id=state["wandb_id"], resume="allow",
                            config={k: v for k, v in settings.items() if k not in ("validation_names", "adapted_layers")},
                            **pi.wandb_labels(args))
            if getattr(args, "wandb_title", None):
                wb.config.update({"code_name": args.run}, allow_val_change=True)
        except Exception as error:
            print(json.dumps({"wandb": f"not logging: {error}"}), flush=True)
            wb = None
    monitor = None
    if args.eval_every > 0:
        import paper1_monitor
        monitor = paper1_monitor.MethodAMonitor(nets, encoder, folder, wb, seeds=args.eval_seeds, split=args.eval_split,
                                                reference=args.eval_reference)
        monitor.seconds, monitor.evaluations = state["monitor_seconds"], state["monitor_evaluations"]

    best, val_curve, losses, logs = state["best"], state["val_curve"], state["losses"], state["logs"]

    def validate(update):
        v = pi.validation_loss(nets, judged, val)
        val_curve.append({"update": update, "validation_loss": round(v, 6)})
        if v < best["validation_loss"]:
            best.update(update=update, validation_loss=v)
            save_checkpoint(folder / "interaction.pt", judged, settings, update, v)
        print(json.dumps({"update": update, "validation_loss": round(v, 6), "best_update": best["update"]}), flush=True)
        if wb is not None:
            wb.log({"validation_loss": v}, step=update)

    seg_mark = [time.time()]

    def save_resume():
        state["train_seconds"] += time.time() - seg_mark[0]
        seg_mark[0] = time.time()
        if monitor is not None:
            state["monitor_seconds"], state["monitor_evaluations"] = monitor.seconds, monitor.evaluations
        model.last_h = None
        pc.atomic_save({"model": trained_state(model), "head": head.state_dict() if head is not None else None,
                        "ema": trained_state(ema) if use_ema else None, "opt": opt.state_dict(), "gen": gen.get_state(),
                        "rng": pc.rng_state(), "state": state, "settings_key": settings_key(args),
                        "frozen_fingerprint": fingerprint(model)}, resume_path)

    if not resumed:
        validate(0)
        if monitor is not None:
            monitor.evaluate(judged, 0)
    seg_begin, seg_updates, paused = time.time(), 0, None
    already_hours = state["train_seconds"] / 3600
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    for update in range(state["update"] + 1, args.updates + 1):
        idx, sigma, noise = pcc.draw(gen, len(tr_x), args.batch)
        loss, log = pcc.update_loss(nets, model, head, tr_x[idx].to(DEV), tr_c[idx].to(DEV), sigma.to(DEV), noise.to(DEV),
                                    maps[idx].to(DEV) if head is not None else None, args.centre_weight)
        if not pcc.adam_step(opt, plist, loss):
            state["nonfinite_updates"] += 1
        if use_ema:
            ema_step(pairs, args.ema_decay)
        losses.append(float(loss.detach()))
        logs.append(log)
        state["update"] = update
        seg_updates += 1
        if wb is not None and update % 10 == 0:
            wb.log({"loss": float(np.nanmean(losses[-10:])),
                    **{k: float(np.nanmean([l[k] for l in logs[-10:]])) for k in log}}, step=update)
        if seg_updates == pdisc.TIMING_UPDATES:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            rate = (time.time() - seg_begin) / seg_updates
            state["rate"] = rate
            pdisc.stop_if_over(folder, {"stage": "p1bq-lora-copy-correction-train", "seconds_per_update": round(rate, 5),
                                        "hours_per_1000_updates": round(rate * 1000 / 3600, 4), "updates": args.updates,
                                        "segment_start_update": update - seg_updates, "device": ps.device_name(),
                                        "already_gpu_hours": round(already_hours, 3), "other_gpu_hours": 0.0,
                                        "projected_gpu_hours": pdisc.projection(rate, args.updates - update + seg_updates,
                                                                                already_hours, 0.0),
                                        "peak_gpu_mib": (round(torch.cuda.max_memory_allocated() / 2 ** 20)
                                                         if torch.cuda.is_available() else None),
                                        "gpu_hours_stop_from": str(guard_from) if guard_from else None},
                               stop_override=gpu_stop)
        if update % args.val_every == 0 or update == args.updates:
            validate(update)
        if monitor is not None and (update % args.eval_every == 0 or update == args.updates):
            monitor.evaluate(judged, update)
        if args.save_every > 0 and update % args.save_every == 0:
            save_checkpoint(folder / f"ckpt-{update:06d}.pt", judged, settings, update,
                            val_curve[-1]["validation_loss"] if val_curve[-1]["update"] == update else None)
        if update % 1000 == 0 or update <= 3:
            print(json.dumps({"update": update, "loss": round(losses[-1], 6), "nonfinite_updates": state["nonfinite_updates"],
                              **{k: round(float(np.nanmean([l[k] for l in logs[-50:]])), 6) for k in log}}), flush=True)
        if update == args.updates:
            break
        hours = (time.time() - job_begin) / 3600
        why = (stop_flag["signal"] or ("stop-at-update" if args.stop_at_update and update >= args.stop_at_update else None)
               or ("stop-after-hours" if args.stop_after_hours and hours >= args.stop_after_hours else None))
        if update % args.resume_every == 0 or why:
            save_resume()
        if why:
            paused = {"paused_at": update, "why": why, "job_hours": round(hours, 3)}
            break

    if paused is not None:
        state["segments"][-1].update(end_update=state["update"], **paused)
        save_resume()
        print(json.dumps(paused), flush=True)
        if wb is not None:
            wb.finish(exit_code=PAUSED)
        return PAUSED

    state["train_seconds"] += time.time() - seg_mark[0]
    seconds = state["train_seconds"]
    every = pi.LOSS_CURVE_EVERY
    state["segments"][-1].update(end_update=args.updates)
    result = {"updates": args.updates, "seconds": round(seconds, 1), "seconds_per_update_first_200_last_segment": state["rate"],
              "segments": state["segments"], "nonfinite_updates": state["nonfinite_updates"],
              "peak_gpu_mib_last_segment": round(torch.cuda.max_memory_allocated() / 2 ** 20) if torch.cuda.is_available() else None,
              "loss_curve_every": every,
              "loss_curve": [round(float(np.nanmean(losses[i:i + every])), 6) for i in range(0, len(losses), every)],
              "validation_curve": val_curve, "validation_loss_plain_sum": val_curve[0]["validation_loss"],
              "best_update": best["update"], "best_validation_loss": round(best["validation_loss"], 6),
              "checkpoint": str(folder / "interaction.pt"), "settings": settings, "device": ps.device_name(),
              "wandb_run": wb.url if wb is not None else None,
              "term_curves": {k: [round(float(np.nanmean([l[k] for l in logs[i:i + every]])), 6) for i in range(0, len(logs), every)]
                              for k in (logs[0] if logs else {})}}
    if monitor is not None:
        result["monitor"] = monitor.summary(seconds)
    if head is not None:
        torch.save(head.state_dict(), folder / "centre-head.pt")
    if use_ema:
        save_checkpoint(folder / "interaction-final.pt", ema, settings, args.updates, val_curve[-1]["validation_loss"])
        result.update({"final_checkpoint": str(folder / "interaction-final.pt"), "final_validation_loss": val_curve[-1]["validation_loss"]})
    model.last_h = None
    save_checkpoint(folder / "interaction-final-raw.pt", model, settings, args.updates, None)
    (folder / "train.json").write_text(json.dumps(result, indent=1) + "\n")
    (folder / "done.json").write_text(json.dumps({"updates": args.updates, "segments": len(state["segments"]),
                                                  "final_checkpoint": result.get("final_checkpoint"),
                                                  "finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, indent=1) + "\n")
    print(json.dumps({k: result[k] for k in ("updates", "seconds", "best_update", "best_validation_loss", "validation_loss_plain_sum")}),
          flush=True)
    if wb is not None:
        wb.finish()
    return 0


# ---------------------------------------------------------------------------------------------------------------------------------------
# speed, screen, compare


def cmd_speed(args):
    use_lora_in_pcc()
    return pcc.cmd_speed(args)


def cmd_screen(argv):
    import paper1_best_sampler as pbs
    import paper1_layout_repair as lr
    plain = pbs.load_correction

    def load_correction(args, nets):
        if args.correction != "centre" or not is_lora_checkpoint(args.checkpoint):
            return plain(args, nets)
        model, rec = load_lora(args.checkpoint, args.edm2)
        return (lambda k, n: pi.interaction_denoiser(nets, model, k, n, applications=lr.APPLICATIONS)), \
            {"correction": "centre", "checkpoint": str(args.checkpoint), "checkpoint_update": rec.get("update"),
             "checkpoint_kind": KIND, "weights": rec.get("weights")}

    pbs.load_correction = load_correction
    return pbs.main(["sample"] + list(argv))


def cmd_compare(args):
    folder = ps.run_dir(args)
    a = torch.load(pdisc.resolve(args.root, args.a), map_location="cpu", weights_only=False)
    b = torch.load(pdisc.resolve(args.root, args.b), map_location="cpu", weights_only=False)
    diffs = {k: float((a["trained"][k].float() - b["trained"][k].float()).abs().max()) for k in a["trained"]}
    out = {"a": args.a, "b": args.b, "tensors": len(diffs), "bit_identical_tensors": sum(1 for v in diffs.values() if v == 0),
           "max_abs_diff": max(diffs.values()), "max_abs_diff_tensor": max(diffs, key=diffs.get),
           "same_frozen_fingerprint": a["frozen_fingerprint"] == b["frozen_fingerprint"]}
    (folder / "compare.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out), flush=True)
    return 0


# ---------------------------------------------------------------------------------------------------------------------------------------


def build_parser():
    ap = pcc.build_parser()
    ap.description = __doc__
    sub = next(a for a in ap._actions if isinstance(a, argparse._SubParsersAction))
    p = sub.add_parser("compare")
    p.add_argument("--run", required=True)
    p.add_argument("--root", default=str(ROOT))
    p.add_argument("--a", required=True, help="a checkpoint written here (the resumed run's interaction-final-raw.pt)")
    p.add_argument("--b", required=True, help="another (the unbroken run's)")
    return ap


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv and argv[0] == "screen":
        return cmd_screen(argv[1:])
    args = build_parser().parse_args(argv)
    return {"check": cmd_check, "speed": cmd_speed, "train": cmd_train, "compare": cmd_compare}[args.stage](args)


if __name__ == "__main__":
    sys.exit(main() or 0)
