#!/usr/bin/env python3
"""Paper 1, P1-bi: the correction as a trainable copy of the red expert's own network (ControlNet-style).

The design (supervisor page, 2026-12-03 08:53 UTC entry, "P1-bi"): the correction delta that Method A adds to the plain sum,

    D_new(x, sigma) = D_red(x, sigma) + D_blue(x, sigma) - D_empty(x, sigma) + delta(x, sigma, count, D_red, D_blue, D_empty),

is no longer a small U-Net built from scratch (paper1_interaction.InteractionNet, 9.9 million weights at width 192) but a copy of the
red expert's EDM2 edm2-img64-xs U-Net with every weight copied, following ControlNet's recipe (Zhang, Rao and Agrawala 2023,
arXiv 2302.05543: a trainable copy of the base network, conditioning fed in through zero-initialised convolutions, the copy's output
returned through a zero-initialised layer, so that before training the copy changes nothing).

The network (CopyCorrection below), from input to output:
  - the noisy picture enters exactly as the expert reads it: c_in(sigma) x = x / sqrt(sigma^2 + 0.25), joined with a channel of ones,
    through the copy's own first 3 by 3 convolution (enc["64x64_conv"], 4 to 128 channels), at the dtype the expert runs in (fp16 on
    a GPU, networks_edm2.py Precond.forward);
  - the three experts' denoised predictions D_red, D_blue, D_empty (9 channels at 64 by 64) go through a 1 by 1 convolution to 128
    channels whose weights and bias start at zero ("feed"), added to that first feature map, so the sum is both the next block's input
    and the first skip connection;
  - the noise level enters as the expert's own noise label c_noise = log(sigma) / 4 through the copy's Fourier features and noise
    embedding, and the asked count as the expert's own class embedding (emb_label on the count's one-hot of 3, scaled by sqrt(3), joined
    with the noise embedding at the expert's label balance), so the count reaches every block through the copied embedding path;
  - every encoder and decoder block of the copy, unchanged (attention at 16 by 16 and 8 by 8 as in the expert);
  - the copy's last 64 by 64 decoder block (128 channels) goes through a 3 by 3 convolution to 3 channels whose weights and bias start
    at zero ("out"), in place of the expert's own output convolution (out_conv and its gain are dropped from the copy, since the
    correction's output is not the expert's denoising output);
  - delta = c_out(sigma) * out(...), c_out(sigma) = 0.5 sigma / sqrt(sigma^2 + 0.25), as Method A scales its correction
    (paper1_interaction.InteractionNet.forward), added to the plain sum by paper1_interaction.combined.
  Because "out" starts at zero, delta is exactly 0 before the first update and D_new is the plain sum exactly (subcommand check).
  The learned loss uncertainty u(sigma) is Method A's (a linear layer on paper1_interaction.fourier, 33 weights, starting at 0), so the
  training loss is paper1_interaction.training_loss unchanged.
  Weights (printed by check and recorded in every checkpoint): the copied U-Net without its output layer, plus feed and out.

The copy keeps EDM2's magnitude-preserving layers (MPConv with forced weight normalisation in training mode: each weight row is
rescaled to unit norm before use, so the copied weights have elements of root-mean-square about 1; measured 0.987 over the red expert).
Rescaling a row barely changes what the layer computes (it uses the normalised row in training and in evaluation alike). The expert's
pickle stores its weights in fp16; the copy holds them in fp32 (an Adam step of 2e-4 on a weight near 1 would be lost to fp16
rounding), so its scalar gains are no longer rounded to fp16 and its features differ from the expert's very slightly: passed through the
expert's own output layer they give the expert's denoised picture to within about 1e-3 on the -1 to 1 scale (check measures it). This
does not touch the zero start: delta is exactly 0 whatever the features are. The averaged copy (weight averaging) is always kept in
evaluation mode, so the averaging never rescales its rows.

Training (subcommand train). P1-bi's settings, everything else the centre-head correction's (paper1-methodA-joint4-w192-u48k-centre,
the correction inside B442):
  - the 7,274 equal-count joint touching scenes (paper1-pack-joint4-touching/s1), Method A's split (every tenth group of identical
    pictures held out), validation every 250 updates on 4 fixed draws per held-out scene;
  - EDM2Loss on D_new with the experts' own noise draw (paper1_interaction.training_loss: P_mean -0.8, P_std 1.6, weight
    (sigma^2 + 0.25) / (0.5 sigma)^2, learned uncertainty);
  - the centre head at weight 10 on the same targets (paper1_interaction.CENTRE_MAPS): a 1 by 1 convolution from the copy's last
    64 by 64 decoder block (128 channels) to the red and blue object-centre maps, trained with the copy, never used when sampling;
  - batch 64 (the centre-head run's); Adam (0.9, 0.99) at 2e-4 for every weight. Why 2e-4: it is the rate Method A trains at, and
    on the copy's weights, whose elements have root-mean-square about 1, it is a change of about 0.02 percent of a weight's size per
    update, a fine-tuning step of the size ControlNet takes (1e-5 on Stable Diffusion's weights). EDM2's own rate for this preset
    (train_edm2.py line 33: 0.012, decaying as 1 / sqrt(updates / 35,000), so about 0.003 at the end of its full schedule) is a
    training-from-scratch rate for these weights: 0.3 to 1.2 percent of a weight's size per update, which would overwrite the features
    the copy was taken for. No rate ramp and no decay, as Method A;
  - EDM2's own guard against fp16 gradients: every gradient is passed through nan_to_num before the Adam step (training_loop.py), and
    the number of updates whose loss was not finite is recorded;
  - 48,000 updates, no early stop, weights averaged after every Adam step at 0.999; interaction.pt keeps the averaged weights with the
    lowest validation loss, interaction-final.pt the averaged weights at the last update (the one screened), interaction-final-raw.pt
    the raw weights, ckpt-<update>.pt the averaged weights every 12,000 updates, centre-head.pt the head;
  - resumable exactly as paper1_combined.py (commit ab678a04): resume.pt every 1,000 updates (written atomically), a clean pause
    with exit code 75 after --stop-after-hours, at --stop-at-update or on SIGTERM or SIGUSR1, done.json at the end, so a chain of
    bigbatch jobs joined by afterany trains to the end and a job after the chain's last with afterok runs only when training is done;
  - the cost guard: at the 200th update of every job, the projected GPU-hours of the whole run (hours already trained plus this job's
    measured rate times the updates left) is compared with --gpu-hours-stop, or with the guard written by subcommand speed when
    --gpu-hours-stop-from names its speed.json (1.5 times the projection measured there); past it the run stops with exit 3 and
    stop.json (paper1_disc.stop_if_over).

Subcommands:
  check   On one batch of training scenes at the experts' noise draw, and at every one of the sampler's 32 noise levels: the untrained
          copy's delta is exactly zero (no nonzero element) and D_new equals the plain sum exactly (torch.equal), for counts 1, 2 and 3;
          the copy's last decoder features passed through the expert's own output layer reproduce the red expert's D (the copy is the
          expert); the sampler twice per step through paper1_interaction.interaction_denoiser writes pictures byte-identical to
          paper1_sample's plain sum on a few seeds per count; and after one and two Adam updates, which layers have moved (one update
          moves only out, the head and the uncertainty layer; the second reaches the copy). Writes check.json; exit 1 when an identity
          fails.
  speed   Times the training update on this card at the training batch (after warm-up updates, on a throwaway copy of the state), one
          validation reading and one in-training evaluation, and writes speed.json: seconds per update, peak GPU memory, projected
          training GPU-hours for --updates, the projected wall hours with validation and evaluations, and the cost guard (1.5 times
          the projected training GPU-hours). With --method-a also times Method A's centre-head update (width 192, the same batch) on
          the same card, so a rate measured on one card can be carried to another through Method A's rates measured on both. If
          speed.json already exists the subcommand prints it and exits 0 (so every job of a chain may carry it).
  train   As above.
  screen  paper1_best_sampler.py sample, able to load this file's checkpoints: every argument after "screen" goes to it, and a
          --checkpoint written here is loaded as a CopyCorrection and run through paper1_interaction.interaction_denoiser twice per
          step, exactly as B442 runs its correction; any other checkpoint passes straight through.

Usage (cluster, through paper1_gpu.sbatch; folders absolute or under /datasets/mmolefe/poe_repair_min/paper1/):
  python paper1_copy_correction.py check --run paper1-p1bi-smoke/check --batch 16
  python paper1_copy_correction.py speed --run paper1-p1bi-copy-correction/speed-3090
  python paper1_copy_correction.py train --run paper1-p1bi-copy-correction --eval-every 1000 --stop-after-hours 21 \\
      --gpu-hours-stop-from paper1-p1bi-copy-correction/speed-3090/speed.json
  python paper1_copy_correction.py screen --run paper1-p1bi-copy-correction/screen-rows \\
      --checkpoint paper1-p1bi-copy-correction/interaction-final.pt \\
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paper1_sample as ps  # noqa: E402
import paper1_disc as pdisc  # noqa: E402
import paper1_interaction as pi  # noqa: E402
import paper1_combined as pc  # noqa: E402
import paper1_inductive as pind  # noqa: E402

DEV = ps.DEV
ROOT = ps.PAPER1_ROOT
KIND = "p1bi-copy-correction"          # the checkpoint's "kind", which screen and load_copy recognise
UPDATES = 48000
BATCH = 64
LR = 2e-4
EMA_DECAY = 0.999
CENTRE_WEIGHT = 10.0
SAVE_EVERY = 12000
RESUME_EVERY = 1000
COST_FACTOR = 1.5                      # the cost guard is this times the projection measured by speed
PAUSED = pc.PAUSED                     # 75
B442_CHECKPOINT = ROOT / "paper1-methodA-joint4-w192-u48k-centre" / "interaction.pt"


def edm2():
    """EDM2's network module (its magnitude-preserving helpers), importable once paper1_sample.use_edm2 has run."""
    from training import networks_edm2
    return networks_edm2


# ---------------------------------------------------------------------------------------------------------------------------------------
# The network


class CopyCorrection(nn.Module):
    """delta(x, sigma, count, D_red, D_blue, D_empty) = c_out(sigma) * out(copy of the red expert's U-Net, fed the three predictions)."""

    inputs = "experts"                 # what paper1_interaction's denoiser, loss and monitor read off a correction
    two_count = False
    attention16 = False

    def __init__(self, expert):
        """expert: the red expert's EDM2 Precond (paper1_sample.load_net). Every weight of its U-Net is copied."""
        super().__init__()
        self.unet = copy.deepcopy(expert.unet).float().requires_grad_(True)
        self.unet.out_conv = None                            # the expert's output layer is replaced by `out`
        del self.unet.out_gain
        self.use_fp16 = bool(expert.use_fp16)
        self.label_dim = int(expert.label_dim)
        first = self.unet.enc["64x64_conv"].out_channels
        last = list(self.unet.dec.values())[-1].out_channels
        self.width = last
        self.feed = nn.Conv2d(9, first, 1)                   # D_red, D_blue, D_empty in, added to the first feature map
        self.out = nn.Conv2d(last, 3, 3, padding=1)          # the correction's 3 channels out
        for layer in (self.feed, self.out):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        self.logvar_linear = nn.Linear(pi.FOURIER, 1)        # Method A's learned uncertainty u(sigma); loss only
        nn.init.zeros_(self.logvar_linear.weight)
        nn.init.zeros_(self.logvar_linear.bias)
        self.last_h = None                                   # the last 64 by 64 decoder block's output, for the centre head

    def labels(self, count):
        """(n,) counts 1 to 3 (0 is "no count": zeros) or an (n, 3) float vector, to the expert's class-label vector."""
        return count.float() if count.dim() == 2 else pi.count_onehot(count)

    def features(self, x, sigma, count, d_red, d_blue, d_empty):
        """The copy's last decoder features (n, 128, 64, 64), at the dtype the expert runs in. UNet.forward's lines (networks_edm2.py),
        with the feed added after the first convolution."""
        ne = edm2()
        u = self.unet
        s4 = sigma.float().view(-1, 1, 1, 1)
        dtype = torch.float16 if (self.use_fp16 and x.device.type == "cuda") else torch.float32
        c_noise = sigma.float().flatten().log() / 4
        emb = u.emb_noise(u.emb_fourier(c_noise))
        lab = self.labels(count).reshape(-1, self.label_dim)
        emb = ne.mp_sum(emb, u.emb_label(lab * np.sqrt(lab.shape[1])), t=u.label_balance)
        emb = ne.mp_silu(emb)
        h = (pi.c_in(s4) * x.float()).to(dtype)
        h = torch.cat([h, torch.ones_like(h[:, :1])], dim=1)
        skips = []
        for name, block in u.enc.items():
            if "conv" in name:
                h = block(h)
                h = h + self.feed(torch.cat([d_red, d_blue, d_empty], 1).float()).to(h.dtype)
            else:
                h = block(h, emb)
            skips.append(h)
        for name, block in u.dec.items():
            if "block" in name:
                h = ne.mp_cat(h, skips.pop(), t=u.concat_balance)
            h = block(h, emb)
        return h

    def raw(self, x, sigma, count, d_red, d_blue, d_empty):
        h = self.features(x, sigma, count, d_red, d_blue, d_empty)
        self.last_h = h
        return self.out(h.float())

    def forward(self, x, sigma, count, d_red=None, d_blue=None, d_empty=None):
        return pi.c_out(sigma.float().view(-1, 1, 1, 1)) * self.raw(x, sigma, count, d_red, d_blue, d_empty)

    def logvar(self, sigma):
        return self.logvar_linear(pi.fourier(sigma.float())).view(-1, 1, 1, 1)


def weight_count(model, with_logvar=False):
    return sum(p.numel() for n, p in model.named_parameters() if with_logvar or not n.startswith("logvar_linear"))


def weight_breakdown(model):
    return {"copied_unet": sum(p.numel() for p in model.unet.parameters()),
            "feed_zero_1x1": sum(p.numel() for p in model.feed.parameters()),
            "out_zero_3x3": sum(p.numel() for p in model.out.parameters()),
            "total_used_when_sampling": weight_count(model),
            "uncertainty_loss_only": weight_count(model, True) - weight_count(model)}


def make_ema(model):
    """The averaged copy: a deep copy with no gradients, always in evaluation mode (see the docstring)."""
    model.last_h = None
    ema = copy.deepcopy(model).requires_grad_(False).eval()
    return ema


def build(expert, centre_weight):
    """At the current global seed: the copy, then (centre weight above 0) the centre head. Returns (copy, head or None)."""
    model = CopyCorrection(expert).to(DEV).train()
    head = nn.Conv2d(model.width, 2, 1).to(DEV).train() if centre_weight > 0 else None
    return model, head


def params(model, head):
    return list(model.parameters()) + (list(head.parameters()) if head is not None else [])


def update_loss(nets, model, head, x0, count, sigma, noise, maps, centre_weight):
    """paper1_interaction.training_loss on D_new plus centre_weight times the centre term (the base trainer's lines)."""
    loss = pi.training_loss(nets, model, x0, count, sigma, noise)
    log = {}
    if head is not None:
        c_term = ((head(model.last_h.float()) - maps) ** 2).mean()
        loss = loss + centre_weight * c_term
        log["centre_term"] = float(c_term.detach())
    return loss, log


def adam_step(opt, plist, loss):
    """Backward, EDM2's nan_to_num on every gradient, the Adam step. Returns whether the loss was finite."""
    opt.zero_grad(set_to_none=True)
    loss.backward()
    for p in plist:
        if p.grad is not None:
            torch.nan_to_num(p.grad, nan=0, posinf=0, neginf=0, out=p.grad)
    opt.step()
    return bool(torch.isfinite(loss.detach()))


# ---------------------------------------------------------------------------------------------------------------------------------------
# Checkpoints


def save_checkpoint(path, model, settings, update, val):
    torch.save({"kind": KIND, "copy": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                "red_net": settings["red_net"], "weights": weight_breakdown(model), "update": update, "validation_loss": val,
                "settings": settings}, path)


def is_copy_checkpoint(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False).get("kind") == KIND
    except Exception:
        return False


def load_copy(path, edm2_dir=ps.EDM2_DIR):
    """A checkpoint written here to a CopyCorrection on DEV in evaluation mode with no gradients, and its record."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if ckpt.get("kind") != KIND:
        raise SystemExit(f"{path} is not a {KIND} checkpoint")
    ps.use_edm2(edm2_dir)
    expert, _ = ps.load_net(ckpt["red_net"])
    model = CopyCorrection(expert)
    model.load_state_dict(ckpt["copy"])
    del expert
    return model.to(DEV).eval().requires_grad_(False), {k: v for k, v in ckpt.items() if k != "copy"}


# ---------------------------------------------------------------------------------------------------------------------------------------
# Data


def load_data(args):
    pos_dir = pdisc.resolve(args.root, args.positives)
    pics, counts, names = pdisc.load_folder(pos_dir)
    train_idx, val_idx = pi.split_scenes(pics, names)
    shared = {names[i] for i in train_idx} & {names[i] for i in val_idx}
    if shared:
        raise SystemExit(f"{len(shared)} scenes on both sides of the split")
    return pics, counts, names, train_idx, val_idx


def draw(gen, n, batch):
    idx = torch.randint(n, (batch,), generator=gen)
    sigma = pi.draw_sigma(batch, gen)
    noise = torch.randn((batch, 3, 64, 64), generator=gen)
    return idx, sigma, noise


# ---------------------------------------------------------------------------------------------------------------------------------------
# check


def cmd_check(args):
    folder = ps.run_dir(args)
    pics, counts, names, train_idx, _ = load_data(args)
    tr_x, tr_c = pics[train_idx], counts[train_idx]
    nets, encoder = ps.load_three(args)
    red = nets[0]
    torch.manual_seed(args.seed)
    model, head = build(red, CENTRE_WEIGHT)
    out = {"device": ps.device_name(), "batch": args.batch, "weights": weight_breakdown(model),
           "expert_weights": sum(p.numel() for p in red.parameters()),
           "method_a_weights_width_192": pi.weight_count(pi.InteractionNet(192)),
           "copied_weight_rms": float(torch.cat([p.detach().flatten() for n, p in model.unet.named_parameters()
                                                 if p.ndim >= 2]).pow(2).mean().sqrt())}

    gen = torch.Generator().manual_seed(args.seed)
    idx, sigma, noise = draw(gen, len(tr_x), args.batch)
    x0 = tr_x[idx].to(DEV)

    # (a) the copy is the expert: its last features through the expert's own output layer give the red expert's D. First in
    # evaluation mode before any training-mode pass (the copied rows as saved), then after one training-mode pass, whose forced
    # weight normalisation rescales each row to unit norm (EDM2's normalize adds 1e-4 to the norm, so a rescaled row computes very
    # slightly differently)
    def copy_vs_red():
        model.eval()
        with torch.no_grad():
            sg = sigma.to(DEV)
            xt = x0 + sg.view(-1, 1, 1, 1) * noise.to(DEV)
            cnt = tr_c[idx].to(DEV)
            lab = pi.count_labels(cnt)[0]
            d_r, d_b, d_e = pi.expert_guesses(nets, xt, sg, *pi.count_labels(cnt))
            h = model.features(xt, sg, cnt, d_r, d_b, d_e)
            f_x = red.unet.out_conv(h, gain=red.unet.out_gain)
            s4 = sg.view(-1, 1, 1, 1)
            d_copy = pi.c_skip(s4) * xt + pi.c_out(s4) * f_x.float()
            d_red = red(xt, sg, lab)
        return {"max_abs_diff": float((d_copy - d_red).abs().max()), "equal": bool(torch.equal(d_copy, d_red))}
    out["copy_reproduces_red_expert"] = {"as_copied_eval_mode": copy_vs_red()}

    # (b) delta exactly 0 and D_new the plain sum exactly, at the experts' noise draw and at the sampler's 32 levels, counts 1 to 3,
    # in training mode and in evaluation mode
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
                    rows.append({"mode": mode, "level": name, "count": k, "delta_nonzero": int(torch.count_nonzero(delta)),
                                 "equal_plain_sum": bool(torch.equal(pi.combined(d_r, d_b, d_e, delta),
                                                                     pi.combined(d_r, d_b, d_e)))})
    out["zero_at_start"] = {"cases": len(rows), "delta_nonzero_elements": sum(r["delta_nonzero"] for r in rows),
                            "all_equal_plain_sum": all(r["equal_plain_sum"] for r in rows),
                            "levels": len(levels), "modes": ["train", "eval"], "counts": list(ps.COUNTS)}
    out["copy_reproduces_red_expert"]["after_one_training_mode_pass"] = copy_vs_red()

    # (c) the sampler twice per step reproduces the plain sum's pictures
    seeds = list(range(args.sampler_seeds))
    same = {}
    with torch.no_grad():
        for k in ps.COUNTS:
            x, _ = ps.starting_noise(seeds)
            mine = ps.to_uint8(encoder, ps.heun(pi.interaction_denoiser(nets, model, k, len(seeds), applications=2), x, ps.sigmas()))
            x, _ = ps.starting_noise(seeds)
            plain = ps.to_uint8(encoder, ps.heun(ps.plainsum_denoiser(nets, ps.one_hot(k, len(seeds)), ps.one_hot(k, len(seeds))),
                                                 x, ps.sigmas()))
            same[f"count-{k}"] = {"seeds": len(seeds), "byte_identical": bool(np.array_equal(mine, plain)),
                                  "max_abs_diff": int(np.abs(mine.astype(int) - plain.astype(int)).max())}
    out["sampler_twice_per_step_vs_plain_sum"] = same

    # (d) after one and two updates: which layers moved
    model.train()
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    hb = {n: p.detach().clone() for n, p in head.named_parameters()}
    plist = params(model, head)
    opt = torch.optim.Adam(plist, lr=LR, betas=pi.BETAS)
    maps, _ = pi.centre_maps([names[i] for i in train_idx], args.centre_maps)
    moved = []
    for step in (1, 2):
        idx, sigma, noise = draw(gen, len(tr_x), args.batch)
        loss, log = update_loss(nets, model, head, tr_x[idx].to(DEV), tr_c[idx].to(DEV), sigma.to(DEV), noise.to(DEV),
                                maps[idx].to(DEV), CENTRE_WEIGHT)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grads = {n: (0.0 if p.grad is None else float(p.grad.abs().max())) for n, p in model.named_parameters()}
        for p in plist:
            if p.grad is not None:
                torch.nan_to_num(p.grad, nan=0, posinf=0, neginf=0, out=p.grad)
        opt.step()
        groups = {"out": 0, "feed": 0, "logvar_linear": 0, "unet": 0}
        nonzero_grad = {g: 0 for g in groups}
        for n, p in model.named_parameters():
            g = n.split(".")[0]
            # forced weight normalisation rescales copied rows in training mode even without a gradient; count a row as moved
            # only when its gradient was nonzero
            if grads[n] > 0:
                nonzero_grad[g] += 1
            if not torch.equal(p.detach(), before[n]) and grads[n] > 0:
                groups[g] += 1
        moved.append({"update": step, "loss": float(loss.detach()), "tensors_with_nonzero_gradient": nonzero_grad,
                      "tensors_moved_by_gradient": groups,
                      "head_moved": any(not torch.equal(p.detach(), hb[n]) for n, p in head.named_parameters()), **log})
        before = {n: p.detach().clone() for n, p in model.named_parameters()}
    out["first_updates"] = moved
    ok = (out["zero_at_start"]["delta_nonzero_elements"] == 0 and out["zero_at_start"]["all_equal_plain_sum"]
          and all(v["byte_identical"] for v in same.values()))
    out["identities_hold"] = ok
    (folder / "check.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out), flush=True)
    return 0 if ok else 1


# ---------------------------------------------------------------------------------------------------------------------------------------
# speed


def cmd_speed(args):
    folder = ps.run_dir(args)
    if (folder / "speed.json").is_file() and not args.force:
        print(json.dumps({"speed_already_measured": json.loads((folder / "speed.json").read_text())}), flush=True)
        return 0
    pics, counts, names, train_idx, val_idx = load_data(args)
    tr_x, tr_c = pics[train_idx], counts[train_idx]
    val = pi.validation_set(pics[val_idx], counts[val_idx])
    nets, encoder = ps.load_three(args)
    maps, _ = pi.centre_maps([names[i] for i in train_idx], args.centre_maps)
    gen = torch.Generator().manual_seed(args.seed)

    def time_updates(model, head, loss_fn, plist):
        opt = torch.optim.Adam(plist, lr=LR, betas=pi.BETAS)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        for i in range(args.warmup + args.timed):
            if i == args.warmup:
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                begin = time.time()
            idx, sigma, noise = draw(gen, len(tr_x), args.batch)
            loss = loss_fn(model, head, tr_x[idx].to(DEV), tr_c[idx].to(DEV), sigma.to(DEV), noise.to(DEV), maps[idx].to(DEV))
            adam_step(opt, plist, loss)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        rate = (time.time() - begin) / args.timed
        peak = round(torch.cuda.max_memory_allocated() / 2 ** 20) if torch.cuda.is_available() else None
        del opt
        return rate, peak

    torch.manual_seed(args.seed)
    model, head = build(nets[0], CENTRE_WEIGHT)
    rate, peak = time_updates(model, head,
                              lambda m, h, x0, c, s, n, mp: update_loss(nets, m, h, x0, c, s, n, mp, CENTRE_WEIGHT)[0],
                              params(model, head))
    ema = make_ema(model)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.time()
    pi.validation_loss(nets, ema, val)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    val_seconds = time.time() - t0
    mon_seconds = None
    if args.eval_seeds > 0:
        import paper1_monitor
        monitor = paper1_monitor.MethodAMonitor(nets, encoder, folder, None, seeds=args.eval_seeds, split=args.eval_split,
                                                reference="none")
        t0 = time.time()
        monitor.evaluate(ema, 0)
        mon_seconds = time.time() - t0
    out = {"device": ps.device_name(), "batch": args.batch, "warmup_updates": args.warmup, "timed_updates": args.timed,
           "seconds_per_update": round(rate, 5), "peak_gpu_mib": peak, "weights": weight_breakdown(model),
           "updates": args.updates, "projected_train_gpu_hours": round(rate * args.updates / 3600, 3),
           "validation_seconds": round(val_seconds, 2), "validations": args.updates // args.val_every + 1,
           "evaluation_seconds": round(mon_seconds, 2) if mon_seconds is not None else None, "evaluation_seeds": args.eval_seeds,
           "evaluations": args.updates // args.eval_every + 1}
    out["projected_wall_hours"] = round(out["projected_train_gpu_hours"] + val_seconds * out["validations"] / 3600
                                        + (mon_seconds or 0) * out["evaluations"] / 3600, 3)
    out["cost_guard_gpu_hours"] = round(COST_FACTOR * out["projected_train_gpu_hours"], 2)
    out["cost_guard_rule"] = f"{COST_FACTOR} times projected_train_gpu_hours; the trainer compares its own projection of training GPU-hours"
    del model, head, ema
    if args.method_a:
        torch.cuda.empty_cache()
        torch.manual_seed(args.seed)
        ma = pi.InteractionNet(192).to(DEV).train()
        ma_head = nn.Conv2d(192, 2, 1).to(DEV).train()
        feats = {}
        ma.dec[-1].register_forward_hook(lambda m, i, o: feats.__setitem__("h", o))

        def ma_loss(m, h, x0, c, s, n, mp):
            loss = pi.training_loss(nets, m, x0, c, s, n)
            return loss + CENTRE_WEIGHT * ((h(feats["h"]) - mp) ** 2).mean()
        try:
            ma_rate, ma_peak = time_updates(ma, ma_head, ma_loss, list(ma.parameters()) + list(ma_head.parameters()))
            out["method_a_centre_w192"] = {"seconds_per_update": round(ma_rate, 5), "peak_gpu_mib": ma_peak,
                                           "copy_over_method_a": round(rate / ma_rate, 3)}
        except torch.OutOfMemoryError as error:
            out["method_a_centre_w192"] = {"error": f"out of memory at batch {args.batch}: {error}"}
    (folder / "speed.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out), flush=True)
    return 0


# ---------------------------------------------------------------------------------------------------------------------------------------
# train (paper1_combined.cmd_train's resumable loop with this network)


def settings_key(args):
    return {k: getattr(args, k) for k in ("positives", "seed", "batch", "lr", "updates", "centre_weight", "ema_decay", "red_net",
                                          "blue_net", "empty_net")}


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

    pics, counts, names, train_idx, val_idx = load_data(args)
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
    judged = ema if use_ema else model
    settings = {"item": "P1-bi", "recipe": "the correction as a trainable copy of the red expert's EDM2-xs U-Net (ControlNet-style), "
                                           "centre head at weight 10, weights averaged at 0.999",
                "positives": args.positives, "positives_count": len(names), "train_scenes": len(train_idx),
                "validation_scenes": len(val_idx), "validation_names": [names[i] for i in val_idx],
                "split_rule": f"identical pictures grouped; groups in render-index order; every {pi.VAL_NTH}th group held out",
                "updates": args.updates, "batch": args.batch, "lr": args.lr, "betas": list(pi.BETAS), "seed": args.seed,
                "lr_reason": "Method A's rate; on the copy's unit-RMS weights about 0.02 percent of a weight per update (a ControlNet-size "
                             "fine-tuning step); EDM2's own 0.012 decaying to about 0.003 is a from-scratch rate for these weights",
                "P_mean": pi.P_MEAN, "P_std": pi.P_STD, "sigma_data": pi.SIGMA_DATA, "loss_source": pi.LOSS_SOURCE,
                "val_every": args.val_every, "val_draws": pi.VAL_DRAWS, "val_seed": pi.VAL_SEED,
                "weights": weight_breakdown(model), "red_net": args.red_net, "blue_net": args.blue_net, "empty_net": args.empty_net,
                "network": "copy of the red expert's U-Net; noisy picture through its own first convolution; D_red, D_blue, D_empty "
                           "through a zero 1x1 convolution added to the first feature map; count through the expert's class embedding; "
                           "last 64x64 decoder block through a zero 3x3 convolution to 3 channels, times c_out(sigma), added to the plain sum",
                "precision": "the copy runs at the expert's dtype (fp16 activations on a GPU, fp32 weights), as EDM2 trains; nan_to_num "
                             "on every gradient",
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
    print(json.dumps({k: v for k, v in settings.items() if k != "validation_names"}), flush=True)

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
        model.load_state_dict(r["model"])
        if head is not None:
            head.load_state_dict(r["head"])
        if use_ema:
            ema.load_state_dict(r["ema"])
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
            wb = wandb.init(entity=pi.WANDB_ENTITY, project=pi.WANDB_PROJECT, job_type="paper1-copy-correction", id=state["wandb_id"],
                            resume="allow", config={k: v for k, v in settings.items() if k != "validation_names"},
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
        v = pi.validation_loss(nets, judged, val)          # judged is the averaged copy, always in evaluation mode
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
        pc.atomic_save({"model": model.state_dict(), "head": head.state_dict() if head is not None else None,
                        "ema": ema.state_dict() if use_ema else None, "opt": opt.state_dict(), "gen": gen.get_state(),
                        "rng": pc.rng_state(), "state": state, "settings_key": settings_key(args)}, resume_path)

    if not resumed:
        validate(0)
        if monitor is not None:
            monitor.evaluate(judged, 0)
    seg_begin, seg_updates, paused = time.time(), 0, None
    already_hours = state["train_seconds"] / 3600
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    for update in range(state["update"] + 1, args.updates + 1):
        idx, sigma, noise = draw(gen, len(tr_x), args.batch)
        loss, log = update_loss(nets, model, head, tr_x[idx].to(DEV), tr_c[idx].to(DEV), sigma.to(DEV), noise.to(DEV),
                                maps[idx].to(DEV) if head is not None else None, args.centre_weight)
        if not adam_step(opt, plist, loss):
            state["nonfinite_updates"] += 1
        if use_ema:
            pc.ema_step(ema, model, args.ema_decay)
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
            pdisc.stop_if_over(folder, {"stage": "p1bi-copy-correction-train", "seconds_per_update": round(rate, 5),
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
# screen: paper1_best_sampler.py sample, able to load this file's checkpoints


def cmd_screen(argv):
    import paper1_best_sampler as pbs
    import paper1_layout_repair as lr
    plain = pbs.load_correction

    def load_correction(args, nets):
        if args.correction != "centre" or not is_copy_checkpoint(args.checkpoint):
            return plain(args, nets)
        model, rec = load_copy(args.checkpoint, args.edm2)
        return (lambda k, n: pi.interaction_denoiser(nets, model, k, n, applications=lr.APPLICATIONS)), \
            {"correction": "centre", "checkpoint": str(args.checkpoint), "checkpoint_update": rec.get("update"),
             "checkpoint_kind": KIND, "weights": rec.get("weights")}

    pbs.load_correction = load_correction
    return pbs.main(["sample"] + list(argv))


# ---------------------------------------------------------------------------------------------------------------------------------------


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)

    def common(p):
        p.add_argument("--run", required=True)
        p.add_argument("--root", default=str(ROOT))
        p.add_argument("--positives", default=str(pind.POSITIVES))
        p.add_argument("--red-net", default=str(ps.RED_NET))
        p.add_argument("--blue-net", default=str(ps.BLUE_NET))
        p.add_argument("--empty-net", default=str(ps.EMPTY_NET))
        p.add_argument("--edm2", default=str(ps.EDM2_DIR))
        p.add_argument("--centre-maps", default=str(pi.CENTRE_MAPS))
        p.add_argument("--seed", type=int, default=0)
        return p

    p = common(sub.add_parser("check"))
    p.add_argument("--batch", type=int, default=16, help="the batch checked (default 16: fits a 12 GB card)")
    p.add_argument("--sampler-seeds", type=int, default=4, help="seeds per count for the sampler identity (default 4)")

    p = common(sub.add_parser("speed"))
    p.add_argument("--batch", type=int, default=BATCH)
    p.add_argument("--updates", type=int, default=UPDATES, help="the run length projected (default %(default)s)")
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--timed", type=int, default=100)
    p.add_argument("--val-every", type=int, default=pi.VAL_EVERY)
    p.add_argument("--eval-every", type=int, default=1000)
    p.add_argument("--eval-seeds", type=int, default=48, help="seeds of the timed in-training evaluation (0: skip)")
    p.add_argument("--eval-split", default=str(ROOT / "paper1-first-lone-red" / "split.json"))
    p.add_argument("--method-a", action="store_true", help="also time Method A's centre-head update on this card")
    p.add_argument("--force", action="store_true", help="measure again even if speed.json exists")

    p = common(sub.add_parser("train"))
    p.add_argument("--lr", type=float, default=LR)
    p.add_argument("--batch", type=int, default=BATCH)
    p.add_argument("--updates", type=int, default=UPDATES)
    p.add_argument("--val-every", type=int, default=pi.VAL_EVERY)
    p.add_argument("--centre-weight", type=float, default=CENTRE_WEIGHT)
    p.add_argument("--ema-decay", type=float, default=EMA_DECAY)
    p.add_argument("--save-every", type=int, default=SAVE_EVERY)
    p.add_argument("--resume-every", type=int, default=RESUME_EVERY)
    p.add_argument("--stop-after-hours", type=float, default=None, help="pause cleanly (exit 75) after this many hours of this job")
    p.add_argument("--stop-at-update", type=int, default=None, help="pause cleanly (exit 75) at this update (the resume smoke)")
    p.add_argument("--gpu-hours-stop", type=float, default=None)
    p.add_argument("--gpu-hours-stop-from", default=None, help="speed.json whose cost_guard_gpu_hours is the stop")
    p.add_argument("--no-wandb", dest="wandb", action="store_false")
    p.add_argument("--wandb-title", default=None)
    p.add_argument("--wandb-notes", default=None)
    p.add_argument("--wandb-tags", default=None)
    p.add_argument("--wandb-group", default=None)
    p.add_argument("--eval-every", type=int, default=0)
    p.add_argument("--eval-seeds", type=int, default=48)
    p.add_argument("--eval-split", default=str(ROOT / "paper1-first-lone-red" / "split.json"))
    p.add_argument("--eval-reference", default=str(B442_CHECKPOINT))
    return ap


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv and argv[0] == "screen":
        return cmd_screen(argv[1:])
    args = build_parser().parse_args(argv)
    return {"check": cmd_check, "speed": cmd_speed, "train": cmd_train}[args.stage](args)


if __name__ == "__main__":
    sys.exit(main() or 0)
