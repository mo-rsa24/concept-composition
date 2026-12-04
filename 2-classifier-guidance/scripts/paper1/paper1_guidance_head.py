#!/usr/bin/env python3
"""Paper 1, P1-cf: the learned-direction guidance head (the squares toy's G1) on CLEVR. Bar, prediction and screen: supervisor page,
2026-12-04 03:59 UTC (board step CT10). This file imports paper1_interaction.py, paper1_sample.py and paper1_disc.py and changes none
of them.

What it trains. A head reads the noisy picture, the three frozen experts' guesses D_red, D_blue, D_empty and the experts' inner decoder
features at (x, sigma, k) and gives one number phi(x, sigma, k) per picture. Its push c(sigma) grad_x phi goes where Method A adds
delta:

    D_new = D_red + D_blue - D_empty + c(sigma) grad_x phi,      c(sigma) = sigma^2,

and the head is trained with Method A's own EDM2 loss on D_new (paper1_interaction.training_loss's arithmetic: lambda(sigma) /
exp(u(sigma)) (D_new - x0)^2 + u(sigma), u the head's learned uncertainty).

c(sigma) and phi, as the toy (toy/squares_toy.py GuidanceHead, lines 1710 to 1733). The interaction term is a gradient: with
r = log p_joint - (log p_red + log p_blue - log p_empty) at noise sigma, Tweedie gives D_joint - D_plain_sum = sigma^2 grad_x r, so
c(sigma) = sigma^2 and phi stands for r. Inside, phi = (sigma_data / sigma) <c_in x, F(c_in x, D_red, D_blue, D_empty, features;
sigma, k)>, summed over every value, so the part of the push that does not differentiate F is c_out(sigma) F, Method A's delta form;
F's last convolution starts at zero, so phi and the push start at exactly 0 and D_new starts as the plain sum.

F, the head's network (FusedNet). Method A's InteractionNet layout at width 192 (the comparator's width): 12 input channels (c_in x
and the three guesses), two blocks at 64 by 64, two at 32 by 32, two decoder blocks at 64 by 64, the count one-hot in the
conditioning, a zero last convolution. As the toy's FusedUNet, the three experts' inner decoder features are fused into the decoder:
each resolution's three maps (red, blue, empty) are joined and a 1 by 1 convolution projects them to 32 channels. Layers read (the
toy read the last decoder block at every decoder resolution of its experts, 4, 8 and 16 pixels of a 16-pixel canvas; EDM2-xs's
decoder has four resolutions, so the same rule gives four): 8x8_block3 (512 channels), 16x16_block3 (384), 32x32_block3 (256) and
64x64_block3 (128) of each expert. The 8, 16 and 32 pixel projections are brought to 32 by 32 (nearest upsampling) and joined beside
the middle blocks' output; the 64 pixel projection is joined beside the skip at 64 by 64, as the toy joined its full-resolution maps.

Two variants (--variant):
  faithful  grad_x phi through the experts' features and guesses: the experts run with x requiring a gradient, and training keeps the
            graph (create_graph) so the loss reaches the head through the second derivative, as the toy's G1.
  cheaper   the entry's named fallback when the faithful version projects above 24 GPU-hours on a 3090: the experts' guesses and
            features are computed without gradients (detached), and grad_x phi flows only through the head's own reading of x
            (c_in x in F's first convolution and in the inner product).

The recipe (the entry's "current recipe"): the 6,546 training scenes of paper1-pack-joint4-touching/s1 with the 728 held out
(paper1_interaction.split_scenes, checked against the comparator's recorded split), batch 64, Adam 2e-4 with EDM2's betas (0.9,
0.99), seed 0, the data draws (scene indices, sigmas, noise) in paper1_interaction.cmd_train's order from one CPU generator seeded
--seed, so update u sees the same 64 scenes, sigmas and noise as the comparator's update u. No centre head. Weight averaging and
the patience stop as the best correction's run (paper1-methodA-joint4-w192-u48k-centre/train.json): 48,000 updates asked,
validation every 250, patience 8,000 (stop at a reading 8,000 or more updates after the lowest validation loss), and no weight
averaging, since that run's settings carry no ema_decay (nor do the comparator's). head.pt keeps the lowest validation loss (Method
A's rule) and is what the screen samples, as the comparator's interaction.pt is its lowest-validation checkpoint.

Memory: --micro-batches auto runs an update as one batch and, on an out-of-memory error, repeats the same draws split into 2, 4,
... 64 chunks with the gradients added (the same arithmetic up to float order); the number used is recorded.

Resuming: resume.pt (head, optimiser, generator, curves, W&B id) is rewritten every --resume-every updates and at --stop-at (which then
exits, for the resume check); train --resume continues from it.

Subcommands:
  train     train the head; outputs head.pt, head-final.pt, train.json, updates.jsonl, resume.pt in <root>/<run>/.
  checks    on a GPU, before launch: (1) at initialisation the push is exactly zero and D_new equals the plain sum computed by
            paper1_interaction's own path; (2) one update moves only head weights (the experts' weights hashed before and after);
            (3) the validation loss at update 0 equals the plain sum's recorded 0.243712. Writes checks.json; exits 1 on a failure.
  time      seconds per update of each variant at batch 64 (micro-batches as needed) over a few updates after a warm-up, with the
            projection to 48,000 and 29,750 updates. Writes timing.json.
  compare   a straight smoke run against one stopped and resumed: same draws, same losses, final weights within a tolerance.
  sample    one application per step, no repair, no pick: the G1 head (--head head.pt) or a Method A checkpoint (--checkpoint
            interaction.pt) on the chosen seeds, pictures in <run>/count-<k>/<seed>.png. Also the interpretability read: at
            sampler steps 8, 14 and 20 (first evaluation), the share of the correction's size (per pixel, the length of the
            3-channel correction vector) inside the contact band against the band's share of the picture. The contact band is
            read on D_new at that evaluation, decoded to 0 to 1: red and blue pixels by paper1_sample.colour_masks (foreground
            more than 0.1 from the mean empty scene; red where R - B > 0.1, blue the other way), and the band is every red pixel with
            a blue pixel within 2 pixels (5 by 5) plus every blue pixel with a red pixel within 2 pixels. The correction is the push
            for the head, delta for Method A (read the same way, as a reference). Writes band.json and summary.json.
"""
import argparse
import copy
import hashlib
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paper1_sample as ps  # noqa: E402
import paper1_disc as pdisc  # noqa: E402
import paper1_interaction as pi  # noqa: E402

DEV = ps.DEV
ROOT = ps.PAPER1_ROOT
POSITIVES = ROOT / "paper1-pack-joint4-touching" / "s1"
COMPARATOR = ROOT / "paper1-methodA-joint4-w192-u48k"          # Method A width 192, no centre head; its split is checked
BEST_CORRECTION = ROOT / "paper1-methodA-joint4-w192-u48k-centre"
PLAIN_SUM_VALIDATION = 0.243712                                 # the centre run's train.json validation_loss_plain_sum
VARIANTS = ("faithful", "cheaper")
FEATURE_BLOCKS = ("8x8_block3", "16x16_block3", "32x32_block3", "64x64_block3")
FEATURE_CHANNELS = (512, 384, 256, 128)                         # edm2-img64-xs, measured on the red expert
WIDTH = 192
PROJ = 32
UPDATES = 48000
PATIENCE = 8000
RESUME_EVERY = 500
BAND_STEPS = (8, 14, 20)
BAND_PIXELS = 2
GPU_HOURS_LIMIT = 24.0                                          # the entry's switch to the cheaper variant
TOL_INIT = 0.0                                                  # check 1: the push and phi at initialisation must be exactly zero
TOL_PLAIN = 1e-5                                                # check 1: D_new against paper1_interaction's plain sum (same GPU)
TOL_VALIDATION = 1e-3                                           # check 3: relative difference from 0.243712 (another GPU)
TOL_RESUME = 1e-4                                               # compare: largest weight difference after a resume


# ---------------------------------------------------------------------------------------------------------------------------------------
# The experts' inner decoder features


class Taps:
    """Forward hooks on one EDM2 network's decoder blocks FEATURE_BLOCKS. They store the block outputs (with their graph) only while
    active, so the same network denoises normally elsewhere; the whole forward runs, so the network's guess comes out too."""

    def __init__(self, net):
        self.active, self.out = False, {}
        for name in FEATURE_BLOCKS:
            net.unet.dec[name].register_forward_hook(self._hook(name))

    def _hook(self, name):
        def hook(module, inputs, output):
            if self.active:
                self.out[name] = output
        return hook


def experts_with_features(nets, taps, x, sigma, count):
    """(D_red, D_blue, D_empty, [red features, blue features, empty features]), the experts called as paper1_interaction.expert_guesses
    calls them, each feature list in FEATURE_BLOCKS order, as float32."""
    lab_r, lab_b = pi.count_labels(count)
    labels = (lab_r, lab_r if lab_b is None else lab_b, None)
    ds, fs = [], []
    for net, tap, lab in zip(nets, taps, labels):
        tap.out, tap.active = {}, True
        try:
            ds.append(net(x, sigma, lab))
        finally:
            tap.active = False
        fs.append([tap.out[b].float() for b in FEATURE_BLOCKS])
        tap.out = {}
    return ds[0], ds[1], ds[2], fs


# ---------------------------------------------------------------------------------------------------------------------------------------
# The head


class FusedNet(nn.Module):
    """F: Method A's InteractionNet layout with the experts' inner decoder features joined into its decoder (see the docstring)."""

    def __init__(self, width=WIDTH, proj=PROJ, groups=pi.GROUPS):
        super().__init__()
        w = self.width = width
        self.proj = proj
        self.cond = nn.Sequential(nn.Linear(pi.FOURIER + 3, pi.EMB), nn.SiLU(), nn.Linear(pi.EMB, pi.EMB), nn.SiLU())
        self.conv_in = nn.Conv2d(12, w, 3, padding=1)
        self.enc = nn.ModuleList([pi.Block(w, w, groups=groups), pi.Block(w, w, groups=groups)])
        self.mid = nn.ModuleList([pi.Block(w, 2 * w, groups=groups), pi.Block(2 * w, 2 * w, groups=groups)])
        self.p8, self.p16, self.p32, self.p64 = (nn.Conv2d(3 * c, proj, 1) for c in FEATURE_CHANNELS)
        self.dec = nn.ModuleList([pi.Block(2 * w + 3 * proj + w + proj, w, groups=groups), pi.Block(w, w, groups=groups)])
        self.conv_out = nn.Conv2d(w, 3, 3, padding=1)
        nn.init.zeros_(self.conv_out.weight)
        nn.init.zeros_(self.conv_out.bias)
        self.logvar_linear = nn.Linear(pi.FOURIER, 1)
        nn.init.zeros_(self.logvar_linear.weight)
        nn.init.zeros_(self.logvar_linear.bias)

    def forward(self, xin, sigma, count, d_r, d_b, d_e, ef):
        f8, f16, f32, f64 = (torch.cat([f[i] for f in ef], 1) for i in range(4))
        e = self.cond(torch.cat([pi.fourier(sigma.float()), pi.count_onehot(count)], 1))
        h = self.conv_in(torch.cat([xin, d_r.float(), d_b.float(), d_e.float()], 1))
        for blk in self.enc:
            h = blk(h, e)
        skip = h
        h = F.avg_pool2d(h, 2)
        for blk in self.mid:
            h = blk(h, e)
        up = lambda t, n: F.interpolate(t, scale_factor=n, mode="nearest")  # noqa: E731
        h = torch.cat([h, self.p32(f32), up(self.p16(f16), 2), up(self.p8(f8), 4)], 1)
        h = torch.cat([up(h, 2), skip, self.p64(f64)], 1)
        for blk in self.dec:
            h = blk(h, e)
        return self.conv_out(h)

    def logvar(self, sigma):
        return self.logvar_linear(pi.fourier(sigma.float())).view(-1, 1, 1, 1)


class GuidanceHead(nn.Module):
    """phi(x, sigma, k) = (sigma_data / sigma) <c_in x, F(c_in x, D_red, D_blue, D_empty, features; sigma, k)>."""

    def __init__(self, width=WIDTH, proj=PROJ):
        super().__init__()
        self.net = FusedNet(width, proj)

    def forward(self, x, sigma, count, d_r, d_b, d_e, ef):
        s4 = sigma.float().view(-1, 1, 1, 1)
        xin = pi.c_in(s4) * x.float()
        fx = self.net(xin, sigma, count, d_r, d_b, d_e, ef)
        return pi.SIGMA_DATA / sigma.float() * (xin * fx).flatten(1).sum(1)

    def logvar(self, sigma):
        return self.net.logvar(sigma)


def guided(nets, taps, head, x, sigma, count, variant, create_graph=False):
    """(plain sum D_red + D_blue - D_empty, push sigma^2 grad_x phi, phi). faithful: the experts run on x requiring a gradient, so
    grad_x phi includes their guesses' and features' dependence on x; cheaper: the experts run without gradients. create_graph keeps
    the push differentiable in the head's weights (training)."""
    with torch.enable_grad():
        xx = x.detach().float().requires_grad_(True)
        if variant == "faithful":
            d_r, d_b, d_e, ef = experts_with_features(nets, taps, xx, sigma, count)
        else:
            with torch.no_grad():
                d_r, d_b, d_e, ef = experts_with_features(nets, taps, xx, sigma, count)
        phi = head(xx, sigma, count, d_r, d_b, d_e, ef)
        g, = torch.autograd.grad(phi.sum(), xx, create_graph=create_graph)
    plain = pi.combined(d_r.detach(), d_b.detach(), d_e.detach())
    return plain, sigma.float().view(-1, 1, 1, 1) ** 2 * g, phi


def chunk_loss(nets, taps, head, variant, x0, count, sigma, noise):
    """EDM2's loss on D_new for one chunk, as paper1_interaction.training_loss forms it."""
    s4 = sigma.view(-1, 1, 1, 1)
    xt = x0 + s4 * noise
    plain, push, _ = guided(nets, taps, head, xt, sigma, count, variant, create_graph=True)
    logvar = head.logvar(sigma)
    return ((pi.loss_weight(s4) / logvar.exp()) * (plain + push - x0) ** 2 + logvar).mean()


def validation_loss(nets, taps, head, variant, val, batch=32):
    """paper1_interaction.validation_loss on D_new = plain + push (the push needs a gradient, so it runs in chunks of `batch`, halved
    on an out-of-memory error; the sum over pictures does not depend on the chunk size)."""
    x0, counts, sigma, noise = val
    total, n, i = 0.0, 0, 0
    while i < len(x0):
        xb, cb, sb = x0[i:i + batch].to(DEV), counts[i:i + batch].to(DEV), sigma[i:i + batch].to(DEV)
        xt = xb + sb.view(-1, 1, 1, 1) * noise[i:i + batch].to(DEV)
        try:
            plain, push, _ = guided(nets, taps, head, xt, sb, cb, variant)
        except torch.cuda.OutOfMemoryError:
            if batch <= 1:
                raise
            plain = push = None
            torch.cuda.empty_cache()
            batch //= 2
            continue
        total += float((pi.loss_weight(sb.view(-1, 1, 1, 1)) * (plain + push.detach() - xb) ** 2).sum())
        n += xb.numel()
        i += len(xb)
    return total / max(1, n)


# ---------------------------------------------------------------------------------------------------------------------------------------
# Data, loading, checkpoints


def load_data(positives=POSITIVES, comparator=COMPARATOR):
    pics, counts, names = pdisc.load_folder(positives)
    train_idx, val_idx = pi.split_scenes(pics, names)
    recorded = json.loads((Path(comparator) / "train.json").read_text())["settings"]
    if [names[i] for i in val_idx] != recorded["validation_names"] or len(train_idx) != recorded["train_scenes"]:
        raise SystemExit("the split differs from the comparator's recorded split")
    val = pi.validation_set(pics[val_idx], counts[val_idx])
    return pics[train_idx], counts[train_idx], val, {"train_scenes": len(train_idx), "validation_scenes": len(val_idx)}


def load_experts(args):
    nets, encoder = ps.load_three(args)
    return nets, [Taps(n) for n in nets], encoder


def save_head(path, head, variant, settings, update, val):
    tmp = Path(str(path) + ".tmp")
    torch.save({"head": {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}, "variant": variant,
                "width": head.net.width, "proj": head.net.proj, "feature_blocks": list(FEATURE_BLOCKS), "update": update,
                "validation_loss": val, "settings": settings}, tmp)
    os.replace(tmp, path)


def load_head(path):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if list(ckpt["feature_blocks"]) != list(FEATURE_BLOCKS):
        raise SystemExit(f"{path} reads {ckpt['feature_blocks']}, this code {FEATURE_BLOCKS}")
    head = GuidanceHead(ckpt["width"], ckpt["proj"])
    head.load_state_dict(ckpt["head"])
    return head.to(DEV).eval().requires_grad_(False), {k: v for k, v in ckpt.items() if k != "head"}


def new_head(seed):
    torch.manual_seed(seed)
    return GuidanceHead().to(DEV).train()


def draw_update(gen, n_train, batch):
    """One update's draws in paper1_interaction.cmd_train's order."""
    idx = torch.randint(n_train, (batch,), generator=gen)
    sigma = pi.draw_sigma(batch, gen)
    noise = torch.randn((batch, 3, 64, 64), generator=gen)
    return idx, sigma, noise


def one_update(nets, taps, head, opt, variant, x0, count, sigma, noise, state, auto=True):
    """Zero the gradients, accumulate the loss over state["micro"] chunks (doubling on out-of-memory under auto), step. Returns the
    update's loss."""
    batch = len(x0)
    while True:
        micro = state["micro"] or 1
        oom = False
        try:
            opt.zero_grad(set_to_none=True)
            total = 0.0
            for chunk in torch.arange(batch, device=DEV).chunk(micro):
                loss = chunk_loss(nets, taps, head, variant, x0[chunk], count[chunk], sigma[chunk], noise[chunk])
                (loss * len(chunk) / batch).backward()
                total += float(loss.detach()) * len(chunk) / batch
                loss = None
        except torch.cuda.OutOfMemoryError:
            if not auto or micro >= 64:
                raise
            oom = True
        if not oom:
            break
        loss = None
        opt.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        state["micro"] = micro * 2
        print(json.dumps({"out_of_memory": True, "micro_batches": state["micro"]}), flush=True)
    if state["micro"] is None:
        state["micro"] = 1
    opt.step()
    return total


# ---------------------------------------------------------------------------------------------------------------------------------------
# train


def cmd_train(args):
    folder = ps.run_dir(args)
    if args.resume and (folder / "train.json").exists():
        print(json.dumps({"finished": str(folder / "train.json"), "note": "already trained; nothing run"}), flush=True)
        return
    tr_x, tr_c, val, data_record = load_data(pdisc.resolve(args.root, args.positives))
    nets, taps, _ = load_experts(args)
    head = new_head(args.seed)
    opt = torch.optim.Adam(head.parameters(), lr=args.lr, betas=pi.BETAS)
    settings = {"code": "P1-cf", "variant": args.variant, "positives": str(args.positives), **data_record,
                "split_checked_against": str(COMPARATOR / "train.json"), "updates_asked": args.updates, "batch": args.batch,
                "lr": args.lr, "betas": list(pi.BETAS), "seed": args.seed, "width": head.net.width, "proj": head.net.proj,
                "feature_blocks": list(FEATURE_BLOCKS), "c_sigma": "sigma^2",
                "phi": "(sigma_data / sigma) <c_in x, F(c_in x, D_red, D_blue, D_empty, features; sigma, k)>",
                "push": "sigma^2 grad_x phi" + (" through the experts' guesses and features (create_graph in training)"
                                                if args.variant == "faithful" else
                                                " through the head's own reading of x only (experts detached)"),
                "head_weights": sum(p.numel() for n, p in head.named_parameters() if not n.startswith("net.logvar_linear")),
                "P_mean": pi.P_MEAN, "P_std": pi.P_STD, "sigma_data": pi.SIGMA_DATA, "val_every": args.val_every,
                "val_draws": pi.VAL_DRAWS, "val_seed": pi.VAL_SEED, "patience": args.patience,
                "patience_rule": "stop at a validation reading this many updates or more after the lowest validation loss so far",
                "weight_averaging": "none (the best correction's run, paper1-methodA-joint4-w192-u48k-centre, has none)",
                "kept": "head.pt: lowest validation loss; head-final.pt: the last update", "centre_head": "none",
                "red_net": args.red_net, "blue_net": args.blue_net, "empty_net": args.empty_net}
    gen = torch.Generator().manual_seed(args.seed)
    state = {"update": 0, "seconds": 0.0, "losses": [], "val_curve": [], "best": {"update": None, "validation_loss": math.inf},
             "micro": None if args.micro_batches == "auto" else int(args.micro_batches), "wandb_id": None, "val_seconds": 0.0,
             "stopped_early_at": None}
    resume_path = folder / "resume.pt"
    resumed = False
    if args.resume and resume_path.exists():
        saved = torch.load(resume_path, map_location="cpu", weights_only=False)
        if saved["variant"] != args.variant or saved["updates"] != args.updates:
            raise SystemExit(f"resume.pt is for {saved['variant']} with {saved['updates']} updates, not {args.variant} with {args.updates}")
        head.load_state_dict(saved["head"])
        opt.load_state_dict(saved["opt"])
        gen.set_state(saved["gen"])
        state = saved["state"]
        resumed = True
        log = folder / "updates.jsonl"
        if log.exists():
            keep = [ln for ln in log.read_text().splitlines() if ln and json.loads(ln)["update"] <= state["update"]]
            log.write_text("".join(ln + "\n" for ln in keep))
        print(json.dumps({"resumed_at": state["update"]}), flush=True)
    elif (folder / "updates.jsonl").exists() or (folder / "train.json").exists():
        raise SystemExit(f"{folder} already holds a run; pass --resume to continue it (nothing is overwritten)")
    print(json.dumps(settings), flush=True)

    wb = None
    if args.wandb:
        try:
            import wandb
            labels = pi.wandb_labels(args)
            if state["wandb_id"]:
                labels.update(id=state["wandb_id"], resume="allow")
            wb = wandb.init(entity=pi.WANDB_ENTITY, project=pi.WANDB_PROJECT, job_type="paper1-guidance-head", config=settings, **labels)
            state["wandb_id"] = wb.id
        except Exception as error:
            print(json.dumps({"wandb": f"not logging: {error}"}), flush=True)

    def validate(update):
        begin = time.time()
        head.eval()
        v = validation_loss(nets, taps, head, args.variant, val)
        head.train()
        state["val_seconds"] += time.time() - begin
        state["val_curve"].append({"update": update, "validation_loss": round(v, 6)})
        best = state["best"]
        if v < best["validation_loss"]:
            best.update(update=update, validation_loss=v)
            save_head(folder / "head.pt", head, args.variant, settings, update, v)
        print(json.dumps({"update": update, "validation_loss": round(v, 6), "best_update": best["update"]}), flush=True)
        if wb is not None:
            wb.log({"validation_loss": v}, step=update)

    def save_resume():
        tmp = folder / "resume.pt.tmp"
        torch.save({"variant": args.variant, "updates": args.updates, "head": head.state_dict(), "opt": opt.state_dict(),
                    "gen": gen.get_state(), "state": state}, tmp)
        os.replace(tmp, resume_path)

    if not resumed:
        validate(0)
    begin = time.time()
    seconds_before = state["seconds"]
    first = state["update"] + 1
    upd_log = open(folder / "updates.jsonl", "a")
    projected = False
    for update in range(first, args.updates + 1):
        tick = time.time()
        idx, sigma, noise = draw_update(gen, len(tr_x), args.batch)
        loss = one_update(nets, taps, head, opt, args.variant, tr_x[idx].to(DEV), tr_c[idx].to(DEV), sigma.to(DEV), noise.to(DEV),
                          state, auto=args.micro_batches == "auto")
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        record = {"update": update, "loss": round(loss, 6), "seconds": round(time.time() - tick, 4),
                  "draw": [int(idx.sum()), round(float(sigma.sum()), 4)]}
        upd_log.write(json.dumps(record) + "\n")
        upd_log.flush()
        state["losses"].append(record["loss"])
        state["update"] = update
        state["seconds"] = seconds_before + time.time() - begin
        if wb is not None and update % 10 == 0:
            wb.log({"loss": float(np.mean(state["losses"][-10:]))}, step=update)
        if not projected and update - first + 1 == pdisc.TIMING_UPDATES:
            projected = True
            rate = (time.time() - begin) / pdisc.TIMING_UPDATES
            rec = {"stage": f"P1-cf-{args.variant}", "seconds_per_update": round(rate, 5), "updates": args.updates,
                   "updates_left": args.updates - update, "micro_batches": state["micro"], "device": ps.device_name(),
                   "projected_gpu_hours": round(pdisc.projection(rate, args.updates - update, state["seconds"] / 3600, 0.0), 3)}
            ps.log_json(folder, "projection", rec)
        if update % args.val_every == 0 or update == args.updates:
            validate(update)
        stop_now = (args.patience > 0 and state["val_curve"][-1]["update"] == update and state["best"]["update"] is not None
                    and update - state["best"]["update"] >= args.patience)
        if update % args.resume_every == 0 or update == args.stop_at or stop_now:
            state["seconds"] = seconds_before + time.time() - begin
            save_resume()
        if update == args.stop_at and not stop_now:
            print(json.dumps({"stopped_at": update, "resume": str(resume_path)}), flush=True)
            upd_log.close()
            if wb is not None:
                wb.finish()
            return
        if stop_now:
            state["stopped_early_at"] = update
            print(json.dumps({"stopped_early_at": update, "best_update": state["best"]["update"], "patience": args.patience}),
                  flush=True)
            break
    upd_log.close()
    state["seconds"] = seconds_before + time.time() - begin
    last = state["update"]
    save_head(folder / "head-final.pt", head, args.variant, settings, last, state["val_curve"][-1]["validation_loss"])
    every = pi.LOSS_CURVE_EVERY
    result = {"code": "P1-cf", "variant": args.variant, "updates": last, "updates_asked": args.updates,
              "stopped_early_at": state["stopped_early_at"], "seconds": round(state["seconds"], 1),
              "validation_seconds": round(state["val_seconds"], 1), "micro_batches": state["micro"],
              "seconds_per_update": round(state["seconds"] / max(1, last), 4),
              "loss_curve_every": every,
              "loss_curve": [round(float(np.mean(state["losses"][i:i + every])), 6) for i in range(0, len(state["losses"]), every)],
              "validation_curve": state["val_curve"], "validation_loss_plain_sum": state["val_curve"][0]["validation_loss"],
              "best_update": state["best"]["update"], "best_validation_loss": round(state["best"]["validation_loss"], 6),
              "final_validation_loss": state["val_curve"][-1]["validation_loss"],
              "checkpoint": str(folder / "head.pt"), "final_checkpoint": str(folder / "head-final.pt"),
              "settings": settings, "device": ps.device_name(), "wandb_run": wb.url if wb is not None else None}
    (folder / "train.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({k: result[k] for k in ("updates", "stopped_early_at", "seconds", "micro_batches", "best_update",
                                             "best_validation_loss", "validation_loss_plain_sum")}), flush=True)
    if wb is not None:
        wb.finish()


# ---------------------------------------------------------------------------------------------------------------------------------------
# checks, time, compare


def weights_hash(module):
    h = hashlib.sha256()
    for name, p in sorted(module.state_dict().items()):
        h.update(name.encode())
        h.update(p.detach().float().cpu().numpy().tobytes())
    return h.hexdigest()


def cmd_checks(args):
    folder = ps.run_dir(args)
    tr_x, tr_c, val, _ = load_data(pdisc.resolve(args.root, args.positives))
    nets, taps, _ = load_experts(args)
    out, ok = {"variant": args.variant, "device": ps.device_name()}, True
    gen = torch.Generator().manual_seed(args.seed)
    head = new_head(args.seed)
    # (1) the push at initialisation, and D_new against paper1_interaction's plain sum on the same states
    idx, sigma, noise = draw_update(gen, len(tr_x), args.batch)
    x0, count, sigma, noise = tr_x[idx].to(DEV), tr_c[idx].to(DEV), sigma.to(DEV), noise.to(DEV)
    xt = x0 + sigma.view(-1, 1, 1, 1) * noise
    max_push, max_phi, max_diff = 0.0, 0.0, 0.0
    for c in torch.arange(len(xt), device=DEV).chunk(max(1, len(xt) // 16)):
        plain, push, phi = guided(nets, taps, head, xt[c], sigma[c], count[c], args.variant)
        with torch.no_grad():
            ref = pi.combined(*pi.expert_guesses(nets, xt[c], sigma[c], *pi.count_labels(count[c])))
        max_push = max(max_push, float(push.abs().max()))
        max_phi = max(max_phi, float(phi.abs().max()))
        max_diff = max(max_diff, float((plain + push - ref).abs().max()))
    c1 = max_push <= TOL_INIT and max_phi <= TOL_INIT and max_diff <= TOL_PLAIN
    out["check1_init_push_zero"] = {"max_abs_push": max_push, "max_abs_phi": max_phi,
                                    "max_abs_D_new_minus_plain_sum_paper1_interaction": max_diff, "tolerance_push_phi": TOL_INIT,
                                    "tolerance_D_new": TOL_PLAIN, "pass": c1}
    ok &= c1
    # (2) one update moves only head weights
    expert_before = [weights_hash(n) for n in nets]
    before = {k: v.detach().clone() for k, v in head.state_dict().items()}
    opt = torch.optim.Adam(head.parameters(), lr=args.lr, betas=pi.BETAS)
    state = {"micro": None}
    loss = one_update(nets, taps, head, opt, args.variant, x0, count, sigma, noise, state)
    expert_after = [weights_hash(n) for n in nets]
    moved = {k: float((v - before[k]).abs().max()) for k, v in head.state_dict().items()}
    moved_names = sorted(k for k, d in moved.items() if d > 0)
    experts_trainable = sum(p.requires_grad for n in nets for p in n.parameters())
    c2 = expert_before == expert_after and experts_trainable == 0 and len(moved_names) > 0
    out["check2_one_update"] = {"loss": loss, "micro_batches": state["micro"], "expert_weights_unchanged": expert_before == expert_after,
                                "expert_trainable_tensors": experts_trainable, "head_tensors_moved": moved_names,
                                "head_tensors_moved_count": len(moved_names), "head_tensors": len(moved),
                                "largest_change_per_moved_tensor": {k: moved[k] for k in moved_names},
                                "note": "at initialisation F's last convolution is zero, so only it and the uncertainty layer receive a "
                                        "gradient in the first update (as Method A's delta)", "pass": c2}
    ok &= c2
    # (3) validation at update 0 equals the plain sum's recorded loss
    v0 = validation_loss(nets, taps, new_head(args.seed).eval(), args.variant, val)
    rel = abs(v0 - PLAIN_SUM_VALIDATION) / PLAIN_SUM_VALIDATION
    c3 = rel <= TOL_VALIDATION
    out["check3_validation_at_start"] = {"validation_loss": v0, "recorded_plain_sum": PLAIN_SUM_VALIDATION, "relative_difference": rel,
                                         "tolerance": TOL_VALIDATION, "pass": c3}
    ok &= c3
    out["pass"] = bool(ok)
    (folder / "checks.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1), flush=True)
    if not ok:
        raise SystemExit(1)


def cmd_time(args):
    """Seconds per update for each variant: args.warmup updates, then args.measure timed updates, micro-batches as needed."""
    folder = ps.run_dir(args)
    tr_x, tr_c, _, _ = load_data(pdisc.resolve(args.root, args.positives))
    nets, taps, _ = load_experts(args)
    out = {"device": ps.device_name(), "batch": args.batch, "warmup": args.warmup, "measured_updates": args.measure, "variants": {}}
    for variant in args.variants.split(","):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        head = new_head(args.seed)
        opt = torch.optim.Adam(head.parameters(), lr=args.lr, betas=pi.BETAS)
        gen = torch.Generator().manual_seed(args.seed)
        state = {"micro": None}
        times = []
        for u in range(args.warmup + args.measure):
            idx, sigma, noise = draw_update(gen, len(tr_x), args.batch)
            torch.cuda.synchronize()
            tick = time.time()
            one_update(nets, taps, head, opt, variant, tr_x[idx].to(DEV), tr_c[idx].to(DEV), sigma.to(DEV), noise.to(DEV), state)
            torch.cuda.synchronize()
            if u >= args.warmup:
                times.append(time.time() - tick)
        rate = float(np.mean(times))
        tv = time.time()
        validation_loss(nets, taps, head.eval(), variant, (lambda v: (v[0][:256], v[1][:256], v[2][:256], v[3][:256]))(
            pi.validation_set(tr_x[:64], tr_c[:64])))
        torch.cuda.synchronize()
        val_256 = time.time() - tv
        val_reading = val_256 * (728 * pi.VAL_DRAWS) / 256
        per_250 = rate * 250 + val_reading
        out["variants"][variant] = {"seconds_per_update": round(rate, 4), "micro_batches": state["micro"],
                                    "peak_memory_gib": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2),
                                    "seconds_per_validation_reading": round(val_reading, 1),
                                    "projected_gpu_hours_48000": round(per_250 * UPDATES / 250 / 3600, 2),
                                    "projected_gpu_hours_29750": round(per_250 * 29750 / 250 / 3600, 2)}
        print(json.dumps({variant: out["variants"][variant]}), flush=True)
        del head, opt
    (folder / "timing.json").write_text(json.dumps(out, indent=1) + "\n")


def cmd_compare(args):
    a, b = (pdisc.resolve(args.root, p) for p in (args.a, args.b))
    la = [json.loads(x) for x in (a / "updates.jsonl").read_text().splitlines() if x]
    lb = [json.loads(x) for x in (b / "updates.jsonl").read_text().splitlines() if x]
    same_draws = [r["draw"] for r in la] == [r["draw"] for r in lb]
    loss_diff = max(abs(r["loss"] - s["loss"]) for r, s in zip(la, lb))
    ha, _ = load_head(a / "head-final.pt")
    hb, _ = load_head(b / "head-final.pt")
    wdiff = max(float((p - q).abs().max()) for p, q in zip(ha.state_dict().values(), hb.state_dict().values()))
    ta, tb = (json.loads((f / "train.json").read_text()) for f in (a, b))
    ok = same_draws and len(la) == len(lb) and wdiff <= TOL_RESUME
    out = {"straight": str(a), "resumed": str(b), "updates": [ta["updates"], tb["updates"]], "same_draws": same_draws,
           "largest_loss_difference": loss_diff, "largest_weight_difference": wdiff, "tolerance": TOL_RESUME,
           "validation_curves_equal_to_6_places": ta["validation_curve"] == tb["validation_curve"], "pass": ok}
    folder = ps.run_dir(args)
    (folder / "compare.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1), flush=True)
    if not ok:
        raise SystemExit(1)


# ---------------------------------------------------------------------------------------------------------------------------------------
# sample, with the interpretability read


def band_read(d_new, corr, empty):
    """Per picture: (share of the correction's size inside the contact band, the band's share of the picture). d_new and corr
    (n, 3, 64, 64) on the -1 to 1 scale; the band as in the docstring. The share is None for a picture with an empty band."""
    img = ((d_new.float() * 127.5 + 128) / 255).clamp(0, 1).permute(0, 2, 3, 1).cpu()
    red, blue = ps.colour_masks(img, empty)
    k = 2 * BAND_PIXELS + 1
    near = lambda m: F.max_pool2d(m.float()[:, None], k, 1, BAND_PIXELS)[:, 0] > 0  # noqa: E731
    band = (red & near(blue)) | (blue & near(red))
    size = corr.float().pow(2).sum(1).sqrt().cpu()
    inside = (size * band).flatten(1).sum(1) / size.flatten(1).sum(1).clamp_min(1e-30)
    share = band.float().flatten(1).mean(1)
    return [(float(i) if s > 0 else None, float(s), float(sz)) for i, s, sz in zip(inside, share, size.flatten(1).sum(1))]


def cmd_sample(args):
    if bool(args.head) == bool(args.checkpoint):
        raise SystemExit("give exactly one of --head (the G1 head) or --checkpoint (a Method A interaction.pt)")
    folder = ps.run_dir(args)
    nets, taps, encoder = load_experts(args)
    empty = ps.load_mean_empty(args.mean_empty)
    t = ps.sigmas()
    if args.head:
        head, record = load_head(pdisc.resolve(args.root, args.head))
        variant = record["variant"]
        what = {"method": "G1 guidance head", "head": args.head, "variant": variant, "update": record["update"]}
    else:
        model, record = pi.load_interaction(pdisc.resolve(args.root, args.checkpoint))
        what = {"method": "Method A, one application per step", "checkpoint": args.checkpoint, "update": record.get("update"),
                "width": record.get("width")}
    rows, pictures, begin = [], 0, time.time()
    for k in ps.parse_counts(args.counts):
        for batch in ps.batches(ps.seeds_for(args, k), args.batch):
            n = len(batch)
            x, _ = ps.starting_noise(batch)
            count = torch.full((n,), k, device=DEV)
            reads = {}
            if args.head:
                def denoise(x, s, step, second=False):
                    sv = s.expand(len(x))
                    plain, push, _ = guided(nets, taps, head, x, sv, count, variant)
                    d = plain + push.detach()
                    if not second and int(step) in BAND_STEPS:
                        reads[int(step)] = band_read(d, push.detach(), empty)
                    return d
            else:
                inner = pi.interaction_denoiser(nets, model, k, n)
                labels = ps.one_hot(k, n)

                @torch.no_grad()
                def denoise(x, s, step, second=False):
                    d = inner(x, s, step, second)
                    if not second and int(step) in BAND_STEPS:
                        sv = s.expand(len(x))
                        plain = pi.combined(*pi.expert_guesses(nets, x, sv, labels))
                        reads[int(step)] = band_read(d, d - plain, empty)
                    return d
            with torch.no_grad():
                x = ps.heun(denoise, x, t)
            ps.save(ps.to_uint8(encoder, x), folder / f"count-{k}", batch)
            for j, seed in enumerate(batch):
                rows.append({"count": k, "seed": seed, **{f"step{st}": {"inside_share": reads[st][j][0], "band_share": reads[st][j][1],
                                                                       "correction_size_sum": reads[st][j][2]} for st in BAND_STEPS}})
            pictures += n
            print(json.dumps({"count": k, "done": pictures, "seconds": round(time.time() - begin, 1)}), flush=True)
    seconds = time.time() - begin
    summary = {}
    for st in BAND_STEPS:
        r = [row[f"step{st}"] for row in rows]
        have = [x for x in r if x["inside_share"] is not None]
        ratios = [x["inside_share"] / x["band_share"] for x in have]
        pooled_inside = sum(x["inside_share"] * x["correction_size_sum"] for x in have) / max(1e-30, sum(x["correction_size_sum"] for x in have))
        summary[f"step{st}"] = {"sigma": round(float(t[st]), 4), "pictures": len(r), "pictures_with_a_band": len(have),
                                "median_inside_share": round(float(np.median([x["inside_share"] for x in have])), 4) if have else None,
                                "median_band_share": round(float(np.median([x["band_share"] for x in have])), 4) if have else None,
                                "median_ratio": round(float(np.median(ratios)), 3) if have else None,
                                "mean_ratio": round(float(np.mean(ratios)), 3) if have else None,
                                "pooled_inside_share": round(pooled_inside, 4) if have else None,
                                "pooled_band_share": round(float(np.mean([x["band_share"] for x in have])), 4) if have else None}
    band_rule = (f"red and blue by paper1_sample.colour_masks on D_new decoded to 0 to 1; band = red pixels with a blue pixel within "
                 f"{BAND_PIXELS} pixels plus blue pixels with a red pixel within {BAND_PIXELS} pixels; size = per-pixel length of the "
                 "3-channel correction (the push for the head, D_new minus the plain sum for Method A); ratio = inside share / band share")
    (folder / "band.json").write_text(json.dumps({**what, "rule": band_rule, "steps": list(BAND_STEPS), "summary": summary,
                                                  "per_picture": rows}, indent=1) + "\n")
    out = {**what, "pictures": pictures, "seconds": round(seconds, 1), "seconds_per_picture": round(seconds / max(1, pictures), 4),
           "evaluations_per_picture": 2 * ps.STEPS - 1, "applications_per_evaluation": 1, "repair": "none", "pick": "none",
           "seed_choice": {"split": args.split, "set": args.set, "side": args.side, "limit": args.limit, "seeds": args.seeds},
           "band_rule": band_rule, "band_summary": summary, "device": ps.device_name()}
    (folder / "summary.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "band_rule"}, indent=1), flush=True)


# ---------------------------------------------------------------------------------------------------------------------------------------


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, batch=64):
        p.add_argument("--run", required=True)
        p.add_argument("--root", default=str(ROOT))
        p.add_argument("--red-net", default=str(ps.RED_NET))
        p.add_argument("--blue-net", default=str(ps.BLUE_NET))
        p.add_argument("--empty-net", default=str(ps.EMPTY_NET))
        p.add_argument("--edm2", default=str(ps.EDM2_DIR))
        p.add_argument("--batch", type=int, default=batch)
        return p

    def training(p):
        p.add_argument("--variant", choices=VARIANTS, required=True)
        p.add_argument("--positives", default=str(POSITIVES))
        p.add_argument("--lr", type=float, default=pi.LR)
        p.add_argument("--seed", type=int, default=0)
        return p

    p = training(common(sub.add_parser("train")))
    p.add_argument("--updates", type=int, default=UPDATES)
    p.add_argument("--val-every", type=int, default=pi.VAL_EVERY)
    p.add_argument("--patience", type=int, default=PATIENCE)
    p.add_argument("--micro-batches", default="auto")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--resume-every", type=int, default=RESUME_EVERY)
    p.add_argument("--stop-at", type=int, default=None)
    p.add_argument("--no-wandb", dest="wandb", action="store_false")
    p.add_argument("--wandb-title", default=None)
    p.add_argument("--wandb-notes", default=None)
    p.add_argument("--wandb-tags", default=None)
    p.add_argument("--wandb-group", default=None)
    training(common(sub.add_parser("checks")))
    p = common(sub.add_parser("time"))
    p.add_argument("--variants", default="faithful,cheaper")
    p.add_argument("--positives", default=str(POSITIVES))
    p.add_argument("--lr", type=float, default=pi.LR)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--measure", type=int, default=10)
    p = sub.add_parser("compare")
    p.add_argument("--run", required=True)
    p.add_argument("--root", default=str(ROOT))
    p.add_argument("--a", required=True)
    p.add_argument("--b", required=True)
    p = common(sub.add_parser("sample"), batch=32)
    p.add_argument("--head", default=None)
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--mean-empty", default=str(ps.PAPER1_ROOT / "paper1-first-lone-red" / "mean-empty.pt"))
    p.add_argument("--counts", default="1,2,3")
    p.add_argument("--seeds")
    p.add_argument("--split")
    p.add_argument("--set", choices=ps.SEED_SETS)
    p.add_argument("--side", choices=["touching", "apart"], default="touching")
    p.add_argument("--limit", type=int)
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    {"train": cmd_train, "checks": cmd_checks, "time": cmd_time, "compare": cmd_compare, "sample": cmd_sample}[args.cmd](args)


if __name__ == "__main__":
    main()
