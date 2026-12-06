#!/usr/bin/env python3
"""Paper 1, EXP-G-06: the joint model given the same layout input (registered by the supervisor on the owner's yes,
artifacts/notes/progress/setup/supervisor.md, entry 'EXP-G-06 registered (owner's yes ...): the joint model given the same layout
input', 2026-12-06 05:11 UTC; bar, identity and prediction there, written before this file). Nothing here changes the registration;
this file is how the joint model is given the layout, fine-tuned, checked and sampled, committed before any training. The blind round's
sheet and reader are paper1_g06_tries.py.

The network. The tuned joint model's network (P1-p, edm2-img64-xs, the 1,003-kimg snapshot at EMA 0.100, EXP-F-05's chosen setting)
with D11's layout input added exactly as D11 added it to the correction (paper1_d11_layout.LayoutNet): a two-channel input holding a
scene's red and blue centre maps (paper1-pack-joint4-touching/centre-maps.pt), through a new 3 x 3 convolution (torch.nn.Conv2d(2,
width, 3, padding=1), weight and bias at zero) whose output is added to the network's first convolution's output (EDM2's
unet.enc['64x64_conv'], width 128, whose output is also the first skip). The layout is held on the network (net.layout) and not
passed through forward, as D11's, so every EDM2 caller keeps working; net.layout None is the joint model without a layout. A call
whose length differs from the layout's is refused. The convolution runs in float32 and its output is cast to the first convolution's
output type (float16 under EDM2's mixed precision), so with the convolution at zero the network returns the start's output exactly.

The fine-tune (train). The registration: the joint model's own loss on the same 6,546 training scenes, 3 in 10 layouts left out per
batch, layouts from the 6,546 training scenes only (each scene's own centre maps), budget matched to D11's fine-tune. Fixed here:
  - scenes, split and maps: paper1_rollout_train.load_data, D11's loader (the 6,546 training scenes, the 728 held out, each training
    scene's centre maps); the joint model's pack (paper1-joint-rival/pack.json) holds out the same 728 names in the same order
    (checked; a difference stops the run).
  - draws: D11's, replayed: paper1_rollout_train.draw_update(gen, rgen, 6546, 64, 'control') with gen seeded 0 and rgen seeded 5,000,
    once per update in order, so update u draws the same 64 scenes, noise levels and noise as D11's update u (the first updates' draw
    sums are compared with D11's updates.jsonl and reported). The noise levels are EDM2's for edm2-img64-xs (P_mean -0.8, P_std 1.6),
    the joint model's own.
  - the layout left out: paper1_d11_layout.keep_mask on the update's own noise (first noise value below -0.5244, 3 in 10), D11's rule,
    so the same scenes are trained without a layout as in D11.
  - the loss: EDM2Loss (training/training_loop.py), the joint model's own: (lambda(sigma) / exp(u(sigma))) (D - x0)^2 + u(sigma),
    summed over pixels and scenes and divided by the batch, with the network's learned uncertainty u, the label (k, k) as the six
    numbers paper1_joint_model.labels6 gives, no horizontal flips (the joint model trained with none).
  - the optimiser: EDM2's, Adam with betas (0.9, 0.99), fresh (the snapshot carries none), gradients' non-finite values set to 0 as
    EDM2 does, learning rate 0.012 held constant: the rate the joint model's run was training at when the 1,003-kimg snapshot was
    taken (edm2-img64-xs reference rate 0.012, ramp finished at about 37,000 images, decay from 35,000 batches), and the rate EDM2's
    schedule gives over all 13,000 updates of 64 counted from the snapshot (1.84 million images, under the decay's start).
  - the budget: 13,000 updates at batch 64, D11's (832,000 images), the registration's first form; no GPU-hour conversion.
  - memory: two micro-batches of 32 (D11's), gradients summed, so the effective batch stays 64, to fit a 12 GB RTX 3060.
  - the weights sampled: EDM2's power-function EMA at relative standard deviation 0.100 (the joint model's own), counted in images
    from the start of the fine-tune and equal to the start at update 0. Training holds float32 master weights (the start's float16
    weights upcast exactly); an EMA snapshot is saved every 1,000 updates and at update 0 in EDM2's stored form (the joint model's
    tensors in float16, as every EDM2 snapshot; the layout input in float32) and sampled in that form.
  - the snapshot kept (the joint model's own keep rule, P1-p: the snapshot with the lowest held-out loss, measured as P1-p's
    validation.json was, paper1_joint_model.joint_validation_loss on the 728 held-out scenes with 4 fixed draws each): the EMA snapshot
    with the lowest held-out loss with each held-out scene's own layout given, update 0 included; ties go to the later snapshot. The
    held-out loss with no layout is recorded beside it. Fixed before any training.
  - resumable parts: resume.pt (weights, EMA, optimiser, the two generators, the record) every 1,000 updates and at the end of a part;
    a part stops at the first saved update past --part-hours.
The registration's identity: at update 0, with any layout, the network equals the start exactly. train checks it before its first
update (the update-0 EMA in the form it is sampled in, against the start as paper1_sample.load_net loads it, at five noise levels and
the three counts, with no layout, each scene's own layout and random layouts: maximum absolute difference 0) and stops on a failure;
the float32 training copy's difference is reported beside it (EDM2 divides some learned gains in the parameter's own precision, so a
float32 copy of float16 weights can differ in the last bits; the snapshots are not sampled in that form);
check-start repeats it on the saved update-0 snapshot of a zero-update run and also reads its held-out loss at update 0 against P1-p's
recorded 0.024226.

The sampler (sample). EXP-F-05's tuned joint sampler, chosen setting ema0.100-0001003-g2.0-r10, every setting unchanged:
paper1_layout_repair.repaired_heun with the repair at step 10, hold 8, strength 1, the look-ahead of 4 steps, EDM2's autoguidance
D = D_guide + 2 (D_main - D_guide) with the same training run's 250-kimg EMA 0.100 snapshot as the guide, given the same label and no
layout (the guide is the untouched joint model's, as in EXP-F-05). Arms:
  given      the kept fine-tuned EMA snapshot, a layout on every call: paper1_d11_layout.layouts_for(k, seeds), D11's rule unchanged,
             with the seeds the pictures are drawn from (try j of case s is drawn from s + 1,000,000 j, P1-cv's try seeds).
  none       the kept fine-tuned EMA snapshot, no layout.
  untuned    the start (the 1,003-kimg EMA 0.100 snapshot), drawn by investigation/exp_f05_rival_tuning.sample_setting itself.
  identity   the start loaded as stored with the layout input attached at zero (the form the fine-tuned snapshots are sampled
             in), layouts given as in 'given', through this file's sampler: must equal 'untuned' byte for byte (paper1_g06_joint_layout.py screen-read checks all 384).
How the layout reaches the network: each batch's denoiser holds that batch's layouts, row r for the batch's picture r. Every network
call in repaired_heun is on all of the batch's pictures in the batch's order (the step-10 repair edits rows of x and calls again on
the whole batch; the look-ahead calls on the whole batch), so the rows never move; the check is logged per call anyway, as D13's
(layout-calls.jsonl, summed in summary.json g06.layout_rows), and any mismatch exits 1 after the summary is written:
  - the batch's first call (step 0) is on the starting noise: each row is matched bit for bit against paper1_sample.starting_noise
    of the batch's seeds; the matched seed must be the row's own.
  - the repair's second call at step 10 (a second first-evaluation call at the repair step) is matched row by row to the batch's x at
    the step's first call by the largest share of bit-equal values; the matched row must be the row's own.
  - every call's length must equal the layout's (the network refuses otherwise).

Subcommands (outputs under /datasets/mmolefe/poe_repair_min/paper1/<run>/):
  train         --run paper1-g06-layout [--updates 13000] [--resume] [--part-hours 23]
  check-start   --run paper1-g06-checks/check-start --zero-run paper1-g06-checks/zero
  sample        --arm {given,none,untuned,identity} --run <folder> (--set tuning --limit 128 | --set evaluation | --seeds ...)
                [--kept <train run>] [--counts 1,2,3] [--batch 128]
  same          --run paper1-g06-screen/identity-same --a paper1-g06-screen/identity --b paper1-g06-screen/untuned   (the
                sampler identity on the 384 before any training; exits 1 unless byte-identical)
  screen-read   --run paper1-g06-screen/read --screen paper1-g06-screen   (the 384 screen: the table, the layout-acts read, the
                sampler identity, McNemar, reported)
"""
import argparse
import hashlib
import json
import math
import os
import pickle
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "investigation"))
import paper1_sample as ps  # noqa: E402
import paper1_interaction as pi  # noqa: E402
import paper1_layout_repair as pl  # noqa: E402
import paper1_joint_model as pj  # noqa: E402
import paper1_d11_layout as pdl  # noqa: E402
import exp_f_common as fc  # noqa: E402
import exp_f05_rival_tuning as f05  # noqa: E402

CODE = "EXP-G-06"
ROOT = ps.PAPER1_ROOT
DEV = ps.DEV
NET_NAME = "ema0.100-0001003"
START_NET = f05.NETS[NET_NAME]                         # paper1-joint-rival/edm2/network-snapshot-0001003-0.100.pkl
GUIDE_NET = f05.guide_path(NET_NAME)                   # paper1-joint-rival/edm2/network-snapshot-0000250-0.100.pkl
CHOSEN = "ema0.100-0001003-g2.0-r10"                   # EXP-F-05's chosen setting (paper1-exp-f05-rival-tuning/read/chosen.json)
GUIDE_WEIGHT, REPAIR_STEP, HOLD = 2.0, 10, f05.HOLD    # autoguidance weight 2, repair at step 10, hold 8
F05_SCREEN = ROOT / "paper1-exp-f05-rival-tuning" / "screen" / CHOSEN
JOINT_RUN = ROOT / "paper1-joint-rival"
FIRST_CONV = "64x64_conv"
# the fine-tune (see the docstring), fixed before any training
UPDATES = 13000
BATCH = 64
MICRO = 2
LR = 0.012
BETAS = (0.9, 0.99)
EMA_STD = 0.100
SNAP_EVERY = 1000
DRAW_SEED = 0                                          # D11's (paper1_rollout_train --seed default)
TOL_VALIDATION = 1e-3                                  # update-0 held-out loss against P1-p's recorded value, relative
D11_RUN = ROOT / "paper1-d11-layout"
TRY_OFFSET = 1_000_000


# ---------------------------------------------------------------------------------------------------------------------------------------
# the network


def attach_layout(net):
    """D11's layout input on an EDM2 Precond (see the docstring): net.layout_in at zero, net.layout None. Returns net."""
    first = net.unet.enc[FIRST_CONV]
    width = first.weight.shape[0]
    dev = first.weight.device
    net.layout_in = nn.Conv2d(2, width, 3, padding=1).to(dev, torch.float32)
    nn.init.zeros_(net.layout_in.weight)
    nn.init.zeros_(net.layout_in.bias)
    net.layout = None

    def add_layout(module, inputs, output):
        if net.layout is None:
            return None
        if len(net.layout) != len(output):
            raise RuntimeError(f"layout holds {len(net.layout)} rows for a call on {len(output)} pictures")
        return output + net.layout_in(net.layout.to(output.device, torch.float32)).to(output.dtype)
    first.register_forward_hook(add_layout)
    return net


def load_start(path=START_NET, float32=True):
    """The start's EMA network on the device in eval mode, and its encoder. float32: as the fine-tune trains it (an exact upcast of
    the snapshot's float16 weights, EDM2's master-weight form); otherwise as stored (float16), the form paper1_sample.load_net samples
    and every EDM2 snapshot is saved in."""
    with open(path, "rb") as f:
        data = pickle.load(f)
    net = data["ema"].to(DEV).eval()
    if float32:
        net = net.float()
    data["encoder"].init(DEV)
    return net, data["encoder"]


def stored_form(state):
    """An EMA state as EDM2 saves a snapshot (training_loop: the EMA network .to(torch.float16)): every floating tensor of the joint
    model's network in float16; the layout input's weights stay in float32."""
    return {k: (v.detach().cpu().half() if v.is_floating_point() and not k.startswith("layout_in.") else v.detach().cpu())
            for k, v in state.items()}


def sampling_net(state, start=START_NET):
    """The layout network as it is sampled: the start loaded as stored, the layout input attached, `state` (stored form) loaded."""
    net, encoder = load_start(start, float32=False)
    attach_layout(net)
    net.load_state_dict(state)
    return net.eval().requires_grad_(False), encoder


def load_tuned(path):
    """A G-06 snapshot (ema-<update>.pt) to the layout network as it is sampled, and the checkpoint's record."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    net, encoder = sampling_net(ckpt["ema"], ckpt["start"])
    return net, encoder, ckpt


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


@torch.no_grad()
def identity_rows(start, other, tr_x, tr_c, maps, per_count=16):
    """The registration's identity: `other` (a layout network) against `start` (paper1_sample.load_net's network) at five noise
    levels and three counts, with no layout, each scene's own layout and a random layout. Returns (rows, worst)."""
    gen = torch.Generator().manual_seed(0)
    rows, worst = [], 0.0
    for s in (80.0, 10.52, 2.9, 0.5, 0.05):
        for k in ps.COUNTS:
            sel = (tr_c == k).nonzero().squeeze(1)[:per_count]
            x0 = tr_x[sel].to(DEV)
            xt = x0 + s * torch.randn(x0.shape, generator=gen).to(DEV)
            n = len(sel)
            sig = torch.full((n,), s, device=DEV)
            kk = torch.full((n,), k, device=DEV)
            lab = pj.labels6(kk, kk)
            ref = start(xt, sig, lab).float()
            row = {"sigma": s, "count": k, "pictures": n}
            for name, lay in (("no_layout", None), ("own_layout", maps[sel]), ("random_layout", torch.rand(n, 2, 64, 64, generator=gen))):
                with pdl.conditioned(other, None if lay is None else lay.to(DEV)):
                    got = other(xt, sig, lab).float()
                e = float((got - ref).abs().max())
                row[f"max_abs_{name}"] = e
                worst = max(worst, e)
            rows.append(row)
    return rows, worst


@torch.no_grad()
def validation_loss(net, val, layout=None, batch=128):
    """paper1_joint_model.joint_validation_loss's arithmetic (P1-p's keep rule) with `layout` ((n, 2, 64, 64) aligned with the
    validation set, or None) held on the network."""
    x0, counts, sigma, noise = val
    total, n = 0.0, 0
    for i in range(0, len(x0), batch):
        xb, cb, sb = x0[i:i + batch].to(DEV), counts[i:i + batch].to(DEV), sigma[i:i + batch].to(DEV)
        xt = xb + sb.view(-1, 1, 1, 1) * noise[i:i + batch].to(DEV)
        lay = None if layout is None else layout[i:i + batch].to(DEV)
        if hasattr(net, "layout_in"):
            with pdl.conditioned(net, lay):
                d = net(xt, sb, pj.labels6(cb, cb)).float()
        else:                                                   # the start as paper1_sample.load_net loads it: no layout input
            if lay is not None:
                raise SystemExit("a layout given to a network without the layout input")
            d = net(xt, sb, pj.labels6(cb, cb)).float()
        total += float((pi.loss_weight(sb.view(-1, 1, 1, 1)) * (d - xb) ** 2).sum())
        n += xb.numel()
    return total / max(1, n)


# ---------------------------------------------------------------------------------------------------------------------------------------
# train


def load_training():
    """D11's scenes, maps and split; the held-out scenes' own maps; the check that the joint model's pack holds out the same 728."""
    import paper1_rollout_train as prt
    tr_x, tr_c, maps, val, info = prt.load_data(prt.POSITIVES, prt.START)
    held = json.loads((prt.START / "train.json").read_text())["settings"]["validation_names"]
    pack = json.loads((JOINT_RUN / "pack.json").read_text())
    if pack["validation_names"] != held or pack["train_scenes"] != len(tr_x):
        raise SystemExit("the joint model's pack holds out other scenes than D11's split")
    val_maps, _ = pi.centre_maps(held)
    val_maps = val_maps.repeat(pi.VAL_DRAWS, 1, 1, 1)            # validation_set repeats the scenes VAL_DRAWS times in this order
    if len(val_maps) != len(val[0]):
        raise SystemExit(f"{len(val_maps)} validation layouts for {len(val[0])} validation rows")
    return prt, tr_x, tr_c, maps, val, val_maps, info


def cmd_train(args):
    folder = ps.run_dir(args)
    ps.use_edm2(ps.EDM2_DIR)
    from training.phema import power_function_beta
    prt, tr_x, tr_c, maps, val, val_maps, info = load_training()
    recorded_v0 = json.loads((JOINT_RUN / "validation.json").read_text())["kept_validation_loss"]
    start_plain, _ = ps.load_net(START_NET)
    net, _ = load_start()
    attach_layout(net)
    net.requires_grad_(True)                                    # the snapshot is saved with gradients off; every weight trains
    frozen = [n for n, p in net.named_parameters() if not p.requires_grad]
    if frozen:
        raise SystemExit(f"{len(frozen)} weights would not train, first {frozen[:3]}")
    trainable = sum(p.numel() for p in net.parameters() if p.requires_grad)
    ema, _ = load_start()
    attach_layout(ema)
    ema.requires_grad_(False)
    opt = torch.optim.Adam(net.parameters(), lr=LR, betas=BETAS)
    gen = torch.Generator().manual_seed(DRAW_SEED)
    rgen = torch.Generator().manual_seed(DRAW_SEED + prt.ROLLOUT_SEED_OFFSET)
    state = {"update": 0, "seconds": 0.0, "loss_curve": [], "val_curve": [], "snapshots": [], "draw_sums": [],
             "trainable_weights": trainable}
    resume = folder / "resume.pt"
    resumed = False
    if args.resume and resume.exists():
        saved = torch.load(resume, map_location="cpu", weights_only=False)
        if saved["updates"] != args.updates:
            raise SystemExit(f"resume.pt is for {saved['updates']} updates, not {args.updates}")
        net.load_state_dict(saved["net"])
        ema.load_state_dict(saved["ema"])
        opt.load_state_dict(saved["opt"])
        gen.set_state(saved["gen"])
        rgen.set_state(saved["rgen"])
        state = saved["state"]
        resumed = True
        print(json.dumps({"resumed_at": state["update"]}), flush=True)
    elif (folder / "train.json").exists() or resume.exists():
        raise SystemExit(f"{folder} already holds a run; pass --resume to continue it (nothing is overwritten)")

    def snapshot(update):
        ema.eval()
        v_none = validation_loss(ema, val)
        v_layout = validation_loss(ema, val, val_maps)
        path = folder / f"ema-{update:06d}.pt"
        torch.save({"code": CODE, "update": update, "start": str(START_NET), "ema_std": EMA_STD,
                    "ema": stored_form(ema.state_dict())}, path)
        state["val_curve"].append({"update": update, "validation_loss_layout": round(v_layout, 6),
                                   "validation_loss_no_layout": round(v_none, 6), "snapshot": str(path)})
        print(json.dumps(state["val_curve"][-1]), flush=True)

    def save_resume():
        tmp = folder / "resume.pt.tmp"
        torch.save({"updates": args.updates, "net": net.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                    "gen": gen.get_state(), "rgen": rgen.get_state(), "state": state}, tmp)
        os.replace(tmp, resume)

    if not resumed:
        net.eval()
        probe, _ = sampling_net(stored_form(ema.state_dict()))
        rows_ema, worst_ema = identity_rows(start_plain, probe, tr_x, tr_c, maps)
        del probe
        _, worst_f32 = identity_rows(start_plain, net, tr_x, tr_c, maps)
        state["identity_update_0"] = {"rule": "at update 0 the layout network as it is sampled (the EMA in EDM2's stored form, layout "
                                              "input at zero) equals the start as paper1_sample.load_net loads it, with no layout, each "
                                              "scene's own layout and a random layout, at five noise levels and three counts: maximum "
                                              "absolute difference 0",
                                      "max_abs_sampled_form": worst_ema, "rows_sampled_form": rows_ema,
                                      "max_abs_float32_training_copy_reported_only": worst_f32,
                                      "pass": worst_ema == 0.0}
        print(json.dumps({k: v for k, v in state["identity_update_0"].items() if k != "rows_sampled_form"}), flush=True)
        if not state["identity_update_0"]["pass"]:
            (folder / "identity-failed.json").write_text(json.dumps(state["identity_update_0"], indent=1) + "\n")
            raise SystemExit("IDENTITY FAILED at update 0")
        snapshot(0)
        v0 = state["val_curve"][0]["validation_loss_no_layout"]
        state["validation_at_update_0"] = {"no_layout": v0, "recorded_p1p": recorded_v0,
                                           "relative_difference": abs(v0 - recorded_v0) / recorded_v0, "tolerance": TOL_VALIDATION,
                                           "pass": abs(v0 - recorded_v0) / recorded_v0 < TOL_VALIDATION}
        print(json.dumps(state["validation_at_update_0"]), flush=True)
        save_resume()
    del start_plain
    torch.cuda.empty_cache()
    begin, seconds_before, stopped_early = time.time(), state["seconds"], False
    upd_log = open(folder / "updates.jsonl", "a")
    loss_sum, loss_n = 0.0, 0
    for update in range(state["update"] + 1, args.updates + 1):
        tick = time.time()
        idx, sigma, noise, _, _ = prt.draw_update(gen, rgen, len(tr_x), BATCH, "control")
        x0, count = tr_x[idx].to(DEV), tr_c[idx].to(DEV)
        sigma, noise = sigma.to(DEV), noise.to(DEV)
        layout = maps[idx].to(DEV) * pdl.keep_mask(noise).to(torch.float32)
        labels = pj.labels6(count, count)
        net.train()
        opt.zero_grad(set_to_none=True)
        total = 0.0
        for chunk in torch.arange(BATCH, device=DEV).chunk(MICRO):
            s = sigma[chunk].view(-1, 1, 1, 1)
            with pdl.conditioned(net, layout[chunk]):
                d, logvar = net(x0[chunk] + noise[chunk] * s, s, labels[chunk], return_logvar=True)
            loss = (pi.loss_weight(s) / logvar.exp()) * (d.float() - x0[chunk]) ** 2 + logvar
            loss.sum().mul(1.0 / BATCH).backward()
            total += float(loss.detach().sum()) / BATCH
        for p in net.parameters():
            if p.grad is not None:
                torch.nan_to_num(p.grad, nan=0, posinf=0, neginf=0, out=p.grad)
        for g in opt.param_groups:
            g["lr"] = LR
        opt.step()
        beta = float(power_function_beta(std=EMA_STD, t_next=update * BATCH, t_delta=BATCH))
        with torch.no_grad():
            for p_net, p_ema in zip(net.parameters(), ema.parameters()):
                p_ema.lerp_(p_net.detach(), 1 - beta)
        state["update"] = update
        rec = {"update": update, "loss": round(total, 6), "draw": [int(idx.sum()), round(float(sigma.sum()), 4)],
               "layouts_left_out": int((pdl.keep_mask(noise) == 0).sum()), "seconds": round(time.time() - tick, 4)}
        upd_log.write(json.dumps(rec) + "\n")
        if update <= 100:
            state["draw_sums"].append(rec["draw"])
        loss_sum, loss_n = loss_sum + total, loss_n + 1
        if update % 50 == 0:
            state["loss_curve"].append({"update": update, "mean_loss": round(loss_sum / loss_n, 6)})
            loss_sum, loss_n = 0.0, 0
            upd_log.flush()
            print(json.dumps({"update": update, "mean_loss_last_50": state["loss_curve"][-1]["mean_loss"],
                              "seconds": round(seconds_before + time.time() - begin, 1)}), flush=True)
        if update % SNAP_EVERY == 0 or update == args.updates:
            state["seconds"] = seconds_before + time.time() - begin
            snapshot(update)
            save_resume()
            if update < args.updates and time.time() - begin > args.part_hours * 3600:
                stopped_early = True
                break
    upd_log.close()
    state["seconds"] = seconds_before + time.time() - begin
    save_resume()
    if stopped_early:
        print(json.dumps({"part_ended_at": state["update"], "of": args.updates, "resume": "launch the next part with --resume"}),
              flush=True)
        return
    write_record(folder, state, args, info)


def write_record(folder, state, args, info):
    curve = state["val_curve"]
    best = min(curve, key=lambda c: (c["validation_loss_layout"], -c["update"]))
    d11 = {}
    log = D11_RUN / "updates.jsonl"
    if log.is_file() and state.get("draw_sums"):
        d11_draws = {}
        with open(log) as f:
            for line in f:
                r = json.loads(line)
                if r["update"] <= len(state["draw_sums"]):
                    d11_draws[r["update"]] = r.get("draw")
        same = sum(d11_draws.get(u + 1) == d for u, d in enumerate(state["draw_sums"]))
        d11 = {"updates_compared": len(state["draw_sums"]), "draw_sums_equal_to_d11": same, "d11_log": str(log)}
    record = {"code": CODE, "updates": state["update"], "seconds": round(state["seconds"], 1),
              "gpu_hours": round(state["seconds"] / 3600, 3), "device": ps.device_name(),
              "start": str(START_NET), "start_sha256": sha(START_NET),
              "recipe": {"loss": "EDM2Loss with the network's learned uncertainty, P_mean -0.8, P_std 1.6", "batch": BATCH,
                         "micro_batches": MICRO, "lr": LR, "betas": list(BETAS), "optimiser": "Adam, fresh", "ema_std": EMA_STD,
                         "ema_count": "images from the fine-tune's start", "draws": "D11's (paper1_rollout_train.draw_update, seed 0)",
                         "layout_left_out": f"first noise value below {pdl.DROP_Z} (paper1_d11_layout.keep_mask)",
                         "layout_input": "Conv2d(2, 128, 3, padding=1) at zero, added to unet.enc['64x64_conv']'s output"},
              "trainable_weights": state.get("trainable_weights"),
              "data": info, "identity_update_0": {k: v for k, v in state.get("identity_update_0", {}).items() if k != "rows_sampled_form"},
              "validation_at_update_0": state.get("validation_at_update_0"),
              "keep_rule": "the EMA snapshot with the lowest held-out loss with each held-out scene's own layout (P1-p's rule), update 0 "
                           "included, ties to the later",
              "kept": best["snapshot"], "kept_update": best["update"], "kept_validation_loss_layout": best["validation_loss_layout"],
              "kept_validation_loss_no_layout": best["validation_loss_no_layout"],
              "final_snapshot": curve[-1]["snapshot"], "validation_curve": curve, "loss_curve": state["loss_curve"],
              "draws_against_d11": d11}
    (folder / "train.json").write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps({k: v for k, v in record.items() if k not in ("validation_curve", "loss_curve")}), flush=True)


# ---------------------------------------------------------------------------------------------------------------------------------------
# check-start


def cmd_check_start(args):
    folder = ps.run_dir(args)
    ps.use_edm2(ps.EDM2_DIR)
    _, tr_x, tr_c, maps, val, val_maps, _ = load_training()
    zero = fc.resolve(args.zero_run)
    t = json.loads((zero / "train.json").read_text())
    start_plain, _ = ps.load_net(START_NET)
    tuned0, _, ckpt = load_tuned(zero / "ema-000000.pt")
    rows, worst = identity_rows(start_plain, tuned0, tr_x, tr_c, maps)
    v_none = validation_loss(tuned0, val)
    v_layout = validation_loss(tuned0, val, val_maps)
    v_start = validation_loss(start_plain, val)
    recorded = json.loads((JOINT_RUN / "validation.json").read_text())["kept_validation_loss"]
    out = {"identity": {"rule": "the saved update-0 snapshot as the sampler loads it (paper1_g06_joint_layout.load_tuned, EDM2's stored form) against the "
                                "start as paper1_sample.load_net loads it, no layout, own layout and random layout, five noise levels, "
                                "three counts: maximum absolute difference 0",
                        "rows": rows, "max_abs": worst, "pass": worst == 0.0},
           "validation_update_0": {"layout_network_no_layout": v_none, "layout_network_own_layout": v_layout,
                                   "start_as_loaded": v_start, "recorded_p1p_validation_json": recorded,
                                   "relative_difference_to_recorded": abs(v_none - recorded) / recorded, "tolerance": TOL_VALIDATION,
                                   "pass": v_none == v_start and v_layout == v_none
                                   and abs(v_none - recorded) / recorded < TOL_VALIDATION},
           "zero_run": {"folder": str(zero), "updates": t["updates"], "identity_update_0_pass": t["identity_update_0"]["pass"],
                        "code": t["code"], "pass": t["updates"] == 0 and t["identity_update_0"]["pass"] and t["code"] == CODE},
           "device": ps.device_name()}
    out["all_pass"] = out["identity"]["pass"] and out["validation_update_0"]["pass"] and out["zero_run"]["pass"]
    (folder / "check-start.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if kk != "rows"}) for k, v in out.items()}),
          flush=True)
    if not out["all_pass"]:
        raise SystemExit(1)


# ---------------------------------------------------------------------------------------------------------------------------------------
# sample


STATE = {"log": None, "calls": 0, "mismatches": 0, "by_check": {}, "scenes": {}, "share_min": None, "second_max": None}


def log_call(rec):
    STATE["calls"] += 1
    STATE["mismatches"] += rec["mismatches"]
    b = STATE["by_check"].setdefault(rec["checked_by"].split(",")[0], {"calls": 0, "pictures": 0, "mismatches": 0})
    b["calls"] += 1
    b["pictures"] += rec["pictures"]
    b["mismatches"] += rec["mismatches"]
    with open(STATE["log"], "a") as f:
        f.write(json.dumps(rec) + "\n")


def batch_denoiser(net, guide, k, seeds, layout):
    """EXP-F-05's denoise (paper1_exp_f05_rival_tuning.sample_setting) for one batch, with the batch's layouts held on `net` on
    every call (None: no layout) and the per-call row check (see the docstring)."""
    labels = pj.labels6(torch.full((len(seeds),), k, device=DEV), torch.full((len(seeds),), k, device=DEV))
    first_x = {}

    def denoise(z, s, step, second):
        i = int(step)
        rec = {"count": k, "step": i, "second": bool(second), "pictures": len(z),
               "layout_rows": None if layout is None else len(layout)}
        if layout is None:
            rec.update({"checked_by": "no layout", "mismatches": 0})
        elif len(z) != len(layout):
            rec.update({"checked_by": "length", "mismatches": len(z)})
        elif not second and i == 0 and i not in first_x:
            x0, _ = ps.starting_noise(seeds)
            x0 = x0.to(z.device, z.dtype)
            found = []
            for r in range(len(z)):
                eq = (z[r][None] == x0).flatten(1).all(1).nonzero().flatten().tolist()
                found.append(eq[0] if len(eq) == 1 else -1)
            rec.update({"checked_by": "starting noise, bit-equal rows", "matched": sum(f >= 0 for f in found),
                        "mismatches": sum(f != r for r, f in enumerate(found))})
        elif not second and i == REPAIR_STEP and i in first_x:
            ref = first_x[i]
            zc, best, sec, bad = z.detach().cpu(), [], [], 0
            for r in range(len(z)):
                share = (zc[r][None] == ref).flatten(1).float().mean(1)
                top = torch.topk(share, min(2, len(share)))
                best.append(float(top.values[0]))
                sec.append(float(top.values[1]) if len(top.values) > 1 else 0.0)
                bad += int(int(top.indices[0]) != r)
            rec.update({"checked_by": f"batch x at step {i}, largest share of bit-equal values", "best_share_min": round(min(best), 5),
                        "second_share_max": round(max(sec), 5), "mismatches": bad})
            STATE["share_min"] = min(best) if STATE["share_min"] is None else min(STATE["share_min"], min(best))
            STATE["second_max"] = max(sec) if STATE["second_max"] is None else max(STATE["second_max"], max(sec))
        else:
            rec.update({"checked_by": "held rows, same length", "mismatches": 0})
        if not second and i not in first_x:
            first_x[i] = z.detach().cpu().clone()
        log_call(rec)
        with pdl.conditioned(net, layout):
            d = net(z, s.expand(len(z)), labels).float()
        if guide is None:
            return d
        g = guide(z, s.expand(len(z)), labels).float()
        return torch.lerp(g, d, GUIDE_WEIGHT)
    return denoise


@torch.no_grad()
def sample_layout(folder, net, guide, encoder, empty01, empty_model, prior, seeds_by_k, batch, given):
    """exp_f05_rival_tuning.sample_setting's arithmetic and records, with the layout (see batch_denoiser)."""
    t = ps.sigmas()
    rargs = SimpleNamespace(repair_step=REPAIR_STEP, hold=HOLD, strength=1.0, dry_run=False, preview_steps=pl.PREVIEW_STEPS,
                            keep_extra=False)
    rows, secs, peak = [], 0.0, 0
    for k, seeds in seeds_by_k.items():
        for b in ps.batches(seeds, batch):
            layout = None
            if given:
                maps, names = pdl.layouts_for(k, b)
                layout = maps.to(DEV)
                STATE["scenes"].update({f"count-{k}/{s:06d}": nm for s, nm in zip(b, names)})
            denoise = batch_denoiser(net, guide, k, b, layout)
            with fc.gpu_clock() as g:
                x, _ = ps.starting_noise(b)
                x, recs = pl.repaired_heun(denoise, x, t, k, b, encoder, empty01, empty_model, prior, rargs, folder)
                ps.save(ps.to_uint8(encoder, x), folder / f"count-{k}", b)
            secs += g.seconds
            peak = max(peak, g.peak_mib or 0)
            with open(folder / "repairs.jsonl", "a") as f:
                for rec in recs:
                    f.write(json.dumps(rec) + "\n")
            rows += recs
    kinds = {}
    for rec in rows:
        for a in rec.get("actions", []):
            kinds[a["kind"]] = kinds.get(a["kind"], 0) + 1
    ev = float(np.mean([rec["evaluations"] for rec in rows]))
    summary = {"setting": folder.name, "guidance": GUIDE_WEIGHT, "repair_step": REPAIR_STEP, "hold": HOLD, "cases": len(rows),
               "repaired": sum(rec["repaired"] for rec in rows), "actions": kinds, "evaluations_per_picture": round(ev, 4),
               "network_calls_per_picture": round(ev * 2, 3), "seconds_per_picture": round(secs / len(rows), 5),
               "peak_mib_batch": peak, "batch": batch, "device": ps.device_name()}
    fc.write_json(folder / "summary.json", summary)
    return summary


def cmd_sample(args):
    folder = ps.run_dir(args)
    if (folder / "summary.json").exists() or (folder / "layout-calls.jsonl").exists():
        raise SystemExit(f"{folder} already holds a sample; never overwrite")
    STATE["log"] = folder / "layout-calls.jsonl"
    empty01, empty_model, prior = f05.common_setup()            # also puts EDM2 on the path
    if args.seeds:
        seeds_by_k = {int(args.counts): ps.parse_seeds(args.seeds)}
    else:
        seeds_by_k = {k: fc.split_seeds(k, set_name=args.set, limit=args.limit) for k in ps.parse_counts(args.counts)}
    guide, _ = ps.load_net(GUIDE_NET)
    record = {"code": CODE, "arm": args.arm, "chosen_setting": CHOSEN, "guide": str(GUIDE_NET), "guide_weight": GUIDE_WEIGHT,
              "repair_step": REPAIR_STEP, "hold": HOLD, "seeds": {str(k): [int(s) for s in v] for k, v in seeds_by_k.items()},
              "argv": sys.argv[1:]}
    if args.arm == "untuned":
        net, encoder = ps.load_net(START_NET)
        f05.sample_setting(folder, net, guide, GUIDE_WEIGHT, REPAIR_STEP, encoder, empty01, empty_model, prior, seeds_by_k, args.batch)
        record.update({"network": str(START_NET), "network_sha256": sha(START_NET), "layout": "none (the joint model has no layout "
                       "input)", "drawn_by": "exp_f05_rival_tuning.sample_setting"})
        given = False
    else:
        if args.arm == "identity":
            net, encoder = load_start(float32=False)
            attach_layout(net)
            net.requires_grad_(False)
            record.update({"network": str(START_NET), "network_sha256": sha(START_NET), "layout_in": "zero (the start)"})
        else:
            t = json.loads((fc.resolve(args.kept) / "train.json").read_text())
            kept = Path(t["kept"])
            net, encoder, ckpt = load_tuned(kept)
            record.update({"network": str(kept), "network_sha256": sha(kept), "kept_update": t["kept_update"],
                           "layout_in": "trained", "train_run": str(fc.resolve(args.kept))})
        given = args.arm in ("given", "identity")
        sample_layout(folder, net, guide, encoder, empty01, empty_model, prior, seeds_by_k, args.batch, given)
        record["layout"] = "given" if given else "none"
        if given:
            record["layout_rule"] = ("paper1_d11_layout.layouts_for(k, the seeds the pictures are drawn from): a training scene of "
                                     "count k by D11's fixed shuffle")
            record["layout_scenes"] = STATE["scenes"]
        record["layout_rows"] = {"rule": "per network call, the layout rows must be the batch's own pictures' (see the docstring)",
                                 "calls": STATE["calls"], "mismatches": STATE["mismatches"], "by_check": STATE["by_check"],
                                 "repair_second_call_best_share_min": STATE["share_min"],
                                 "repair_second_call_second_share_max": STATE["second_max"], "log": str(STATE["log"])}
    path = folder / "summary.json"
    s = json.loads(path.read_text())
    s["g06"] = record
    path.write_text(json.dumps(s, indent=1) + "\n")
    print(json.dumps({"arm": args.arm, "cases": s["cases"], "network_calls_per_picture": s["network_calls_per_picture"],
                      "layout_rows": {k: v for k, v in (record.get("layout_rows") or {}).items() if k != "by_check"}}), flush=True)
    if STATE["mismatches"]:
        raise SystemExit(f"G-06: {STATE['mismatches']} layout row mismatches; see {STATE['log']}")


# ---------------------------------------------------------------------------------------------------------------------------------------
# screen-read: the 384


LAYOUT_ACTS_MIN = 10        # the registration's screen: counts right (learned) with the layout at least 10 above without


def cmd_screen_read(args):
    import paper1_count_read as pcr
    folder = ps.run_dir(args)
    target = folder / "screen.json"
    if target.exists():
        raise SystemExit(f"{target} exists; never overwrite")
    screen = fc.resolve(args.screen)
    empty = ps.load_mean_empty(pcr.MEAN_EMPTY)
    cases = [(k, s) for k in ps.COUNTS for s in fc.split_seeds(k, set_name="tuning", limit=128)]
    arms = ("given", "none", "untuned", "identity")
    rows, table = {}, {}
    for a in arms:
        rows[a], table[a] = f05.read_setting(screen / a, cases, empty)
        kinds = [("right" if r["right_learned"] else "too many" if sum(r["learned"]) > 2 * r["case"][0]
                  else "too few" if sum(r["learned"]) < 2 * r["case"][0] else "wrong split") for r in rows[a]]
        table[a].update({"too_many_learned": kinds.count("too many"), "too_few_learned": kinds.count("too few"),
                         "wrong_split_learned": kinds.count("wrong split"),
                         "counts_right_and_contact": sum(r["right_learned"] and r["contact"] for r in rows[a])})
        s = json.loads((screen / a / "summary.json").read_text())
        table[a]["layout_row_mismatches"] = (s["g06"].get("layout_rows") or {}).get("mismatches")
    ident = f05.max_grey(screen / "identity", screen / "untuned", cases)
    same_bytes = sum((screen / "identity" / f"count-{k}" / f"{s:06d}.png").read_bytes()
                     == (screen / "untuned" / f"count-{k}" / f"{s:06d}.png").read_bytes() for k, s in cases)
    on_record = sum((F05_SCREEN / f"count-{k}" / f"{s:06d}.png").read_bytes()
                    == (screen / "untuned" / f"count-{k}" / f"{s:06d}.png").read_bytes() for k, s in cases)
    g, n, u = table["given"], table["none"], table["untuned"]
    tests = {}
    for label, (a, b) in {"given_against_none": ("given", "none"), "given_against_untuned": ("given", "untuned"),
                          "none_against_untuned": ("none", "untuned")}.items():
        tests[label] = {"counts_learned": fc.mcnemar([r["right_learned"] for r in rows[a]], [r["right_learned"] for r in rows[b]]),
                        "contact": fc.mcnemar([r["contact"] for r in rows[a]], [r["contact"] for r in rows[b]])}
    out = {"cases": len(cases), "read": "exp_f05_rival_tuning.read_setting (learned counter, pixel contact), EXP-F-05's read",
           "arms": {"given": "fine-tuned, layout given", "none": "fine-tuned, no layout", "untuned": "the start (EXP-F-05's chosen "
                    "setting) by EXP-F-05's own code", "identity": "the start as a layout network at zero, layouts given, this file's "
                    "sampler"},
           "table": table,
           "layout_acts": {"rule": f"counts right (learned) with the layout at least {LAYOUT_ACTS_MIN} above without (the registration's "
                                   "screen; deciding only whether the input acts, the blind round runs either way)",
                           "given": g["counts_right_learned"], "none": n["counts_right_learned"],
                           "difference": g["counts_right_learned"] - n["counts_right_learned"],
                           "acts": g["counts_right_learned"] - n["counts_right_learned"] >= LAYOUT_ACTS_MIN},
           "lift_over_untuned_deciding_nothing": {"counts_learned": g["counts_right_learned"] - u["counts_right_learned"],
                                                  "contact": g["contact"] - u["contact"]},
           "sampler_identity": {"rule": "identity (the start as a layout network, layout input at zero, layouts given, this file's "
                                        "sampler) equals untuned (EXP-F-05's code) byte for byte on all 384",
                                "byte_identical": same_bytes, "pictures": len(cases), **ident, "pass": same_bytes == len(cases)},
           "untuned_against_f05_on_record_reported_only": {"folder": str(F05_SCREEN), "byte_identical": on_record,
                                                           "pictures": len(cases)},
           "paired_reported_only": tests,
           "prediction_deciding_nothing": "the layout lifts the joint model's single-try counts by 20 to 40 on the 384"}
    fc.write_json(target, out)
    lines = ["| arm | counts right (learned) | contact (pixel) | both | too many | too few | wrong split | calls per picture |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for a in arms:
        v = table[a]
        lines.append(f"| {a} | {v['counts_right_learned']} | {v['contact']} | {v['counts_right_and_contact']} | {v['too_many_learned']} | "
                     f"{v['too_few_learned']} | {v['wrong_split_learned']} | {v['network_calls_per_picture']} |")
    (folder / "screen.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({k: out[k] for k in ("layout_acts", "lift_over_untuned_deciding_nothing", "sampler_identity",
                                          "untuned_against_f05_on_record_reported_only")}), flush=True)
    print("\n".join(lines), flush=True)
    if not out["sampler_identity"]["pass"]:
        raise SystemExit("SAMPLER IDENTITY FAILED")


def cmd_same(args):
    """The sampler identity on its own, before any training: folder a against folder b by file bytes on the 384 (the screen's cases);
    exits 1 unless every picture is byte-identical."""
    folder = ps.run_dir(args)
    a, b = fc.resolve(args.a), fc.resolve(args.b)
    cases = [(k, s) for k in ps.COUNTS for s in fc.split_seeds(k, set_name="tuning", limit=128)]
    same = sum((a / f"count-{k}" / f"{s:06d}.png").read_bytes() == (b / f"count-{k}" / f"{s:06d}.png").read_bytes() for k, s in cases)
    on_record = sum((F05_SCREEN / f"count-{k}" / f"{s:06d}.png").read_bytes() == (b / f"count-{k}" / f"{s:06d}.png").read_bytes()
                    for k, s in cases)
    out = {"a": str(a), "b": str(b), "pictures": len(cases), "byte_identical": same, **f05.max_grey(a, b, cases),
           "b_against_f05_on_record_reported_only": {"folder": str(F05_SCREEN), "byte_identical": on_record},
           "pass": same == len(cases)}
    fc.write_json(folder / "same.json", out)
    print(json.dumps(out), flush=True)
    if not out["pass"]:
        raise SystemExit("SAMPLER IDENTITY FAILED")


# ---------------------------------------------------------------------------------------------------------------------------------------


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)

    def common(p):
        p.add_argument("--run", required=True)
        p.add_argument("--root", default=str(ROOT))
        return p
    p = common(sub.add_parser("train"))
    p.add_argument("--updates", type=int, default=UPDATES)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--part-hours", type=float, default=23.0)
    p = common(sub.add_parser("check-start"))
    p.add_argument("--zero-run", required=True)
    p = common(sub.add_parser("sample"))
    p.add_argument("--arm", required=True, choices=("given", "none", "untuned", "identity"))
    p.add_argument("--kept", default="paper1-g06-layout", help="the training run whose train.json names the kept snapshot")
    p.add_argument("--counts", default="1,2,3")
    p.add_argument("--set", choices=ps.SEED_SETS)
    p.add_argument("--limit", type=int)
    p.add_argument("--seeds", help="explicit seeds for one count (--counts k), e.g. try seeds s + 1,000,000 j")
    p.add_argument("--batch", type=int, default=ps.BATCH)
    p = common(sub.add_parser("screen-read"))
    p.add_argument("--screen", required=True)
    p = common(sub.add_parser("same"))
    p.add_argument("--a", required=True)
    p.add_argument("--b", required=True)
    args = ap.parse_args(argv)
    if args.stage == "sample" and not (args.seeds or args.set):
        raise SystemExit("give --set (with --limit) or --seeds")
    {"train": cmd_train, "check-start": cmd_check_start, "sample": cmd_sample, "screen-read": cmd_screen_read,
     "same": cmd_same}[args.stage](args)


if __name__ == "__main__":
    main()
