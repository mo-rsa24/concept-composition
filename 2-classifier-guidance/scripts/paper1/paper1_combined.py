#!/usr/bin/env python3
"""Paper 1, the staged big run's stages 2 and 3 (P1-bc, P1-bd): the combined recipe's trainer, resumable.

The recipe (supervisor page, 2026-12-03 06:17 UTC entry, "the owner chose the staged big run"): the centre-head correction
(paper1-methodA-joint4-w192-u48k-centre: paper1_interaction.py train --centre-weight 10, width 192, batch 64, Adam 2e-4 (0.9, 0.99),
seed 0, the 7,274 equal joint touching scenes) with two changes stacked on it:
  - the boundary-weighted denoising loss of P1-at (paper1_inductive.py --variant at, commit f74ae7fa): the squared error times
    BOUNDARY_FACTOR (4) within 2 pixels of a red-blue boundary in the target scene, 1 elsewhere; validation stays unweighted;
  - twice as many updates (96,000 in place of 48,000) with the correction's weights averaged after every Adam step at decay 0.999
    (paper1_interaction.py --ema-decay, the same lerp), validation read on the averaged weights.
Everything else is the centre-head run's: the split, validation every 250 updates on 4 fixed draws per held-out scene, the centre
head (a 1 by 1 convolution on delta's last 64 by 64 block, trained with delta, never used when sampling) at weight 10 on the same
maps, and the in-training monitor every 1,000 updates. Two settings differ from the centre-head run, both because the design asks
for 96,000 updates: no patience (the centre-head run's patience of 8,000 stopped it at 29,750), and the 12,000-update averaged
checkpoints (ckpt-<update>.pt) are kept so a checkpoint can be picked later by count, as the 144,000-update run does.

What is sampled: interaction-final.pt, the averaged weights at the last update (the trained-twice-as-long model). interaction.pt
keeps the averaged weights with the lowest validation loss, as the base trainer does, and is not the one the launcher samples.

The two ablations of stage 3 use the same file: --centre-weight 0 (no centre head is built; delta starts from the same weights at
the same seed, since the head is built after delta) and --boundary-factor 1 (the weight map is all ones).

This file imports paper1_interaction.py and paper1_inductive.py and changes neither: the network, the split, the validation loss, the
checkpoint record, the centre maps and the boundary band are theirs. The loss is paper1_inductive.weighted_training_loss (equal to
paper1_interaction.training_loss when the weight map is all ones) plus the centre term written as the base trainer writes it.

Resuming. Every --resume-every (1,000) updates the trainer writes <run>/resume.pt atomically (written to resume.pt.tmp, then
os.replace): delta, the averaged weights, the centre head, the Adam state, the update, the data generator's state (positives, sigma
and noise draws), torch's CPU and CUDA generator states, the best validation loss so far and its update, the validation curve, the
loss and term logs, the elapsed training seconds, the monitor's time and evaluation count, and the W&B run id. A run started with
resume.pt present continues from it: the same draws in the same order as an unbroken run. A run stops itself cleanly, writing
resume.pt first, when --stop-after-hours of this job's time have passed, at --stop-at-update (the smoke's forced stop), or on
SIGTERM or SIGUSR1 (at the end of the update in progress); it then exits with code 75 (paused). At the last update it writes
interaction-final.pt, interaction-final-raw.pt, centre-head.pt, train.json and done.json and exits 0; a run started when done.json
is present exits 0 at once. So a chain of jobs, each after the previous one ends however it ends (Slurm afterany), trains to the
end and then does nothing, and a sampling job after the chain's last job with afterok runs only when training is done.

The identity check (check). At the same seed and on the same first batch: one update of the centre-head trainer's own lines
(paper1_interaction.InteractionNet, the centre head built after it, the hook, Adam over both, paper1_interaction.training_loss plus
10 times the centre term) against one update of this trainer's update function with --boundary-factor 1 and averaging off: the loss,
every gradient and every weight after the Adam step must agree within paper1_inductive's tolerances. The base is also run twice, which
measures the floor. Also reported: the same update with the factor at 4 (the loss it gives) and the averaged weights after one step
at 0.999 against the lerp written out by hand.

Usage (cluster; folders absolute or under /datasets/mmolefe/poe_repair_min/paper1/):
  python paper1_combined.py check --run paper1-p1bc-smoke/check --batch 16
  python paper1_combined.py train --run paper1-p1bc-combined-xs-n7274 --positives paper1-pack-joint4-touching/s1 --seed 0 \\
      --eval-every 1000 --gpu-hours-stop 40 --stop-after-hours 21
"""
import argparse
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
import paper1_inductive as pind  # noqa: E402

DEV = ps.DEV
UPDATES = 96000
EMA_DECAY = 0.999
CENTRE_WEIGHT = pind.CENTRE_WEIGHT          # 10, the centre-head run's
BOUNDARY_FACTOR = pind.BOUNDARY_FACTOR      # 4, P1-at's
SAVE_EVERY = 12000
RESUME_EVERY = 1000
PAUSED = 75                                 # exit code of a clean stop before the last update


# ---------------------------------------------------------------------------------------------------------------------------------------
# The network, the loss and one update


def build(width, centre_weight):
    """At the current global seed: delta, then (centre weight above 0) the centre head and the hook on delta's last 64 by 64 block,
    in the base trainer's order. Returns (delta, head or None, features dict)."""
    model = pi.InteractionNet(width).to(DEV).train()
    head, feats = None, {}
    if centre_weight > 0:
        head = nn.Conv2d(width, 2, 1).to(DEV).train()
        model.dec[-1].register_forward_hook(lambda m, i, o: feats.__setitem__("h", o))
    return model, head, feats


def params(model, head):
    return list(model.parameters()) + (list(head.parameters()) if head is not None else [])


def combined_loss(nets, model, head, feats, x0, count, sigma, noise, maps, masks, centre_weight, boundary_factor):
    """Boundary-weighted EDM2 loss (paper1_inductive.weighted_training_loss with weight 1 + (factor - 1) * band) plus centre_weight
    times the centre term (the base trainer's lines). Returns (loss, log)."""
    band = pind.boundary_band(masks.float())
    loss = pind.weighted_training_loss(nets, model, x0, count, sigma, noise, 1 + (boundary_factor - 1) * band)
    log = {"boundary_share": float(band.mean())}
    if head is not None:
        c_term = ((head(feats["h"]) - maps) ** 2).mean()
        loss = loss + centre_weight * c_term
        log["centre_term"] = float(c_term.detach())
    return loss, log


def ema_step(ema, model, decay):
    """paper1_interaction.cmd_train's averaging: ema <- ema + (1 - decay) (weights - ema), after every Adam step."""
    with torch.no_grad():
        for pe, pm in zip(ema.parameters(), model.parameters()):
            pe.lerp_(pm, 1 - decay)


# ---------------------------------------------------------------------------------------------------------------------------------------
# Resume


def rng_state():
    return {"cpu": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def set_rng_state(state):
    torch.set_rng_state(state["cpu"])
    if state.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def atomic_save(obj, path):
    tmp = Path(str(path) + ".tmp")
    torch.save(obj, tmp)
    with open(tmp, "rb") as f:
        os.fsync(f.fileno())
    os.replace(tmp, path)


# ---------------------------------------------------------------------------------------------------------------------------------------
# train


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

    pos_dir = pdisc.resolve(args.root, args.positives)
    pics, counts, names = pdisc.load_folder(pos_dir)
    train_idx, val_idx = pi.split_scenes(pics, names)
    shared = {names[i] for i in train_idx} & {names[i] for i in val_idx}
    if shared:
        raise SystemExit(f"{len(shared)} scenes on both sides of the split")
    tr_x, tr_c = pics[train_idx], counts[train_idx]
    val = pi.validation_set(pics[val_idx], counts[val_idx])
    nets, encoder = ps.load_three(args)
    if args.centre_weight < 0 or args.boundary_factor <= 0:
        raise SystemExit("--centre-weight must be 0 or more and --boundary-factor above 0")
    if not 0 <= args.ema_decay < 1:
        raise SystemExit("--ema-decay must be in [0, 1)")

    torch.manual_seed(args.seed)
    model, head, feats = build(args.width, args.centre_weight)
    train_names = [names[i] for i in train_idx]
    maps, saved_maps = (pi.centre_maps(train_names, args.centre_maps) if head is not None else (None, None))
    targets, t_record = pind.load_targets(pdisc.resolve(args.root, args.targets), train_names)
    masks = targets["masks"]
    opt = torch.optim.Adam(params(model, head), lr=args.lr, betas=pi.BETAS)
    use_ema = args.ema_decay > 0
    ema = None
    if use_ema:
        import copy
        ema = copy.deepcopy(model).requires_grad_(False)
    judged = ema if use_ema else model
    settings = {"positives": args.positives, "positives_count": len(names), "train_scenes": len(train_idx),
                "validation_scenes": len(val_idx), "validation_names": [names[i] for i in val_idx],
                "split_rule": f"identical pictures grouped; groups in render-index order; every {pi.VAL_NTH}th group (ranks 0, {pi.VAL_NTH}, ...) held out",
                "updates": args.updates, "batch": args.batch, "lr": args.lr, "betas": list(pi.BETAS), "seed": args.seed,
                "width": args.width, "groups": pi.GROUPS, "P_mean": pi.P_MEAN, "P_std": pi.P_STD, "sigma_data": pi.SIGMA_DATA,
                "loss_source": pi.LOSS_SOURCE, "val_every": args.val_every, "val_draws": pi.VAL_DRAWS, "val_seed": pi.VAL_SEED,
                "delta_weights": pi.weight_count(model), "uncertainty_weights": pi.weight_count(model, True) - pi.weight_count(model),
                "red_net": args.red_net, "blue_net": args.blue_net, "empty_net": args.empty_net,
                "recipe": "P1-bc combined: centre head + boundary weighting + weight averaging, 96,000 updates",
                "centre_weight": args.centre_weight,
                "centre_head": (f"a 1 by 1 convolution from delta's last 64 by 64 block ({args.width} channels) to 2 maps, red's and "
                                "blue's object centres; trained with delta, not saved in interaction.pt, never used when sampling")
                if head is not None else "none (ablation: --centre-weight 0)",
                "centre_maps": args.centre_maps if head is not None else None,
                "boundary_factor": args.boundary_factor, "boundary_pixels": pind.BOUNDARY_PIXELS,
                "boundary_rule": "squared error times the factor within 2 pixels (5x5 square) of a red pixel next to a blue one (8 "
                                 "neighbours) or the reverse, from the target scene's colour masks; 1 elsewhere; validation unweighted",
                "boundary_targets": args.targets, "boundary_targets_masks_are": t_record.get("masks_are"),
                "ema_decay": args.ema_decay,
                "judged": "interaction-final.pt: the averaged weights at the last update (sampled); interaction.pt: the averaged "
                          "weights with the lowest validation loss" if use_ema else "raw weights",
                "save_every": args.save_every, "resume_every": args.resume_every, "patience": "none"}
    if saved_maps is not None:
        settings["centre_blob_pixels"] = saved_maps["blob_pixels"]
    print(json.dumps({k: v for k, v in settings.items() if k != "validation_names"}), flush=True)

    # ---- state that a resume restores ----
    gen = torch.Generator().manual_seed(args.seed)
    state = {"update": 0, "best": {"update": None, "validation_loss": math.inf}, "val_curve": [], "losses": [], "logs": [],
             "train_seconds": 0.0, "monitor_seconds": 0.0, "monitor_evaluations": 0, "wandb_id": None, "segments": [],
             "rate": None}
    resume_path = folder / "resume.pt"
    resumed = resume_path.is_file()
    if resumed:
        r = torch.load(resume_path, map_location="cpu", weights_only=False)
        model.load_state_dict(r["model"])
        if head is not None:
            head.load_state_dict(r["head"])
        if use_ema:
            ema.load_state_dict(r["ema"])
        opt.load_state_dict(r["opt"])
        gen.set_state(r["gen"])
        set_rng_state(r["rng"])
        state.update(r["state"])
        if r["settings_key"] != settings_key(args):
            raise SystemExit(f"resume.pt was written by a run with other settings: {r['settings_key']} against {settings_key(args)}")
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
            wb = wandb.init(entity=pi.WANDB_ENTITY, project=pi.WANDB_PROJECT, job_type="paper1-methodA", id=state["wandb_id"],
                            resume="allow", config={k: v for k, v in settings.items() if k != "validation_names"},
                            **pi.wandb_labels(args))
            if getattr(args, "wandb_title", None):
                wb.config.update({"code_name": args.run}, allow_val_change=True)
        except Exception as error:   # the curves still go to train.json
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
        judged.eval()
        v = pi.validation_loss(nets, judged, val)
        judged.train()
        val_curve.append({"update": update, "validation_loss": round(v, 6)})
        if v < best["validation_loss"]:
            best.update(update=update, validation_loss=v)
            pi.save_checkpoint(folder / "interaction.pt", judged, settings, update, v)
        print(json.dumps({"update": update, "validation_loss": round(v, 6), "best_update": best["update"]}), flush=True)
        if wb is not None:
            wb.log({"validation_loss": v}, step=update)

    def save_resume():
        state["train_seconds"] += time.time() - seg_mark[0]
        seg_mark[0] = time.time()
        if monitor is not None:
            state["monitor_seconds"], state["monitor_evaluations"] = monitor.seconds, monitor.evaluations
        atomic_save({"model": model.state_dict(), "head": head.state_dict() if head is not None else None,
                     "ema": ema.state_dict() if use_ema else None, "opt": opt.state_dict(), "gen": gen.get_state(),
                     "rng": rng_state(), "state": state, "settings_key": settings_key(args)}, resume_path)

    seg_mark = [time.time()]
    if not resumed:
        validate(0)
        if monitor is not None:
            monitor.evaluate(judged, 0)
    seg_begin, seg_updates, paused = time.time(), 0, None
    already_hours = state["train_seconds"] / 3600             # training hours of earlier jobs, for the cost guard
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    for update in range(state["update"] + 1, args.updates + 1):
        idx = torch.randint(len(tr_x), (args.batch,), generator=gen)                 # positives with replacement
        sigma = pi.draw_sigma(args.batch, gen)
        noise = torch.randn((args.batch, 3, 64, 64), generator=gen)
        loss, log = combined_loss(nets, model, head, feats, tr_x[idx].to(DEV), tr_c[idx].to(DEV), sigma.to(DEV), noise.to(DEV),
                                  maps[idx].to(DEV) if head is not None else None, masks[idx].to(DEV),
                                  args.centre_weight, args.boundary_factor)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if use_ema:
            ema_step(ema, model, args.ema_decay)
        losses.append(float(loss.detach()))
        logs.append(log)
        state["update"] = update
        seg_updates += 1
        if wb is not None and update % 10 == 0:
            wb.log({"loss": float(np.mean(losses[-10:])),
                    **{k: float(np.nanmean([l[k] for l in logs[-10:]])) for k in log}}, step=update)
        if seg_updates == pdisc.TIMING_UPDATES:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            rate = (time.time() - seg_begin) / seg_updates
            state["rate"] = rate
            already = already_hours
            pdisc.stop_if_over(folder, {"stage": "p1bc-combined-train", "seconds_per_update": round(rate, 5),
                                        "hours_per_1000_updates": round(rate * 1000 / 3600, 4), "updates": args.updates,
                                        "segment_start_update": update - seg_updates,
                                        "already_gpu_hours": round(already, 3), "other_gpu_hours": 0.0,
                                        "projected_gpu_hours": pdisc.projection(rate, args.updates - update + seg_updates, already, 0.0),
                                        "peak_gpu_mib": (round(torch.cuda.max_memory_allocated() / 2 ** 20)
                                                         if torch.cuda.is_available() else None)},
                               stop_override=args.gpu_hours_stop)
        if update % args.val_every == 0 or update == args.updates:
            validate(update)
        if monitor is not None and (update % args.eval_every == 0 or update == args.updates):
            monitor.evaluate(judged, update)
        if args.save_every > 0 and update % args.save_every == 0:
            pi.save_checkpoint(folder / f"ckpt-{update:06d}.pt", judged, settings, update,
                               val_curve[-1]["validation_loss"] if val_curve[-1]["update"] == update else None)
        if update % 1000 == 0 or update <= 3:
            print(json.dumps({"update": update, "loss": round(losses[-1], 6),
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
    result = {"updates": args.updates, "updates_asked": args.updates, "stopped_early_at": None, "seconds": round(seconds, 1),
              "seconds_per_update_first_200_last_segment": state["rate"], "segments": state["segments"],
              "peak_gpu_mib_last_segment": round(torch.cuda.max_memory_allocated() / 2 ** 20) if torch.cuda.is_available() else None,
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
    if head is not None:
        result["centre_curve"] = result["term_curves"].get("centre_term", [])
        torch.save(head.state_dict(), folder / "centre-head.pt")
    if use_ema:
        pi.save_checkpoint(folder / "interaction-final.pt", ema, settings, args.updates, val_curve[-1]["validation_loss"])
        pi.save_checkpoint(folder / "interaction-final-raw.pt", model, settings, args.updates, None)
        result.update({"final_checkpoint": str(folder / "interaction-final.pt"),
                       "final_raw_checkpoint": str(folder / "interaction-final-raw.pt"),
                       "final_validation_loss": val_curve[-1]["validation_loss"]})
    (folder / "train.json").write_text(json.dumps(result, indent=1) + "\n")
    (folder / "done.json").write_text(json.dumps({"updates": args.updates, "segments": len(state["segments"]),
                                                  "final_checkpoint": result.get("final_checkpoint"),
                                                  "finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, indent=1) + "\n")
    print(json.dumps({k: result[k] for k in ("updates", "seconds", "best_update", "best_validation_loss", "validation_loss_plain_sum")}),
          flush=True)
    if wb is not None:
        wb.finish()
    return 0


def settings_key(args):
    """The settings a resume must share with the run that wrote resume.pt."""
    return {k: getattr(args, k) for k in ("positives", "seed", "width", "batch", "lr", "updates", "centre_weight", "boundary_factor",
                                          "ema_decay", "red_net", "blue_net", "empty_net")}


# ---------------------------------------------------------------------------------------------------------------------------------------
# check: one update with factor 1 and averaging off equals the centre-head trainer's update


def cmd_check(args):
    folder = ps.run_dir(args)
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    pos_dir = pdisc.resolve(args.root, args.positives)
    pics, counts, names = pdisc.load_folder(pos_dir)
    train_idx, _ = pi.split_scenes(pics, names)
    tr_x, tr_c = pics[train_idx], counts[train_idx]
    nets, _ = ps.load_three(args)
    train_names = [names[i] for i in train_idx]
    maps, _ = pi.centre_maps(train_names, args.centre_maps)
    targets, _ = pind.load_targets(pdisc.resolve(args.root, args.targets), train_names)
    gen = torch.Generator().manual_seed(args.seed)                   # the first update's draws, as both trainers make them
    idx = torch.randint(len(tr_x), (args.batch,), generator=gen)
    sigma = pi.draw_sigma(args.batch, gen)
    noise = torch.randn((args.batch, 3, 64, 64), generator=gen)
    x0, cb, sg, nz, mp, mk = (tr_x[idx].to(DEV), tr_c[idx].to(DEV), sigma.to(DEV), noise.to(DEV), maps[idx].to(DEV),
                              targets["masks"][idx].to(DEV))

    def snapshot(model, head):
        grads = {**{f"delta.{n}": p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None},
                 **{f"centre.{n}": p.grad.detach().clone() for n, p in head.named_parameters()}}
        return grads

    def after(model, head):
        return {**{f"delta.{n}": p.detach().clone() for n, p in model.named_parameters()},
                **{f"centre.{n}": p.detach().clone() for n, p in head.named_parameters()}}

    def base_update():
        """paper1_interaction.cmd_train's lines for --centre-weight 10 (model, head, hook, Adam, the loss, the step)."""
        torch.manual_seed(args.seed)
        model = pi.InteractionNet(args.width).to(DEV).train()
        head = nn.Conv2d(args.width, 2, 1).to(DEV).train()
        feats = {}
        model.dec[-1].register_forward_hook(lambda m, i, o: feats.__setitem__("h", o))
        opt = torch.optim.Adam(list(model.parameters()) + list(head.parameters()), lr=pi.LR, betas=pi.BETAS)
        loss = pi.training_loss(nets, model, x0, cb, sg, nz)
        c_term = ((head(feats["h"]) - mp) ** 2).mean()
        loss = loss + CENTRE_WEIGHT * c_term
        opt.zero_grad()
        loss.backward()
        grads = snapshot(model, head)
        opt.step()
        return float(loss.detach()), grads, after(model, head)

    def combined_update(factor, decay):
        """This file's lines: build, Adam over params(), combined_loss, the step, and the averaging when decay > 0."""
        torch.manual_seed(args.seed)
        model, head, feats = build(args.width, CENTRE_WEIGHT)
        ema = None
        if decay > 0:
            import copy
            ema = copy.deepcopy(model).requires_grad_(False)
        opt = torch.optim.Adam(params(model, head), lr=pi.LR, betas=pi.BETAS)
        before = {n: p.detach().clone() for n, p in model.named_parameters()}
        loss, log = combined_loss(nets, model, head, feats, x0, cb, sg, nz, mp, mk, CENTRE_WEIGHT, factor)
        opt.zero_grad()
        loss.backward()
        grads = snapshot(model, head)
        opt.step()
        ema_diff = None
        if ema is not None:
            ema_step(ema, model, decay)
            by_hand = {n: before[n] + (1 - decay) * (p.detach() - before[n]) for n, p in model.named_parameters()}
            ema_diff = max(float((dict(ema.named_parameters())[n] - by_hand[n]).abs().max()) for n in by_hand)
        return float(loss.detach()), grads, after(model, head), log, ema_diff

    def compare(a, b):
        la, ga, aa = a[:3]
        lb, gb, ab = b[:3]
        shared = [k for k in ga if k in gb]
        missing = [k for k in ga if k not in gb]
        g = max(float((ga[k] - gb[k]).abs().max()) for k in shared)
        g_rel = max(float((ga[k] - gb[k]).abs().max() / (ga[k].abs().max() + 1e-30)) for k in shared)
        p = max(float((aa[k] - ab[k]).abs().max()) for k in shared)
        return {"loss_base": la, "loss_combined": lb, "loss_abs_diff": abs(la - lb), "grad_max_abs_diff": g,
                "grad_max_rel_diff": g_rel, "weights_after_step_max_abs_diff": p, "shared_tensors": len(shared),
                "base_tensors_missing": len(missing)}

    tol = {"loss_abs_diff": 1e-6, "grad_max_rel_diff": 1e-5, "weights_after_step_max_abs_diff": 1e-6}
    base = base_update()
    floor = compare(base, base_update())
    off = combined_update(1.0, 0.0)
    c = compare(base, off)
    ok = all(c[k] <= t for k, t in tol.items()) and c["base_tensors_missing"] == 0
    on = combined_update(BOUNDARY_FACTOR, EMA_DECAY)
    out = {"batch": args.batch, "seed": args.seed, "device": ps.device_name(), "tolerance": tol,
           "base_run_twice": floor, "factor_1_averaging_off_vs_base": c, "identical_within_tolerance": ok,
           "boundary_share_of_pixels": off[3]["boundary_share"],
           "factor_4_loss": on[0], "factor_4_log": on[3],
           "averaging_one_step_vs_lerp_by_hand_max_abs_diff": on[4]}
    (folder / "check.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out), flush=True)
    return 0 if ok else 1


# ---------------------------------------------------------------------------------------------------------------------------------------


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)

    def common(p):
        p.add_argument("--run", required=True)
        p.add_argument("--root", default=str(ps.PAPER1_ROOT))
        p.add_argument("--positives", default=str(pind.POSITIVES))
        p.add_argument("--red-net", default=str(ps.RED_NET))
        p.add_argument("--blue-net", default=str(ps.BLUE_NET))
        p.add_argument("--empty-net", default=str(ps.EMPTY_NET))
        p.add_argument("--edm2", default=str(ps.EDM2_DIR))
        p.add_argument("--centre-maps", default=str(pi.CENTRE_MAPS))
        p.add_argument("--targets", default=str(pind.TARGETS), help="paper1_inductive.py targets: the boundary band's colour masks")
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--width", type=int, default=192)
        return p

    p = common(sub.add_parser("check"))
    p.add_argument("--batch", type=int, default=16, help="the batch of the one update compared (default 16: fits a 12 GB card)")

    p = common(sub.add_parser("train"))
    p.add_argument("--lr", type=float, default=pi.LR)
    p.add_argument("--batch", type=int, default=pi.BATCH)
    p.add_argument("--updates", type=int, default=UPDATES)
    p.add_argument("--val-every", type=int, default=pi.VAL_EVERY)
    p.add_argument("--centre-weight", type=float, default=CENTRE_WEIGHT, help="0: no centre head (ablation)")
    p.add_argument("--boundary-factor", type=float, default=BOUNDARY_FACTOR, help="1: no boundary weighting (ablation)")
    p.add_argument("--ema-decay", type=float, default=EMA_DECAY)
    p.add_argument("--save-every", type=int, default=SAVE_EVERY)
    p.add_argument("--resume-every", type=int, default=RESUME_EVERY)
    p.add_argument("--stop-after-hours", type=float, default=None, help="pause cleanly (exit 75) after this many hours of this job")
    p.add_argument("--stop-at-update", type=int, default=None, help="pause cleanly (exit 75) at this update (the resume smoke)")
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
    args = build_parser().parse_args(sys.argv[1:] if argv is None else list(argv))
    return {"check": cmd_check, "train": cmd_train}[args.stage](args)


if __name__ == "__main__":
    sys.exit(main() or 0)
