#!/usr/bin/env python3
"""Paper 1, queue item P1-az: the object-slot correction (P1-y, paper1_slots.py) trained with the object-centre head added.

One change from P1-y (paper1-p1y-slots: the slot correction at width 192, seed 0, 48,000 updates, the 7,274 equal joint touching
scenes of paper1-pack-joint4-touching/s1, the slot term at weight 0.1): the object-centre head's loss is added to the training loss,
exactly as paper1_interaction.py train --centre-weight 10 adds it to Method A (P1-n, the centre-head correction behind B442):
  a 1 by 1 convolution from delta's last 64 by 64 block (the output of delta.dec[-1], width channels, captured by a forward hook) to
  2 maps, red's and blue's object centres; the term is the mean squared error of the two maps against the scene's centre maps
  (paper1_centre_maps.py's file paper1-pack-joint4-touching/centre-maps.pt: Gaussian bumps of 1.5 pixels, peak 1, at each object's
  visible centre), over pixels and scenes, at every noise level of the batch, times CENTRE_WEIGHT (10).
The head is built after delta (so delta, slot block included, starts with P1-y's weights at the same seed), trained with delta by the
same Adam, saved beside the run as centre-head.pt and in resume.pt, never saved in interaction.pt and never used when sampling.

Everything else is paper1_slots.py's trainer, line for line: the same pack, split, generator draws, slot term, validation loss and
kept-checkpoint rule (lowest validation loss; the centre term is not part of it, as in paper1_interaction.py), resume.pt every 1,000
updates, the cost stop at update 200, the in-training monitor. interaction.pt is written by paper1_slots.save_checkpoint, so
paper1_slots.load_slots, and so paper1_best_sampler.py sample --correction slots --correction-checkpoint <it>, load it unchanged.
The trainer adds the plain W&B title options paper1_interaction.py has (--wandb-title, --wandb-notes, --wandb-tags, --wandb-group).

The identity check (check), in two parts.
  1. One update in this process, on the trainer's first batch at the same seed, cuDNN deterministic: P1-y's lines (paper1_slots
     cmd_train's model, Adam and loss, copied below as p1y_update) against this trainer's own step (train_step, the function the
     trainer calls) with the centre weight at 0. The loss, every gradient of delta's weights and every weight after the Adam step
     must agree within tolerance; P1-y's lines are run twice for the floor. The same step at weight 10 shows the term is live
     (delta's gradients change). This part decides the exit code.
  2. End to end, as a report: P1-y's own trainer, run from the worktree pinned at the commit that trained it (P1Y_CODE), and this
     trainer at weight 0 and at weight 10, each for CHECK_UPDATES (3) updates from a fresh start into scratch folders; the
     interaction-final.pt weights are compared tensor by tensor, with P1-y's trainer run twice. Those subprocesses are not bitwise
     reproducible on the GPU, and Adam's first steps move a weight by about the rate times the sign of its gradient, so a tiny
     gradient difference can show as a whole step; the twice-run spread is the scale to read the others against.

Usage (cluster, through paper1_gpu.sbatch; folders absolute or under /datasets/mmolefe/poe_repair_min/paper1/):
  python paper1_slots_centre.py check --run paper1-p1az-smoke/check --batch 16
  python paper1_slots_centre.py train --run paper1-p1az-slots-centre --positives paper1-pack-joint4-touching/s1 --seed 0 \\
      --updates 48000 --width 192 --gpu-hours-stop 20 --wandb-title "..." --wandb-group "inductive bias"
  python paper1_best_sampler.py sample --correction slots --correction-checkpoint paper1-p1az-slots-centre/interaction.pt ...
"""
import argparse
import json
import math
import os
import subprocess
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
import paper1_slots as psl  # noqa: E402

DEV = ps.DEV
CENTRE_WEIGHT = 10.0          # paper1-methodA-joint4-w192-u48k-centre's --centre-weight
CHECK_UPDATES = 3
P1Y_CODE = Path("/home-mscluster/mmolefe/Playground/PhD/.worktrees/p1y-f1260395/2-classifier-guidance/scripts/paper1")


def centre_head(width):
    """paper1_interaction.cmd_train's head for --centre-weight: a 1 by 1 convolution from width channels to 2 maps."""
    return nn.Conv2d(width, 2, 1)


def train_step(nets, model, head, feats, x0, cb, s, noise, tgt, cmap, aux_weight, centre_weight):
    """One training loss: paper1_slots.cmd_train's lines, plus centre_weight times paper1_interaction's centre term. tgt is the
    batch's slot targets (centres, masks, valid), cmap its centre maps (n, 2, 64, 64), all on the device."""
    s4 = s.view(-1, 1, 1, 1)
    xt = x0 + s4 * noise
    with torch.no_grad():
        d_r, d_b, d_e = pi.expert_guesses(nets, xt, s, *pi.count_labels(cb))
    d_new = pi.combined(d_r, d_b, d_e, model(xt, s, cb, d_r, d_b, d_e))
    logvar = model.logvar(s)
    weighted = (pi.loss_weight(s4) / logvar.exp()) * (d_new - x0) ** 2
    denoising = (weighted + logvar).mean()
    term, nums = psl.slot_term(model.last, cb, *tgt)
    c_term = ((head(feats["h"]) - cmap) ** 2).mean()
    loss = denoising + aux_weight * term + centre_weight * c_term
    return loss, denoising, weighted, nums, c_term


# ---------------------------------------------------------------------------------------------------------------------------------------
# train: paper1_slots.cmd_train with the centre head's lines from paper1_interaction.cmd_train


def cmd_train(args):
    folder = ps.run_dir(args)
    if args.centre_weight < 0:
        raise SystemExit("--centre-weight must be 0 or more")
    pos_dir = pdisc.resolve(args.root, args.positives)
    pics, counts, names = pdisc.load_folder(pos_dir)
    train_idx, val_idx = pi.split_scenes(pics, names)
    if {names[i] for i in train_idx} & {names[i] for i in val_idx}:
        raise SystemExit("scenes on both sides of the split")
    t_c, t_m, t_v = psl.load_targets(pdisc.resolve(args.root, args.targets), names)
    tr_x, tr_c = pics[train_idx], counts[train_idx]
    tr_t = (t_c[train_idx], t_m[train_idx], t_v[train_idx])
    val = pi.validation_set(pics[val_idx], counts[val_idx])
    vt = tuple(t[val_idx].repeat(pi.VAL_DRAWS, *([1] * (t.dim() - 1))) for t in (t_c, t_m, t_v))
    maps, saved_maps = pi.centre_maps([names[i] for i in train_idx], args.centre_maps)
    nets, encoder = ps.load_three(args)

    torch.manual_seed(args.seed)
    model = psl.SlotNet(args.width).to(DEV).train()
    head = centre_head(args.width).to(DEV).train()           # built after delta, so delta starts as P1-y's at the same seed
    feats = {}
    model.dec[-1].register_forward_hook(lambda m, i, o: feats.__setitem__("h", o))
    opt = torch.optim.Adam(list(model.parameters()) + list(head.parameters()), lr=args.lr, betas=pi.BETAS)
    settings = {"positives": args.positives, "positives_count": len(names), "train_scenes": len(train_idx),
                "validation_scenes": len(val_idx), "validation_names": [names[i] for i in val_idx],
                "split_rule": "paper1_interaction.split_scenes, unchanged", "updates": args.updates, "batch": args.batch,
                "lr": args.lr, "betas": list(pi.BETAS), "seed": args.seed, "width": args.width, "groups": pi.GROUPS,
                "P_mean": pi.P_MEAN, "P_std": pi.P_STD, "sigma_data": pi.SIGMA_DATA, "loss_source": pi.LOSS_SOURCE,
                "val_every": args.val_every, "val_draws": pi.VAL_DRAWS, "val_seed": pi.VAL_SEED,
                "delta_weights": pi.weight_count(model), "slot_weights": psl.slot_weight_count(model),
                "method_a_weights_same_width": pi.weight_count(pi.InteractionNet(args.width)),
                "uncertainty_weights": pi.weight_count(model, True) - pi.weight_count(model),
                "slots": {"dim": psl.SLOT_DIM, "heads": psl.SLOT_HEADS, "layers": psl.SLOT_LAYERS, "per_colour": psl.MAX_SLOTS,
                          "grid": psl.GRID, "aux_weight": args.aux_weight, "centre_l1_weight": psl.CENTRE_L1_WEIGHT,
                          "mask_bce_weight": psl.MASK_BCE_WEIGHT,
                          "matching": "per colour, the k active slots against the k renderer objects, lowest total cost over all k! "
                                      "orderings (exact Hungarian)", "targets": args.targets, "hit_pixels": psl.HIT_PIXELS},
                "centre_weight": args.centre_weight, "centre_head_weights": sum(p.numel() for p in head.parameters()),
                "centre_head": f"a 1 by 1 convolution from delta's last 64 by 64 block ({args.width} channels) to 2 maps, red's and "
                               "blue's object centres; trained with delta, saved as centre-head.pt, not saved in interaction.pt, never "
                               "used when sampling",
                "centre_loss": "centre_weight times the mean squared error of the two maps over pixels and scenes, at every noise "
                               "level of the batch, added to the denoising term and the slot term",
                "centre_maps": args.centre_maps, "centre_blob_pixels": saved_maps.get("blob_pixels"),
                "red_net": args.red_net, "blue_net": args.blue_net, "empty_net": args.empty_net}
    resume_path = folder / "resume.pt"
    state = None
    if resume_path.is_file() and not args.fresh:
        state = torch.load(resume_path, map_location="cpu")
        model.load_state_dict(state["model"])
        head.load_state_dict(state["centre_head"])
        opt.load_state_dict(state["opt"])
        print(json.dumps({"resumed_from_update": state["update"], "best_update": state["best"]["update"]}), flush=True)
    print(json.dumps({k: v for k, v in settings.items() if k != "validation_names"}), flush=True)
    wb = None
    if args.wandb:
        try:
            import wandb
            wb = wandb.init(entity=pi.WANDB_ENTITY, project=pi.WANDB_PROJECT, job_type="paper1-slots",
                            id=state.get("wandb_id") if state else None, resume="allow",
                            config={k: v for k, v in settings.items() if k != "validation_names"}, **pi.wandb_labels(args))
            if getattr(args, "wandb_title", None):
                wb.config.update({"code_name": args.run}, allow_val_change=True)
        except Exception as error:
            print(json.dumps({"wandb": f"not logging: {error}"}), flush=True)
    monitor = None
    if args.eval_every > 0:
        import paper1_monitor
        monitor = paper1_monitor.MethodAMonitor(nets, encoder, folder, wb, seeds=args.eval_seeds, split=args.eval_split,
                                                reference=args.eval_reference)
        if state and "monitor" in state and state["monitor"] is not None:
            monitor.seconds, monitor.evaluations = state["monitor"]

    gen = torch.Generator().manual_seed(args.seed)
    if state:
        gen.set_state(state["gen"])
        val_curve, best, losses, slot_log = state["val_curve"], state["best"], state["losses"], state["slot_log"]
        centre_log = state["centre_log"]
        start, rate, elapsed = state["update"] + 1, state["rate"], state["elapsed"]
        resumes = state.get("resumes", 0) + 1
    else:
        val_curve, best, losses, slot_log, centre_log = [], {"update": None, "validation_loss": math.inf}, [], [], []
        start, rate, elapsed, resumes = 1, None, 0.0, 0

    def validate(update):
        model.eval()
        v, sv = psl.validate_all(nets, model, val, vt)
        model.train()
        val_curve.append({"update": update, "validation_loss": round(v, 6), "slots": sv})
        if v < best["validation_loss"]:
            best.update(update=update, validation_loss=v)
            psl.save_checkpoint(folder / "interaction.pt", model, settings, update, v)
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
        loss, denoising, weighted, nums, c_term = train_step(
            nets, model, head, feats, x0, cb, s, noise.to(DEV), tuple(t[idx].to(DEV) for t in tr_t), maps[idx].to(DEV),
            args.aux_weight, args.centre_weight)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(denoising.detach()))
        centre_log.append(float(c_term.detach()))
        slot_log.append([float(weighted.detach().mean()), nums["slot_term"], nums["centre_l1"], nums["mask_bce"],
                         nums["hit_rate"], nums["pixel_error"], nums["reordered_share"]])
        if wb is not None and update % 10 == 0:
            last = np.mean(slot_log[-10:], 0)
            wb.log({"loss": float(np.mean(losses[-10:])), "denoising_weighted_error": last[0], "slot_term": last[1],
                    "slot_term_weighted": args.aux_weight * last[1], "centre_l1": last[2], "mask_bce": last[3],
                    "hit_rate": last[4], "pixel_error": last[5], "reordered_share": last[6],
                    "centre_term": float(np.mean(centre_log[-10:])),
                    "centre_term_weighted": args.centre_weight * float(np.mean(centre_log[-10:]))}, step=update)
        if update % args.print_every == 0:
            last = np.mean(slot_log[-args.print_every:], 0)
            print(json.dumps({"update": update, "denoising_loss": round(float(np.mean(losses[-args.print_every:])), 5),
                              "denoising_weighted_error": round(last[0], 5), "slot_term_x_weight": round(args.aux_weight * last[1], 5),
                              "centre_term_x_weight": round(args.centre_weight * float(np.mean(centre_log[-args.print_every:])), 5),
                              "centre_l1": round(last[2], 5), "mask_bce": round(last[3], 5), "hit_rate": round(last[4], 4),
                              "pixel_error": round(last[5], 3), "reordered_share": round(last[6], 3)}), flush=True)
        if update == pdisc.TIMING_UPDATES and resumes == 0:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            rate = (time.time() - begin) / update
            pdisc.stop_if_over(folder, {"stage": "p1az-slots-centre-train", "seconds_per_update": round(rate, 5),
                                        "hours_per_1000_updates": round(rate * 1000 / 3600, 4), "updates": args.updates,
                                        "already_gpu_hours": 0.0, "other_gpu_hours": 0.0,
                                        "projected_gpu_hours": pdisc.projection(rate, args.updates, 0.0, 0.0),
                                        "peak_gpu_mib": round(torch.cuda.max_memory_allocated() / 2 ** 20)
                                        if torch.cuda.is_available() else None},
                               stop_override=args.gpu_hours_stop)
        if update % args.val_every == 0 or update == args.updates:
            validate(update)
        if monitor is not None and (update % args.eval_every == 0 or update == args.updates):
            monitor.evaluate(model, update)
        if update % args.resume_every == 0 and update < args.updates:
            psl.atomic_save({"model": model.state_dict(), "centre_head": head.state_dict(), "opt": opt.state_dict(),
                             "gen": gen.get_state(), "update": update, "losses": losses, "slot_log": slot_log,
                             "centre_log": centre_log, "val_curve": val_curve, "best": best, "rate": rate,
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
              "centre_curve": [round(float(np.mean(centre_log[i:i + every])), 6) for i in range(0, len(centre_log), every)],
              "validation_curve": val_curve, "validation_loss_plain_sum": val_curve[0]["validation_loss"],
              "best_update": best["update"], "best_validation_loss": round(best["validation_loss"], 6),
              "checkpoint": str(folder / "interaction.pt"), "settings": settings, "device": ps.device_name(),
              "wandb_run": wb.url if wb is not None else None}
    if monitor is not None:
        result["monitor"] = monitor.summary(seconds)
    psl.save_checkpoint(folder / "interaction-final.pt", model, settings, args.updates, val_curve[-1]["validation_loss"])
    torch.save(head.state_dict(), folder / "centre-head.pt")
    (folder / "train.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({k: result[k] for k in ("updates", "seconds", "best_update", "best_validation_loss",
                                             "validation_loss_plain_sum")}), flush=True)
    if wb is not None:
        wb.finish()


# ---------------------------------------------------------------------------------------------------------------------------------------
# check: with the centre weight at 0, this trainer's update equals P1-y's


def cmd_check(args):
    folder = ps.run_dir(args)
    out = {"batch": args.batch, "seed": args.seed, "device": ps.device_name(), "p1y_code": str(P1Y_CODE)}

    # Part 1: one update in this process, P1-y's lines against train_step.
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    pos_dir = pdisc.resolve(args.root, args.positives)
    pics, counts, names = pdisc.load_folder(pos_dir)
    train_idx, _ = pi.split_scenes(pics, names)
    t_c, t_m, t_v = psl.load_targets(pdisc.resolve(args.root, str(psl.TARGETS)), names)
    tr_x, tr_c = pics[train_idx], counts[train_idx]
    tr_t = (t_c[train_idx], t_m[train_idx], t_v[train_idx])
    maps, _ = pi.centre_maps([names[i] for i in train_idx], str(pi.CENTRE_MAPS))
    nets, _ = ps.load_three(args)
    gen = torch.Generator().manual_seed(args.seed)                   # the first update's draws, as both trainers make them
    idx = torch.randint(len(tr_x), (args.batch,), generator=gen)
    sigma = pi.draw_sigma(args.batch, gen)
    noise = torch.randn((args.batch, 3, 64, 64), generator=gen)
    x0, cb, s, nz = tr_x[idx].to(DEV), tr_c[idx].to(DEV), sigma.to(DEV), noise.to(DEV)
    tgt, cmap = tuple(t[idx].to(DEV) for t in tr_t), maps[idx].to(DEV)

    def p1y_update():
        """paper1_slots.cmd_train's lines: SlotNet at the seed, Adam over its weights, the denoising term plus 0.1 times the slot
        term, one step."""
        torch.manual_seed(args.seed)
        model = psl.SlotNet(args.width).to(DEV).train()
        opt = torch.optim.Adam(model.parameters(), lr=pi.LR, betas=pi.BETAS)
        s4 = s.view(-1, 1, 1, 1)
        xt = x0 + s4 * nz
        with torch.no_grad():
            d_r, d_b, d_e = pi.expert_guesses(nets, xt, s, *pi.count_labels(cb))
        d_new = pi.combined(d_r, d_b, d_e, model(xt, s, cb, d_r, d_b, d_e))
        logvar = model.logvar(s)
        weighted = (pi.loss_weight(s4) / logvar.exp()) * (d_new - x0) ** 2
        denoising = (weighted + logvar).mean()
        term, _ = psl.slot_term(model.last, cb, *tgt)
        loss = denoising + psl.AUX_WEIGHT * term
        opt.zero_grad()
        loss.backward()
        grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
        opt.step()
        return float(loss.detach()), grads, {n: p.detach().clone() for n, p in model.named_parameters()}

    def centre_update(w):
        """This trainer's lines: SlotNet at the seed, then the centre head and its hook, Adam over both, train_step, one step."""
        torch.manual_seed(args.seed)
        model = psl.SlotNet(args.width).to(DEV).train()
        head = centre_head(args.width).to(DEV).train()
        feats = {}
        model.dec[-1].register_forward_hook(lambda m, i, o: feats.__setitem__("h", o))
        opt = torch.optim.Adam(list(model.parameters()) + list(head.parameters()), lr=pi.LR, betas=pi.BETAS)
        loss, _, _, _, c_term = train_step(nets, model, head, feats, x0, cb, s, nz, tgt, cmap, psl.AUX_WEIGHT, w)
        opt.zero_grad()
        loss.backward()
        grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
        opt.step()
        return float(loss.detach()), grads, {n: p.detach().clone() for n, p in model.named_parameters()}, float(c_term.detach())

    def compare(a, b):
        (la, ga, aa), (lb, gb, ab) = a[:3], b[:3]
        shared = [k for k in ga if k in gb]
        rel = {k: float((ga[k] - gb[k]).abs().max() / (ga[k].abs().max() + 1e-30)) for k in shared}
        worst = max(rel, key=rel.get)
        return {"loss_first": la, "loss_second": lb, "loss_abs_diff": abs(la - lb),
                "grad_max_abs_diff": max(float((ga[k] - gb[k]).abs().max()) for k in shared),
                "grad_max_rel_diff": rel[worst], "grad_worst_tensor": worst,
                "weights_after_step_max_abs_diff": max(float((aa[k] - ab[k]).abs().max()) for k in aa),
                "tensors_with_grad_compared": len(shared), "grad_tensors_only_in_one": len(set(ga) ^ set(gb))}

    base = p1y_update()
    floor = compare(base, p1y_update())
    off = centre_update(0.0)
    on = centre_update(CENTRE_WEIGHT)
    c_off, c_on = compare(base, off), compare(base, on)
    tol = {"loss_abs_diff": 1e-6, "grad_max_rel_diff": max(1e-5, 10 * floor["grad_max_rel_diff"]),
           "weights_after_step_max_abs_diff": max(1e-6, 10 * floor["weights_after_step_max_abs_diff"])}
    ok = all(c_off[k] <= t for k, t in tol.items()) and c_off["grad_tensors_only_in_one"] == 0
    live = c_on["grad_max_rel_diff"] > 100 * tol["grad_max_rel_diff"]
    out["in_process_one_update"] = {"p1y_lines_run_twice": floor, "centre_weight_0_vs_p1y": c_off,
                                    "centre_weight_10_vs_p1y": c_on, "centre_term_at_this_batch": on[3], "tolerance": tol,
                                    "identical_within_tolerance": ok, "centre_term_moves_gradients": live}
    print(json.dumps({"in_process_one_update": out["in_process_one_update"]}), flush=True)
    del nets
    torch.cuda.empty_cache()

    # Part 2: end to end, P1-y's trainer from its pinned worktree against this trainer, as a report.
    common = ["--positives", args.positives, "--seed", str(args.seed), "--updates", str(CHECK_UPDATES), "--width", str(args.width),
              "--batch", str(args.batch), "--no-wandb", "--eval-every", "0", "--fresh", "--root", args.root]
    runs = {"p1y_a": [str(P1Y_CODE / "paper1_slots.py")], "p1y_b": [str(P1Y_CODE / "paper1_slots.py")],
            "centre_0": [str(HERE / "paper1_slots_centre.py"), "--centre-weight", "0"],
            "centre_10": [str(HERE / "paper1_slots_centre.py"), "--centre-weight", str(CENTRE_WEIGHT)]}
    for name, (script, *extra) in runs.items():
        cmd = [sys.executable, "-W", "ignore", script, "train", "--run", str(folder / name)] + common + extra
        print(json.dumps({"running": name, "cmd": " ".join(cmd)}), flush=True)
        rc = subprocess.run(cmd).returncode
        if rc != 0:
            raise SystemExit(f"{name} exited {rc}")

    def weights(name):
        return torch.load(folder / name / "interaction-final.pt", map_location="cpu")["delta"]

    def compare_files(a, b):
        wa, wb_ = weights(a), weights(b)
        if set(wa) != set(wb_):
            return {"same_tensors": False}
        d = {k: float((wa[k].float() - wb_[k].float()).abs().max()) if wa[k].numel() else 0.0 for k in wa}
        worst = max(d, key=d.get)
        return {"same_tensors": True, "tensors": len(d), "max_abs_diff": d[worst], "worst_tensor": worst}

    def first_losses(name):
        return json.loads((folder / name / "train.json").read_text())["loss_curve"][0]

    out["end_to_end"] = {"updates": CHECK_UPDATES,
                         "what": "interaction-final.pt after the updates from a fresh start, tensor by tensor; read against the "
                                 "spread of P1-y's own trainer run twice (the GPU is not bitwise reproducible here)",
                         "p1y_run_twice": compare_files("p1y_a", "p1y_b"),
                         "centre_weight_0_vs_p1y": compare_files("p1y_a", "centre_0"),
                         "centre_weight_10_vs_p1y": compare_files("p1y_a", "centre_10"),
                         "mean_denoising_loss_over_the_updates": {n: first_losses(n) for n in runs},
                         "centre_term_mean_over_the_updates_weight_10":
                             json.loads((folder / "centre_10" / "train.json").read_text())["centre_curve"][0]}
    out["passed"] = ok and live
    (folder / "check.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({"end_to_end": out["end_to_end"], "passed": out["passed"]}), flush=True)
    return 0 if out["passed"] else 1


# ---------------------------------------------------------------------------------------------------------------------------------------


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)

    p = sub.add_parser("check")
    p.add_argument("--run", required=True)
    p.add_argument("--root", default=str(ps.PAPER1_ROOT))
    p.add_argument("--positives", default=str(ps.PAPER1_ROOT / "paper1-pack-joint4-touching" / "s1"))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--width", type=int, default=192)
    p.add_argument("--batch", type=int, default=16, help="the batch of the updates compared (default 16: fits a 12 GB card)")
    p.add_argument("--red-net", default=str(ps.RED_NET))
    p.add_argument("--blue-net", default=str(ps.BLUE_NET))
    p.add_argument("--empty-net", default=str(ps.EMPTY_NET))
    p.add_argument("--edm2", default=str(ps.EDM2_DIR))

    p = sub.add_parser("train")
    p.add_argument("--run", required=True, help="outputs go to <root>/<run>/")
    p.add_argument("--root", default=str(ps.PAPER1_ROOT))
    p.add_argument("--red-net", default=str(ps.RED_NET))
    p.add_argument("--blue-net", default=str(ps.BLUE_NET))
    p.add_argument("--empty-net", default=str(ps.EMPTY_NET))
    p.add_argument("--edm2", default=str(ps.EDM2_DIR))
    p.add_argument("--batch", type=int, default=pi.BATCH)
    p.add_argument("--positives", required=True)
    p.add_argument("--targets", default=str(psl.TARGETS))
    p.add_argument("--centre-maps", default=str(pi.CENTRE_MAPS))
    p.add_argument("--centre-weight", type=float, default=CENTRE_WEIGHT, help="the centre head's weight (default %(default)s)")
    p.add_argument("--updates", type=int, default=pi.UPDATES)
    p.add_argument("--lr", type=float, default=pi.LR)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--width", type=int, default=pi.WIDTH)
    p.add_argument("--aux-weight", type=float, default=psl.AUX_WEIGHT, help="the slot term's weight (default %(default)s)")
    p.add_argument("--val-every", type=int, default=pi.VAL_EVERY)
    p.add_argument("--print-every", type=int, default=250)
    p.add_argument("--resume-every", type=int, default=psl.RESUME_EVERY)
    p.add_argument("--fresh", action="store_true", help="ignore an existing resume.pt and start from update 0")
    p.add_argument("--stop-after", type=int, default=0, help="test only: stop after this update, as a node failure would")
    p.add_argument("--gpu-hours-stop", type=float, default=None)
    p.add_argument("--no-wandb", dest="wandb", action="store_false")
    p.add_argument("--wandb-title", default=None)
    p.add_argument("--wandb-notes", default=None)
    p.add_argument("--wandb-tags", default=None)
    p.add_argument("--wandb-group", default=None)
    p.add_argument("--eval-every", type=int, default=1000 if os.environ.get("TRAIN_MONITOR") == "1" else 0)
    p.add_argument("--eval-seeds", type=int, default=48)
    p.add_argument("--eval-split", default=str(ps.PAPER1_ROOT / "paper1-first-lone-red" / "split.json"))
    p.add_argument("--eval-reference", default=str(ps.PAPER1_ROOT / "paper1-methodA-joint4-w192-u48k" / "interaction.pt"))
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    return {"check": cmd_check, "train": cmd_train}[args.stage](args)


if __name__ == "__main__":
    sys.exit(main() or 0)
