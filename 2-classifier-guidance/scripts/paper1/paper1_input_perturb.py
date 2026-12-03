#!/usr/bin/env python3
"""Paper 1, P1-bo: the centre-head correction retrained with input perturbation (Ning et al. 2023), resumable.

The design (supervisor page, 2026-12-03 11:08 UTC entry, P1-bo): the centre-head correction retrained with its noisy input perturbed
during training, x_t = x_0 + sigma (eps + gamma xi), gamma = 0.1, everything else as the centre-head run
(paper1-methodA-joint4-w192-u48k-centre: paper1_interaction.py train --centre-weight 10, width 192, batch 64, Adam 2e-4 (0.9, 0.99),
seed 0, the 7,274 equal joint touching scenes, validation every 250 updates, 48,000 updates asked with patience 8,000, no weight
averaging, the in-training monitor every 1,000 updates), then sampled as B442 (its lowest-validation-loss weights, interaction.pt,
twice per step, layout repair at step 14 held 8).

Where xi enters, per the paper (Ning, Sangineto, Porrello, Calderara, Cucchiara, "Input Perturbation Reduces Exposure Bias in
Diffusion Models", ICML 2023, arXiv 2301.11706). Section 5.1, Eq. 6: y_t = sqrt(abar_t) x_0 + sqrt(1 - abar_t) (eps + gamma xi), with
xi a second standard normal drawn apart from eps and gamma constant over t. Algorithm 3, line 5: a gradient step on
|| eps - eps_theta(y_t, t) ||^2. Section 5.2: "we use y_t as the input of the prediction network eps_theta but we keep using eps as
the regression target ... applied to the input but not to the prediction target (eps)". Section 5.2 also names the variant where the
target follows the input's total noise (DDPM-y, Eq. 8) and Appendix A.3 finds it worse than plain DDPM. Section 5.3 fixes gamma = 0.1.

This trainer writes the loss in EDM2's clean-picture form, lambda(sigma) (D - target)^2, where the network's noise guess is
eps_hat = (y - D) / sigma, so lambda(sigma) (D - target)^2 = lambda(sigma) sigma^2 (eps_hat - (y - target) / sigma)^2. The paper's
target eps (xi kept out of it) is therefore the clean-picture target y - sigma eps = x_0 + sigma gamma xi; the target x_0 would ask
eps_hat for eps + gamma xi, which puts xi into the noise target. So:
  --target paper (the default, the run queued): every network reads y = x_0 + sigma (eps + gamma xi) (the three frozen experts and
      delta, since at sampling they all read the same x), and the loss is lambda / exp(u) (D_new - (x_0 + sigma gamma xi))^2 + u,
      which is the paper's || eps - eps_hat ||^2 with EDM2's weighting: xi enters the input only, the noise target stays eps;
  --target x0: the same input with the clean picture x_0 as the target (eps_hat asked for eps + gamma xi): kept so the other reading
      is one flag away; not the paper's method.
At gamma 0 both are the centre-head trainer's loss line for line. The centre term (10 times the squared error of the centre head's two
maps, the head reading delta's last 64 by 64 block on the perturbed input) is unchanged. The validation loss is the base trainer's,
on unperturbed inputs with target x_0 (pi.validation_loss), so the kept checkpoint and the patience stop are judged as the centre-head
run's were.

xi is drawn from its own CPU generator, seeded seed + XI_SEED_OFFSET (5000), one (batch, 3, 64, 64) draw per update after the base
draws, so the positives, sigmas and eps are the same draws as the centre-head run's at the same seed.

This file imports paper1_interaction.py and changes nothing in it: the network, the split, the validation loss, the checkpoint record,
the centre maps and the monitor are its. The update is paper1_interaction.training_loss's lines with y in place of x_t and the
target above.

Resuming, as paper1_combined.py (commit ab678a04). Every --resume-every (1,000) updates <run>/resume.pt is written atomically: delta,
the centre head, the Adam state, the update, the data generator's state, the xi generator's state, torch's CPU and CUDA generator
states, the best validation loss and its update, the validation curve, the loss and centre-term logs, the elapsed training seconds,
the monitor's time and evaluation count, and the W&B run id. A run started with resume.pt present continues from it with the same draws
in the same order as an unbroken run. A run pauses cleanly, writing resume.pt first, after --stop-after-hours of this job, at
--stop-at-update, or on SIGTERM or SIGUSR1, and exits 75. At the last update, or at the patience stop, it writes train.json,
centre-head.pt, interaction-final-raw.pt (the weights at the stop) and done.json and exits 0; a run started when done.json is present
exits 0 at once. So a chain of bigbatch jobs joined by afterany trains to the end, and a job after the chain's last with afterok runs
only when training is done.

The identity check (check): at the same seed on the same first batch, one update of the centre-head trainer's own lines
(paper1_interaction.InteractionNet, the centre head after it, the hook, Adam over both, paper1_interaction.training_loss plus 10 times
the centre term) against one update of this file's update with gamma 0: the loss, every gradient and every weight after the Adam step
must agree within the tolerances below (the base run twice measures the floor). Also reported at gamma 0.1: both targets' losses, and
the perturbed input's noise size, std((y - x_0) / sigma), against sqrt(1 + gamma^2) = 1.005 (the paper's Eq. 7).

read: one or more picture folders on the same cases, each read by both counters, the blob counter (paper1_count_read.count_objects,
the bar's read) and the learned counter (P1-ai, paper1-p1ai-counter/counter.pt, paper1_best_sampler.LearnedCounter), with contact
(paper1_sample.contact); the lines are paper1_p1bh_both_counters.py's, for any folders. Output <run>/both-counters.json and .md.

Usage (cluster; folders absolute or under /datasets/mmolefe/poe_repair_min/paper1/):
  python paper1_input_perturb.py check --run paper1-p1bo-smoke/check --batch 16
  python paper1_input_perturb.py train --run paper1-p1bo-input-perturb --seed 0 --eval-every 1000 --gpu-hours-stop 40 \\
      --stop-after-hours 21 --wandb-group "method improvements" --wandb-title "..."
  python paper1_input_perturb.py read --run paper1-p1bo-input-perturb/screen-both-counters \\
      --folders <rows>,paper1-p1ah-screen-b442/rows --split <split.json> --set tuning --side touching --limit 128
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

DEV = ps.DEV
GAMMA = 0.1                                 # the design's, fixed (the paper's Section 5.3 value)
XI_SEED_OFFSET = 5000                       # xi's own generator is seeded seed + this
UPDATES = 48000                             # the centre-head run's
PATIENCE = 8000                             # the centre-head run's
CENTRE_WEIGHT = 10.0                        # the centre-head run's
WIDTH = 192
POSITIVES = ps.PAPER1_ROOT / "paper1-pack-joint4-touching" / "s1"
RESUME_EVERY = 1000
PAUSED = 75                                 # exit code of a clean stop before the end
TARGETS = ("paper", "x0")


# ---------------------------------------------------------------------------------------------------------------------------------------
# The network, the loss and one update


def build(width):
    """At the current global seed: delta, then the centre head and the hook on delta's last 64 by 64 block, in the base trainer's
    order. Returns (delta, head, features dict)."""
    model = pi.InteractionNet(width).to(DEV).train()
    head = nn.Conv2d(width, 2, 1).to(DEV).train()
    feats = {}
    model.dec[-1].register_forward_hook(lambda m, i, o: feats.__setitem__("h", o))
    return model, head, feats


def perturbed_loss(nets, model, x0, count, sigma, noise, xi, gamma, target="paper"):
    """paper1_interaction.training_loss (the experts branch) with the perturbed input y = x0 + sigma (eps + gamma xi) read by every
    network, and the target x0 + sigma gamma xi (target "paper": the noise target stays eps) or x0 (target "x0"). Written so that
    at gamma 0 every tensor is the base trainer's bit for bit (eps + 0 xi is eps, x0 + sigma 0 xi is x0)."""
    s4 = sigma.view(-1, 1, 1, 1)
    y = x0 + s4 * (noise + gamma * xi)
    with torch.no_grad():
        d_r, d_b, d_e = pi.expert_guesses(nets, y, sigma, *pi.count_labels(count))
    d_new = pi.combined(d_r, d_b, d_e, model(y, sigma, count, d_r, d_b, d_e))
    logvar = model.logvar(sigma)
    tgt = x0 + s4 * (gamma * xi) if target == "paper" else x0
    return ((pi.loss_weight(s4) / logvar.exp()) * (d_new - tgt) ** 2 + logvar).mean()


def full_loss(nets, model, head, feats, x0, count, sigma, noise, xi, gamma, target, maps, centre_weight):
    """perturbed_loss plus centre_weight times the centre term, the base trainer's lines. Returns (loss, centre term)."""
    loss = perturbed_loss(nets, model, x0, count, sigma, noise, xi, gamma, target)
    c_term = ((head(feats["h"]) - maps) ** 2).mean()
    return loss + centre_weight * c_term, float(c_term.detach())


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


def settings_key(args):
    """The settings a resume must share with the run that wrote resume.pt."""
    return {k: getattr(args, k) for k in ("positives", "seed", "width", "batch", "lr", "updates", "patience", "centre_weight",
                                          "gamma", "target", "red_net", "blue_net", "empty_net")}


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

    if args.gamma < 0 or args.centre_weight <= 0 or args.patience < 0:
        raise SystemExit("--gamma must be 0 or more, --centre-weight above 0 (this is the centre-head recipe) and --patience 0 or more")
    pos_dir = pdisc.resolve(args.root, args.positives)
    pics, counts, names = pdisc.load_folder(pos_dir)
    train_idx, val_idx = pi.split_scenes(pics, names)
    shared = {names[i] for i in train_idx} & {names[i] for i in val_idx}
    if shared:
        raise SystemExit(f"{len(shared)} scenes on both sides of the split")
    tr_x, tr_c = pics[train_idx], counts[train_idx]
    val = pi.validation_set(pics[val_idx], counts[val_idx])
    nets, encoder = ps.load_three(args)

    torch.manual_seed(args.seed)
    model, head, feats = build(args.width)
    maps, saved_maps = pi.centre_maps([names[i] for i in train_idx], args.centre_maps)
    opt = torch.optim.Adam(list(model.parameters()) + list(head.parameters()), lr=args.lr, betas=pi.BETAS)
    settings = {"positives": args.positives, "positives_count": len(names), "train_scenes": len(train_idx),
                "validation_scenes": len(val_idx), "validation_names": [names[i] for i in val_idx],
                "split_rule": f"identical pictures grouped; groups in render-index order; every {pi.VAL_NTH}th group (ranks 0, {pi.VAL_NTH}, ...) held out",
                "updates": args.updates, "batch": args.batch, "lr": args.lr, "betas": list(pi.BETAS), "seed": args.seed,
                "width": args.width, "groups": pi.GROUPS, "P_mean": pi.P_MEAN, "P_std": pi.P_STD, "sigma_data": pi.SIGMA_DATA,
                "loss_source": pi.LOSS_SOURCE, "val_every": args.val_every, "val_draws": pi.VAL_DRAWS, "val_seed": pi.VAL_SEED,
                "delta_weights": pi.weight_count(model), "uncertainty_weights": pi.weight_count(model, True) - pi.weight_count(model),
                "red_net": args.red_net, "blue_net": args.blue_net, "empty_net": args.empty_net,
                "recipe": "P1-bo: the centre-head correction trained with input perturbation (Ning et al. 2023)",
                "centre_weight": args.centre_weight,
                "centre_head": (f"a 1 by 1 convolution from delta's last 64 by 64 block ({args.width} channels) to 2 maps, red's and "
                                "blue's object centres; trained with delta, not saved in interaction.pt, never used when sampling"),
                "centre_loss": "centre_weight times the mean squared error of the two maps over pixels and scenes, at every noise "
                               "level of the batch",
                "centre_maps": args.centre_maps, "centre_blob_pixels": saved_maps["blob_pixels"],
                "input_perturbation_gamma": args.gamma, "input_perturbation_target": args.target,
                "input_perturbation_seed": args.seed + XI_SEED_OFFSET,
                "input_perturbation_rule": ("every network (red, blue, empty and delta) reads y = x0 + sigma (eps + gamma xi), xi a "
                                            "second standard normal from its own generator; " +
                                            ("target x0 + sigma gamma xi, which is the paper's noise target eps (Ning et al. 2023, "
                                             "Alg. 3 line 5 and Sec. 5.2): xi in the input only"
                                             if args.target == "paper" else
                                             "target x0 (the noise guess asked for eps + gamma xi; not the paper's method)") +
                                            "; validation unperturbed with target x0, as the centre-head run's"),
                "judged": "interaction.pt: the weights with the lowest validation loss (sampled, as B442's)",
                "resume_every": args.resume_every,
                "patience": args.patience,
                "patience_rule": "training stops at a validation reading that comes this many updates or more after the lowest "
                                 "validation loss so far; the kept checkpoint's rule is unchanged"}
    print(json.dumps({k: v for k, v in settings.items() if k != "validation_names"}), flush=True)

    # ---- state that a resume restores ----
    gen = torch.Generator().manual_seed(args.seed)
    xi_gen = torch.Generator().manual_seed(args.seed + XI_SEED_OFFSET)
    state = {"update": 0, "best": {"update": None, "validation_loss": math.inf}, "val_curve": [], "losses": [], "centre_log": [],
             "train_seconds": 0.0, "monitor_seconds": 0.0, "monitor_evaluations": 0, "wandb_id": None, "segments": [],
             "rate": None, "stopped_at": None}
    resume_path = folder / "resume.pt"
    resumed = resume_path.is_file()
    if resumed:
        r = torch.load(resume_path, map_location="cpu", weights_only=False)
        if r["settings_key"] != settings_key(args):
            raise SystemExit(f"resume.pt was written by a run with other settings: {r['settings_key']} against {settings_key(args)}")
        model.load_state_dict(r["model"])
        head.load_state_dict(r["head"])
        opt.load_state_dict(r["opt"])
        gen.set_state(r["gen"])
        xi_gen.set_state(r["xi_gen"])
        set_rng_state(r["rng"])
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

    best, val_curve, losses, centre_log = state["best"], state["val_curve"], state["losses"], state["centre_log"]

    def validate(update):
        model.eval()
        v = pi.validation_loss(nets, model, val)
        model.train()
        val_curve.append({"update": update, "validation_loss": round(v, 6)})
        if v < best["validation_loss"]:
            best.update(update=update, validation_loss=v)
            pi.save_checkpoint(folder / "interaction.pt", model, settings, update, v)
        print(json.dumps({"update": update, "validation_loss": round(v, 6), "best_update": best["update"]}), flush=True)
        if wb is not None:
            wb.log({"validation_loss": v}, step=update)

    seg_mark = [time.time()]

    def save_resume():
        state["train_seconds"] += time.time() - seg_mark[0]
        seg_mark[0] = time.time()
        if monitor is not None:
            state["monitor_seconds"], state["monitor_evaluations"] = monitor.seconds, monitor.evaluations
        atomic_save({"model": model.state_dict(), "head": head.state_dict(), "opt": opt.state_dict(), "gen": gen.get_state(),
                     "xi_gen": xi_gen.get_state(), "rng": rng_state(), "state": state, "settings_key": settings_key(args)},
                    resume_path)

    if not resumed:
        validate(0)                                          # delta is 0 here: the plain sum's own validation loss
        if monitor is not None:
            monitor.evaluate(model, 0)
    seg_begin, seg_updates, paused = time.time(), 0, None
    already_hours = state["train_seconds"] / 3600
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    for update in range(state["update"] + 1, args.updates + 1):
        idx = torch.randint(len(tr_x), (args.batch,), generator=gen)                 # positives with replacement
        sigma = pi.draw_sigma(args.batch, gen)
        noise = torch.randn((args.batch, 3, 64, 64), generator=gen)
        xi = torch.randn((args.batch, 3, 64, 64), generator=xi_gen)
        loss, c_term = full_loss(nets, model, head, feats, tr_x[idx].to(DEV), tr_c[idx].to(DEV), sigma.to(DEV), noise.to(DEV),
                                 xi.to(DEV), args.gamma, args.target, maps[idx].to(DEV), args.centre_weight)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
        centre_log.append(c_term)
        state["update"] = update
        seg_updates += 1
        if wb is not None and update % 10 == 0:
            wb.log({"loss": float(np.mean(losses[-10:])), "centre_term": float(np.mean(centre_log[-10:]))}, step=update)
        if seg_updates == pdisc.TIMING_UPDATES:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            rate = (time.time() - seg_begin) / seg_updates
            state["rate"] = rate
            pdisc.stop_if_over(folder, {"stage": "p1bo-input-perturb-train", "seconds_per_update": round(rate, 5),
                                        "hours_per_1000_updates": round(rate * 1000 / 3600, 4), "updates": args.updates,
                                        "segment_start_update": update - seg_updates,
                                        "already_gpu_hours": round(already_hours, 3), "other_gpu_hours": 0.0,
                                        "projected_gpu_hours": pdisc.projection(rate, args.updates - update + seg_updates,
                                                                                already_hours, 0.0),
                                        "peak_gpu_mib": (round(torch.cuda.max_memory_allocated() / 2 ** 20)
                                                         if torch.cuda.is_available() else None)},
                               stop_override=args.gpu_hours_stop)
        if update % args.val_every == 0 or update == args.updates:
            validate(update)
        stop_now = (args.patience > 0 and val_curve[-1]["update"] == update and best["update"] is not None
                    and update - best["update"] >= args.patience)
        if monitor is not None and (update % args.eval_every == 0 or update == args.updates or stop_now):
            monitor.evaluate(model, update)
        if update % 1000 == 0 or update <= 3:
            print(json.dumps({"update": update, "loss": round(losses[-1], 6),
                              "centre_term": round(float(np.mean(centre_log[-50:])), 6)}), flush=True)
        if stop_now:                                         # patience: no new lowest validation loss for that many updates
            state["stopped_at"] = update
            print(json.dumps({"stopped_early_at": update, "best_update": best["update"], "patience": args.patience}), flush=True)
            break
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
    state["segments"][-1].update(end_update=state["update"])
    stopped_at = state["stopped_at"]
    result = {"updates": stopped_at if stopped_at is not None else args.updates, "updates_asked": args.updates,
              "stopped_early_at": stopped_at, "seconds": round(seconds, 1),
              "seconds_per_update_first_200_last_segment": state["rate"], "segments": state["segments"],
              "peak_gpu_mib_last_segment": round(torch.cuda.max_memory_allocated() / 2 ** 20) if torch.cuda.is_available() else None,
              "loss_curve_every": every,
              "loss_curve": [round(float(np.mean(losses[i:i + every])), 6) for i in range(0, len(losses), every)],
              "validation_curve": val_curve, "validation_loss_plain_sum": val_curve[0]["validation_loss"],
              "best_update": best["update"], "best_validation_loss": round(best["validation_loss"], 6),
              "checkpoint": str(folder / "interaction.pt"), "settings": settings, "device": ps.device_name(),
              "wandb_run": wb.url if wb is not None else None,
              "centre_curve": [round(float(np.mean(centre_log[i:i + every])), 6) for i in range(0, len(centre_log), every)]}
    if monitor is not None:
        result["monitor"] = monitor.summary(seconds)
    torch.save(head.state_dict(), folder / "centre-head.pt")
    pi.save_checkpoint(folder / "interaction-final-raw.pt", model, settings, state["update"], None)
    result["final_raw_checkpoint"] = str(folder / "interaction-final-raw.pt")
    (folder / "train.json").write_text(json.dumps(result, indent=1) + "\n")
    (folder / "done.json").write_text(json.dumps({"updates": result["updates"], "stopped_early_at": stopped_at,
                                                  "best_update": best["update"], "segments": len(state["segments"]),
                                                  "checkpoint": result["checkpoint"],
                                                  "finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, indent=1) + "\n")
    print(json.dumps({k: result[k] for k in ("updates", "seconds", "best_update", "best_validation_loss", "validation_loss_plain_sum")}),
          flush=True)
    if wb is not None:
        wb.finish()
    return 0


# ---------------------------------------------------------------------------------------------------------------------------------------
# check: one update at gamma 0 equals the centre-head trainer's update


def cmd_check(args):
    folder = ps.run_dir(args)
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    pos_dir = pdisc.resolve(args.root, args.positives)
    pics, counts, names = pdisc.load_folder(pos_dir)
    train_idx, _ = pi.split_scenes(pics, names)
    tr_x, tr_c = pics[train_idx], counts[train_idx]
    nets, _ = ps.load_three(args)
    maps, _ = pi.centre_maps([names[i] for i in train_idx], args.centre_maps)
    gen = torch.Generator().manual_seed(args.seed)                   # the first update's draws, as both trainers make them
    idx = torch.randint(len(tr_x), (args.batch,), generator=gen)
    sigma = pi.draw_sigma(args.batch, gen)
    noise = torch.randn((args.batch, 3, 64, 64), generator=gen)
    xi = torch.randn((args.batch, 3, 64, 64), generator=torch.Generator().manual_seed(args.seed + XI_SEED_OFFSET))
    x0, cb, sg, nz, xv, mp = (tr_x[idx].to(DEV), tr_c[idx].to(DEV), sigma.to(DEV), noise.to(DEV), xi.to(DEV), maps[idx].to(DEV))

    def grads_of(model, head):
        return {**{f"delta.{n}": p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None},
                **{f"centre.{n}": p.grad.detach().clone() for n, p in head.named_parameters()}}

    def weights_of(model, head):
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
        grads = grads_of(model, head)
        opt.step()
        return float(loss.detach()), grads, weights_of(model, head)

    def this_update(gamma, target):
        """This file's lines: build, Adam over delta and the head, full_loss, the step."""
        torch.manual_seed(args.seed)
        model, head, feats = build(args.width)
        opt = torch.optim.Adam(list(model.parameters()) + list(head.parameters()), lr=pi.LR, betas=pi.BETAS)
        loss, _ = full_loss(nets, model, head, feats, x0, cb, sg, nz, xv, gamma, target, mp, CENTRE_WEIGHT)
        opt.zero_grad()
        loss.backward()
        grads = grads_of(model, head)
        opt.step()
        return float(loss.detach()), grads, weights_of(model, head)

    def compare(a, b):
        la, ga, wa = a
        lb, gb, wb_ = b
        shared = [k for k in ga if k in gb]
        missing = [k for k in ga if k not in gb]
        return {"loss_base": la, "loss_this": lb, "loss_abs_diff": abs(la - lb),
                "grad_max_abs_diff": max(float((ga[k] - gb[k]).abs().max()) for k in shared),
                "grad_max_rel_diff": max(float((ga[k] - gb[k]).abs().max() / (ga[k].abs().max() + 1e-30)) for k in shared),
                "weights_after_step_max_abs_diff": max(float((wa[k] - wb_[k]).abs().max()) for k in shared),
                "shared_tensors": len(shared), "base_tensors_missing": len(missing)}

    tol = {"loss_abs_diff": 1e-6, "grad_max_rel_diff": 1e-5, "weights_after_step_max_abs_diff": 1e-6}
    base = base_update()
    floor = compare(base, base_update())
    zero = {t: compare(base, this_update(0.0, t)) for t in TARGETS}
    ok = all(all(c[k] <= v for k, v in tol.items()) and c["base_tensors_missing"] == 0 for c in zero.values())
    on = {t: this_update(GAMMA, t)[0] for t in TARGETS}
    y_noise = ((x0 + sg.view(-1, 1, 1, 1) * (nz + GAMMA * xv)) - x0) / sg.view(-1, 1, 1, 1)
    out = {"batch": args.batch, "seed": args.seed, "device": ps.device_name(), "tolerance": tol,
           "base_run_twice": floor,
           "gamma_0_vs_base": {f"target {t}": c for t, c in zero.items()},
           "identical_within_tolerance": ok,
           f"gamma_{GAMMA}_loss": {f"target {t}": v for t, v in on.items()},
           f"gamma_{GAMMA}_input_noise_std": float(y_noise.std()), "eps_std": float(nz.std()),
           "expected_ratio_sqrt_1_plus_gamma_sq": math.sqrt(1 + GAMMA ** 2),
           "measured_ratio": float(y_noise.std() / nz.std())}
    (folder / "check.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out), flush=True)
    return 0 if ok else 1


# ---------------------------------------------------------------------------------------------------------------------------------------
# read: picture folders by both counters (paper1_p1bh_both_counters.py's lines, for any folders)


def cmd_read(args):
    import paper1_count_read as pcr
    import paper1_best_sampler as pbs
    folder = ps.run_dir(args)
    empty = ps.load_mean_empty(args.mean_empty)
    counter = pbs.LearnedCounter(args.counter)
    out = {"counters": {"blob": "paper1_count_read.count_objects (the bar's read)", "learned": args.counter},
           "seed_choice": {"split": args.split, "set": args.set, "side": args.side, "limit": args.limit, "seeds": args.seeds},
           "folders": {}}
    for f in args.folders.split(","):
        pf = pdisc.resolve(args.root, f)
        row = {}
        for k in ps.parse_counts(args.counts):
            seeds = ps.seeds_for(args, k)
            pics = ps.load_pictures(pf / f"count-{k}", seeds)
            br, bb = pcr.count_objects(pics, empty)
            lr, lb = counter.counts(pics.numpy())
            con = ps.contact(pics, empty).tolist()
            row[f"count-{k}"] = {"seeds": len(seeds),
                                 "blob_counts_right": sum(r == k and b == k for r, b in zip(br, bb)),
                                 "learned_counts_right": sum(r == k and b == k for r, b in zip(lr, lb)),
                                 "blob_too_many": sum(r > k or b > k for r, b in zip(br, bb)),
                                 "learned_too_many": sum(r > k or b > k for r, b in zip(lr, lb)),
                                 "contact": sum(map(bool, con))}
        row["pooled"] = {key: sum(row[f"count-{k}"][key] for k in ps.parse_counts(args.counts)) for key in row[next(iter(row))]}
        out["folders"][str(pf)] = row
        print(json.dumps({str(pf): row["pooled"]}), flush=True)
    (folder / "both-counters.json").write_text(json.dumps(out, indent=1) + "\n")
    md = ["| Pictures | cases | counts right, blob (the bar's read) | counts right, learned | a colour too many, blob "
          "| a colour too many, learned | red meets blue |", "|---|---:|---:|---:|---:|---:|---:|"]
    for name, row in out["folders"].items():
        p = row["pooled"]
        md.append(f"| {name} | {p['seeds']} | {p['blob_counts_right']} | {p['learned_counts_right']} | {p['blob_too_many']} "
                  f"| {p['learned_too_many']} | {p['contact']} |")
    (folder / "both-counters.md").write_text("\n".join(md) + "\n")
    print("\n".join(md), flush=True)
    return 0


# ---------------------------------------------------------------------------------------------------------------------------------------


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)

    def common(p):
        p.add_argument("--run", required=True)
        p.add_argument("--root", default=str(ps.PAPER1_ROOT))
        p.add_argument("--positives", default=str(POSITIVES))
        p.add_argument("--red-net", default=str(ps.RED_NET))
        p.add_argument("--blue-net", default=str(ps.BLUE_NET))
        p.add_argument("--empty-net", default=str(ps.EMPTY_NET))
        p.add_argument("--edm2", default=str(ps.EDM2_DIR))
        p.add_argument("--centre-maps", default=str(pi.CENTRE_MAPS))
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--width", type=int, default=WIDTH)
        return p

    p = common(sub.add_parser("check"))
    p.add_argument("--batch", type=int, default=16, help="the batch of the one update compared (default 16: fits a 12 GB card)")

    p = common(sub.add_parser("train"))
    p.add_argument("--gamma", type=float, default=GAMMA, help="the input perturbation's size (the design's 0.1; 0 is the base run)")
    p.add_argument("--target", choices=TARGETS, default="paper",
                   help="paper: target x0 + sigma gamma xi, the paper's noise target eps; x0: the clean picture (not the paper's)")
    p.add_argument("--lr", type=float, default=pi.LR)
    p.add_argument("--batch", type=int, default=pi.BATCH)
    p.add_argument("--updates", type=int, default=UPDATES)
    p.add_argument("--patience", type=int, default=PATIENCE)
    p.add_argument("--val-every", type=int, default=pi.VAL_EVERY)
    p.add_argument("--centre-weight", type=float, default=CENTRE_WEIGHT)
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

    p = sub.add_parser("read")
    p.add_argument("--run", required=True)
    p.add_argument("--root", default=str(ps.PAPER1_ROOT))
    p.add_argument("--folders", required=True, help="comma-separated picture folders holding count-<k>/<seed:06d>.png")
    p.add_argument("--counts", default="1,2,3")
    p.add_argument("--seeds", help="seed ranges; or choose them from a split file below")
    p.add_argument("--split")
    p.add_argument("--set", choices=ps.SEED_SETS)
    p.add_argument("--side", choices=["touching", "apart"], default="touching")
    p.add_argument("--limit", type=int)
    p.add_argument("--mean-empty", default=str(ps.PAPER1_ROOT / "paper1-first-lone-red" / "mean-empty.pt"))
    p.add_argument("--counter", default=str(ps.PAPER1_ROOT / "paper1-p1ai-counter" / "counter.pt"))
    return ap


def main(argv=None):
    args = build_parser().parse_args(sys.argv[1:] if argv is None else list(argv))
    return {"check": cmd_check, "train": cmd_train, "read": cmd_read}[args.stage](args)


if __name__ == "__main__":
    sys.exit(main() or 0)
