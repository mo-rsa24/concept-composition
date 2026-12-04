#!/usr/bin/env python3
"""Paper 1, queue items P1-bz (rollout training), P1-ca (trained to be right after two applications) and their shared control P1-cb
(supervisor page, 2026-12-04 02:50 UTC; bars and predictions there). Three fine-tunings of the centre-head correction delta.

Every run starts from paper1-methodA-joint4-w192-u48k-centre/interaction.pt (B442's correction, kept at update 21,750, validation
loss 0.025149) and that run's centre-head.pt, and trains on the same 6,546 joint scenes with the same 728 held out
(paper1_interaction.split_scenes on paper1-pack-joint4-touching/s1; the held-out names are checked against the centre run's
train.json). Batch 64, Adam at 2e-4 with EDM2's betas (0.9, 0.99) and a fresh optimiser state (the centre run saved none), seed 0,
centre weight 10, the three experts frozen, the same number of updates for all three. This file imports paper1_interaction.py,
paper1_sample.py and paper1_disc.py and changes none of them.

The centre head. centre-head.pt was written at the centre run's last update (29,750, paper1_interaction.cmd_train saves it after the
loop), not at the kept update 21,750; it is the only head that run saved, so all three runs start from it. As in the centre run it is
a 1 by 1 convolution from delta's last 64 by 64 block to red's and blue's centre maps (paper1-pack-joint4-touching/centre-maps.pt),
and the centre term is 10 times its mean squared error, read on delta's first application of the update's training forward.

The data draws. Each update draws, from one CPU generator seeded --seed, the scene indices, the noise levels sigma = exp(-0.8 + 1.6
n) and the noise, in paper1_interaction.cmd_train's order, so the 64 scenes, sigmas and noise of update u are the same in all three
runs. P1-bz draws its rollout starts and depths from its own generator (seed + ROLLOUT_SEED_OFFSET).

--variant control (P1-cb). paper1_interaction.training_loss (EDM2's lambda(sigma) / exp(u(sigma)) * (D_new - x0)^2 + u(sigma)) plus
  the centre term: the centre run's loss, continued.

--variant rollout (P1-bz). The first half of the batch (32) is trained exactly as the control. The second half (32) are rollout
  states: for each, a depth n uniform on 1 to 4 and a start step i_a uniform on 0 to 31 - n of the sampler's 32-step schedule
  (paper1_sample.sigmas), so the end step i_b = i_a + n is a later schedule step with sigma above 0. The real scene is noised to
  sigma_a = t[i_a] with the update's fresh noise; the composed sampler's Heun steps (paper1_sample.heun's arithmetic) run from i_a to
  i_b with the three experts plus the current delta applied twice per evaluation, exactly as paper1_interaction.interaction_denoiser
  with applications=2 forms it, with no gradient and the delta weights as they are at that update; delta is then trained at
  (x_b, sigma_b) to predict the same real scene with the standard loss's weighting at sigma_b (lambda(sigma_b) / exp(u(sigma_b)),
  plus u(sigma_b)), one application, as the standard half. The centre term covers all 64. Per update, updates.jsonl records the mean
  rollout depth, the standard half's loss, the rollout half's loss and the rollout half's loss per depth. With depth 0 a rollout
  state is the standard state x0 + sigma_a noise (check 2).

--variant k2 (P1-ca, Correction Training's K_train = 2). The loss is the mean of the standard loss on the one-pass guess
  D1 = plain + delta(x, sigma, k, D_red, D_blue, D_empty) and on the guess after the second application
  D2 = D1 + delta(x, sigma, k, D_red + c1/2, D_blue + c1/2, D_empty), c1 = D1 - plain, as interaction_denoiser computes it (check
  3), equally weighted, with gradients through both applications. The centre term reads the first application.

Validation (every 250 updates, at update 0 and at the last): paper1_interaction.validation_loss (one application, the centre run's
reading, so update 0 must give 0.025149; check 1) and the same weighted error on the twice-applied guess. interaction.pt keeps the
lowest one-application validation loss (the centre run's rule); interaction-final.pt holds the weights at the last update and is
what the screen samples with, for all three runs, since the trained losses of P1-bz and P1-ca are not the one-application
validation loss. centre-head-final.pt is the head at the last update.

Memory: --micro-batches auto (the default) runs each update as one batch and, on an out-of-memory error, repeats the same update's
draws split into 2 (then 4, 8) chunks with the gradients added: the same arithmetic up to float order. The number used is recorded.

Resuming: resume.pt (weights, head, optimiser, both generators, curves, the W&B id) is rewritten every --resume-every updates and at
--stop-at (which then exits, for the resume check); train --resume continues from it, and updates.jsonl is cut back to its update.

Other subcommands:
  checks    checks 1 to 3 on a GPU (the zero-update runs' validation losses against 0.025149, P1-bz's depth-0 rollout loss against
            paper1_interaction.training_loss, the lockstep rollout against paper1_sample.heun steps with interaction_denoiser, and
            the twice-applied guess against interaction_denoiser applications=2); writes <run>/checks.json, exits 1 on a failure.
  compare   check 4: a straight smoke run against one stopped and resumed (identical draws, final weights, losses).
  plan      the update count, the same for all three: from the smoke runs' measured seconds per update (updates 11 to 50) plus
            their validation and evaluation time, the largest multiple of 250 updates the slowest variant fits in the budget times
            SAFETY; writes plan.json. With --timing (a 200-update control run on a GPU that is not a 3090) the budget is the
            registered 12 GPU-hours on a 3090 times the measured ratio of that run's seconds per update to the same training's on
            a 3090 (REFERENCE_3090, the centre-head trainings P1-am seeds 1 and 2); plan.json also carries each variant's split
            and the converted stop, which train reads.
  split-check, split-compare   update 1 split into the chunks a GPU needs against the same update unsplit (--micro 1 --cpu).

One-day parts (the batch partition's limit): train --part-hours H saves resume.pt and exits 0 after H hours; the next part, chained
afterany, continues it with --resume; a part started after the run finished exits at once.

Outputs in /datasets/mmolefe/poe_repair_min/paper1/<run>/: interaction.pt, interaction-final.pt, centre-head-final.pt, train.json,
updates.jsonl, resume.pt, projection.jsonl, monitor/ (the in-training evaluation under TRAIN_MONITOR=1).

Usage (through paper1_gpu.sbatch; launch_p1bz_p1ca_p1cb.sh holds the real lines):
  python paper1_rollout_train.py train --run paper1-p1bz-rollout --variant rollout --updates-from paper1-p1bz-ca-cb-prep/plan.json
"""
import os
import sys

if "--cpu" in sys.argv:                               # split-check --cpu: the unsplit reference update on the CPU
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import json
import math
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
ROOT = ps.PAPER1_ROOT
PROCESS_BEGIN = time.time()
START = ROOT / "paper1-methodA-joint4-w192-u48k-centre"
START_VALIDATION_LOSS = 0.025149                  # the centre run's train.json best_validation_loss (update 21,750)
POSITIVES = ROOT / "paper1-pack-joint4-touching" / "s1"
VARIANTS = ("control", "rollout", "k2")
CODES = {"control": "P1-cb", "rollout": "P1-bz", "k2": "P1-ca"}
ROLLOUT_MAX_DEPTH = 4
ROLLOUT_SEED_OFFSET = 5000                         # P1-bz's start and depth draws; paper1_interaction uses 1000, 3000 and 4000
APPLICATIONS = 2                                   # the composed sampler's delta applications per evaluation (B442)
CENTRE_WEIGHT = 10.0
RESUME_EVERY = 500
SAFETY = 0.92                                      # plan: the share of the GPU-hour budget given to updates, validation, evaluation
STARTUP_SECONDS = 300                              # plan: loading the experts, the scenes and the monitor's reference
TOL_VALIDATION = 1e-3                              # check 1: relative difference from 0.025149 (another GPU, TF32 convolutions)
TOL_EXACT = 1e-5                                   # checks 2 and 3: same code on one GPU
TOL_ROLLOUT = 1e-3                                 # check 2b: batch-size-dependent convolution algorithms over up to 8 evaluations


# ---------------------------------------------------------------------------------------------------------------------------------------
# The starting point and the data


def load_start(folder=START):
    """delta (trainable, train mode) and the centre head from the centre run, with the start's record."""
    ckpt = torch.load(Path(folder) / "interaction.pt", map_location="cpu")
    for key in ("attention16", "two_count", "delta_inputs"):
        if ckpt.get(key):
            raise SystemExit(f"the start checkpoint has {key}; this file trains Method A's delta only")
    model = pi.InteractionNet(ckpt["width"], ckpt.get("groups", pi.GROUPS))
    model.load_state_dict(ckpt["delta"])
    head = nn.Conv2d(ckpt["width"], 2, 1)
    head.load_state_dict(torch.load(Path(folder) / "centre-head.pt", map_location="cpu"))
    record = {k: v for k, v in ckpt.items() if k not in ("delta", "settings")}
    return model.to(DEV).train(), head.to(DEV).train(), record


def load_data(positives=POSITIVES, start=START):
    """The training scenes, the validation set and the centre maps, split as the centre run split them."""
    pics, counts, names = pdisc.load_folder(positives)
    train_idx, val_idx = pi.split_scenes(pics, names)
    recorded = json.loads((Path(start) / "train.json").read_text())["settings"]
    if [names[i] for i in val_idx] != recorded["validation_names"] or len(train_idx) != recorded["train_scenes"]:
        raise SystemExit("the split differs from the centre run's recorded split")
    maps, saved = pi.centre_maps([names[i] for i in train_idx], recorded["centre_maps"])
    val = pi.validation_set(pics[val_idx], counts[val_idx])
    return pics[train_idx], counts[train_idx], maps, val, {"train_scenes": len(train_idx), "validation_scenes": len(val_idx),
                                                           "centre_maps": recorded["centre_maps"],
                                                           "centre_maps_mask_check": len(saved["mask_check"]["mismatched"])}


def draw_update(gen, rgen, n_train, batch, variant):
    """One update's draws: scene indices, sigmas and noise in cmd_train's order; P1-bz's starts and depths for the second half."""
    idx = torch.randint(n_train, (batch,), generator=gen)
    sigma = pi.draw_sigma(batch, gen)
    noise = torch.randn((batch, 3, 64, 64), generator=gen)
    start = depth = None
    if variant == "rollout":
        half = batch // 2
        depth = torch.randint(1, ROLLOUT_MAX_DEPTH + 1, (half,), generator=rgen)
        start = (torch.rand(half, generator=rgen) * (ps.STEPS - depth).float()).floor().long()
    return idx, sigma, noise, start, depth


# ---------------------------------------------------------------------------------------------------------------------------------------
# The composed denoiser, the rollout and the losses


def composed(nets, model, x, sv, count, applications=APPLICATIONS, feats=None):
    """interaction_denoiser's D_new with per-example sigmas sv (n,) and counts count (n,): the experts without gradients, delta
    applied `applications` times (each further pass reads the red and blue guesses shifted by half the correction so far). Returns
    the guess after each application and delta's last-block features from the first application (when feats is the hook's dict)."""
    with torch.no_grad():
        d_r, d_b, d_e = pi.expert_guesses(nets, x, sv, *pi.count_labels(count))
    d = pi.combined(d_r, d_b, d_e, model(x, sv, count, d_r, d_b, d_e))
    h1 = feats.get("h") if feats is not None else None
    guesses = [d]
    if applications > 1:
        plain = pi.combined(d_r, d_b, d_e)
        for _ in range(applications - 1):
            half = (d - plain) / 2
            d = d + 1.0 * model(x, sv, count, d_r + half, d_b + half, d_e)
            guesses.append(d)
    return guesses, h1


@torch.no_grad()
def rollout(nets, model, x0, count, noise, start, depth, t):
    """The real scenes noised to t[start] with `noise`, then `depth` Heun steps of the composed sampler (paper1_sample.heun's
    arithmetic, delta applied twice per evaluation), each example on its own steps, run in lockstep. Returns (x_b, sigma_b)."""
    if int((start + depth).max()) > ps.STEPS - 1:
        raise ValueError("a rollout would end at sigma 0")
    x = x0 + t[start].view(-1, 1, 1, 1) * noise
    for j in range(int(depth.max()) if len(depth) else 0):
        act = (depth > j).nonzero().squeeze(1)
        i = start[act] + j
        t_cur, t_next = t[i], t[i + 1]
        tc, tn = t_cur.view(-1, 1, 1, 1), t_next.view(-1, 1, 1, 1)
        xa, ca = x[act], count[act]
        d_cur = (xa - composed(nets, model, xa, t_cur, ca)[0][-1]) / tc
        x_next = xa + (tn - tc) * d_cur
        d_eval = composed(nets, model, x_next, t_next, ca)[0][-1]       # i < STEPS - 1 always: i_b is at most step 31
        x_next = xa + (tn - tc) * 0.5 * (d_cur + (x_next - d_eval) / tn)
        x[act] = x_next
    return x, t[start + depth]


def example_loss(model, d, x0, sigma):
    """The standard loss per example: mean over pixels of lambda(sigma) / exp(u(sigma)) (d - x0)^2 + u(sigma)."""
    s4 = sigma.view(-1, 1, 1, 1)
    logvar = model.logvar(sigma)
    return ((pi.loss_weight(s4) / logvar.exp()) * (d - x0) ** 2 + logvar).mean((1, 2, 3))


def centre_term(head, h, maps):
    return ((head(h) - maps) ** 2).mean()


def chunk_loss(variant, nets, model, head, feats, x0, count, sigma, noise, maps, states=None):
    """One chunk's training loss and its logged parts. states: P1-bz's (x, sigma) for the chunk's examples (standard examples carry
    x0 + sigma noise), or None for the control and P1-ca."""
    if variant == "control":
        loss = pi.training_loss(nets, model, x0, count, sigma, noise)
        c = centre_term(head, feats["h"], maps)
        return loss + CENTRE_WEIGHT * c, {"denoising": float(loss.detach()), "centre": float(c.detach())}
    if variant == "rollout":
        xt, st = states
        (d,), h1 = composed(nets, model, xt, st, count, applications=1, feats=feats)
        per = example_loss(model, d, x0, st)
        c = centre_term(head, h1, maps)
        return per.mean() + CENTRE_WEIGHT * c, {"denoising": float(per.mean().detach()), "centre": float(c.detach()),
                                                "per_example": per.detach()}
    xt = x0 + sigma.view(-1, 1, 1, 1) * noise
    (d1, d2), h1 = composed(nets, model, xt, sigma, count, applications=2, feats=feats)
    l1, l2 = example_loss(model, d1, x0, sigma).mean(), example_loss(model, d2, x0, sigma).mean()
    c = centre_term(head, h1, maps)
    loss = (l1 + l2) / 2
    return loss + CENTRE_WEIGHT * c, {"denoising": float(loss.detach()), "centre": float(c.detach()),
                                      "one_pass": float(l1.detach()), "two_pass": float(l2.detach())}


@torch.no_grad()
def validation_loss_twice(nets, model, val, batch=128):
    """paper1_interaction.validation_loss's weighted error on the twice-applied guess."""
    x0, counts, sigma, noise = val
    total, n = 0.0, 0
    for i in range(0, len(x0), batch):
        xb, cb, sb = x0[i:i + batch].to(DEV), counts[i:i + batch].to(DEV), sigma[i:i + batch].to(DEV)
        xt = xb + sb.view(-1, 1, 1, 1) * noise[i:i + batch].to(DEV)
        d = composed(nets, model, xt, sb, cb)[0][-1]
        total += float((pi.loss_weight(sb.view(-1, 1, 1, 1)) * (d - xb) ** 2).sum())
        n += xb.numel()
    return total / max(1, n)


def hook(model):
    feats = {}
    model.dec[-1].register_forward_hook(lambda m, i, o: feats.__setitem__("h", o))
    return feats


# ---------------------------------------------------------------------------------------------------------------------------------------
# train


def cmd_train(args):
    folder = ps.run_dir(args)
    if args.resume and (folder / "train.json").exists():
        print(json.dumps({"finished": str(folder / "train.json"), "note": "already trained; nothing run"}), flush=True)
        return
    plan = None
    if args.updates_from:
        plan = json.loads(pdisc.resolve(args.root, args.updates_from).read_text())
        args.updates = int(plan["updates"])
        if args.gpu_hours_stop is None and "gpu_hours_stop" in plan:
            args.gpu_hours_stop = float(plan["gpu_hours_stop"])
        if args.micro_batches == "auto" and plan.get("per_variant", {}).get(args.variant, {}).get("micro_batches"):
            args.micro_start = int(plan["per_variant"][args.variant]["micro_batches"])
    if args.gpu_hours_stop is None:
        args.gpu_hours_stop = 12.0
    if args.updates is None or args.updates < 0:
        raise SystemExit("give --updates N (0 or more) or --updates-from plan.json")
    start_dir = pdisc.resolve(args.root, args.start)
    tr_x, tr_c, maps, val, data_record = load_data(pdisc.resolve(args.root, args.positives), start_dir)
    nets, encoder = ps.load_three(args)
    model, head, start_record = load_start(start_dir)
    feats = hook(model)
    opt = torch.optim.Adam(list(model.parameters()) + list(head.parameters()), lr=args.lr, betas=pi.BETAS)
    t = ps.sigmas()
    settings = {"code": CODES[args.variant], "variant": args.variant, "start": str(start_dir), "start_update": start_record["update"],
                "start_validation_loss_recorded": START_VALIDATION_LOSS,
                "start_centre_head": str(start_dir / "centre-head.pt") + " (written at the centre run's last update, 29,750)",
                "positives": str(args.positives), **data_record, "updates": args.updates, "batch": args.batch, "lr": args.lr,
                "betas": list(pi.BETAS), "optimiser_state": "fresh (the centre run saved none)", "seed": args.seed,
                "centre_weight": CENTRE_WEIGHT, "width": model.width, "P_mean": pi.P_MEAN, "P_std": pi.P_STD,
                "sigma_data": pi.SIGMA_DATA, "val_every": args.val_every, "red_net": args.red_net, "blue_net": args.blue_net,
                "empty_net": args.empty_net, "checkpoint_screened": "interaction-final.pt (the weights at the last update)",
                "checkpoint_kept_rule": "interaction.pt: lowest one-application validation loss (the centre run's rule)"}
    if args.variant == "rollout":
        settings.update({"rollout_share": "the second half of each batch (batch // 2 examples)", "rollout_depths": [1, ROLLOUT_MAX_DEPTH],
                         "rollout_start_rule": "start step uniform on 0 to 31 - depth of paper1_sample.sigmas' 32 steps",
                         "rollout_applications": APPLICATIONS, "rollout_seed": args.seed + ROLLOUT_SEED_OFFSET,
                         "rollout_sampler": "paper1_sample.heun's Heun steps, delta as at that update, no gradient"})
    if args.variant == "k2":
        settings.update({"k_train": 2, "k_train_rule": "mean of the standard loss on the one-pass guess and on the guess after the "
                                                       "second application; gradients through both; centre term on the first"})
    gen = torch.Generator().manual_seed(args.seed)
    rgen = torch.Generator().manual_seed(args.seed + ROLLOUT_SEED_OFFSET)
    state = {"update": 0, "seconds": 0.0, "losses": [], "centre": [], "val_curve": [], "best": {"update": None, "validation_loss": math.inf},
             "micro": (getattr(args, "micro_start", None) if args.micro_batches == "auto" else int(args.micro_batches)), "wandb_id": None, "extra": [],
             "val_seconds": 0.0, "eval_seconds": 0.0, "evaluations": 0}
    resume_path = folder / "resume.pt"
    resumed = False
    if args.resume and resume_path.exists():
        saved = torch.load(resume_path, map_location="cpu", weights_only=False)
        if saved["variant"] != args.variant or saved["updates"] != args.updates:
            raise SystemExit(f"resume.pt is for {saved['variant']} with {saved['updates']} updates, not {args.variant} with {args.updates}")
        model.load_state_dict(saved["model"])
        head.load_state_dict(saved["head"])
        opt.load_state_dict(saved["opt"])
        gen.set_state(saved["gen"])
        rgen.set_state(saved["rgen"])
        state = saved["state"]
        resumed = True
        log = folder / "updates.jsonl"
        if log.exists():                                     # cut the per-update log back to the resumed update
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
            wb = wandb.init(entity=pi.WANDB_ENTITY, project=pi.WANDB_PROJECT, job_type="paper1-finetune", config=settings, **labels)
            state["wandb_id"] = wb.id
        except Exception as error:
            print(json.dumps({"wandb": f"not logging: {error}"}), flush=True)
    monitor = None
    if args.eval_every > 0:
        import paper1_monitor
        monitor = paper1_monitor.MethodAMonitor(nets, encoder, folder, wb, seeds=args.eval_seeds, split=args.eval_split,
                                                reference=str(start_dir / "interaction.pt"))

    def validate(update):
        begin = time.time()
        model.eval()
        v1 = pi.validation_loss(nets, model, val)
        v2 = validation_loss_twice(nets, model, val)
        model.train()
        state["val_seconds"] += time.time() - begin
        state["val_curve"].append({"update": update, "validation_loss": round(v1, 6), "validation_loss_twice": round(v2, 6)})
        best = state["best"]
        if v1 < best["validation_loss"]:
            best.update(update=update, validation_loss=v1)
            pi.save_checkpoint(folder / "interaction.pt", model, settings, update, v1)
        print(json.dumps({"update": update, "validation_loss": round(v1, 6), "validation_loss_twice": round(v2, 6),
                          "best_update": best["update"]}), flush=True)
        if wb is not None:
            wb.log({"validation_loss": v1, "validation_loss_twice": v2}, step=update)
        return v1

    def evaluate(update):
        begin = time.time()
        monitor.evaluate(model, update)
        state["eval_seconds"] += time.time() - begin
        state["evaluations"] += 1

    def save_resume():
        tmp = folder / "resume.pt.tmp"
        torch.save({"variant": args.variant, "updates": args.updates, "model": model.state_dict(), "head": head.state_dict(),
                    "opt": opt.state_dict(), "gen": gen.get_state(), "rgen": rgen.get_state(), "state": state}, tmp)
        os.replace(tmp, folder / "resume.pt")

    if not resumed:
        v0 = validate(0)
        state["validation_loss_at_start"] = v0
        if monitor is not None:
            evaluate(0)
    begin = time.time()
    seconds_before = state["seconds"]
    first = state["update"] + 1
    upd_log = open(folder / "updates.jsonl", "a")
    projected = False
    process_begin = PROCESS_BEGIN
    for update in range(first, args.updates + 1):
        tick = time.time()
        idx, sigma, noise, start, depth = draw_update(gen, rgen, len(tr_x), args.batch, args.variant)
        x0, count = tr_x[idx].to(DEV), tr_c[idx].to(DEV)
        sigma, noise, m_idx = sigma.to(DEV), noise.to(DEV), maps[idx].to(DEV)
        record = {"update": update, "draw": [int(idx.sum()), round(float(sigma.sum()), 4)]}
        states = None
        if args.variant == "rollout":
            half = args.batch // 2
            model.eval()
            xb, sb = rollout(nets, model, x0[half:], count[half:], noise[half:], start.to(DEV), depth.to(DEV), t)
            model.train()
            states = (torch.cat([x0[:half] + sigma[:half].view(-1, 1, 1, 1) * noise[:half], xb]), torch.cat([sigma[:half], sb]))
            record["draw"] += [int(start.sum()), int(depth.sum())]
        while True:
            micro = state["micro"] or 1
            oom = False
            try:
                opt.zero_grad(set_to_none=True)
                parts, total = [], 0.0
                for chunk in torch.arange(args.batch, device=DEV).chunk(micro):
                    st = None if states is None else (states[0][chunk], states[1][chunk])
                    loss, part = chunk_loss(args.variant, nets, model, head, feats, x0[chunk], count[chunk], sigma[chunk],
                                            noise[chunk], m_idx[chunk], st)
                    (loss / micro).backward()
                    total += float(loss.detach()) / micro
                    parts.append(part)
                    loss = part = None
            except torch.cuda.OutOfMemoryError:
                if args.micro_batches != "auto" or micro >= 8:
                    raise
                oom = True
            if not oom:
                break
            loss = part = parts = None                       # outside the except block, so the failed graph can be freed
            feats.clear()
            opt.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            state["micro"] = micro * 2
            print(json.dumps({"update": update, "out_of_memory": True, "micro_batches": state["micro"]}), flush=True)
        if state["micro"] is None:
            state["micro"] = 1
        opt.step()
        record.update({"loss": round(total, 6), "centre": round(float(np.mean([p["centre"] for p in parts])), 6)})
        if args.variant == "rollout":
            per = torch.cat([p["per_example"] for p in parts])
            half = args.batch // 2
            record.update({"depth": round(float(depth.float().mean()), 4), "standard": round(float(per[:half].mean()), 6),
                           "rollout": round(float(per[half:].mean()), 6),
                           "rollout_by_depth": {str(n): round(float(per[half:][depth.to(DEV) == n].mean()), 6)
                                                for n in range(1, ROLLOUT_MAX_DEPTH + 1) if bool((depth == n).any())}})
        if args.variant == "k2":
            record.update({"one_pass": round(float(np.mean([p["one_pass"] for p in parts])), 6),
                           "two_pass": round(float(np.mean([p["two_pass"] for p in parts])), 6)})
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        record["seconds"] = round(time.time() - tick, 4)
        upd_log.write(json.dumps(record) + "\n")
        upd_log.flush()
        state["losses"].append(record["loss"])
        state["centre"].append(record["centre"])
        state["update"] = update
        state["seconds"] = seconds_before + time.time() - begin
        if wb is not None and update % 10 == 0:
            logged = {"loss": record["loss"], "centre_term": record["centre"]}
            for key in ("depth", "standard", "rollout", "one_pass", "two_pass"):
                if key in record:
                    logged[key] = record[key]
            wb.log(logged, step=update)
        if not projected and update - first + 1 == pdisc.TIMING_UPDATES:
            projected = True
            rate = (time.time() - begin) / pdisc.TIMING_UPDATES
            pdisc.stop_if_over(folder, {"stage": f"{CODES[args.variant]}-finetune", "seconds_per_update": round(rate, 5),
                                        "updates": args.updates, "updates_left": args.updates - update,
                                        "already_gpu_hours": round(state["seconds"] / 3600, 4), "other_gpu_hours": 0.0,
                                        "projected_gpu_hours": pdisc.projection(rate, args.updates - update,
                                                                                state["seconds"] / 3600, 0.0)},
                               stop_override=args.gpu_hours_stop)
        if update % args.val_every == 0 or update == args.updates:
            validate(update)
        if monitor is not None and (update % args.eval_every == 0 or update == args.updates):
            evaluate(update)
        if update % args.resume_every == 0 or update == args.stop_at:
            state["seconds"] = seconds_before + time.time() - begin
            save_resume()
        part_over = args.part_hours is not None and time.time() - process_begin > args.part_hours * 3600 and update < args.updates
        if part_over and update % args.resume_every != 0:
            state["seconds"] = seconds_before + time.time() - begin
            save_resume()
        if update == args.stop_at or part_over:
            print(json.dumps({"stopped_at": update, "resume": str(folder / "resume.pt"),
                              "reason": "--stop-at" if update == args.stop_at else f"--part-hours {args.part_hours}"}), flush=True)
            upd_log.close()
            if wb is not None:
                wb.finish()
            return
    upd_log.close()
    state["seconds"] = seconds_before + time.time() - begin
    if args.updates == 0:
        state["val_curve"] = state["val_curve"][:1]
    pi.save_checkpoint(folder / "interaction-final.pt", model, settings, args.updates, state["val_curve"][-1]["validation_loss"])
    torch.save(head.state_dict(), folder / "centre-head-final.pt")
    every = pi.LOSS_CURVE_EVERY
    result = {"code": CODES[args.variant], "variant": args.variant, "updates": args.updates, "seconds": round(state["seconds"], 1),
              "validation_seconds": round(state["val_seconds"], 1), "eval_seconds": round(state["eval_seconds"], 1),
              "evaluations": state["evaluations"], "micro_batches": state["micro"],
              "validation_loss_at_start": state.get("validation_loss_at_start"),
              "loss_curve_every": every,
              "loss_curve": [round(float(np.mean(state["losses"][i:i + every])), 6) for i in range(0, len(state["losses"]), every)],
              "centre_curve": [round(float(np.mean(state["centre"][i:i + every])), 6) for i in range(0, len(state["centre"]), every)],
              "validation_curve": state["val_curve"], "best_update": state["best"]["update"],
              "best_validation_loss": round(state["best"]["validation_loss"], 6),
              "final_validation_loss": state["val_curve"][-1]["validation_loss"],
              "final_validation_loss_twice": state["val_curve"][-1]["validation_loss_twice"],
              "checkpoint": str(folder / "interaction.pt"), "final_checkpoint": str(folder / "interaction-final.pt"),
              "settings": settings, "device": ps.device_name(), "wandb_run": wb.url if wb is not None else None}
    (folder / "train.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({k: result[k] for k in ("updates", "seconds", "micro_batches", "validation_loss_at_start", "best_update",
                                             "final_validation_loss", "final_validation_loss_twice")}), flush=True)
    if wb is not None:
        wb.finish()


# ---------------------------------------------------------------------------------------------------------------------------------------
# checks 1 to 3


def heun_steps(denoise, x, t, first, last):
    """paper1_sample.heun's loop body for sampler steps first to last - 1 (the step index passed as heun passes it)."""
    for i in range(first, last):
        t_cur, t_next = t[i], t[i + 1]
        d_cur = (x - denoise(x, t_cur, i, False)) / t_cur
        x_next = x + (t_next - t_cur) * d_cur
        if i < ps.STEPS - 1:
            d_eval = denoise(x_next, t_next, i, True)
            x_next = x + (t_next - t_cur) * 0.5 * (d_cur + (x_next - d_eval) / t_next)
        x = x_next
    return x


def cmd_checks(args):
    folder = ps.run_dir(args)
    out, ok = {"tolerances": {"validation_relative": TOL_VALIDATION, "exact": TOL_EXACT, "rollout": TOL_ROLLOUT}}, True
    # 1: the zero-update runs' validation loss against the centre run's recorded 0.025149
    out["check1_zero_updates"] = {}
    for run in args.zero_runs.split(","):
        tj = json.loads((pdisc.resolve(args.root, run) / "train.json").read_text())
        v = tj["validation_curve"][0]["validation_loss"]
        rel = abs(v - START_VALIDATION_LOSS) / START_VALIDATION_LOSS
        passed = rel < TOL_VALIDATION and tj["updates"] == 0
        out["check1_zero_updates"][run] = {"variant": tj["variant"], "validation_loss": v, "recorded": START_VALIDATION_LOSS,
                                           "relative_difference": rel, "twice": tj["validation_curve"][0]["validation_loss_twice"],
                                           "device": tj["device"], "pass": passed}
        ok &= passed
    tr_x, tr_c, maps, val, _ = load_data(pdisc.resolve(args.root, args.positives), pdisc.resolve(args.root, args.start))
    nets, _ = ps.load_three(args)
    model, head, _ = load_start(pdisc.resolve(args.root, args.start))
    feats = hook(model)
    t = ps.sigmas()
    gen = torch.Generator().manual_seed(args.seed)
    n = args.examples
    idx = torch.randint(len(tr_x), (n,), generator=gen)
    x0, count = tr_x[idx].to(DEV), tr_c[idx].to(DEV)
    noise = torch.randn((n, 3, 64, 64), generator=gen).to(DEV)
    start = torch.randint(0, ps.STEPS - ROLLOUT_MAX_DEPTH, (n,), generator=gen).to(DEV)
    with torch.no_grad():
        # 2: a depth-0 rollout gives the standard state, and P1-bz's loss there equals paper1_interaction.training_loss
        xb, sb = rollout(nets, model, x0, count, noise, start, torch.zeros(n, dtype=torch.long, device=DEV), t)
        mine_denoising = chunk_loss("rollout", nets, model, head, feats, x0, count, sb, noise, maps[idx].to(DEV), (xb, sb))[1]["denoising"]
        ref = float(pi.training_loss(nets, model, x0, count, sb, noise))
        d2 = abs(mine_denoising - ref)
        out["check2_depth0"] = {"examples": n, "rollout_loss_depth0": mine_denoising, "standard_loss": ref, "abs_difference": d2,
                                "pass": d2 <= TOL_EXACT * max(1.0, abs(ref))}
        ok &= out["check2_depth0"]["pass"]
        # 2b: the lockstep rollout against paper1_sample.heun's steps with interaction_denoiser, one example at a time
        model.eval()
        depth = torch.randint(1, ROLLOUT_MAX_DEPTH + 1, (n,), generator=gen).to(DEV)
        xs, ss = rollout(nets, model, x0, count, noise, start, depth, t)
        worst = 0.0
        for e in range(n):
            k = int(count[e])
            den = pi.interaction_denoiser(nets, model, k, 1, applications=APPLICATIONS)
            xe = heun_steps(den, x0[e:e + 1] + t[start[e]] * noise[e:e + 1], t, int(start[e]), int(start[e] + depth[e]))
            worst = max(worst, float((xe - xs[e:e + 1]).abs().max()))
        sig_ok = bool(torch.equal(ss, t[start + depth]))
        out["check2b_rollout_vs_heun"] = {"examples": n, "depths": depth.tolist(), "starts": start.tolist(),
                                          "max_abs_difference": worst, "sigma_b_matches": sig_ok, "pass": worst <= TOL_ROLLOUT and sig_ok}
        ok &= out["check2b_rollout_vs_heun"]["pass"]
        # 3: the twice-applied guess (and the once-applied one) against interaction_denoiser at the same inputs
        rows, worst3 = [], 0.0
        model.train()
        for s in (80.0, 10.52, 2.9, 0.5, 0.05):
            for k in ps.COUNTS:
                sel = (tr_c == k).nonzero().squeeze(1)[:8]
                xk = tr_x[sel].to(DEV)
                xt = xk + s * torch.randn(xk.shape, generator=gen).to(DEV)
                sv = torch.full((len(xk),), s, device=DEV)
                (g1, g2), _ = composed(nets, model, xt, sv, tr_c[sel].to(DEV))
                sigma0 = torch.tensor(s, device=DEV)
                r2 = pi.interaction_denoiser(nets, model, k, len(xk), applications=2)(xt, sigma0, 0)
                r1 = pi.interaction_denoiser(nets, model, k, len(xk), applications=1)(xt, sigma0, 0)
                e1, e2 = float((g1 - r1).abs().max()), float((g2 - r2).abs().max())
                worst3 = max(worst3, e1, e2)
                rows.append({"sigma": s, "count": k, "max_abs_one": e1, "max_abs_two": e2,
                             "second_application_size": float((g2 - g1).abs().mean())})
        out["check3_two_applications"] = {"rows": rows, "max_abs_difference": worst3, "pass": worst3 <= TOL_EXACT}
        ok &= out["check3_two_applications"]["pass"]
    out["all_pass"] = bool(ok)
    out["device"] = ps.device_name()
    (folder / "checks.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1), flush=True)
    if not ok:
        raise SystemExit(1)


# ---------------------------------------------------------------------------------------------------------------------------------------
# check 4 and the update count


def cmd_compare(args):
    folder = ps.run_dir(args)
    a, b = pdisc.resolve(args.root, args.a), pdisc.resolve(args.root, args.b)
    la = [json.loads(x) for x in (a / "updates.jsonl").read_text().splitlines() if x]
    lb = [json.loads(x) for x in (b / "updates.jsonl").read_text().splitlines() if x]
    ta, tb = json.loads((a / "train.json").read_text()), json.loads((b / "train.json").read_text())
    same_draws = [r["draw"] for r in la] == [r["draw"] for r in lb] and len(la) == ta["updates"]
    wa = torch.load(a / "interaction-final.pt", map_location="cpu")["delta"]
    wb = torch.load(b / "interaction-final.pt", map_location="cpu")["delta"]
    wdiff = max(float((wa[k].float() - wb[k].float()).abs().max()) for k in wa)
    ldiff = max(abs(x["loss"] - y["loss"]) / max(1e-9, abs(x["loss"])) for x, y in zip(la, lb))
    finite = all(math.isfinite(r["loss"]) for r in la + lb)
    out = {"straight": str(a), "resumed": str(b), "updates": [ta["updates"], tb["updates"]], "same_draws": same_draws,
           "max_abs_weight_difference": wdiff, "max_relative_loss_difference": ldiff, "finite": finite,
           "final_validation_loss": [ta["final_validation_loss"], tb["final_validation_loss"]],
           "micro_batches": [ta["micro_batches"], tb["micro_batches"]],
           "pass": bool(same_draws and finite and wdiff < 1e-2 and ta["updates"] == tb["updates"])}
    (folder / "compare.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1), flush=True)
    if not out["pass"]:
        raise SystemExit(1)


REFERENCE_3090 = ("paper1-p1am-centre-s1", "paper1-p1am-centre-s2")   # the centre-head training (w192, batch 64, 6,546 scenes) on a 3090


def cmd_plan(args):
    """The update count, the same for all three. Seconds per update of each variant from its smoke run (updates 11 to 50) plus its
    validation and evaluation time per update. On a GPU other than a 3090 the registered 12 GPU-hours on a 3090 are converted at the
    measured ratio: the control's mean seconds per update over its first 200 updates on this GPU (--timing, the way
    paper1_interaction.cmd_train measures seconds_per_update_first_200) over the mean of that number in REFERENCE_3090's train.json
    files, the same training on bigbatch RTX 3090s."""
    folder = ps.run_dir(args)
    rows = {}
    for item in args.smokes.split(","):
        variant, run = item.split("=")
        d = pdisc.resolve(args.root, run)
        tj = json.loads((d / "train.json").read_text())
        per = [json.loads(x)["seconds"] for x in (d / "updates.jsonl").read_text().splitlines() if x]
        rate = float(np.mean(per[10:])) if len(per) > 20 else float(np.mean(per))
        evals = max(1, tj["evaluations"])
        vals = max(1, len(tj["validation_curve"]))
        rows[variant] = {"seconds_per_update": round(rate, 4), "validation_seconds_each": round(tj["validation_seconds"] / vals, 2),
                         "eval_seconds_each": round(tj["eval_seconds"] / evals, 2), "micro_batches": tj["micro_batches"],
                         "chunk_size": args.batch // tj["micro_batches"], "device": tj["device"],
                         "seconds_per_update_all_in": round(rate + tj["validation_seconds"] / vals / args.val_every
                                                            + (tj["eval_seconds"] / evals / args.eval_every if tj["evaluations"] else 0), 4)}
    conversion = None
    budget = args.gpu_hours
    if args.timing:
        d = pdisc.resolve(args.root, args.timing)
        per = [json.loads(x)["seconds"] for x in (d / "updates.jsonl").read_text().splitlines() if x]
        if len(per) < pdisc.TIMING_UPDATES:
            raise SystemExit(f"--timing run has {len(per)} updates, needs {pdisc.TIMING_UPDATES}")
        here = float(np.mean(per[:pdisc.TIMING_UPDATES]))
        refs = {r: json.loads((pdisc.resolve(args.root, r) / "train.json").read_text()) for r in REFERENCE_3090}
        for r, tj in refs.items():
            if "3090" not in tj["device"] or tj["settings"].get("centre_weight") != CENTRE_WEIGHT or tj["settings"]["width"] != 192:
                raise SystemExit(f"{r} is not the centre-head training on a 3090")
        ref = float(np.mean([tj["seconds_per_update_first_200"] for tj in refs.values()]))
        ratio = here / ref
        budget = args.gpu_hours * ratio
        conversion = {"timing_run": str(d), "device": json.loads((d / "train.json").read_text())["device"],
                      "seconds_per_update_first_200_here": round(here, 4),
                      "reference_3090": {r: round(tj["seconds_per_update_first_200"], 4) for r, tj in refs.items()},
                      "reference_3090_mean": round(ref, 4), "ratio_here_over_3090": round(ratio, 4),
                      "budget_3090_hours": args.gpu_hours, "budget_here_hours": round(budget, 2),
                      "micro_batches_of_timing_run": json.loads((d / "train.json").read_text())["micro_batches"]}
    slowest = max(rows, key=lambda v: rows[v]["seconds_per_update_all_in"])
    usable = budget * 3600 * SAFETY - STARTUP_SECONDS
    updates = int(usable / rows[slowest]["seconds_per_update_all_in"] // args.val_every * args.val_every)
    projected = {v: round((STARTUP_SECONDS + updates * r["seconds_per_update_all_in"]) / 3600, 2) for v, r in rows.items()}
    out = {"updates": updates, "rule": f"the largest multiple of {args.val_every} updates the slowest variant fits in the budget x "
                                       f"{SAFETY} less {STARTUP_SECONDS} s of loading; seconds per update from the smoke runs' "
                                       "updates 11 to 50, plus validation and evaluation per update",
           "budget_hours_on_this_gpu": round(budget, 2), "gpu_hours_stop": round(budget, 2), "conversion": conversion,
           "slowest": slowest, "per_variant": rows, "projected_hours_on_this_gpu": projected,
           "projected_3090_equivalent_hours": ({v: round(h / conversion["ratio_here_over_3090"], 2) for v, h in projected.items()}
                                               if conversion else None)}
    (folder / "plan.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1), flush=True)
    if updates < args.val_every:
        raise SystemExit("the budget fits fewer updates than one validation interval")


# ---------------------------------------------------------------------------------------------------------------------------------------
# The split check: one update split into chunks against the same update unsplit


def cmd_split_check(args):
    """Update 1 of a variant from the start, on this device, with --micro chunks (or the smoke run's number, --micro-from): writes
    <run>/update.pt with the loss, the gradient of every trained weight (delta and head, flattened) and the weights after the Adam
    step. Run once split on the GPU and once with --micro 1 --cpu (the unsplit reference), then split-compare."""
    folder = ps.run_dir(args)
    micro = args.micro or json.loads((pdisc.resolve(args.root, args.micro_from) / "train.json").read_text())["micro_batches"]
    start_dir = pdisc.resolve(args.root, args.start)
    tr_x, tr_c, maps, _, _ = load_data(pdisc.resolve(args.root, args.positives), start_dir)
    nets, _ = ps.load_three(args)
    model, head, _ = load_start(start_dir)
    feats = hook(model)
    params = list(model.parameters()) + list(head.parameters())
    opt = torch.optim.Adam(params, lr=pi.LR, betas=pi.BETAS)
    gen = torch.Generator().manual_seed(args.seed)
    rgen = torch.Generator().manual_seed(args.seed + ROLLOUT_SEED_OFFSET)
    t = ps.sigmas()
    begin = time.time()
    idx, sigma, noise, start, depth = draw_update(gen, rgen, len(tr_x), args.batch, args.variant)
    x0, count = tr_x[idx].to(DEV), tr_c[idx].to(DEV)
    sigma, noise, m_idx = sigma.to(DEV), noise.to(DEV), maps[idx].to(DEV)
    states = None
    if args.variant == "rollout":
        half = args.batch // 2
        xb, sb = rollout(nets, model, x0[half:], count[half:], noise[half:], start.to(DEV), depth.to(DEV), t)
        states = (torch.cat([x0[:half] + sigma[:half].view(-1, 1, 1, 1) * noise[:half], xb]), torch.cat([sigma[:half], sb]))
    opt.zero_grad(set_to_none=True)
    total = 0.0
    for chunk in torch.arange(args.batch, device=DEV).chunk(micro):
        st = None if states is None else (states[0][chunk], states[1][chunk])
        loss, _ = chunk_loss(args.variant, nets, model, head, feats, x0[chunk], count[chunk], sigma[chunk], noise[chunk], m_idx[chunk], st)
        (loss / micro).backward()
        total += float(loss.detach()) / micro
    grad = torch.cat([p.grad.detach().flatten().float().cpu() for p in params])
    opt.step()
    weights = torch.cat([p.detach().flatten().float().cpu() for p in params])
    torch.save({"variant": args.variant, "micro_batches": micro, "device": ps.device_name(), "loss": total, "grad": grad,
                "weights_after": weights, "seconds": time.time() - begin}, folder / "update.pt")
    print(json.dumps({"variant": args.variant, "micro_batches": micro, "device": ps.device_name(), "loss": total,
                      "grad_norm": float(grad.norm()), "seconds": round(time.time() - begin, 1)}), flush=True)


def cmd_split_compare(args):
    folder = ps.run_dir(args)
    a = torch.load(pdisc.resolve(args.root, args.a) / "update.pt", weights_only=False)
    b = torch.load(pdisc.resolve(args.root, args.b) / "update.pt", weights_only=False)
    rel_grad = float((a["grad"] - b["grad"]).norm() / b["grad"].norm())
    cos = float(torch.nn.functional.cosine_similarity(a["grad"], b["grad"], 0))
    rel_loss = abs(a["loss"] - b["loss"]) / abs(b["loss"])
    out = {"split": {k: a[k] for k in ("micro_batches", "device", "loss")}, "unsplit": {k: b[k] for k in ("micro_batches", "device", "loss")},
           "relative_loss_difference": rel_loss, "relative_gradient_difference": rel_grad, "gradient_cosine": cos,
           "max_abs_weight_difference_after_step": float((a["weights_after"] - b["weights_after"]).abs().max()),
           "share_of_weights_differing_by_over_1e-6": float(((a["weights_after"] - b["weights_after"]).abs() > 1e-6).float().mean()),
           "tolerances": {"relative_loss": 1e-3, "relative_gradient": 2e-2},
           "pass": bool(rel_loss < 1e-3 and rel_grad < 2e-2)}
    (folder / "split.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1), flush=True)
    if not out["pass"]:
        raise SystemExit(1)


# ---------------------------------------------------------------------------------------------------------------------------------------


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)

    def common(p):
        p.add_argument("--run", required=True)
        p.add_argument("--root", default=str(ROOT))
        p.add_argument("--red-net", default=str(ps.RED_NET))
        p.add_argument("--blue-net", default=str(ps.BLUE_NET))
        p.add_argument("--empty-net", default=str(ps.EMPTY_NET))
        p.add_argument("--edm2", default=str(ps.EDM2_DIR))
        p.add_argument("--start", default=str(START), help="the run folder holding interaction.pt, centre-head.pt and train.json")
        p.add_argument("--positives", default=str(POSITIVES))
        p.add_argument("--seed", type=int, default=0)
        return p

    p = common(sub.add_parser("train"))
    p.add_argument("--variant", choices=VARIANTS, required=True)
    p.add_argument("--updates", type=int, default=None)
    p.add_argument("--updates-from", help="plan.json from the plan subcommand (its updates)")
    p.add_argument("--batch", type=int, default=pi.BATCH)
    p.add_argument("--lr", type=float, default=pi.LR)
    p.add_argument("--val-every", type=int, default=pi.VAL_EVERY)
    p.add_argument("--micro-batches", default="auto", help="auto, or a fixed number of chunks per batch")
    p.add_argument("--resume", action="store_true", help="continue from <run>/resume.pt")
    p.add_argument("--resume-every", type=int, default=RESUME_EVERY)
    p.add_argument("--stop-at", type=int, default=None, help="save resume.pt at this update and exit (the resume check)")
    p.add_argument("--gpu-hours-stop", type=float, default=None,
                   help="stop when the projection passes this (default: the plan's converted budget, else 12)")
    p.add_argument("--part-hours", type=float, default=None,
                   help="save resume.pt and exit 0 once this process has run this long (one-day batch parts)")
    p.add_argument("--eval-every", type=int, default=1000 if os.environ.get("TRAIN_MONITOR") == "1" else 0)
    p.add_argument("--eval-seeds", type=int, default=48)
    p.add_argument("--eval-split", default=str(ROOT / "paper1-first-lone-red" / "split.json"))
    p.add_argument("--no-wandb", dest="wandb", action="store_false")
    p.add_argument("--wandb-title", default=None)
    p.add_argument("--wandb-notes", default=None)
    p.add_argument("--wandb-tags", default=None)
    p.add_argument("--wandb-group", default=None)
    p = common(sub.add_parser("checks"))
    p.add_argument("--zero-runs", required=True, help="comma-separated zero-update train runs (check 1)")
    p.add_argument("--examples", type=int, default=16)
    p = sub.add_parser("compare")
    p.add_argument("--run", required=True)
    p.add_argument("--root", default=str(ROOT))
    p.add_argument("--a", required=True, help="the straight smoke run")
    p.add_argument("--b", required=True, help="the stopped and resumed smoke run")
    p = sub.add_parser("plan")
    p.add_argument("--run", required=True)
    p.add_argument("--root", default=str(ROOT))
    p.add_argument("--smokes", required=True, help="variant=run,... the straight smoke runs")
    p.add_argument("--gpu-hours", type=float, default=12.0, help="the registered budget in RTX 3090 hours")
    p.add_argument("--timing", help="a 200-update control run on this GPU; converts --gpu-hours at the ratio to REFERENCE_3090")
    p.add_argument("--batch", type=int, default=pi.BATCH)
    p.add_argument("--val-every", type=int, default=pi.VAL_EVERY)
    p.add_argument("--eval-every", type=int, default=1000)
    p = common(sub.add_parser("split-check"))
    p.add_argument("--variant", choices=VARIANTS, required=True)
    p.add_argument("--micro", type=int, default=None, help="chunks per batch (1 = unsplit)")
    p.add_argument("--micro-from", help="a smoke run whose train.json gives the chunks")
    p.add_argument("--batch", type=int, default=pi.BATCH)
    p.add_argument("--cpu", action="store_true", help="run on the CPU (the unsplit reference)")
    p = sub.add_parser("split-compare")
    p.add_argument("--run", required=True)
    p.add_argument("--root", default=str(ROOT))
    p.add_argument("--a", required=True, help="the split run")
    p.add_argument("--b", required=True, help="the unsplit run")
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    {"train": cmd_train, "checks": cmd_checks, "compare": cmd_compare, "plan": cmd_plan, "split-check": cmd_split_check,
     "split-compare": cmd_split_compare}[args.stage](args)


if __name__ == "__main__":
    main()
