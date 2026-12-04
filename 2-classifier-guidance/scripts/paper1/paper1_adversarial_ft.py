#!/usr/bin/env python3
"""Paper 1, CT9 item P1-ci: adversarial fine-tune of the centre-head correction (supervisor page, 2026-12-04 04:21 UTC, the QI7
entry; bar and prediction there). Three runs, adversarial weights 0.01, 0.03 and 0.1.

What is the same as the P1-cb control (paper1_rollout_train.py --variant control), line for line through that file's own functions:
the start (paper1-methodA-joint4-w192-u48k-centre/interaction.pt at update 21,750 and its centre-head.pt, paper1_rollout_train.
load_start), the 6,546 training scenes and 728 held out (load_data), each update's 64 scene indices, sigmas and noise from one CPU
generator seeded --seed (draw_update), the loss (paper1_interaction.training_loss, EDM2's lambda(sigma) / exp(u(sigma)) (D_new -
x0)^2 + u(sigma), plus 10 times the centre head's squared error), batch 64, Adam 2e-4 with betas (0.9, 0.99) and a fresh state,
no weight averaging, validation every 250 updates with the same kept-checkpoint rule, and the update count, read from the control's
own plan (--updates-from paper1-p1bz-ca-cb-prep/plan/plan.json). The screened weights are interaction-final.pt, the last update's,
as for the control. This file imports paper1_rollout_train.py, paper1_interaction.py, paper1_sample.py and paper1_disc.py and
changes none of them.

The one difference: an adversarial term on the corrected one-step guess D_new.

The discriminator (PatchDisc below), pixel space only, no expert features:
  input c_in(sigma) y on -1 to 1 pictures (unit scale at every noise level), conditioned on the noise level sigma through 32 Fourier
  features of log(sigma) / 4 and a two-layer MLP to a 256-wide embedding, which gives every hidden layer a per-channel scale and
  shift. Layers (no normalisation, LeakyReLU 0.2): 3 by 3 convolution stride 1 to 64 channels (64 by 64); 4 by 4 stride 2 to 128
  (32 by 32); 3 by 3 stride 1 to 128; 4 by 4 stride 2 to 256 (16 by 16); 1 by 1 to one score. The output is a 16 by 16 grid of
  scores, each from a 16 by 16 pixel patch (receptive field 3, 6, 10, 16; measured by the checks subcommand from the gradient of
  one score). 1,175,681 weights.
  Real: the update's real clean scenes x0 re-noised to the example's own training sigma with fresh noise, x0 + sigma n_r. Fake: the
  update's D_new (detached for the discriminator) re-noised the same way, D_new + sigma n_f, n_r and n_f from the discriminator's own
  CPU generator (seed + ADV_SEED_OFFSET), so the control's draws are untouched. CHOICE (stated before any run): the matched
  re-noising keeps the comparison fair at every noise level. At high sigma D_new is meant to be the blurred average of the scenes
  the noisy picture allows, and the real scene is sharp; compared clean, the discriminator would win there trivially and push the
  correction toward invented detail where the experts cannot know it. Re-noised to the same sigma, high-noise pairs differ only in
  detail the noise already hides, so the pressure lands at the low and middle noise levels where D_new is meant to look like a
  real scene.
  Hinge loss: mean over patches and pictures of relu(1 - score(real)) + relu(1 + score(fake)). R1 on real every ADV_R1_EVERY (4)
  updates, ADV_R1_EVERY * 0.5 * ADV_R1 (1.0) * |d score / d y|^2 with score = the picture's mean patch score, averaged over
  pictures (the toy L4 constants of paper1_interaction.py). Adam 2e-4, betas (0, 0.99).
  delta's term: -(mean patch score of D_new + sigma n_f), the gradient flowing to D_new and into delta, times the weight w(u) =
  --adv-weight * min(1, u / ADV_RAMP), ramped linearly from 0 over the first 2,000 updates. At w(u) = 0 the term is not formed, so
  --adv-weight 0 trains delta by the control's operations exactly while the discriminator still trains beside it (the check).
  Order within an update: delta's loss (control loss plus w(u) times the term, read against the discriminator as it stood at the
  start of the update) is backpropagated chunk by chunk; then the discriminator takes its step on the whole batch; then delta's
  optimiser steps. Both gradients read the same discriminator weights (simultaneous updates).

Accuracy and the self-stop. Per update, on the discriminator's step: a real picture is called right when its mean patch score is
above 0, a fake when below 0; real accuracy, fake accuracy and their mean (balanced accuracy), over all 64 pairs and over the pairs
with training sigma at most ACC_SIGMA_MAX (0.5; about half of each batch, median training sigma 0.45). Every ACC_EVERY (50) updates
the block means go to adversarial.jsonl and W&B. CHOICE (stated before any run): the stop reads the balanced accuracy on pairs with
sigma at most 0.5, because above that the matched re-noising holds accuracy near chance by design, so the all-sigma accuracy could
not reach 0.95 even against a discriminator that had won wherever it can see. The run stops itself when the last STOP_BLOCKS (20)
blocks, 1,000 updates, are each above STOP_ACCURACY (0.95): interaction-final.pt is then written at that update and train.json
records stopped_by_accuracy with the update and the 20 block values.

Subcommands:
  train     the fine-tune. --updates-from the control's plan.json sets the update count and, where the plan carries them (the
            batch-partition plan), the control's micro-batch split (per_variant control micro_batches: the same 64 examples cut into
            the same chunks, torch.arange(64).chunk(n), as P1-cb's control) and the GPU-hour stop converted to this GPU
            (gpu_hours_stop), exactly as paper1_rollout_train.cmd_train reads them. --part-hours H saves resume.pt and exits 0
            after H hours, for one-day parts chained afterany (resumable: resume.pt every 500 updates holds delta, head, both optimisers, the discriminator, all three
            generators and the curves; train --resume continues it, and a finished run is not run again).
  checks    on one GPU: (1) the discriminator's measured receptive field and weight count; (2) --adv-weight 0 against the control
            (paper1_rollout_train.py --variant control) over the first --check-updates updates, and the control against itself
            for the floor: the per-update training losses and the update-0 validation loss; (3) a --smoke-updates straight run at
            weight 0.03 against the same stopped at half and resumed (same draws, final delta and discriminator weights, losses).
            Runs the trainings it compares (folders under --run); writes checks.json; exits 1 on a failure.

Outputs in /datasets/mmolefe/poe_repair_min/paper1/<run>/: interaction.pt, interaction-final.pt, centre-head-final.pt,
disc-final.pt, train.json, updates.jsonl, adversarial.jsonl, resume.pt, projection.jsonl, monitor/.

Usage (through paper1_gpu.sbatch; launch_p1ci_p1cj.sh holds the real lines):
  python paper1_adversarial_ft.py train --run paper1-p1ci-adv0.03 --adv-weight 0.03 --updates-from paper1-p1bz-ca-cb-prep/plan/plan.json
"""
import argparse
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
import paper1_rollout_train as pr  # noqa: E402

PROCESS_BEGIN = time.time()

DEV = ps.DEV
ROOT = ps.PAPER1_ROOT
CODE = "P1-ci"
ADV_RAMP = 2000                 # updates over which the weight rises linearly from 0
ADV_R1, ADV_R1_EVERY = pi.ADV_R1, pi.ADV_R1_EVERY      # 1.0, every 4 updates (the toy's L4)
ADV_D_LR, ADV_D_BETAS = pi.ADV_D_LR, pi.ADV_D_BETAS    # 2e-4, (0.0, 0.99)
ADV_SEED_OFFSET = 6000          # the discriminator's own generator; paper1_interaction uses 1000, 3000, 4000, paper1_rollout_train 5000
DISC_WIDTH = 64
ACC_EVERY = 50
ACC_SIGMA_MAX = 0.5
STOP_ACCURACY, STOP_BLOCKS = 0.95, 20
CHECK_TOL = 1e-4                # check 2: largest relative difference of a per-update loss from the control's
RF_EXPECTED = 16


# ---------------------------------------------------------------------------------------------------------------------------------------
# The discriminator


class PatchDisc(nn.Module):
    """A 16 by 16 grid of scores for pictures y (n, 3, 64, 64) on -1 to 1 at noise levels sigma (n,); see the docstring."""

    def __init__(self, w=DISC_WIDTH, emb=pi.EMB):
        super().__init__()
        self.cond = nn.Sequential(nn.Linear(pi.FOURIER, emb), nn.SiLU(), nn.Linear(emb, emb), nn.SiLU())
        chans = [(3, w, 3, 1), (w, 2 * w, 4, 2), (2 * w, 2 * w, 3, 1), (2 * w, 4 * w, 4, 2)]
        self.convs = nn.ModuleList([nn.Conv2d(a, b, k, s, padding=1) for a, b, k, s in chans])
        self.films = nn.ModuleList([nn.Linear(emb, 2 * b) for _, b, _, _ in chans])
        self.out = nn.Conv2d(4 * w, 1, 1)

    def forward(self, y, sigma):
        e = self.cond(pi.fourier(sigma.float()))
        h = pi.c_in(sigma.float().view(-1, 1, 1, 1)) * y.float()
        for conv, film in zip(self.convs, self.films):
            s, b = film(e)[:, :, None, None].chunk(2, 1)
            h = F.leaky_relu(conv(h) * (1 + s) + b, 0.2)
        return self.out(h)[:, 0]                              # (n, 16, 16)


def receptive_field(disc):
    """The pixels that reach one interior score: rows and columns of nonzero gradient of score (8, 8) on a random picture."""
    y = torch.randn(1, 3, 64, 64, device=DEV, requires_grad=True)
    score = disc(y, torch.full((1,), 0.3, device=DEV))
    g, = torch.autograd.grad(score[0, 8, 8], y)
    nz = g.abs().sum((0, 1)) > 0
    rows, cols = nz.any(1).nonzero().squeeze(1), nz.any(0).nonzero().squeeze(1)
    return {"rows": [int(rows.min()), int(rows.max())], "cols": [int(cols.min()), int(cols.max())],
            "height": int(rows.max() - rows.min() + 1), "width": int(cols.max() - cols.min() + 1), "grid": list(score.shape[1:])}


class Adversary:
    """The discriminator, its optimiser, its generator, and the accuracy blocks for the self-stop."""

    def __init__(self, seed):
        self.disc = PatchDisc().to(DEV)
        self.opt = torch.optim.Adam(self.disc.parameters(), lr=ADV_D_LR, betas=ADV_D_BETAS)
        self.gen = torch.Generator().manual_seed(seed + ADV_SEED_OFFSET)
        self.disc.requires_grad_(False)

    def draw(self, shape):
        """This update's re-noising draws (n_r, n_f), from the discriminator's own CPU generator."""
        return torch.randn(shape, generator=self.gen).to(DEV), torch.randn(shape, generator=self.gen).to(DEV)

    def term(self, d_new, sigma, n_f):
        """delta's adversarial term on a chunk, with its graph to d_new: minus the mean patch score of D_new + sigma n_f."""
        return -self.disc(d_new + sigma.view(-1, 1, 1, 1) * n_f, sigma).mean()

    def step(self, update, x0, d_new, sigma, n_r, n_f):
        """One discriminator step on the whole batch (d_new detached). Returns the numbers recorded for this update."""
        s4 = sigma.view(-1, 1, 1, 1)
        y_r, y_f = x0 + s4 * n_r, d_new.detach() + s4 * n_f
        self.disc.requires_grad_(True)
        self.opt.zero_grad(set_to_none=True)
        sr, sf = self.disc(y_r, sigma), self.disc(y_f, sigma)
        loss = F.relu(1 - sr).mean() + F.relu(1 + sf).mean()
        loss.backward()
        rec = {"d_loss": float(loss.detach())}
        if update % ADV_R1_EVERY == 0:
            yg = y_r.detach().requires_grad_(True)
            g, = torch.autograd.grad(self.disc(yg, sigma).mean((1, 2)).sum(), yg, create_graph=True)
            r1 = ADV_R1_EVERY * 0.5 * ADV_R1 * g.pow(2).flatten(1).sum(1).mean()
            r1.backward()
            rec["r1"] = float(r1.detach())
        self.opt.step()
        self.disc.requires_grad_(False)
        pr_, pf_ = sr.detach().mean((1, 2)), sf.detach().mean((1, 2))
        right_r, right_f = (pr_ > 0).float(), (pf_ < 0).float()
        low = sigma <= ACC_SIGMA_MAX
        rec.update({"real_score": float(pr_.mean()), "fake_score": float(pf_.mean()),
                    "acc_real": float(right_r.mean()), "acc_fake": float(right_f.mean()),
                    "acc": float(0.5 * (right_r.mean() + right_f.mean())),
                    "patch_acc": float(0.5 * ((sr.detach() > 0).float().mean() + (sf.detach() < 0).float().mean())),
                    "low_pairs": int(low.sum())})
        if bool(low.any()):
            rec.update({"acc_real_low": float(right_r[low].mean()), "acc_fake_low": float(right_f[low].mean()),
                        "acc_low": float(0.5 * (right_r[low].mean() + right_f[low].mean()))})
        return rec

    def state(self):
        return {"disc": self.disc.state_dict(), "opt": self.opt.state_dict(), "gen": self.gen.get_state()}

    def load(self, saved):
        self.disc.load_state_dict(saved["disc"])
        self.opt.load_state_dict(saved["opt"])
        self.gen.set_state(saved["gen"])


def ramp(weight, update):
    return weight * min(1.0, update / ADV_RAMP)


def block_summary(rows, update):
    keys = ("d_loss", "real_score", "fake_score", "acc_real", "acc_fake", "acc", "patch_acc", "acc_real_low", "acc_fake_low",
            "acc_low", "g_adv", "weight")
    out = {"update": update, "updates": len(rows)}
    for k in keys:
        vals = [r[k] for r in rows if r.get(k) is not None]
        out[k] = round(float(np.mean(vals)), 5) if vals else None
    r1 = [r["r1"] for r in rows if "r1" in r]
    out["r1"] = round(float(np.mean(r1)), 6) if r1 else None
    return out


# ---------------------------------------------------------------------------------------------------------------------------------------
# train


def cmd_train(args):
    folder = ps.run_dir(args)
    if args.resume and (folder / "train.json").exists():
        print(json.dumps({"finished": str(folder / "train.json"), "note": "already trained; nothing run"}), flush=True)
        return
    if args.updates_from:                                    # the control's plan: updates, and on batch its split and converted stop
        plan = json.loads(pdisc.resolve(args.root, args.updates_from).read_text())
        args.updates = int(plan["updates"])
        if args.gpu_hours_stop is None and "gpu_hours_stop" in plan:
            args.gpu_hours_stop = float(plan["gpu_hours_stop"])
        if args.micro_batches == "auto" and plan.get("per_variant", {}).get("control", {}).get("micro_batches"):
            args.micro_start = int(plan["per_variant"]["control"]["micro_batches"])
    if args.gpu_hours_stop is None:
        args.gpu_hours_stop = 12.0
    if args.updates is None or args.updates < 0:
        raise SystemExit("give --updates N (0 or more) or --updates-from plan.json")
    if args.adv_weight < 0:
        raise SystemExit("--adv-weight 0 or more")
    start_dir = pdisc.resolve(args.root, args.start)
    tr_x, tr_c, maps, val, data_record = pr.load_data(pdisc.resolve(args.root, args.positives), start_dir)
    nets, encoder = ps.load_three(args)
    model, head, start_record = pr.load_start(start_dir)
    feats = pr.hook(model)
    opt = torch.optim.Adam(list(model.parameters()) + list(head.parameters()), lr=args.lr, betas=pi.BETAS)
    adversary = Adversary(args.seed)
    settings = {"code": CODE, "variant": "control plus adversarial term", "start": str(start_dir),
                "start_update": start_record["update"], "start_validation_loss_recorded": pr.START_VALIDATION_LOSS,
                "start_centre_head": str(start_dir / "centre-head.pt") + " (written at the centre run's last update, 29,750)",
                "positives": str(args.positives), **data_record, "updates": args.updates, "updates_from": args.updates_from,
                "batch": args.batch, "lr": args.lr, "betas": list(pi.BETAS), "optimiser_state": "fresh (the centre run saved none)",
                "seed": args.seed, "centre_weight": pr.CENTRE_WEIGHT, "width": model.width, "P_mean": pi.P_MEAN,
                "P_std": pi.P_STD, "sigma_data": pi.SIGMA_DATA, "val_every": args.val_every, "red_net": args.red_net,
                "blue_net": args.blue_net, "empty_net": args.empty_net,
                "checkpoint_screened": "interaction-final.pt (the weights at the last update)",
                "checkpoint_kept_rule": "interaction.pt: lowest one-application validation loss (the centre run's rule)",
                "adv_weight": args.adv_weight, "adv_ramp_updates": ADV_RAMP, "adv_loss": "hinge, mean over 16x16 patch scores",
                "adv_r1": ADV_R1, "adv_r1_every": ADV_R1_EVERY, "adv_d_lr": ADV_D_LR, "adv_d_betas": list(ADV_D_BETAS),
                "adv_seed": args.seed + ADV_SEED_OFFSET, "adv_renoise": "real x0 + sigma n_r, fake D_new + sigma n_f, sigma the "
                                                                        "example's training sigma",
                "disc": "PatchDisc: c_in(sigma) y; 3x3 s1 64, 4x4 s2 128, 3x3 s1 128, 4x4 s2 256, 1x1 to a 16x16 score grid; "
                        "LeakyReLU 0.2, no normalisation; per-layer scale and shift from Fourier(log sigma / 4) through a 2-layer MLP",
                "disc_weights": sum(p.numel() for p in adversary.disc.parameters()),
                "disc_receptive_field": receptive_field(adversary.disc),
                "order": "delta's gradient (control loss + w(u) * term against the discriminator at the update's start), then the "
                         "discriminator's step, then delta's step",
                "accuracy": f"per picture, mean patch score > 0 for real, < 0 for fake; blocks of {ACC_EVERY} updates",
                "stop_rule": f"balanced accuracy on pairs with sigma <= {ACC_SIGMA_MAX} above {STOP_ACCURACY} in each of the last "
                             f"{STOP_BLOCKS} blocks ({STOP_BLOCKS * ACC_EVERY} updates)",
                "ema": "none (as the control)"}
    gen = torch.Generator().manual_seed(args.seed)
    rgen = torch.Generator().manual_seed(args.seed + pr.ROLLOUT_SEED_OFFSET)   # unused by the control's draws; kept for draw_update
    state = {"update": 0, "seconds": 0.0, "losses": [], "centre": [], "val_curve": [], "best": {"update": None, "validation_loss": math.inf},
             "micro": (getattr(args, "micro_start", None) if args.micro_batches == "auto" else int(args.micro_batches)), "wandb_id": None,
             "val_seconds": 0.0, "eval_seconds": 0.0, "evaluations": 0, "adv_rows": [], "blocks": [], "stopped": None}
    resume_path = folder / "resume.pt"
    resumed = False
    if args.resume and resume_path.exists():
        saved = torch.load(resume_path, map_location="cpu", weights_only=False)
        if saved["updates"] != args.updates or saved["adv_weight"] != args.adv_weight:
            raise SystemExit(f"resume.pt is for weight {saved['adv_weight']} with {saved['updates']} updates")
        model.load_state_dict(saved["model"])
        head.load_state_dict(saved["head"])
        opt.load_state_dict(saved["opt"])
        gen.set_state(saved["gen"])
        rgen.set_state(saved["rgen"])
        adversary.load(saved["adversary"])
        state = saved["state"]
        resumed = True
        for name in ("updates.jsonl", "adversarial.jsonl"):        # cut the logs back to the resumed update
            log = folder / name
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
        v2 = pr.validation_loss_twice(nets, model, val)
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
        torch.save({"adv_weight": args.adv_weight, "updates": args.updates, "model": model.state_dict(), "head": head.state_dict(),
                    "opt": opt.state_dict(), "gen": gen.get_state(), "rgen": rgen.get_state(), "adversary": adversary.state(),
                    "state": state}, tmp)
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
    adv_log = open(folder / "adversarial.jsonl", "a")
    projected = False
    last = args.updates
    for update in range(first, args.updates + 1):
        tick = time.time()
        idx, sigma, noise, _, _ = pr.draw_update(gen, rgen, len(tr_x), args.batch, "control")
        x0, count = tr_x[idx].to(DEV), tr_c[idx].to(DEV)
        sigma, noise, m_idx = sigma.to(DEV), noise.to(DEV), maps[idx].to(DEV)
        n_r, n_f = adversary.draw(x0.shape)
        w = ramp(args.adv_weight, update)
        record = {"update": update, "draw": [int(idx.sum()), round(float(sigma.sum()), 4)]}
        while True:
            micro = state["micro"] or 1
            oom = False
            try:
                opt.zero_grad(set_to_none=True)
                total, cents, g_terms, d_all = 0.0, [], [], []
                for chunk in torch.arange(args.batch, device=DEV).chunk(micro):
                    loss, d_new = pi.training_loss(nets, model, x0[chunk], count[chunk], sigma[chunk], noise[chunk], return_d=True)
                    c = pr.centre_term(head, feats["h"], m_idx[chunk])
                    loss = loss + pr.CENTRE_WEIGHT * c
                    total += float(loss.detach()) / micro      # the control's loss value, recorded as the control records it
                    if w > 0:
                        g = adversary.term(d_new, sigma[chunk], n_f[chunk])
                        g_terms.append(float(g.detach()))
                        loss = loss + w * g
                    (loss / micro).backward()
                    cents.append(float(c.detach()))
                    d_all.append(d_new.detach())
                    loss = d_new = c = g = None
            except torch.cuda.OutOfMemoryError:
                if args.micro_batches != "auto" or micro >= 8:
                    raise
                oom = True
            if not oom:
                break
            loss = d_new = c = g = d_all = None
            feats.clear()
            opt.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            state["micro"] = micro * 2
            print(json.dumps({"update": update, "out_of_memory": True, "micro_batches": state["micro"]}), flush=True)
        if state["micro"] is None:
            state["micro"] = 1
        arec = adversary.step(update, x0, torch.cat(d_all), sigma, n_r, n_f)
        d_all = None
        opt.step()
        arec.update({"update": update, "weight": round(w, 6), "g_adv": round(float(np.mean(g_terms)), 6) if g_terms else None})
        record.update({"loss": round(total, 6), "centre": round(float(np.mean(cents)), 6), "weight": round(w, 6),
                       "g_adv": arec["g_adv"], "acc": round(arec["acc"], 4),
                       "acc_low": round(arec["acc_low"], 4) if "acc_low" in arec else None})
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        record["seconds"] = round(time.time() - tick, 4)
        upd_log.write(json.dumps(record) + "\n")
        upd_log.flush()
        state["losses"].append(record["loss"])
        state["centre"].append(record["centre"])
        state["adv_rows"].append(arec)
        state["update"] = update
        state["seconds"] = seconds_before + time.time() - begin
        if wb is not None and update % 10 == 0:
            wb.log({"loss": record["loss"], "centre_term": record["centre"], "adv/weight": w,
                    **({"adv/term": arec["g_adv"]} if arec["g_adv"] is not None else {})}, step=update)
        if update % ACC_EVERY == 0:
            block = block_summary(state["adv_rows"], update)
            state["adv_rows"] = []
            state["blocks"].append(block)
            adv_log.write(json.dumps(block) + "\n")
            adv_log.flush()
            print(json.dumps({"adv_block": block}), flush=True)
            if wb is not None:
                wb.log({f"adv/{k}": v for k, v in block.items() if k not in ("update", "updates") and v is not None}, step=update)
            tail = [b["acc_low"] for b in state["blocks"][-STOP_BLOCKS:]]
            if len(tail) == STOP_BLOCKS and all(a is not None and a > STOP_ACCURACY for a in tail):
                state["stopped"] = {"update": update, "rule": settings["stop_rule"], "last_blocks_acc_low": tail}
                print(json.dumps({"stopped_by_accuracy": state["stopped"]}), flush=True)
        if not projected and update - first + 1 == pdisc.TIMING_UPDATES:
            projected = True
            rate = (time.time() - begin) / pdisc.TIMING_UPDATES
            pdisc.stop_if_over(folder, {"stage": f"{CODE}-finetune", "seconds_per_update": round(rate, 5), "updates": args.updates,
                                        "updates_left": args.updates - update, "already_gpu_hours": round(state["seconds"] / 3600, 4),
                                        "other_gpu_hours": 0.0,
                                        "projected_gpu_hours": pdisc.projection(rate, args.updates - update,
                                                                                state["seconds"] / 3600, 0.0)},
                               stop_override=args.gpu_hours_stop)
        stopping = state["stopped"] is not None
        if update % args.val_every == 0 or update == args.updates or stopping:
            validate(update)
        if monitor is not None and (update % args.eval_every == 0 or update == args.updates or stopping):
            evaluate(update)
        part_over = args.part_hours is not None and time.time() - PROCESS_BEGIN > args.part_hours * 3600 and update < args.updates
        if update % args.resume_every == 0 or update == args.stop_at or stopping or part_over:
            state["seconds"] = seconds_before + time.time() - begin
            save_resume()
        if (update == args.stop_at or part_over) and not stopping:
            print(json.dumps({"stopped_at": update, "resume": str(folder / "resume.pt"),
                              "reason": "--stop-at" if update == args.stop_at else f"--part-hours {args.part_hours}"}), flush=True)
            upd_log.close()
            adv_log.close()
            if wb is not None:
                wb.finish()
            return
        if stopping:
            last = update
            break
    upd_log.close()
    adv_log.close()
    if state["adv_rows"]:                                    # a partial last block (updates not a multiple of ACC_EVERY)
        block = block_summary(state["adv_rows"], state["update"])
        state["blocks"].append(block)
        with open(folder / "adversarial.jsonl", "a") as f:
            f.write(json.dumps(block) + "\n")
        state["adv_rows"] = []
    state["seconds"] = seconds_before + time.time() - begin
    if args.updates == 0:
        state["val_curve"] = state["val_curve"][:1]
    pi.save_checkpoint(folder / "interaction-final.pt", model, settings, state["update"], state["val_curve"][-1]["validation_loss"])
    torch.save(head.state_dict(), folder / "centre-head-final.pt")
    torch.save(adversary.disc.state_dict(), folder / "disc-final.pt")
    every = pi.LOSS_CURVE_EVERY
    result = {"code": CODE, "adv_weight": args.adv_weight, "updates": args.updates, "updates_run": state["update"],
              "stopped_by_accuracy": state["stopped"], "seconds": round(state["seconds"], 1),
              "validation_seconds": round(state["val_seconds"], 1), "eval_seconds": round(state["eval_seconds"], 1),
              "evaluations": state["evaluations"], "micro_batches": state["micro"],
              "validation_loss_at_start": state.get("validation_loss_at_start"), "loss_curve_every": every,
              "loss_curve": [round(float(np.mean(state["losses"][i:i + every])), 6) for i in range(0, len(state["losses"]), every)],
              "centre_curve": [round(float(np.mean(state["centre"][i:i + every])), 6) for i in range(0, len(state["centre"]), every)],
              "adversarial_blocks": state["blocks"], "validation_curve": state["val_curve"], "best_update": state["best"]["update"],
              "best_validation_loss": round(state["best"]["validation_loss"], 6),
              "final_validation_loss": state["val_curve"][-1]["validation_loss"],
              "final_validation_loss_twice": state["val_curve"][-1]["validation_loss_twice"],
              "checkpoint": str(folder / "interaction.pt"), "final_checkpoint": str(folder / "interaction-final.pt"),
              "settings": settings, "device": ps.device_name(), "wandb_run": wb.url if wb is not None else None}
    (folder / "train.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({k: result[k] for k in ("adv_weight", "updates", "updates_run", "stopped_by_accuracy", "seconds",
                                             "micro_batches", "validation_loss_at_start", "final_validation_loss")}), flush=True)
    if wb is not None:
        wb.finish()


# ---------------------------------------------------------------------------------------------------------------------------------------
# checks


def run_train(argv):
    """One training through this file's or paper1_rollout_train's parser, in this process."""
    which, rest = argv[0], argv[1:]
    if which == "control":
        a = pr.build_parser().parse_args(["train", "--variant", "control"] + rest)
        pr.cmd_train(a)
    else:
        a = build_parser().parse_args(["train"] + rest)
        cmd_train(a)


def losses(folder):
    rows = [json.loads(x) for x in (folder / "updates.jsonl").read_text().splitlines() if x]
    return rows, json.loads((folder / "train.json").read_text())


def compare_losses(a, b):
    (ra, ta), (rb, tb) = losses(a), losses(b)
    same_draws = [r["draw"] for r in ra] == [r["draw"] for r in rb]
    rel = [abs(x["loss"] - y["loss"]) / max(1e-9, abs(x["loss"])) for x, y in zip(ra, rb)]
    v0a, v0b = ta["validation_curve"][0]["validation_loss"], tb["validation_curve"][0]["validation_loss"]
    return {"a": str(a), "b": str(b), "updates": [len(ra), len(rb)], "same_draws": same_draws,
            "max_relative_loss_difference": max(rel) if rel else None, "per_update_relative_difference": [float(f"{v:.3g}") for v in rel],
            "validation_loss_update0": [v0a, v0b], "losses_a": [r["loss"] for r in ra], "losses_b": [r["loss"] for r in rb]}


def cmd_checks(args):
    folder = ps.run_dir(args)
    rel = args.run
    if args.split_from:                                      # the control's split on this partition, from its plan
        args.micro_batches = str(json.loads(pdisc.resolve(args.root, args.split_from).read_text())["per_variant"]["control"]["micro_batches"])
    common = ["--root", args.root, "--no-wandb", "--eval-every", "0", "--micro-batches", args.micro_batches]
    out_split = args.micro_batches
    out = {"tolerance_relative": CHECK_TOL, "micro_batches": out_split, "split_from": args.split_from}
    # (1) the discriminator's receptive field and size
    disc = PatchDisc().to(DEV)
    rf = receptive_field(disc)
    out["receptive_field"] = rf
    out["disc_weights"] = sum(p.numel() for p in disc.parameters())
    out["receptive_field_pass"] = rf["height"] == RF_EXPECTED and rf["width"] == RF_EXPECTED and rf["grid"] == [16, 16]
    # (2) weight 0 against the control, and the control against itself
    n = str(args.check_updates)
    run_train(["control", "--run", f"{rel}/control-a", "--updates", n] + common)
    run_train(["control", "--run", f"{rel}/control-b", "--updates", n] + common)
    run_train(["adv", "--run", f"{rel}/adv0", "--updates", n, "--adv-weight", "0"] + common)
    floor = compare_losses(folder / "control-a", folder / "control-b")
    zero = compare_losses(folder / "control-a", folder / "adv0")
    out["control_against_itself"] = floor
    out["weight0_against_control"] = zero
    out["weight0_pass"] = bool(zero["same_draws"] and zero["max_relative_loss_difference"] <= CHECK_TOL
                               and abs(zero["validation_loss_update0"][0] - zero["validation_loss_update0"][1])
                               <= CHECK_TOL * abs(zero["validation_loss_update0"][0]))
    _, tz = losses(folder / "adv0")
    out["weight0_disc_blocks"] = tz["adversarial_blocks"]
    # (3) the smoke at weight 0.03: straight against stopped at half and resumed
    m, half = str(args.smoke_updates), str(args.smoke_updates // 2)
    smoke = ["--updates", m, "--adv-weight", "0.03", "--resume-every", half]
    run_train(["adv", "--run", f"{rel}/smoke-straight"] + smoke + common)
    run_train(["adv", "--run", f"{rel}/smoke-resumed", "--stop-at", half] + smoke + common)
    run_train(["adv", "--run", f"{rel}/smoke-resumed", "--resume"] + smoke + common)
    a, b = folder / "smoke-straight", folder / "smoke-resumed"
    sm = compare_losses(a, b)
    wa = torch.load(a / "interaction-final.pt", map_location="cpu")["delta"]
    wb = torch.load(b / "interaction-final.pt", map_location="cpu")["delta"]
    da, db = torch.load(a / "disc-final.pt", map_location="cpu"), torch.load(b / "disc-final.pt", map_location="cpu")
    sm["max_abs_delta_weight_difference"] = max(float((wa[k].float() - wb[k].float()).abs().max()) for k in wa)
    sm["max_abs_disc_weight_difference"] = max(float((da[k].float() - db[k].float()).abs().max()) for k in da)
    ra, rb = losses(a)[0], losses(b)[0]
    sm["g_adv_a"], sm["g_adv_b"] = [r["g_adv"] for r in ra], [r["g_adv"] for r in rb]
    sm["finite"] = all(math.isfinite(r["loss"]) for r in ra + rb)
    sm["blocks_straight"] = losses(a)[1]["adversarial_blocks"]
    out["smoke_resume"] = sm
    out["smoke_resume_pass"] = bool(sm["same_draws"] and sm["finite"] and sm["max_abs_delta_weight_difference"] < 1e-2
                                    and sm["updates"][0] == sm["updates"][1] == args.smoke_updates)
    out["pass"] = bool(out["receptive_field_pass"] and out["weight0_pass"] and out["smoke_resume_pass"])
    out["device"] = ps.device_name()
    (folder / "checks.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: out[k] for k in ("receptive_field", "disc_weights", "receptive_field_pass", "weight0_pass",
                                           "smoke_resume_pass", "pass")}, indent=1), flush=True)
    print(json.dumps({"weight0_max_rel": zero["max_relative_loss_difference"], "floor_max_rel": floor["max_relative_loss_difference"],
                      "smoke_max_rel": sm["max_relative_loss_difference"],
                      "smoke_delta_wdiff": sm["max_abs_delta_weight_difference"]}), flush=True)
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
        p.add_argument("--start", default=str(pr.START))
        p.add_argument("--positives", default=str(pr.POSITIVES))
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--micro-batches", default="auto")

    p = sub.add_parser("train")
    common(p)
    p.add_argument("--adv-weight", type=float, required=True, help="the weight the ramp reaches at update 2,000")
    p.add_argument("--updates", type=int, default=None)
    p.add_argument("--updates-from", help="the control's plan.json (its updates)")
    p.add_argument("--batch", type=int, default=pi.BATCH)
    p.add_argument("--lr", type=float, default=pi.LR)
    p.add_argument("--val-every", type=int, default=pi.VAL_EVERY)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--resume-every", type=int, default=pr.RESUME_EVERY)
    p.add_argument("--stop-at", type=int, default=None)
    p.add_argument("--gpu-hours-stop", type=float, default=None,
                   help="default: the plan's converted stop (gpu_hours_stop) when --updates-from has one, else 12")
    p.add_argument("--part-hours", type=float, default=None,
                   help="save resume.pt and exit 0 after this many hours (one-day parts on batch; the next part resumes)")
    p.add_argument("--eval-every", type=int, default=1000 if os.environ.get("TRAIN_MONITOR") == "1" else 0)
    p.add_argument("--eval-seeds", type=int, default=48)
    p.add_argument("--eval-split", default=str(ROOT / "paper1-first-lone-red" / "split.json"))
    p.add_argument("--no-wandb", dest="wandb", action="store_false")
    p.add_argument("--wandb-title", default=None)
    p.add_argument("--wandb-notes", default=None)
    p.add_argument("--wandb-tags", default=None)
    p.add_argument("--wandb-group", default=None)
    p = sub.add_parser("checks")
    common(p)
    p.add_argument("--check-updates", type=int, default=20)
    p.add_argument("--smoke-updates", type=int, default=100)
    p.add_argument("--split-from", help="a plan.json whose per_variant control micro_batches sets the split of every check run")
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    {"train": cmd_train, "checks": cmd_checks}[args.stage](args)


if __name__ == "__main__":
    main()
