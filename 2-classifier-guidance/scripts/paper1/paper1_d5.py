#!/usr/bin/env python3
"""Paper 1, design D5: the minimum joint set pilot at 100 and 500 scenes (artifacts/notes/paper-1-investigation/
review-experiment-designs.md, section "D5: the minimum joint set pilot, 100 and 500 scenes", commit 95dee0cd; approved on
supervisor.md, entry "the owner gave their direct yes ... EXP-G-06 ... and D5"), run under the EXP-G-04 protocol
(artifacts/notes/paper-1-investigation/protocols/G-04-minimum-joint-set-protocol.md). The bar and the prediction are the design's;
this file holds no threshold and writes no verdict. It imports paper1_interaction.py, paper1_joint_model.py, paper1_sample.py,
paper1_disc.py, investigation/exp_f_common.py and investigation/qi_measure.py and changes none of them.

The five trainings (one draw, draw 0, as the design fixes):
  paper1-d5-corr-n100    the correction with its centre head on d0-n100 (11, 35, 54 scenes at counts 1, 2, 3)
  paper1-d5-corr-n500    the same on d0-n500 (53, 178, 269)
  paper1-d5-joint-n100   the joint model from scratch (the P1-p recipe) on d0-n100
  paper1-d5-joint-n500   the same on d0-n500
  paper1-d5-joint-full   the same on the whole training part (6,546 scenes), the protocol's target run
Within a size only the model differs: the same scene list, the same 300 validation scenes, the same checkpoint rule.

The protocol's budget and checkpoint rule (protocol.json "budget"), the same for every run:
  corrections   up to 16,000 updates (UPDATES); validation every 250 updates and at update 0 (where the correction is 0 and the
                guess is the plain sum); interaction.pt keeps the lowest validation loss
  joint models  up to 2 million images: 7,750 updates of 256 = 1,984,000 images (JOINT_IMAGES), the last whole 250-update
                checkpoint at or below 2 million; an EMA snapshot every 250 updates (64,000 images, SNAPSHOT_IMAGES); the kept
                snapshot has the lowest validation loss
  validation    the 300 scenes of paper1-g04-subsets/validation-300.txt, through paper1_interaction.validation_set (seed 12345, 4
                fixed noise draws per scene) and the weighted error lambda(sigma) (D - x0)^2, so the two models' losses share one scale
                (paper1_interaction.validation_loss for the correction, paper1_joint_model.joint_validation_loss for the joint model)

The correction's recipe (paper1-methodA-joint4-w192-u48k-centre's train.json settings, the method as trained): paper1_interaction's
Method A delta at width 192 with the centre head (a 1 by 1 convolution from delta's last 64 by 64 block to red's and blue's centre maps,
paper1-pack-joint4-touching/centre-maps.pt, weight 10), batch 64, Adam at 2e-4 with betas (0.9, 0.99), seed 0, the three frozen experts
of that run, patience 8,000 (training stops at a validation reading 8,000 or more updates after the lowest so far; the kept checkpoint's
rule is unchanged). The start and the draws follow paper1_interaction.cmd_train line for line: torch.manual_seed(seed), delta, then
the head; every update draws the scene indices, sigma and noise from one CPU generator seeded with the seed, in that order. Changes,
each forced by the protocol or the card: the training scenes are the subset's (not the pack minus its held-out tenth); validation is
on the 300 (not the 728); 16,000 updates (not 48,000); no in-training picture monitor (it changes no weight); on a 12 GB card each
update may run as equal chunks with the gradients added (--micro-batches; the split is checked by corr-split-check); resume.pt and
one-day parts (--part-hours).

The joint model's recipe (paper1_joint_model.py, P1-p, paper1-joint-rival/train.json "recipe"): EDM2's train_edm2.py through
method_search/edm2_scaled_ramp.py, preset edm2-img64-xs, batch 256, seed 20261124, the six-number label (red's count one-hot, then
blue's), the 0.100 power-function EMA's snapshots. The learning-rate ramp keeps P1-p's own length (M7_NIMG = 4,014,080, P1-p's
duration), so these runs follow P1-p's schedule image for image and stop at 1,984,000 images. Changes: the data (the subset's scenes,
packed as P1-p packed its 6,546); the stop (the protocol's image budget in place of P1-p's 5.95 GPU-hours); snapshots every 64,000
images (M10_SNAPSHOT_AT) in place of 250,880; images per pass --batch-gpu (64 on a 12 GB card, P1-p 128), which EDM2 accumulates
into the same 256 per update; one-day parts (EDM2 resumes from its latest training-state file).

Sampling (the protocol's metric M: single try, no repair, no best of N): the correction through paper1_interaction.py sample with the
correction applied twice per step (--delta-applications 2, as P1-ba's 1,500 and 3,000-scene corrections were drawn, the numbers the
design's prediction quotes); the joint model through paper1_joint_model.py sample (EDM2's 32-step Heun at each seed's own starting
noise). Both on the 384 tuning touching cases (split.json tuning, first 128 per count) and the 626 evaluation touching cases.

Subcommands (outputs under /datasets/mmolefe/poe_repair_min/paper1/<run>/; nothing is overwritten):
  corr-train         one correction training (or one part of it); --subset d0-n100 | d0-n500
  corr-split-check   update 1 of a correction run unsplit and split into --micro chunks, on the CPU (with --cpu) or the GPU; writes
                     <run>/split-<device>.pt with the gradients
  corr-split-compare the CPU split and unsplit gradients against each other (SPLIT_TOL_GRAD, SPLIT_TOL_LOSS) and the GPU split
                     against the CPU unsplit (reported only: TF32 convolutions on the GPU)
  corr-compare       a straight smoke run against one stopped and resumed: identical draws and weights within RESUME_TOL
  joint-pack         the subset's scenes (or --subset full: the 6,546) as an EDM2 dataset zip with the six-number labels
  joint-split-check  EDM2's accumulation arithmetic on the CPU: one update's gradient over 64 images as 1 x 64 and as 4 x 16, each
                     round's summed loss divided by the update's 64 (training_loop.py line 225's rule), fixed sigma and noise
  joint-train        one joint training (or one part of it); a part started after the run finished exits at once
  joint-validate     every 0.100 snapshot's validation loss on the 300; validation.json names the kept one (the file
                     paper1_joint_model.py sample reads)
  read               the protocol's reads on all five models (see cmd_read)

Usage: launch_d5.sh holds the real lines.
"""
import os
import sys

if "--cpu" in sys.argv:                               # corr-split-check --cpu: the reference on the CPU
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import hashlib
import json
import math
import re
import subprocess
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "investigation"))
import paper1_sample as ps  # noqa: E402
import paper1_disc as pdisc  # noqa: E402
import paper1_interaction as pi  # noqa: E402
import paper1_joint_model as pjm  # noqa: E402

DEV = ps.DEV
ROOT = ps.PAPER1_ROOT
PROCESS_BEGIN = time.time()
PACK = ROOT / "paper1-pack-joint4-touching" / "s1"
SUBSETS = ROOT / "paper1-g04-subsets"
VALIDATION = SUBSETS / "validation-300.txt"
PROTOCOL = ROOT / "paper1-exp-g04-protocol" / "protocol.json"
PROTOCOL_SHA = "1725fe98ba92df02eedc6f851b8787d384f5aa73c8f27184c907c204081829b0"   # G-04 protocol document, "The files"
SUBSETS_SHA = "632bd5201a5c194bba806cac955b6b4912bcb41e03d773d5f69dd7d34fc9dba8"
CENTRE_RUN = ROOT / "paper1-methodA-joint4-w192-u48k-centre"                         # the method's recipe, read from its train.json
JOINT_RIVAL = ROOT / "paper1-joint-rival"                                           # P1-p
SPLIT = ROOT / "paper1-first-lone-red" / "split.json"

RUNS = {"corr-n100": ("correction", "d0-n100"), "corr-n500": ("correction", "d0-n500"),
        "joint-n100": ("joint", "d0-n100"), "joint-n500": ("joint", "d0-n500"), "joint-full": ("joint", "full")}
PER_COUNT = {"d0-n100": [11, 35, 54], "d0-n500": [53, 178, 269], "full": [699, 2321, 3526]}

# The protocol's budget (protocol.json "budget")
UPDATES = 16000
VAL_EVERY = 250
JOINT_BATCH = 256
JOINT_IMAGES = 1984000                 # 7,750 updates of 256: the last 250-update checkpoint at or below 2,000,000 images
SNAPSHOT_IMAGES = VAL_EVERY * JOINT_BATCH   # 64,000
JOINT_CHECKPOINT_IMAGES = 512000       # EDM2 training-state for resuming (a multiple of 1,024 and of 256)
JOINT_RAMP_IMAGES = 4014080            # P1-p's duration, which set its learning-rate ramp (M7_NIMG)

# The method's recipe (paper1-methodA-joint4-w192-u48k-centre/train.json settings)
WIDTH = 192
CENTRE_WEIGHT = 10.0
PATIENCE = 8000
SEED = 0
RESUME_EVERY = 500

# Checks, fixed before any check is run
SPLIT_TOL_GRAD = 1e-4                  # corr-split-compare: CPU split against CPU unsplit, relative L2 difference of the gradient
SPLIT_TOL_LOSS = 1e-6                  # and absolute difference of the loss
JOINT_SPLIT_TOL_GRAD = 1e-4            # joint-split-check: the same on EDM2's arithmetic
RESUME_TOL = 1e-3                      # corr-compare: relative L2 difference of the final weights (GPU nondeterminism only)


# ---------------------------------------------------------------------------------------------------------------------------------------
# The scenes


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_protocol():
    """The protocol's files are the ones its document names (SHA-256)."""
    for path, want in ((PROTOCOL, PROTOCOL_SHA), (SUBSETS / "subsets.json", SUBSETS_SHA)):
        if sha256_file(path) != want:
            raise SystemExit(f"{path} does not have the SHA-256 the protocol document records")
    proto = json.loads(PROTOCOL.read_text())
    if sha256_file(VALIDATION) != proto["validation_file"]["sha256"]:
        raise SystemExit("validation-300.txt differs from protocol.json")
    return proto


def subset_names(subset, proto, names_all=None):
    """The training scene names of a subset (pack names count-<k>/<number>.png), checked against protocol.json."""
    if subset == "full":
        pics, _, names = pdisc.load_folder(PACK) if names_all is None else names_all
        train_idx, val_idx = pi.split_scenes(pics, names)
        rival = json.loads((JOINT_RIVAL / "pack.json").read_text())
        if sorted(names[i] for i in val_idx) != sorted(rival["validation_names"]):
            raise SystemExit("the split differs from paper1-joint-rival/pack.json")
        out = [names[i] for i in train_idx]
    else:
        rec = proto["subset_files"][subset]
        if sha256_file(rec["file"]) != rec["sha256"]:
            raise SystemExit(f"{rec['file']} differs from protocol.json")
        out = [ln for ln in Path(rec["file"]).read_text().splitlines() if ln]
    per = [sum(n.startswith(f"count-{k}/") for n in out) for k in (1, 2, 3)]
    if per != PER_COUNT[subset] or len(set(out)) != len(out):
        raise SystemExit(f"{subset}: per count {per}, expected {PER_COUNT[subset]} distinct scenes")
    val = validation_names()
    if set(out) & set(val):
        raise SystemExit(f"{subset}: {len(set(out) & set(val))} scenes are also validation scenes")
    return out


def validation_names():
    return [ln for ln in VALIDATION.read_text().splitlines() if ln]


def load_scenes(subset, proto):
    """(train pictures, train counts, train names, validation set, validation names) from the pack."""
    pics, counts, names = pdisc.load_folder(PACK)
    where = {n: i for i, n in enumerate(names)}
    train = subset_names(subset, proto, (pics, counts, names))
    vnames = validation_names()
    ti = [where[n] for n in train]
    vi = [where[n] for n in vnames]
    return pics[ti], counts[ti], train, pi.validation_set(pics[vi], counts[vi]), vnames


# ---------------------------------------------------------------------------------------------------------------------------------------
# The correction


def build_correction(seed=SEED, width=WIDTH):
    """paper1_interaction.cmd_train's start for --centre-weight: the seed, delta, then the head; the head's input is hooked."""
    torch.manual_seed(seed)
    model = pi.InteractionNet(width).to(DEV).train()
    head = nn.Conv2d(width, 2, 1).to(DEV).train()
    feats = {}
    model.dec[-1].register_forward_hook(lambda m, i, o: feats.__setitem__("h", o))
    return model, head, feats


def draw_update(gen, n_train, batch):
    """cmd_train's draws, in its order: scene indices (with replacement), sigma, noise."""
    idx = torch.randint(n_train, (batch,), generator=gen)
    sigma = pi.draw_sigma(batch, gen)
    noise = torch.randn((batch, 3, 64, 64), generator=gen)
    return idx, sigma, noise


def update_loss(nets, model, head, feats, x0, count, sigma, noise, maps, micro):
    """One update's loss, run as `micro` equal chunks with (chunk loss / micro) backpropagated: training_loss and the centre term are
    means over the chunk, so the gradients add to the whole batch's. Returns (loss, centre term), each the batch's mean."""
    total, centre = 0.0, 0.0
    for chunk in torch.arange(len(x0), device=x0.device).chunk(micro):
        loss = pi.training_loss(nets, model, x0[chunk], count[chunk], sigma[chunk], noise[chunk])
        c = ((head(feats["h"]) - maps[chunk]) ** 2).mean()
        ((loss + CENTRE_WEIGHT * c) / micro).backward()
        total += float((loss + CENTRE_WEIGHT * c).detach()) / micro
        centre += float(c.detach()) / micro
    return total, centre


def recipe_check():
    """The centre run's recorded recipe, the one this file trains (settings that are not the protocol's)."""
    s = json.loads((CENTRE_RUN / "train.json").read_text())["settings"]
    want = {"batch": pi.BATCH, "lr": pi.LR, "betas": list(pi.BETAS), "seed": SEED, "width": WIDTH, "centre_weight": CENTRE_WEIGHT,
            "patience": PATIENCE, "val_every": VAL_EVERY, "red_net": str(ps.RED_NET), "blue_net": str(ps.BLUE_NET),
            "empty_net": str(ps.EMPTY_NET), "centre_maps": str(pi.CENTRE_MAPS)}
    diff = {k: (s.get(k), v) for k, v in want.items() if s.get(k) != v}
    if diff:
        raise SystemExit(f"the centre run's recipe differs from this file's: {diff}")
    return {k: s[k] for k in want}


def cmd_corr_train(args):
    folder = ps.run_dir(args)
    if (folder / "train.json").exists():
        print(json.dumps({"finished": str(folder / "train.json"), "note": "already trained; nothing run"}), flush=True)
        return
    proto = check_protocol()
    recipe = recipe_check()
    tr_x, tr_c, train_names, val, vnames = load_scenes(args.subset, proto)
    maps, saved_maps = pi.centre_maps(train_names, pi.CENTRE_MAPS)
    nets, _ = ps.load_three(args)
    model, head, feats = build_correction(args.seed)
    opt = torch.optim.Adam(list(model.parameters()) + list(head.parameters()), lr=pi.LR, betas=pi.BETAS)
    gen = torch.Generator().manual_seed(args.seed)
    settings = {"design": "D5", "protocol": "EXP-G-04", "model": "correction with its centre head (the method)",
                "subset": args.subset, "train_scenes": len(train_names), "train_names": train_names,
                "train_per_count": PER_COUNT[args.subset], "validation_file": str(VALIDATION), "validation_scenes": len(vnames),
                "validation_rule": "paper1_interaction.validation_set (seed 12345, 4 draws) and validation_loss",
                "updates": args.updates, "val_every": args.val_every, "patience": args.patience, "batch": pi.BATCH, "lr": pi.LR,
                "betas": list(pi.BETAS), "seed": args.seed, "width": WIDTH, "centre_weight": CENTRE_WEIGHT,
                "centre_maps": str(pi.CENTRE_MAPS), "centre_maps_mismatched": len(saved_maps["mask_check"]["mismatched"]),
                "P_mean": pi.P_MEAN, "P_std": pi.P_STD, "sigma_data": pi.SIGMA_DATA, "red_net": args.red_net,
                "blue_net": args.blue_net, "empty_net": args.empty_net, "recipe_from": str(CENTRE_RUN / "train.json"),
                "recipe_checked": recipe, "delta_weights": pi.weight_count(model),
                "kept_rule": "interaction.pt: the lowest validation loss on the 300, readings every 250 updates and at update 0",
                "monitor": "none (the in-training picture monitor changes no weight)"}
    state = {"update": 0, "seconds": 0.0, "losses": [], "centre": [], "val_curve": [], "best": {"update": None, "validation_loss": math.inf},
             "micro": None if args.micro_batches == "auto" else int(args.micro_batches), "wandb_id": None, "stopped_early_at": None,
             "draws": []}
    resume_path = folder / "resume.pt"
    resumed = False
    if resume_path.exists():
        if not args.resume:
            raise SystemExit(f"{resume_path} exists; pass --resume to continue it (nothing is overwritten)")
        saved = torch.load(resume_path, map_location="cpu", weights_only=False)
        if saved["subset"] != args.subset or saved["updates"] != args.updates:
            raise SystemExit("resume.pt is for another subset or update count")
        model.load_state_dict(saved["model"])
        head.load_state_dict(saved["head"])
        opt.load_state_dict(saved["opt"])
        gen.set_state(saved["gen"])
        state = saved["state"]
        resumed = True
        print(json.dumps({"resumed_at": state["update"]}), flush=True)
    elif (folder / "interaction.pt").exists():
        raise SystemExit(f"{folder} already holds a run's checkpoint; nothing is overwritten")
    print(json.dumps({k: v for k, v in settings.items() if k != "train_names"}), flush=True)

    wb = None
    if args.wandb:
        try:
            import wandb
            labels = pi.wandb_labels(args)
            if state["wandb_id"]:
                labels.update(id=state["wandb_id"], resume="allow")
            wb = wandb.init(entity=pi.WANDB_ENTITY, project=pi.WANDB_PROJECT, job_type="paper1-d5",
                            config={k: v for k, v in settings.items() if k != "train_names"}, **labels)
            state["wandb_id"] = wb.id
        except Exception as error:
            print(json.dumps({"wandb": f"not logging: {error}"}), flush=True)

    def validate(update):
        model.eval()
        v = pi.validation_loss(nets, model, val)
        model.train()
        state["val_curve"].append({"update": update, "validation_loss": round(v, 6)})
        if v < state["best"]["validation_loss"]:
            state["best"].update(update=update, validation_loss=v)
            pi.save_checkpoint(folder / "interaction.pt", model, settings, update, v)
        print(json.dumps({"update": update, "validation_loss": round(v, 6), "best_update": state["best"]["update"]}), flush=True)
        if wb is not None:
            wb.log({"validation_loss": v}, step=update)

    def save_resume():
        tmp = folder / "resume.pt.tmp"
        torch.save({"subset": args.subset, "updates": args.updates, "model": model.state_dict(), "head": head.state_dict(),
                    "opt": opt.state_dict(), "gen": gen.get_state(), "state": state}, tmp)
        os.replace(tmp, resume_path)

    if not resumed:
        validate(0)                                          # delta is 0 here: the plain sum's own validation loss
        save_resume()                                        # a part that fails before update 500 resumes from here
    begin, seconds_before = time.time(), state["seconds"]
    for update in range(state["update"] + 1, args.updates + 1):
        idx, sigma, noise = draw_update(gen, len(tr_x), pi.BATCH)
        state["draws"].append([int(idx.sum()), round(float(sigma.sum()), 4)])
        x0, count = tr_x[idx].to(DEV), tr_c[idx].to(DEV)
        sigma, noise, m_idx = sigma.to(DEV), noise.to(DEV), maps[idx].to(DEV)
        while True:
            micro = state["micro"] or 1
            try:
                opt.zero_grad(set_to_none=True)
                loss, centre = update_loss(nets, model, head, feats, x0, count, sigma, noise, m_idx, micro)
                break
            except torch.cuda.OutOfMemoryError:
                if args.micro_batches != "auto" or micro >= 8:
                    raise
            feats.clear()
            opt.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            state["micro"] = micro * 2
            print(json.dumps({"update": update, "out_of_memory": True, "micro_batches": state["micro"]}), flush=True)
        if state["micro"] is None:
            state["micro"] = 1
        opt.step()
        state["losses"].append(loss)
        state["centre"].append(centre)
        state["update"] = update
        if wb is not None and update % 10 == 0:
            wb.log({"loss": float(np.mean(state["losses"][-10:])), "centre_term": float(np.mean(state["centre"][-10:]))}, step=update)
        if update % args.val_every == 0 or update == args.updates:
            validate(update)
        stop_now = (args.patience > 0 and state["val_curve"][-1]["update"] == update
                    and update - state["best"]["update"] >= args.patience)
        if stop_now:
            state["stopped_early_at"] = update
            print(json.dumps({"stopped_early_at": update, "best_update": state["best"]["update"], "patience": args.patience}), flush=True)
            break
        part_over = args.part_hours is not None and time.time() - PROCESS_BEGIN > args.part_hours * 3600 and update < args.updates
        if update % RESUME_EVERY == 0 or update == args.stop_at or part_over:
            state["seconds"] = seconds_before + time.time() - begin
            save_resume()
        if update == args.stop_at or part_over:
            print(json.dumps({"stopped_at": update, "resume": str(resume_path),
                              "reason": "--stop-at" if update == args.stop_at else f"--part-hours {args.part_hours}"}), flush=True)
            if wb is not None:
                wb.finish()
            return
    state["seconds"] = seconds_before + time.time() - begin
    pi.save_checkpoint(folder / "interaction-final.pt", model, settings, state["update"], state["val_curve"][-1]["validation_loss"])
    torch.save(head.state_dict(), folder / "centre-head-final.pt")
    every = pi.LOSS_CURVE_EVERY
    result = {"design": "D5", "run": args.run, "subset": args.subset, "updates": state["update"], "updates_asked": args.updates,
              "stopped_early_at": state["stopped_early_at"], "seconds": round(state["seconds"], 1), "micro_batches": state["micro"],
              "loss_curve_every": every,
              "loss_curve": [round(float(np.mean(state["losses"][i:i + every])), 6) for i in range(0, len(state["losses"]), every)],
              "centre_curve": [round(float(np.mean(state["centre"][i:i + every])), 6) for i in range(0, len(state["centre"]), every)],
              "validation_curve": state["val_curve"], "validation_loss_plain_sum": state["val_curve"][0]["validation_loss"],
              "best_update": state["best"]["update"], "best_validation_loss": round(state["best"]["validation_loss"], 6),
              "checkpoint": str(folder / "interaction.pt"), "final_checkpoint": str(folder / "interaction-final.pt"),
              "draw_checksums_first_100": state["draws"][:100], "settings": settings, "device": ps.device_name(),
              "wandb_run": wb.url if wb is not None else None}
    (folder / "train.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({k: result[k] for k in ("updates", "stopped_early_at", "seconds", "micro_batches", "best_update",
                                             "best_validation_loss", "validation_loss_plain_sum")}), flush=True)
    if wb is not None:
        wb.summary.update({"best_update": result["best_update"], "best_validation_loss": result["best_validation_loss"]})
        wb.finish()


def cmd_check_finished(args):
    """Exit 1 unless the run's training finished (train.json written), so a picture job never samples a half-trained run."""
    folder = Path(args.root) / args.run
    if not (folder / "train.json").exists():
        raise SystemExit(f"{folder} has no train.json: the training has not finished")
    print(json.dumps({"finished": str(folder / "train.json")}), flush=True)


def cmd_corr_split_check(args):
    """Update 1 of a d0-n100 correction run: the gradient unsplit and split (on the CPU both; on the GPU the split only)."""
    folder = ps.run_dir(args)
    device = "cpu" if args.cpu else "gpu"
    target = folder / f"split-{device}.pt"
    if target.exists():
        raise SystemExit(f"{target} exists")
    proto = check_protocol()
    tr_x, tr_c, train_names, _, _ = load_scenes("d0-n100", proto)
    maps, _ = pi.centre_maps(train_names, pi.CENTRE_MAPS)
    nets, _ = ps.load_three(args)
    out = {}
    for micro in ([1, args.micro] if args.cpu else [args.micro]):
        model, head, feats = build_correction(SEED)
        gen = torch.Generator().manual_seed(SEED)
        idx, sigma, noise = draw_update(gen, len(tr_x), pi.BATCH)
        loss, _ = update_loss(nets, model, head, feats, tr_x[idx].to(DEV), tr_c[idx].to(DEV), sigma.to(DEV), noise.to(DEV),
                              maps[idx].to(DEV), micro)
        grads = torch.cat([p.grad.detach().flatten().cpu().double() for p in list(model.parameters()) + list(head.parameters())])
        out[micro] = {"loss": loss, "grad": grads}
        print(json.dumps({"device": device, "micro": micro, "loss": loss, "grad_norm": float(grads.norm())}), flush=True)
    torch.save({"device": device, "micro": args.micro, "results": out, "draw": [int(idx.sum()), float(sigma.sum())],
                "device_name": ps.device_name()}, target)


def cmd_corr_split_compare(args):
    folder = ps.run_dir(args)
    cpu = torch.load(folder / "split-cpu.pt", weights_only=False)
    gpu = torch.load(folder / "split-gpu.pt", weights_only=False)
    m = cpu["micro"]
    ref = cpu["results"][1]
    rel = lambda a, b: float((a - b).norm() / b.norm())
    out = {"micro": m, "draws_equal": cpu["draw"] == gpu["draw"],
           "cpu_split_vs_unsplit": {"relative_gradient_difference": rel(cpu["results"][m]["grad"], ref["grad"]),
                                    "loss_difference": abs(cpu["results"][m]["loss"] - ref["loss"])},
           "gpu_split_vs_cpu_unsplit": {"relative_gradient_difference": rel(gpu["results"][m]["grad"], ref["grad"]),
                                        "loss_difference": abs(gpu["results"][m]["loss"] - ref["loss"]),
                                        "device": gpu["device_name"], "note": "reported only: the GPU's TF32 convolutions"},
           "rule": f"pass: CPU split against CPU unsplit, relative gradient difference below {SPLIT_TOL_GRAD} and loss difference "
                   f"below {SPLIT_TOL_LOSS}, with identical draws"}
    c = out["cpu_split_vs_unsplit"]
    out["passed"] = bool(out["draws_equal"] and c["relative_gradient_difference"] < SPLIT_TOL_GRAD and c["loss_difference"] < SPLIT_TOL_LOSS)
    (folder / "split-check.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out), flush=True)
    if not out["passed"]:
        raise SystemExit(1)


def cmd_corr_compare(args):
    """A straight smoke run (a) against one stopped and resumed (b): the same draws and final weights within RESUME_TOL."""
    a, b = (pdisc.resolve(args.root, x) for x in (args.a, args.b))
    ta, tb = (json.loads((x / "train.json").read_text()) for x in (a, b))
    wa = torch.load(a / "interaction-final.pt", map_location="cpu")["delta"]
    wb_ = torch.load(b / "interaction-final.pt", map_location="cpu")["delta"]
    fa = torch.cat([v.flatten().double() for v in wa.values()])
    fb = torch.cat([v.flatten().double() for v in wb_.values()])
    out = {"a": str(a), "b": str(b), "draws_equal": ta["draw_checksums_first_100"] == tb["draw_checksums_first_100"],
           "updates": [ta["updates"], tb["updates"]],
           "relative_weight_difference": float((fa - fb).norm() / fa.norm()),
           "validation_curves": [ta["validation_curve"], tb["validation_curve"]], "rule": f"pass: draws equal, weights within {RESUME_TOL}"}
    out["passed"] = bool(out["draws_equal"] and out["relative_weight_difference"] < RESUME_TOL and ta["updates"] == tb["updates"])
    folder = ps.run_dir(args)
    (folder / "resume-check.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "validation_curves"}), flush=True)
    if not out["passed"]:
        raise SystemExit(1)


# ---------------------------------------------------------------------------------------------------------------------------------------
# The joint model


def cmd_joint_pack(args):
    folder = ps.run_dir(args)
    zpath = folder / "joint-train.zip"
    if zpath.exists():                                       # a later part of the same run: the pack is kept as it is
        rec = json.loads((folder / "pack.json").read_text())
        if rec["subset"] != args.subset or rec["zip_sha256"] != sha256_file(zpath):
            raise SystemExit(f"{zpath} exists and is not {args.subset}'s recorded pack")
        print(json.dumps({"pack": str(zpath), "note": "exists; kept"}), flush=True)
        return
    proto = check_protocol()
    names = subset_names(args.subset, proto)
    labels = []
    tmp = folder / "joint-train.zip.tmp"
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_STORED) as z:
        for n in names:
            z.write(PACK / n, n)
            k = int(n.split("/")[0].split("-")[1])
            labels.append([n, pjm.labels6(torch.tensor([k]), torch.tensor([k]))[0].tolist()])
        z.writestr("dataset.json", json.dumps({"labels": labels}))
    os.replace(tmp, zpath)
    record = {"design": "D5", "subset": args.subset, "positives": str(PACK), "train_scenes": len(names),
              "train_per_count": PER_COUNT[args.subset], "train_names": names, "zip": str(zpath), "zip_sha256": sha256_file(zpath),
              "validation_file": str(VALIDATION), "validation_names": validation_names(),
              "label": "six numbers: one-hot of red's count, then one-hot of blue's count (both k for a joint pack scene)"}
    (folder / "pack.json").write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps({k: v for k, v in record.items() if k not in ("train_names", "validation_names")}), flush=True)


def joint_loss_fixed(net, images, labels, rnd_normal, noise_unit, sigma_data=0.5, P_mean=-0.8, P_std=1.6):
    """EDM2Loss.__call__ (training/training_loop.py lines 34 to 41) with its two random draws passed in."""
    sigma = (rnd_normal * P_std + P_mean).exp()
    weight = (sigma ** 2 + sigma_data ** 2) / (sigma * sigma_data) ** 2
    noise = noise_unit * sigma
    denoised, logvar = net(images + noise, sigma, labels, return_logvar=True)
    return (weight / logvar.exp()) * ((denoised - images) ** 2) + logvar


def cmd_joint_split_check(args):
    """EDM2's accumulation on the CPU: 64 images of the pack as one round and as 4 rounds of 16, each round's loss summed and divided
    by 64 (training_loop.py: loss.sum().mul(loss_scaling / batch_gpu_total)), fixed sigma and noise, on P1-p's first snapshot."""
    folder = ps.run_dir(args)
    target = folder / "joint-split-check.json"
    if target.exists():
        raise SystemExit(f"{target} exists")
    ps.use_edm2(args.edm2)
    import pickle
    snap = pjm.snapshots(JOINT_RIVAL)[0][1]
    with open(snap, "rb") as f:
        net = pickle.load(f)["ema"].float().train().requires_grad_(True)
    proto = check_protocol()
    pics, counts, names = pdisc.load_folder(PACK)
    where = {n: i for i, n in enumerate(names)}
    sel = [where[n] for n in subset_names("d0-n100", proto)[:64]]
    images = pics[sel].float()
    labels = pjm.labels6(counts[sel], counts[sel])
    g = torch.Generator().manual_seed(1)
    rn = torch.randn([64, 1, 1, 1], generator=g)
    nz = torch.randn(images.shape, generator=g)
    out = {}
    for rounds in (1, 4):
        net.zero_grad(set_to_none=True)
        total = 0.0
        for c in torch.arange(64).chunk(rounds):
            loss = joint_loss_fixed(net, images[c], labels[c], rn[c], nz[c])
            loss.sum().mul(1.0 / 64).backward()
            total += float(loss.sum().detach()) / 64
        grad = torch.cat([p.grad.flatten().double() for p in net.parameters() if p.grad is not None])
        out[rounds] = (total, grad)
        print(json.dumps({"rounds": rounds, "loss": total, "grad_norm": float(grad.norm())}), flush=True)
    rel = float((out[4][1] - out[1][1]).norm() / out[1][1].norm())
    rec = {"snapshot": str(snap), "images": 64, "rounds_compared": [1, 4], "relative_gradient_difference": rel,
           "loss_difference": abs(out[4][0] - out[1][0]), "rule": f"pass: relative gradient difference below {JOINT_SPLIT_TOL_GRAD}",
           "passed": rel < JOINT_SPLIT_TOL_GRAD,
           "note": "EDM2 draws sigma and noise per round, so a run with 4 rounds of 64 draws other noise than P1-p's 2 rounds of 128; "
                   "the expected update and its arithmetic are the same"}
    target.write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps(rec), flush=True)
    if not rec["passed"]:
        raise SystemExit(1)


def joint_snapshot_list(images):
    return list(range(SNAPSHOT_IMAGES, images + 1, SNAPSHOT_IMAGES))


def cmd_joint_train(args):
    folder = ps.run_dir(args)
    if (folder / "train.json").exists():
        print(json.dumps({"finished": str(folder / "train.json"), "note": "already trained; nothing run"}), flush=True)
        return
    data = folder / "joint-train.zip"
    if not data.is_file():
        raise SystemExit(f"no dataset zip at {data}; run joint-pack first")
    images, snaps_at = args.images, args.snapshot_at
    at = [int(v) for v in snaps_at.split(",")] if snaps_at else joint_snapshot_list(images)
    status = args.status or SNAPSHOT_IMAGES
    for n, name in ((images, "images"), (status, "status"), (args.checkpoint_images, "checkpoint")):
        if n % JOINT_BATCH:
            raise SystemExit(f"--{name} must be a multiple of {JOINT_BATCH}")
    if args.checkpoint_images % 1024:
        raise SystemExit("--checkpoint-images must be a multiple of 1,024 (EDM2)")
    edm2_dir = folder / "edm2"
    edm2_dir.mkdir(exist_ok=True)
    if joint_done(folder, images):                           # the last snapshot exists: write the record, run nothing
        return joint_record(args, folder, images)
    cmd = [sys.executable, str(pjm.RAMP_SCRIPT), f"--outdir={edm2_dir}", f"--data={data}", "--cond=True", f"--preset={pjm.PRESET}",
           f"--duration={images}", f"--batch={JOINT_BATCH}", f"--batch-gpu={args.batch_gpu}", f"--status={status}",
           f"--snapshot={SNAPSHOT_IMAGES * 16}", f"--checkpoint={args.checkpoint_images}", f"--seed={pjm.SEED}"]
    env = dict(os.environ, M7_NIMG=str(JOINT_RAMP_IMAGES), M10_SNAPSHOT_AT=",".join(str(v) for v in at))
    if args.part_hours:
        env["M10_STOP_AFTER_SECONDS"] = str(args.part_hours * 3600)
    resume_from = sorted(edm2_dir.glob("training-state-*.pt"))
    part = {"part_started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "resume_from": str(resume_from[-1]) if resume_from else None,
            "command": cmd, "M7_NIMG": JOINT_RAMP_IMAGES, "snapshots_at": at, "part_hours": args.part_hours, "device": ps.device_name()}
    print(json.dumps(part), flush=True)
    begin = time.time()
    with open(edm2_dir / "train.log", "a") as log:
        rc = subprocess.run(cmd, cwd=str(args.edm2), env=env, stdout=log, stderr=subprocess.STDOUT).returncode
    part.update({"returncode": rc, "seconds": round(time.time() - begin, 1)})
    with open(folder / "parts.jsonl", "a") as f:
        f.write(json.dumps(part) + "\n")
    if rc != 0:
        raise SystemExit(f"EDM2 training exited {rc}; see {edm2_dir / 'train.log'}")
    if not joint_done(folder, images):
        print(json.dumps({"part_over": True, "last_snapshot_kimg": (pjm.snapshots(folder) or [(0, None)])[-1][0], "images": images,
                          "note": "the next part continues from the latest training-state file"}), flush=True)
        return
    joint_record(args, folder, images)


def joint_done(folder, images):
    """The run reached its budget: EDM2 names snapshots by thousands of images (cur_nimg // 1000), and the final training-state
    file is written at the same count."""
    snaps = pjm.snapshots(folder)
    states = sorted(int(re.match(r"training-state-(\d+)\.pt", p.name).group(1)) for p in (Path(folder) / "edm2").glob("training-state-*.pt"))
    return bool(snaps) and snaps[-1][0] == images // 1000 and bool(states) and states[-1] == images // 1000


def joint_record(args, folder, images):
    snaps = pjm.snapshots(folder)
    parts = [json.loads(ln) for ln in (folder / "parts.jsonl").read_text().splitlines() if ln]
    pack = json.loads((folder / "pack.json").read_text())
    record = {"design": "D5", "run": args.run, "subset": pack["subset"], "train_scenes": pack["train_scenes"],
              "images": images, "updates": images // JOINT_BATCH, "seconds": round(sum(p["seconds"] for p in parts), 1),
              "parts": len(parts), "snapshots": [str(p) for _, p in snaps],
              "recipe": {"preset": pjm.PRESET, "batch": JOINT_BATCH, "batch_gpu": args.batch_gpu, "seed": pjm.SEED,
                         "duration": images, "learning_rate_ramp_M7_NIMG": JOINT_RAMP_IMAGES, "snapshot_every": SNAPSHOT_IMAGES,
                         "ema": pjm.EMA_SUFFIX, "recipe_from": str(JOINT_RIVAL / "train.json")},
              "device": ps.device_name()}
    (folder / "train.json").write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps({k: v for k, v in record.items() if k != "snapshots"}), flush=True)


def cmd_joint_validate(args):
    folder = ps.run_dir(args)
    target = folder / "validation.json"
    if target.exists():
        raise SystemExit(f"{target} exists")
    if not (folder / "train.json").exists() and not args.allow_unfinished:
        raise SystemExit(f"{folder} has no train.json; the training has not finished")
    pics, counts, names = pdisc.load_folder(PACK)
    where = {n: i for i, n in enumerate(names)}
    vi = [where[n] for n in validation_names()]
    val = pi.validation_set(pics[vi], counts[vi])
    ps.use_edm2(args.edm2)
    curve, best = [], None
    for kimg, path in pjm.snapshots(folder):
        net, _ = ps.load_net(path)
        v = pjm.joint_validation_loss(net, val)
        curve.append({"kimg": kimg, "update": kimg * 1000 // JOINT_BATCH, "snapshot": str(path), "validation_loss": round(v, 6)})
        if best is None or v < best["validation_loss"]:
            best = {"kimg": kimg, "snapshot": str(path), "validation_loss": v}
        print(json.dumps(curve[-1]), flush=True)
    if best is None:
        raise SystemExit("no snapshot")
    record = {"kept": best["snapshot"], "kept_kimg": best["kimg"], "kept_update": best["kimg"] * 1000 // JOINT_BATCH,
              "kept_validation_loss": round(best["validation_loss"], 6),
              "still_falling_at_last_snapshot": curve[-1]["kimg"] == best["kimg"],
              "validation_rule": "the 300 scenes of validation-300.txt through paper1_interaction.validation_set (seed 12345, 4 draws) "
                                 "and paper1_joint_model.joint_validation_loss (lambda(sigma) (D - x0)^2)",
              "validation_file": str(VALIDATION), "curve": curve}
    target.write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps({k: v for k, v in record.items() if k != "curve"}), flush=True)
    if args.wandb:
        try:
            import wandb
            wb = wandb.init(entity=pi.WANDB_ENTITY, project=pi.WANDB_PROJECT, job_type="paper1-d5", **pi.wandb_labels(args),
                            config={"run": args.run, "validation_rule": record["validation_rule"]})
            for c in curve:
                wb.log({"validation_loss": c["validation_loss"]}, step=c["update"])
            wb.summary.update({k: record[k] for k in ("kept_update", "kept_validation_loss")})
            wb.finish()
        except Exception as error:
            print(json.dumps({"wandb": f"not logging: {error}"}), flush=True)


# ---------------------------------------------------------------------------------------------------------------------------------------
# The reads


def cmd_read(args):
    """The protocol's reads on the five models (numbers only):
      per model and case set (the 384 tuning, the 626 evaluation): counts right by the learned counter (both colours equal the asked
        k), contact by the pixel rule (paper1_sample.contact), and M = both, through exp_f_common.read_folder; per count too
      T_main = 0.9 x M(joint-full, 626) and T_low = 0.75 x the same (the protocol's target, read once here)
      paired exact McNemar (exp_f_common.mcnemar) of the correction against the joint model at the same size, on the 626 (the bar's
        set) and on the 384, for M, counts right alone and contact alone; the difference in pictures and in share
      KID x 1000 on the 384 against the 728 held-out renders weighted to the case count mix (qi_measure.kid_pair, DINOv2 features,
        2,000-sample bootstrap 95 percent interval), all five models read in one process
      the nearest-training-scene distance: per model, each of its 384 pictures' root-mean-square pixel distance on the 0 to 1 scale
        over 64 x 64 x 3 (paper1_d11_layout.cmd_distances' measure) to the closest scene of that model's own training scenes, with
        the 300 validation scenes' distance to the same training scenes beside it (a real scene that was not trained on)
    Writes <run>/d5-read.json and <run>/table.md; refuses to overwrite."""
    import exp_f_common as fc
    import qi_measure as qm
    folder = ps.run_dir(args)
    target = folder / "d5-read.json"
    if target.exists():
        raise SystemExit(f"{target} exists; refusing to overwrite")
    models = list(RUNS)
    rows = {m: {"384": ROOT / f"paper1-d5-{m}" / "rows-384", "626": ROOT / f"paper1-d5-{m}" / "rows-626"} for m in models}
    if args.pictures_override:                               # the smoke test only: other models' folders in place of D5's
        for m, v in json.loads(Path(args.pictures_override).read_text()).items():
            rows[m] = {k: Path(f) for k, f in v.items()}
        out_note = {"pictures_override": args.pictures_override}
    else:
        out_note = {}
    sets = {"384": [(k, s) for k in (1, 2, 3) for s in fc.split_seeds(k, "tuning", limit=128)],
            "626": [(k, s) for k in (1, 2, 3) for s in fc.split_seeds(k, "evaluation")]}
    if len(sets["384"]) != 384 or len(sets["626"]) != 626:
        raise SystemExit("case sets are not 384 and 626")
    for m in models:
        for name, f in rows[m].items():
            missing = [c for c in sets[name] if not (f / f"count-{c[0]}" / f"{c[1]:06d}.png").exists()]
            if missing:
                raise SystemExit(f"{m} {name}: {len(missing)} pictures missing under {f}")
    out = {"design": "D5", "protocol": "EXP-G-04", "metric": "M = both counts right (learned counter, paper1-p1ai-counter/counter.pt) and "
                                                             "contact (pixel rule), single try, no repair",
           "pictures": {m: {k: str(v) for k, v in r.items()} for m, r in rows.items()}, "models": {}, **out_note}
    reads = {}
    for m in models:
        out["models"][m] = {}
        for name in ("384", "626"):
            r = fc.read_folder(rows[m][name], sets[name])
            for x in r:
                x["both"] = bool(x["right_learned"] and x["contact"])
            reads[(m, name)] = r
            n = len(r)
            per = {}
            for k in (1, 2, 3):
                rk = [x for x in r if x["case"][0] == k]
                per[f"count-{k}"] = {"cases": len(rk), "counts_right": sum(x["right_learned"] for x in rk),
                                     "contact": sum(x["contact"] for x in rk), "both": sum(x["both"] for x in rk)}
            cr, ct, both = (sum(x[key] for x in r) for key in ("right_learned", "contact", "both"))
            out["models"][m][name] = {"cases": n, "counts_right": cr, "contact": ct, "both": both,
                                      "M": round(both / n, 4), "counts_right_share": round(cr / n, 4), "contact_share": round(ct / n, 4),
                                      "M_ci95": fc.binom_ci(both, n), "per_count": per}
            print(json.dumps({m: {name: {kk: vv for kk, vv in out["models"][m][name].items() if kk != "per_count"}}}), flush=True)
    m_full = out["models"]["joint-full"]["626"]["M"]
    out["target"] = {"M_joint_full_626": m_full, "T_main": round(0.9 * m_full, 4), "T_low": round(0.75 * m_full, 4),
                     "rule": "T_main = 0.9 x M(joint model from scratch at the full training part), T_low = 0.75 x the same, on the 626"}
    out["paired"] = {}
    for size in ("n100", "n500"):
        for name in ("626", "384"):
            a, b = reads[(f"corr-{size}", name)], reads[(f"joint-{size}", name)]
            if [x["case"] for x in a] != [x["case"] for x in b]:
                raise SystemExit("case order differs")
            entry = {}
            for key, label in (("both", "M"), ("right_learned", "counts_right"), ("contact", "contact")):
                mc = fc.mcnemar([x[key] for x in a], [x[key] for x in b])
                n = len(a)
                mc.update({"difference_pictures": mc["a_right"] - mc["b_right"],
                           "difference_share": round((mc["a_right"] - mc["b_right"]) / n, 4),
                           "p_two_sided": min(1.0, 2 * min(mc["p_a_better"], mc["p_b_better"]))})
                entry[label] = mc
            out["paired"][f"{size}-{name}"] = {"a": f"corr-{size}", "b": f"joint-{size}", "cases": len(a), **entry}
            print(json.dumps({f"{size}-{name}": {k: {kk: vv for kk, vv in v.items()} if isinstance(v, dict) else v
                                                 for k, v in out["paired"][f"{size}-{name}"].items()}}), flush=True)
    # KID on the 384
    for m in models:
        qm.TUNING_SETS[f"d5_{m}"] = str(rows[m]["384"]) + "/count-{k}"     # absolute: ROOT / an absolute path is that path
    qm.CASE_SET.update({"set": "tuning", "limit": 128})
    qm._cache.clear()
    if len(qm.cases()) != 384:
        raise SystemExit("qi_measure's case set is not the 384")
    out["kid_384"] = {"rule": "qi_measure.kid_pair against 'real' (the 728 held-out joint renders weighted to the 384's count mix), "
                              "DINOv2 ViT-B/14 class token, cubic polynomial kernel, 2,000-sample bootstrap",
                      "models": {m: qm.kid_pair(f"d5_{m}", "real") for m in models}}
    print(json.dumps({"kid_384": out["kid_384"]["models"]}), flush=True)
    # nearest training scene
    pics, _, names = pdisc.load_folder(PACK)
    where = {n: i for i, n in enumerate(names)}
    proto = check_protocol()
    vflat = (pics[[where[n] for n in validation_names()]].float().flatten(1) + 1) / 2
    out["nearest_training_scene"] = {"rule": "root-mean-square pixel distance on the 0 to 1 scale over 64 x 64 x 3, each of the model's "
                                             "384 pictures to the closest of its own training scenes; reference: the 300 validation "
                                             "scenes to the same training scenes", "models": {}}
    q = lambda v: {"min": round(float(v.min()), 5), "p10": round(float(np.percentile(v, 10)), 5),
                   "p25": round(float(np.percentile(v, 25)), 5), "median": round(float(np.median(v)), 5),
                   "mean": round(float(v.mean()), 5)}
    for m in models:
        subset = RUNS[m][1]
        tnames = subset_names(subset, proto, (pics, None, names))
        train = (pics[[where[n] for n in tnames]].float().flatten(1) + 1) / 2
        imgs = torch.stack([torch.from_numpy(np.asarray(Image.open(rows[m]["384"] / f"count-{k}" / f"{s:06d}.png").convert("RGB")))
                            .permute(2, 0, 1).float() / 255.0 for k, s in sets["384"]]).flatten(1)
        d = torch.cdist(imgs.double(), train.double()) / math.sqrt(train.shape[1])
        dmin, arg = d.min(1)
        dv = torch.cdist(vflat.double(), train.double()).min(1).values / math.sqrt(train.shape[1])
        dmin_np, dv_np = dmin.numpy(), dv.numpy()
        out["nearest_training_scene"]["models"][m] = {
            "training_scenes": len(tnames), "generated_384": q(dmin_np), "validation_300_reference": q(dv_np),
            "generated_below_validation_p10": int((dmin_np < np.percentile(dv_np, 10)).sum()),
            "generated_below_validation_min": int((dmin_np < dv_np.min()).sum()),
            "rows": [{"case": list(c), "nearest": tnames[int(a)], "distance": round(float(v), 5)}
                     for c, a, v in zip(sets["384"], arg.tolist(), dmin_np)]}
        print(json.dumps({m: {k: v for k, v in out["nearest_training_scene"]["models"][m].items() if k != "rows"}}), flush=True)
    out["rows"] = {f"{m}-{name}": reads[(m, name)] for m in models for name in ("384", "626")}
    target.write_text(json.dumps(out, indent=1) + "\n")
    lines = ["# D5: the minimum joint set pilot, numbers", "",
             "Metric M: both counts right (learned counter) and red meeting blue (pixel rule), single try, no repair.", "",
             "| Model | Set | Counts right | Contact | Both (M) | M |", "|---|---|---:|---:|---:|---:|"]
    for m in models:
        for name in ("384", "626"):
            v = out["models"][m][name]
            lines.append(f"| {m} | {name} | {v['counts_right']} | {v['contact']} | {v['both']} | {v['M']} |")
    lines += ["", f"T_main = {out['target']['T_main']}, T_low = {out['target']['T_low']} (from M of joint-full on the 626 = {m_full}).",
              "", "| Pair | Set | Read | Correction | Joint | Difference (pictures) | Only correction | Only joint | p (correction better) | p (joint better) |",
              "|---|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for key, e in out["paired"].items():
        size, name = key.split("-")
        for label in ("M", "counts_right", "contact"):
            v = e[label]
            lines.append(f"| {size} | {name} | {label} | {v['a_right']} | {v['b_right']} | {v['difference_pictures']} | {v['only_a']} | "
                         f"{v['only_b']} | {v['p_a_better']:.4g} | {v['p_b_better']:.4g} |")
    lines += ["", "| Model | KID x1000 on the 384 [95% interval] | Nearest training scene, median (generated) | Same, validation scenes | "
                  "Generated closer than every validation scene |", "|---|---:|---:|---:|---:|"]
    for m in models:
        k = out["kid_384"]["models"][m]
        n = out["nearest_training_scene"]["models"][m]
        lines.append(f"| {m} | {k['kid_x1000']} [{k['ci95_x1000'][0]}, {k['ci95_x1000'][1]}] | {n['generated_384']['median']} | "
                     f"{n['validation_300_reference']['median']} | {n['generated_below_validation_min']} of 384 |")
    (folder / "table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    if args.wandb:
        try:
            import wandb
            wb = wandb.init(entity=pi.WANDB_ENTITY, project=pi.WANDB_PROJECT, job_type="paper1-d5", **pi.wandb_labels(args),
                            config={"design": "D5", "pictures": out["pictures"]})
            summary = {}
            for m in models:
                for name in ("384", "626"):
                    for key in ("counts_right", "contact", "both"):
                        summary[f"{m}/{name}/{key}"] = out["models"][m][name][key]
                summary[f"{m}/kid_x1000_384"] = out["kid_384"]["models"][m]["kid_x1000"]
                summary[f"{m}/nearest_median_384"] = out["nearest_training_scene"]["models"][m]["generated_384"]["median"]
            summary.update({"T_main": out["target"]["T_main"], "T_low": out["target"]["T_low"]})
            wb.summary.update(summary)
            wb.log({"table": wandb.Table(columns=["model", "set", "counts_right", "contact", "both"],
                                         data=[[m, n_, out["models"][m][n_]["counts_right"], out["models"][m][n_]["contact"],
                                                out["models"][m][n_]["both"]] for m in models for n_ in ("384", "626")])})
            wb.finish()
        except Exception as error:
            print(json.dumps({"wandb": f"not logging: {error}"}), flush=True)


# ---------------------------------------------------------------------------------------------------------------------------------------


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, nets=False):
        p.add_argument("--run", required=True)
        p.add_argument("--root", default=str(ROOT))
        p.add_argument("--edm2", default=str(ps.EDM2_DIR))
        if nets:
            p.add_argument("--red-net", default=str(ps.RED_NET))
            p.add_argument("--blue-net", default=str(ps.BLUE_NET))
            p.add_argument("--empty-net", default=str(ps.EMPTY_NET))

    def wandb_flags(p):
        p.add_argument("--no-wandb", dest="wandb", action="store_false")
        p.add_argument("--wandb-title", default=None)
        p.add_argument("--wandb-notes", default=None)
        p.add_argument("--wandb-tags", default=None)
        p.add_argument("--wandb-group", default=None)

    p = sub.add_parser("corr-train")
    common(p, nets=True)
    wandb_flags(p)
    p.add_argument("--subset", choices=("d0-n100", "d0-n500"), required=True)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--updates", type=int, default=UPDATES)
    p.add_argument("--val-every", type=int, default=VAL_EVERY)
    p.add_argument("--patience", type=int, default=PATIENCE)
    p.add_argument("--micro-batches", default="auto", help="auto (one chunk, doubled on an out-of-memory error) or a fixed number")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--stop-at", type=int, default=None)
    p.add_argument("--part-hours", type=float, default=None)
    p = sub.add_parser("corr-split-check")
    common(p, nets=True)
    p.add_argument("--micro", type=int, default=2)
    p.add_argument("--cpu", action="store_true")
    p = sub.add_parser("corr-split-compare")
    common(p)
    p = sub.add_parser("corr-compare")
    common(p)
    p.add_argument("--a", required=True)
    p.add_argument("--b", required=True)
    p = sub.add_parser("joint-pack")
    common(p)
    p.add_argument("--subset", choices=("d0-n100", "d0-n500", "full"), required=True)
    p = sub.add_parser("joint-split-check")
    common(p)
    p = sub.add_parser("joint-train")
    common(p)
    p.add_argument("--images", type=int, default=JOINT_IMAGES)
    p.add_argument("--snapshot-at", default=None, help="comma list of image counts (default: every 64,000 up to --images)")
    p.add_argument("--status", type=int, default=None)
    p.add_argument("--checkpoint-images", type=int, default=JOINT_CHECKPOINT_IMAGES)
    p.add_argument("--batch-gpu", type=int, default=64)
    p.add_argument("--part-hours", type=float, default=None)
    p = sub.add_parser("joint-validate")
    common(p)
    wandb_flags(p)
    p.add_argument("--allow-unfinished", action="store_true", help="validate a smoke run's snapshots")
    p = sub.add_parser("read")
    common(p)
    wandb_flags(p)
    p.add_argument("--pictures-override", default=None, help="smoke test: JSON {model: {'384': folder, '626': folder}}")
    p = sub.add_parser("check-finished")
    common(p)
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    {"corr-train": cmd_corr_train, "corr-split-check": cmd_corr_split_check, "corr-split-compare": cmd_corr_split_compare,
     "corr-compare": cmd_corr_compare, "joint-pack": cmd_joint_pack, "joint-split-check": cmd_joint_split_check,
     "joint-train": cmd_joint_train, "joint-validate": cmd_joint_validate, "read": cmd_read,
     "check-finished": cmd_check_finished}[args.cmd](args)


if __name__ == "__main__":
    main()
