#!/usr/bin/env python3
"""Paper 1, design D14: the best version trained on 500 and 1,000 joint scenes, with and without augmentation
(artifacts/notes/paper-1-investigation/review-experiment-designs.md, section "D14: the best version trained on 500 and 1,000 joint
scenes, with and without augmentation", design commit 60d34085, and section "D14's counter fixed before any build", commit 39156939;
the owner's yes in commit 182effaf). Run under the EXP-G-04 protocol
(artifacts/notes/paper-1-investigation/protocols/G-04-minimum-joint-set-protocol.md): the nested subsets d0-n500 and d0-n1000 and the
300 validation scenes. The bars and predictions are the design's; this file holds no threshold of the blind round and writes no
verdict. It imports paper1_d5.py, paper1_d11_layout.py, paper1_rollout_train.py, paper1_best_sampler.py and paper1_interaction.py and
changes none of them on disk (every replacement below is for this process only). This file trains; paper1_d14_tries.py samples,
builds the blind sheet and reads it.

The four networks (cells), each seeing only its subset's joint scenes:
  n1000        d0-n1000 (107, 356, 537 scenes at counts 1, 2, 3), no augmentation
  n1000-aug    d0-n1000, with augmentation
  n500-aug     d0-n500 (53, 178, 269), with augmentation
  n500         d0-n500, no augmentation; its correction is D5's paper1-d5-corr-n500, reused because D5 trains exactly this network
               (corr-reuse-check compares its recorded recipe with this file's before the fine-tune starts; it stops on a difference)
Run folders (/datasets/mmolefe/poe_repair_min/paper1/):
  paper1-d14-corr-<cell>      stage 1, the correction with its centre head (n500 has none: paper1-d5-corr-n500)
  paper1-d14-layout-<cell>    stage 2, D11's layout fine-tune on top of stage 1; interaction-final-sampling.pt is what is sampled
  paper1-d14-counter-n500, paper1-d14-counter-n1000   the subsets' counters (one per subset, both augmentation settings use it)
  paper1-d14-checks           the identities and checks below

Stage 1, the correction (corr-train). D5's trainer (paper1_d5.cmd_corr_train) line for line: the method's recipe
(paper1-methodA-joint4-w192-u48k-centre's train.json: width 192, centre head at weight 10, batch 64, Adam 2e-4 with betas (0.9, 0.99),
seed 0, patience 8,000) under the protocol's budget (up to 16,000 updates, validation on the 300 every 250 updates and at update 0,
interaction.pt keeps the lowest validation loss), the same draws in the same order from one CPU generator, micro-batches with the
gradients added, resume.pt and one-day parts. With augmentation off the network is paper1_interaction.InteractionNet and the run is D5's
recipe on the subset (corr-first-update checks update 1 against D5's own functions).

Augmentation (the design's paragraph, implemented). Each training scene of an update, with probability AUG_P = 0.5, is flipped left to
right and then shifted by a whole number of pixels dx, dy, each uniform on -3 to +3 (so an augmented scene is always flipped, and its
shift may be 0, 0); the edges are filled by repeating the border (torch replicate padding, then a 64 by 64 crop). Its centre maps
(the centre head's target, and in stage 2 the layout input) are moved by the same flip and shift. The network gets three numbers per
scene, (flipped, dx / 3, dy / 3), all 0 for a scene left as it is, through aug_in: a bias-free linear layer from the three numbers to
the first convolution's 192 channels, starting at zero, its output added at every pixel to the first convolution's output (D11 added
the layout at the same place; EDM's augmentation input is likewise a bias-free linear layer). Because it has no bias, three zeros add
exactly nothing, so at sampling (all three 0) the network is the same function with aug_in removed (sampling-checkpoint writes that
file). aug_in is made without drawing from the global random stream, so the network and head start from the same weights as a plain
run's. Only scenes are augmented: no new scene is rendered, red and blue are never swapped. The draws: after an update's ordinary draws
(scene indices, sigma, noise), a second generator is seeded from a SHA-256 of the main generator's state at that point and draws, per
scene, applied (uniform below 0.5), dx and dy, in that order. The main generator is never touched by it, so the scenes, sigmas and noise
of update u are the same with and without augmentation, and a resumed run draws the same augmentations (no extra state to save).

Stage 2, the layout fine-tune (ft-train). paper1_d11_layout.py train (P1-cb's control fine-tune, paper1_rollout_train.py, with D11's
LayoutNet, the 3-in-10 layout drop by the update's own noise, the same loss, centre term, draws and checkpoints) with its recipe and
update count unchanged: plan.json's 13,000 updates, 2 micro-batches of 32, the converted stop of 32.43 GPU-hours on a 3060. Replaced
for this process only, as D11 replaces its two:
  load_data   the subset's scenes and their centre maps (paper1-pack-joint4-touching/centre-maps.pt) in place of the 6,546; the 300
              validation scenes of the protocol in place of the 728 (so the losses read on the scale stage 1 was kept on)
  load_start  stage 1's interaction.pt (its kept update) as D11's LayoutNet (layout input at zero; with augmentation, also aug_in with its
              trained weights) and stage 1's centre-head-final.pt (the head at stage 1's last update: D11's start likewise took the
              centre run's kept delta with the head of its last update, the only head that run saved)
  chunk_loss  D11's (the chunk's layout held on the network, left out for the 3 in 10) plus, with augmentation, the chunk's three
              numbers held on the network; the scenes and centre maps a chunk sees are already flipped and shifted
  draw_update the control's draws, then (with augmentation) the augmentation draws as in stage 1
The in-training picture monitor is off (--eval-every 0): it changes no weight, and it would load stage 1's checkpoint as a plain
InteractionNet. interaction-final.pt (the weights at the last update) is sampled, as D11's was; sampling-checkpoint writes it as
interaction-final-sampling.pt with aug_in removed and checks the two give the same output.
ft-check-start (D11's identities 1 and 2 on the new start): the start as a LayoutNet with no layout and with each scene's layout through
the zero layout input, and (with augmentation) with aug_in given zeros, equals stage 1's network exactly on validation scenes at five
noise levels; a zero-update fine-tune's validation loss at update 0 equals stage 1's best validation loss (paper1_rollout_train's
TOL_VALIDATION, another GPU).

The counters (counter-data, counter-train, counter-check). The owner's rule: each subset retrains its own counter with P1-ai's recipe
unchanged, on the true object positions of that subset's scenes only. counter-data takes, from P1-ai's own training arrays
(paper1-p1ai-counter/data.pt: every render's 64-pixel picture and its objects' visible centres), the entries of the subset's scenes
(subsets.json gives each pack scene's render set and index), checks each picture against the pack's file byte for byte (recorded, the
recipe's picture is used), and keeps P1-ai's split rule unchanged (render index mod 10 = 0 test, = 1 validation where the peak threshold
is chosen, the rest train), all within the subset. counter-train is paper1_best_sampler.cmd_counter_train unchanged (width 32, batch
128, AdamW 2e-3 with one-cycle, flips, preview-like damage, CenterNet's focal loss, seed 0, the threshold grid on validation) with one
setting changed and recorded: the number of epochs is set so the number of updates equals P1-ai's (12 epochs of 26,160 training
renders at 128, 2,448 updates). P1-ai's 12 epochs over a 400-scene training part would be 36 updates, a counter that has not trained;
the recipe is read as the same training (updates, schedule, loss, damage), on the subset's scenes. counter-check reports agreement with
true counts on the protocol's 300 validation scenes for this counter and for P1-ai's (the design reports it beside the full counter's
0.9988, deciding nothing), and on the subset's own test part.

Checks before any training (launch_d14.sh checks; each exits 1 on a failure):
  selftest            CPU: aug_in at zero and with zero numbers leaves the output unchanged, a plain and an augmented network start
                      from the same weights, the flip and shift move a picture and its centre maps alike, the draws leave the main
                      generator untouched and are the same twice, about half the scenes are augmented, shifts cover -3 to 3.
  corr-split-check    update 1 with augmentation on d0-n1000, unsplit on the CPU and split into --micro chunks on the CPU and the GPU
  corr-split-compare  (D5's rule and tolerances: CPU split against CPU unsplit, relative gradient below 1e-4, loss below 1e-6)
  corr-first-update   the design's identity: with augmentation off, update 1 of this trainer equals D5's (paper1_d5.build_correction,
                      draw_update, update_loss) on the same subset, on this GPU in this process (loss within 1e-6 relative, gradient
                      within 1e-5 relative); and with augmentation on but every scene's draw forced to "left as it is", the same
                      update on the augmented network equals the plain one on every shared weight, aug_in's gradient exactly 0.
  corr-compare        paper1_d5.py corr-compare on a straight 40-update augmented smoke run against one stopped at 20 and resumed
  counters            counter-data, counter-train, counter-check for both subsets

Usage: launch_d14.sh holds the real lines.
"""
import os
import sys

if "--cpu" in sys.argv:                               # corr-split-check --cpu: the reference on the CPU
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import contextlib
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "investigation"))
import paper1_sample as ps  # noqa: E402
import paper1_disc as pdisc  # noqa: E402
import paper1_interaction as pi  # noqa: E402
import paper1_d5 as pd5  # noqa: E402
import paper1_d11_layout as pdl  # noqa: E402

DEV = ps.DEV
ROOT = ps.PAPER1_ROOT
PROCESS_BEGIN = time.time()
CODE = "D14"

CELLS = {"n1000": ("d0-n1000", False), "n1000-aug": ("d0-n1000", True), "n500-aug": ("d0-n500", True), "n500": ("d0-n500", False)}
SUBSET_PER_COUNT = {"d0-n500": [53, 178, 269], "d0-n1000": [107, 356, 537]}    # the protocol's table; checked against subsets.json
D5_CORR_N500 = ROOT / "paper1-d5-corr-n500"                                        # reused stage 1 of cell n500

# Augmentation (the design's paragraph)
AUG_P = 0.5
AUG_SHIFT = 3
AUG_DIM = 3                            # (flipped, dx / 3, dy / 3)
AUG_SALT = b"paper1-d14-augmentation"

# Stage 2: D11's fine-tune recipe
FT_PLAN = "paper1-p1bz-ca-cb-prep/plan/plan.json"     # 13,000 updates, the control's 2 micro-batches, 32.43 GPU-hours on a 3060

# The counters
COUNTER_FULL = ROOT / "paper1-p1ai-counter"
COUNTER_FULL_PER_COLOUR = 0.9988       # P1-ai's check.json, held-out renders, learned against visible
RENDER_SET_NAMES = {"paper1-render-joint2": "joint2", "paper1-first-render-joint": "first", "paper1-render-joint3": "joint3",
                    "paper1-render-joint4": "joint4"}

# Checks, fixed before any check is run
FIRST_UPDATE_TOL_LOSS = 1e-6           # relative
FIRST_UPDATE_TOL_GRAD = 1e-5           # relative L2
START_TOL = 0.0                        # ft-check-start identity 1: exact


# ---------------------------------------------------------------------------------------------------------------------------------------
# The subsets


def check_subset_counts(proto):
    """SUBSET_PER_COUNT against subsets.json, and paper1_d5's PER_COUNT extended to d0-n1000 for this process."""
    rec = json.loads((pd5.SUBSETS / "subsets.json").read_text())
    for name, per in SUBSET_PER_COUNT.items():
        got = [rec["subsets"][name]["per_count"][f"count-{k}"] for k in (1, 2, 3)]
        if got != per:
            raise SystemExit(f"{name}: subsets.json per count {got}, this file {per}")
        pd5.PER_COUNT.setdefault(name, per)
    return rec


def scenes(subset):
    """(train pictures, counts, names, validation set, validation names) of a subset, checked as paper1_d5 checks D5's."""
    proto = pd5.check_protocol()
    check_subset_counts(proto)
    return (*pd5.load_scenes(subset, proto), proto)


# ---------------------------------------------------------------------------------------------------------------------------------------
# Augmentation


def aug_generator(gen):
    """A generator seeded from the main generator's state (SHA-256 with AUG_SALT); the main generator is not advanced."""
    digest = hashlib.sha256(gen.get_state().numpy().tobytes() + AUG_SALT).digest()
    return torch.Generator().manual_seed(int.from_bytes(digest[:8], "little") & ((1 << 63) - 1))


def draw_aug(gen, n):
    """Per scene: applied (probability AUG_P), dx and dy (uniform on -AUG_SHIFT..AUG_SHIFT; 0 where not applied), and the network's
    three numbers (flipped, dx / AUG_SHIFT, dy / AUG_SHIFT), all 0 where not applied."""
    agen = aug_generator(gen)
    applied = torch.rand(n, generator=agen) < AUG_P
    dx = torch.randint(-AUG_SHIFT, AUG_SHIFT + 1, (n,), generator=agen)
    dy = torch.randint(-AUG_SHIFT, AUG_SHIFT + 1, (n,), generator=agen)
    dx, dy = dx * applied, dy * applied
    vec = torch.stack([applied.float(), dx.float() / AUG_SHIFT, dy.float() / AUG_SHIFT], 1)
    return {"applied": applied, "dx": dx, "dy": dy, "vec": vec}


def apply_aug(t, aug):
    """t (n, c, 64, 64): each applied row flipped left to right, then moved dx right and dy down, edges repeated from the border."""
    out = t.clone()
    rows = aug["applied"].nonzero().flatten().tolist()
    if not rows:
        return out
    a = AUG_SHIFT
    for i in rows:
        v = F.pad(t[i:i + 1].float().flip(-1), (a, a, a, a), mode="replicate")
        y0, x0 = a - int(aug["dy"][i]), a - int(aug["dx"][i])
        out[i] = v[0, :, y0:y0 + t.shape[-2], x0:x0 + t.shape[-1]].to(t.dtype)
    return out


def aug_record(aug):
    return [int(aug["applied"].sum()), int(aug["dx"].sum()), int(aug["dy"].sum())]


def _aug_linear(width):
    """aug_in: bias-free, at zero, made without drawing from the global random stream."""
    state = torch.get_rng_state()
    lin = nn.Linear(AUG_DIM, width, bias=False)
    torch.set_rng_state(state)
    nn.init.zeros_(lin.weight)
    return lin


def _add_aug(self, module, inputs, output):
    if self.aug is None:
        return None
    if len(self.aug) != len(output):
        raise RuntimeError(f"aug holds {len(self.aug)} rows for a call on {len(output)} pictures")
    return output + self.aug_in(self.aug.to(output.dtype))[:, :, None, None]


class AugNet(pi.InteractionNet):
    """InteractionNet plus aug_in (see the docstring); net.aug: None, or (n, 3) aligned with x."""

    def __init__(self, width=pi.WIDTH, groups=pi.GROUPS):
        super().__init__(width, groups)
        self.aug_in = _aug_linear(width)
        self.aug = None
        self.conv_in.register_forward_hook(self._add_aug)

    _add_aug = _add_aug


class AugLayoutNet(pdl.LayoutNet):
    """D11's LayoutNet plus aug_in."""

    def __init__(self, width=pi.WIDTH, groups=pi.GROUPS):
        super().__init__(width, groups)
        self.aug_in = _aug_linear(width)
        self.aug = None
        self.conv_in.register_forward_hook(self._add_aug)

    _add_aug = _add_aug


@contextlib.contextmanager
def augmented(net, vec):
    before, net.aug = net.aug, vec
    try:
        yield net
    finally:
        net.aug = before


def save_ckpt(path, model, settings, update, val):
    """paper1_interaction.save_checkpoint's file, plus 'augment_input' when the network has aug_in."""
    rec = {"delta": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, "width": model.width, "groups": pi.GROUPS,
           "update": update, "validation_loss": val, "settings": settings}
    if hasattr(model, "aug_in"):
        rec["augment_input"] = {"dim": AUG_DIM, "numbers": "(flipped, dx / 3, dy / 3)", "zero_at_sampling": True}
    torch.save(rec, path)


# ---------------------------------------------------------------------------------------------------------------------------------------
# Stage 1: the correction


def build(seed, augment, width=pd5.WIDTH):
    """paper1_d5.build_correction, with AugNet in place of InteractionNet when augment (same start: aug_in draws nothing)."""
    torch.manual_seed(seed)
    model = (AugNet(width) if augment else pi.InteractionNet(width)).to(DEV).train()
    head = nn.Conv2d(width, 2, 1).to(DEV).train()
    feats = {}
    model.dec[-1].register_forward_hook(lambda m, i, o: feats.__setitem__("h", o))
    return model, head, feats


def update_loss(nets, model, head, feats, x0, count, sigma, noise, maps, micro, vec=None):
    """paper1_d5.update_loss, with each chunk's three augmentation numbers held on the network when vec is given."""
    total, centre = 0.0, 0.0
    for chunk in torch.arange(len(x0), device=x0.device).chunk(micro):
        with augmented(model, None if vec is None else vec[chunk]) if hasattr(model, "aug_in") else contextlib.nullcontext():
            loss = pi.training_loss(nets, model, x0[chunk], count[chunk], sigma[chunk], noise[chunk])
            c = ((head(feats["h"]) - maps[chunk]) ** 2).mean()
        ((loss + pd5.CENTRE_WEIGHT * c) / micro).backward()
        total += float((loss + pd5.CENTRE_WEIGHT * c).detach()) / micro
        centre += float(c.detach()) / micro
    return total, centre


def batch_of(tr_x, maps, idx, gen, augment):
    """The update's scenes and centre maps (flipped and shifted when augment) and the three numbers (None when not)."""
    x0, m = tr_x[idx], maps[idx]
    if not augment:
        return x0, m, None, None
    aug = draw_aug(gen, len(idx))
    return apply_aug(x0, aug), apply_aug(m, aug), aug["vec"], aug


def cmd_corr_train(args):
    folder = ps.run_dir(args)
    if (folder / "train.json").exists():
        print(json.dumps({"finished": str(folder / "train.json"), "note": "already trained; nothing run"}), flush=True)
        return
    tr_x, tr_c, train_names, val, vnames, proto = scenes(args.subset)
    recipe = pd5.recipe_check()
    maps, saved_maps = pi.centre_maps(train_names, pi.CENTRE_MAPS)
    nets, _ = ps.load_three(args)
    model, head, feats = build(args.seed, args.augment)
    opt = torch.optim.Adam(list(model.parameters()) + list(head.parameters()), lr=pi.LR, betas=pi.BETAS)
    gen = torch.Generator().manual_seed(args.seed)
    settings = {"design": CODE, "protocol": "EXP-G-04", "model": "correction with its centre head (the method)", "stage": 1,
                "subset": args.subset, "augment": bool(args.augment), "train_scenes": len(train_names), "train_names": train_names,
                "train_per_count": SUBSET_PER_COUNT[args.subset], "validation_file": str(pd5.VALIDATION),
                "validation_scenes": len(vnames),
                "validation_rule": "paper1_interaction.validation_set (seed 12345, 4 draws) and validation_loss, no augmentation",
                "updates": args.updates, "val_every": args.val_every, "patience": args.patience, "batch": pi.BATCH, "lr": pi.LR,
                "betas": list(pi.BETAS), "seed": args.seed, "width": pd5.WIDTH, "centre_weight": pd5.CENTRE_WEIGHT,
                "centre_maps": str(pi.CENTRE_MAPS), "centre_maps_mismatched": len(saved_maps["mask_check"]["mismatched"]),
                "P_mean": pi.P_MEAN, "P_std": pi.P_STD, "sigma_data": pi.SIGMA_DATA, "red_net": args.red_net,
                "blue_net": args.blue_net, "empty_net": args.empty_net, "recipe_from": str(pd5.CENTRE_RUN / "train.json"),
                "recipe_checked": recipe, "delta_weights": pi.weight_count(model), "trainer": "paper1_d14.py corr-train (paper1_d5's "
                "corr-train line for line, with augmentation)",
                "kept_rule": "interaction.pt: the lowest validation loss on the 300, readings every 250 updates and at update 0",
                "monitor": "none (the in-training picture monitor changes no weight)"}
    if args.augment:
        settings["augmentation"] = {"p": AUG_P, "shift": [-AUG_SHIFT, AUG_SHIFT], "rule": "with probability 0.5 a scene is flipped "
                                    "left to right then shifted by dx, dy (whole pixels, uniform on -3..3), edges repeated; centre "
                                    "maps moved alike; aug_in (bias-free linear, from zero) gets (flipped, dx/3, dy/3), 0 when not",
                                    "draws": "a generator seeded by SHA-256 of the main generator's state after the update's draws",
                                    "salt": AUG_SALT.decode(), "aug_in_weights": int(model.aug_in.weight.numel())}
    state = {"update": 0, "seconds": 0.0, "losses": [], "centre": [], "val_curve": [], "best": {"update": None, "validation_loss": math.inf},
             "micro": None if args.micro_batches == "auto" else int(args.micro_batches), "wandb_id": None, "stopped_early_at": None,
             "draws": [], "aug_draws": []}
    resume_path = folder / "resume.pt"
    resumed = False
    if resume_path.exists():
        if not args.resume:
            raise SystemExit(f"{resume_path} exists; pass --resume to continue it (nothing is overwritten)")
        saved = torch.load(resume_path, map_location="cpu", weights_only=False)
        if saved["subset"] != args.subset or saved["updates"] != args.updates or saved.get("augment") != bool(args.augment):
            raise SystemExit("resume.pt is for another subset, update count or augmentation setting")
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
            wb = wandb.init(entity=pi.WANDB_ENTITY, project=pi.WANDB_PROJECT, job_type="paper1-d14",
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
            save_ckpt(folder / "interaction.pt", model, settings, update, v)
        print(json.dumps({"update": update, "validation_loss": round(v, 6), "best_update": state["best"]["update"]}), flush=True)
        if wb is not None:
            wb.log({"validation_loss": v}, step=update)

    def save_resume():
        tmp = folder / "resume.pt.tmp"
        torch.save({"subset": args.subset, "updates": args.updates, "augment": bool(args.augment), "model": model.state_dict(),
                    "head": head.state_dict(), "opt": opt.state_dict(), "gen": gen.get_state(), "state": state}, tmp)
        os.replace(tmp, resume_path)

    if not resumed:
        validate(0)
        save_resume()
    begin, seconds_before = time.time(), state["seconds"]
    for update in range(state["update"] + 1, args.updates + 1):
        idx, sigma, noise = pd5.draw_update(gen, len(tr_x), pi.BATCH)
        x0, m, vec, aug = batch_of(tr_x, maps, idx, gen, args.augment)
        state["draws"].append([int(idx.sum()), round(float(sigma.sum()), 4)])
        if aug is not None:
            state["aug_draws"].append(aug_record(aug))
        x0, count = x0.to(DEV), tr_c[idx].to(DEV)
        sigma, noise, m_idx = sigma.to(DEV), noise.to(DEV), m.to(DEV)
        vec = None if vec is None else vec.to(DEV)
        while True:
            micro = state["micro"] or 1
            try:
                opt.zero_grad(set_to_none=True)
                loss, centre = update_loss(nets, model, head, feats, x0, count, sigma, noise, m_idx, micro, vec)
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
        if update % pd5.RESUME_EVERY == 0 or update == args.stop_at or part_over:
            state["seconds"] = seconds_before + time.time() - begin
            save_resume()
        if update == args.stop_at or part_over:
            print(json.dumps({"stopped_at": update, "resume": str(resume_path),
                              "reason": "--stop-at" if update == args.stop_at else f"--part-hours {args.part_hours}"}), flush=True)
            if wb is not None:
                wb.finish()
            return
    state["seconds"] = seconds_before + time.time() - begin
    save_ckpt(folder / "interaction-final.pt", model, settings, state["update"], state["val_curve"][-1]["validation_loss"])
    torch.save(head.state_dict(), folder / "centre-head-final.pt")
    every = pi.LOSS_CURVE_EVERY
    applied = [a[0] for a in state["aug_draws"]]
    result = {"design": CODE, "stage": 1, "run": args.run, "subset": args.subset, "augment": bool(args.augment),
              "updates": state["update"], "updates_asked": args.updates, "stopped_early_at": state["stopped_early_at"],
              "seconds": round(state["seconds"], 1), "micro_batches": state["micro"], "loss_curve_every": every,
              "loss_curve": [round(float(np.mean(state["losses"][i:i + every])), 6) for i in range(0, len(state["losses"]), every)],
              "centre_curve": [round(float(np.mean(state["centre"][i:i + every])), 6) for i in range(0, len(state["centre"]), every)],
              "validation_curve": state["val_curve"], "validation_loss_plain_sum": state["val_curve"][0]["validation_loss"],
              "best_update": state["best"]["update"], "best_validation_loss": round(state["best"]["validation_loss"], 6),
              "checkpoint": str(folder / "interaction.pt"), "final_checkpoint": str(folder / "interaction-final.pt"),
              "draw_checksums_first_100": state["draws"][:100], "aug_draws_first_100": state["aug_draws"][:100],
              "augmented_share": round(float(np.sum(applied)) / max(1, len(applied) * pi.BATCH), 4) if applied else None,
              "settings": settings, "device": ps.device_name(), "wandb_run": wb.url if wb is not None else None}
    (folder / "train.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({k: result[k] for k in ("updates", "stopped_early_at", "seconds", "micro_batches", "best_update",
                                             "best_validation_loss", "validation_loss_plain_sum", "augmented_share")}), flush=True)
    if wb is not None:
        wb.summary.update({"best_update": result["best_update"], "best_validation_loss": result["best_validation_loss"]})
        wb.finish()


def cmd_corr_split_check(args):
    """Update 1 of an augmented d0-n1000 run, unsplit and split (paper1_d5.cmd_corr_split_check with augmentation on)."""
    folder = ps.run_dir(args)
    device = "cpu" if args.cpu else "gpu"
    target = folder / f"split-{device}.pt"
    if target.exists():
        raise SystemExit(f"{target} exists")
    tr_x, tr_c, train_names, _, _, _ = scenes("d0-n1000")
    maps, _ = pi.centre_maps(train_names, pi.CENTRE_MAPS)
    nets, _ = ps.load_three(args)
    out = {}
    for micro in ([1, args.micro] if args.cpu else [args.micro]):
        model, head, feats = build(pd5.SEED, True)
        gen = torch.Generator().manual_seed(pd5.SEED)
        idx, sigma, noise = pd5.draw_update(gen, len(tr_x), pi.BATCH)
        x0, m, vec, aug = batch_of(tr_x, maps, idx, gen, True)
        loss, _ = update_loss(nets, model, head, feats, x0.to(DEV), tr_c[idx].to(DEV), sigma.to(DEV), noise.to(DEV), m.to(DEV), micro,
                              vec.to(DEV))
        grads = torch.cat([p.grad.detach().flatten().cpu().double() for p in list(model.parameters()) + list(head.parameters())])
        out[micro] = {"loss": loss, "grad": grads}
        print(json.dumps({"device": device, "micro": micro, "loss": loss, "grad_norm": float(grads.norm()),
                          "augmented": int(aug["applied"].sum())}), flush=True)
    torch.save({"device": device, "micro": args.micro, "results": out, "draw": [int(idx.sum()), float(sigma.sum())] + aug_record(aug),
                "device_name": ps.device_name()}, target)


def cmd_corr_first_update(args):
    """The design's identity (see the docstring) on --subset, on this GPU in this process."""
    folder = ps.run_dir(args)
    tr_x, tr_c, train_names, _, _, _ = scenes(args.subset)
    maps, _ = pi.centre_maps(train_names, pi.CENTRE_MAPS)
    nets, _ = ps.load_three(args)
    micro = args.micro

    def one(kind):
        gen = torch.Generator().manual_seed(pd5.SEED)
        if kind == "d5":
            model, head, feats = pd5.build_correction(pd5.SEED)
        else:
            model, head, feats = build(pd5.SEED, kind == "aug-none")
        start = {n: p.detach().cpu().clone() for n, p in model.named_parameters()}
        opt = torch.optim.Adam(list(model.parameters()) + list(head.parameters()), lr=pi.LR, betas=pi.BETAS)
        idx, sigma, noise = pd5.draw_update(gen, len(tr_x), pi.BATCH)
        args_ = (nets, model, head, feats, tr_x[idx].to(DEV), tr_c[idx].to(DEV), sigma.to(DEV), noise.to(DEV), maps[idx].to(DEV), micro)
        opt.zero_grad(set_to_none=True)
        if kind == "d5":
            loss, _ = pd5.update_loss(*args_)
        elif kind == "plain":
            loss, _ = update_loss(*args_)
        else:                                               # augmented network, every scene's draw forced to "left as it is"
            loss, _ = update_loss(*args_, torch.zeros(pi.BATCH, AUG_DIM, device=DEV))
        named = [(n, p) for n, p in model.named_parameters()] + [("head." + n, p) for n, p in head.named_parameters()]
        grads = {n: (p.grad.detach().double().cpu().clone() if p.grad is not None else torch.zeros_like(p).double().cpu())
                 for n, p in named}
        opt.step()
        return loss, grads, start, [int(idx.sum()), round(float(sigma.sum()), 4)]

    l5, g5, s5, d5 = one("d5")
    lp, gp, sp, dp = one("plain")
    la, ga, sa, da = one("aug-none")
    shared = list(g5)
    rel = lambda a, b: float((a - b).norm() / b.norm())
    cat = lambda g: torch.cat([g[n].flatten() for n in shared])
    out = {"subset": args.subset, "micro_batches": micro, "device": ps.device_name(), "draws_equal": d5 == dp == da,
           "plain_vs_d5": {"loss": [lp, l5], "loss_relative_difference": abs(lp - l5) / abs(l5),
                           "gradient_relative_difference": rel(cat(gp), cat(g5)),
                           "start_weights_equal": all(torch.equal(sp[n], s5[n]) for n in s5)},
           "augmented_left_as_is_vs_plain": {"loss": [la, lp], "loss_relative_difference": abs(la - lp) / abs(lp),
                                             "gradient_relative_difference_shared": rel(cat(ga), cat(gp)),
                                             "aug_in_gradient_max_abs": float(ga["aug_in.weight"].abs().max()),
                                             "start_weights_equal_shared": all(torch.equal(sa[n], sp[n]) for n in sp),
                                             "aug_in_start_all_zero": bool((sa["aug_in.weight"] == 0).all())},
           "rule": f"pass: draws equal; loss within {FIRST_UPDATE_TOL_LOSS} relative and gradient within {FIRST_UPDATE_TOL_GRAD} "
                   "relative, for this trainer with augmentation off against paper1_d5's functions and for the augmented network "
                   "with every scene left as it is against the plain one; start weights equal; aug_in's gradient exactly 0"}
    a, b = out["plain_vs_d5"], out["augmented_left_as_is_vs_plain"]
    out["passed"] = bool(out["draws_equal"] and a["loss_relative_difference"] <= FIRST_UPDATE_TOL_LOSS
                         and a["gradient_relative_difference"] <= FIRST_UPDATE_TOL_GRAD and a["start_weights_equal"]
                         and b["loss_relative_difference"] <= FIRST_UPDATE_TOL_LOSS
                         and b["gradient_relative_difference_shared"] <= FIRST_UPDATE_TOL_GRAD and b["aug_in_gradient_max_abs"] == 0.0
                         and b["start_weights_equal_shared"] and b["aug_in_start_all_zero"])
    (folder / f"first-update-{args.subset}.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1), flush=True)
    if not out["passed"]:
        raise SystemExit(1)


def cmd_corr_reuse_check(args):
    """D5's paper1-d5-corr-n500 as cell n500's stage 1: its record must be this file's recipe with augmentation off on d0-n500."""
    folder = ps.run_dir(args)
    t = json.loads((D5_CORR_N500 / "train.json").read_text())
    s = t["settings"]
    want = {"subset": "d0-n500", "updates": pd5.UPDATES, "val_every": pd5.VAL_EVERY, "patience": pd5.PATIENCE, "batch": pi.BATCH,
            "lr": pi.LR, "betas": list(pi.BETAS), "seed": pd5.SEED, "width": pd5.WIDTH, "centre_weight": pd5.CENTRE_WEIGHT,
            "centre_maps": str(pi.CENTRE_MAPS), "validation_file": str(pd5.VALIDATION), "red_net": str(ps.RED_NET),
            "blue_net": str(ps.BLUE_NET), "empty_net": str(ps.EMPTY_NET), "train_scenes": 500}
    diff = {k: [s.get(k), v] for k, v in want.items() if s.get(k) != v}
    _, _, names500, _, _, _ = scenes("d0-n500")
    out = {"reused": str(D5_CORR_N500), "differences": diff, "train_names_equal": s.get("train_names") == names500,
           "updates_run": t["updates"], "stopped_early_at": t["stopped_early_at"], "best_update": t["best_update"],
           "best_validation_loss": t["best_validation_loss"], "micro_batches": t["micro_batches"], "device": t["device"],
           "files": {f: (D5_CORR_N500 / f).exists() for f in ("interaction.pt", "centre-head-final.pt", "train.json")}}
    out["passed"] = bool(not diff and out["train_names_equal"] and all(out["files"].values()))
    (folder / "corr-reuse-check.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1), flush=True)
    if not out["passed"]:
        raise SystemExit(1)


# ---------------------------------------------------------------------------------------------------------------------------------------
# Stage 2: D11's layout fine-tune on the subset


class AugView:
    """Indexing returns the rows flipped and shifted by the current update's draws (holder['aug']); for the centre maps it also
    appends the three numbers as three constant planes, which chunk_loss takes off again (so each chunk gets its own rows)."""

    def __init__(self, t, holder, planes):
        self.t, self.holder, self.planes = t, holder, planes

    def __len__(self):
        return len(self.t)

    def __getitem__(self, idx):
        aug = self.holder["aug"]
        if aug is None or len(aug["vec"]) != len(idx):
            raise RuntimeError("D14: scenes taken without this update's augmentation draws")
        out = apply_aug(self.t[idx], aug)
        if self.planes:
            out = torch.cat([out, aug["vec"].view(-1, AUG_DIM, 1, 1).expand(-1, -1, *out.shape[-2:]).to(out.dtype)], 1)
        return out


def stage1_folder(cell):
    return D5_CORR_N500 if cell == "n500" else ROOT / f"paper1-d14-corr-{cell}"


def load_stage1_net(start, augment, layout=True):
    """Stage 1's interaction.pt as a LayoutNet (or AugLayoutNet), layout_in at zero; with layout False, as stage 1's own class."""
    ckpt = torch.load(Path(start) / "interaction.pt", map_location="cpu")
    if bool(ckpt.get("augment_input")) != augment:
        raise SystemExit(f"{start}/interaction.pt: augment_input {bool(ckpt.get('augment_input'))}, cell augment {augment}")
    cls = (AugLayoutNet if augment else pdl.LayoutNet) if layout else (AugNet if augment else pi.InteractionNet)
    net = cls(ckpt["width"], ckpt.get("groups", pi.GROUPS))
    res = net.load_state_dict(ckpt["delta"], strict=False)
    missing = sorted(k for k in res.missing_keys if not k.startswith("layout_in."))
    if missing or res.unexpected_keys:
        raise SystemExit(f"stage 1's weights do not fit: missing {missing}, unexpected {list(res.unexpected_keys)}")
    return net, ckpt


def cmd_ft_train(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", choices=CELLS, required=True)
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--run", required=True)
    ap.add_argument("--start-run", default=None, help="stage 1's folder under --root (default: the cell's; the smoke gives its own)")
    known, rest = ap.parse_known_args(argv)
    subset, augment = CELLS[known.cell]
    start = Path(known.root) / known.start_run if known.start_run else stage1_folder(known.cell)
    if not (start / "train.json").exists():
        raise SystemExit(f"{start} has no train.json: stage 1 has not finished")
    zero = "--updates" in rest and rest[rest.index("--updates") + 1] == "0"
    gate = Path(known.root) / known.run / "check-start" / "check-start.json"
    if not zero and not (gate.exists() and json.loads(gate.read_text()).get("all_pass")):
        raise SystemExit(f"{gate} is missing or does not pass: the fine-tune starts only after ft-check-start")
    s1 = json.loads((start / "train.json").read_text())
    if s1["settings"]["subset"] != subset or bool(s1["settings"].get("augment", False)) != augment:
        raise SystemExit(f"{start}: subset {s1['settings']['subset']}, augment {s1['settings'].get('augment')}; cell {known.cell}")
    import paper1_rollout_train as prt
    tr_x, tr_c, train_names, val, vnames, _ = scenes(subset)
    maps, saved_maps = pi.centre_maps(train_names, pi.CENTRE_MAPS)
    holder = {"aug": None}
    base_draw, base_chunk = prt.draw_update, prt.chunk_loss

    def load_data(positives=None, start_=None):
        x = AugView(tr_x, holder, False) if augment else tr_x
        m = AugView(maps, holder, True) if augment else maps
        return x, tr_c, m, val, {"train_scenes": len(train_names), "validation_scenes": len(vnames), "subset": subset,
                                 "validation_file": str(pd5.VALIDATION), "centre_maps": str(pi.CENTRE_MAPS),
                                 "centre_maps_mask_check": len(saved_maps["mask_check"]["mismatched"]), "augment": augment}

    def load_start(folder=None):
        net, ckpt = load_stage1_net(start, augment)
        head = nn.Conv2d(ckpt["width"], 2, 1)
        head.load_state_dict(torch.load(start / "centre-head-final.pt", map_location="cpu"))
        record = {k: v for k, v in ckpt.items() if k not in ("delta", "settings")}
        return net.to(prt.DEV).train(), head.to(prt.DEV).train(), record

    def draw_update(gen, rgen, n_train, batch, variant):
        out = base_draw(gen, rgen, n_train, batch, variant)
        holder["aug"] = draw_aug(gen, batch) if augment else None
        if augment:
            holder.setdefault("records", []).append(aug_record(holder["aug"]))
        return out

    def chunk_loss(variant, nets, model, head, feats, x0, count, sigma, noise, maps_, states=None):
        vec = None
        if augment:
            maps_, vec = maps_[:, :2], maps_[:, 2:2 + AUG_DIM, 0, 0].contiguous()
        with pdl.conditioned(model, maps_ * pdl.keep_mask(noise).to(maps_.dtype)):
            with augmented(model, vec) if augment else contextlib.nullcontext():
                return base_chunk(variant, nets, model, head, feats, x0, count, sigma, noise, maps_, states)

    prt.load_data, prt.load_start, prt.draw_update, prt.chunk_loss = load_data, load_start, draw_update, chunk_loss
    prt.CODES = {**prt.CODES, "control": CODE}
    prt.START_VALIDATION_LOSS = s1["best_validation_loss"]
    folder = Path(known.root) / known.run
    folder.mkdir(parents=True, exist_ok=True)
    record = {"design": CODE, "stage": 2, "cell": known.cell, "subset": subset, "augment": augment,
              "start_weights": str(start / "interaction.pt"), "start_weights_sha256": pd5.sha256_file(start / "interaction.pt"),
              "start_update": s1["best_update"], "start_best_validation_loss": s1["best_validation_loss"],
              "start_head": str(start / "centre-head-final.pt"), "start_head_update": s1["updates"],
              "start_head_sha256": pd5.sha256_file(start / "centre-head-final.pt"),
              "recipe": "paper1_d11_layout.py train (P1-cb's control fine-tune with D11's layout input), unchanged; the replacements "
                        "are in paper1_d14.py's docstring",
              "note": "train.json's settings.start_centre_head and start_validation_loss_recorded carry paper1_rollout_train's fixed "
                      "wording; this file holds the true start", "train_names": train_names}
    rec_path = folder / "d14-start.json"
    if rec_path.exists():
        if json.loads(rec_path.read_text()) != record:
            raise SystemExit(f"{rec_path} records another start")
    else:
        rec_path.write_text(json.dumps(record, indent=1) + "\n")
    # paper1_d11_layout.cmd_train is not called: it would wrap load_start and chunk_loss again (its LayoutNet conversion drops aug_in).
    # The two replacements above are its two, made here, with the same LayoutNet, layout drop and conditioning.
    prt.main(["train", "--variant", "control", "--run", known.run, "--root", known.root, "--start", str(start), *rest])


def cmd_ft_check_start(argv):
    """D11's identities 1 and 2 on the new start (see the docstring)."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", choices=CELLS, required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--zero-run", required=True)
    ap.add_argument("--start-run", default=None)
    ap.add_argument("--per-count", type=int, default=16)
    args = ap.parse_args(argv)
    import paper1_rollout_train as prt
    subset, augment = CELLS[args.cell]
    start = Path(args.root) / args.start_run if args.start_run else stage1_folder(args.cell)
    s1 = json.loads((start / "train.json").read_text())
    folder = Path(args.root) / args.run
    folder.mkdir(parents=True, exist_ok=True)
    ns = argparse.Namespace(red_net=str(ps.RED_NET), blue_net=str(ps.BLUE_NET), empty_net=str(ps.EMPTY_NET), edm2=str(ps.EDM2_DIR))
    nets, _ = ps.load_three(ns)
    _, _, train_names, val, vnames, _ = scenes(subset)
    vx, vc = val[0], val[1]
    vmaps, _ = pi.centre_maps(vnames, pi.CENTRE_MAPS)
    base, _ = load_stage1_net(start, augment, layout=False)
    base = base.to(DEV).eval().requires_grad_(False)
    net, _ = load_stage1_net(start, augment)
    net = net.to(DEV).eval().requires_grad_(False)
    gen = torch.Generator().manual_seed(0)
    rows, worst = [], {"no_layout": 0.0, "layout_through_zero": 0.0, "aug_zero": 0.0}
    with torch.no_grad():
        for s in (80.0, 10.52, 2.9, 0.5, 0.05):
            for k in ps.COUNTS:
                sel = (vc == k).nonzero().squeeze(1)[:args.per_count]
                x0 = vx[sel].to(DEV)
                xt = x0 + s * torch.randn(x0.shape, generator=gen).to(DEV)
                n, sigma0 = len(sel), torch.tensor(s, device=DEV)
                ref = pi.interaction_denoiser(nets, base, k, n, applications=2)(xt, sigma0, 0)
                none = pdl.layout_denoiser(nets, net, k, n, None, 2)(xt, sigma0, 0)
                given = pdl.layout_denoiser(nets, net, k, n, vmaps[sel], 2)(xt, sigma0, 0)
                e = {"no_layout": float((none - ref).abs().max()), "layout_through_zero": float((given - ref).abs().max())}
                if augment:
                    with augmented(net, torch.zeros(n, AUG_DIM, device=DEV)):
                        z = pdl.layout_denoiser(nets, net, k, n, vmaps[sel], 2)(xt, sigma0, 0)
                    e["aug_zero"] = float((z - ref).abs().max())
                for key, v in e.items():
                    worst[key] = max(worst[key], v)
                rows.append({"sigma": s, "count": k, "pictures": n, **e})
    zero = json.loads((Path(args.root) / args.zero_run / "train.json").read_text())
    v0 = zero["validation_curve"][0]["validation_loss"]
    rel = abs(v0 - s1["best_validation_loss"]) / s1["best_validation_loss"]
    out = {"cell": args.cell, "start": str(start),
           "identity_1": {"rule": "stage 1's network as a LayoutNet (layout input at zero), applied twice as B442, equals stage 1's "
                                  "network exactly with no layout, with each validation scene's layout, and (augmentation) with aug_in "
                                  "given zeros; validation scenes, five noise levels, three counts", "rows": rows, "worst": worst,
                          "pass": all(v <= START_TOL for v in worst.values())},
           "identity_2": {"zero_run": args.zero_run, "validation_loss_at_update_0": v0,
                          "stage1_best_validation_loss": s1["best_validation_loss"], "relative_difference": rel,
                          "tolerance": prt.TOL_VALIDATION, "device": zero["device"], "code": zero["code"],
                          "pass": rel < prt.TOL_VALIDATION and zero["updates"] == 0 and zero["code"] == CODE},
           "device": ps.device_name()}
    out["all_pass"] = out["identity_1"]["pass"] and out["identity_2"]["pass"]
    (folder / "check-start.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: (v if k != "identity_1" else {kk: vv for kk, vv in v.items() if kk != "rows"}) for k, v in out.items()},
                     indent=1), flush=True)
    if not out["all_pass"]:
        raise SystemExit(1)


def cmd_sampling_checkpoint(args):
    """interaction-final.pt without aug_in as interaction-final-sampling.pt (what paper1_d11_layout.load_layout reads), checked."""
    folder = Path(args.root) / args.run
    src, dst = folder / "interaction-final.pt", folder / "interaction-final-sampling.pt"
    if not (folder / "train.json").exists():
        raise SystemExit(f"{folder} has no train.json: the fine-tune has not finished")
    if dst.exists():
        print(json.dumps({"exists": str(dst), "note": "kept"}), flush=True)
        return
    ckpt = torch.load(src, map_location="cpu")
    aug_w = ckpt["delta"].get("aug_in.weight")
    out = dict(ckpt)
    out["delta"] = {k: v for k, v in ckpt["delta"].items() if k != "aug_in.weight"}
    out["d14_sampling"] = {"from": str(src), "from_sha256": pd5.sha256_file(src), "aug_in_removed": aug_w is not None,
                           "aug_in_weight": aug_w, "rule": "at sampling the three augmentation numbers are 0 and aug_in has no bias"}
    out.pop("augment_input", None)
    tmp = folder / "interaction-final-sampling.pt.tmp"
    torch.save(out, tmp)
    net, rec = pdl.load_layout(tmp)
    if not rec["layout_in_trained"]:
        raise SystemExit("the fine-tune's checkpoint has no trained layout input")
    full = (AugLayoutNet if aug_w is not None else pdl.LayoutNet)(ckpt["width"], ckpt.get("groups", pi.GROUPS))
    full.load_state_dict(ckpt["delta"])
    full = full.to(DEV).eval()
    torch.manual_seed(0)
    n = 6
    x, d = torch.randn(n, 3, 64, 64, device=DEV), [torch.randn(n, 3, 64, 64, device=DEV) for _ in range(3)]
    sigma, count, layout = torch.tensor([0.05, 0.4, 1.2, 3.8, 10.5, 80.0], device=DEV), torch.tensor([1, 2, 3, 1, 2, 3], device=DEV), \
        torch.rand(n, 2, 64, 64, device=DEV)
    with torch.no_grad():
        with pdl.conditioned(net, layout):
            a = net(x, sigma, count, *d)
        with pdl.conditioned(full, layout):
            b = full(x, sigma, count, *d)
            if aug_w is not None:
                with augmented(full, torch.zeros(n, AUG_DIM, device=DEV)):
                    c = full(x, sigma, count, *d)
            else:
                c = b
    diff = max(float((a - b).abs().max()), float((a - c).abs().max()))
    if diff != 0.0:
        os.remove(tmp)
        raise SystemExit(f"the sampling checkpoint differs from the trained network by {diff}")
    os.replace(tmp, dst)
    rec = {"sampling_checkpoint": str(dst), "sha256": pd5.sha256_file(dst), "from": str(src), "aug_in_removed": aug_w is not None,
           "max_abs_difference_with_layout": diff}
    (folder / "sampling-checkpoint.json").write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps(rec), flush=True)


# ---------------------------------------------------------------------------------------------------------------------------------------
# The subsets' counters


def full_counter_data():
    data = torch.load(COUNTER_FULL / "data.pt", weights_only=False)
    where = {(m["set"], m["index"]): i for i, m in enumerate(data["meta"])}
    return data, where


def scene_rows(entries, where):
    rows = []
    for e in entries:
        key = (RENDER_SET_NAMES[e["render_set"]], int(e["render_index"]))
        if key not in where:
            raise SystemExit(f"{e['name']} ({key}) is not in {COUNTER_FULL}/data.pt")
        rows.append(where[key])
    return rows


def cmd_counter_data(args):
    folder = ps.run_dir(args)
    if (folder / "data.pt").exists():
        raise SystemExit(f"{folder}/data.pt exists; never overwrite")
    rec = check_subset_counts(pd5.check_protocol())
    entries = rec["subsets"][args.subset]["scenes"]
    listed = [ln for ln in (pd5.SUBSETS / f"{args.subset}.txt").read_text().splitlines() if ln]
    if sorted(e["name"] for e in entries) != sorted(listed):
        raise SystemExit(f"subsets.json's {args.subset} differs from {args.subset}.txt")
    data, where = full_counter_data()
    rows = scene_rows(entries, where)
    same = 0
    for e, i in zip(entries, rows):
        pack = np.asarray(Image.open(pd5.PACK / e["name"]).convert("RGB"))
        same += int(np.array_equal(pack, data["images"][i].numpy()))
    meta = []
    for e, i in zip(entries, rows):
        m = dict(data["meta"][i])
        m.update(name=e["name"], split="test" if m["index"] % 10 == 0 else "val" if m["index"] % 10 == 1 else "train")
        meta.append(m)
    out = {"images": data["images"][rows].clone(), "centres": [data["centres"][i] for i in rows], "asked": [data["asked"][i] for i in rows],
           "meta": meta, "rule": data["rule"] + f"; the subset {args.subset}'s scenes only (paper1_d14.py counter-data)"}
    torch.save(out, folder / "data.pt")
    split = {s: sum(m["split"] == s for m in meta) for s in ("train", "val", "test")}
    summary = {"subset": args.subset, "scenes": len(rows), "split": split, "pack_picture_equal": same,
               "source": str(COUNTER_FULL / "data.pt"),
               "hidden_objects": int(sum(sum(a) for a in out["asked"]) - sum(len(c[0]) + len(c[1]) for c in out["centres"]))}
    (folder / "counter-data.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary), flush=True)


def cmd_counter_train(args):
    import paper1_best_sampler as pbs
    folder = ps.run_dir(args)
    if (folder / "counter.pt").exists():
        raise SystemExit(f"{folder}/counter.pt exists; never overwrite")
    full = torch.load(COUNTER_FULL / "counter.pt", map_location="cpu", weights_only=False)["settings"]
    fdata = torch.load(COUNTER_FULL / "data.pt", weights_only=False)
    full_updates = full["epochs"] * (sum(m["split"] == "train" for m in fdata["meta"]) // full["batch"])
    del fdata
    data = torch.load(folder / "data.pt", weights_only=False)
    per_epoch = sum(m["split"] == "train" for m in data["meta"]) // full["batch"]
    if per_epoch < 1:
        raise SystemExit("fewer training scenes than one batch")
    epochs = int(round(full_updates / per_epoch))
    ns = argparse.Namespace(stage="counter-train", out=str(folder), run=args.run, root=args.root, epochs=epochs, batch=full["batch"],
                            lr=full["lr"], width=full["width"], seed=full["seed"], mean_empty=full["mean_empty"])
    rec = {"recipe_from": str(COUNTER_FULL / "counter.pt"), "full_settings": full, "full_updates": full_updates,
           "updates_per_epoch_here": per_epoch, "epochs_here": epochs, "updates_here": epochs * per_epoch,
           "changed": "epochs only, so the number of updates equals P1-ai's"}
    (folder / "counter-train.json").write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps(rec), flush=True)
    pbs.cmd_counter_train(ns)


def cmd_counter_check(args):
    import paper1_best_sampler as pbs
    folder = ps.run_dir(args)
    proto = pd5.check_protocol()
    rec = check_subset_counts(proto)
    data, where = full_counter_data()
    vrows = scene_rows(rec["validation"]["scenes"], where)
    vnames = pd5.validation_names()
    if sorted(e["name"] for e in rec["validation"]["scenes"]) != sorted(vnames):
        raise SystemExit("subsets.json's validation scenes differ from validation-300.txt")
    pics = data["images"][vrows].float() / 255.0
    truth = pbs.true_counts([data["centres"][i] for i in vrows])
    out = {"subset": args.subset, "validation_300": {}, "full_counter_recorded_per_colour": COUNTER_FULL_PER_COLOUR}
    for label, path in (("this", folder / "counter.pt"), ("full", COUNTER_FULL / "counter.pt")):
        c = pbs.LearnedCounter(path)
        out["validation_300"][label] = {"counter": str(path), "threshold": c.thr,
                                        **pbs.agreement(list(zip(*c.counts(pics))), truth)}
    own = torch.load(folder / "data.pt", weights_only=False)
    te = [i for i, m in enumerate(own["meta"]) if m["split"] == "test"]
    c = pbs.LearnedCounter(folder / "counter.pt")
    out["subset_test_part"] = pbs.agreement(list(zip(*c.counts(own["images"][te].float() / 255.0))),
                                            pbs.true_counts([own["centres"][i] for i in te]))
    out["note"] = "reported, deciding nothing (the design); truth is the visible objects' count, as P1-ai's check"
    (folder / "counter-check.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1), flush=True)


# ---------------------------------------------------------------------------------------------------------------------------------------
# selftest


def cmd_selftest(args):
    torch.manual_seed(0)
    width = 32
    checks = {}
    torch.manual_seed(5)
    plain = pi.InteractionNet(width)
    after_plain = torch.rand(3)
    torch.manual_seed(5)
    augn = AugNet(width)
    after_aug = torch.rand(3)
    checks["an augmented network starts from a plain one's weights"] = all(
        torch.equal(p, augn.state_dict()[k]) for k, p in plain.state_dict().items())
    checks["aug_in draws nothing from the global stream"] = torch.equal(after_plain, after_aug)
    with torch.no_grad():
        augn.conv_out.weight.normal_(0, 0.05)
        plain.conv_out.weight.copy_(augn.conv_out.weight)
    n = 4
    x, d = torch.randn(n, 3, 64, 64), [torch.randn(n, 3, 64, 64) for _ in range(3)]
    sigma, count = torch.tensor([0.4, 1.2, 3.8, 10.5]), torch.tensor([1, 2, 3, 2])
    with torch.no_grad():
        ref = plain(x, sigma, count, *d)
        none = augn(x, sigma, count, *d)
        with augmented(augn, torch.rand(n, AUG_DIM)):
            zero_init = augn(x, sigma, count, *d)
        augn.aug_in.weight.normal_(0, 0.05)
        with augmented(augn, torch.zeros(n, AUG_DIM)):
            zeros = augn(x, sigma, count, *d)
        with augmented(augn, torch.rand(n, AUG_DIM)):
            moved = augn(x, sigma, count, *d)
    checks["no numbers: the plain output"] = float((none - ref).abs().max()) == 0.0
    checks["numbers through aug_in at zero: the plain output"] = float((zero_init - ref).abs().max()) == 0.0
    checks["three zeros through a trained aug_in: the plain output"] = float((zeros - ref).abs().max()) == 0.0
    checks["nonzero numbers through a trained aug_in change the output"] = float((moved - ref).abs().max()) > 1e-4
    lay = AugLayoutNet(width)
    checks["AugLayoutNet holds layout_in and aug_in"] = hasattr(lay, "layout_in") and hasattr(lay, "aug_in")
    # the flip and shift
    img = torch.zeros(1, 3, 64, 64)
    img[0, :, 10, 20] = 1.0
    cmap = torch.zeros(1, 2, 64, 64)
    cmap[0, 0, 10, 20] = 1.0
    aug = {"applied": torch.tensor([True]), "dx": torch.tensor([2]), "dy": torch.tensor([-3]), "vec": torch.tensor([[1.0, 2 / 3, -1.0]])}
    a_img, a_map = apply_aug(img, aug), apply_aug(cmap, aug)
    yx_img = (a_img[0, 0] == 1).nonzero().tolist()
    yx_map = (a_map[0, 0] == 1).nonzero().tolist()
    checks["flip then shift moves (y, x) to (y + dy, 63 - x + dx)"] = yx_img == [[7, 45]] and yx_map == [[7, 45]]
    edge = torch.arange(64.0).view(1, 1, 1, 64).expand(1, 1, 64, 64).clone()
    e2 = apply_aug(edge, {"applied": torch.tensor([True]), "dx": torch.tensor([3]), "dy": torch.tensor([0]),
                          "vec": torch.zeros(1, 3)})
    checks["edges are filled by repeating the border"] = bool((e2[0, 0, :, :4] == 63.0).all()) and float(e2[0, 0, 0, 63]) == 3.0
    none_aug = {"applied": torch.tensor([False]), "dx": torch.tensor([0]), "dy": torch.tensor([0]), "vec": torch.zeros(1, 3)}
    checks["a scene left as it is is unchanged"] = torch.equal(apply_aug(img, none_aug), img)
    # the draws
    gen = torch.Generator().manual_seed(0)
    torch.randn(5, generator=gen)
    before = gen.get_state().clone()
    a1, a2 = draw_aug(gen, 20000), draw_aug(gen, 20000)
    checks["the draws leave the main generator untouched"] = torch.equal(before, gen.get_state())
    checks["the same state gives the same draws"] = all(torch.equal(a1[k], a2[k]) for k in a1)
    torch.randn(1, generator=gen)
    a3 = draw_aug(gen, 20000)
    checks["another state gives other draws"] = not torch.equal(a1["applied"], a3["applied"])
    checks["about half the scenes are augmented"] = abs(float(a1["applied"].float().mean()) - AUG_P) < 0.02
    ap_ = a1["applied"]
    checks["shifts cover -3 to 3 where applied, 0 where not"] = (sorted(set(a1["dx"][ap_].tolist())) == list(range(-3, 4))
                                                                and int(a1["dx"][~ap_].abs().sum() + a1["dy"][~ap_].abs().sum()) == 0)
    checks["the three numbers"] = bool(torch.equal(a1["vec"][:, 0], ap_.float())
                                       and torch.allclose(a1["vec"][:, 1] * 3, a1["dx"].float()))
    # the centre maps under the flip: the bump of an object moves with the object
    print(json.dumps(checks, indent=1), flush=True)
    folder = ps.run_dir(args)
    (folder / "selftest.json").write_text(json.dumps(checks, indent=1) + "\n")
    if not all(checks.values()):
        raise SystemExit(1)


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

    p = sub.add_parser("corr-train")
    common(p, nets=True)
    p.add_argument("--no-wandb", dest="wandb", action="store_false")
    for f in ("--wandb-title", "--wandb-notes", "--wandb-tags", "--wandb-group"):
        p.add_argument(f, default=None)
    p.add_argument("--subset", choices=tuple(SUBSET_PER_COUNT), required=True)
    p.add_argument("--augment", action="store_true")
    p.add_argument("--seed", type=int, default=pd5.SEED)
    p.add_argument("--updates", type=int, default=pd5.UPDATES)
    p.add_argument("--val-every", type=int, default=pd5.VAL_EVERY)
    p.add_argument("--patience", type=int, default=pd5.PATIENCE)
    p.add_argument("--micro-batches", default="auto")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--stop-at", type=int, default=None)
    p.add_argument("--part-hours", type=float, default=None)
    p = sub.add_parser("corr-split-check")
    common(p, nets=True)
    p.add_argument("--micro", type=int, default=2)
    p.add_argument("--cpu", action="store_true")
    p = sub.add_parser("corr-first-update")
    common(p, nets=True)
    p.add_argument("--subset", choices=tuple(SUBSET_PER_COUNT), required=True)
    p.add_argument("--micro", type=int, default=2)
    p = sub.add_parser("corr-reuse-check")
    common(p)
    p = sub.add_parser("sampling-checkpoint")
    common(p)
    for name in ("counter-data", "counter-train", "counter-check"):
        p = sub.add_parser(name)
        common(p)
        p.add_argument("--subset", choices=tuple(SUBSET_PER_COUNT), required=True)
    p = sub.add_parser("selftest")
    common(p)
    return ap


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "ft-train":
        return cmd_ft_train(argv[1:])
    if argv and argv[0] == "ft-check-start":
        return cmd_ft_check_start(argv[1:])
    args = build_parser().parse_args(argv)
    {"corr-train": cmd_corr_train, "corr-split-check": cmd_corr_split_check, "corr-first-update": cmd_corr_first_update,
     "corr-reuse-check": cmd_corr_reuse_check, "sampling-checkpoint": cmd_sampling_checkpoint, "counter-data": cmd_counter_data,
     "counter-train": cmd_counter_train, "counter-check": cmd_counter_check, "selftest": cmd_selftest}[args.cmd](args)


if __name__ == "__main__":
    main()
