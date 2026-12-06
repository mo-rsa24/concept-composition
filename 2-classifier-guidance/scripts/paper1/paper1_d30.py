#!/usr/bin/env python3
"""Paper 1, design D30: the rival that D14 is read against (artifacts/notes/paper-1-investigation/review-experiment-designs.md,
section "D30: the rival that D14 is read against", commits 49d764f1 and 946b3e41; the owner's yes and the supervisor's reading on
artifacts/notes/progress/setup/supervisor.md, entry of 2026-12-06 14:29 UTC). The bar and the prediction are the design's; this
file holds no threshold of the blind round and writes no verdict. It trains; it does not sample. It imports paper1_d5.py,
paper1_d14.py, paper1_g06_joint_layout.py, paper1_joint_model.py, paper1_d11_layout.py, paper1_rollout_train.py and
paper1_interaction.py and changes none of them on disk.

The four cells, one per D14 set, each seeing only its subset's joint scenes:
  n500        d0-n500 (53, 178, 269 scenes at counts 1, 2, 3), no augmentation
  n500-aug    d0-n500, with augmentation
  n1000       d0-n1000 (107, 356, 537), no augmentation
  n1000-aug   d0-n1000, with augmentation
Each is two stages, and the second starts from the first:
  base    the joint model trained from scratch on the subset by D5's joint recipe (paper1_d5.py joint-pack and joint-train, commit
          891cc8db: EDM2's train_edm2.py through method_search/edm2_scaled_ramp.py, preset edm2-img64-xs, batch 256 accumulated
          from 8 passes of 32 on a 12 GB card, seed 20261124, the six-number label, learning-rate ramp of P1-p's length (M7_NIMG
          4,014,080), 1,984,000 images (7,750 updates), a 0.100 EMA snapshot every 64,000 images, training-state every 512,000).
          Never P1-p or EXP-G-06's start: those saw all 6,546 scenes. Folder paper1-d30-base-<cell>; the n500 cell reuses D5's
          paper1-d5-joint-n500 (D5 trains exactly this network) after base-reuse-check compares its record with this recipe and
          stops on a difference. Kept snapshot: paper1_d5.py joint-validate, unchanged (the 0.100 snapshot with the lowest loss on
          the 300 validation scenes of paper1-g04-subsets/validation-300.txt, D14's rule), written to validation.json.
  layout  EXP-G-06's layout fine-tune (paper1_g06_joint_layout.py train, commits 9b60f862 and ec5982ff) on the same subset, from the
          base's kept snapshot. Folder paper1-d30-layout-<cell>. Unchanged from EXP-G-06: D11's layout input (a zero-start 3 x 3
          convolution from the two centre maps, added to the first convolution's output), every weight trained, EDM2's loss with
          the network's learned uncertainty, D11's draws (paper1_rollout_train.draw_update, seeds 0 and 5,000, 'control'), D11's
          3-in-10 layout drop by the update's own noise, Adam (0.9, 0.99) fresh at a constant 0.012, 13,000 updates of 64 as two
          passes of 32, the 0.100 power-function EMA counted from the fine-tune's start, an EMA snapshot every 1,000 updates and at
          update 0 in EDM2's stored form, resume.pt every 1,000 updates. The rate: every base run's schedule is at its full 0.012
          from image 37,383 to the end (EDM2's decay starts at 35,000 batches, 8.96 million images), so 0.012 is the rate each base
          was training at when any of its snapshots was taken and the rate EDM2's schedule gives over the fine-tune's 832,000 more
          images, the reason EXP-G-06 gives for its own. Replaced for the subset: the training scenes are the subset's and each
          scene's layout is its own centre maps (paper1-pack-joint4-touching/centre-maps.pt); the held-out scenes are the protocol's
          300 (not the 728); the start is the base's kept snapshot; the kept snapshot is the EMA snapshot with the lowest loss on the
          300 with each scene's own layout given, update 0 included, ties to the later (EXP-G-06's keep rule on the 300, which is
          D14's rule); the loss with no layout is recorded beside it. The update-0 identity is EXP-G-06's, run by ft-train before
          its first update and by ft-check-start on a zero-update run.

Augmentation (D14's, paper1_d14.py commit 24ca8281, in both stages of the -aug cells). With probability 0.5 a scene is flipped left
to right and then shifted by whole pixels dx, dy, each uniform on -3 to +3, the edges filled by repeating the border; the layout (its
centre maps) is moved by the same flip and shift; the network gets the three numbers (flipped, dx / 3, dy / 3), all 0 for a scene
left as it is, through aug_in, a bias-free linear layer at zero added to the first convolution's output (paper1_d30_edm2.AugPrecond).
At sampling the three numbers are 0, so with no bias the network is the joint model's own function (the sampler never passes them).
  base    inside EDM2's loop: paper1_d30_edm2.AugEDM2Loss draws the augmentation per accumulation round from its own generator,
          seeded from (the update's image count, the round), after sigma and noise are drawn, so the pictures, sigmas and noise
          of every round are those of the run without augmentation, and a resumed run draws the same ones. EDM2's optimiser, EMA,
          learning-rate schedule and snapshots are unchanged and include aug_in.
  layout  paper1_d14.draw_aug and apply_aug as D14's stage 2 uses them: after the update's draws, a generator seeded from the main
          generator's state draws the 64 scenes' augmentation, the scene and its layout are flipped and shifted alike, the three
          numbers go to the network with each pass's scenes.

Checks before any training (launch_d30.sh checks, one batch job; each exits 1 on a failure):
  selftest       CPU: the network settings are P1-p's snapshot's; AugPrecond starts from Precond's weights with aug_in at zero and
                 last; its output equals Precond's with no numbers, with zeros, and (aug_in made non-zero) with zeros; it survives a
                 pickle round trip as AugPrecond; the draws are the same twice and differ between rounds, about half the scenes are
                 augmented, shifts cover -3 to 3; apply_aug equals paper1_d14.apply_aug and moves a picture and its centre map alike;
                 on the CPU, AugEDM2Loss with augmentation off equals EDM2Loss and AugPrecond with every draw "left as it is" equals
                 Precond, value for value.
  first-update   EDM2's own loop on d0-n500's pack for 1 update and for 4 updates, one process each, deterministic: D5's command
                 (D30_MODE=d5), D30 with augmentation off (plain), D30's augmented network with every draw forced to "left as it is"
                 (aug-none), and D30 with augmentation (aug, reported only); plus D5's script itself with EDM2's default settings,
                 1 update (reported only). The learning rate is 0 at update 1 (EDM2's ramp starts at 0), so Adam's first moment in
                 the saved training-state is 0.1 times update 1's gradient. EDM2 starts out_gain at 0, so at update 1 only out_gain
                 and the uncertainty head have a non-zero gradient; by update 3 out_gain has moved, so the weights after 4 updates
                 cover every weight. Pass: plain against D5, update 1's gradient and the weights after 4 updates within 1e-5
                 relative, the EMA equal, the loss equal at EDM2's printed precision; aug-none against plain, the same on every
                 shared weight, aug_in's gradient exactly 0 at update 1 and aug_in all 0 after 4, no picture augmented.
  base resume    two augmented smoke bases of 4,096 images (16 updates) on d0-n500, deterministic: one straight, one stopped at
                 2,048 images (EDM2's slice) and resumed. Pass: every round's augmentation draws equal, final weights within 1e-3
                 relative (D5's RESUME_TOL).
  ft resume      two augmented 40-update fine-tunes on the straight smoke base: one straight, one stopped at 20 and resumed. Pass:
                 the draws equal (scenes, sigma, layouts left out, augmentation) and the final weights within 1e-3 relative.
  ft start       EXP-G-06's identity on a zero-update run from each smoke base (augmented, and a plain one): the saved update-0
                 snapshot as the sampler loads it equals the start as paper1_sample.load_net loads it with no layout, each scene's
                 own layout and a random layout (and, augmented, with the three numbers given as zeros), at five noise levels and the
                 three counts, maximum absolute difference 0; its held-out loss on the 300 at update 0 equals the start's and the
                 base's validation.json within 1e-3.

Subcommands (outputs under /datasets/mmolefe/poe_repair_min/paper1/<run>/; nothing is overwritten):
  selftest | base-pack | base-train | base-validate | first-update | base-compare | base-reuse-check | ft-train | ft-check-start |
  ft-compare
Usage: launch_d30.sh holds the real lines.
"""
import argparse
import json
import math
import os
import pickle
import re
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "investigation"))
import paper1_sample as ps  # noqa: E402
import paper1_interaction as pi  # noqa: E402
import paper1_joint_model as pjm  # noqa: E402
import paper1_d5 as pd5  # noqa: E402
import paper1_d14 as pd14  # noqa: E402
import paper1_d11_layout as pdl  # noqa: E402

CODE = "D30"
DEV = ps.DEV
ROOT = ps.PAPER1_ROOT
TRAIN_SCRIPT = HERE / "paper1_d30_edm2_train.py"
CELLS = {"n500": ("d0-n500", False), "n500-aug": ("d0-n500", True), "n1000": ("d0-n1000", False), "n1000-aug": ("d0-n1000", True)}
D5_JOINT_N500 = ROOT / "paper1-d5-joint-n500"            # reused base of cell n500
BATCH_GPU = 32                                           # D5's joint runs: 64 per pass ran out of memory on a 3060 (job 100609)
NET_KWARGS = dict(img_resolution=64, img_channels=3, label_dim=6, model_channels=128, dropout=0.0, use_fp16=True)  # edm2-img64-xs

# the fine-tune, EXP-G-06's (paper1_g06_joint_layout.py constants)
FT_UPDATES = 13000
FT_BATCH = 64
FT_MICRO = 2
FT_LR = 0.012
FT_BETAS = (0.9, 0.99)
FT_EMA_STD = 0.100
FT_SNAP_EVERY = 1000
FT_DRAW_SEED = 0

# checks, fixed before any check is run
FIRST_UPDATE_TOL_GRAD = 1e-5           # D14's, relative L2
RESUME_TOL = 1e-3                      # D5's, relative L2 of the final weights
TOL_VALIDATION = 1e-3                  # EXP-G-06's, update-0 held-out loss against the recorded one


def base_folder(cell):
    return D5_JOINT_N500 if cell == "n500" else ROOT / f"paper1-d30-base-{cell}"


def protocol_and_counts():
    proto = pd5.check_protocol()
    pd14.check_subset_counts(proto)            # PER_COUNT for d0-n1000, checked against subsets.json
    return proto


def rel(a, b):
    return float((a - b).norm() / b.norm()) if float(b.norm()) > 0 else float((a - b).norm())


def write_json(path, rec):
    Path(path).write_text(json.dumps(rec, indent=1) + "\n")


# ---------------------------------------------------------------------------------------------------------------------------------------
# selftest (CPU)


def cmd_selftest(args):
    folder = ps.run_dir(args)
    ps.use_edm2(args.edm2)
    import paper1_d30_edm2 as d30
    from training import networks_edm2
    from training.training_loop import EDM2Loss
    torch.set_grad_enabled(True)
    out = {}
    # 1. the network settings are P1-p's
    snap = pjm.snapshots(pd5.JOINT_RIVAL)[-1][1]
    with open(snap, "rb") as f:
        rival = pickle.load(f)["ema"]
    want = dict(rival.init_kwargs)
    out["settings_equal_p1p"] = {"p1p": {k: want.get(k) for k in NET_KWARGS}, "d30": NET_KWARGS,
                                 "pass": all(want.get(k) == v for k, v in NET_KWARGS.items())
                                 and set(want) - set(NET_KWARGS) <= {"dropout"}}
    # 2. starts and outputs
    torch.manual_seed(20261124)
    plain = networks_edm2.Precond(**NET_KWARGS).eval()
    torch.manual_seed(20261124)
    aug = d30.AugPrecond(**NET_KWARGS).eval()
    names_p = [n for n, _ in plain.named_parameters()]
    names_a = [n for n, _ in aug.named_parameters()]
    sp, sa = plain.state_dict(), aug.state_dict()
    out["start"] = {"weights_equal_shared": all(torch.equal(sp[k], sa[k]) for k in sp),
                    "aug_in_zero": bool((aug.aug_in.weight == 0).all()), "aug_in_last": names_a[-1] == "aug_in.weight",
                    "plain_prefix": names_a[:-1] == names_p, "aug_in_weights": aug.aug_in.weight.numel()}
    out["start"]["pass"] = all(v for k, v in out["start"].items() if k != "aug_in_weights")
    g = torch.Generator().manual_seed(1)
    x = torch.randn(4, 3, 64, 64, generator=g)
    sigma = torch.tensor([0.05, 0.5, 2.9, 40.0])
    lab = pjm.labels6(torch.tensor([1, 2, 3, 1]), torch.tensor([1, 2, 3, 1]))
    zeros = torch.zeros(4, 3)
    with torch.no_grad():
        for net_ in (plain, aug):                # EDM2 starts out_gain at 0, where the output ignores the input; 1 for this test
            net_.unet.out_gain.fill_(1.0)
        ref = plain(x, sigma, lab)
        a_none = aug(x, sigma, lab)
        a_zero = aug(x, sigma, lab, aug=zeros)
        torch.nn.init.normal_(aug.aug_in.weight, std=0.3)
        a_zero_trained = aug(x, sigma, lab, aug=zeros)
        a_some = aug(x, sigma, lab, aug=torch.tensor([[1.0, 1 / 3, -1.0], [0, 0, 0], [1.0, 0, 0], [0, 0, 0]]))
        blob = pickle.dumps(aug)
        back = pickle.loads(blob)
        b_some = back(x, sigma, lab, aug=torch.tensor([[1.0, 1 / 3, -1.0], [0, 0, 0], [1.0, 0, 0], [0, 0, 0]]))
        b_none = back(x, sigma, lab)
    out["outputs"] = {"no_numbers_max_abs": float((a_none - ref).abs().max()), "zeros_max_abs": float((a_zero - ref).abs().max()),
                      "zeros_after_aug_in_nonzero_max_abs": float((a_zero_trained - ref).abs().max()),
                      "numbers_change_augmented_rows": [float((a_some[i] - ref[i]).abs().max()) for i in range(4)],
                      "pickle_class": type(back).__name__, "pickle_same_output": float((b_some - a_some).abs().max()),
                      "pickle_no_numbers_max_abs": float((b_none - ref).abs().max())}
    o = out["outputs"]
    o["pass"] = (o["no_numbers_max_abs"] == 0 and o["zeros_max_abs"] == 0 and o["zeros_after_aug_in_nonzero_max_abs"] == 0
                 and o["numbers_change_augmented_rows"][0] > 0 and o["numbers_change_augmented_rows"][2] > 0
                 and o["numbers_change_augmented_rows"][1] == 0 and o["numbers_change_augmented_rows"][3] == 0
                 and o["pickle_class"] == "AugPrecond" and o["pickle_same_output"] == 0 and o["pickle_no_numbers_max_abs"] == 0)
    # 3. the draws
    a1, a2 = d30.draw_aug(d30.aug_generator(2048, 3), 256), d30.draw_aug(d30.aug_generator(2048, 3), 256)
    a3 = d30.draw_aug(d30.aug_generator(2048, 4), 256)
    many = [d30.draw_aug(d30.aug_generator(n, r), 32) for n in range(0, 256 * 200, 256) for r in range(8)]
    applied = torch.cat([m["applied"] for m in many])
    dxs = torch.cat([m["dx"][m["applied"]] for m in many])
    dys = torch.cat([m["dy"][m["applied"]] for m in many])
    out["draws"] = {"same_twice": all(torch.equal(a1[k], a2[k]) for k in a1), "rounds_differ": not torch.equal(a1["applied"], a3["applied"]),
                    "share_augmented": round(float(applied.float().mean()), 4), "pictures": int(len(applied)),
                    "dx_values": sorted(set(dxs.tolist())), "dy_values": sorted(set(dys.tolist())),
                    "zero_where_not_applied": bool((torch.cat([m["vec"][~m["applied"]] for m in many]) == 0).all())}
    d = out["draws"]
    d["pass"] = (d["same_twice"] and d["rounds_differ"] and abs(d["share_augmented"] - 0.5) < 0.02 and d["zero_where_not_applied"]
                 and d["dx_values"] == list(range(-3, 4)) and d["dy_values"] == list(range(-3, 4)))
    # 4. the flip and shift: D14's arithmetic; a picture and its centre map move alike
    pic = torch.full((8, 3, 64, 64), -1.0)
    cmap = torch.zeros(8, 2, 64, 64)
    for i in range(8):
        pic[i, :, 20 + i, 10 + 2 * i] = 1.0
        cmap[i, 0, 20 + i, 10 + 2 * i] = 1.0
    au = d30.draw_aug(d30.aug_generator(99, 0), 8)
    mine, d14s = d30.apply_aug(pic, au), pd14.apply_aug(pic, au)
    moved = []
    for i in range(8):
        pp = (mine[i, 0] == 1).nonzero().tolist()
        mm = (d30.apply_aug(cmap, au)[i, 0] == 1).nonzero().tolist()
        y, x_ = 20 + i, 10 + 2 * i
        if bool(au["applied"][i]):
            want_pos = [[y + int(au["dy"][i]), 63 - x_ + int(au["dx"][i])]]
        else:
            want_pos = [[y, x_]]
        moved.append(pp == mm == want_pos)
    out["flip_shift"] = {"equals_d14": bool(torch.equal(mine, d14s)), "picture_and_map_alike_where_expected": moved,
                         "applied": au["applied"].tolist(), "dx": au["dx"].tolist(), "dy": au["dy"].tolist()}
    out["flip_shift"]["pass"] = out["flip_shift"]["equals_d14"] and all(moved)
    # 5. the losses on the CPU, value for value (a fresh network per case: EDM2 renormalises its weights in place on every
    # training-mode call, so a network used twice would start the second call from other weights)
    images = torch.randn(4, 3, 64, 64, generator=g).clamp(-1, 1)
    d30.STEP["args"] = (20261124, 0, 2048)         # round 0 of image count 2,048 augments some of the 4 pictures
    res = {}
    for name, cls, loss_fn in (("edm2", networks_edm2.Precond, EDM2Loss(P_mean=-0.8, P_std=1.6)),
                               ("plain", networks_edm2.Precond, d30.AugEDM2Loss(P_mean=-0.8, P_std=1.6, augment=False)),
                               ("aug_none", d30.AugPrecond, d30.AugEDM2Loss(P_mean=-0.8, P_std=1.6, augment=True, force_none=True)),
                               ("aug", d30.AugPrecond, d30.AugEDM2Loss(P_mean=-0.8, P_std=1.6, augment=True))):
        torch.manual_seed(20261124)
        net = cls(**NET_KWARGS).train()
        with torch.no_grad():
            net.unet.out_gain.fill_(1.0)               # so every weight gets a gradient
        d30._ROUND.update(nimg=None, round=0)
        torch.manual_seed(7)
        loss = loss_fn(net=net, images=images, labels=lab)
        loss.sum().mul(1 / 4).backward()
        grads = torch.cat([p.grad.flatten().double() for n, p in net.named_parameters() if n != "aug_in.weight"])
        res[name] = {"loss": loss.detach().clone(), "grad": grads,
                     "aug_in_grad": None if not hasattr(net, "aug_in") else net.aug_in.weight.grad.abs().max().item()}
    out["losses"] = {"plain_vs_edm2_max_abs": float((res["plain"]["loss"] - res["edm2"]["loss"]).abs().max()),
                     "plain_vs_edm2_grad_rel": rel(res["plain"]["grad"], res["edm2"]["grad"]),
                     "aug_none_vs_edm2_max_abs": float((res["aug_none"]["loss"] - res["edm2"]["loss"]).abs().max()),
                     "aug_none_vs_edm2_grad_rel": rel(res["aug_none"]["grad"], res["edm2"]["grad"]),
                     "aug_none_aug_in_grad_max_abs": res["aug_none"]["aug_in_grad"],
                     "aug_vs_edm2_max_abs_reported": float((res["aug"]["loss"] - res["edm2"]["loss"]).abs().max()),
                     "aug_aug_in_grad_max_abs_reported": res["aug"]["aug_in_grad"]}
    lo = out["losses"]
    lo["pass"] = (lo["plain_vs_edm2_max_abs"] == 0 and lo["plain_vs_edm2_grad_rel"] == 0 and lo["aug_none_vs_edm2_max_abs"] == 0
                  and lo["aug_none_vs_edm2_grad_rel"] == 0 and lo["aug_none_aug_in_grad_max_abs"] == 0)
    out["all_pass"] = all(v["pass"] for v in out.values() if isinstance(v, dict))
    write_json(folder / "selftest.json", out)
    print(json.dumps(out, indent=1), flush=True)
    if not out["all_pass"]:
        raise SystemExit(1)


# ---------------------------------------------------------------------------------------------------------------------------------------
# the base


def cmd_base_pack(args):
    """paper1_d5.cmd_joint_pack's pack (the subset's scenes as an EDM2 zip with the six-number labels), recorded as D30's."""
    folder = ps.run_dir(args)
    zpath = folder / "joint-train.zip"
    if zpath.exists():
        rec = json.loads((folder / "pack.json").read_text())
        if rec["subset"] != args.subset or rec["zip_sha256"] != pd5.sha256_file(zpath):
            raise SystemExit(f"{zpath} exists and is not {args.subset}'s recorded pack")
        print(json.dumps({"pack": str(zpath), "note": "exists; kept"}), flush=True)
        return
    proto = protocol_and_counts()
    names = pd5.subset_names(args.subset, proto)
    labels = []
    tmp = folder / "joint-train.zip.tmp"
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_STORED) as z:
        for n in names:
            z.write(pd5.PACK / n, n)
            k = int(n.split("/")[0].split("-")[1])
            labels.append([n, pjm.labels6(torch.tensor([k]), torch.tensor([k]))[0].tolist()])
        z.writestr("dataset.json", json.dumps({"labels": labels}))
    os.replace(tmp, zpath)
    record = {"design": CODE, "subset": args.subset, "positives": str(pd5.PACK), "train_scenes": len(names),
              "train_per_count": pd5.PER_COUNT[args.subset], "train_names": names, "zip": str(zpath), "zip_sha256": pd5.sha256_file(zpath),
              "validation_file": str(pd5.VALIDATION), "validation_names": pd5.validation_names(),
              "label": "six numbers: one-hot of red's count, then one-hot of blue's count (both k for a joint pack scene)",
              "packed_by": "paper1_d5.cmd_joint_pack's arithmetic"}
    write_json(folder / "pack.json", record)
    print(json.dumps({k: v for k, v in record.items() if k not in ("train_names", "validation_names")}), flush=True)


def base_command(folder, data, args, mode):
    images = args.images
    at = [int(v) for v in args.snapshot_at.split(",")] if args.snapshot_at else pd5.joint_snapshot_list(images)
    status = args.status or pd5.SNAPSHOT_IMAGES
    for n, name in ((images, "images"), (status, "status"), (args.checkpoint_images, "checkpoint")):
        if n % pd5.JOINT_BATCH:
            raise SystemExit(f"--{name} must be a multiple of {pd5.JOINT_BATCH}")
    if args.checkpoint_images % 1024:
        raise SystemExit("--checkpoint-images must be a multiple of 1,024 (EDM2)")
    edm2_dir = folder / "edm2"
    edm2_dir.mkdir(exist_ok=True)
    script = pjm.RAMP_SCRIPT if mode == "d5-script" else TRAIN_SCRIPT
    cmd = [sys.executable, str(script), f"--outdir={edm2_dir}", f"--data={data}", "--cond=True", f"--preset={pjm.PRESET}",
           f"--duration={images}", f"--batch={pd5.JOINT_BATCH}", f"--batch-gpu={args.batch_gpu}", f"--status={status}",
           f"--snapshot={pd5.SNAPSHOT_IMAGES * 16}", f"--checkpoint={args.checkpoint_images}", f"--seed={pjm.SEED}"]
    env = dict(os.environ, M7_NIMG=str(pd5.JOINT_RAMP_IMAGES), M10_SNAPSHOT_AT=",".join(str(v) for v in at))
    if mode != "d5-script":
        env.update(D30_MODE=mode, D30_LOG=str(edm2_dir / "d30-rounds.jsonl"))
    if getattr(args, "part_hours", None):
        env["M10_STOP_AFTER_SECONDS"] = str(args.part_hours * 3600)
    if getattr(args, "deterministic", False):
        env["D30_DETERMINISTIC"] = "1"
        env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    if getattr(args, "slice_nimg", None):
        env["D30_SLICE_NIMG"] = str(args.slice_nimg)
    return cmd, env, at, edm2_dir


def cmd_base_train(args):
    folder = ps.run_dir(args)
    if (folder / "train.json").exists():
        print(json.dumps({"finished": str(folder / "train.json"), "note": "already trained; nothing run"}), flush=True)
        return
    data = folder / "joint-train.zip"
    if not data.is_file():
        raise SystemExit(f"no dataset zip at {data}; run base-pack first")
    mode = args.mode or ("aug" if args.augment else "plain")
    if mode not in ("plain", "aug"):
        raise SystemExit("base-train trains plain or aug")
    rec_path = folder / "d30-base.json"
    planned = {"design": CODE, "stage": "base", "mode": mode, "augment": mode == "aug", "images": args.images, "batch_gpu": args.batch_gpu,
               "deterministic": bool(args.deterministic)}
    if rec_path.exists():
        if {k: v for k, v in json.loads(rec_path.read_text()).items() if k in planned} != planned:
            raise SystemExit(f"{rec_path} records another base setting")
    else:
        write_json(rec_path, planned)
    cmd, env, at, edm2_dir = base_command(folder, data, args, mode)
    if pd5.joint_done(folder, args.images):
        return base_record(args, folder, mode, at)
    resume_from = sorted(edm2_dir.glob("training-state-*.pt"))
    part = {"part_started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "resume_from": str(resume_from[-1]) if resume_from else None,
            "command": cmd, "D30_MODE": mode, "M7_NIMG": pd5.JOINT_RAMP_IMAGES, "snapshots_at": at, "part_hours": args.part_hours,
            "slice_nimg": args.slice_nimg, "deterministic": bool(args.deterministic), "device": ps.device_name()}
    print(json.dumps(part), flush=True)
    begin = time.time()
    with open(edm2_dir / "train.log", "a") as log:
        rc = subprocess.run(cmd, cwd=str(args.edm2), env=env, stdout=log, stderr=subprocess.STDOUT).returncode
    part.update({"returncode": rc, "seconds": round(time.time() - begin, 1)})
    with open(folder / "parts.jsonl", "a") as f:
        f.write(json.dumps(part) + "\n")
    if rc != 0:
        raise SystemExit(f"EDM2 training exited {rc}; see {edm2_dir / 'train.log'}")
    if not pd5.joint_done(folder, args.images):
        print(json.dumps({"part_over": True, "last_snapshot_kimg": (pjm.snapshots(folder) or [(0, None)])[-1][0], "images": args.images,
                          "note": "the next part continues from the latest training-state file"}), flush=True)
        return
    base_record(args, folder, mode, at)


def round_log(edm2_dir):
    p = Path(edm2_dir) / "d30-rounds.jsonl"
    return [json.loads(ln) for ln in p.read_text().splitlines() if ln] if p.exists() else []


def status_timing(edm2_dir):
    """sec/kimg from EDM2's status lines (the first tick of each part excluded: it carries the start-up)."""
    vals = []
    for ln in (Path(edm2_dir) / "train.log").read_text().splitlines():
        m = re.match(r"Status: kimg\s+([\d.]+)\s.*sec/kimg\s+([\d.]+)", ln)
        if m and float(m.group(2)) > 0:
            vals.append(float(m.group(2)))
    return vals


def base_record(args, folder, mode, at):
    snaps = pjm.snapshots(folder)
    parts = [json.loads(ln) for ln in (folder / "parts.jsonl").read_text().splitlines() if ln]
    pack = json.loads((folder / "pack.json").read_text())
    rounds = round_log(folder / "edm2")
    last = {}
    for r in rounds:                                   # a round repeated after a resume counts once (the later one)
        last[(r["nimg"], r["round"])] = r
    applied = sum(r.get("applied", 0) for r in last.values())
    pictures = sum(r["pictures"] for r in last.values())
    timing = status_timing(folder / "edm2")
    record = {"design": CODE, "stage": "base", "run": args.run, "subset": pack["subset"], "train_scenes": pack["train_scenes"],
              "augment": mode == "aug", "mode": mode, "images": args.images, "updates": args.images // pd5.JOINT_BATCH,
              "seconds": round(sum(p["seconds"] for p in parts), 1), "parts": len(parts), "snapshots": [str(p) for _, p in snaps],
              "recipe": {"preset": pjm.PRESET, "batch": pd5.JOINT_BATCH, "batch_gpu": args.batch_gpu, "seed": pjm.SEED,
                         "duration": args.images, "learning_rate_ramp_M7_NIMG": pd5.JOINT_RAMP_IMAGES, "snapshot_every": pd5.SNAPSHOT_IMAGES,
                         "snapshots_at": at, "checkpoint_images": args.checkpoint_images, "ema": pjm.EMA_SUFFIX,
                         "recipe_from": "paper1_d5.py joint-train (commit 891cc8db)",
                         "network": "paper1_d30_edm2.AugPrecond" if mode == "aug" else "training.networks_edm2.Precond",
                         "loss": f"paper1_d30_edm2.AugEDM2Loss (augment {'on' if mode == 'aug' else 'off'})"},
              "augmentation": ({"p": 0.5, "shift": [-3, 3], "pictures_drawn": pictures, "augmented": applied,
                                "augmented_share": round(applied / max(1, pictures), 4),
                                "rule": "paper1_d30_edm2.AugEDM2Loss (D14's flip and shift, the three numbers to aug_in)"}
                               if mode == "aug" else None),
              "seconds_per_kimg_status_ticks": {"median": float(np.median(timing)) if timing else None, "ticks": len(timing)},
              "seconds_per_update_median": round(float(np.median(timing)) * pd5.JOINT_BATCH / 1000, 4) if timing else None,
              "deterministic": bool(args.deterministic), "device": ps.device_name()}
    write_json(folder / "train.json", record)
    print(json.dumps({k: v for k, v in record.items() if k != "snapshots"}), flush=True)


def load_state_file(path):
    ps.use_edm2(ps.EDM2_DIR)  # the training state pickles EDM2 objects, so dnnlib must be importable
    return torch.load(path, map_location="cpu", weights_only=False)


def cmd_first_update(args):
    """EDM2's own loop for 1 update and for 4 updates in each mode (see the docstring), then the comparisons."""
    folder = ps.run_dir(args)
    target = folder / "first-update.json"
    if target.exists():
        raise SystemExit(f"{target} exists")
    data = Path(args.root) / args.pack / "joint-train.zip"
    runs = [(m, n) for m in ("d5", "plain", "aug-none", "aug") for n in (1, 4)] + [("d5-script", 1)]
    states, losses, rounds = {}, {}, {}
    for mode, updates in runs:
        sub = folder / f"{mode}-u{updates}"
        sub.mkdir(exist_ok=True)
        images = updates * pd5.JOINT_BATCH
        ns = argparse.Namespace(images=images, snapshot_at=str(10 ** 9), status=pd5.JOINT_BATCH, checkpoint_images=1024,
                                batch_gpu=args.batch_gpu, part_hours=None, deterministic=mode != "d5-script", slice_nimg=None)
        cmd, env, _, edm2_dir = base_command(sub, data, ns, mode)
        state_file = edm2_dir / f"training-state-{images // 1000:07d}.pt"
        if not state_file.exists():
            with open(edm2_dir / "train.log", "a") as log:
                rc = subprocess.run(cmd, cwd=str(args.edm2), env=env, stdout=log, stderr=subprocess.STDOUT).returncode
            if rc != 0:
                raise SystemExit(f"{mode}, {updates} updates: EDM2 exited {rc}; see {edm2_dir / 'train.log'}")
        key = (mode, updates)
        states[key] = load_state_file(state_file)
        stats = [json.loads(ln) for ln in (edm2_dir / "stats.jsonl").read_text().splitlines() if ln]
        losses[key] = [s["Loss/loss"] for s in stats if isinstance(s.get("Loss/loss"), float) and math.isfinite(s["Loss/loss"])]
        rounds[key] = round_log(edm2_dir)
        print(json.dumps({"mode": mode, "updates": updates, "cur_nimg": states[key]["state"]["cur_nimg"], "stats_loss": losses[key],
                          "rounds": len(rounds[key])}), flush=True)

    def grads(key):                                   # 10 x Adam's first moment after update 1 = update 1's gradient
        st = states[key]["optimizer"]["state"]
        return [st[i]["exp_avg"].double() * 10 for i in sorted(st)]

    def flat(ts):
        return torch.cat([t.flatten().double() for t in ts])

    def weights(key, names=None):
        net = states[key]["net"]
        return flat([net[k] for k in (names or list(net))])

    g = {m: grads((m, 1)) for m in ("d5", "plain", "aug-none", "aug", "d5-script")}
    n_plain = len(g["plain"])
    shared = list(states[("plain", 4)]["net"])
    nonzero = sum(int(t.abs().max() > 0) for t in g["d5"])
    out = {"pack": str(data), "batch_gpu": args.batch_gpu, "cur_nimg_after": {f"{m}-u{n}": states[(m, n)]["state"]["cur_nimg"] for m, n in runs},
           "rule": "update 1: gradient = 10 x Adam's first moment (learning rate 0 at update 1, EDM2's ramp); after 4 updates: every "
                   f"weight. Pass: plain against d5 and aug-none against plain on every shared weight within {FIRST_UPDATE_TOL_GRAD} "
                   "relative (gradient at update 1, weights after 4), loss equal at EDM2's printed precision, aug_in's gradient exactly "
                   "0 and aug_in all 0 after 4 updates, no picture augmented in aug-none",
           "update_1_note": f"EDM2 starts out_gain at 0, so at update 1 only {nonzero} of {len(g['d5'])} parameter tensors have a non-zero "
                            "gradient (out_gain and the uncertainty head); the 4-update weights cover every weight",
           "plain_vs_d5": {"update_1_gradient_relative_difference": rel(flat(g["plain"]), flat(g["d5"])),
                           "parameters": [len(g["plain"]), len(g["d5"])],
                           "update_4_weight_relative_difference": rel(weights(("plain", 4)), weights(("d5", 4))),
                           "update_4_ema_equal": all(torch.equal(a, b) for e1, e2 in zip(states[("plain", 4)]["ema"]["emas"],
                                                                                         states[("d5", 4)]["ema"]["emas"])
                                                     for a, b in zip(e1.values(), e2.values())),
                           "stats_loss_u1": [losses[("plain", 1)], losses[("d5", 1)]],
                           "stats_loss_u4": [losses[("plain", 4)], losses[("d5", 4)]]},
           "aug_none_vs_plain": {"update_1_gradient_relative_difference_shared": rel(flat(g["aug-none"][:n_plain]), flat(g["plain"])),
                                 "update_1_aug_in_gradient_max_abs": float(g["aug-none"][-1].abs().max()),
                                 "aug_in_is_last_and_extra": len(g["aug-none"]) == n_plain + 1 and tuple(g["aug-none"][-1].shape) == (128, 3),
                                 "update_4_weight_relative_difference_shared": rel(weights(("aug-none", 4), shared), weights(("plain", 4), shared)),
                                 "update_4_aug_in_max_abs": float(states[("aug-none", 4)]["net"]["aug_in.weight"].abs().max()),
                                 "stats_loss_u1": [losses[("aug-none", 1)], losses[("plain", 1)]],
                                 "stats_loss_u4": [losses[("aug-none", 4)], losses[("plain", 4)]],
                                 "round_loss_sums_equal_u4": [r["loss_sum"] for r in rounds[("aug-none", 4)]] == [r["loss_sum"] for r in rounds[("plain", 4)]],
                                 "augmented_pictures": sum(r.get("applied", 0) for k in (1, 4) for r in rounds[("aug-none", k)])},
           "aug_reported_only": {"update_4_weight_relative_difference_shared_vs_plain": rel(weights(("aug", 4), shared), weights(("plain", 4), shared)),
                                 "update_4_aug_in_norm": float(states[("aug", 4)]["net"]["aug_in.weight"].norm()),
                                 "augmented_pictures_u4": sum(r.get("applied", 0) for r in rounds[("aug", 4)]),
                                 "pictures_u4": sum(r["pictures"] for r in rounds[("aug", 4)]), "stats_loss_u4": losses[("aug", 4)]},
           "d5_script_default_settings_reported_only": {"update_1_gradient_relative_difference_vs_d5_deterministic": rel(flat(g["d5-script"]), flat(g["d5"])),
                                                        "stats_loss_u1": losses[("d5-script", 1)]},
           "device": ps.device_name()}
    a, b = out["plain_vs_d5"], out["aug_none_vs_plain"]
    out["passed"] = bool(
        all(v == n * pd5.JOINT_BATCH for (m, n), v in zip(runs, out["cur_nimg_after"].values()))
        and a["update_1_gradient_relative_difference"] <= FIRST_UPDATE_TOL_GRAD and a["parameters"][0] == a["parameters"][1]
        and a["update_4_weight_relative_difference"] <= FIRST_UPDATE_TOL_GRAD and a["update_4_ema_equal"]
        and a["stats_loss_u1"][0] == a["stats_loss_u1"][1] and a["stats_loss_u4"][0] == a["stats_loss_u4"][1]
        and b["update_1_gradient_relative_difference_shared"] <= FIRST_UPDATE_TOL_GRAD and b["update_1_aug_in_gradient_max_abs"] == 0.0
        and b["aug_in_is_last_and_extra"] and b["update_4_weight_relative_difference_shared"] <= FIRST_UPDATE_TOL_GRAD
        and b["update_4_aug_in_max_abs"] == 0.0 and b["stats_loss_u1"][0] == b["stats_loss_u1"][1]
        and b["stats_loss_u4"][0] == b["stats_loss_u4"][1] and b["round_loss_sums_equal_u4"] and b["augmented_pictures"] == 0)
    write_json(target, out)
    print(json.dumps(out, indent=1), flush=True)
    if not out["passed"]:
        raise SystemExit(1)


def cmd_base_compare(args):
    """A straight base run (a) against one stopped by EDM2's slice and resumed (b)."""
    folder = ps.run_dir(args)
    a, b = Path(args.root) / args.a, Path(args.root) / args.b
    ta, tb = (json.loads((x / "train.json").read_text()) for x in (a, b))
    last = f"training-state-{ta['images'] // 1000:07d}.pt"
    sa, sb = load_state_file(a / "edm2" / last), load_state_file(b / "edm2" / last)
    ra, rb = round_log(a / "edm2"), round_log(b / "edm2")
    key = lambda r: [r["nimg"], r["round"], r.get("applied"), r.get("dx_sum"), r.get("dy_sum")]
    fa = torch.cat([v.flatten().double() for v in sa["net"].values()])
    fb = torch.cat([v.flatten().double() for v in sb["net"].values()])
    ema_a = torch.cat([v.flatten().double() for e in sa["ema"]["emas"] for v in e.values()])
    ema_b = torch.cat([v.flatten().double() for e in sb["ema"]["emas"] for v in e.values()])
    out = {"a": str(a), "b": str(b), "parts": [ta["parts"], tb["parts"]], "images": [ta["images"], tb["images"]],
           "rounds": [len(ra), len(rb)], "draws_equal": [key(r) for r in ra] == [key(r) for r in rb],
           "loss_sums_max_abs": max(abs(x["loss_sum"] - y["loss_sum"]) for x, y in zip(ra, rb)) if len(ra) == len(rb) else None,
           "relative_weight_difference": rel(fb, fa), "relative_ema_difference": rel(ema_b, ema_a),
           "rule": f"pass: b ran in two parts, every round's augmentation draws equal, final weights within {RESUME_TOL} relative"}
    out["passed"] = bool(tb["parts"] == 2 and out["draws_equal"] and out["relative_weight_difference"] < RESUME_TOL
                         and out["relative_ema_difference"] < RESUME_TOL and ta["images"] == tb["images"])
    write_json(folder / "base-resume-check.json", out)
    print(json.dumps(out, indent=1), flush=True)
    if not out["passed"]:
        raise SystemExit(1)


def cmd_base_validate(args):
    """paper1_d5.py joint-validate unchanged (the kept 0.100 snapshot: lowest loss on the 300), skipped when validation.json exists."""
    folder = ps.run_dir(args)
    if (folder / "validation.json").exists():
        print(json.dumps({"exists": str(folder / "validation.json"), "note": "kept"}), flush=True)
        return
    pd5.cmd_joint_validate(args)


def cmd_base_reuse_check(args):
    """D5's paper1-d5-joint-n500 as cell n500's base: its record must be this file's plain recipe on d0-n500."""
    folder = ps.run_dir(args)
    src = D5_JOINT_N500
    t = json.loads((src / "train.json").read_text())
    pack = json.loads((src / "pack.json").read_text())
    parts = [json.loads(ln) for ln in (src / "parts.jsonl").read_text().splitlines() if ln]
    r = t["recipe"]
    want = {"preset": pjm.PRESET, "batch": pd5.JOINT_BATCH, "batch_gpu": BATCH_GPU, "seed": pjm.SEED, "duration": pd5.JOINT_IMAGES,
            "learning_rate_ramp_M7_NIMG": pd5.JOINT_RAMP_IMAGES, "snapshot_every": pd5.SNAPSHOT_IMAGES, "ema": pjm.EMA_SUFFIX}
    diff = {k: [r.get(k), v] for k, v in want.items() if r.get(k) != v}
    names = pd5.subset_names("d0-n500", protocol_and_counts())
    cmd_flags = {p["command"][1]: [c for c in p["command"][2:] if not c.startswith(("--outdir", "--data"))] for p in parts}
    want_flags = ["--cond=True", f"--preset={pjm.PRESET}", f"--duration={pd5.JOINT_IMAGES}", f"--batch={pd5.JOINT_BATCH}",
                  f"--batch-gpu={BATCH_GPU}", f"--status={pd5.SNAPSHOT_IMAGES}", f"--snapshot={pd5.SNAPSHOT_IMAGES * 16}",
                  f"--checkpoint={pd5.JOINT_CHECKPOINT_IMAGES}", f"--seed={pjm.SEED}"]
    val = src / "validation.json"
    out = {"reused": str(src), "recipe_differences": diff, "subset": pack["subset"], "train_names_equal": pack["train_names"] == names,
           "train_json_images": t["images"], "updates": t["updates"], "parts": t["parts"], "device": t["device"],
           "commands": cmd_flags, "command_flags_equal": all(v == want_flags for v in cmd_flags.values()),
           "scripts": sorted(Path(k).name for k in cmd_flags),
           "validation_json": val.exists(), "kept": json.loads(val.read_text())["kept"] if val.exists() else None,
           "note": "D30's plain base is D5's command with EDM2Loss replaced by AugEDM2Loss with augment off; first-update checks the "
                   "two give the same update"}
    out["passed"] = bool(not diff and pack["subset"] == "d0-n500" and out["train_names_equal"] and t["images"] == pd5.JOINT_IMAGES
                         and out["command_flags_equal"] and out["scripts"] == ["edm2_scaled_ramp.py"] and out["validation_json"])
    write_json(folder / "base-reuse-check.json", out)
    print(json.dumps(out, indent=1), flush=True)
    if not out["passed"]:
        raise SystemExit(1)


# ---------------------------------------------------------------------------------------------------------------------------------------
# the layout fine-tune (EXP-G-06's, on the subset)


def g06():
    import paper1_g06_joint_layout as pg
    return pg


def ft_data(subset):
    proto = protocol_and_counts()
    tr_x, tr_c, train_names, val, vnames = pd5.load_scenes(subset, proto)
    maps, saved = pi.centre_maps(train_names, pi.CENTRE_MAPS)
    val_maps, _ = pi.centre_maps(vnames, pi.CENTRE_MAPS)
    val_maps = val_maps.repeat(pi.VAL_DRAWS, 1, 1, 1)          # validation_set repeats the scenes VAL_DRAWS times in this order
    if len(val_maps) != len(val[0]):
        raise SystemExit(f"{len(val_maps)} validation layouts for {len(val[0])} validation rows")
    info = {"subset": subset, "train_scenes": len(train_names), "validation_scenes": len(vnames), "validation_file": str(pd5.VALIDATION),
            "centre_maps": str(pi.CENTRE_MAPS), "centre_maps_mismatched": len(saved["mask_check"]["mismatched"])}
    return tr_x, tr_c, train_names, maps, val, val_maps, info


def kept_start(base):
    v = json.loads((Path(base) / "validation.json").read_text())
    return Path(v["kept"]), v


@torch.no_grad()
def identity_rows(start, other, tr_x, tr_c, maps, augment, per_count=16):
    """EXP-G-06's identity_rows, with, for an augmented network, each layout case also run with the three numbers given as zeros."""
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
            lab = pjm.labels6(kk, kk)
            ref = start(xt, sig, lab).float()
            row = {"sigma": s, "count": k, "pictures": n}
            for name, lay in (("no_layout", None), ("own_layout", maps[sel]), ("random_layout", torch.rand(n, 2, 64, 64, generator=gen))):
                with pdl.conditioned(other, None if lay is None else lay.to(DEV)):
                    got = other(xt, sig, lab).float()
                    e = float((got - ref).abs().max())
                    row[f"max_abs_{name}"] = e
                    worst = max(worst, e)
                    if augment:
                        got = other(xt, sig, lab, aug=torch.zeros(n, 3, device=DEV)).float()
                        e = float((got - ref).abs().max())
                        row[f"max_abs_{name}_aug_zero"] = e
                        worst = max(worst, e)
            rows.append(row)
    return rows, worst


def cmd_ft_train(args):
    pg = g06()
    folder = ps.run_dir(args)
    ps.use_edm2(ps.EDM2_DIR)
    from training.phema import power_function_beta
    subset, augment = CELLS[args.cell]
    base = Path(args.root) / args.base_run if args.base_run else base_folder(args.cell)
    start, base_val = kept_start(base)
    base_train = json.loads((base / "train.json").read_text())
    if base_train["subset"] != subset or bool(base_train.get("augment", False)) != augment:
        raise SystemExit(f"{base}: subset {base_train['subset']}, augment {base_train.get('augment')}; cell {args.cell}")
    zero = args.updates == 0
    gate = Path(args.root) / args.run / "check-start" / "check-start.json"
    if not zero and not args.no_gate and not (gate.exists() and json.loads(gate.read_text()).get("all_pass")):
        raise SystemExit(f"{gate} is missing or does not pass: the fine-tune starts only after ft-check-start")
    import paper1_rollout_train as prt
    tr_x, tr_c, train_names, maps, val, val_maps, info = ft_data(subset)
    start_plain, _ = ps.load_net(start)
    if hasattr(start_plain, "aug_in") != augment:
        raise SystemExit(f"{start}: aug_in present {hasattr(start_plain, 'aug_in')}, cell augment {augment}")
    net, _ = pg.load_start(start)
    pg.attach_layout(net)
    net.requires_grad_(True)
    frozen = [n for n, p in net.named_parameters() if not p.requires_grad]
    if frozen:
        raise SystemExit(f"{len(frozen)} weights would not train, first {frozen[:3]}")
    trainable = sum(p.numel() for p in net.parameters() if p.requires_grad)
    ema, _ = pg.load_start(start)
    pg.attach_layout(ema)
    ema.requires_grad_(False)
    opt = torch.optim.Adam(net.parameters(), lr=FT_LR, betas=FT_BETAS)
    gen = torch.Generator().manual_seed(FT_DRAW_SEED)
    rgen = torch.Generator().manual_seed(FT_DRAW_SEED + prt.ROLLOUT_SEED_OFFSET)
    state = {"update": 0, "seconds": 0.0, "loss_curve": [], "val_curve": [], "draw_sums": [], "aug_draws": [],
             "trainable_weights": trainable, "wandb_id": None}
    resume = folder / "resume.pt"
    resumed = False
    if args.resume and resume.exists():
        saved = torch.load(resume, map_location="cpu", weights_only=False)
        if saved["updates"] != args.updates or saved["cell"] != args.cell:
            raise SystemExit(f"resume.pt is for cell {saved['cell']}, {saved['updates']} updates")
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
    if state["update"] >= args.updates and (folder / "train.json").exists():
        print(json.dumps({"finished": str(folder / "train.json")}), flush=True)
        return

    wb = None
    if args.wandb:
        try:
            import wandb
            labels = pi.wandb_labels(args)
            if state["wandb_id"]:
                labels.update(id=state["wandb_id"], resume="allow")
            wb = wandb.init(entity=pi.WANDB_ENTITY, project=pi.WANDB_PROJECT, job_type="paper1-d30",
                            config={"cell": args.cell, "subset": subset, "augment": augment, "start": str(start), "updates": args.updates,
                                    "lr": FT_LR, "batch": FT_BATCH, "micro": FT_MICRO, "ema_std": FT_EMA_STD}, **labels)
            state["wandb_id"] = wb.id
        except Exception as error:
            print(json.dumps({"wandb": f"not logging: {error}"}), flush=True)

    def snapshot(update):
        ema.eval()
        v_none = pg.validation_loss(ema, val)
        v_layout = pg.validation_loss(ema, val, val_maps)
        path = folder / f"ema-{update:06d}.pt"
        torch.save({"code": CODE, "cell": args.cell, "update": update, "start": str(start), "ema_std": FT_EMA_STD,
                    "augment_input_zero_at_sampling": augment, "ema": pg.stored_form(ema.state_dict())}, path)
        state["val_curve"].append({"update": update, "validation_loss_layout": round(v_layout, 6),
                                   "validation_loss_no_layout": round(v_none, 6), "snapshot": str(path)})
        print(json.dumps(state["val_curve"][-1]), flush=True)
        if wb is not None:
            wb.log({"validation_loss_layout": v_layout, "validation_loss_no_layout": v_none}, step=update)

    def save_resume():
        tmp = folder / "resume.pt.tmp"
        torch.save({"cell": args.cell, "updates": args.updates, "net": net.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                    "gen": gen.get_state(), "rgen": rgen.get_state(), "state": state}, tmp)
        os.replace(tmp, resume)

    if not resumed:
        net.eval()
        probe, _ = pg.sampling_net(pg.stored_form(ema.state_dict()), start)
        rows_ema, worst_ema = identity_rows(start_plain, probe, tr_x, tr_c, maps, augment)
        del probe
        _, worst_f32 = identity_rows(start_plain, net, tr_x, tr_c, maps, augment)
        state["identity_update_0"] = {"rule": "at update 0 the layout network as it is sampled (the EMA in EDM2's stored form, layout "
                                              "input at zero) equals the start as paper1_sample.load_net loads it, with no layout, each "
                                              "scene's own layout and a random layout (augmented: each also with the three numbers as "
                                              "zeros), five noise levels, three counts: maximum absolute difference 0",
                                      "max_abs_sampled_form": worst_ema, "rows_sampled_form": rows_ema,
                                      "max_abs_float32_training_copy_reported_only": worst_f32, "pass": worst_ema == 0.0}
        print(json.dumps({k: v for k, v in state["identity_update_0"].items() if k != "rows_sampled_form"}), flush=True)
        if not state["identity_update_0"]["pass"]:
            write_json(folder / "identity-failed.json", state["identity_update_0"])
            raise SystemExit("IDENTITY FAILED at update 0")
        snapshot(0)
        v0 = state["val_curve"][0]["validation_loss_no_layout"]
        rec = base_val["kept_validation_loss"]
        state["validation_at_update_0"] = {"no_layout": v0, "recorded_base_validation_json": rec,
                                           "relative_difference": abs(v0 - rec) / rec, "tolerance": TOL_VALIDATION,
                                           "pass": abs(v0 - rec) / rec < TOL_VALIDATION}
        print(json.dumps(state["validation_at_update_0"]), flush=True)
        save_resume()
    del start_plain
    torch.cuda.empty_cache()
    begin, seconds_before, stopped_early = time.time(), state["seconds"], False
    upd_log = open(folder / "updates.jsonl", "a")
    loss_sum, loss_n = 0.0, 0
    for update in range(state["update"] + 1, args.updates + 1):
        tick = time.time()
        idx, sigma, noise, _, _ = prt.draw_update(gen, rgen, len(tr_x), FT_BATCH, "control")
        x0, lay = tr_x[idx], maps[idx]
        vec = None
        if augment:
            aug = pd14.draw_aug(gen, FT_BATCH)
            x0, lay, vec = pd14.apply_aug(x0, aug), pd14.apply_aug(lay, aug), aug["vec"].to(DEV)
            state["aug_draws"].append(pd14.aug_record(aug))
        x0, count = x0.to(DEV), tr_c[idx].to(DEV)
        sigma, noise = sigma.to(DEV), noise.to(DEV)
        layout = lay.to(DEV) * pdl.keep_mask(noise).to(torch.float32)
        labels = pjm.labels6(count, count)
        net.train()
        opt.zero_grad(set_to_none=True)
        total = 0.0
        for chunk in torch.arange(FT_BATCH, device=DEV).chunk(FT_MICRO):
            s = sigma[chunk].view(-1, 1, 1, 1)
            extra = {} if vec is None else {"aug": vec[chunk]}
            with pdl.conditioned(net, layout[chunk]):
                d, logvar = net(x0[chunk] + noise[chunk] * s, s, labels[chunk], return_logvar=True, **extra)
            loss = (pi.loss_weight(s) / logvar.exp()) * (d.float() - x0[chunk]) ** 2 + logvar
            loss.sum().mul(1.0 / FT_BATCH).backward()
            total += float(loss.detach().sum()) / FT_BATCH
        for p in net.parameters():
            if p.grad is not None:
                torch.nan_to_num(p.grad, nan=0, posinf=0, neginf=0, out=p.grad)
        for grp in opt.param_groups:
            grp["lr"] = FT_LR
        opt.step()
        beta = float(power_function_beta(std=FT_EMA_STD, t_next=update * FT_BATCH, t_delta=FT_BATCH))
        with torch.no_grad():
            for p_net, p_ema in zip(net.parameters(), ema.parameters()):
                p_ema.lerp_(p_net.detach(), 1 - beta)
        state["update"] = update
        rec = {"update": update, "loss": round(total, 6), "draw": [int(idx.sum()), round(float(sigma.sum()), 4)],
               "layouts_left_out": int((pdl.keep_mask(noise) == 0).sum()), "seconds": round(time.time() - tick, 4)}
        if augment:
            rec["aug"] = state["aug_draws"][-1]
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
            if wb is not None:
                wb.log({"loss": state["loss_curve"][-1]["mean_loss"]}, step=update)
        if update % args.snap_every == 0 or update == args.updates:
            state["seconds"] = seconds_before + time.time() - begin
            snapshot(update)
            save_resume()
            if update < args.updates and args.part_hours and time.time() - begin > args.part_hours * 3600:
                stopped_early = True
                break
        if args.stop_at and update == args.stop_at:
            state["seconds"] = seconds_before + time.time() - begin
            save_resume()
            stopped_early = True
            break
    upd_log.close()
    state["seconds"] = seconds_before + time.time() - begin
    save_resume()
    if stopped_early:
        print(json.dumps({"part_ended_at": state["update"], "of": args.updates, "resume": "launch the next part with --resume"}), flush=True)
        if wb is not None:
            wb.finish()
        return
    ft_record(folder, state, args, info, start, base, augment)
    if wb is not None:
        t = json.loads((folder / "train.json").read_text())
        wb.summary.update({"kept_update": t["kept_update"], "kept_validation_loss_layout": t["kept_validation_loss_layout"]})
        wb.finish()


def ft_record(folder, state, args, info, start, base, augment):
    pg = g06()
    curve = state["val_curve"]
    best = min(curve, key=lambda c: (c["validation_loss_layout"], -c["update"]))
    secs = []
    p = folder / "updates.jsonl"
    if p.exists():
        secs = [json.loads(ln)["seconds"] for ln in p.read_text().splitlines() if ln]
    applied = [a[0] for a in state["aug_draws"]]
    record = {"code": CODE, "stage": "layout", "cell": args.cell, "subset": info["subset"], "augment": augment,
              "updates": state["update"], "seconds": round(state["seconds"], 1), "gpu_hours": round(state["seconds"] / 3600, 3),
              "seconds_per_update_median": round(float(np.median(secs)), 4) if secs else None, "device": ps.device_name(),
              "base": str(base), "start": str(start), "start_sha256": pg.sha(start),
              "recipe": {"from": "paper1_g06_joint_layout.py train (EXP-G-06), on the subset", "loss": "EDM2Loss with the network's "
                         "learned uncertainty, P_mean -0.8, P_std 1.6", "batch": FT_BATCH, "micro_batches": FT_MICRO, "lr": FT_LR,
                         "betas": list(FT_BETAS), "optimiser": "Adam, fresh", "ema_std": FT_EMA_STD,
                         "ema_count": "images from the fine-tune's start", "draws": "D11's (paper1_rollout_train.draw_update, seed 0)",
                         "layout_left_out": f"first noise value below {pdl.DROP_Z} (paper1_d11_layout.keep_mask)",
                         "layout_input": "Conv2d(2, 128, 3, padding=1) at zero, added to unet.enc['64x64_conv']'s output",
                         "augmentation": ("paper1_d14.draw_aug and apply_aug after the update's draws; scene and layout moved alike; "
                                          "(flipped, dx/3, dy/3) to aug_in" if augment else None)},
              "augmented_share": round(float(np.sum(applied)) / max(1, len(applied) * FT_BATCH), 4) if applied else None,
              "trainable_weights": state.get("trainable_weights"), "data": info,
              "identity_update_0": {k: v for k, v in state.get("identity_update_0", {}).items() if k != "rows_sampled_form"},
              "validation_at_update_0": state.get("validation_at_update_0"),
              "keep_rule": "the EMA snapshot with the lowest loss on the 300 validation scenes with each scene's own layout, update 0 "
                           "included, ties to the later (EXP-G-06's rule on the 300; D14's rule)",
              "kept": best["snapshot"], "kept_update": best["update"], "kept_validation_loss_layout": best["validation_loss_layout"],
              "kept_validation_loss_no_layout": best["validation_loss_no_layout"], "final_snapshot": curve[-1]["snapshot"],
              "sampling": "paper1_g06_joint_layout.load_tuned(<kept>) gives the network as it is sampled (aug_in present and never "
                          "given numbers, so it adds nothing)",
              "validation_curve": curve, "loss_curve": state["loss_curve"], "draw_sums_first_100": state["draw_sums"]}
    write_json(folder / "train.json", record)
    print(json.dumps({k: v for k, v in record.items() if k not in ("validation_curve", "loss_curve", "draw_sums_first_100")}), flush=True)


def cmd_ft_check_start(args):
    """EXP-G-06's check-start on the subset's start (see the docstring)."""
    pg = g06()
    folder = ps.run_dir(args)
    ps.use_edm2(ps.EDM2_DIR)
    subset, augment = CELLS[args.cell]
    base = Path(args.root) / args.base_run if args.base_run else base_folder(args.cell)
    start, base_val = kept_start(base)
    tr_x, tr_c, _, maps, val, val_maps, _ = ft_data(subset)
    zero = Path(args.root) / args.zero_run
    t = json.loads((zero / "train.json").read_text())
    start_plain, _ = ps.load_net(start)
    tuned0, _, ckpt = pg.load_tuned(zero / "ema-000000.pt")
    rows, worst = identity_rows(start_plain, tuned0, tr_x, tr_c, maps, augment)
    v_none = pg.validation_loss(tuned0, val)
    v_layout = pg.validation_loss(tuned0, val, val_maps)
    v_start = pg.validation_loss(start_plain, val)
    recorded = base_val["kept_validation_loss"]
    out = {"cell": args.cell, "base": str(base), "start": str(start),
           "identity": {"rule": "the saved update-0 snapshot as the sampler loads it (paper1_g06_joint_layout.load_tuned) against the start "
                                "as paper1_sample.load_net loads it, no layout, own layout and random layout (augmented: also with the "
                                "three numbers as zeros), five noise levels, three counts: maximum absolute difference 0",
                        "rows": rows, "max_abs": worst, "pass": worst == 0.0},
           "validation_update_0": {"layout_network_no_layout": v_none, "layout_network_own_layout": v_layout, "start_as_loaded": v_start,
                                   "recorded_base_validation_json": recorded, "relative_difference_to_recorded": abs(v_none - recorded) / recorded,
                                   "tolerance": TOL_VALIDATION,
                                   "pass": v_none == v_start and v_layout == v_none and abs(v_none - recorded) / recorded < TOL_VALIDATION},
           "zero_run": {"folder": str(zero), "updates": t["updates"], "identity_update_0_pass": t["identity_update_0"]["pass"],
                        "code": t["code"], "cell": t["cell"], "pass": t["updates"] == 0 and t["identity_update_0"]["pass"] and t["code"] == CODE
                        and t["cell"] == args.cell},
           "device": ps.device_name()}
    out["all_pass"] = out["identity"]["pass"] and out["validation_update_0"]["pass"] and out["zero_run"]["pass"]
    write_json(folder / "check-start.json", out)
    print(json.dumps({k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if kk != "rows"}) for k, v in out.items()}),
          flush=True)
    if not out["all_pass"]:
        raise SystemExit(1)


def cmd_ft_compare(args):
    """A straight fine-tune (a) against one stopped and resumed (b): the same draws and final weights within RESUME_TOL."""
    folder = ps.run_dir(args)
    a, b = Path(args.root) / args.a, Path(args.root) / args.b
    la = [json.loads(ln) for ln in (a / "updates.jsonl").read_text().splitlines() if ln]
    lb = [json.loads(ln) for ln in (b / "updates.jsonl").read_text().splitlines() if ln]
    key = lambda r: [r["update"], r["draw"], r["layouts_left_out"], r.get("aug")]
    ra, rb = (torch.load(x / "resume.pt", map_location="cpu", weights_only=False) for x in (a, b))
    fa = torch.cat([v.flatten().double() for v in ra["net"].values() if v.is_floating_point()])
    fb = torch.cat([v.flatten().double() for v in rb["net"].values() if v.is_floating_point()])
    ea = torch.cat([v.flatten().double() for v in ra["ema"].values() if v.is_floating_point()])
    eb = torch.cat([v.flatten().double() for v in rb["ema"].values() if v.is_floating_point()])
    out = {"a": str(a), "b": str(b), "updates": [ra["state"]["update"], rb["state"]["update"]],
           "draws_equal": [key(r) for r in la] == [key(r) for r in lb], "logged_updates": [len(la), len(lb)],
           "relative_weight_difference": rel(fb, fa), "relative_ema_difference": rel(eb, ea),
           "loss_max_abs": max(abs(x["loss"] - y["loss"]) for x, y in zip(la, lb)) if len(la) == len(lb) else None,
           "rule": f"pass: draws equal, weights within {RESUME_TOL} relative"}
    out["passed"] = bool(out["draws_equal"] and out["updates"][0] == out["updates"][1] and out["relative_weight_difference"] < RESUME_TOL
                         and out["relative_ema_difference"] < RESUME_TOL)
    write_json(folder / "ft-resume-check.json", out)
    print(json.dumps(out, indent=1), flush=True)
    if not out["passed"]:
        raise SystemExit(1)


# ---------------------------------------------------------------------------------------------------------------------------------------


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--run", required=True)
        p.add_argument("--root", default=str(ROOT))
        p.add_argument("--edm2", default=str(ps.EDM2_DIR))
        return p

    def wandb_flags(p):
        p.add_argument("--no-wandb", dest="wandb", action="store_false")
        p.add_argument("--wandb-title", default=None)
        p.add_argument("--wandb-notes", default=None)
        p.add_argument("--wandb-tags", default=None)
        p.add_argument("--wandb-group", default=None)

    common(sub.add_parser("selftest"))
    p = common(sub.add_parser("base-pack"))
    p.add_argument("--subset", choices=("d0-n500", "d0-n1000"), required=True)
    p = common(sub.add_parser("base-train"))
    p.add_argument("--augment", action="store_true")
    p.add_argument("--mode", choices=("plain", "aug"), default=None)
    p.add_argument("--images", type=int, default=pd5.JOINT_IMAGES)
    p.add_argument("--snapshot-at", default=None)
    p.add_argument("--status", type=int, default=None)
    p.add_argument("--checkpoint-images", type=int, default=pd5.JOINT_CHECKPOINT_IMAGES)
    p.add_argument("--batch-gpu", type=int, default=BATCH_GPU)
    p.add_argument("--part-hours", type=float, default=None)
    p.add_argument("--slice-nimg", type=int, default=None)
    p.add_argument("--deterministic", action="store_true")
    p = common(sub.add_parser("first-update"))
    p.add_argument("--pack", required=True, help="a folder under --root holding joint-train.zip")
    p.add_argument("--batch-gpu", type=int, default=BATCH_GPU)
    p = common(sub.add_parser("base-compare"))
    p.add_argument("--a", required=True)
    p.add_argument("--b", required=True)
    p = common(sub.add_parser("base-validate"))
    wandb_flags(p)
    p.add_argument("--allow-unfinished", action="store_true")
    common(sub.add_parser("base-reuse-check"))
    p = common(sub.add_parser("ft-train"))
    wandb_flags(p)
    p.add_argument("--cell", choices=CELLS, required=True)
    p.add_argument("--base-run", default=None, help="the base folder under --root (default: the cell's)")
    p.add_argument("--updates", type=int, default=FT_UPDATES)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--part-hours", type=float, default=None)
    p.add_argument("--stop-at", type=int, default=None)
    p.add_argument("--snap-every", type=int, default=FT_SNAP_EVERY)
    p.add_argument("--no-gate", action="store_true", help="checks only: train without a check-start.json")
    p = common(sub.add_parser("ft-check-start"))
    p.add_argument("--cell", choices=CELLS, required=True)
    p.add_argument("--base-run", default=None)
    p.add_argument("--zero-run", required=True)
    p = common(sub.add_parser("ft-compare"))
    p.add_argument("--a", required=True)
    p.add_argument("--b", required=True)
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    {"selftest": cmd_selftest, "base-pack": cmd_base_pack, "base-train": cmd_base_train, "first-update": cmd_first_update,
     "base-compare": cmd_base_compare, "base-validate": cmd_base_validate, "base-reuse-check": cmd_base_reuse_check, "ft-train": cmd_ft_train,
     "ft-check-start": cmd_ft_check_start, "ft-compare": cmd_ft_compare}[args.cmd](args)


if __name__ == "__main__":
    main()
