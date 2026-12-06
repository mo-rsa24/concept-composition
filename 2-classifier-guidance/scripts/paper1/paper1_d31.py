#!/usr/bin/env python3
"""Paper 1, design D31: the pair no joint scene shows, 3 red with 3 blue held out (artifacts/notes/paper-1-investigation/
review-experiment-designs.md, section "D31: the pair no joint scene shows (3 red with 3 blue held out)", design commit 95e9124e; the
owner's yes in commit 97dfef1e). The bar, the identity and the prediction are the design's; this file holds no threshold of the blind
round and writes no verdict. It trains; it does not sample. paper1_d31_tries.py samples, builds the blind sheet and reads it. It imports
paper1_interaction.py, paper1_d5.py, paper1_d11_layout.py, paper1_d14.py, paper1_d30.py, paper1_g06_joint_layout.py,
paper1_joint_model.py and paper1_rollout_train.py and changes none of them on disk (every replacement below is for this process only).

The pack (one, used by all three trainings). Every touching joint scene of the eight count pairs other than (3, 3), no new render:
P1-s's two-count pack (paper1-methodA-joint4-w192-u48k-twocount/pack, paper1_mixed_pack.py pack, commit d3222ae8) with its count-3/
folder left out. That is the equal pack's touching (1, 1) and (2, 2) scenes (count-1/ and count-2/, copied by P1-s unchanged from
paper1-pack-joint4-touching/s1) and the six unequal touching render sets (count-<r>-<b>/). pack copies those files byte for byte into
paper1-d31-pack/ under the same relative paths, so the folder holds nothing else. The identity (printed and committed before any
training, paper1-d31-pack-identity.json beside this file, and the constants below): the scenes per pair, zero at (3, 3), and one
SHA-256 over the sorted relative paths (one per line, each followed by a newline). Every training checks the folder against both
(PACK_PATHS_SHA256 over the paths, PACK_FILES_SHA256 over "<path> <SHA-256 of the file>" lines) before it reads a scene, and records
them in its own record; a difference stops it.

The split (the correction's recipe, used by all three networks that have a checkpoint rule). paper1_interaction.split_scenes on the
pack: identical pictures grouped, groups in file-number order, every tenth group held out. The held-out tenth is each network's
validation set (paper1_interaction.validation_set: seed 12345, 4 fixed draws per scene); the other nine tenths are the training scenes
of the correction and of the joint model, so the two see the same scenes the same number of times per draw. The protocol's 300
validation scenes (paper1-g04-subsets/validation-300.txt), the joint model's validation set in D5 and D30, cannot be used: 161 of them
are (3, 3) scenes, and a kept-snapshot rule read on them would select with the held-out pair. The counter keeps P1-ai's own split rule
(render index mod 10: 0 test, 1 validation, the rest train), within the pack, as D14's counters kept it within their subsets.

(a) The correction, two stages (D13's recipe: the method's correction, paper1-methodA-joint4-w192-u48k-centre, then D11's layout
fine-tune; with P1-s's two-count input).
  stage 1, corr-train   paper1_interaction.py train's recipe as P1-ak ran it with both inputs on (paper1_twocount_centre.py train
                        --two-count --centre-weight 10, paper1-p1ak-twocount-centre): Method A's correction at width 192 told red's and
                        blue's counts as two one-hots joined (6 values), red's expert told red's count and blue's expert blue's, the
                        centre head at weight 10 on P1-ak's two-count centre maps (paper1-p1ak-centre-maps/centre-maps.pt, which hold
                        every scene of P1-s's pack), batch 64, Adam 2e-4 with betas (0.9, 0.99), seed 0, the frozen experts, 48,000
                        updates, patience 8,000 (the method's centre run's, which stopped at 29,750 with its best at 21,750),
                        validation every 250 updates and at update 0, interaction.pt keeps the lowest validation loss. The start and
                        the draws are cmd_train's line for line (paper1_d5.build_correction's order with two_count on: the seed,
                        delta, then the head; per update the scene indices, sigma and noise from one CPU generator). Changes, each
                        for the hardware: each update runs as 2 equal chunks with the gradients added (a 12 GB RTX 3060; D14's split,
                        checked here again on the CPU against the unsplit update); resume.pt every 500 updates and one-day parts;
                        no in-training picture monitor (it changes no weight).
  stage 2, corr-ft-train  paper1_d11_layout.py train's fine-tune (P1-cb's control through paper1_rollout_train.py with D11's layout
                        input, the 3-in-10 layout drop by the update's own noise, the same loss, centre term, draws and checkpoints,
                        plan.json's 13,000 updates and 2 micro-batches), from stage 1's kept interaction.pt and its last centre head,
                        as D14 runs it. Replaced for this process only, as D14 replaces them: load_data (the pack's nine tenths and
                        their centre maps; the held-out tenth for validation), load_start (stage 1 as TwoCountLayoutNet, layout input
                        at zero), chunk_loss (D11's: the chunk's layout held on the network, left out for 3 in 10). The two-count
                        counts reach paper1_rollout_train's loss and validation unchanged (paper1_interaction.training_loss and
                        count_labels take (n, 2) counts). interaction-final.pt (the weights at the last update) is what is sampled,
                        as D11's and D13's were.
  TwoCountLayoutNet is paper1_d11_layout.LayoutNet's layout input (a zero-start 3 x 3 convolution from the two centre maps, added to
  the first convolution's output, held on net.layout) on paper1_interaction.InteractionNet with two_count on.

(b) The joint model, two stages (D30's way of building a rival: paper1_d30.py, commit f05dd1b6, with the training-state loader that
puts EDM2 on the path).
  The two-count input. The joint model's label is paper1_joint_model.labels6(red, blue): red's count as a one-hot of 3, then blue's,
  six numbers. That is the correction's two-count input (two one-hots joined, red's first), so the joint model already has it and
  nothing is added; selftest checks the two encodings are equal value for value for all nine pairs, and every D31 joint call gives
  labels6(red, blue) with each scene's own two counts (D5, D30 and EXP-G-06 gave labels6(k, k), their scenes being equal).
  base, joint-pack + base-train + joint-validate   D5's joint recipe as D30 trains it (paper1_d30.py base-train, mode plain, unchanged:
                        EDM2's train_edm2.py, preset edm2-img64-xs, batch 256 accumulated from 8 passes of 32 on a 12 GB card, seed
                        20261124, P1-p's learning-rate ramp, 1,984,000 images, a 0.100 EMA snapshot every 64,000 images, one-day
                        parts), on the pack's nine tenths packed as an EDM2 zip with each scene's labels6(red, blue). The kept
                        snapshot: the 0.100 snapshot with the lowest loss on the pack's held-out tenth (paper1_joint_model's
                        joint_validation_loss arithmetic with each scene's two counts), D5's rule on this pack's validation set.
  layout, jft-train      EXP-G-06's layout fine-tune as D30's ft-train runs it (paper1_d30.py, without augmentation): D11's layout
                        input on the EDM2 network, every weight trained, EDM2's loss with the learned uncertainty, D11's draws
                        (paper1_rollout_train.draw_update, seeds 0 and 5,000, 'control'), the 3-in-10 layout drop, Adam (0.9, 0.99)
                        fresh at a constant 0.012, 13,000 updates of 64 as two passes of 32, the 0.100 power-function EMA from the
                        fine-tune's start, an EMA snapshot every 1,000 updates and at update 0 in EDM2's stored form, resume.pt every
                        1,000 updates. Replaced for the pack: the scenes and their centre maps (P1-ak's file), the held-out tenth as
                        validation, the label labels6(red, blue), the start (the base's kept snapshot). The kept snapshot: lowest
                        held-out loss with each scene's own layout, update 0 included, ties to the later (EXP-G-06's rule).

(c) The counter, counter-data + counter-train + counter-check   P1-ai's recipe as D14 retrains it per subset (paper1_d14.py
  counter-train, unchanged): P1-ai's own training arrays (paper1-p1ai-counter/data.pt) for the pack's scenes only (every pack picture is
  checked against its data.pt picture byte for byte), P1-ai's split rule within them, paper1_best_sampler.cmd_counter_train unchanged
  (width 32, batch 128, AdamW 2e-3 with one-cycle, flips, preview-like damage, CenterNet's focal loss, seed 0, the threshold grid on
  validation) with one setting changed and recorded: the epochs, so the number of updates equals P1-ai's 2,448. The existing counter has
  seen 3-and-3 scenes; this one is used by both sides for the step-14 repair, the step-18 removal and the pick.

Checks before any training (launch_d31.sh checks, one batch job that the trainings wait on with afterok; each exits 1 on a failure):
  selftest          CPU: the joint label equals the correction's two-count input for all nine pairs; TwoCountLayoutNet returns the
                    two-count correction's output exactly with no layout and with a layout through the zero input, refuses a call of
                    the wrong length, and changes the output once its input is non-zero; the experts are told red's and blue's
                    counts apart; the identity constants agree with the committed file.
  pack              the copy, then the folder against the identity (paths and file contents).
  corr checks       update-1 identities: the start weights equal cmd_train's two-count start; P1-ak's wrapper of cmd_train run on
                    the pack with 0 updates (recipe-zero) holds out the same scenes and reads the same update-0 validation loss as
                    corr-train (within FIRST_UPDATE_TOL_LOSS); update 1 on the CPU unsplit (cmd_train's arithmetic) against 2 chunks
                    (paper1_d5.py corr-split-compare: relative gradient below 1e-4) and the GPU's 2 chunks (reported); resume: a
                    straight 40-update smoke against one stopped at 20 and resumed (paper1_d5.py corr-compare: draws equal, weights
                    within 1e-3); start identities of stage 2 on the smoke (corr-ft-check-start: the stage-1 network as a
                    TwoCountLayoutNet equals it exactly with no layout and each scene's layout through the zero input, for the eight
                    pairs and (3, 3), applied twice as B442; a zero-update fine-tune's update-0 validation loss equals stage 1's best
                    within paper1_rollout_train.TOL_VALIDATION), and a 20-update fine-tune smoke.
  joint checks      paper1_d30.py first-update on this pack's zip (EDM2's own loop, 1 and 4 updates, D30's plain mode against D5's
                    command: update 1's gradient and the weights after 4 within 1e-5 relative, the EMA equal; D30's other modes as
                    D30 runs them); resume: a plain 4,096-image smoke base straight against one stopped at 2,048 and resumed
                    (paper1_d30.py base-compare, weights within 1e-3); start identities of the fine-tune on the smoke base
                    (jft-check-start: the saved update-0 snapshot as it is sampled equals the start with no layout, each scene's own
                    layout and a random layout, for the eight pairs and (3, 3), five noise levels, maximum absolute difference 0;
                    its update-0 held-out loss equals the start's and the base's validation.json within 1e-3); a 40-update fine-tune
                    straight against one stopped at 20 and resumed (paper1_d30.py ft-compare).
  Every check, smoke and identity runs on the batch partition (RTX 3060), the card the trainings run on.

Subcommands (outputs under /datasets/mmolefe/poe_repair_min/paper1/<run>/; nothing is overwritten):
  identity | selftest | pack | corr-train | corr-split-check | corr-first-update | corr-ft-train | corr-ft-check-start | joint-pack |
  base-train (paper1_d30.py base-train on a D31 joint folder) | joint-validate | jft-train | jft-check-start | counter-data |
  counter-train | counter-check
Usage: launch_d31.sh holds the real lines.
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
import shutil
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
import paper1_interaction as pi  # noqa: E402
import paper1_joint_model as pjm  # noqa: E402
import paper1_d5 as pd5  # noqa: E402
import paper1_d11_layout as pdl  # noqa: E402

DEV = ps.DEV
ROOT = ps.PAPER1_ROOT
PROCESS_BEGIN = time.time()
CODE = "D31"

# The pack and its identity (paper1-d31-pack-identity.json, committed before any training)
SOURCE_PACK = ROOT / "paper1-methodA-joint4-w192-u48k-twocount" / "pack"       # P1-s's two-count pack
PACK = ROOT / "paper1-d31-pack"
PAIRS = ((1, 1), (2, 2), (1, 2), (1, 3), (2, 1), (2, 3), (3, 1), (3, 2))       # every pair but (3, 3)
HELD_OUT_PAIR = (3, 3)
PACK_PER_PAIR = {"1-1": 775, "2-2": 2590, "1-2": 1213, "1-3": 1213, "2-1": 1213, "2-3": 1213, "3-1": 1213, "3-2": 1213, "3-3": 0}
PACK_SCENES = 10643
PACK_PATHS_SHA256 = "2e4ad0324a8481b4d3098b43dd8f88219b2dc8406f89724f2407ed83b1f4e24b"   # identity, from P1-s's pack, 2026-12-06
PACK_FILES_SHA256 = "ae8d90b853f9077a24bcf7596b0fafa9e0542c2247934eff749682d8bdd1c259"
IDENTITY_FILE = HERE / "paper1-d31-pack-identity.json"
CENTRE_MAPS = ROOT / "paper1-p1ak-centre-maps" / "centre-maps.pt"              # P1-ak's maps: every scene of P1-s's pack
P1AK_RUN = ROOT / "paper1-p1ak-twocount-centre"                                 # the two-count correction with the centre head

# (a) stage 1: the method's recipe (paper1-methodA-joint4-w192-u48k-centre and P1-ak's train.json)
CORR_UPDATES = 48000
CORR_PATIENCE = 8000
CORR_VAL_EVERY = 250
CORR_SEED = 0
CORR_WIDTH = 192
CORR_CENTRE_WEIGHT = 10.0
# (a) stage 2: D11's fine-tune
FT_PLAN = "paper1-p1bz-ca-cb-prep/plan/plan.json"     # 13,000 updates, 2 micro-batches, 32.43 GPU-hours on a 3060

# (b) the joint model's layout fine-tune: EXP-G-06's, through paper1_d30.py's constants
JFT_UPDATES = 13000

# checks, fixed before any check is run
FIRST_UPDATE_TOL_LOSS = 1e-6           # D14's, relative
START_TOL = 0.0                        # identities of a zero-start input: exact
TOL_VALIDATION = 1e-3                  # EXP-G-06's and D30's, update-0 held-out loss against the recorded one


def pair_dir(r, b):
    return f"count-{r}" if r == b else f"count-{r}-{b}"


def pair_of(name):
    """count-<k>/... or count-<r>-<b>/... to (red, blue)."""
    parts = name.split("/")[0].split("-")[1:]
    return (int(parts[0]), int(parts[0])) if len(parts) == 1 else (int(parts[0]), int(parts[1]))


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def listing(folder):
    """The pack's relative paths in the D31 pairs' folders, sorted; and the count-* folders that are not D31 pairs."""
    folder = Path(folder)
    paths = []
    for r, b in PAIRS:
        paths += [f"{pair_dir(r, b)}/{p.name}" for p in sorted((folder / pair_dir(r, b)).glob("*.png"))]
    others = sorted(d.name for d in folder.glob("count-*") if d.is_dir() and d.name not in {pair_dir(r, b) for r, b in PAIRS})
    return sorted(paths), others


def paths_sha(paths):
    return hashlib.sha256("".join(p + "\n" for p in sorted(paths)).encode()).hexdigest()


def files_sha(folder, paths):
    return hashlib.sha256("".join(f"{p} {sha256_file(Path(folder) / p)}\n" for p in sorted(paths)).encode()).hexdigest()


def per_pair(paths):
    out = {f"{r}-{b}": 0 for r in ps.COUNTS for b in ps.COUNTS}
    for p in paths:
        r, b = pair_of(p)
        out[f"{r}-{b}"] += 1
    return out


def check_pack(folder=None):
    """The folder (default PACK) against the committed identity; returns the identity as read. Stops on any difference."""
    folder = PACK if folder is None else folder
    paths, others = listing(folder)
    got = {"folder": str(folder), "scenes": len(paths), "per_pair": per_pair(paths), "other_count_folders": others,
           "paths_sha256": paths_sha(paths), "files_sha256": files_sha(folder, paths)}
    want = {"scenes": PACK_SCENES, "per_pair": PACK_PER_PAIR, "other_count_folders": [], "paths_sha256": PACK_PATHS_SHA256,
            "files_sha256": PACK_FILES_SHA256}
    diff = {k: [got[k], v] for k, v in want.items() if got[k] != v}
    if diff:
        raise SystemExit(f"{folder} is not D31's committed pack: {json.dumps(diff)[:400]}")
    return got


def load_pack():
    """The pack (checked), split by the correction's recipe. Counts are (n, 2): (red, blue)."""
    ident = check_pack()
    pics, counts, names = pi.load_two_count_folder(PACK)
    if any(tuple(c) == HELD_OUT_PAIR for c in counts.tolist()):
        raise SystemExit("a (3, 3) scene is in the pack")
    train_idx, val_idx = pi.split_scenes(pics, names)
    if {names[i] for i in train_idx} & {names[i] for i in val_idx}:
        raise SystemExit("a scene on both sides of the split")
    vnames = [names[i] for i in val_idx]
    return {"identity": ident, "tr_x": pics[train_idx], "tr_c": counts[train_idx], "train_names": [names[i] for i in train_idx],
            "vx": pics[val_idx], "vc": counts[val_idx], "vnames": vnames, "val": pi.validation_set(pics[val_idx], counts[val_idx]),
            "split_rule": "paper1_interaction.split_scenes: identical pictures grouped, groups in file-number order, every tenth "
                          "group held out (the correction's recipe); the held-out tenth is the validation set of every network here",
            "train_per_pair": per_pair([names[i] for i in train_idx]), "validation_per_pair": per_pair(vnames)}


def labels6_two(count):
    """The joint model's label for (n, 2) counts: labels6(red, blue)."""
    return pjm.labels6(count[:, 0], count[:, 1])


def write_json(path, rec):
    Path(path).write_text(json.dumps(rec, indent=1) + "\n")


def rel(a, b):
    return float((a - b).norm() / b.norm()) if float(b.norm()) > 0 else float((a - b).norm())


# ---------------------------------------------------------------------------------------------------------------------------------------
# the identity and the pack


def cmd_identity(args):
    """The pack's identity from P1-s's pack (CPU, reads only): printed, and written to --out when given."""
    paths, others = listing(SOURCE_PACK)
    rec = {"design": CODE, "source": str(SOURCE_PACK), "pack": str(PACK), "pairs": [list(p) for p in PAIRS],
           "held_out_pair": list(HELD_OUT_PAIR), "scenes": len(paths), "per_pair": per_pair(paths),
           "source_folders_left_out": others, "source_left_out_scenes": {d: len(list((SOURCE_PACK / d).glob("*.png"))) for d in others},
           "paths_sha256": paths_sha(paths), "files_sha256": files_sha(SOURCE_PACK, paths),
           "paths_sha256_rule": "SHA-256 of the sorted relative paths, each followed by a newline",
           "files_sha256_rule": "SHA-256 of the sorted lines '<relative path> <SHA-256 of the file's bytes>', each followed by a newline",
           "first_paths": paths[:3], "last_paths": paths[-3:]}
    print(json.dumps(rec, indent=1), flush=True)
    if args.out:
        write_json(args.out, rec)


def cmd_pack(args):
    """Copy the D31 files of P1-s's pack into PACK byte for byte (kept if already there and equal), then check the identity. The
    record goes to PACK/pack.json and to --run's folder."""
    record_folder = ps.run_dir(args)
    folder = PACK
    folder.mkdir(parents=True, exist_ok=True)
    paths, _ = listing(SOURCE_PACK)
    if paths_sha(paths) != PACK_PATHS_SHA256:
        raise SystemExit("P1-s's pack no longer lists D31's committed paths")
    copied = kept = 0
    for p in paths:
        src, dst = SOURCE_PACK / p, folder / p
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists():
            if sha256_file(dst) != sha256_file(src):
                raise SystemExit(f"{dst} exists and differs from {src}; never overwrite")
            kept += 1
            continue
        tmp = dst.with_name(dst.name + ".tmp")
        shutil.copyfile(src, tmp)
        os.replace(tmp, dst)
        copied += 1
    ident = check_pack(folder)
    pack = load_pack()
    rec = {"design": CODE, "identity": ident, "copied": copied, "kept": kept, "source": str(SOURCE_PACK),
           "identity_file": str(IDENTITY_FILE), "split_rule": pack["split_rule"], "train_scenes": len(pack["train_names"]),
           "validation_scenes": len(pack["vnames"]), "train_per_pair": pack["train_per_pair"],
           "validation_per_pair": pack["validation_per_pair"], "validation_names": pack["vnames"],
           "validation_names_sha256": paths_sha(pack["vnames"])}
    if (folder / "pack.json").exists() and json.loads((folder / "pack.json").read_text())["identity"] != ident:
        raise SystemExit(f"{folder}/pack.json records another identity")
    write_json(folder / "pack.json", rec)
    write_json(record_folder / "pack.json", rec)
    print(json.dumps({k: v for k, v in rec.items() if k != "validation_names"}, indent=1), flush=True)


# ---------------------------------------------------------------------------------------------------------------------------------------
# selftest (CPU)


class TwoCountLayoutNet(pi.InteractionNet):
    """paper1_d11_layout.LayoutNet's layout input on the two-count correction (see the docstring)."""

    def __init__(self, width=pi.WIDTH, groups=pi.GROUPS):
        super().__init__(width, groups, two_count=True)
        self.layout_in = nn.Conv2d(2, width, 3, padding=1)
        nn.init.zeros_(self.layout_in.weight)
        nn.init.zeros_(self.layout_in.bias)
        self.layout = None
        self.conv_in.register_forward_hook(self._add_layout)

    _add_layout = pdl.LayoutNet._add_layout


def layout_denoiser2(nets, model, r, b, n, layout, applications):
    """paper1_d11_layout.layout_denoiser for a two-count network: red told r, blue told b, delta told (r, b)."""
    inner = pi.interaction_denoiser(nets, model, r, n, applications=applications, blue_k=b)
    if layout is not None:
        layout = layout.to(DEV)
        if len(layout) != n:
            raise SystemExit(f"{len(layout)} layouts for {n} pictures")

    def denoise(x, s, step, second=False):
        with pdl.conditioned(model, layout):
            return inner(x, s, step, second)
    return denoise


def cmd_selftest(args):
    checks = {}
    # 1. the joint model's label is the correction's two-count input
    all_pairs = [(r, b) for r in ps.COUNTS for b in ps.COUNTS]
    red = torch.tensor([r for r, _ in all_pairs])
    blue = torch.tensor([b for _, b in all_pairs])
    joint = pjm.labels6(red, blue)
    corr = torch.cat([pi.count_onehot(red), pi.count_onehot(blue)], 1)
    checks["the joint label labels6(red, blue) equals the two-count input (two one-hots joined), nine pairs"] = bool(torch.equal(joint, corr))
    checks["labels6_two on (n, 2) counts equals labels6(red, blue)"] = bool(torch.equal(labels6_two(torch.stack([red, blue], 1)), joint))
    # 2. the experts are told the two counts apart
    lr_, lb_ = pi.count_labels(torch.stack([red, blue], 1))
    checks["count_labels: red told red's count, blue blue's"] = bool(torch.equal(lr_.argmax(1) + 1, red) and torch.equal(lb_.argmax(1) + 1, blue))
    # 3. TwoCountLayoutNet
    width = 32
    torch.manual_seed(5)
    plain = pi.InteractionNet(width, two_count=True)
    net = TwoCountLayoutNet(width)
    res = net.load_state_dict(plain.state_dict(), strict=False)
    checks["TwoCountLayoutNet takes the two-count correction's weights, missing only layout_in"] = (
        sorted(res.missing_keys) == ["layout_in.bias", "layout_in.weight"] and not res.unexpected_keys)
    with torch.no_grad():
        plain.conv_out.weight.normal_(0, 0.05)
        net.conv_out.weight.copy_(plain.conv_out.weight)
    n = 4
    x, d = torch.randn(n, 3, 64, 64), [torch.randn(n, 3, 64, 64) for _ in range(3)]
    sigma, count = torch.tensor([0.4, 1.2, 3.8, 10.5]), torch.tensor([[1, 2], [3, 1], [3, 3], [2, 2]])
    lay = torch.rand(n, 2, 64, 64)
    with torch.no_grad():
        ref = plain(x, sigma, count, *d)
        none = net(x, sigma, count, *d)
        with pdl.conditioned(net, lay):
            zero = net(x, sigma, count, *d)
        net.layout_in.weight.normal_(0, 0.05)
        with pdl.conditioned(net, lay):
            moved = net(x, sigma, count, *d)
        try:
            with pdl.conditioned(net, lay[:3]):
                net(x, sigma, count, *d)
            refused = False
        except RuntimeError:
            refused = True
    checks["no layout: the two-count correction's output exactly"] = float((none - ref).abs().max()) == 0.0
    checks["a layout through the zero input: the same output exactly"] = float((zero - ref).abs().max()) == 0.0
    checks["a layout through a non-zero input changes the output"] = float((moved - ref).abs().max()) > 1e-4
    checks["a call of the wrong length is refused"] = refused
    # 4. the identity constants against the committed file
    ident = json.loads(IDENTITY_FILE.read_text())
    checks["the committed identity file equals this file's constants"] = (
        ident["paths_sha256"] == PACK_PATHS_SHA256 and ident["files_sha256"] == PACK_FILES_SHA256 and ident["per_pair"] == PACK_PER_PAIR
        and ident["scenes"] == PACK_SCENES and ident["per_pair"]["3-3"] == 0 and sum(PACK_PER_PAIR.values()) == PACK_SCENES)
    print(json.dumps(checks, indent=1), flush=True)
    folder = ps.run_dir(args)
    write_json(folder / "selftest.json", checks)
    if not all(checks.values()):
        raise SystemExit(1)


# ---------------------------------------------------------------------------------------------------------------------------------------
# (a) stage 1: the correction


def build(seed=CORR_SEED, width=CORR_WIDTH):
    """paper1_interaction.cmd_train's start with --two-count and --centre-weight: the seed, delta (two_count), then the head."""
    torch.manual_seed(seed)
    model = pi.InteractionNet(width, attention16=False, two_count=True, inputs="experts").to(DEV).train()
    head = nn.Conv2d(width, 2, 1).to(DEV).train()
    feats = {}
    model.dec[-1].register_forward_hook(lambda m, i, o: feats.__setitem__("h", o))
    return model, head, feats


def update_loss(nets, model, head, feats, x0, count, sigma, noise, maps, micro):
    """paper1_d5.update_loss with this file's centre weight (equal to D5's, checked by recipe_check)."""
    return pd5.update_loss(nets, model, head, feats, x0, count, sigma, noise, maps, micro)


def recipe_check():
    """The method's centre run and P1-ak's run record the recipe stage 1 trains."""
    centre = json.loads((pd5.CENTRE_RUN / "train.json").read_text())["settings"]
    p1ak = json.loads((P1AK_RUN / "train.json").read_text())["settings"]
    want = {"batch": pi.BATCH, "lr": pi.LR, "betas": list(pi.BETAS), "seed": CORR_SEED, "width": CORR_WIDTH,
            "centre_weight": CORR_CENTRE_WEIGHT, "val_every": CORR_VAL_EVERY, "updates": CORR_UPDATES, "red_net": str(ps.RED_NET),
            "blue_net": str(ps.BLUE_NET), "empty_net": str(ps.EMPTY_NET)}
    diff = {k: [centre.get(k), v] for k, v in want.items() if centre.get(k) != v}
    diff.update({f"p1ak.{k}": [p1ak.get(k), v] for k, v in want.items() if p1ak.get(k) != v})
    if centre.get("patience") != CORR_PATIENCE:
        diff["patience"] = [centre.get("patience"), CORR_PATIENCE]
    if not p1ak.get("two_count") or p1ak.get("centre_maps") != str(CENTRE_MAPS):
        diff["p1ak.two_count_or_maps"] = [p1ak.get("two_count"), p1ak.get("centre_maps")]
    if CORR_CENTRE_WEIGHT != pd5.CENTRE_WEIGHT:
        diff["paper1_d5.CENTRE_WEIGHT"] = [pd5.CENTRE_WEIGHT, CORR_CENTRE_WEIGHT]
    if diff:
        raise SystemExit(f"the recorded recipe differs from this file's: {diff}")
    return {**want, "patience": CORR_PATIENCE, "two_count": True, "centre_maps": str(CENTRE_MAPS)}


def corr_data():
    pack = load_pack()
    maps, saved = pi.centre_maps(pack["train_names"], CENTRE_MAPS)
    if saved["mask_check"]["mismatched"]:
        mism = set(saved["mask_check"]["mismatched"]) & set(pack["train_names"])
        if mism:
            raise SystemExit(f"{len(mism)} training scenes have mismatched centre maps")
    return pack, maps, saved


def cmd_corr_train(args):
    folder = ps.run_dir(args)
    if (folder / "train.json").exists():
        print(json.dumps({"finished": str(folder / "train.json"), "note": "already trained; nothing run"}), flush=True)
        return
    recipe = recipe_check()
    pack, maps, saved_maps = corr_data()
    tr_x, tr_c, train_names, val = pack["tr_x"], pack["tr_c"], pack["train_names"], pack["val"]
    nets, _ = ps.load_three(args)
    model, head, feats = build(args.seed)
    opt = torch.optim.Adam(list(model.parameters()) + list(head.parameters()), lr=pi.LR, betas=pi.BETAS)
    gen = torch.Generator().manual_seed(args.seed)
    settings = {"design": CODE, "model": "the two-count correction with its centre head (D13's recipe, P1-s's input)", "stage": 1,
                "pack": str(PACK), "pack_identity": pack["identity"], "train_scenes": len(train_names), "train_names": train_names,
                "train_per_pair": pack["train_per_pair"], "validation_scenes": len(pack["vnames"]),
                "validation_names": pack["vnames"], "validation_per_pair": pack["validation_per_pair"], "split_rule": pack["split_rule"],
                "validation_rule": "paper1_interaction.validation_set (seed 12345, 4 draws) and validation_loss on the held-out tenth",
                "updates": args.updates, "val_every": args.val_every, "patience": args.patience, "batch": pi.BATCH, "lr": pi.LR,
                "betas": list(pi.BETAS), "seed": args.seed, "width": CORR_WIDTH, "two_count": True,
                "two_count_rule": "delta's conditioning reads red's and blue's counts as two one-hots joined (6 values); red is told "
                                  "red's count and blue blue's, in training and validation",
                "centre_weight": CORR_CENTRE_WEIGHT, "centre_maps": str(CENTRE_MAPS),
                "centre_maps_mismatched": len(saved_maps["mask_check"]["mismatched"]), "P_mean": pi.P_MEAN, "P_std": pi.P_STD,
                "sigma_data": pi.SIGMA_DATA, "red_net": args.red_net, "blue_net": args.blue_net, "empty_net": args.empty_net,
                "recipe_checked": recipe, "recipe_from": [str(pd5.CENTRE_RUN / "train.json"), str(P1AK_RUN / "train.json")],
                "delta_weights": pi.weight_count(model),
                "trainer": "paper1_d31.py corr-train (paper1_interaction.cmd_train's two-count centre path line for line, with "
                           "micro-batches, resume.pt and one-day parts, as paper1_d5.py and paper1_d14.py)",
                "kept_rule": "interaction.pt: the lowest validation loss on the held-out tenth, readings every 250 updates and at update 0",
                "monitor": "none (the in-training picture monitor changes no weight)"}
    if pi.weight_count(model) != json.loads((P1AK_RUN / "train.json").read_text())["settings"]["delta_weights"]:
        raise SystemExit("delta's weight count differs from P1-ak's two-count correction")
    state = {"update": 0, "seconds": 0.0, "losses": [], "centre": [], "val_curve": [], "best": {"update": None, "validation_loss": math.inf},
             "micro": None if args.micro_batches == "auto" else int(args.micro_batches), "wandb_id": None, "stopped_early_at": None,
             "draws": []}
    resume_path = folder / "resume.pt"
    resumed = False
    if resume_path.exists():
        if not args.resume:
            raise SystemExit(f"{resume_path} exists; pass --resume to continue it (nothing is overwritten)")
        saved = torch.load(resume_path, map_location="cpu", weights_only=False)
        if saved["updates"] != args.updates or saved.get("pack_paths_sha256") != PACK_PATHS_SHA256:
            raise SystemExit("resume.pt is for another update count or pack")
        model.load_state_dict(saved["model"])
        head.load_state_dict(saved["head"])
        opt.load_state_dict(saved["opt"])
        gen.set_state(saved["gen"])
        state = saved["state"]
        resumed = True
        print(json.dumps({"resumed_at": state["update"]}), flush=True)
    elif (folder / "interaction.pt").exists():
        raise SystemExit(f"{folder} already holds a run's checkpoint; nothing is overwritten")
    print(json.dumps({k: v for k, v in settings.items() if k not in ("train_names", "validation_names")}), flush=True)

    wb = None
    if args.wandb:
        try:
            import wandb
            labels = pi.wandb_labels(args)
            if state["wandb_id"]:
                labels.update(id=state["wandb_id"], resume="allow")
            wb = wandb.init(entity=pi.WANDB_ENTITY, project=pi.WANDB_PROJECT, job_type="paper1-d31",
                            config={k: v for k, v in settings.items() if k not in ("train_names", "validation_names")}, **labels)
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
        torch.save({"updates": args.updates, "pack_paths_sha256": PACK_PATHS_SHA256, "model": model.state_dict(),
                    "head": head.state_dict(), "opt": opt.state_dict(), "gen": gen.get_state(), "state": state}, tmp)
        os.replace(tmp, resume_path)

    if not resumed:
        validate(0)
        save_resume()
    begin, seconds_before = time.time(), state["seconds"]
    for update in range(state["update"] + 1, args.updates + 1):
        tick = time.time()
        idx, sigma, noise = pd5.draw_update(gen, len(tr_x), pi.BATCH)
        state["draws"].append([int(idx.sum()), round(float(sigma.sum()), 4)])
        x0, count, m_idx = tr_x[idx].to(DEV), tr_c[idx].to(DEV), maps[idx].to(DEV)
        sigma, noise = sigma.to(DEV), noise.to(DEV)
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
        if update <= 200 or update % 50 == 0:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            state.setdefault("update_seconds", []).append([update, round(time.time() - tick, 4)])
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
    save_resume()
    pi.save_checkpoint(folder / "interaction-final.pt", model, settings, state["update"], state["val_curve"][-1]["validation_loss"])
    torch.save(head.state_dict(), folder / "centre-head-final.pt")
    every = pi.LOSS_CURVE_EVERY
    timed = [s for u, s in state.get("update_seconds", []) if u > 10 and u % args.val_every != 0]
    result = {"design": CODE, "stage": 1, "run": args.run, "updates": state["update"], "updates_asked": args.updates,
              "stopped_early_at": state["stopped_early_at"], "seconds": round(state["seconds"], 1), "micro_batches": state["micro"],
              "seconds_per_update_median": round(float(np.median(timed)), 4) if timed else None,
              "loss_curve_every": every,
              "loss_curve": [round(float(np.mean(state["losses"][i:i + every])), 6) for i in range(0, len(state["losses"]), every)],
              "centre_curve": [round(float(np.mean(state["centre"][i:i + every])), 6) for i in range(0, len(state["centre"]), every)],
              "validation_curve": state["val_curve"], "validation_loss_plain_sum": state["val_curve"][0]["validation_loss"],
              "best_update": state["best"]["update"], "best_validation_loss": round(state["best"]["validation_loss"], 6),
              "checkpoint": str(folder / "interaction.pt"), "final_checkpoint": str(folder / "interaction-final.pt"),
              "draw_checksums_first_100": state["draws"][:100], "settings": settings, "device": ps.device_name(),
              "wandb_run": wb.url if wb is not None else None}
    write_json(folder / "train.json", result)
    print(json.dumps({k: result[k] for k in ("updates", "stopped_early_at", "seconds", "micro_batches", "seconds_per_update_median",
                                             "best_update", "best_validation_loss", "validation_loss_plain_sum")}), flush=True)
    if wb is not None:
        wb.summary.update({"best_update": result["best_update"], "best_validation_loss": result["best_validation_loss"]})
        wb.finish()


def cmd_corr_split_check(args):
    """Update 1 of corr-train on the pack, unsplit and in --micro chunks (CPU both; GPU the chunks), in paper1_d5's file format."""
    folder = ps.run_dir(args)
    device = "cpu" if args.cpu else "gpu"
    target = folder / f"split-{device}.pt"
    if target.exists():
        raise SystemExit(f"{target} exists")
    pack, maps, _ = corr_data()
    tr_x, tr_c = pack["tr_x"], pack["tr_c"]
    nets, _ = ps.load_three(args)
    out = {}
    for micro in ([1, args.micro] if args.cpu else [args.micro]):
        model, head, feats = build(CORR_SEED)
        gen = torch.Generator().manual_seed(CORR_SEED)
        idx, sigma, noise = pd5.draw_update(gen, len(tr_x), pi.BATCH)
        loss, _ = update_loss(nets, model, head, feats, tr_x[idx].to(DEV), tr_c[idx].to(DEV), sigma.to(DEV), noise.to(DEV),
                              maps[idx].to(DEV), micro)
        grads = torch.cat([p.grad.detach().flatten().cpu().double() for p in list(model.parameters()) + list(head.parameters())])
        out[micro] = {"loss": loss, "grad": grads}
        print(json.dumps({"device": device, "micro": micro, "loss": loss, "grad_norm": float(grads.norm()),
                          "pairs_in_batch": sorted({f"{r}-{b}" for r, b in tr_c[idx].tolist()})}), flush=True)
    torch.save({"device": device, "micro": args.micro, "results": out, "draw": [int(idx.sum()), float(sigma.sum())],
                "device_name": ps.device_name()}, target)


def cmd_corr_first_update(args):
    """The start against cmd_train's, and corr-train's update 0 against cmd_train's own run on the pack (recipe-zero)."""
    folder = ps.run_dir(args)
    pack, maps, _ = corr_data()
    nets, _ = ps.load_three(args)
    mine, head, _ = build(CORR_SEED)
    torch.manual_seed(CORR_SEED)                       # cmd_train's lines, with --two-count and --centre-weight
    theirs = pi.InteractionNet(CORR_WIDTH, attention16=False, two_count=True, inputs="experts").to(DEV).train()
    their_head = nn.Conv2d(CORR_WIDTH, 2, 1).to(DEV).train()
    start_equal = (all(torch.equal(a, b) for a, b in zip(mine.state_dict().values(), theirs.state_dict().values()))
                   and all(torch.equal(a, b) for a, b in zip(head.state_dict().values(), their_head.state_dict().values())))
    mine.eval()
    v0 = pi.validation_loss(nets, mine, pack["val"])
    zero = json.loads((Path(args.root) / args.recipe_zero / "train.json").read_text())
    zs = zero["settings"]
    g1, g2 = torch.Generator().manual_seed(CORR_SEED), torch.Generator().manual_seed(CORR_SEED)
    d_mine = pd5.draw_update(g1, len(pack["tr_x"]), pi.BATCH)
    d_ref = (torch.randint(len(pack["tr_x"]), (pi.BATCH,), generator=g2), pi.draw_sigma(pi.BATCH, g2), torch.randn((pi.BATCH, 3, 64, 64), generator=g2))
    out = {"start_weights_equal_cmd_train": start_equal,
           "draws_equal_cmd_train_order": all(torch.equal(a, b) for a, b in zip(d_mine, d_ref)),
           "recipe_zero": {"run": args.recipe_zero, "positives": zs["positives"], "two_count": zs.get("two_count"),
                           "centre_weight": zs.get("centre_weight"), "updates": zero["updates"]},
           "validation_names_equal": zs["validation_names"] == pack["vnames"],
           "train_scenes": [len(pack["train_names"]), zs["train_scenes"]],
           "per_pair_recorded": zs.get("positives_per_combination"),
           "update_0_validation_loss": [v0, zero["validation_loss_plain_sum"]],
           "update_0_relative_difference": abs(round(v0, 6) - zero["validation_loss_plain_sum"]) / zero["validation_loss_plain_sum"],
           "rule": f"pass: start weights equal cmd_train's two-count centre start; the draws in cmd_train's order; cmd_train run on "
                   f"the pack (P1-ak's wrapper, 0 updates) holds out the same scenes, trains on as many, and its update-0 validation "
                   f"loss (6 decimals) is within {FIRST_UPDATE_TOL_LOSS} relative of corr-train's; P1-ak's wrapper is cmd_train",
           "device": ps.device_name()}
    want_per = {f"red{r}-blue{b}": PACK_PER_PAIR[f"{r}-{b}"] for r, b in PAIRS}
    out["passed"] = bool(start_equal and out["draws_equal_cmd_train_order"] and out["validation_names_equal"]
                         and zero["updates"] == 0 and zs.get("two_count") and zs.get("centre_weight") == CORR_CENTRE_WEIGHT
                         and out["train_scenes"][0] == out["train_scenes"][1] and zs.get("positives_per_combination") == want_per
                         and out["update_0_relative_difference"] <= FIRST_UPDATE_TOL_LOSS)
    write_json(folder / "first-update.json", out)
    print(json.dumps(out, indent=1), flush=True)
    if not out["passed"]:
        raise SystemExit(1)


# ---------------------------------------------------------------------------------------------------------------------------------------
# (a) stage 2: D11's layout fine-tune


def load_stage1_net(start, layout=True):
    """Stage 1's interaction.pt as a TwoCountLayoutNet (layout input at zero), or with layout False as the two-count correction."""
    ckpt = torch.load(Path(start) / "interaction.pt", map_location="cpu")
    if not ckpt.get("two_count"):
        raise SystemExit(f"{start}/interaction.pt is not a two-count correction")
    net = TwoCountLayoutNet(ckpt["width"], ckpt.get("groups", pi.GROUPS)) if layout else \
        pi.InteractionNet(ckpt["width"], ckpt.get("groups", pi.GROUPS), two_count=True)
    res = net.load_state_dict(ckpt["delta"], strict=False)
    missing = sorted(k for k in res.missing_keys if not k.startswith("layout_in."))
    if missing or res.unexpected_keys:
        raise SystemExit(f"stage 1's weights do not fit: missing {missing}, unexpected {list(res.unexpected_keys)}")
    return net, ckpt


def load_layout2(path):
    """A D31 stage-2 checkpoint (interaction-final.pt) to a TwoCountLayoutNet on the device, eval, no gradients; and its record."""
    ckpt = torch.load(path, map_location="cpu")
    if not ckpt.get("two_count") or "layout_in.weight" not in ckpt["delta"]:
        raise SystemExit(f"{path} is not a two-count layout correction")
    net = TwoCountLayoutNet(ckpt["width"], ckpt.get("groups", pi.GROUPS))
    net.load_state_dict(ckpt["delta"])
    return net.to(DEV).eval().requires_grad_(False), {k: v for k, v in ckpt.items() if k not in ("delta", "settings")}


def cmd_corr_ft_train(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--run", required=True)
    ap.add_argument("--start-run", required=True, help="stage 1's folder under --root")
    known, rest = ap.parse_known_args(argv)
    start = Path(known.root) / known.start_run
    if not (start / "train.json").exists():
        raise SystemExit(f"{start} has no train.json: stage 1 has not finished")
    zero = "--updates" in rest and rest[rest.index("--updates") + 1] == "0"
    gate = Path(known.root) / known.run / "check-start" / "check-start.json"
    if not zero and not (gate.exists() and json.loads(gate.read_text()).get("all_pass")):
        raise SystemExit(f"{gate} is missing or does not pass: the fine-tune starts only after corr-ft-check-start")
    s1 = json.loads((start / "train.json").read_text())
    if s1["settings"]["pack_identity"]["paths_sha256"] != PACK_PATHS_SHA256:
        raise SystemExit(f"{start} was trained on another pack")
    import paper1_rollout_train as prt
    pack, maps, saved_maps = corr_data()

    def load_data(positives=None, start_=None):
        return pack["tr_x"], pack["tr_c"], maps, pack["val"], {
            "train_scenes": len(pack["train_names"]), "validation_scenes": len(pack["vnames"]), "pack": str(PACK),
            "pack_paths_sha256": PACK_PATHS_SHA256, "pack_files_sha256": PACK_FILES_SHA256, "centre_maps": str(CENTRE_MAPS),
            "centre_maps_mask_check": len(saved_maps["mask_check"]["mismatched"]), "two_count": True}

    def load_start(folder=None):
        net, ckpt = load_stage1_net(start)
        head = nn.Conv2d(ckpt["width"], 2, 1)
        head.load_state_dict(torch.load(start / "centre-head-final.pt", map_location="cpu"))
        return net.to(prt.DEV).train(), head.to(prt.DEV).train(), {k: v for k, v in ckpt.items() if k not in ("delta", "settings")}

    base_chunk = prt.chunk_loss

    def chunk_loss(variant, nets, model, head, feats, x0, count, sigma, noise, maps_, states=None):
        with pdl.conditioned(model, maps_ * pdl.keep_mask(noise).to(maps_.dtype)):
            return base_chunk(variant, nets, model, head, feats, x0, count, sigma, noise, maps_, states)

    prt.load_data, prt.load_start, prt.chunk_loss = load_data, load_start, chunk_loss
    prt.CODES = {**prt.CODES, "control": CODE}
    prt.START_VALIDATION_LOSS = s1["best_validation_loss"]
    folder = Path(known.root) / known.run
    folder.mkdir(parents=True, exist_ok=True)
    record = {"design": CODE, "stage": 2, "start_weights": str(start / "interaction.pt"),
              "start_weights_sha256": sha256_file(start / "interaction.pt"), "start_update": s1["best_update"],
              "start_best_validation_loss": s1["best_validation_loss"], "start_head": str(start / "centre-head-final.pt"),
              "start_head_update": s1["updates"], "start_head_sha256": sha256_file(start / "centre-head-final.pt"),
              "pack_identity": pack["identity"],
              "recipe": "paper1_d11_layout.py train (P1-cb's control fine-tune with D11's layout input), unchanged; the replacements "
                        "are in paper1_d31.py's docstring",
              "note": "train.json's settings.start_centre_head and start_validation_loss_recorded carry paper1_rollout_train's fixed "
                      "wording; this file holds the true start", "train_names": pack["train_names"]}
    rec_path = folder / "d31-start.json"
    if rec_path.exists():
        if json.loads(rec_path.read_text()) != record:
            raise SystemExit(f"{rec_path} records another start")
    else:
        write_json(rec_path, record)
    prt.main(["train", "--variant", "control", "--run", known.run, "--root", known.root, "--start", str(start), *rest])


def cmd_corr_ft_check_start(argv):
    """D11's identities 1 and 2 on the two-count start (see the docstring)."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--zero-run", required=True)
    ap.add_argument("--start-run", required=True)
    ap.add_argument("--per-pair", type=int, default=8)
    args = ap.parse_args(argv)
    import paper1_rollout_train as prt
    start = Path(args.root) / args.start_run
    s1 = json.loads((start / "train.json").read_text())
    folder = Path(args.root) / args.run
    folder.mkdir(parents=True, exist_ok=True)
    ns = argparse.Namespace(red_net=str(ps.RED_NET), blue_net=str(ps.BLUE_NET), empty_net=str(ps.EMPTY_NET), edm2=str(ps.EDM2_DIR))
    nets, _ = ps.load_three(ns)
    pack = load_pack()
    vx, vc = pack["vx"], pack["vc"]
    vmaps, _ = pi.centre_maps(pack["vnames"], CENTRE_MAPS)
    base, _ = load_stage1_net(start, layout=False)
    base = base.to(DEV).eval().requires_grad_(False)
    net, _ = load_stage1_net(start)
    net = net.to(DEV).eval().requires_grad_(False)
    gen = torch.Generator().manual_seed(0)
    rows, worst = [], {"no_layout": 0.0, "layout_through_zero": 0.0}
    with torch.no_grad():
        for s in (80.0, 10.52, 2.9, 0.5, 0.05):
            for r, b in PAIRS + (HELD_OUT_PAIR,):
                src = (2, 2) if (r, b) == HELD_OUT_PAIR else (r, b)      # no (3, 3) scene exists: (2, 2) pictures told (3, 3)
                sel = ((vc[:, 0] == src[0]) & (vc[:, 1] == src[1])).nonzero().squeeze(1)[:args.per_pair]
                x0 = vx[sel].to(DEV)
                xt = x0 + s * torch.randn(x0.shape, generator=gen).to(DEV)
                n, sigma0 = len(sel), torch.tensor(s, device=DEV)
                lay = vmaps[sel] if (r, b) != HELD_OUT_PAIR else torch.rand(n, 2, 64, 64, generator=gen)
                ref = pi.interaction_denoiser(nets, base, r, n, applications=2, blue_k=b)(xt, sigma0, 0)
                none = layout_denoiser2(nets, net, r, b, n, None, 2)(xt, sigma0, 0)
                given = layout_denoiser2(nets, net, r, b, n, lay, 2)(xt, sigma0, 0)
                e = {"no_layout": float((none - ref).abs().max()), "layout_through_zero": float((given - ref).abs().max())}
                for key, v in e.items():
                    worst[key] = max(worst[key], v)
                rows.append({"sigma": s, "pair": [r, b], "pictures_from": list(src), "pictures": n, **e})
    zero = json.loads((Path(args.root) / args.zero_run / "train.json").read_text())
    v0 = zero["validation_curve"][0]["validation_loss"]
    rd = abs(v0 - s1["best_validation_loss"]) / s1["best_validation_loss"]
    out = {"start": str(start),
           "identity_1": {"rule": "stage 1's network as a TwoCountLayoutNet (layout input at zero), applied twice as B442, equals stage "
                                  "1's network exactly with no layout and with each validation scene's layout (random maps at (3, 3)); "
                                  "the eight pairs and (3, 3), five noise levels", "rows": rows, "worst": worst,
                          "pass": all(v <= START_TOL for v in worst.values())},
           "identity_2": {"zero_run": args.zero_run, "validation_loss_at_update_0": v0,
                          "stage1_best_validation_loss": s1["best_validation_loss"], "relative_difference": rd,
                          "tolerance": prt.TOL_VALIDATION, "device": zero["device"], "code": zero["code"],
                          "pass": rd < prt.TOL_VALIDATION and zero["updates"] == 0 and zero["code"] == CODE},
           "device": ps.device_name()}
    out["all_pass"] = out["identity_1"]["pass"] and out["identity_2"]["pass"]
    write_json(folder / "check-start.json", out)
    print(json.dumps({k: (v if k != "identity_1" else {kk: vv for kk, vv in v.items() if kk != "rows"}) for k, v in out.items()},
                     indent=1), flush=True)
    if not out["all_pass"]:
        raise SystemExit(1)


# ---------------------------------------------------------------------------------------------------------------------------------------
# (b) the joint model: the base


def cmd_joint_pack(args):
    """The pack's training scenes as an EDM2 zip with each scene's labels6(red, blue), as paper1_d5.cmd_joint_pack packs a subset."""
    folder = ps.run_dir(args)
    zpath = folder / "joint-train.zip"
    if zpath.exists():
        rec = json.loads((folder / "pack.json").read_text())
        if rec["pack_paths_sha256"] != PACK_PATHS_SHA256 or rec["zip_sha256"] != sha256_file(zpath):
            raise SystemExit(f"{zpath} exists and is not D31's recorded pack")
        print(json.dumps({"pack": str(zpath), "note": "exists; kept"}), flush=True)
        return
    pack = load_pack()
    labels = []
    tmp = folder / "joint-train.zip.tmp"
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_STORED) as z:
        for n in pack["train_names"]:
            z.write(PACK / n, n)
            r, b = pair_of(n)
            labels.append([n, pjm.labels6(torch.tensor([r]), torch.tensor([b]))[0].tolist()])
        z.writestr("dataset.json", json.dumps({"labels": labels}))
    os.replace(tmp, zpath)
    record = {"design": CODE, "subset": "d31-pack-train", "positives": str(PACK), "pack_identity": pack["identity"],
              "pack_paths_sha256": PACK_PATHS_SHA256, "train_scenes": len(pack["train_names"]), "train_per_pair": pack["train_per_pair"],
              "train_names": pack["train_names"], "zip": str(zpath), "zip_sha256": sha256_file(zpath), "validation": "the pack's held-out tenth",
              "validation_names": pack["vnames"], "validation_per_pair": pack["validation_per_pair"], "split_rule": pack["split_rule"],
              "label": "six numbers: one-hot of red's count, then one-hot of blue's count (labels6(red, blue), each scene's own pair)",
              "packed_by": "paper1_d5.cmd_joint_pack's arithmetic with two counts"}
    write_json(folder / "pack.json", record)
    print(json.dumps({k: v for k, v in record.items() if k not in ("train_names", "validation_names")}), flush=True)


@torch.no_grad()
def joint_validation_loss(net, val, layout=None, batch=128):
    """paper1_joint_model.joint_validation_loss's arithmetic (and paper1_g06_joint_layout.validation_loss's with a layout) with each
    scene's two counts: labels6(red, blue)."""
    x0, counts, sigma, noise = val
    total, n = 0.0, 0
    for i in range(0, len(x0), batch):
        xb, cb, sb = x0[i:i + batch].to(DEV), counts[i:i + batch].to(DEV), sigma[i:i + batch].to(DEV)
        xt = xb + sb.view(-1, 1, 1, 1) * noise[i:i + batch].to(DEV)
        lay = None if layout is None else layout[i:i + batch].to(DEV)
        if hasattr(net, "layout_in"):
            with pdl.conditioned(net, lay):
                d = net(xt, sb, labels6_two(cb)).float()
        else:
            if lay is not None:
                raise SystemExit("a layout given to a network without the layout input")
            d = net(xt, sb, labels6_two(cb)).float()
        total += float((pi.loss_weight(sb.view(-1, 1, 1, 1)) * (d - xb) ** 2).sum())
        n += xb.numel()
    return total / max(1, n)


def cmd_base_train(argv):
    """paper1_d30.py base-train, unchanged, on a D31 joint folder (its pack.json and joint-train.zip from joint-pack)."""
    import paper1_d30 as pd30
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--run", required=True)
    known, _ = ap.parse_known_args(argv)
    rec = json.loads((Path(known.root) / known.run / "pack.json").read_text())
    if rec.get("design") != CODE or rec["pack_paths_sha256"] != PACK_PATHS_SHA256:
        raise SystemExit("not a D31 joint folder")
    pd30.CODE = CODE
    pd30.main(["base-train", *argv])


def cmd_joint_validate(args):
    """paper1_d5.cmd_joint_validate on the pack's held-out tenth with two counts: every 0.100 snapshot's loss; validation.json names the
    kept one (the lowest)."""
    folder = ps.run_dir(args)
    target = folder / "validation.json"
    if target.exists():
        print(json.dumps({"exists": str(target), "note": "kept"}), flush=True)
        return
    if not (folder / "train.json").exists():
        raise SystemExit(f"{folder} has no train.json; the training has not finished")
    rec = json.loads((folder / "pack.json").read_text())
    pack = load_pack()
    if rec["validation_names"] != pack["vnames"]:
        raise SystemExit("the folder's recorded validation scenes differ from the pack's held-out tenth")
    ps.use_edm2(args.edm2)
    curve, best = [], None
    for kimg, path in pjm.snapshots(folder):
        net, _ = ps.load_net(path)
        v = joint_validation_loss(net, pack["val"])
        curve.append({"kimg": kimg, "update": kimg * 1000 // pd5.JOINT_BATCH, "snapshot": str(path), "validation_loss": round(v, 6)})
        if best is None or v < best["validation_loss"]:
            best = {"kimg": kimg, "snapshot": str(path), "validation_loss": v}
        print(json.dumps(curve[-1]), flush=True)
    if best is None:
        raise SystemExit("no snapshot")
    record = {"design": CODE, "kept": best["snapshot"], "kept_kimg": best["kimg"], "kept_update": best["kimg"] * 1000 // pd5.JOINT_BATCH,
              "kept_validation_loss": round(best["validation_loss"], 6),
              "still_falling_at_last_snapshot": curve[-1]["kimg"] == best["kimg"],
              "validation_rule": "the pack's held-out tenth through paper1_interaction.validation_set (seed 12345, 4 draws) and "
                                 "paper1_joint_model.joint_validation_loss's arithmetic with labels6(red, blue)",
              "validation_scenes": len(pack["vnames"]), "curve": curve}
    write_json(target, record)
    print(json.dumps({k: v for k, v in record.items() if k != "curve"}), flush=True)
    if args.wandb:
        try:
            import wandb
            wb = wandb.init(entity=pi.WANDB_ENTITY, project=pi.WANDB_PROJECT, job_type="paper1-d31", **pi.wandb_labels(args),
                            config={"run": args.run, "validation_rule": record["validation_rule"]})
            for c in curve:
                wb.log({"validation_loss": c["validation_loss"]}, step=c["update"])
            wb.summary.update({k: record[k] for k in ("kept_update", "kept_validation_loss")})
            wb.finish()
        except Exception as error:
            print(json.dumps({"wandb": f"not logging: {error}"}), flush=True)


# ---------------------------------------------------------------------------------------------------------------------------------------
# (b) the joint model: EXP-G-06's layout fine-tune (paper1_d30.py ft-train without augmentation, two counts)


def jft_data():
    pack = load_pack()
    maps, saved = pi.centre_maps(pack["train_names"], CENTRE_MAPS)
    val_maps, _ = pi.centre_maps(pack["vnames"], CENTRE_MAPS)
    val_maps = val_maps.repeat(pi.VAL_DRAWS, 1, 1, 1)          # validation_set repeats the scenes VAL_DRAWS times in this order
    if len(val_maps) != len(pack["val"][0]):
        raise SystemExit(f"{len(val_maps)} validation layouts for {len(pack['val'][0])} validation rows")
    info = {"pack": str(PACK), "pack_identity": pack["identity"], "train_scenes": len(pack["train_names"]),
            "validation_scenes": len(pack["vnames"]), "centre_maps": str(CENTRE_MAPS),
            "centre_maps_mismatched": len(saved["mask_check"]["mismatched"])}
    return pack, maps, val_maps, info


def kept_start(base):
    v = json.loads((Path(base) / "validation.json").read_text())
    if v.get("design") != CODE:
        raise SystemExit(f"{base}/validation.json is not D31's")
    return Path(v["kept"]), v


@torch.no_grad()
def jidentity_rows(start, other, vx, vc, maps, per_pair=8):
    """EXP-G-06's identity_rows with two counts: per pair (the eight and (3, 3)), five noise levels, no layout, own and random layouts."""
    gen = torch.Generator().manual_seed(0)
    rows, worst = [], 0.0
    for s in (80.0, 10.52, 2.9, 0.5, 0.05):
        for r, b in PAIRS + (HELD_OUT_PAIR,):
            src = (2, 2) if (r, b) == HELD_OUT_PAIR else (r, b)
            sel = ((vc[:, 0] == src[0]) & (vc[:, 1] == src[1])).nonzero().squeeze(1)[:per_pair]
            x0 = vx[sel].to(DEV)
            xt = x0 + s * torch.randn(x0.shape, generator=gen).to(DEV)
            n = len(sel)
            sig = torch.full((n,), s, device=DEV)
            lab = pjm.labels6(torch.full((n,), r, device=DEV), torch.full((n,), b, device=DEV))
            ref = start(xt, sig, lab).float()
            row = {"sigma": s, "pair": [r, b], "pictures_from": list(src), "pictures": n}
            own = maps[sel] if (r, b) != HELD_OUT_PAIR else torch.rand(n, 2, 64, 64, generator=gen)
            for name, lay in (("no_layout", None), ("own_layout", own), ("random_layout", torch.rand(n, 2, 64, 64, generator=gen))):
                with pdl.conditioned(other, None if lay is None else lay.to(DEV)):
                    got = other(xt, sig, lab).float()
                e = float((got - ref).abs().max())
                row[f"max_abs_{name}"] = e
                worst = max(worst, e)
            rows.append(row)
    return rows, worst


def cmd_jft_train(args):
    import paper1_d30 as pd30
    import paper1_g06_joint_layout as pg
    import paper1_rollout_train as prt
    folder = ps.run_dir(args)
    ps.use_edm2(ps.EDM2_DIR)
    from training.phema import power_function_beta
    base = Path(args.root) / args.base_run
    start, base_val = kept_start(base)
    base_train = json.loads((base / "train.json").read_text())
    if base_train.get("design") != CODE or base_train.get("augment"):
        raise SystemExit(f"{base}: not a D31 base without augmentation")
    zero = args.updates == 0
    gate = Path(args.root) / args.run / "check-start" / "check-start.json"
    if not zero and not args.no_gate and not (gate.exists() and json.loads(gate.read_text()).get("all_pass")):
        raise SystemExit(f"{gate} is missing or does not pass: the fine-tune starts only after jft-check-start")
    pack, maps, val_maps, info = jft_data()
    tr_x, tr_c, val = pack["tr_x"], pack["tr_c"], pack["val"]
    start_plain, _ = ps.load_net(start)
    if hasattr(start_plain, "aug_in"):
        raise SystemExit(f"{start}: aug_in present; D31 trains without augmentation")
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
    opt = torch.optim.Adam(net.parameters(), lr=pd30.FT_LR, betas=pd30.FT_BETAS)
    gen = torch.Generator().manual_seed(pd30.FT_DRAW_SEED)
    rgen = torch.Generator().manual_seed(pd30.FT_DRAW_SEED + prt.ROLLOUT_SEED_OFFSET)
    state = {"update": 0, "seconds": 0.0, "loss_curve": [], "val_curve": [], "draw_sums": [], "trainable_weights": trainable,
             "wandb_id": None}
    resume = folder / "resume.pt"
    resumed = False
    if args.resume and resume.exists():
        saved = torch.load(resume, map_location="cpu", weights_only=False)
        if saved["updates"] != args.updates or saved["base"] != str(base):
            raise SystemExit(f"resume.pt is for base {saved['base']}, {saved['updates']} updates")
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
            wb = wandb.init(entity=pi.WANDB_ENTITY, project=pi.WANDB_PROJECT, job_type="paper1-d31",
                            config={"base": str(base), "start": str(start), "updates": args.updates, "lr": pd30.FT_LR,
                                    "batch": pd30.FT_BATCH, "micro": pd30.FT_MICRO, "ema_std": pd30.FT_EMA_STD,
                                    "pack_paths_sha256": PACK_PATHS_SHA256}, **labels)
            state["wandb_id"] = wb.id
        except Exception as error:
            print(json.dumps({"wandb": f"not logging: {error}"}), flush=True)

    def snapshot(update):
        ema.eval()
        v_none = joint_validation_loss(ema, val)
        v_layout = joint_validation_loss(ema, val, val_maps)
        path = folder / f"ema-{update:06d}.pt"
        torch.save({"code": CODE, "update": update, "start": str(start), "ema_std": pd30.FT_EMA_STD, "two_count_label": True,
                    "ema": pg.stored_form(ema.state_dict())}, path)
        state["val_curve"].append({"update": update, "validation_loss_layout": round(v_layout, 6),
                                   "validation_loss_no_layout": round(v_none, 6), "snapshot": str(path)})
        print(json.dumps(state["val_curve"][-1]), flush=True)
        if wb is not None:
            wb.log({"validation_loss_layout": v_layout, "validation_loss_no_layout": v_none}, step=update)

    def save_resume():
        tmp = folder / "resume.pt.tmp"
        torch.save({"base": str(base), "updates": args.updates, "net": net.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                    "gen": gen.get_state(), "rgen": rgen.get_state(), "state": state}, tmp)
        os.replace(tmp, resume)

    if not resumed:
        net.eval()
        probe, _ = pg.sampling_net(pg.stored_form(ema.state_dict()), start)
        rows_ema, worst_ema = jidentity_rows(start_plain, probe, pack["vx"], pack["vc"], pi.centre_maps(pack["vnames"], CENTRE_MAPS)[0])
        del probe
        _, worst_f32 = jidentity_rows(start_plain, net, pack["vx"], pack["vc"], pi.centre_maps(pack["vnames"], CENTRE_MAPS)[0])
        state["identity_update_0"] = {"rule": "at update 0 the layout network as it is sampled (the EMA in EDM2's stored form, layout "
                                              "input at zero) equals the start as paper1_sample.load_net loads it, with no layout, each "
                                              "scene's own layout and a random layout, the eight pairs and (3, 3), five noise levels: "
                                              "maximum absolute difference 0",
                                      "max_abs_sampled_form": worst_ema, "rows_sampled_form": rows_ema,
                                      "max_abs_float32_training_copy_reported_only": worst_f32, "pass": worst_ema == 0.0}
        print(json.dumps({k: v for k, v in state["identity_update_0"].items() if k != "rows_sampled_form"}), flush=True)
        if not state["identity_update_0"]["pass"]:
            write_json(folder / "identity-failed.json", state["identity_update_0"])
            raise SystemExit("IDENTITY FAILED at update 0")
        snapshot(0)
        v0 = state["val_curve"][0]["validation_loss_no_layout"]
        rec = base_val["kept_validation_loss"]
        state["validation_at_update_0"] = {"no_layout": v0, "recorded_base_validation_json": rec, "relative_difference": abs(v0 - rec) / rec,
                                           "tolerance": TOL_VALIDATION, "pass": abs(v0 - rec) / rec < TOL_VALIDATION}
        print(json.dumps(state["validation_at_update_0"]), flush=True)
        save_resume()
    del start_plain
    torch.cuda.empty_cache()
    begin, seconds_before, stopped_early = time.time(), state["seconds"], False
    upd_log = open(folder / "updates.jsonl", "a")
    loss_sum, loss_n = 0.0, 0
    for update in range(state["update"] + 1, args.updates + 1):
        tick = time.time()
        idx, sigma, noise, _, _ = prt.draw_update(gen, rgen, len(tr_x), pd30.FT_BATCH, "control")
        x0, lay = tr_x[idx].to(DEV), maps[idx]
        count = tr_c[idx].to(DEV)
        sigma, noise = sigma.to(DEV), noise.to(DEV)
        layout = lay.to(DEV) * pdl.keep_mask(noise).to(torch.float32)
        labels = labels6_two(count)
        net.train()
        opt.zero_grad(set_to_none=True)
        total = 0.0
        for chunk in torch.arange(pd30.FT_BATCH, device=DEV).chunk(pd30.FT_MICRO):
            s = sigma[chunk].view(-1, 1, 1, 1)
            with pdl.conditioned(net, layout[chunk]):
                d, logvar = net(x0[chunk] + noise[chunk] * s, s, labels[chunk], return_logvar=True)
            loss = (pi.loss_weight(s) / logvar.exp()) * (d.float() - x0[chunk]) ** 2 + logvar
            loss.sum().mul(1.0 / pd30.FT_BATCH).backward()
            total += float(loss.detach().sum()) / pd30.FT_BATCH
        for p in net.parameters():
            if p.grad is not None:
                torch.nan_to_num(p.grad, nan=0, posinf=0, neginf=0, out=p.grad)
        for grp in opt.param_groups:
            grp["lr"] = pd30.FT_LR
        opt.step()
        beta = float(power_function_beta(std=pd30.FT_EMA_STD, t_next=update * pd30.FT_BATCH, t_delta=pd30.FT_BATCH))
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
    curve = state["val_curve"]
    best = min(curve, key=lambda c: (c["validation_loss_layout"], -c["update"]))
    p = folder / "updates.jsonl"
    secs = [json.loads(ln)["seconds"] for ln in p.read_text().splitlines() if ln] if p.exists() else []
    record = {"code": CODE, "stage": "layout", "updates": state["update"], "seconds": round(state["seconds"], 1),
              "gpu_hours": round(state["seconds"] / 3600, 3), "seconds_per_update_median": round(float(np.median(secs)), 4) if secs else None,
              "device": ps.device_name(), "base": str(base), "start": str(start), "start_sha256": pg.sha(start),
              "recipe": {"from": "paper1_d30.py ft-train (EXP-G-06's fine-tune), without augmentation, on the pack with two counts",
                         "loss": "EDM2Loss with the network's learned uncertainty, P_mean -0.8, P_std 1.6", "batch": pd30.FT_BATCH,
                         "micro_batches": pd30.FT_MICRO, "lr": pd30.FT_LR, "betas": list(pd30.FT_BETAS), "optimiser": "Adam, fresh",
                         "ema_std": pd30.FT_EMA_STD, "ema_count": "images from the fine-tune's start",
                         "draws": "D11's (paper1_rollout_train.draw_update, seed 0)",
                         "layout_left_out": f"first noise value below {pdl.DROP_Z} (paper1_d11_layout.keep_mask)",
                         "layout_input": "Conv2d(2, 128, 3, padding=1) at zero, added to unet.enc['64x64_conv']'s output",
                         "label": "labels6(red, blue), each scene's own pair"},
              "trainable_weights": state.get("trainable_weights"), "data": info,
              "identity_update_0": {k: v for k, v in state.get("identity_update_0", {}).items() if k != "rows_sampled_form"},
              "validation_at_update_0": state.get("validation_at_update_0"),
              "keep_rule": "the EMA snapshot with the lowest loss on the pack's held-out tenth with each scene's own layout, update 0 "
                           "included, ties to the later (EXP-G-06's rule)",
              "kept": best["snapshot"], "kept_update": best["update"], "kept_validation_loss_layout": best["validation_loss_layout"],
              "kept_validation_loss_no_layout": best["validation_loss_no_layout"], "final_snapshot": curve[-1]["snapshot"],
              "sampling": "paper1_g06_joint_layout.load_tuned(<kept>) gives the network as it is sampled; its label is labels6(red, blue)",
              "validation_curve": curve, "loss_curve": state["loss_curve"], "draw_sums_first_100": state["draw_sums"]}
    write_json(folder / "train.json", record)
    print(json.dumps({k: v for k, v in record.items() if k not in ("validation_curve", "loss_curve", "draw_sums_first_100")}), flush=True)
    if wb is not None:
        wb.summary.update({"kept_update": record["kept_update"], "kept_validation_loss_layout": record["kept_validation_loss_layout"]})
        wb.finish()


def cmd_jft_check_start(args):
    """EXP-G-06's check-start on the base's kept snapshot, two counts (see the docstring)."""
    import paper1_g06_joint_layout as pg
    folder = ps.run_dir(args)
    ps.use_edm2(ps.EDM2_DIR)
    base = Path(args.root) / args.base_run
    start, base_val = kept_start(base)
    pack, maps, val_maps, _ = jft_data()
    zero = Path(args.root) / args.zero_run
    t = json.loads((zero / "train.json").read_text())
    start_plain, _ = ps.load_net(start)
    tuned0, _, _ = pg.load_tuned(zero / "ema-000000.pt")
    vmaps1, _ = pi.centre_maps(pack["vnames"], CENTRE_MAPS)
    rows, worst = jidentity_rows(start_plain, tuned0, pack["vx"], pack["vc"], vmaps1)
    v_none = joint_validation_loss(tuned0, pack["val"])
    v_layout = joint_validation_loss(tuned0, pack["val"], val_maps)
    v_start = joint_validation_loss(start_plain, pack["val"])
    recorded = base_val["kept_validation_loss"]
    out = {"base": str(base), "start": str(start),
           "identity": {"rule": "the saved update-0 snapshot as the sampler loads it (paper1_g06_joint_layout.load_tuned) against the start "
                                "as paper1_sample.load_net loads it, no layout, own layout and random layout, the eight pairs and (3, 3), "
                                "five noise levels: maximum absolute difference 0", "rows": rows, "max_abs": worst, "pass": worst == 0.0},
           "validation_update_0": {"layout_network_no_layout": v_none, "layout_network_own_layout": v_layout, "start_as_loaded": v_start,
                                   "recorded_base_validation_json": recorded, "relative_difference_to_recorded": abs(v_none - recorded) / recorded,
                                   "tolerance": TOL_VALIDATION,
                                   "pass": v_none == v_start and v_layout == v_none and abs(v_none - recorded) / recorded < TOL_VALIDATION},
           "zero_run": {"folder": str(zero), "updates": t["updates"], "identity_update_0_pass": t["identity_update_0"]["pass"],
                        "code": t["code"], "pass": t["updates"] == 0 and t["identity_update_0"]["pass"] and t["code"] == CODE},
           "device": ps.device_name()}
    out["all_pass"] = out["identity"]["pass"] and out["validation_update_0"]["pass"] and out["zero_run"]["pass"]
    write_json(folder / "check-start.json", out)
    print(json.dumps({k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if kk != "rows"}) for k, v in out.items()}),
          flush=True)
    if not out["all_pass"]:
        raise SystemExit(1)


# ---------------------------------------------------------------------------------------------------------------------------------------
# (c) the counter


def render_key(name):
    """A pack scene's (P1-ai data.pt set, render index)."""
    import g04_minimum_joint_set as g04
    import paper1_d14 as pd14
    import paper1_mixed_pack as pmp
    r, b = pair_of(name)
    number = int(Path(name).stem)
    if r == b:
        renders, index, _ = g04.source_of(number)
        return pd14.RENDER_SET_NAMES[renders.parent.parent.name], int(index)
    index = number - pmp.NUMBER_BASE - (10 * r + b) * pmp.NUMBER_SPAN
    if not 0 <= index < pmp.NUMBER_SPAN:
        raise SystemExit(f"{name}: number does not decode to a render index of set {r}:{b}")
    return f"mixed-r{r}b{b}", index


def cmd_counter_data(args):
    import paper1_d14 as pd14
    folder = ps.run_dir(args)
    if (folder / "data.pt").exists():
        raise SystemExit(f"{folder}/data.pt exists; never overwrite")
    ident = check_pack()
    paths, _ = listing(PACK)
    data, where = pd14.full_counter_data()
    rows, same, meta = [], 0, []
    for n in paths:
        key = render_key(n)
        if key not in where:
            raise SystemExit(f"{n} ({key}) is not in {pd14.COUNTER_FULL}/data.pt")
        i = where[key]
        rows.append(i)
        same += int(np.array_equal(np.asarray(Image.open(PACK / n).convert("RGB")), data["images"][i].numpy()))
        m = dict(data["meta"][i])
        m.update(name=n, split="test" if m["index"] % 10 == 0 else "val" if m["index"] % 10 == 1 else "train")
        meta.append(m)
    truth = [(len(data["centres"][i][0]), len(data["centres"][i][1])) for i in rows]
    asked = [tuple(data["asked"][i]) for i in rows]
    if any(tuple(a) == HELD_OUT_PAIR for a in asked) or any(a != pair_of(n) for a, n in zip(asked, paths)):
        raise SystemExit("a counter entry's asked pair differs from its pack folder, or is (3, 3)")
    out = {"images": data["images"][rows].clone(), "centres": [data["centres"][i] for i in rows], "asked": [data["asked"][i] for i in rows],
           "meta": meta, "rule": data["rule"] + "; D31's pack scenes only (paper1_d31.py counter-data)"}
    torch.save(out, folder / "data.pt")
    split = {s: sum(m["split"] == s for m in meta) for s in ("train", "val", "test")}
    summary = {"design": CODE, "pack_identity": ident, "scenes": len(rows), "split": split, "pack_picture_equal": same,
               "source": str(pd14.COUNTER_FULL / "data.pt"), "asked_per_pair": per_pair([pair_dir(*a) + "/x" for a in asked]),
               "visible_differs_from_asked": int(sum(t != tuple(a) for t, a in zip(truth, asked)))}
    write_json(folder / "counter-data.json", summary)
    print(json.dumps(summary), flush=True)
    if same != len(rows):
        raise SystemExit(f"{len(rows) - same} pack pictures differ from data.pt's")


def cmd_counter_train(args):
    """paper1_d14.py counter-train unchanged (P1-ai's recipe, epochs set so the updates equal P1-ai's 2,448)."""
    import paper1_d14 as pd14
    pd14.cmd_counter_train(args)
    rec = json.loads((ps.run_dir(args) / "counter-train.json").read_text())
    if rec["full_updates"] != 2448:
        raise SystemExit(f"P1-ai's update count reads {rec['full_updates']}, the design's 2,448")


def cmd_counter_check(args):
    """Reported, deciding nothing: agreement with the visible counts on the pack's own test part, and on P1-ai's held-out (test) renders
    that ask for 3 and 3 (pictures this counter never saw), beside P1-ai's counter."""
    import paper1_best_sampler as pbs
    import paper1_d14 as pd14
    folder = ps.run_dir(args)
    own = torch.load(folder / "data.pt", weights_only=False)
    full, _ = pd14.full_counter_data()
    te = [i for i, m in enumerate(own["meta"]) if m["split"] == "test"]
    t33 = [i for i, (m, a) in enumerate(zip(full["meta"], full["asked"])) if m["split"] == "test" and tuple(a) == HELD_OUT_PAIR]
    out = {"design": CODE, "note": "reported, deciding nothing; truth is the visible objects' count, as P1-ai's check"}
    for label, path in (("d31", folder / "counter.pt"), ("p1ai", pd14.COUNTER_FULL / "counter.pt")):
        c = pbs.LearnedCounter(path)
        out[label] = {"counter": str(path), "threshold": c.thr,
                      "pack_test_part": pbs.agreement(list(zip(*c.counts(own["images"][te].float() / 255.0))),
                                                      pbs.true_counts([own["centres"][i] for i in te])),
                      "p1ai_test_renders_asking_3_and_3": pbs.agreement(list(zip(*c.counts(full["images"][t33].float() / 255.0))),
                                                                        pbs.true_counts([full["centres"][i] for i in t33]))}
    write_json(folder / "counter-check.json", out)
    print(json.dumps(out, indent=1), flush=True)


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
        return p

    def wandb_flags(p):
        p.add_argument("--no-wandb", dest="wandb", action="store_false")
        for f in ("--wandb-title", "--wandb-notes", "--wandb-tags", "--wandb-group"):
            p.add_argument(f, default=None)

    p = sub.add_parser("identity")
    p.add_argument("--out", default=None)
    common(sub.add_parser("selftest"))
    common(sub.add_parser("pack"))
    p = common(sub.add_parser("corr-train"), nets=True)
    wandb_flags(p)
    p.add_argument("--seed", type=int, default=CORR_SEED)
    p.add_argument("--updates", type=int, default=CORR_UPDATES)
    p.add_argument("--val-every", type=int, default=CORR_VAL_EVERY)
    p.add_argument("--patience", type=int, default=CORR_PATIENCE)
    p.add_argument("--micro-batches", default="auto")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--stop-at", type=int, default=None)
    p.add_argument("--part-hours", type=float, default=None)
    p = common(sub.add_parser("corr-split-check"), nets=True)
    p.add_argument("--micro", type=int, default=2)
    p.add_argument("--cpu", action="store_true")
    p = common(sub.add_parser("corr-first-update"), nets=True)
    p.add_argument("--recipe-zero", required=True, help="paper1_twocount_centre.py train's 0-update run on the pack, under --root")
    common(sub.add_parser("joint-pack"))
    p = common(sub.add_parser("joint-validate"))
    wandb_flags(p)
    p = common(sub.add_parser("jft-train"))
    wandb_flags(p)
    p.add_argument("--base-run", required=True)
    p.add_argument("--updates", type=int, default=JFT_UPDATES)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--part-hours", type=float, default=None)
    p.add_argument("--stop-at", type=int, default=None)
    p.add_argument("--snap-every", type=int, default=1000)
    p.add_argument("--no-gate", action="store_true", help="checks only: train without a check-start.json")
    p = common(sub.add_parser("jft-check-start"))
    p.add_argument("--base-run", required=True)
    p.add_argument("--zero-run", required=True)
    for name in ("counter-data", "counter-train", "counter-check"):
        common(sub.add_parser(name))
    return ap


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "corr-ft-train":
        return cmd_corr_ft_train(argv[1:])
    if argv and argv[0] == "corr-ft-check-start":
        return cmd_corr_ft_check_start(argv[1:])
    if argv and argv[0] == "base-train":
        return cmd_base_train(argv[1:])
    args = build_parser().parse_args(argv)
    {"identity": cmd_identity, "selftest": cmd_selftest, "pack": cmd_pack, "corr-train": cmd_corr_train,
     "corr-split-check": cmd_corr_split_check, "corr-first-update": cmd_corr_first_update, "joint-pack": cmd_joint_pack,
     "joint-validate": cmd_joint_validate, "jft-train": cmd_jft_train, "jft-check-start": cmd_jft_check_start,
     "counter-data": cmd_counter_data, "counter-train": cmd_counter_train, "counter-check": cmd_counter_check}[args.cmd](args)


if __name__ == "__main__":
    main()
