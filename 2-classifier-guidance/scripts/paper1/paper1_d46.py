#!/usr/bin/env python3
"""Paper 1, design D46: CelebA, smiling male held out (artifacts/notes/paper-1-investigation/review-experiment-designs.md, section
"D46: CelebA, smiling male held out", line 2669, commit db150dd2, under the heading "2026-12-07 08:50 UTC: CoInD's held-out CelebA
and Shapes3D splits, beside D44 and D45"; the owner's yes in commit 497c21d7, the joint-model baseline included). The bars, the
identity and the prediction are the design's and are copied into the constants below before any number is read. This file writes
numbers and the comparisons against those bars, not a verdict.

The data is paper1_d46_data.py's (paper1-d46-data/): seen-train.npz is CelebA's official training split minus every smiling male
(135,511 faces at 64 x 64), heldout-real.npz the 6,539 smiling males of the valid and test splits, train.npz the whole training split.

The systems, every one trained on seen-train only (choices 1 to 7 below were left open by the design and accepted by the supervisor
on 2026-12-07 before any training):
  smile    an EDM2 expert told smiling or not (EDM2's one-hot class label of 2: index 1 smiling)
  male     an EDM2 expert told male or not (one-hot of 2: index 1 male)
  uncond   an unconditioned EDM2 model (--cond=False)
  plain sum   D_smile + D_male - D_uncond (deciding nothing)
  correction  D_smile + D_male - D_uncond + delta, delta told both attributes, no layout, no region repair
  joint    one EDM2 network told both attributes through separate embeddings: its label is four numbers, smiling's one-hot of 2 then
           male's one-hot of 2 (EDM2 reads a two-dimensional float label as a label vector, and its label layer is linear, so the
           embedding is the sum of one embedding per attribute, as P1-p's six-number label)

Choice 1, the four EDM2 networks: the CLEVR experts' recipe (p1bb_expert.sbatch; D5): train_edm2.py through
  method_search/edm2_scaled_ramp.py, preset edm2-img64-xs, 2,000,896 images, batch 256 accumulated from passes of 32 on a 12 GB
  card, seed 20261124, the learning-rate ramp scaled to the run's length (M7_NIMG = 2,000,896), training state every 250,880
  images, the final 0.100 EMA snapshot (network-snapshot-0002000-0.100.pkl). The joint model has the same length.
Choice 2, the correction: Method A's delta (paper1_interaction.InteractionNet's layers) at width 192, no centre head, its
  conditioning reading the four-number attribute label in place of the count; inputs c_in x, D_smile, D_male, D_uncond; EDM2's
  loss with the learned uncertainty, sigma from the experts' preset; batch 64 (2 chunks on a 12 GB card), Adam 2e-4, betas (0.9,
  0.99), seed 0, 16,000 updates (D5's protocol budget). Judged at its final checkpoint (correction-final.pt); the validation curve
  and the lowest-validation checkpoint (correction-best.pt) are recorded beside it.
Choice 3, validation: the first 1,000 faces in row order of the official valid split that are not smiling males, 4 fixed noise
  draws each (seed 12345), loss lambda(sigma) (D - x0)^2 averaged over every element.
Choice 4, the classifier (the decision read's scorer): a ResNet-18 from scratch (3 x 3 first convolution, no max pool), two
  outputs (male, smiling), on the whole official training split (smiling males included, as CoInD's is trained on full support,
  pp. 23 to 24), the four male-by-smiling groups equally likely in every batch, random left-right flip, AdamW 1e-3 with weight decay
  1e-4 and one-cycle to 2e-3, 4 epochs of 256 (raw/celeba/code/classifier.py's recipe with smiling in place of blond), seed 46.
Choice 5, copying share: a generated face is a near-copy when the root-mean-square pixel distance (0 to 1 scale, 64 x 64 x 3) to its
  nearest seen-train face is below the smallest such distance among the 6,539 real held-out smiling males (D5b's measure, with
  this design's real held-out set as the reference). Share = near-copies / 10,000.
Choice 6, FID: pytorch-fid's Inception (pt_inception-2015-12-05-6726825d.pth, already on /datasets; the network's FID blocks are
  written out below because the package is not installed), pool features of 2,048, 10,000 generated against the 6,539 real
  smiling males; a real-against-real reference (valid's 3,445 against test's 3,094) is reported beside it.
Choice 7, sampling: seeds 0 to 9,999 for every system, EDM2's 32-step Heun (paper1_sample.heun) from paper1_sample.starting_noise;
  the bootstrap interval is paired by seed.

Subcommands (outputs under /datasets/mmolefe/poe_repair_min/paper1/<run>/; nothing is overwritten):
  selftest        CPU: the bars as registered; delta starts at exactly 0 and the corrected denoiser's arithmetic is the plain sum's
  pack            the four EDM2 dataset zips from seen-train.npz (each face's PNG bytes encoded once and written to all four)
  pack-check      each zip through EDM2's own dataset class: 135,511 faces, every label equal to the arrays', every picture of the
                  smile zip decoded equal to the array, the four zips' pictures byte-equal
  edm2-smoke      two deterministic smoke runs of 4,096 images on the smile zip, one straight, one stopped at 2,048 by EDM2's slice
                  and resumed; their final training states within RESUME_TOL
  edm2-train      one EDM2 network (--which), or one part of it; --must-finish exits 1 unless the final snapshot exists
  classifier-train | scorer-check   the scorer and its check on the real held-out smiling males
  corr-check      with the trained experts: delta's start identity, the 2-chunk split on the CPU, a 40-update smoke straight against
                  one stopped at 20 and resumed, and the zero-delta identity in the sampler at 8 seeds with the untrained delta
  corr-train      the correction, or one part of it (resume.pt every 500 updates)
  identity        the design's identity with the trained correction: --zero-delta against the plain sum, 8 seeds, pixels equal
  sample          one system (--system plainsum | correction | joint) at seeds 0 to 9,999, resumable by batch
  read            CS, the bootstrap, FID, copying share, the bars' comparisons; d46-read.json, table.md, sample sheets
"""
import argparse
import hashlib
import io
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
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paper1_sample as ps  # noqa: E402
import paper1_interaction as pi  # noqa: E402

DEV = ps.DEV
ROOT = ps.PAPER1_ROOT
DATA = ROOT / "paper1-d46-data"
CHECKS = "paper1-d46-checks"                  # the checks job before any training
PACKS = ROOT / CHECKS / "packs"
CLASSIFIER = f"{CHECKS}/classifier"
IDENTITY_DIR = ROOT / "paper1-d46-sample-correction" / "identity-check"
RAMP_SCRIPT = HERE.parent / "method_search" / "edm2_scaled_ramp.py"
SMOKE_SCRIPT = HERE / "paper1_d30_edm2_train.py"
FID_WEIGHTS = Path("/datasets/mmolefe/poe_repair_min/loop-12/weights/pt_inception-2015-12-05-6726825d.pth")

# ---------------------------------------------------------------------------------------------------------------------------------------
# The design's reads and bars, copied before any number is read:
#   "CS (decision read): a ResNet-18 with a male head and a smiling head trained on the full training split ... Scorer check, before
#    any generated image is read: on the real held-out smiling males, both heads right on at least 0.85."
#   "Bars. The correction against the joint model on CS, with a 95 percent bootstrap interval over samples. Supports the correction:
#    ahead by at least 0.05 with the interval above 0, and FID no more than 10 percent above the joint model's. Against: the joint
#    model ahead by at least 0.05. Null: otherwise. A system with copying share above 0.10 cannot carry the claim (the D14 and D30
#    rule)."
#   "Identity. The correction's output at zero reproduces the plain sum's samples exactly at 8 seeds."
SAMPLES = 10000
SEEDS = list(range(SAMPLES))                  # choice 7
SCORER_BAR = 0.85                             # share of real held-out smiling males with both heads right
BAR_MARGIN = 0.05                             # CS(correction) - CS(joint)
BAR_CI = 0.95
BAR_FID_RATIO = 1.10                          # FID(correction) at most 1.10 x FID(joint)
COPY_BAR = 0.10                               # copying share above this cannot carry the claim
IDENTITY_SEEDS = list(range(8))
BOOTSTRAP_RESAMPLES = 10000
BOOTSTRAP_SEED = 46
PREDICTION = {"plainsum_cs": 0.10, "correction_cs": 0.15, "joint_cs": 0.08,
              "surprise": "the correction above 0.30: then the correction undoes a confound it never saw broken"}

# ---------------------------------------------------------------------------------------------------------------------------------------
# Choice 1: the EDM2 recipe (p1bb_expert.sbatch's numbers)
PRESET = "edm2-img64-xs"
NIMG = 2000896
BATCH = 256
BATCH_GPU = 32                                # D5's joint runs: 64 per pass ran out of memory on a 3060 (job 100609)
STATUS = 50176
CHECKPOINT = 250880
EDM2_SEED = 20261124
FINAL_KIMG = NIMG // 1000
WHICH = ("smile", "male", "uncond", "joint")
COND = {"smile": True, "male": True, "uncond": False, "joint": True}
LABEL_DIM = {"smile": 2, "male": 2, "uncond": 0, "joint": 4}
SMOKE_IMAGES, SMOKE_SLICE, SMOKE_CHECKPOINT = 4096, 2048, 1024
RESUME_TOL = 1e-3                             # D5's, relative L2 of the final weights

# Choice 2: the correction
CORR_WIDTH = 192
CORR_BATCH = 64
CORR_MICRO = 2
CORR_LR = 2e-4
CORR_SEED = 0
CORR_UPDATES = 16000
CORR_VAL_EVERY = 250
CORR_SAVE_EVERY = 500
SPLIT_TOL_GRAD = 1e-4                         # D5's corr-split-compare tolerance (CPU split against CPU unsplit)
# Choice 3
VAL_FACES = 1000
# Choice 4
CLS_EPOCHS, CLS_BATCH, CLS_SEED = 4, 256, 46
SAMPLE_BATCH = 125                            # 10,000 seeds in 80 batches


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def write_json(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1) + "\n")
    os.replace(tmp, path)


def run_dir(run):
    p = ROOT / run
    p.mkdir(parents=True, exist_ok=True)
    return p


def rel(a, b):
    return float((a - b).norm() / b.norm()) if float(b.norm()) > 0 else float((a - b).norm())


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


# ---------------------------------------------------------------------------------------------------------------------------------------
# Labels


def expert_label(which, on, n):
    """EDM2's one-hot of 2 for the smile or male expert: index 1 when the attribute is asked for."""
    return F.one_hot(torch.full((n,), int(bool(on)), device=DEV), 2).float()


def attr_vector(smiling, male):
    """(n,) booleans to the four-number label: smiling's one-hot of 2, then male's (the joint model's label and delta's input)."""
    s, m = torch.as_tensor(smiling).long(), torch.as_tensor(male).long()
    return torch.cat([F.one_hot(s, 2), F.one_hot(m, 2)], 1).float()


def zip_label(which, smiling, male):
    if which == "smile":
        return int(smiling)
    if which == "male":
        return int(male)
    if which == "joint":
        return [float(1 - smiling), float(smiling), float(1 - male), float(male)]
    return None


# ---------------------------------------------------------------------------------------------------------------------------------------
# selftest


def cmd_selftest(args):
    folder = run_dir(args.run)
    assert (SCORER_BAR, BAR_MARGIN, BAR_CI, BAR_FID_RATIO, COPY_BAR, len(IDENTITY_SEEDS), SAMPLES) == (0.85, 0.05, 0.95, 1.10, 0.10, 8, 10000)
    torch.manual_seed(CORR_SEED)
    model = Correction(CORR_WIDTH)
    x = torch.randn(4, 3, 64, 64)
    sig = torch.tensor([0.01, 0.5, 3.0, 60.0])
    a = attr_vector(torch.tensor([1, 1, 0, 0]), torch.tensor([1, 0, 1, 0]))
    ds, dm, du = (torch.randn(4, 3, 64, 64) for _ in range(3))
    out = model(x, sig, a, ds, dm, du)
    zero = float(out.abs().max())
    plain = pi.combined(ds, dm, du)
    same = bool(torch.equal(pi.combined(ds, dm, du, out, 1.0), plain)) and bool(torch.equal(pi.combined(ds, dm, du, out * 7, 0.0), plain))
    labels = attr_vector(torch.tensor([True, False]), torch.tensor([False, True])).tolist()
    fnet = fid_inception()
    feats = fid_features(fnet, np.zeros((2, 64, 64, 3), np.uint8))
    rec = {"fid_network_loaded_strict": True, "fid_feature_shape": list(feats.shape), "delta_at_start_max_abs": zero, "corrected_equals_plain_at_start_and_at_zero": same,
           "attr_vector_examples": labels, "weights": pi.weight_count(model), "passed": zero == 0.0 and same and list(feats.shape) == [2, 2048]
           and labels == [[0, 1, 1, 0], [1, 0, 0, 1]]}
    write_json(folder / "selftest.json", rec)
    print(json.dumps(rec), flush=True)
    if not rec["passed"]:
        raise SystemExit(1)


# ---------------------------------------------------------------------------------------------------------------------------------------
# The correction network


class Correction(pi.InteractionNet):
    """Method A's delta with its conditioning reading the four-number attribute label (smiling's one-hot, then male's) in place of the
    count's one-hot of 3. Every other layer is InteractionNet's at the same width, built in the same order; the last convolution
    starts at zero, so delta starts at exactly 0."""

    def __init__(self, width=CORR_WIDTH):
        super().__init__(width)
        self.cond = nn.Sequential(nn.Linear(pi.FOURIER + 4, pi.EMB), nn.SiLU(), nn.Linear(pi.EMB, pi.EMB), nn.SiLU())

    def raw(self, x, sigma, attrs, d_s, d_m, d_u):
        s4 = sigma.float().view(-1, 1, 1, 1)
        e = self.cond(torch.cat([pi.fourier(sigma.float()), attrs.float()], 1))
        h = self.conv_in(torch.cat([pi.c_in(s4) * x.float(), d_s.float(), d_m.float(), d_u.float()], 1))
        for blk in self.enc:
            h = blk(h, e)
        skip = h
        h = F.avg_pool2d(h, 2)
        for blk in self.mid:
            h = blk(h, e)
        h = torch.cat([F.interpolate(h, scale_factor=2, mode="nearest"), skip], 1)
        for blk in self.dec:
            h = blk(h, e)
        return self.conv_out(h)


def load_correction(path):
    ckpt = torch.load(path, map_location="cpu")
    model = Correction(ckpt["width"])
    model.load_state_dict(ckpt["delta"])
    return model.to(DEV).eval().requires_grad_(False), {k: v for k, v in ckpt.items() if k != "delta"}


def expert_paths():
    return {w: ROOT / f"paper1-d46-{w}" / "edm2" / f"network-snapshot-{FINAL_KIMG:07d}-0.100.pkl" for w in WHICH}


def load_experts():
    ps.use_edm2(ps.EDM2_DIR)
    paths = expert_paths()
    loaded = {}
    for w in ("smile", "male", "uncond"):
        if not paths[w].is_file():
            raise SystemExit(f"no final snapshot at {paths[w]}")
        loaded[w] = ps.load_net(paths[w])
    return {w: n for w, (n, _) in loaded.items()}, loaded["smile"][1]


def expert_guesses(nets, x, sigma, smiling, male):
    """D_smile told `smiling`, D_male told `male` (each an (n,) boolean tensor), D_uncond told nothing."""
    ls = F.one_hot(smiling.long().to(x.device), 2).float()
    lm = F.one_hot(male.long().to(x.device), 2).float()
    return nets["smile"](x, sigma, ls), nets["male"](x, sigma, lm), nets["uncond"](x, sigma, None)


def corr_loss(nets, model, x0, smiling, male, sigma, noise):
    s4 = sigma.view(-1, 1, 1, 1)
    xt = x0 + s4 * noise
    with torch.no_grad():
        d_s, d_m, d_u = expert_guesses(nets, xt, sigma, smiling, male)
    d_new = pi.combined(d_s, d_m, d_u, model(xt, sigma, attr_vector(smiling, male).to(xt.device), d_s, d_m, d_u))
    logvar = model.logvar(sigma)
    return ((pi.loss_weight(s4) / logvar.exp()) * (d_new - x0) ** 2 + logvar).mean()


def to_float(images_uint8):
    """uint8 (n, 64, 64, 3) to EDM2's encoded picture (n, 3, 64, 64) on -1 to 1 (StandardRGBEncoder: x / 127.5 - 1)."""
    return torch.as_tensor(images_uint8).permute(0, 3, 1, 2).float() / 127.5 - 1


def validation_set():
    v = np.load(DATA / "valid.npz")
    keep = np.flatnonzero(~(v["smiling"] & v["male"]))[:VAL_FACES]
    x0 = to_float(v["images"][keep])
    s = torch.from_numpy(v["smiling"][keep])
    m = torch.from_numpy(v["male"][keep])
    gen = torch.Generator().manual_seed(pi.VAL_SEED)
    x0 = x0.repeat(pi.VAL_DRAWS, 1, 1, 1)
    sigma = pi.draw_sigma(len(x0), gen)
    noise = torch.randn(x0.shape, generator=gen)
    return x0, s.repeat(pi.VAL_DRAWS), m.repeat(pi.VAL_DRAWS), sigma, noise, keep.tolist()


@torch.no_grad()
def validation_loss(nets, model, val, batch=128):
    x0, s, m, sigma, noise, _ = val
    total, n = 0.0, 0
    for i in range(0, len(x0), batch):
        xb, sb = x0[i:i + batch].to(DEV), sigma[i:i + batch].to(DEV)
        xt = xb + sb.view(-1, 1, 1, 1) * noise[i:i + batch].to(DEV)
        d_s, d_m, d_u = expert_guesses(nets, xt, sb, s[i:i + batch], m[i:i + batch])
        d_new = pi.combined(d_s, d_m, d_u, model(xt, sb, attr_vector(s[i:i + batch], m[i:i + batch]).to(DEV), d_s, d_m, d_u))
        total += float((pi.loss_weight(sb.view(-1, 1, 1, 1)) * (d_new - xb) ** 2).sum())
        n += xb.numel()
    return total / max(1, n)


def save_corr(path, model, update, val, settings):
    tmp = Path(str(path) + ".tmp")
    torch.save({"delta": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, "width": model.width,
                "update": update, "validation_loss": val, "settings": settings}, tmp)
    os.replace(tmp, path)


def cmd_corr_train(args):
    folder = run_dir(args.run)
    final = folder / "correction-final.pt"
    if (folder / "train.json").exists() and final.exists():
        print(json.dumps({"finished": str(folder / "train.json"), "note": "already trained; nothing run"}), flush=True)
        return
    begin_process = time.time()
    seen = np.load(DATA / "seen-train.npz")
    tr_x = torch.from_numpy(seen["images"])                  # uint8, converted per batch
    tr_s, tr_m = torch.from_numpy(seen["smiling"]), torch.from_numpy(seen["male"])
    if bool((tr_s & tr_m).any()):
        raise SystemExit("seen-train holds a smiling male")
    val = validation_set()
    nets, _ = load_experts()
    settings = {"design": "D46", "width": CORR_WIDTH, "batch": CORR_BATCH, "micro_batches": args.micro_batches, "lr": CORR_LR,
                "betas": list(pi.BETAS), "seed": CORR_SEED, "updates": args.updates, "val_every": args.val_every,
                "validation_faces": VAL_FACES, "validation_draws": pi.VAL_DRAWS, "validation_seed": pi.VAL_SEED,
                "P_mean": pi.P_MEAN, "P_std": pi.P_STD, "train_faces": int(len(tr_x)),
                "experts": {w: str(p) for w, p in expert_paths().items() if w != "joint"},
                "judged": "correction-final.pt (the last update); correction-best.pt keeps the lowest validation loss"}
    torch.manual_seed(CORR_SEED)
    model = Correction(CORR_WIDTH).to(DEV).train()
    opt = torch.optim.Adam(model.parameters(), lr=CORR_LR, betas=pi.BETAS)
    gen = torch.Generator().manual_seed(CORR_SEED)
    state = {"update": 0, "val_curve": [], "best": {"update": None, "validation_loss": math.inf}, "loss_curve": [],
             "seconds": 0.0, "parts": 0, "draw_log": []}
    resume = folder / "resume.pt"
    if args.resume and resume.exists():
        r = torch.load(resume, map_location="cpu", weights_only=False)
        model.load_state_dict(r["delta"])
        opt.load_state_dict(r["opt"])
        gen.set_state(r["gen"])
        state = r["state"]
        print(json.dumps({"resumed_at": state["update"]}), flush=True)
    state["parts"] += 1
    settings["weights"] = pi.weight_count(model)
    print(json.dumps(settings), flush=True)
    wb = None
    if args.wandb:
        try:
            import wandb
            wb = wandb.init(entity=pi.WANDB_ENTITY, project=pi.WANDB_PROJECT, job_type="paper1-d46-correction", name=args.run,
                            group="D46", tags=["D46", "paper1", "celeba", "batch-3060"], config=settings, resume="allow",
                            id=re.sub(r"[^a-z0-9]", "", args.run.lower())[:60])
        except Exception as error:
            print(json.dumps({"wandb": f"not logging: {error}"}), flush=True)

    def validate(update):
        model.eval()
        v = validation_loss(nets, model, val)
        model.train()
        state["val_curve"].append({"update": update, "validation_loss": round(v, 6)})
        if v < state["best"]["validation_loss"]:
            state["best"] = {"update": update, "validation_loss": v}
            save_corr(folder / "correction-best.pt", model, update, v, settings)
        print(json.dumps({"update": update, "validation_loss": round(v, 6), "best_update": state["best"]["update"]}), flush=True)
        if wb is not None:
            wb.log({"validation_loss": v}, step=update)

    def save_resume():
        tmp = folder / "resume.pt.tmp"
        torch.save({"delta": model.state_dict(), "opt": opt.state_dict(), "gen": gen.get_state(), "state": state}, tmp)
        os.replace(tmp, resume)

    if state["update"] == 0:
        validate(0)                                          # delta is 0: the plain sum's own validation loss
    t0, block = time.time(), []
    while state["update"] < args.updates:
        update = state["update"] + 1
        idx = torch.randint(len(tr_x), (CORR_BATCH,), generator=gen)
        sigma = pi.draw_sigma(CORR_BATCH, gen)
        noise = torch.randn((CORR_BATCH, 3, 64, 64), generator=gen)
        if update <= 40:
            state["draw_log"].append({"update": update, "idx_sum": int(idx.sum()), "sigma_sum": round(float(sigma.sum()), 6)})
        opt.zero_grad(set_to_none=True)
        total = 0.0
        for c in torch.arange(CORR_BATCH).chunk(args.micro_batches):
            loss = corr_loss(nets, model, to_float(tr_x[idx[c]]).to(DEV), tr_s[idx[c]], tr_m[idx[c]], sigma[c].to(DEV), noise[c].to(DEV))
            (loss * len(c) / CORR_BATCH).backward()
            total += float(loss.detach()) * len(c) / CORR_BATCH
        opt.step()
        state["update"] = update
        block.append(total)
        if update % pi.LOSS_CURVE_EVERY == 0:
            state["loss_curve"].append({"update": update, "loss": round(float(np.mean(block)), 6)})
            if wb is not None:
                wb.log({"train_loss": float(np.mean(block))}, step=update)
            block = []
        if update % args.val_every == 0 or update == args.updates:
            validate(update)
        stop_here = args.stop_at and update == args.stop_at
        part_over = args.part_hours and time.time() - begin_process > args.part_hours * 3600 and update < args.updates
        if update % CORR_SAVE_EVERY == 0 or stop_here or part_over or update == args.updates:
            state["seconds"] += time.time() - t0
            t0 = time.time()
            save_resume()
        if stop_here or part_over:
            print(json.dumps({"stopped_at": update, "reason": "--stop-at" if stop_here else f"--part-hours {args.part_hours}"}), flush=True)
            if args.must_finish:
                raise SystemExit(1)
            return
    save_corr(final, model, state["update"], state["val_curve"][-1]["validation_loss"], settings)
    write_json(folder / "train.json", {**settings, "updates_done": state["update"], "seconds": round(state["seconds"], 1),
                                       "parts": state["parts"], "validation_curve": state["val_curve"], "best": state["best"],
                                       "loss_curve": state["loss_curve"], "draw_log": state["draw_log"],
                                       "device": ps.device_name(), "finished": now()})
    print(json.dumps({"finished": str(final), "updates": state["update"], "best": state["best"]}), flush=True)
    if wb is not None:
        wb.finish()


# ---------------------------------------------------------------------------------------------------------------------------------------
# corr-check: before the correction trains, with the trained experts


def cmd_corr_check(args):
    folder = run_dir(args.run)
    out = {}
    nets, encoder = load_experts()
    seen = np.load(DATA / "seen-train.npz")
    seen_imgs, seen_s, seen_m = seen["images"], seen["smiling"], seen["male"]   # each read once
    g = torch.Generator().manual_seed(7)
    idx = torch.randint(len(seen_imgs), (8,), generator=g)
    x0 = to_float(seen_imgs[idx.numpy()]).to(DEV)
    s, m = torch.from_numpy(seen_s[idx.numpy()]), torch.from_numpy(seen_m[idx.numpy()])
    # 1. start identity on the GPU at five noise levels
    torch.manual_seed(CORR_SEED)
    model = Correction(CORR_WIDTH).to(DEV).eval()
    worst = 0.0
    with torch.no_grad():
        for sig in (0.01, 0.3, 1.5, 8.0, 80.0):
            sv = torch.full((8,), sig, device=DEV)
            xt = x0 + sig * torch.randn(x0.shape, generator=g).to(DEV)
            d_s, d_m, d_u = expert_guesses(nets, xt, sv, s, m)
            d = pi.combined(d_s, d_m, d_u, model(xt, sv, attr_vector(s, m).to(DEV), d_s, d_m, d_u))
            worst = max(worst, float((d - pi.combined(d_s, d_m, d_u)).abs().max()))
    out["start_identity"] = {"max_abs_difference": worst, "passed": worst == 0.0}
    # 2. the split, on the CPU in float32: update 1's gradient on 8 faces unsplit and as 2 chunks
    cpu_nets = {w: n.to("cpu") for w, n in nets.items()}
    grads = {}
    for chunks in (1, 2):
        torch.manual_seed(CORR_SEED)
        cm = Correction(CORR_WIDTH).train()
        nn.init.normal_(cm.conv_out.weight, std=1e-3)       # a non-zero output layer, so every layer has a gradient
        gg = torch.Generator().manual_seed(11)
        sig, nz = pi.draw_sigma(8, gg), torch.randn((8, 3, 64, 64), generator=gg)
        total = 0.0
        for c in torch.arange(8).chunk(chunks):
            loss = corr_loss_device(cpu_nets, cm, x0.cpu()[c], s[c], m[c], sig[c], nz[c])
            (loss * len(c) / 8).backward()
            total += float(loss.detach()) * len(c) / 8
        grads[chunks] = (total, torch.cat([p.grad.flatten().double() for p in cm.parameters() if p.grad is not None]))
    r = rel(grads[2][1], grads[1][1])
    out["split_cpu"] = {"relative_gradient_difference": r, "loss_difference": abs(grads[2][0] - grads[1][0]),
                        "rule": f"pass: below {SPLIT_TOL_GRAD}", "passed": r < SPLIT_TOL_GRAD}
    for w in nets:
        nets[w].to(DEV)
    write_json(folder / "corr-check.json", out)
    # 3. the zero-delta identity in the sampler at 8 seeds, untrained delta
    torch.manual_seed(CORR_SEED)
    model = Correction(CORR_WIDTH).to(DEV).eval().requires_grad_(False)
    out["sampler_identity_untrained"] = identity_compare(nets, encoder, model, folder / "identity-untrained")
    write_json(folder / "corr-check.json", out)
    print(json.dumps(out, indent=1), flush=True)
    if not all(v["passed"] for v in out.values()):
        raise SystemExit(1)


def corr_loss_device(nets, model, x0, smiling, male, sigma, noise):
    """corr_loss on whatever device x0 is on (the CPU split check)."""
    s4 = sigma.view(-1, 1, 1, 1)
    xt = x0 + s4 * noise
    with torch.no_grad():
        ls, lm = F.one_hot(smiling.long(), 2).float(), F.one_hot(male.long(), 2).float()
        d_s, d_m, d_u = nets["smile"](xt, sigma, ls), nets["male"](xt, sigma, lm), nets["uncond"](xt, sigma, None)
    d_new = pi.combined(d_s, d_m, d_u, model(xt, sigma, attr_vector(smiling, male), d_s, d_m, d_u))
    logvar = model.logvar(sigma)
    return ((pi.loss_weight(s4) / logvar.exp()) * (d_new - x0) ** 2 + logvar).mean()


def cmd_corr_compare(args):
    """A straight 40-update smoke run (a) against one stopped at 20 and resumed (b): equal draws, weights within RESUME_TOL."""
    folder = run_dir(args.run)
    a, b = ROOT / args.a, ROOT / args.b
    ta, tb = (json.loads((x / "train.json").read_text()) for x in (a, b))
    wa, wb_ = (torch.load(x / "correction-final.pt", map_location="cpu")["delta"] for x in (a, b))
    fa = torch.cat([v.flatten().double() for v in wa.values()])
    fb = torch.cat([v.flatten().double() for v in wb_.values()])
    out = {"a": str(a), "b": str(b), "parts": [ta["parts"], tb["parts"]], "draws_equal": ta["draw_log"] == tb["draw_log"],
           "relative_weight_difference": rel(fb, fa), "rule": f"pass: b in two parts, draws equal, weights within {RESUME_TOL}"}
    out["passed"] = bool(tb["parts"] == 2 and out["draws_equal"] and out["relative_weight_difference"] < RESUME_TOL)
    write_json(folder / "corr-resume-check.json", out)
    print(json.dumps(out, indent=1), flush=True)
    if not out["passed"]:
        raise SystemExit(1)


# ---------------------------------------------------------------------------------------------------------------------------------------
# Sampling


def denoiser(system, nets, model=None, zero_delta=False):
    on = torch.ones(1, dtype=torch.bool)

    if system == "joint":
        net = nets["joint"]

        def denoise(x, s, step, second=False):
            n = len(x)
            return net(x, s.expand(n), attr_vector(on.expand(n), on.expand(n)).to(DEV)).float()
        return denoise

    def denoise(x, s, step, second=False):
        n = len(x)
        sv = s.expand(n)
        d_s, d_m, d_u = expert_guesses(nets, x, sv, on.expand(n), on.expand(n))
        if system == "plainsum":
            return pi.combined(d_s, d_m, d_u)
        return pi.combined(d_s, d_m, d_u, model(x, sv, attr_vector(on.expand(n), on.expand(n)).to(DEV), d_s, d_m, d_u),
                           0.0 if zero_delta else 1.0)
    return denoise


@torch.no_grad()
def draw(denoise, encoder, seeds):
    x, _ = ps.starting_noise(seeds)
    return ps.to_uint8(encoder, ps.heun(denoise, x, ps.sigmas()))


@torch.no_grad()
def identity_compare(nets, encoder, model, folder):
    """The plain sum and the correction times 0 at the 8 identity seeds, one batch each, pixels compared."""
    a = draw(denoiser("plainsum", nets), encoder, IDENTITY_SEEDS)
    b = draw(denoiser("correction", nets, model, zero_delta=True), encoder, IDENTITY_SEEDS)
    ps.save(a, Path(folder) / "plainsum", IDENTITY_SEEDS)
    ps.save(b, Path(folder) / "correction-zero", IDENTITY_SEEDS)
    eq = [bool(np.array_equal(x, y)) for x, y in zip(a, b)]
    return {"seeds": IDENTITY_SEEDS, "pictures_equal": int(sum(eq)), "max_abs_pixel_difference":
            int(np.abs(a.astype(int) - b.astype(int)).max()), "passed": all(eq)}


def cmd_identity(args):
    folder = run_dir(args.run)
    if folder != IDENTITY_DIR:
        raise SystemExit(f"the identity lives at {IDENTITY_DIR}")
    target = folder / "identity.json"
    if target.exists() and json.loads(target.read_text()).get("passed"):
        print(json.dumps({"exists": str(target), "note": "passed earlier; kept"}), flush=True)
        return
    nets, encoder = load_experts()
    model, rec = load_correction(ROOT / args.correction / "correction-final.pt")
    out = {"correction": str(ROOT / args.correction / "correction-final.pt"), "update": rec["update"],
           **identity_compare(nets, encoder, model, folder / "identity")}
    write_json(target, out)
    print(json.dumps(out), flush=True)
    if not out["passed"]:
        raise SystemExit(1)


def cmd_sample(args):
    folder = run_dir(args.run)
    pics = folder / "pictures"
    if args.system == "joint":
        ps.use_edm2(ps.EDM2_DIR)
        path = expert_paths()["joint"]
        if not path.is_file():
            raise SystemExit(f"no final snapshot at {path}")
        net, encoder = ps.load_net(path)
        nets, model, source = {"joint": net}, None, {"joint": str(path)}
    else:
        nets, encoder = load_experts()
        source = {w: str(p) for w, p in expert_paths().items() if w != "joint"}
        model = None
        if args.system == "correction":
            if not (IDENTITY_DIR / "identity.json").exists() or not json.loads((IDENTITY_DIR / "identity.json").read_text())["passed"]:
                raise SystemExit(f"the identity has not passed ({IDENTITY_DIR / 'identity.json'})")
            path = ROOT / args.correction / "correction-final.pt"
            model, _ = load_correction(path)
            source["correction"] = str(path)
    den = denoiser(args.system, nets, model)
    begin, done = time.time(), 0
    for i in range(0, len(SEEDS), SAMPLE_BATCH):
        seeds = SEEDS[i:i + SAMPLE_BATCH]
        if all((pics / f"{s:06d}.png").exists() for s in seeds):
            continue
        ps.save(draw(den, encoder, seeds), pics, seeds)
        done += len(seeds)
        print(json.dumps({"system": args.system, "through_seed": seeds[-1], "seconds": round(time.time() - begin, 1)}), flush=True)
    missing = [s for s in SEEDS if not (pics / f"{s:06d}.png").exists()]
    rec = {"system": args.system, "seeds": f"{SEEDS[0]}-{SEEDS[-1]}", "pictures": len(SEEDS) - len(missing), "missing": len(missing),
           "drawn_this_part": done, "seconds_this_part": round(time.time() - begin, 1), "sampler": "paper1_sample.heun, 32 steps",
           "asked_for": "smiling and male", "networks": source, "device": ps.device_name(), "finished": now()}
    write_json(folder / "sample.json", rec)
    print(json.dumps(rec), flush=True)
    if missing:
        raise SystemExit(1)


# ---------------------------------------------------------------------------------------------------------------------------------------
# EDM2 packs and trainings


def cmd_pack(args):
    folder = run_dir(args.run)
    if folder != PACKS:
        raise SystemExit(f"the packs live at {PACKS}; give --run {CHECKS}/packs")
    zips = {w: folder / f"{w}.zip" for w in WHICH}
    if any(z.exists() for z in zips.values()):
        raise SystemExit(f"REFUSED: {folder} already holds a pack; never overwrite")
    from PIL import Image
    seen = np.load(DATA / "seen-train.npz")
    imgs, sm, ma = seen["images"], seen["smiling"], seen["male"]
    names = [f"{i // 1000:05d}/img{i:08d}.png" for i in range(len(imgs))]
    t0 = time.time()
    handles = {w: zipfile.ZipFile(str(z) + ".tmp", "w", compression=zipfile.ZIP_STORED) for w, z in zips.items()}
    labels = {w: [] for w in WHICH}
    for i, n in enumerate(names):
        buf = io.BytesIO()
        Image.fromarray(imgs[i], "RGB").save(buf, format="png", compress_level=0, optimize=False)
        b = buf.getvalue()
        for w in WHICH:
            handles[w].writestr(n, b)
            if COND[w]:
                labels[w].append([n, zip_label(w, bool(sm[i]), bool(ma[i]))])
    for w in WHICH:
        handles[w].writestr("dataset.json", json.dumps({"labels": labels[w] if COND[w] else None}))
        handles[w].close()
        os.replace(str(zips[w]) + ".tmp", zips[w])
    rec = {"design": "D46", "source": str(DATA / "seen-train.npz"), "faces": len(names), "seconds": round(time.time() - t0, 1),
           "labels": {"smile": "int: 1 smiling, 0 not (EDM2 one-hot of 2)", "male": "int: 1 male, 0 not (EDM2 one-hot of 2)",
                      "uncond": "none (trained with --cond=False)",
                      "joint": "four floats: one-hot of smiling (not, yes), then one-hot of male (not, yes)"},
           "zips": {w: {"path": str(z), "bytes": z.stat().st_size, "sha256": sha256_file(z)} for w, z in zips.items()}}
    write_json(folder / "pack.json", rec)
    print(json.dumps(rec, indent=1), flush=True)


def cmd_pack_check(args):
    folder = run_dir(args.run)
    ps.use_edm2(ps.EDM2_DIR)
    sys.path.insert(0, str(ps.EDM2_DIR))
    from training.dataset import ImageFolderDataset
    seen = np.load(DATA / "seen-train.npz")
    imgs, sm, ma = seen["images"], seen["smiling"], seen["male"]   # each read once: an NpzFile re-reads its array on every access
    out = {}
    infos = {}
    for w in WHICH:
        ds = ImageFolderDataset(path=str(PACKS / f"{w}.zip"), use_labels=COND[w])
        labels = np.stack([ds.get_label(i) for i in range(len(ds))]) if COND[w] else None
        expect = {"smile": np.eye(2, dtype=np.float32)[sm.astype(int)], "male": np.eye(2, dtype=np.float32)[ma.astype(int)],
                  "joint": np.concatenate([np.eye(2, dtype=np.float32)[sm.astype(int)], np.eye(2, dtype=np.float32)[ma.astype(int)]], 1),
                  "uncond": None}[w]
        ok_labels = (labels is None and not ds.has_labels) if expect is None else bool(np.array_equal(labels, expect))
        out[w] = {"faces": len(ds), "resolution": ds.resolution, "label_dim": ds.label_dim if COND[w] else 0,
                  "labels_equal": ok_labels, "passed": len(ds) == len(sm) and ds.resolution == 64 and ok_labels
                  and (ds.label_dim if COND[w] else 0) == LABEL_DIM[w]}
        with zipfile.ZipFile(PACKS / f"{w}.zip") as z:
            infos[w] = [(i.filename, i.CRC, i.file_size) for i in z.infolist() if i.filename.endswith(".png")]
    ds = ImageFolderDataset(path=str(PACKS / "smile.zip"), use_labels=False)
    bad = sum(int(not np.array_equal(ds[i][0].transpose(1, 2, 0), imgs[i])) for i in range(len(ds)))
    out["smile_pictures_equal_arrays"] = {"different": bad, "passed": bad == 0}
    out["four_zips_same_pictures"] = {"passed": all(infos[w] == infos["smile"] for w in WHICH)}
    out["all_passed"] = all(v["passed"] for v in out.values() if isinstance(v, dict))
    write_json(folder / "pack-check.json", out)
    print(json.dumps(out, indent=1), flush=True)
    if not out["all_passed"]:
        raise SystemExit(1)


def edm2_done(edm2_dir):
    return (edm2_dir / f"network-snapshot-{FINAL_KIMG:07d}-0.100.pkl").is_file() and \
        (edm2_dir / f"training-state-{FINAL_KIMG:07d}.pt").is_file()


def cmd_edm2_train(args):
    folder = run_dir(args.run)
    edm2_dir = folder / "edm2"
    edm2_dir.mkdir(exist_ok=True)
    w = args.which
    data = PACKS / f"{w}.zip"
    if not data.is_file():
        raise SystemExit(f"no pack at {data}")
    if not edm2_done(edm2_dir):
        cmd = [sys.executable, str(RAMP_SCRIPT), f"--outdir={edm2_dir}", f"--data={data}", f"--cond={COND[w]}", f"--preset={PRESET}",
               f"--duration={NIMG}", f"--batch={BATCH}", f"--batch-gpu={BATCH_GPU}", f"--status={STATUS}", f"--snapshot={NIMG}",
               f"--checkpoint={CHECKPOINT}", f"--seed={EDM2_SEED}"]
        env = dict(os.environ, M7_NIMG=str(NIMG))
        if args.part_hours:
            env["M10_STOP_AFTER_SECONDS"] = str(args.part_hours * 3600)
        states = sorted(edm2_dir.glob("training-state-*.pt"))
        part = {"part_started": now(), "resume_from": str(states[-1]) if states else None, "command": cmd, "M7_NIMG": NIMG,
                "part_hours": args.part_hours, "device": ps.device_name(), "job": os.environ.get("SLURM_JOB_ID")}
        print(json.dumps(part), flush=True)
        begin = time.time()
        with open(edm2_dir / "train.log", "a") as log:
            rc = subprocess.run(cmd, cwd=str(ps.EDM2_DIR), env=env, stdout=log, stderr=subprocess.STDOUT).returncode
        part.update({"returncode": rc, "seconds": round(time.time() - begin, 1)})
        with open(folder / "parts.jsonl", "a") as f:
            f.write(json.dumps(part) + "\n")
        if rc != 0:
            raise SystemExit(f"EDM2 training exited {rc}; see {edm2_dir / 'train.log'}")
    if not edm2_done(edm2_dir):
        states = sorted(edm2_dir.glob("training-state-*.pt"))
        print(json.dumps({"part_over": True, "latest_state": str(states[-1]) if states else None}), flush=True)
        if args.must_finish:
            raise SystemExit(1)
        return
    if not (folder / "train.json").exists():
        parts = [json.loads(ln) for ln in (folder / "parts.jsonl").read_text().splitlines() if ln]
        final = edm2_dir / f"network-snapshot-{FINAL_KIMG:07d}-0.100.pkl"
        write_json(folder / "train.json", {"design": "D46", "which": w, "data": str(data), "cond": COND[w], "label_dim": LABEL_DIM[w],
                                           "preset": PRESET, "images": NIMG, "batch": BATCH, "batch_gpu": BATCH_GPU, "seed": EDM2_SEED,
                                           "learning_rate_ramp_M7_NIMG": NIMG, "final": str(final), "final_sha256": sha256_file(final),
                                           "seconds": round(sum(p["seconds"] for p in parts), 1), "parts": len(parts),
                                           "recipe_from": "2-classifier-guidance/scripts/paper1/p1bb_expert.sbatch (CLEVR experts), "
                                                          "batch per pass as paper1_d5.py's joint runs on a 3060", "finished": now()})
    print(json.dumps({"finished": str(folder / "train.json")}), flush=True)


def cmd_edm2_smoke(args):
    """Two deterministic smoke runs on the smile zip through paper1_d30_edm2_train.py in mode d5 (D5's command, EDM2 unchanged):
    a straight, b stopped at SMOKE_SLICE images by EDM2's slice and resumed. Pass: final training states within RESUME_TOL."""
    folder = run_dir(args.run)
    target = folder / "edm2-smoke.json"
    if target.exists():
        raise SystemExit(f"{target} exists")
    runs = {}
    for name, slices in (("a", [None]), ("b", [SMOKE_SLICE, None])):
        out = folder / name
        if out.exists():
            raise SystemExit(f"{out} exists")
        out.mkdir()
        for sl in slices:
            cmd = [sys.executable, str(SMOKE_SCRIPT), f"--outdir={out}", f"--data={PACKS / 'smile.zip'}", "--cond=True",
                   f"--preset={PRESET}", f"--duration={SMOKE_IMAGES}", f"--batch={BATCH}", f"--batch-gpu={BATCH_GPU}",
                   f"--status={SMOKE_CHECKPOINT}", f"--snapshot={SMOKE_IMAGES}", f"--checkpoint={SMOKE_CHECKPOINT}", f"--seed={EDM2_SEED}"]
            env = dict(os.environ, M7_NIMG=str(NIMG), D30_MODE="d5", D30_DETERMINISTIC="1")
            if sl:
                env["D30_SLICE_NIMG"] = str(sl)
            with open(out / "train.log", "a") as log:
                rc = subprocess.run(cmd, cwd=str(ps.EDM2_DIR), env=env, stdout=log, stderr=subprocess.STDOUT).returncode
            if rc != 0:
                raise SystemExit(f"smoke {name} exited {rc}; see {out / 'train.log'}")
        runs[name] = out
    ps.use_edm2(ps.EDM2_DIR)
    last = f"training-state-{SMOKE_IMAGES // 1000:07d}.pt"
    sa, sb = (torch.load(runs[n] / last, map_location="cpu", weights_only=False) for n in ("a", "b"))
    fa = torch.cat([v.flatten().double() for v in sa["net"].values()])
    fb = torch.cat([v.flatten().double() for v in sb["net"].values()])
    ea = torch.cat([v.flatten().double() for e in sa["ema"]["emas"] for v in e.values()])
    eb = torch.cat([v.flatten().double() for e in sb["ema"]["emas"] for v in e.values()])
    b_states = sorted(p.name for p in runs["b"].glob("training-state-*.pt"))
    rec = {"images": SMOKE_IMAGES, "b_stopped_at": SMOKE_SLICE, "b_states": b_states,
           "relative_weight_difference": rel(fb, fa), "relative_ema_difference": rel(eb, ea),
           "rule": f"pass: b saved a state at {SMOKE_SLICE} images and both differences below {RESUME_TOL}"}
    rec["passed"] = bool(f"training-state-{SMOKE_SLICE // 1000:07d}.pt" in b_states and rec["relative_weight_difference"] < RESUME_TOL
                         and rec["relative_ema_difference"] < RESUME_TOL)
    write_json(target, rec)
    print(json.dumps(rec, indent=1), flush=True)
    if not rec["passed"]:
        raise SystemExit(1)


# ---------------------------------------------------------------------------------------------------------------------------------------
# The classifier (choice 4)


def classifier_net():
    import torchvision
    m = torchvision.models.resnet18(weights=None, num_classes=2)
    m.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
    m.maxpool = nn.Identity()
    return m


@torch.no_grad()
def classify(m, imgs_uint8, bs=1000):
    """uint8 (n, 64, 64, 3) to (male, smiling) booleans."""
    out = []
    for i in range(0, len(imgs_uint8), bs):
        x = to_float(imgs_uint8[i:i + bs]).to(DEV)
        with torch.autocast("cuda", torch.bfloat16):
            out.append(m(x).float().cpu())
    p = torch.cat(out) > 0
    return p[:, 0].numpy(), p[:, 1].numpy()


def load_classifier(run):
    m = classifier_net().to(DEV)
    m.load_state_dict(torch.load(ROOT / run / "resnet18.pt", map_location=DEV))
    return m.eval()


def cmd_classifier_train(args):
    folder = run_dir(args.run)
    if (folder / "resnet18.pt").exists():
        raise SystemExit(f"{folder / 'resnet18.pt'} exists")
    torch.manual_seed(CLS_SEED)
    tr = np.load(DATA / "train.npz")
    x = torch.from_numpy(tr["images"])
    y = torch.tensor(np.stack([tr["male"], tr["smiling"]], 1), dtype=torch.float32)
    m = classifier_net().to(DEV)
    opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-4)
    steps = CLS_EPOCHS * (len(x) // CLS_BATCH)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)
    grp = torch.from_numpy(tr["male"].astype(np.int64) * 2 + tr["smiling"].astype(np.int64))
    w = (1.0 / torch.bincount(grp, minlength=4).double())[grp]
    t0, log = time.time(), []
    for ep in range(CLS_EPOCHS):
        draws = torch.multinomial(w, len(x), replacement=True)
        for i in range(0, len(x) - CLS_BATCH + 1, CLS_BATCH):
            idx = draws[i:i + CLS_BATCH]
            xb = to_float(x[idx]).to(DEV)
            if torch.rand(()) < 0.5:
                xb = xb.flip(3)
            with torch.autocast("cuda", torch.bfloat16):
                loss = F.binary_cross_entropy_with_logits(m(xb).float(), y[idx].to(DEV))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        log.append({"epoch": ep + 1, "last_loss": round(float(loss), 5), "seconds": round(time.time() - t0, 1)})
        print(json.dumps(log[-1]), flush=True)
    torch.save(m.state_dict(), folder / "resnet18.pt")
    m.eval()
    te = np.load(DATA / "test.npz")
    pm, psm = classify(m, te["images"])
    groups = {}
    for name, s, mm in (("smiling male", True, True), ("smiling not male", True, False), ("not smiling male", False, True),
                        ("not smiling not male", False, False)):
        sel = (te["smiling"] == s) & (te["male"] == mm)
        groups[name] = {"n": int(sel.sum()), "male_right": round(float((pm[sel] == te["male"][sel]).mean()), 4),
                        "smiling_right": round(float((psm[sel] == te["smiling"][sel]).mean()), 4)}
    write_json(folder / "classifier.json", {"recipe": "ResNet-18, 3x3 first convolution, no max pool, outputs (male, smiling); whole "
                                            "official train split; four groups equally likely per batch; flip; AdamW 1e-3, wd 1e-4, "
                                            "one-cycle to 2e-3; 4 epochs of 256", "seed": CLS_SEED, "epochs": log,
                                            "test_split_by_group": groups, "male_accuracy_test": round(float((pm == te["male"]).mean()), 4),
                                            "smiling_accuracy_test": round(float((psm == te["smiling"]).mean()), 4),
                                            "device": ps.device_name()})
    print(json.dumps(groups), flush=True)


def cmd_scorer_check(args):
    """The design's scorer check on the 6,539 real held-out smiling males. Records pass or fail and exits 0 either way: it gates
    the read (cmd_read refuses on a fail), not the trainings."""
    folder = run_dir(args.run)
    m = load_classifier(args.run)
    held = np.load(DATA / "heldout-real.npz")
    pm, psm = classify(m, held["images"])
    both = float((pm & psm).mean())
    rec = {"faces": int(len(pm)), "male_right": round(float(pm.mean()), 4), "smiling_right": round(float(psm.mean()), 4),
           "both_right": round(both, 4), "bar": SCORER_BAR, "rule": "both heads right on at least 0.85 of the real held-out smiling males",
           "passed": both >= SCORER_BAR}
    write_json(folder / "scorer-check.json", rec)
    print(json.dumps(rec), flush=True)


# ---------------------------------------------------------------------------------------------------------------------------------------
# FID (choice 6): pytorch-fid's Inception network, its FID blocks written out


def fid_inception():
    import torchvision.models.inception as tvi

    class A(tvi.InceptionA):
        def forward(self, x):
            b1 = self.branch1x1(x)
            b5 = self.branch5x5_2(self.branch5x5_1(x))
            b3 = self.branch3x3dbl_3(self.branch3x3dbl_2(self.branch3x3dbl_1(x)))
            bp = self.branch_pool(F.avg_pool2d(x, 3, 1, 1, count_include_pad=False))
            return torch.cat([b1, b5, b3, bp], 1)

    class C(tvi.InceptionC):
        def forward(self, x):
            b1 = self.branch1x1(x)
            b7 = self.branch7x7_3(self.branch7x7_2(self.branch7x7_1(x)))
            bd = self.branch7x7dbl_5(self.branch7x7dbl_4(self.branch7x7dbl_3(self.branch7x7dbl_2(self.branch7x7dbl_1(x)))))
            bp = self.branch_pool(F.avg_pool2d(x, 3, 1, 1, count_include_pad=False))
            return torch.cat([b1, b7, bd, bp], 1)

    class E1(tvi.InceptionE):
        pool = "avg"

        def forward(self, x):
            b1 = self.branch1x1(x)
            b3 = self.branch3x3_1(x)
            b3 = torch.cat([self.branch3x3_2a(b3), self.branch3x3_2b(b3)], 1)
            bd = self.branch3x3dbl_2(self.branch3x3dbl_1(x))
            bd = torch.cat([self.branch3x3dbl_3a(bd), self.branch3x3dbl_3b(bd)], 1)
            p = F.avg_pool2d(x, 3, 1, 1, count_include_pad=False) if self.pool == "avg" else F.max_pool2d(x, 3, 1, 1)
            return torch.cat([b1, b3, bd, self.branch_pool(p)], 1)

    class E2(E1):
        pool = "max"

    net = tvi.Inception3(num_classes=1008, aux_logits=False, init_weights=False)
    net.Mixed_5b, net.Mixed_5c, net.Mixed_5d = A(192, 32), A(256, 64), A(288, 64)
    net.Mixed_6b, net.Mixed_6c, net.Mixed_6d, net.Mixed_6e = C(768, 128), C(768, 160), C(768, 160), C(768, 192)
    net.Mixed_7b, net.Mixed_7c = E1(1280), E2(2048)
    net.load_state_dict(torch.load(FID_WEIGHTS, map_location="cpu"))   # strict: every weight of the FID network must match
    return net.to(DEV).eval()


@torch.no_grad()
def fid_features(net, imgs_uint8, bs=200):
    out = []
    for i in range(0, len(imgs_uint8), bs):
        x = torch.as_tensor(imgs_uint8[i:i + bs]).permute(0, 3, 1, 2).float().div(255).to(DEV)
        x = F.interpolate(x, size=(299, 299), mode="bilinear", align_corners=False) * 2 - 1
        for name in ("Conv2d_1a_3x3", "Conv2d_2a_3x3", "Conv2d_2b_3x3"):
            x = getattr(net, name)(x)
        x = F.max_pool2d(x, 3, 2)
        x = net.Conv2d_4a_3x3(net.Conv2d_3b_1x1(x))
        x = F.max_pool2d(x, 3, 2)
        for name in ("Mixed_5b", "Mixed_5c", "Mixed_5d", "Mixed_6a", "Mixed_6b", "Mixed_6c", "Mixed_6d", "Mixed_6e", "Mixed_7a",
                     "Mixed_7b", "Mixed_7c"):
            x = getattr(net, name)(x)
        out.append(F.adaptive_avg_pool2d(x, 1).flatten(1).double().cpu())
    return torch.cat(out).numpy()


def fid(f1, f2):
    from scipy import linalg
    mu1, mu2 = f1.mean(0), f2.mean(0)
    s1, s2 = np.cov(f1, rowvar=False), np.cov(f2, rowvar=False)
    covmean, _ = linalg.sqrtm(s1.dot(s2), disp=False)
    if not np.isfinite(covmean).all():
        off = np.eye(s1.shape[0]) * 1e-6
        covmean = linalg.sqrtm((s1 + off).dot(s2 + off))
    covmean = covmean.real
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1) + np.trace(s2) - 2 * np.trace(covmean))


# ---------------------------------------------------------------------------------------------------------------------------------------
# Copying (choice 5)


@torch.no_grad()
def nearest_train(queries_uint8, train_uint8, chunk=20000):
    """RMS pixel distance on 0 to 1 over 64 x 64 x 3 from each query to its nearest training face, and that face's index."""
    torch.backends.cuda.matmul.allow_tf32 = False
    q = torch.as_tensor(queries_uint8).reshape(len(queries_uint8), -1).float().div(255).to(DEV)
    qn = (q ** 2).sum(1, keepdim=True)
    best = torch.full((len(q),), float("inf"), device=DEV)
    arg = torch.zeros(len(q), dtype=torch.long, device=DEV)
    for j in range(0, len(train_uint8), chunk):
        t = torch.as_tensor(train_uint8[j:j + chunk]).reshape(-1, q.shape[1]).float().div(255).to(DEV)
        d2 = qn + (t ** 2).sum(1)[None] - 2 * q @ t.T
        v, a = d2.min(1)
        better = v < best
        best = torch.where(better, v, best)
        arg = torch.where(better, a + j, arg)
    tq = torch.as_tensor(train_uint8[arg.cpu().numpy()]).reshape(len(q), -1).double().div(255)
    exact = ((torch.as_tensor(queries_uint8).reshape(len(q), -1).double().div(255) - tq) ** 2).mean(1).sqrt()
    return exact.numpy(), arg.cpu().numpy()


# ---------------------------------------------------------------------------------------------------------------------------------------
# read


def load_pictures(folder):
    from PIL import Image
    return np.stack([np.asarray(Image.open(folder / f"{s:06d}.png").convert("RGB")) for s in SEEDS])


def sheet(images, path, title):
    from PIL import Image, ImageDraw
    cell, head = 128, 22
    out = Image.new("RGB", (8 * cell, head + 4 * cell), "white")
    ImageDraw.Draw(out).text((4, 5), title, fill="black")
    for k in range(32):
        out.paste(Image.fromarray(images[k]).resize((cell, cell), Image.NEAREST), ((k % 8) * cell, head + (k // 8) * cell))
    out.save(path)


def cmd_read(args):
    folder = run_dir(args.run)
    target = folder / "d46-read.json"
    if target.exists():
        raise SystemExit(f"{target} exists")
    scorer = json.loads((ROOT / args.classifier / "scorer-check.json").read_text())
    if not scorer["passed"]:
        raise SystemExit(f"the scorer check failed ({scorer}); no generated image is read")
    identity = json.loads((IDENTITY_DIR / "identity.json").read_text())
    systems = {"plainsum": ROOT / "paper1-d46-sample-plainsum", "correction": ROOT / "paper1-d46-sample-correction",
               "joint": ROOT / "paper1-d46-sample-joint"}
    pics = {k: load_pictures(v / "pictures") for k, v in systems.items()}
    cls = load_classifier(args.classifier)
    out = {"design": "D46", "asked_for": "smiling and male", "seeds": f"{SEEDS[0]}-{SEEDS[-1]}", "scorer_check": scorer,
           "identity": identity, "prediction": PREDICTION, "systems": {}}
    right = {}
    for k, im in pics.items():
        pm, psm = classify(cls, im)
        right[k] = pm & psm
        out["systems"][k] = {"cs": round(float(right[k].mean()), 4), "male_share": round(float(pm.mean()), 4),
                             "smiling_share": round(float(psm.mean()), 4),
                             "smiling_not_male_share": round(float((psm & ~pm).mean()), 4),
                             "male_not_smiling_share": round(float((pm & ~psm).mean()), 4)}
    diff = right["correction"].astype(float) - right["joint"].astype(float)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    boots = np.array([diff[rng.integers(0, SAMPLES, SAMPLES)].mean() for _ in range(BOOTSTRAP_RESAMPLES)])
    lo, hi = np.percentile(boots, [100 * (1 - BAR_CI) / 2, 100 * (1 + BAR_CI) / 2])
    out["cs_difference_correction_minus_joint"] = {"value": round(float(diff.mean()), 4), "ci95": [round(float(lo), 4), round(float(hi), 4)],
                                                   "bootstrap": f"{BOOTSTRAP_RESAMPLES} resamples of the 10,000 seeds, paired by seed, "
                                                                f"generator seed {BOOTSTRAP_SEED}"}
    held = np.load(DATA / "heldout-real.npz")
    held_imgs, split = held["images"], held["split"]            # each read once
    net = fid_inception()
    f_real = fid_features(net, held_imgs)
    out["fid_real_reference"] = {"valid_vs_test": round(fid(f_real[split == "valid"], f_real[split == "test"]), 3),
                                 "faces": [int((split == "valid").sum()), int((split == "test").sum())]}
    for k, im in pics.items():
        out["systems"][k]["fid"] = round(fid(fid_features(net, im), f_real), 3)
    seen = np.load(DATA / "seen-train.npz")["images"]
    d_ref, _ = nearest_train(held_imgs, seen)
    threshold = float(d_ref.min())
    out["copying_reference"] = {"heldout_real_nearest_seen_min": round(threshold, 5),
                                "heldout_real_nearest_seen_median": round(float(np.median(d_ref)), 5)}
    for k, im in pics.items():
        d, arg = nearest_train(im, seen)
        out["systems"][k].update({"copying_share": round(float((d < threshold).mean()), 4), "near_copies": int((d < threshold).sum()),
                                  "nearest_seen_median": round(float(np.median(d)), 5), "nearest_seen_min": round(float(d.min()), 5)})
    c, j = out["systems"]["correction"], out["systems"]["joint"]
    dv = out["cs_difference_correction_minus_joint"]
    out["bars"] = {
        "correction_ahead_by_at_least_0.05": dv["value"] >= BAR_MARGIN,
        "interval_above_0": dv["ci95"][0] > 0,
        "correction_fid_at_most_1.10_x_joint": c["fid"] <= BAR_FID_RATIO * j["fid"],
        "joint_ahead_by_at_least_0.05": -dv["value"] >= BAR_MARGIN,
        "copying_share_above_0.10": {k: v["copying_share"] > COPY_BAR for k, v in out["systems"].items()},
        "text": "Supports the correction: ahead by at least 0.05 with the interval above 0, and FID no more than 10 percent above "
                "the joint model's. Against: the joint model ahead by at least 0.05. Null: otherwise. A system with copying share "
                "above 0.10 cannot carry the claim."}
    write_json(target, out)
    for k, im in pics.items():
        sheet(im, folder / f"sheet-{k}.png", f"D46 {k}, asked for smiling and male, seeds 0 to 31")
    rows = ["| System | CS | male | smiling | FID | copying share |", "|---|---:|---:|---:|---:|---:|"]
    for k, v in out["systems"].items():
        rows.append(f"| {k} | {v['cs']} | {v['male_share']} | {v['smiling_share']} | {v['fid']} | {v['copying_share']} |")
    rows.append(f"\nCS correction minus joint: {dv['value']} [{dv['ci95'][0]}, {dv['ci95'][1]}]; FID real valid against test "
                f"{out['fid_real_reference']['valid_vs_test']}; scorer both right {scorer['both_right']}; identity "
                f"{identity['pictures_equal']} of 8.")
    (folder / "table.md").write_text("\n".join(rows) + "\n")
    print(json.dumps(out, indent=1), flush=True)


# ---------------------------------------------------------------------------------------------------------------------------------------


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def add(name, fn):
        a = sub.add_parser(name)
        a.add_argument("--run", required=True)
        a.set_defaults(fn=fn)
        return a

    add("selftest", cmd_selftest)
    add("pack", cmd_pack)
    add("pack-check", cmd_pack_check)
    add("edm2-smoke", cmd_edm2_smoke)
    a = add("edm2-train", cmd_edm2_train)
    a.add_argument("--which", choices=WHICH, required=True)
    a.add_argument("--part-hours", type=float, default=None)
    a.add_argument("--must-finish", action="store_true")
    add("classifier-train", cmd_classifier_train)
    add("scorer-check", cmd_scorer_check)
    add("corr-check", cmd_corr_check)
    a = add("corr-compare", cmd_corr_compare)
    a.add_argument("--a", required=True)
    a.add_argument("--b", required=True)
    a = add("corr-train", cmd_corr_train)
    a.add_argument("--updates", type=int, default=CORR_UPDATES)
    a.add_argument("--val-every", type=int, default=CORR_VAL_EVERY)
    a.add_argument("--micro-batches", type=int, default=CORR_MICRO)
    a.add_argument("--resume", action="store_true")
    a.add_argument("--stop-at", type=int, default=0)
    a.add_argument("--part-hours", type=float, default=None)
    a.add_argument("--must-finish", action="store_true")
    a.add_argument("--wandb", action="store_true")
    a = add("identity", cmd_identity)
    a.add_argument("--correction", required=True)
    a = add("sample", cmd_sample)
    a.add_argument("--system", choices=("plainsum", "correction", "joint"), required=True)
    a.add_argument("--correction", default="paper1-d46-corr")
    a = add("read", cmd_read)
    a.add_argument("--classifier", default=CLASSIFIER)
    args = p.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
