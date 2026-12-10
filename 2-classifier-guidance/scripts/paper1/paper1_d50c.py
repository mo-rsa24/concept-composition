#!/usr/bin/env python3
"""Paper 1, design D50, stage C: debiased experts (CoInD), sampled with the corrector
(artifacts/notes/paper-1-investigation/review-experiment-designs.md, section "2026-12-09 12:56 UTC: D50, is the unseen Coloured MNIST
gap the experts' marginal bias? (stages A, B, C)", subsection "Stage C", commit daf97757; the owner's "Do them now", 9 December, and
"Sure" to cloning CoInD's code and launching C, 10 December). The bars and the prediction are the design's and are copied into the
constants below before any picture is drawn; this file writes numbers and the comparisons against those bars.

Stage C's condition, read from the files before this was written: stage A showed bias (digit expert 0.980, colour expert 0.9755,
against 0.80; paper1-d50-a/d50-a-read.json) and stage B left a gap (best arm passing the guard 0.716, against 0.957;
paper1-d50-b/d50-b-read.json). check_condition() reads both again before anything trains.

CoInD's code. github.com/sachit3022/compositional-generation at commit 99056cc9 (MIT licence), cloned with --depth 1 and without its
one submodule into /home-mscluster/mmolefe/Playground/PhD/replications/coind; every run checks the commit and that the clone is
unmodified, and records the sha256 of each CoInD file it loads. The co3 environment has torch and diffusers but not pytorch_lightning,
hydra or torchmetrics, so nothing is installed and CoInD's files are loaded by path with small stand-ins for the names they import and
this file never calls: pytorch_lightning.LightningModule is an nn.Module whose log_dict keeps the last dict and whose
save_hyperparameters does nothing, pytorch_lightning.Callback and torchmetrics' classes are placeholders. What runs is CoInD's own:
  the network   coind/models/conditional_unet.py ClassConditionalUnet, built from configs/diffusion/cmnist_dm.yaml's model block
                unchanged (widths 56, 112, 168, attention in the two lower levels, labels summed through one embedding per attribute,
                10 the null label); sample_size 28 is metadata the network never reads, and it runs on D44's 32 by 32 pictures
  the loss      coind/score/trainer.py ComposableDiffusion.training_step, called as it is: the label of each attribute hidden with
                probability 0.2 per picture (p_null_mask, its default; the config sets none), DDPM noise at a uniform step of 1,000,
                the squared error to the noise, and lines 104 to 110, the penalty weighted by lambda_coind (the regular form; the
                config's coind_loss_type is null). At lambda 0 the penalty is computed without gradient, as CoInD does.
  the schedule  diffusers.DDPMScheduler from cmnist_dm.yaml (1,000 steps, linear, epsilon, clip_sample true)
  the optimiser AdamW lr 1e-3, weight decay 1e-5, diffusers' cosine schedule with 5,000 warm-up steps over 50,000, gradient norm
                clipped at 1.0 (configs/cmnist.yaml's trainer), 50,000 steps at batch 256 (configs/dataset/cmnist_partial.yaml),
                seed 42, float32 matmul precision 'medium' (coind/train.py). The loop is Lightning's automatic optimisation written
                out: zero the gradients, training_step, backward, clip, AdamW step, schedule step.
  the sampler   for the wrapper check only: coind/score/pipelines.py CondDDIMPipeline over coind/score/sampling.py ANDquery, which at
                guidance weight 1 is the plain sum, 100 DDIM steps, eta 0, use_clipped_model_output true
                (coind/evaluate/evaluate_cmnist.py's settings, with weight 1 in place of its 18)
Choices the design leaves open, fixed here before anything trains:
  Data          D44's seen half exactly: data.npz's train_x[train_idx] (54,000 pictures, every tenth held out as D44 held it out
                from all five of its networks), their digits and D44's colours (all seen; checked against the committed seen
                table), padded to 32 by 32 and scaled to -1 to 1 as D44's networks saw them (paper1_d44.pad32, to_model). Labels are
                CoInD's (digit, colour) integers with 10 for a hidden label. Each epoch is one permutation from a CPU generator seeded
                42 (DataLoader shuffle, drop_last false: 210 batches of 256 then one of 240).
  Weights       CoInD samples the raw weights (evaluate_cmnist.py loads the checkpoint's model.* entries; its EMA callback, decay
                0.9999 every 100 steps, would still hold about 0.95 of the initial weights after 50,000 steps), so the read uses the
                raw weights at step 50,000. No validation pass runs (CoInD's only logs).
  C0 and C1     the same seed, data order and noise draws; only lambda_coind differs (0 and 1).
  VP wrapper    EDM's VP preconditioning on the discrete DDPM network: D(x; sigma) = x - sigma eps(x / sqrt(1 + sigma^2), j, labels),
                j the DDPM step whose noise level sqrt((1 - abar_j) / abar_j) is nearest sigma (EDM's round_sigma), sigma itself in
                the scaling. The plain sum is eps(digit, null) + eps(null, colour) - eps(null, null), one forward of the three label
                sets stacked, in eval mode, float32.
  Sampling      D44's starting noise per seed (EDM2's StackedRandomGenerator, times 80) and D44's 32-step Heun; D48's corrector
                (paper1_sample.push_corrector, K 20, step 0.05 sigma^2, noise from a CPU generator seeded 200,000 + seed) through
                paper1_d48.draw; each combination one batch.
  Seeds         unseen: the first 40 of D44's seeds of each of the 50 unseen combinations (2,000); seen: D48's seen set, the first 20
                of each of the 50 seen combinations (1,000), used for the wrapper check and the seen read. None in 90,000 to 91,999.
  Wrapper check per network (C0 and C1, both must pass): the 1,000 seen seeds drawn by the VP wrapper and D44's Heun with no corrector
                and by CoInD's CondDDIMPipeline at weight 1 from the same unit noise (D44's starting noise divided by 80); D44's
                scorer's both-right of the two within 0.03. A failure stops C before any unseen picture is drawn.
  Bootstrap     10,000 resamples of the 50 unseen combinations (seed 5003), percentile interval at 95 percent of C1 minus C0 per
                combination, the same resamples for both.

Subcommands (outputs under /datasets/mmolefe/poe_repair_min/paper1/paper1-d50-c/; nothing is overwritten):
  smoke          checks the clone and config, the dataset, 20 training steps at each lambda (seconds per step, peak memory), the VP
                 wrapper's and CoInD's sampler's evaluation counts on an untrained network; smoke/smoke.json
  probe          diagnostic: --probe lambda:batch,... --steps N, peak memory and seconds per step; <run>/probe.json
  train          --arm C0 | C1 [--resume]: 50,000 steps; train-<arm>/final.pt, train-log.jsonl, state.pt every 2,500 steps.
                 Both arms train side by side on one biggpu node with two 49 GB cards (paper1_d50c_biggpu.sbatch), because C1 at
                 batch 256 needs about 32 GiB (the 3060 smoke and probe, jobs 104860 and 104870); supervisor's choice, 10 December.
  wrapper-check  both networks; wrapper-check/wrapper-check.json and its pictures; exits 1 if either differs by more than 0.03
  wait-check     waits for wrapper-check.json; exits 1 if it records a failure
  sample         --arm, --set unseen | seen [--resume]: K 20 at 0.05 sigma^2; <arm>/<set>.npz and PNGs; refuses until the check passes
  wait           waits until the named files exist (paper1_d50.py's)
  read           d50-c-read.json, d50-c-read.md, d50-c-sheet.png (rows C0, C1; the first seed of each unseen combination down each
                 column) and d50-c-wrapper-sheet.png
Usage: launch_d50.sh holds the real lines.
"""
import argparse
import hashlib
import importlib.util
import json
import os
import random
import subprocess
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paper1_sample as ps  # noqa: E402
import paper1_d44 as d44  # noqa: E402
import paper1_d48 as d48  # noqa: E402
import paper1_d50 as d50  # noqa: E402

ROOT = ps.PAPER1_ROOT
C_RUN = "paper1-d50-c"
SEALED = (90000, 91999)
DESIGN = ("review-experiment-designs.md, D50 (commit daf97757), stage C; the owner's 'Do them now', 9 December, and 'Sure' to cloning "
          "CoInD and launching C, 10 December")

COIND_DIR = Path("/home-mscluster/mmolefe/Playground/PhD/replications/coind")
COIND_COMMIT = "99056cc96119f2b308ab812348c80a002185f42a"
COIND_FILES = ("coind/score/trainer.py", "coind/models/conditional_unet.py", "coind/score/sampling.py", "coind/score/pipelines.py",
               "configs/diffusion/cmnist_dm.yaml", "configs/cmnist.yaml", "configs/dataset/cmnist_partial.yaml")

# ---------------------------------------------------------------------------------------------------------------------------------------
# The design's numbers, copied before any picture is drawn:
#   "Two trainings, the only difference lambda. C0: lambda = 0 ... C1: lambda = 1."
#   "Its Coloured MNIST setting is ... 50,000 steps at batch 256."
#   "Check of the wrapper: on 1,000 seen-pair pictures with no corrector, both right within 0.03 of CoInD's own sampler at weight 1 on
#    the same network; a larger difference stops C before the unseen read."
#   "Read. D44's unseen pairs, 40 seeds per combination (2,000 pictures), and 1,000 seen-pair pictures, D44's scorer."
#   "Bar. Debiasing helps: C1 leads C0 on unseen both-right by at least 0.05 with the bootstrap interval over the 50 combinations
#    (95 percent) above 0, and C1's seen both-right is no more than 0.05 below C0's. Debiasing closes the gap: in addition, C1 reaches
#    0.957. Against: C0 leads C1 by at least 0.05. Null: otherwise. Printed beside it, deciding nothing: C1 against D48's plain-k20
#    (0.637, D44's networks) and the joint model (0.987), mixed comparisons since the networks differ."
#   "Prediction. Helps, at about 0.5: C0 reaches about 0.6 to 0.7 on unseen pairs, as D44's experts do, and C1 about 0.75 to 0.85.
#    Closes at about 0.15. A surprise would be C1 no better than C0."
ARMS = {"C0": 0.0, "C1": 1.0}
TRAIN_STEPS, BATCH = 50000, 256
P_NULL_MASK = 0.2
TRAIN_SEED = 42
STATE_EVERY, LOG_EVERY = 2500, 500
UNSEEN_PER_COMBINATION = 40
K, SIZE = 20, 0.05                                        # D48's corrector settings
DDIM_STEPS, DDIM_WEIGHT = 100, 1.0                        # CoInD's own sampler for the wrapper check, at weight 1
WRAPPER_TOL = 0.03
LEAD = 0.05
INTERVAL = 95.0
SEEN_DROP = 0.05
CLOSE_BAR = 0.957
AGAINST_LEAD = 0.05
BOOTSTRAP, BOOTSTRAP_SEED = 10000, 5003
PRED_C0 = (0.6, 0.7)
PRED_C1 = (0.75, 0.85)
D48_READ = ROOT / "paper1-d48-read" / "d48-read.json"     # plain-k20 unseen 0.637, joint-k0 unseen 0.9868: read beside, deciding nothing
BAR_TEXT = ("Debiasing helps: C1 leads C0 on unseen both-right by at least 0.05 with the bootstrap interval over the 50 combinations "
            "(95 percent) above 0, and C1's seen both-right is no more than 0.05 below C0's. Debiasing closes the gap: in addition, C1 "
            "reaches 0.957. Against: C0 leads C1 by at least 0.05. Null: otherwise.")
PREDICTION = ("Helps, at about 0.5: C0 reaches about 0.6 to 0.7 on unseen pairs, as D44's experts do, and C1 about 0.75 to 0.85. Closes "
              "at about 0.15. A surprise would be C1 no better than C0: then CoInD's penalty, applied to the seen half alone, does not "
              "reach the unseen pairs.")
WRAPPER_TEXT = ("On the 1,000 seen-pair pictures with no corrector, the VP wrapper with D44's 32-step Heun and CoInD's own sampler "
                "(CondDDIMPipeline over ANDquery, weight 1, 100 DDIM steps) on the same network agree on D44's both-right within 0.03; "
                "both networks must pass, and a failure stops C before the unseen read.")
NULL = 10
HARDWARE_NOTE = ("Trained on one biggpu node with two 49 GB cards, C0 and C1 side by side, because C1 at batch 256 needs about 32 GiB; "
                 "supervisor's choice, 10 December.")


# ---------------------------------------------------------------------------------------------------------------------------------------
# CoInD's code, loaded by path


def sha256_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def check_clone():
    head = subprocess.run(["git", "-C", str(COIND_DIR), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(COIND_DIR), "status", "--porcelain"], capture_output=True, text=True).stdout.strip()
    if head != COIND_COMMIT:
        raise SystemExit(f"the CoInD clone is at {head}, expected {COIND_COMMIT}")
    if dirty:
        raise SystemExit(f"the CoInD clone has local changes: {dirty[:200]}")
    return {"dir": str(COIND_DIR), "commit": head, "sha256": {f: sha256_file(COIND_DIR / f) for f in COIND_FILES}}


def _stand_ins():
    """Placeholders for the names CoInD's files import and this file never calls (nothing is installed)."""
    class LightningModule(torch.nn.Module):
        def save_hyperparameters(self, *a, **k):
            pass

        def log_dict(self, d, **k):
            self.logged = d

        @property
        def device(self):
            return next(self.parameters()).device

    class Placeholder:
        def __init__(self, *a, **k):
            raise RuntimeError("a CoInD import this file does not use was called")
    pl = types.ModuleType("pytorch_lightning")
    pl.LightningModule, pl.Callback = LightningModule, Placeholder
    tm = types.ModuleType("torchmetrics")
    tm.R2Score = tm.Metric = Placeholder
    tmi, tmf = types.ModuleType("torchmetrics.image"), types.ModuleType("torchmetrics.image.fid")
    tmf.FrechetInceptionDistance = Placeholder
    for name, mod in (("pytorch_lightning", pl), ("torchmetrics", tm), ("torchmetrics.image", tmi), ("torchmetrics.image.fid", tmf)):
        try:
            importlib.import_module(name)
        except ImportError:
            sys.modules[name] = mod


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, COIND_DIR / "coind" / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


_CO = {}


def coind():
    if not _CO:
        os.environ.setdefault("MPLBACKEND", "Agg")
        _stand_ins()
        _CO["unet"] = _load("coind_conditional_unet", "models/conditional_unet.py")
        _CO["trainer"] = _load("coind_trainer", "score/trainer.py")
        _CO["sampling"] = _load("coind_sampling", "score/sampling.py")
        _CO["pipelines"] = _load("coind_pipelines", "score/pipelines.py")
    return _CO


def config():
    import yaml
    dm = yaml.safe_load((COIND_DIR / "configs/diffusion/cmnist_dm.yaml").read_text())
    top = yaml.safe_load((COIND_DIR / "configs/cmnist.yaml").read_text())
    data = yaml.safe_load((COIND_DIR / "configs/dataset/cmnist_partial.yaml").read_text())
    checks = {"training_steps_50000": dm["scheduler"]["num_training_steps"] == TRAIN_STEPS,
              "batch_256": data["train_dataloader"]["batch_size"] == BATCH,
              "config_lambda_0": dm["lambda_coind"] == 0.0, "coind_loss_type_null": dm["coind_loss_type"] is None,
              "no_p_null_mask_in_config": "p_null_mask" not in dm, "seed_42": top["seed"] == TRAIN_SEED,
              "gradient_clip_1": top["trainer"]["gradient_clip_val"] == 1.0,
              "ddpm_1000_linear_epsilon_clip": dm["noise_scheduler"] == {"_target_": "diffusers.DDPMScheduler", "num_train_timesteps": 1000,
                                                                         "clip_sample": True, "prediction_type": "epsilon",
                                                                         "beta_schedule": "linear"},
              "adamw": dm["optimizer"]["_target_"] == "torch.optim.AdamW",
              "cosine_warmup": dm["scheduler"]["_target_"] == "diffusers.optimization.get_cosine_schedule_with_warmup"}
    if not all(checks.values()):
        raise SystemExit(f"CoInD's Coloured MNIST config differs from what the design states: {checks}")
    return dm, top, checks


def build_network(dm):
    kw = {k: v for k, v in dm["model"].items() if k != "_target_"}
    return coind()["unet"].ClassConditionalUnet(**kw)


def build_scheduler(dm):
    from diffusers import DDPMScheduler
    return DDPMScheduler(**{k: v for k, v in dm["noise_scheduler"].items() if k != "_target_"})


# ---------------------------------------------------------------------------------------------------------------------------------------
# data


def check_condition():
    a = json.loads((ROOT / d50.A_RUN / "d50-a-read.json").read_text())["against_the_bars"]
    b = json.loads((ROOT / d50.B_RUN / "d50-b-read.json").read_text())["against_the_bars"]
    if not (a["bias_present"] and b["b_leaves_a_gap"]):
        raise SystemExit(f"stage C's condition does not hold: A bias_present {a['bias_present']}, B leaves a gap {b['b_leaves_a_gap']}")
    return {"a_bias_present": a["bias_present"], "a_digit_share": a["digit_share"], "a_colour_share": a["colour_share"],
            "b_leaves_a_gap": b["b_leaves_a_gap"], "b_best_arm": b["best_arm_passing_guard"], "b_best_both_right": b["best_both_right"]}


def training_data():
    z = d44.load_data()
    tr = z["train_idx"]
    x, dg, co = z["train_x"][tr], z["train_digit"][tr], z["train_colour"][tr]
    seen, _ = d44.seen_table()
    committed = json.loads(d44.SEEN_JSON.read_text())["seen"]
    table = np.zeros((10, 10), bool)
    for d, c in committed:
        table[d, c] = True
    if not np.array_equal(table, seen):
        raise SystemExit("the seen table differs from the committed seen-combinations.json")
    if not seen[dg, co].all():
        raise SystemExit("a training picture's (digit, colour) is not a seen pair")
    if len(x) != 54000:
        raise SystemExit(f"{len(x)} training pictures, expected 54,000")
    xs = torch.from_numpy(np.ascontiguousarray(d44.pad32(x))).permute(0, 3, 1, 2).contiguous()   # uint8 (n, 3, 32, 32)
    lab = torch.from_numpy(np.stack([dg, co], 1)).long()
    info = {"pictures": int(len(x)), "combinations": int(len({(int(d), int(c)) for d, c in zip(dg, co)})),
            "sha256_pictures": d44.sha(x), "labels": "(digit, colour) integers, 10 the hidden label",
            "scale": "pad32 then x / 127.5 - 1, as paper1_d44.to_model"}
    return xs, lab, info


class Batches:
    """Shuffled batches of 256 over the 54,000 pictures, one CPU-generator permutation per epoch, the last batch of an epoch short."""

    def __init__(self, n, seed=TRAIN_SEED, batch=BATCH):
        self.n, self.gen, self.perm, self.pos, self.batch = n, torch.Generator().manual_seed(seed), None, 0, batch

    def next(self):
        if self.perm is None or self.pos >= self.n:
            self.perm, self.pos = torch.randperm(self.n, generator=self.gen), 0
        idx = self.perm[self.pos:self.pos + self.batch]
        self.pos += self.batch
        return idx

    def state(self):
        return {"gen": self.gen.get_state(), "perm": self.perm, "pos": self.pos}

    def load(self, s):
        self.gen.set_state(s["gen"])
        self.perm, self.pos = s["perm"], s["pos"]


def batch_of(xs, lab, idx, dev):
    x = xs[idx].to(dev, non_blocking=True).float() / 127.5 - 1
    y = lab[idx].to(dev)
    return {"X": x, "label": y, "label_null": torch.full_like(y, NULL)}


def set_seed(seed):
    """coind/utils.py set_seed."""
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)


def make_module(dm, lam):
    set_seed(TRAIN_SEED)
    net = build_network(dm)
    mod = coind()["trainer"].ComposableDiffusion(model=net, noise_scheduler=build_scheduler(dm), lambda_coind=lam,
                                                 coind_loss_type=dm["coind_loss_type"])
    if mod.p_null_mask != P_NULL_MASK or mod.coind_masking != "pairwise" or mod.lambda_coind != lam:
        raise SystemExit(f"CoInD's module: p_null_mask {mod.p_null_mask}, masking {mod.coind_masking}, lambda {mod.lambda_coind}")
    return mod.to(d44.DEV)


def make_optim(mod, dm):
    from diffusers.optimization import get_cosine_schedule_with_warmup
    opt = torch.optim.AdamW(mod.model.parameters(), lr=dm["optimizer"]["lr"], weight_decay=dm["optimizer"]["weight_decay"])
    sch = get_cosine_schedule_with_warmup(opt, num_warmup_steps=dm["scheduler"]["num_warmup_steps"],
                                          num_training_steps=dm["scheduler"]["num_training_steps"])
    return opt, sch


def train_step(mod, opt, sch, batch, i, clip):
    opt.zero_grad(set_to_none=True)
    loss = mod.training_step(batch, i)["loss"]
    loss.backward()
    torch.nn.utils.clip_grad_norm_(mod.model.parameters(), clip)
    opt.step()
    sch.step()
    return loss


# ---------------------------------------------------------------------------------------------------------------------------------------
# sampling


class VP:
    """EDM's VP wrapper on the DDPM network: sigma per step and the nearest-step lookup."""

    def __init__(self, sched):
        ab = sched.alphas_cumprod.double()
        self.sig = ((1 - ab) / ab).sqrt().to(d44.DEV)                  # (1000,) increasing with the step

    def step(self, sigma):
        return int((self.sig - float(sigma)).abs().argmin())


def plain_vp_denoiser(net, vp, digit, colour, n):
    y = torch.tensor([[digit, NULL], [NULL, colour], [NULL, NULL]], device=d44.DEV).repeat_interleave(n, 0)

    def denoise(x, s, step, second=False):
        sigma = float(s)
        j = vp.step(sigma)
        xin = (x / (1 + sigma ** 2) ** 0.5).float()
        eps = net(torch.cat([xin] * 3), torch.full((3 * n,), j, device=d44.DEV, dtype=torch.long), y).float()
        e_d, e_c, e_u = eps.chunk(3)
        return x - sigma * (e_d + e_c - e_u)
    return denoise


def load_arm(arm, dm=None):
    dm = dm or config()[0]
    ck = torch.load(ROOT / C_RUN / f"train-{arm}" / "final.pt", map_location="cpu")
    net = build_network(dm)
    net.load_state_dict(ck["model"])
    return net.to(d44.DEV).eval().requires_grad_(False), build_scheduler(dm), ck


def coind_pipe(net, sched):
    """CoInD's own sampler: CondDDIMPipeline over ANDquery (built once per network)."""
    co = coind()
    pipe = co["pipelines"].CondDDIMPipeline(unet=co["sampling"].ANDquery(net), scheduler=sched)
    pipe.set_progress_bar_config(disable=True)
    return pipe


def coind_ddim(pipe, digit, colour, unit_noise):
    """CoInD's own sampler at weight 1 (ANDquery's null + (digit - null) + (colour - null), the plain sum) from the given unit noise."""
    n = len(unit_noise)
    y = torch.tensor([[digit, colour]], device=d44.DEV).repeat(n, 1)
    null = torch.full((n, 2), NULL, device=d44.DEV, dtype=torch.long)
    out = pipe(batch_size=n, query=y, null_token=null, image=unit_noise, num_inference_steps=DDIM_STEPS, eta=0.0,
               use_clipped_model_output=True, guidance_scale=DDIM_WEIGHT, return_dict=True)
    return out.images


def seen_rows():
    return d48.seeds_of("seen")                                       # the first 20 of each of the 50 seen combinations (1,000)


def unseen_rows():
    return d48.cut(d48.seeds_of("unseen"), UNSEEN_PER_COMBINATION)   # the first 40 of each of the 50 unseen combinations (2,000)


def check_sealed(rows):
    if any(SEALED[0] <= s <= SEALED[1] or SEALED[0] <= s + ps.CORRECTOR_SEED_OFFSET <= SEALED[1] for _, _, s in rows):
        raise SystemExit("a seed is in the sealed range")


# ---------------------------------------------------------------------------------------------------------------------------------------
# commands


def cmd_probe(args):
    """Diagnostic only, not part of the design: peak memory and seconds per step of CoInD's training step at smaller batches, after
    the smoke found lambda 1 at batch 256 out of memory on a 12 GB RTX 3060. Trains nothing that is kept."""
    folder = d44.new_folder(args.run)
    out = folder / "probe.json"
    if out.exists():
        raise SystemExit(f"{out} exists")
    dm, top, _ = config()
    xs, lab, _ = training_data()
    torch.set_float32_matmul_precision("medium")
    res = {"note": cmd_probe.__doc__, "device": ps.device_name(),
           "total_memory_gib": round(torch.cuda.get_device_properties(0).total_memory / 2 ** 30, 2), "runs": []}
    for item in args.probe.split(","):
        lam, b = item.split(":")
        lam, b = float(lam), int(b)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        rec = {"lambda": lam, "batch": b}
        try:
            mod = make_module(dm, lam)
            opt, sch = make_optim(mod, dm)
            bt = Batches(len(xs), batch=b)
            mod.train()
            times, warm = [], min(20, args.steps // 3)
            for i in range(args.steps):
                torch.cuda.synchronize()
                t0 = time.time()
                train_step(mod, opt, sch, batch_of(xs, lab, bt.next(), d44.DEV), i, top["trainer"]["gradient_clip_val"])
                torch.cuda.synchronize()
                times.append(time.time() - t0)
            rec.update({"steps": args.steps, f"seconds_per_step_after_{warm}": round(float(np.mean(times[warm:])), 4),
                        "hours_for_50000_steps": round(float(np.mean(times[warm:])) * TRAIN_STEPS / 3600, 2),
                        "peak_memory_gib": round(torch.cuda.max_memory_allocated() / 2 ** 30, 3),
                        "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / 2 ** 30, 3), "out_of_memory": False})
        except torch.OutOfMemoryError:
            rec.update({"out_of_memory": True, "peak_memory_gib": round(torch.cuda.max_memory_allocated() / 2 ** 30, 3)})
        mod = opt = sch = None
        res["runs"].append(rec)
        print(json.dumps(rec), flush=True)
    d44.write_json(out, res)


def cmd_smoke(args):
    folder = d44.new_folder(args.run)
    out = folder / "smoke.json"
    if out.exists():
        raise SystemExit(f"{out} exists")
    res = {"design": DESIGN, "condition": check_condition(), "clone": check_clone()}
    dm, top, checks = config()
    res["config_checks"] = checks
    xs, lab, info = training_data()
    res["data"] = info
    torch.set_float32_matmul_precision("medium")
    res["training"] = {}
    for arm, lam in ARMS.items():
        mod = make_module(dm, lam)
        opt, sch = make_optim(mod, dm)
        bt = Batches(len(xs))
        mod.train()
        torch.cuda.reset_peak_memory_stats()
        losses, times = [], []
        for i in range(20):
            torch.cuda.synchronize()
            t0 = time.time()
            loss = train_step(mod, opt, sch, batch_of(xs, lab, bt.next(), d44.DEV), i, top["trainer"]["gradient_clip_val"])
            torch.cuda.synchronize()
            times.append(time.time() - t0)
            losses.append(float(loss))
        res["training"][arm] = {"lambda": lam, "losses": [round(v, 5) for v in losses],
                                "coind_loss_last": round(float(mod.logged["coind_loss"]), 6),
                                "seconds_per_step_after_5": round(float(np.mean(times[5:])), 4),
                                "hours_for_50000_steps": round(float(np.mean(times[5:])) * TRAIN_STEPS / 3600, 2),
                                "peak_memory_gib": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2),
                                "parameters": int(sum(p.numel() for p in mod.model.parameters()))}
        print(json.dumps({arm: res["training"][arm]}), flush=True)
        net = mod.model.eval()
        del opt, sch
    torch.set_float32_matmul_precision("highest")
    ps.use_edm2(d44.EDM2_DIR)
    sched = build_scheduler(dm)
    vp = VP(sched)
    ss = [r[2] for r in seen_rows()][:4]
    with torch.no_grad():
        den = d48.Counted(plain_vp_denoiser(net, vp, 0, 0, len(ss)))
        t0 = time.time()
        x = d48.draw(den, ss, 2, SIZE)
        res["vp_wrapper"] = {"k": 2, "evaluations": den.calls, "expected": d48.evaluations_per_picture(2), "finite": bool(torch.isfinite(x).all()),
                             "seconds_4_pictures": round(time.time() - t0, 2),
                             "sigma_range_ddpm": [round(float(vp.sig[0]), 5), round(float(vp.sig[-1]), 3)],
                             "step_at_sigma_80": vp.step(80.0), "step_at_sigma_0.002": vp.step(0.002)}
        unit = d44.starting_noise(ss) / ps.sigmas()[0]
        t0 = time.time()
        img = coind_ddim(coind_pipe(net, sched), 0, 0, unit)
        res["coind_ddim"] = {"shape": list(img.shape), "finite": bool(torch.isfinite(img).all()), "seconds_4_pictures": round(time.time() - t0, 2)}
    res["passes"] = bool(res["vp_wrapper"]["evaluations"] == res["vp_wrapper"]["expected"] and res["vp_wrapper"]["finite"]
                         and res["coind_ddim"]["finite"])
    res["device"] = ps.device_name()
    d44.write_json(out, res)
    print(json.dumps({k: res[k] for k in ("vp_wrapper", "coind_ddim", "passes")}), flush=True)
    if not res["passes"]:
        raise SystemExit("smoke failed")


def cmd_train(args):
    folder = d44.new_folder(args.run)
    final = folder / "final.pt"
    if final.exists():
        print(json.dumps({"already_trained": str(final)}), flush=True)
        return
    lam = ARMS[args.arm]
    cond, clone = check_condition(), check_clone()
    dm, top, checks = config()
    xs, lab, info = training_data()
    torch.set_float32_matmul_precision("medium")                   # coind/train.py
    mod = make_module(dm, lam)
    opt, sch = make_optim(mod, dm)
    bt = Batches(len(xs))
    state, logf, start = folder / "state.pt", folder / "train-log.jsonl", 0
    if state.exists():
        if not args.resume:
            raise SystemExit(f"{state} exists; --resume continues it")
        s = torch.load(state, map_location="cpu", weights_only=False)
        mod.model.load_state_dict(s["model"])
        opt.load_state_dict(s["opt"])
        sch.load_state_dict(s["sch"])
        bt.load(s["batches"])
        torch.set_rng_state(s["rng_cpu"])
        torch.cuda.set_rng_state(s["rng_cuda"])
        random.setstate(s["rng_py"])
        np.random.set_state(s["rng_np"])
        start = s["step"]
        print(json.dumps({"resumed_at": start}), flush=True)
    clip = top["trainer"]["gradient_clip_val"]
    mod.train()
    begin = time.time()
    for i in range(start, TRAIN_STEPS):
        loss = train_step(mod, opt, sch, batch_of(xs, lab, bt.next(), d44.DEV), i, clip)
        if (i + 1) % LOG_EVERY == 0 or i == start:
            lg = {k: round(float(v), 6) for k, v in mod.logged.items()}
            if not np.isfinite(lg["train_loss"]):
                raise SystemExit(f"loss not finite at step {i + 1}: {lg}")
            rec = {"step": i + 1, **lg, "lr": sch.get_last_lr()[0], "seconds": round(time.time() - begin, 1)}
            with open(logf, "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(json.dumps(rec), flush=True)
        if (i + 1) % STATE_EVERY == 0 and i + 1 < TRAIN_STEPS:
            tmp = folder / "state.pt.tmp"
            torch.save({"step": i + 1, "model": mod.model.state_dict(), "opt": opt.state_dict(), "sch": sch.state_dict(),
                        "batches": bt.state(), "rng_cpu": torch.get_rng_state(), "rng_cuda": torch.cuda.get_rng_state(),
                        "rng_py": random.getstate(), "rng_np": np.random.get_state()}, tmp)
            tmp.replace(state)
    tmp = folder / "final.pt.tmp"
    torch.save({"model": {k: v.detach().cpu() for k, v in mod.model.state_dict().items()}, "arm": args.arm, "lambda_coind": lam,
                "steps": TRAIN_STEPS}, tmp)
    tmp.replace(final)
    d44.write_json(folder / "train.json", {
        "design": DESIGN, "arm": args.arm, "lambda_coind": lam, "steps": TRAIN_STEPS, "batch": BATCH, "p_null_mask": P_NULL_MASK,
        "seed": TRAIN_SEED, "condition": cond, "clone": clone, "config_checks": checks, "data": info, "resumed_from": start or None,
        "weights": "raw weights at the last step (CoInD samples the raw weights)", "seconds_this_part": round(time.time() - begin, 1),
        "device": ps.device_name(), "final": str(final)})
    print(json.dumps({"trained": args.arm, "seconds": round(time.time() - begin, 1)}), flush=True)


def combos_rows(rows):
    return [(d, c, sorted(s for dd, cc, s in rows if (dd, cc) == (d, c))) for d, c in d48.combos_of(rows)]


@torch.no_grad()
def cmd_wrapper_check(args):
    folder = d44.new_folder(args.run)
    out = folder / "wrapper-check.json"
    if out.exists():
        raise SystemExit(f"{out} exists")
    dm = config()[0]
    ps.use_edm2(d44.EDM2_DIR)
    rows = seen_rows()
    check_sealed(rows)
    if len(rows) != 1000:
        raise SystemExit(f"{len(rows)} seen seeds, expected 1,000")
    scorer = d44.load_scorer()
    res = {"design": DESIGN, "rule": WRAPPER_TEXT, "tolerance": WRAPPER_TOL, "clone": check_clone(), "arms": {}}
    for arm in ARMS:
        net, sched, _ = load_arm(arm, dm)
        vp, pipe = VP(sched), coind_pipe(net, sched)
        heun, ddim, order, calls, begin = [], [], [], set(), time.time()
        for d, c, ss in combos_rows(rows):
            den = d48.Counted(plain_vp_denoiser(net, vp, d, c, len(ss)))
            heun.append(d44.crop28(d44.decode(d48.draw(den, ss, 0))))
            calls.add(den.calls)
            unit = d44.starting_noise(ss) / ps.sigmas()[0]
            ddim.append(d44.crop28(d44.decode(coind_ddim(pipe, d, c, unit))))
            order += [(d, c, s) for s in ss]
        if calls != {2 * ps.STEPS - 1}:
            raise SystemExit(f"Heun evaluations {sorted(calls)}, expected {2 * ps.STEPS - 1}")
        heun, ddim = np.concatenate(heun), np.concatenate(ddim)
        r = np.array(order)
        np.savez(folder / f"{arm}-seen.npz", heun=heun, coind_ddim=ddim, digit=r[:, 0], colour=r[:, 1], seed=r[:, 2])
        a = {}
        for name, x in (("vp_heun_no_corrector", heun), ("coind_ddim_weight_1", ddim)):
            pd_, pc_ = d44.score(scorer, x)
            a[name] = {"both_right": round(float(((pd_ == r[:, 0]) & (pc_ == r[:, 1])).mean()), 5),
                       "digit_right": round(float((pd_ == r[:, 0]).mean()), 5), "colour_right": round(float((pc_ == r[:, 1]).mean()), 5),
                       "no_stroke": int((pc_ == -1).sum())}
        a["difference"] = round(a["vp_heun_no_corrector"]["both_right"] - a["coind_ddim_weight_1"]["both_right"], 5)
        a["passes"] = abs(a["difference"]) <= WRAPPER_TOL
        a["seconds"] = round(time.time() - begin, 1)
        res["arms"][arm] = a
        print(json.dumps({arm: a}), flush=True)
    res["wrapper_check_passes"] = all(a["passes"] for a in res["arms"].values())
    res["device"] = ps.device_name()
    d44.write_json(out, res)
    print(json.dumps({"wrapper_check_passes": res["wrapper_check_passes"]}), flush=True)
    if not res["wrapper_check_passes"]:
        raise SystemExit("the wrapper check failed: C stops before the unseen read")


def check_file():
    return ROOT / C_RUN / "wrapper-check" / "wrapper-check.json"


def cmd_wait_check(args):
    f, end = check_file(), time.time() + args.hours * 3600
    while not f.exists():
        if time.time() > end:
            raise SystemExit(f"{f} still missing after {args.hours} hours")
        time.sleep(60)
    if not json.loads(f.read_text())["wrapper_check_passes"]:
        raise SystemExit("the wrapper check failed: C stops before the unseen read")
    print(json.dumps({"wrapper_check_passes": True}), flush=True)


@torch.no_grad()
def cmd_sample(args):
    f = check_file()
    if not f.exists() or not json.loads(f.read_text())["wrapper_check_passes"]:
        raise SystemExit("the wrapper check has not passed")
    folder = d44.new_folder(args.run)
    out = folder / f"{args.set}.npz"
    if out.exists():
        print(json.dumps({"already_sampled": str(out)}), flush=True)
        return
    setdir = folder / args.set
    if setdir.exists() and any(setdir.iterdir()) and not args.resume:
        raise SystemExit(f"{setdir} already holds files; --resume continues it")
    rows = unseen_rows() if args.set == "unseen" else seen_rows()
    check_sealed(rows)
    want = 2000 if args.set == "unseen" else 1000
    if len(rows) != want or len(d48.combos_of(rows)) != 50:
        raise SystemExit(f"{len(rows)} seeds, expected {want} over 50 combinations")
    ps.use_edm2(d44.EDM2_DIR)
    net, sched, _ = load_arm(args.arm)
    vp = VP(sched)
    pics, order, calls, begin, reloaded = [], [], set(), time.time(), 0
    from PIL import Image
    for d, c, ss in combos_rows(rows):
        sub = setdir / f"d{d}c{c}"
        files = [sub / f"{s:06d}.png" for s in ss]
        if all(p.exists() for p in files):
            imgs = np.stack([np.asarray(Image.open(p).convert("RGB")) for p in files])
            reloaded += 1
        else:
            den = d48.Counted(plain_vp_denoiser(net, vp, d, c, len(ss)))
            imgs = d44.crop28(d44.decode(d48.draw(den, ss, K, SIZE)))
            calls.add(den.calls)
            sub.mkdir(parents=True, exist_ok=True)
            for p, im in zip(files, imgs):
                if p.exists():
                    if not np.array_equal(np.asarray(Image.open(p).convert("RGB")), im):
                        raise SystemExit(f"a redrawn picture differs from {p}; nothing more is written")
                else:
                    Image.fromarray(im, "RGB").save(p)
            print(json.dumps({"arm": args.arm, "set": args.set, "combination": [d, c], "seconds": round(time.time() - begin, 1)}),
                  flush=True)
        pics.append(imgs)
        order += [(d, c, s) for s in ss]
    if calls and calls != {d48.evaluations_per_picture(K)}:
        raise SystemExit(f"evaluations per picture {sorted(calls)}, expected {d48.evaluations_per_picture(K)}")
    arr, r = np.concatenate(pics), np.array(order)
    np.savez(out, pictures=arr, digit=r[:, 0], colour=r[:, 1], seed=r[:, 2])
    d44.write_json(folder / f"{args.set}-timing.json", {
        "arm": args.arm, "set": args.set, "k": K, "corrector_size": SIZE, "pictures": int(len(arr)),
        "evaluations_per_picture": d48.evaluations_per_picture(K), "network_forwards_per_evaluation": "one, the three label sets stacked",
        "combinations_reloaded": reloaded, "seconds": round(time.time() - begin, 1), "device": ps.device_name()})
    print(json.dumps({"arm": args.arm, "set": args.set, "pictures": int(len(arr)), "seconds": round(time.time() - begin, 1)}), flush=True)


def arm_pictures(arm, setname, rows):
    z = np.load(ROOT / C_RUN / arm / f"{setname}.npz")
    at = {int(s): i for i, s in enumerate(z["seed"])}
    idx = np.array([at[s] for _, _, s in rows])
    if not (np.array_equal(z["digit"][idx], [d for d, _, _ in rows]) and np.array_equal(z["colour"][idx], [c for _, c, _ in rows])):
        raise SystemExit(f"{arm} {setname}: labels do not match the seeds")
    return z["pictures"][idx]


def cmd_read(args):
    folder = d44.new_folder(args.run)
    if (folder / "d50-c-read.json").exists():
        raise SystemExit("d50-c-read.json exists")
    d50.checks_passed()
    wc = json.loads(check_file().read_text())
    if not wc["wrapper_check_passes"]:
        raise SystemExit("the wrapper check has not passed")
    scorer = d44.load_scorer()
    d48r = json.loads(D48_READ.read_text())["arms"]
    plain_k20, joint = d48r["plain-k20"]["unseen"]["both_right"], d48r["joint-k0"]["unseen"]["both_right"]
    res = {"design": DESIGN, "hardware": HARDWARE_NOTE, "bars": BAR_TEXT, "prediction": PREDICTION, "wrapper_check": wc,
           "pictures": "unseen: D44's 50 unseen combinations x the first 40 of D44's seeds (2,000); seen: D48's seen set, the first 20 of "
                       "each of the 50 seen combinations (1,000); K 20 at 0.05 sigma^2; D44's scorer",
           "bootstrap": f"{BOOTSTRAP} resamples of the 50 unseen combinations (seed {BOOTSTRAP_SEED}), percentile interval at {INTERVAL} "
                        "percent, the same resamples for both arms", "arms": {}}
    sets = {"unseen": unseen_rows(), "seen": seen_rows()}
    per, pics = {}, {}
    for arm in ARMS:
        a = {"lambda_coind": ARMS[arm], "network": str(ROOT / C_RUN / f"train-{arm}" / "final.pt")}
        for setname, rows in sets.items():
            x = arm_pictures(arm, setname, rows)
            dg, co = np.array([d for d, _, _ in rows]), np.array([c for _, c, _ in rows])
            pd_, pc_ = d44.score(scorer, x)
            both = (pd_ == dg) & (pc_ == co)
            a[setname] = {"pictures": int(len(x)), "both_right": round(float(both.mean()), 5),
                          "digit_right": round(float((pd_ == dg).mean()), 5), "colour_right": round(float((pc_ == co).mean()), 5),
                          "no_stroke": int((pc_ == -1).sum())}
            if setname == "unseen":
                per[arm] = d44.per_combo_shares(both, dg, co, d48.combos_of(rows))
                pics[arm] = x
        res["arms"][arm] = a
        print(json.dumps({arm: a}), flush=True)
    combos = d48.combos_of(sets["unseen"])
    boot = np.random.default_rng(BOOTSTRAP_SEED).integers(0, len(combos), size=(BOOTSTRAP, len(combos)))
    lo_q, hi_q = (100 - INTERVAL) / 2, 100 - (100 - INTERVAL) / 2
    diff = per["C1"] - per["C0"]
    bs = diff[boot].mean(1)
    lo, hi = float(np.percentile(bs, lo_q)), float(np.percentile(bs, hi_q))
    u0, u1 = res["arms"]["C0"]["unseen"]["both_right"], res["arms"]["C1"]["unseen"]["both_right"]
    s0, s1 = res["arms"]["C0"]["seen"]["both_right"], res["arms"]["C1"]["seen"]["both_right"]
    lead = float(diff.mean())
    helps = bool(lead >= LEAD and lo > 0 and s1 >= s0 - SEEN_DROP)
    closes = bool(helps and u1 >= CLOSE_BAR)
    against = bool(-lead >= AGAINST_LEAD)
    verdict = "closes" if closes else "helps" if helps else "against" if against else "null"
    res["against_the_bars"] = {
        "c1_minus_c0_unseen": round(lead, 5), "interval_95": [round(lo, 5), round(hi, 5)], "c0_unseen": u0, "c1_unseen": u1,
        "c0_seen": s0, "c1_seen": s1, "c1_seen_minus_c0_seen": round(s1 - s0, 5),
        "lead_at_least_0.05": lead >= LEAD, "interval_above_0": lo > 0, "seen_no_more_than_0.05_below": s1 >= s0 - SEEN_DROP,
        "c1_reaches_0.957": u1 >= CLOSE_BAR, "debiasing_helps": helps, "debiasing_closes_the_gap": closes, "against": against,
        "null": verdict == "null", "verdict": verdict}
    res["prediction_against_outcome"] = {
        "c0_in_0.6_to_0.7": PRED_C0[0] <= u0 <= PRED_C0[1], "c1_in_0.75_to_0.85": PRED_C1[0] <= u1 <= PRED_C1[1],
        "predicted_most_likely": "helps (about 0.5); closes about 0.15", "outcome": verdict,
        "surprise_c1_no_better_than_c0": bool(u1 <= u0)}
    res["mixed_comparisons_deciding_nothing"] = {
        "note": "the networks differ (CoInD's UNet trained here against D44's EDM2 experts and joint model), so these are mixed",
        "d48_plain_k20_unseen_d44_networks": plain_k20, "d44_joint_model_unseen": joint,
        "c1_minus_d48_plain_k20": round(u1 - plain_k20, 5), "c1_minus_joint": round(u1 - joint, 5),
        "c0_minus_d48_plain_k20": round(u0 - plain_k20, 5), "c0_minus_joint": round(u0 - joint, 5)}
    d44.write_json(folder / "d50-c-read.json", res)
    rows = sets["unseen"]
    first = [i for i, (d, c, s) in enumerate(rows) if s == min(ss for dd, cc, ss in rows if (dd, cc) == (d, c))]
    d50.sheet([pics[arm][first] for arm in ARMS], [f"{arm} lambda {ARMS[arm]:g}" for arm in ARMS], label_w=110).save(folder / "d50-c-sheet.png")
    wrows, wlabels = [], []
    for arm in ARMS:
        z = np.load(ROOT / C_RUN / "wrapper-check" / f"{arm}-seen.npz")
        firsts = {}
        for i, (d, c) in enumerate(zip(z["digit"], z["colour"])):
            firsts.setdefault((int(d), int(c)), i)                    # seeds are ascending within each combination
        fi = list(firsts.values())
        wrows += [z["heun"][fi], z["coind_ddim"][fi]]
        wlabels += [f"{arm} VP Heun", f"{arm} CoInD DDIM"]
    d50.sheet(wrows, wlabels, label_w=120).save(folder / "d50-c-wrapper-sheet.png")
    ab = res["against_the_bars"]
    lines = ["# D50 stage C read: debiased experts (CoInD), sampled with the corrector", "", HARDWARE_NOTE, "", f"Design: {DESIGN}", "",
             f"Bar (from the design): {BAR_TEXT}", "", f"Prediction (from the design): {PREDICTION}", "",
             f"Wrapper check (from the design): {WRAPPER_TEXT}", "",
             "| Network | VP wrapper + Heun, seen both right | CoInD DDIM weight 1, seen both right | Difference | Passes |",
             "|---|---|---|---|---|"]
    for arm, a in wc["arms"].items():
        lines.append(f"| {arm} | {a['vp_heun_no_corrector']['both_right']:.3f} | {a['coind_ddim_weight_1']['both_right']:.3f} | "
                     f"{a['difference']:+.3f} | {a['passes']} |")
    lines += ["", "| Arm | lambda | Unseen both right (2,000) | Digit right | Colour right | No stroke | Seen both right (1,000) |",
              "|---|---|---|---|---|---|---|"]
    for arm, a in res["arms"].items():
        u, s = a["unseen"], a["seen"]
        lines.append(f"| {arm} | {a['lambda_coind']:g} | {u['both_right']:.3f} | {u['digit_right']:.3f} | {u['colour_right']:.3f} | "
                     f"{u['no_stroke']} | {s['both_right']:.3f} |")
    lines += ["", f"C1 minus C0 on unseen both right, mean over the 50 combinations: {ab['c1_minus_c0_unseen']:+.3f}, 95% interval "
              f"[{ab['interval_95'][0]:+.3f}, {ab['interval_95'][1]:+.3f}]. Seen: C1 minus C0 {ab['c1_seen_minus_c0_seen']:+.3f}.", "",
              f"**Verdict against the registered bar: {verdict}.**", "", "Against the bar:", "```", json.dumps(ab, indent=1), "```", "",
              "Prediction against the outcome:", "```", json.dumps(res["prediction_against_outcome"], indent=1), "```", "",
              "Mixed comparisons, deciding nothing (the networks differ):", "```",
              json.dumps(res["mixed_comparisons_deciding_nothing"], indent=1), "```", "",
              "Picture sheet: `d50-c-sheet.png` (rows C0 and C1, the first seed of each of the 50 unseen combinations, the same seed down "
              "each column). Wrapper sheet: `d50-c-wrapper-sheet.png` (the first seed of each of the 50 seen combinations: each network "
              "by the VP wrapper with Heun and by CoInD's DDIM, no corrector)."]
    (folder / "d50-c-read.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({"against_the_bars": ab}), flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)
    sub.add_parser("smoke").add_argument("--run", required=True)
    p = sub.add_parser("probe")
    p.add_argument("--run", required=True)
    p.add_argument("--probe", required=True, help="comma-separated lambda:batch, e.g. 1:64,1:128")
    p.add_argument("--steps", type=int, default=12)
    p = sub.add_parser("train")
    p.add_argument("--run", required=True)
    p.add_argument("--arm", choices=tuple(ARMS), required=True)
    p.add_argument("--resume", action="store_true")
    sub.add_parser("wrapper-check").add_argument("--run", required=True)
    p = sub.add_parser("wait-check")
    p.add_argument("--run", required=True)
    p.add_argument("--hours", type=float, default=20.0)
    p = sub.add_parser("sample")
    p.add_argument("--run", required=True)
    p.add_argument("--arm", choices=tuple(ARMS), required=True)
    p.add_argument("--set", choices=("unseen", "seen"), required=True)
    p.add_argument("--resume", action="store_true")
    p = sub.add_parser("wait")
    p.add_argument("--run", required=True)
    p.add_argument("--files", required=True, help="comma-separated paths under paper1/")
    p.add_argument("--hours", type=float, default=12.0)
    sub.add_parser("read").add_argument("--run", required=True)
    args = ap.parse_args(argv)
    if args.stage in ("train", "sample"):
        want = f"{C_RUN}/train-{args.arm}" if args.stage == "train" else f"{C_RUN}/{args.arm}"
        if args.run != want:
            raise SystemExit(f"--run must be {want}")
    {"smoke": cmd_smoke, "probe": cmd_probe, "train": cmd_train, "wrapper-check": cmd_wrapper_check, "wait-check": cmd_wait_check, "sample": cmd_sample,
     "wait": d50.cmd_wait, "read": cmd_read}[args.stage](args)


if __name__ == "__main__":
    main()
