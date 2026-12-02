#!/usr/bin/env python3
"""Paper 1, queue item P1-ae: a small whole-picture branch G trained beside Method A's frozen correction.

Why. Method A's correction delta (paper1_interaction.py, width 192, best checkpoint paper1-methodA-joint4-w192-u48k/interaction.pt)
nearly solves contact (572 of 626 evaluation cases) but not counts (299). Each of its output pixels sees a 38 by 38 window of the
64 by 64 picture, so it cannot see every object at once. G sees the whole frame through self-attention at 16 by 16 and adds its
own output on top, while delta stays exactly as trained, so counting can change without retraining the part that makes contact.
Supervisor page, 2026-12-02 01:15 UTC entry, "Global branch (P1-ae)": bar written before the build.

The composed denoiser (D is the clean-picture guess on the -1 to 1 scale, as in paper1_interaction.py):

    D = D_red + D_blue - D_empty + delta_frozen + G

applied the way Method A is sampled, twice per step (paper1_interaction.interaction_denoiser, applications 2), with G added after
delta in each application (chain below):
    plain = D_red + D_blue - D_empty
    pass 1:  d = plain + delta(x, sigma, k, D_red, D_blue, D_empty)
             d = d + G(x, sigma, k, D_red, D_blue, D_empty, d)
    pass 2:  c = d - plain
             d = d + delta(x, sigma, k, D_red + c/2, D_blue + c/2, D_empty)       (Method A's own second pass, unchanged)
             d = d + G(x, sigma, k, D_red, D_blue, D_empty, d)
G is trained through exactly this two-pass chain (the denoising loss is on the final d), so it is trained the way it is sampled.
G's two calls share weights. delta's weights never change; its second pass still passes gradient back to G's first output.

G's inputs. Fifteen picture channels at 64 by 64: c_in(sigma) x (the noisy picture scaled as EDM2 scales its input), D_red, D_blue,
D_empty (the experts' own guesses, unshifted) and d, the corrected prediction just after delta in that pass. A conditioning vector
from the same 32 sine and cosine features of log(sigma) / 4 as delta, joined with the count one-hot, through two linear layers to
G_EMB values; every block takes a scale and shift from it.

G's shape. A 3 by 3 convolution to G_WIDTH (64) channels; one residual block at 64 by 64 (paper1_interaction.Block); a 2 by 2
average pool and one residual block at 32 by 32 to G_DIM (128) channels; a 2 by 2 average pool to 16 by 16, where the 256 positions
get DETR's fixed 2-D sine position code and pass through G_LAYERS (4) transformer layers (pre-norm self-attention over all 256
positions, G_HEADS (4) heads, then an MLP of twice the width; each norm takes a scale and shift from the conditioning). So every
output pixel can depend on every input pixel. Then a nearest upsample to 32 by 32 joined with the 32 by 32 map, a residual block to
64 channels, a nearest upsample to 64 by 64 joined with the 64 by 64 map, a residual block, and a 3 by 3 convolution to 3 channels
whose weights and bias start at zero. The output is that map times c_out(sigma) (as delta's) times the noise window w(sigma) below.
Because the last convolution starts at zero, an untrained G adds exactly 0 and the composed model is Method A twice per step, bit
for bit (the check subcommand measures this on full samples, and train repeats it on one batch before the first update). EDM2's
learned loss uncertainty u(sigma) is a separate 33-weight linear layer, as delta's, used only in the loss. The weight count is
printed by train and check (settings.g_weights); it is kept under 2 million.

The noise window (one fixed choice, not tuned on any screen). Counts become readable at sampler steps 12 to 22 (P1-i; sigma 6.46 to
0.283), so G is meant to act there:
    w(sigma) = sigmoid((ln sigma - ln 0.28) / 0.25) * sigmoid((ln 6.5 - ln sigma) / 0.25)
At the sampler's own sigmas w is 0.99 at steps 16 to 18 (sigma 2.17 to 1.0), 0.87 at sigma 4.0, 0.51 at steps 12 and 22 (the
edges), 0.83 at step 21, 0.27 at step 11 (sigma 8.28), 0.13 at step 10, 0.17 at step 23 (sigma 0.19), under 0.04 from step 24 on,
and 0 at sigma 80. The same w multiplies G in training and sampling, so G is trained on the model it is sampled as;
training examples outside the band give G almost no gradient (about 57 percent of the experts' noise draw falls inside the band).
--band none switches the window off (w = 1 everywhere); the run uses the default.

Training (train). Method A's line for every draw: the 7,274 scenes of paper1-pack-joint4-touching/s1 (the pack in Method A's
train.json), the same held-out tenth (paper1_interaction.split_scenes), the same generator seeded with --seed drawing positives,
sigmas and noise in the same order, batch 64, Adam at 2e-4 with betas (0.9, 0.99), EDM2's loss lambda / exp(u) (D - x0)^2 + u, the
same validation loss on the same fixed draws (pi.validation_set), read every 250 updates and at update 0, where it is Method A
twice per step's own number. Only G's weights (and its u layer) are trained. The lowest validation reading is kept as g.pt; the last
update is g-final.pt. The in-training monitor (paper1_monitor.MethodAMonitor) samples its 48 tuning touching seeds with this file's
two-pass chain every --eval-every updates (GlobalMonitor below; its flat reference line stays Method A twice per step).

Resuming after a node failure. Every --resume-every updates (default 1000) resume.pt is written atomically: G's weights, Adam's state,
the generator's state, the update, logs, the validation curve and best reading, the monitor's counters and the W&B run id. A train
command whose run folder holds resume.pt continues from it; --fresh ignores it.

Sampling (sample). paper1_sample.heun at 32 steps from paper1_sample.starting_noise at each seed, with the two-pass chain above at
every evaluation, writing <run>/count-<k>/<seed:06d>.png and timing.jsonl, the layout paper1_count_read.py read reads.

Usage (cluster, through paper1_gpu.sbatch; folders absolute or under /datasets/mmolefe/poe_repair_min/paper1/):
  python paper1_global_branch.py check --run paper1-p1ae-smoke/check
  python paper1_global_branch.py train --run paper1-p1ae-global-branch --positives paper1-pack-joint4-touching/s1 --updates 48000
  python paper1_global_branch.py sample --run paper1-p1ae-global-branch/rows --checkpoint paper1-p1ae-global-branch/g.pt \\
      --split paper1-first-lone-red/split.json --set tuning --side touching --counts 1,2,3 --limit 128
"""
import argparse
import hashlib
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

DEV = ps.DEV
DELTA_CHECKPOINT = ps.PAPER1_ROOT / "paper1-methodA-joint4-w192-u48k" / "interaction.pt"
POSITIVES = ps.PAPER1_ROOT / "paper1-pack-joint4-touching" / "s1"
APPLICATIONS = 2              # Method A's sampling: the correction twice per step
G_WIDTH, G_DIM, G_EMB = 64, 128, 128
G_LAYERS, G_HEADS, G_MLP = 4, 4, 2
GRID = 16
BAND = (0.28, 6.5)            # sigma at sampler steps 22 and 12 (0.283, 6.464), rounded
BAND_EDGE = 0.25              # the window's soft edge, in units of ln sigma
UPDATES = 48000
RESUME_EVERY = 1000


def window(sigma, band):
    """w(sigma): the fixed noise window G is multiplied by (see the docstring); all ones when band is None."""
    if band is None:
        return torch.ones_like(sigma)
    ls = sigma.float().log()
    lo, hi = math.log(band[0]), math.log(band[1])
    return torch.sigmoid((ls - lo) / BAND_EDGE) * torch.sigmoid((hi - ls) / BAND_EDGE)


def sine_positions(n=GRID, d=G_DIM, temperature=10000.0):
    """DETR's fixed 2-D sine position code for an n by n grid, (n * n, d): half the channels code the row, half the column."""
    half = d // 2
    freq = temperature ** (2 * (torch.arange(half // 2, dtype=torch.float32)) / half)
    rows, cols = torch.meshgrid(torch.arange(n, dtype=torch.float32), torch.arange(n, dtype=torch.float32), indexing="ij")
    out = []
    for coord in (rows.flatten(), cols.flatten()):
        a = (coord + 0.5)[:, None] / n * 2 * math.pi / freq[None]
        out += [a.sin(), a.cos()]
    return torch.cat(out, 1)


class Layer(nn.Module):
    """A pre-norm transformer layer over all positions, each LayerNorm taking a scale and shift from the conditioning."""

    def __init__(self, d=G_DIM, heads=G_HEADS, mlp=G_MLP, emb=G_EMB):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = nn.LayerNorm(d, elementwise_affine=False), nn.LayerNorm(d, elementwise_affine=False)
        self.film = nn.Linear(emb, 4 * d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, mlp * d), nn.GELU(), nn.Linear(mlp * d, d))

    def forward(self, h, e):
        n, t, d = h.shape
        s1, b1, s2, b2 = self.film(e)[:, None].chunk(4, -1)
        q, k, v = self.qkv(self.norm1(h) * (1 + s1) + b1).view(n, t, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        h = h + self.proj(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(n, t, d))
        return h + self.mlp(self.norm2(h) * (1 + s2) + b2)


class GlobalBranch(nn.Module):
    """G(x, sigma, count, D_red, D_blue, D_empty, d) = c_out(sigma) w(sigma) F(...), F's last convolution starting at zero."""

    def __init__(self, band=BAND):
        super().__init__()
        self.band = None if band is None else tuple(band)
        self.cond = nn.Sequential(nn.Linear(pi.FOURIER + 3, G_EMB), nn.SiLU(), nn.Linear(G_EMB, G_EMB), nn.SiLU())
        self.conv_in = nn.Conv2d(15, G_WIDTH, 3, padding=1)
        self.enc64 = pi.Block(G_WIDTH, G_WIDTH, emb=G_EMB)
        self.enc32 = pi.Block(G_WIDTH, G_DIM, emb=G_EMB)
        self.register_buffer("pos", sine_positions(), persistent=False)
        self.layers = nn.ModuleList([Layer() for _ in range(G_LAYERS)])
        self.dec32 = pi.Block(2 * G_DIM, G_WIDTH, emb=G_EMB)
        self.dec64 = pi.Block(2 * G_WIDTH, G_WIDTH, emb=G_EMB)
        self.conv_out = nn.Conv2d(G_WIDTH, 3, 3, padding=1)
        nn.init.zeros_(self.conv_out.weight)
        nn.init.zeros_(self.conv_out.bias)
        self.logvar_linear = nn.Linear(pi.FOURIER, 1)        # EDM2's learned loss uncertainty u(sigma); loss only
        nn.init.zeros_(self.logvar_linear.weight)
        nn.init.zeros_(self.logvar_linear.bias)

    def raw(self, x, sigma, count, d_red, d_blue, d_empty, d):
        s4 = sigma.float().view(-1, 1, 1, 1)
        e = self.cond(torch.cat([pi.fourier(sigma.float()), pi.count_onehot(count)], 1))
        h64 = self.enc64(self.conv_in(torch.cat([pi.c_in(s4) * x.float(), d_red.float(), d_blue.float(), d_empty.float(),
                                                 d.float()], 1)), e)
        h32 = self.enc32(F.avg_pool2d(h64, 2), e)
        h = F.avg_pool2d(h32, 2)
        n, c, gh, gw = h.shape
        t = h.flatten(2).transpose(1, 2) + self.pos
        for layer in self.layers:
            t = layer(t, e)
        h = t.transpose(1, 2).reshape(n, c, gh, gw)
        h = self.dec32(torch.cat([F.interpolate(h, scale_factor=2, mode="nearest"), h32], 1), e)
        h = self.dec64(torch.cat([F.interpolate(h, scale_factor=2, mode="nearest"), h64], 1), e)
        return self.conv_out(h)

    def forward(self, x, sigma, count, d_red, d_blue, d_empty, d):
        s = sigma.float()
        scale = (pi.c_out(s) * window(s, self.band)).view(-1, 1, 1, 1)
        return scale * self.raw(x, sigma, count, d_red, d_blue, d_empty, d)

    def logvar(self, sigma):
        return self.logvar_linear(pi.fourier(sigma.float())).view(-1, 1, 1, 1)


def g_weight_count(g, with_logvar=False):
    return sum(p.numel() for name, p in g.named_parameters() if with_logvar or not name.startswith("logvar_linear"))


def chain(delta, g, x, sv, count, d_r, d_b, d_e, applications=APPLICATIONS):
    """The composed prediction: Method A's passes (paper1_interaction.interaction_denoiser's arithmetic, scale 1) with G added after
    delta in each pass. g None gives Method A's own operations."""
    plain = pi.combined(d_r, d_b, d_e)
    d = pi.combined(d_r, d_b, d_e, delta(x, sv, count, d_r, d_b, d_e), 1.0)
    if g is not None:
        d = d + g(x, sv, count, d_r, d_b, d_e, d)
    for _ in range(applications - 1):
        half = (d - plain) / 2
        d = d + 1.0 * delta(x, sv, count, d_r + half, d_b + half, d_e)
        if g is not None:
            d = d + g(x, sv, count, d_r, d_b, d_e, d)
    return d


class Composite(nn.Module):
    """The frozen delta and the trainable G, so the monitor and the checkpoints handle one object. train() keeps delta in eval."""

    def __init__(self, delta, g, applications=APPLICATIONS):
        super().__init__()
        self.delta, self.g, self.applications = delta, g, applications

    def train(self, mode=True):
        super().train(mode)
        self.delta.eval()
        return self


def denoiser(nets, composite, k, n, with_g=True):
    """D for paper1_sample.heun at count k for n pictures: the two-pass chain at every evaluation."""
    labels = ps.one_hot(k, n)
    count = torch.full((n,), k, device=DEV)

    def denoise(x, s, step, second=False):
        sv = s.expand(len(x))
        d_r, d_b, d_e = pi.expert_guesses(nets, x, sv, labels)
        return chain(composite.delta, composite.g if with_g else None, x, sv, count, d_r, d_b, d_e, composite.applications)
    return denoise


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def save_checkpoint(path, g, settings, update, val):
    torch.save({"g": {k: v.detach().cpu().clone() for k, v in g.state_dict().items()}, "band": g.band, "update": update,
                "validation_loss": val, "settings": settings, "delta_checkpoint": settings["delta_checkpoint"],
                "delta_sha256": settings["delta_sha256"], "applications": settings["applications"], "global_branch": True}, path)


def load_composite(path):
    ckpt = torch.load(path, map_location="cpu")
    if not ckpt.get("global_branch"):
        raise SystemExit(f"{path} is not a global-branch checkpoint (paper1_global_branch.py train)")
    delta, _ = pi.load_interaction(ckpt["delta_checkpoint"])
    g = GlobalBranch(ckpt["band"])
    g.load_state_dict(ckpt["g"])
    g = g.to(DEV).eval().requires_grad_(False)
    return Composite(delta, g, ckpt["applications"]).eval(), {k: v for k, v in ckpt.items() if k != "g"}


def atomic_save(obj, path):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def parse_band(text):
    if text == "none":
        return None
    lo, hi = (float(v) for v in text.split(","))
    if not 0 < lo < hi:
        raise SystemExit("--band must be lo,hi with 0 < lo < hi, or none")
    return (lo, hi)


# ---------------------------------------------------------------------------------------------------------------------------------------
# The monitor hook: paper1_monitor samples with paper1_interaction.interaction_denoiser, which knows nothing of G


def global_monitor(nets, encoder, folder, wb, args):
    import paper1_monitor

    class GlobalMonitor(paper1_monitor.MethodAMonitor):
        @torch.no_grad()
        def draw(self, model):
            if not isinstance(model, Composite):              # the reference line: Method A, drawn by the parent class
                return super().draw(model)
            t = ps.sigmas()
            images = {}
            for k in ps.COUNTS:
                out = []
                for batch in ps.batches(self.seeds[k], self.batch):
                    x, _ = ps.starting_noise(batch)
                    out.append(ps.to_uint8(self.encoder, ps.heun(denoiser(self.nets, model, k, len(batch)), x, t)))
                images[k] = np.concatenate(out)
            return images

    return GlobalMonitor(nets, encoder, folder, wb, seeds=args.eval_seeds, split=args.eval_split, reference=args.eval_reference,
                         batch=args.eval_batch)


# ---------------------------------------------------------------------------------------------------------------------------------------
# train


@torch.no_grad()
def validation_loss(nets, composite, val, batch=128):
    """paper1_interaction.validation_loss's arithmetic on the composed chain: mean lambda(sigma) (D - x0)^2."""
    x0, counts, sigma, noise = val
    total, n = 0.0, 0
    for i in range(0, len(x0), batch):
        xb, cb, sb = x0[i:i + batch].to(DEV), counts[i:i + batch].to(DEV), sigma[i:i + batch].to(DEV)
        xt = xb + sb.view(-1, 1, 1, 1) * noise[i:i + batch].to(DEV)
        d_r, d_b, d_e = pi.expert_guesses(nets, xt, sb, *pi.count_labels(cb))
        d = chain(composite.delta, composite.g, xt, sb, cb, d_r, d_b, d_e, composite.applications)
        total += float((pi.loss_weight(sb.view(-1, 1, 1, 1)) * (d - xb) ** 2).sum())
        n += xb.numel()
    return total / max(1, n)


@torch.no_grad()
def identity_on_batch(nets, composite, x0, count, sigma, noise):
    """Largest absolute difference between the chain with the untrained G and paper1_interaction's twice-per-step D on one batch."""
    xt = x0 + sigma.view(-1, 1, 1, 1) * noise
    d_r, d_b, d_e = pi.expert_guesses(nets, xt, sigma, *pi.count_labels(count))
    ours = chain(composite.delta, composite.g, xt, sigma, count, d_r, d_b, d_e, composite.applications)
    plain = pi.combined(d_r, d_b, d_e)
    ref = pi.combined(d_r, d_b, d_e, composite.delta(xt, sigma, count, d_r, d_b, d_e), 1.0)
    for _ in range(composite.applications - 1):
        half = (ref - plain) / 2
        ref = ref + 1.0 * composite.delta(xt, sigma, count, d_r + half, d_b + half, d_e)
    return float((ours - ref).abs().max())


def cmd_train(args):
    folder = ps.run_dir(args)
    pos_dir = pdisc.resolve(args.root, args.positives)
    pics, counts, names = pdisc.load_folder(pos_dir)
    train_idx, val_idx = pi.split_scenes(pics, names)
    if {names[i] for i in train_idx} & {names[i] for i in val_idx}:
        raise SystemExit("scenes on both sides of the split")
    tr_x, tr_c = pics[train_idx], counts[train_idx]
    val = pi.validation_set(pics[val_idx], counts[val_idx])
    nets, encoder = ps.load_three(args)
    delta_path = pdisc.resolve(args.root, args.delta)
    delta, delta_record = pi.load_interaction(delta_path)

    torch.manual_seed(args.seed)
    g = GlobalBranch(parse_band(args.band)).to(DEV).train()
    composite = Composite(delta, g).train()
    opt = torch.optim.Adam(g.parameters(), lr=args.lr, betas=pi.BETAS)
    settings = {"positives": str(args.positives), "positives_count": len(names), "train_scenes": len(train_idx),
                "validation_scenes": len(val_idx), "split_rule": "paper1_interaction.split_scenes, unchanged",
                "updates": args.updates, "batch": args.batch, "lr": args.lr, "betas": list(pi.BETAS), "seed": args.seed,
                "P_mean": pi.P_MEAN, "P_std": pi.P_STD, "sigma_data": pi.SIGMA_DATA, "loss_source": pi.LOSS_SOURCE,
                "val_every": args.val_every, "val_draws": pi.VAL_DRAWS, "val_seed": pi.VAL_SEED,
                "delta_checkpoint": str(delta_path), "delta_sha256": file_sha256(delta_path),
                "delta_update": delta_record.get("update"), "delta_weights_frozen": pi.weight_count(delta),
                "applications": APPLICATIONS, "g_weights": g_weight_count(g),
                "uncertainty_weights": g_weight_count(g, True) - g_weight_count(g),
                "g_shape": {"width": G_WIDTH, "dim": G_DIM, "emb": G_EMB, "layers": G_LAYERS, "heads": G_HEADS, "mlp": G_MLP,
                            "grid": GRID, "inputs": "c_in x, D_red, D_blue, D_empty, d after delta in the same pass (15 channels)"},
                "band": g.band, "band_edge_ln_sigma": BAND_EDGE,
                "window_rule": "G times sigmoid((ln s - ln lo)/edge) * sigmoid((ln hi - ln s)/edge), in training and sampling",
                "chain_rule": "pass 1: d = plain + delta; d += G(d). pass 2: c = d - plain; d += delta(D_red + c/2, D_blue + c/2, "
                              "D_empty); d += G(d). Trained through the same chain.",
                "red_net": args.red_net, "blue_net": args.blue_net, "empty_net": args.empty_net}
    if settings["g_weights"] > 2_000_000:
        raise SystemExit(f"G has {settings['g_weights']:,} weights, over 2 million")
    resume_path = folder / "resume.pt"
    state = None
    if resume_path.is_file() and not args.fresh:
        state = torch.load(resume_path, map_location="cpu")
        g.load_state_dict(state["g"])
        opt.load_state_dict(state["opt"])
        print(json.dumps({"resumed_from_update": state["update"], "best_update": state["best"]["update"]}), flush=True)
    else:                                                    # G starts at zero: the chain must equal Method A twice per step exactly
        gen0 = torch.Generator().manual_seed(args.seed + 7)
        idx = torch.randint(len(tr_x), (min(args.batch, 32),), generator=gen0)
        sig = pi.draw_sigma(len(idx), gen0)
        nz = torch.randn((len(idx), 3, 64, 64), generator=gen0)
        diff = identity_on_batch(nets, composite, tr_x[idx].to(DEV), tr_c[idx].to(DEV), sig.to(DEV), nz.to(DEV))
        settings["identity_at_start_max_abs_diff"] = diff
        print(json.dumps({"identity_at_start_max_abs_diff": diff}), flush=True)
        if diff != 0.0:
            raise SystemExit("the untrained G does not leave Method A twice per step unchanged")
    print(json.dumps(settings), flush=True)
    wb = None
    if args.wandb:
        try:
            import wandb
            wb = wandb.init(entity=pi.WANDB_ENTITY, project=pi.WANDB_PROJECT, job_type="paper1-global-branch",
                            id=state.get("wandb_id") if state else None, resume="allow", config=settings, **pi.wandb_labels(args))
            if getattr(args, "wandb_title", None):
                wb.config.update({"code_name": args.run}, allow_val_change=True)
        except Exception as error:
            print(json.dumps({"wandb": f"not logging: {error}"}), flush=True)
    monitor = None
    if args.eval_every > 0:
        monitor = global_monitor(nets, encoder, folder, wb, args)
        if state and state.get("monitor"):
            monitor.seconds, monitor.evaluations = state["monitor"]

    gen = torch.Generator().manual_seed(args.seed)
    if state:
        gen.set_state(state["gen"])
        val_curve, best, losses = state["val_curve"], state["best"], state["losses"]
        start, rate, elapsed, resumes = state["update"] + 1, state["rate"], state["elapsed"], state.get("resumes", 0) + 1
    else:
        val_curve, best, losses = [], {"update": None, "validation_loss": math.inf}, []
        start, rate, elapsed, resumes = 1, None, 0.0, 0

    def validate(update):
        composite.eval()
        v = validation_loss(nets, composite, val)
        composite.train()
        val_curve.append({"update": update, "validation_loss": round(v, 6)})
        if v < best["validation_loss"]:
            best.update(update=update, validation_loss=v)
            save_checkpoint(folder / "g.pt", g, settings, update, v)
        print(json.dumps({"update": update, "validation_loss": round(v, 6), "best_update": best["update"]}), flush=True)
        if wb is not None:
            wb.log({"validation_loss": v}, step=update)

    if not state:
        validate(0)                                          # G is 0 here: Method A twice per step's own validation loss
        if monitor is not None:
            monitor.evaluate(composite, 0)
    begin = time.time() - elapsed
    for update in range(start, args.updates + 1):
        idx = torch.randint(len(tr_x), (args.batch,), generator=gen)                 # Method A's draws, in Method A's order
        sigma = pi.draw_sigma(args.batch, gen)
        noise = torch.randn((args.batch, 3, 64, 64), generator=gen)
        x0, cb, s = tr_x[idx].to(DEV), tr_c[idx].to(DEV), sigma.to(DEV)
        s4 = s.view(-1, 1, 1, 1)
        xt = x0 + s4 * noise.to(DEV)
        with torch.no_grad():
            d_r, d_b, d_e = pi.expert_guesses(nets, xt, s, *pi.count_labels(cb))
        d = chain(delta, g, xt, s, cb, d_r, d_b, d_e, APPLICATIONS)
        logvar = g.logvar(s)
        loss = ((pi.loss_weight(s4) / logvar.exp()) * (d - x0) ** 2 + logvar).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
        if wb is not None and update % 10 == 0:
            wb.log({"loss": float(np.mean(losses[-10:]))}, step=update)
        if update % args.print_every == 0:
            print(json.dumps({"update": update, "loss": round(float(np.mean(losses[-args.print_every:])), 5)}), flush=True)
        if update == pdisc.TIMING_UPDATES and resumes == 0:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            rate = (time.time() - begin) / update
            pdisc.stop_if_over(folder, {"stage": "p1ae-global-branch-train", "seconds_per_update": round(rate, 5),
                                        "hours_per_1000_updates": round(rate * 1000 / 3600, 4), "updates": args.updates,
                                        "already_gpu_hours": 0.0, "other_gpu_hours": 0.0,
                                        "projected_gpu_hours": pdisc.projection(rate, args.updates, 0.0, 0.0)},
                               stop_override=args.gpu_hours_stop)
        if update % args.val_every == 0 or update == args.updates:
            validate(update)
        if monitor is not None and (update % args.eval_every == 0 or update == args.updates):
            monitor.evaluate(composite, update)
        if update % args.resume_every == 0 and update < args.updates:
            atomic_save({"g": g.state_dict(), "opt": opt.state_dict(), "gen": gen.get_state(), "update": update, "losses": losses,
                         "val_curve": val_curve, "best": best, "rate": rate, "elapsed": time.time() - begin, "resumes": resumes,
                         "wandb_id": wb.id if wb is not None else None,
                         "monitor": (monitor.seconds, monitor.evaluations) if monitor is not None else None}, resume_path)
        if args.stop_after and update >= args.stop_after:   # test only: imitate a node failure
            print(json.dumps({"stopped_for_test_at": update}), flush=True)
            return
    seconds = time.time() - begin
    every = pi.LOSS_CURVE_EVERY
    result = {"updates": args.updates, "seconds": round(seconds, 1), "seconds_per_update_first_200": rate, "resumes": resumes,
              "loss_curve_every": every,
              "loss_curve": [round(float(np.mean(losses[i:i + every])), 6) for i in range(0, len(losses), every)],
              "validation_curve": val_curve, "validation_loss_method_a_twice": val_curve[0]["validation_loss"],
              "best_update": best["update"], "best_validation_loss": round(best["validation_loss"], 6),
              "checkpoint": str(folder / "g.pt"), "settings": settings, "device": ps.device_name(),
              "wandb_run": wb.url if wb is not None else None}
    if monitor is not None:
        result["monitor"] = monitor.summary(seconds)
    save_checkpoint(folder / "g-final.pt", g, settings, args.updates, val_curve[-1]["validation_loss"])
    (folder / "train.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({k: result[k] for k in ("updates", "seconds", "best_update", "best_validation_loss",
                                             "validation_loss_method_a_twice")}), flush=True)
    if wb is not None:
        wb.finish()


# ---------------------------------------------------------------------------------------------------------------------------------------
# check: the untrained G leaves Method A twice per step unchanged, on full samples


@torch.no_grad()
def cmd_check(args):
    folder = ps.run_dir(args)
    nets, encoder = ps.load_three(args)
    delta, _ = pi.load_interaction(pdisc.resolve(args.root, args.delta))
    torch.manual_seed(0)
    g = GlobalBranch(parse_band(args.band)).to(DEV).eval()
    composite = Composite(delta, g).eval()
    t = ps.sigmas()
    seeds = ps.parse_seeds(args.seeds)
    rows = []
    for k in ps.COUNTS:
        x, _ = ps.starting_noise(seeds)
        ours = ps.heun(denoiser(nets, composite, k, len(seeds)), x.clone(), t)
        ref = ps.heun(pi.interaction_denoiser(nets, delta, k, len(seeds), applications=APPLICATIONS), x.clone(), t)
        a, b = ps.to_uint8(encoder, ours), ps.to_uint8(encoder, ref)
        rows.append({"count": k, "seeds": seeds, "max_abs_diff_float": float((ours - ref).abs().max()),
                     "pictures_identical": int(sum(np.array_equal(a[i], b[i]) for i in range(len(seeds)))),
                     "pictures": len(seeds)})
        ps.save(a, folder / f"count-{k}", seeds)
    w = {f"{float(s):.3f}": round(float(window(torch.tensor([float(s)]), g.band)), 4) for s in t[:-1]}
    out = {"g_weights": g_weight_count(g), "uncertainty_weights": g_weight_count(g, True) - g_weight_count(g),
           "delta_weights_frozen": pi.weight_count(delta), "band": g.band, "window_per_sampler_sigma": w, "identity": rows,
           "identical": all(r["max_abs_diff_float"] == 0.0 for r in rows), "device": ps.device_name()}
    (folder / "check.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out), flush=True)
    if not out["identical"]:
        raise SystemExit("the untrained G changed Method A twice per step")


# ---------------------------------------------------------------------------------------------------------------------------------------
# sample


@torch.no_grad()
def cmd_sample(args):
    folder = ps.run_dir(args)
    nets, encoder = ps.load_three(args)
    composite, record = load_composite(pdisc.resolve(args.root, args.checkpoint))
    t = ps.sigmas()
    pictures, begin = 0, time.time()
    for k in ps.parse_counts(args.counts):
        for batch in ps.batches(ps.seeds_for(args, k), args.batch):
            x, _ = ps.starting_noise(batch)
            ps.save(ps.to_uint8(encoder, ps.heun(denoiser(nets, composite, k, len(batch)), x, t)), folder / f"count-{k}", batch)
            pictures += len(batch)
    seconds = time.time() - begin
    ps.log_json(folder, "timing", {"stage": "p1ae-global-branch-sample", "checkpoint": args.checkpoint,
                                   "checkpoint_update": record.get("update"), "delta_checkpoint": record.get("delta_checkpoint"),
                                   "applications": record.get("applications"), "band": record.get("band"),
                                   "chain_rule": record.get("settings", {}).get("chain_rule"), "counts": args.counts,
                                   "seed_choice": {"seeds": args.seeds, "split": args.split, "set": args.set, "side": args.side,
                                                   "limit": args.limit},
                                   "pictures": pictures, "seconds": round(seconds, 1),
                                   "seconds_per_picture": round(seconds / max(1, pictures), 4), "device": ps.device_name()})


# ---------------------------------------------------------------------------------------------------------------------------------------


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)

    def common(p, batch):
        p.add_argument("--run", required=True, help="outputs go to <root>/<run>/")
        p.add_argument("--root", default=str(ps.PAPER1_ROOT))
        p.add_argument("--red-net", default=str(ps.RED_NET))
        p.add_argument("--blue-net", default=str(ps.BLUE_NET))
        p.add_argument("--empty-net", default=str(ps.EMPTY_NET))
        p.add_argument("--edm2", default=str(ps.EDM2_DIR))
        p.add_argument("--batch", type=int, default=batch)
        return p

    p = common(sub.add_parser("check"), 8)
    p.add_argument("--delta", default=str(DELTA_CHECKPOINT))
    p.add_argument("--band", default=f"{BAND[0]},{BAND[1]}", help="lo,hi of G's noise window, or none (default %(default)s)")
    p.add_argument("--seeds", default="20000-20003")

    p = common(sub.add_parser("train"), pi.BATCH)
    p.add_argument("--positives", default=str(POSITIVES))
    p.add_argument("--delta", default=str(DELTA_CHECKPOINT), help="Method A's correction, frozen (default %(default)s)")
    p.add_argument("--band", default=f"{BAND[0]},{BAND[1]}", help="lo,hi of G's noise window, or none (default %(default)s)")
    p.add_argument("--updates", type=int, default=UPDATES)
    p.add_argument("--lr", type=float, default=pi.LR)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--val-every", type=int, default=pi.VAL_EVERY)
    p.add_argument("--print-every", type=int, default=250)
    p.add_argument("--resume-every", type=int, default=RESUME_EVERY)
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
    p.add_argument("--eval-batch", type=int, default=64)
    p.add_argument("--eval-split", default=str(ps.PAPER1_ROOT / "paper1-first-lone-red" / "split.json"))
    p.add_argument("--eval-reference", default=str(DELTA_CHECKPOINT))

    p = common(sub.add_parser("sample"), ps.BATCH)
    p.add_argument("--checkpoint", required=True, help="g.pt from train (it names the frozen delta it was trained beside)")
    p.add_argument("--counts", default="1,2,3")
    p.add_argument("--seeds")
    p.add_argument("--split")
    p.add_argument("--set", choices=ps.SEED_SETS)
    p.add_argument("--side", choices=["touching", "apart"], default="touching")
    p.add_argument("--limit", type=int)
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    return {"check": cmd_check, "train": cmd_train, "sample": cmd_sample}[args.stage](args)


if __name__ == "__main__":
    sys.exit(main() or 0)
