#!/usr/bin/env python3
"""Paper 1, design D53 study 4: a VAE latent where each label owns its coordinates, on Coloured MNIST
(artifacts/notes/paper-1-investigation/review-experiment-designs.md: section "2026-12-10 03:08 UTC: D53, separating marginal bias
from interaction", subsection "Study 4", commit 75ec9423; section "2026-12-10 03:18 UTC: D53 study 4 amended before any of it runs",
commit 57e3af36; section "2026-12-10 03:25 UTC: D53 studies 4 and 2 amended for the seen half's label correlation", commit b64244e5).
The bars, the reference checks and the predictions are the design's and are copied into the constants below before anything trains;
this file writes numbers and the comparisons against those bars. It imports paper1_d44.py, paper1_d48.py and paper1_sample.py and
changes none of them.

Choices the design leaves open, fixed here before anything trains:
  Data        D44's data.npz: the VAEs, the probes' training half and the latent experts use D44's seen-half training pictures
              (train_idx, 54,000); every score uses D44's held-out validation pictures of seen pairs (val_idx, 6,000, never trained
              on), on the encoder's mean code. Pictures are the 28 by 28 crops, 0 to 1.
  VAE         one encoder and decoder for all three arms: conv 3-32-64 (4 by 4, stride 2) to 256 to a 20-number mean and log
              variance; the decoder mirrors it with a sigmoid output; reconstruction is the Bernoulli cross-entropy summed over
              the 2,352 values. Adam 1e-3, batch 256, VAE_EPOCHS epochs, seed VAE_SEED.
                split   code numbers 0 to 15 are the shape code, 16 to 19 the colour code. Loss: reconstruction + KL + OWN_WEIGHT x
                        (cross-entropy of a linear head digit <- shape code, and colour <- colour code) + ADV_WEIGHT x (cross-entropy
                        of the gradient-reversed heads: colour <- (shape code, true digit) and digit <- (colour code, true colour)).
                        The reversed heads are two-layer MLPs of 128 units; the reversed gradient reaches the code only (03:25 item
                        2). Every head reads the mean code.
                beta    reconstruction + 4 x KL, no labels.
                factor  reconstruction + KL + 10 x the total-correlation estimate of a discriminator (20-512-512-2, Adam 1e-4,
                        betas 0.5 and 0.9) between sampled codes and their dimension-wise permutation over the batch, no labels.
  Ideal code  the reference of 03:25 items 1 and 4: 16 numbers carrying only the digit (a fixed random embedding of the digit) and
              4 only the colour, plus Gaussian noise of 0.05, from IDEAL_SEED. It goes through every score.
  Groups      split: its own 16 and 4. beta and factor: each of the 20 numbers goes to the factor with the larger DCI importance;
              those assigned the digit form the shape group, the rest the colour group (03:18 item 5).
  DCI         Locatello et al.'s computation: per factor, sklearn's GradientBoostingClassifier (defaults, random_state 0) fitted
              on DCI_FIT of the validation codes and tested on the rest; importance = the trees' feature importances;
              disentanglement and completeness as Locatello's code; informativeness = mean test accuracy over the two factors.
  MIG         Locatello's: each number discretised into 20 equal-width bins (np.histogram edges), mutual information with each
              factor, the gap between the two largest over the factor's entropy, mean over the two factors.
  Gain probe  03:25 item 1: probe A gets (standardised group code, one-hot own true label), probe B the one-hot own label alone;
              both a 128-unit two-layer MLP (Adam 1e-3, batch 256, PROBE_EPOCHS epochs, seed s for weights and order), trained
              on the training pictures' codes and tested on the validation pictures. Gain = A - B, mean over seeds 0, 1, 2.
              Beside it, deciding nothing: 03:18's unconditional probe (the group code alone).
  Independence  KSG estimator 1 (Kraskov et al., k = 5, max norm, every number standardised) between shape and colour group on
              KSG_N validation codes, against 20 shufflings of the colour codes within each (digit, colour) cell (seeds 1 to 20);
              independent given the labels when the estimate is at most the shuffles' 95th percentile. The discriminator version:
              a 128-unit two-layer MLP tells true pairs from a within-cell shuffle (trained on 4/5 of the images, the estimate is
              its mean logit on the held-out fifth's true pairs, a density-ratio estimate of the mutual information); its
              baseline is the same with a second within-cell shuffle in place of the true pairs, 20 times.
  Swap gate   for each of the 50 unseen pairs (d, c), 20 times: a validation picture of digit d and one of colour c, drawn by
              SWAP_SEED; the shape group's numbers from the first, the colour group's from the second, decoded from mean codes and
              read by D44's scorer. Gate: both right on at least 0.80 (study 4 as registered). Reconstructions of the validation
              pictures are read the same way beside it, deciding nothing.
  Experts     D44's EDM2 recipe adapted to 20 numbers (study 4's "a small network"): EDM's preconditioning with sigma_data 0.5,
              EDM2's loss (log-normal sigma, P_mean -0.8, P_std 1.6 as edm2-img64-xs, the learned log-variance weighting), batch
              256, 2,000,896 samples (7,816 updates), seed 20261124, EDM2's learning-rate shape (the scaled ramp and the
              35,000-batch decay) and its power-function EMA at 0.100, the final EMA kept. The network is a residual MLP (width
              512, 4 blocks, LayerNorm and SiLU) with Fourier noise features and a linear label embedding; Adam 1e-3 with betas
              0.9 and 0.99 (EDM2's 0.012 belongs to its magnitude-preserving layers). Inputs: the split VAE's mean codes of the
              training pictures, each number standardised over the training codes and multiplied by 0.5 (EDM2's pixel scale).
              Labels: the digit expert the digit, the colour expert the colour, the unconditioned model none.
  Sampling    D44's 32-step Heun (paper1_sample.heun, sigma 80 to 0.002) on the 20 numbers, starting noise per seed from a CUDA
              generator seeded with the seed (EDM2's StackedRandomGenerator rule) times 80, plain sum D_digit + D_colour -
              D_uncond, D48's corrector (paper1_sample.push_corrector, K 20, size 0.05, noise from a CPU generator seeded 200,000 +
              seed). Requests: D44's 5,000 unseen seeds (paper1_d48.seeds_of("unseen")), the same requests as D48's pixel plain sum
              at K 20. Beside, deciding nothing: the latent plain sum at K 0 on the same seeds, and K 20 on D48's 1,000 seen seeds.
  Read        D44's scorer on the decoded pictures; D48's pixel plain-sum pictures at K 20 re-scored from their npz (must give
              0.637); the latent minus the pixel per combination, 10,000 bootstrap resamples of the 50 combinations (seed
              BOOTSTRAP_SEED), 95 percent percentile interval.
  Oracle      03:18 item 6 with D50 stage A's digit-expert pictures (paper1-d50-a/digit.npz, 200 per digit): for each unseen pair
              (d, c), the first 100 pictures of digit d, greyed (maximum over channels) and repainted: pixels above 0.5 of 255
              take colour c's RGB, the rest black (D44's colouring rule). Deciding nothing; the read names the source.

Subcommands (outputs under /datasets/mmolefe/poe_repair_min/paper1/<run>/, run paper1-d53v or paper1-d53v-smoke; nothing is
overwritten; a stage whose output exists says so and returns):
  ideal       the ideal code through the gain probe, DCI, MIG and independence; exits 1 if its gain exceeds 0.01 on either side
  vae-train   --arm split | beta | factor
  scores      --arm ...: DCI, MIG, the gain probe, independence, PCA, the swap gate; waits for the ideal reference
  experts     the three latent experts on the split latent; records a stop and returns if the split swap gate is below 0.80
  sample      --set unseen | seen --k 20 | 0
  wait        waits for files under the run (the read waits for the other arms' scores)
  read        every number the design names, against the bars; d53v-read.json, d53v-read.md and the three sheets
--smoke shrinks every size (a check of the code, never read).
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
import paper1_d44 as d44  # noqa: E402
import paper1_d48 as d48  # noqa: E402

DEV = ps.DEV
ROOT = ps.PAPER1_ROOT
DESIGN = ("review-experiment-designs.md, D53 study 4 (commit 75ec9423), amended at 57e3af36 (03:18) and b64244e5 (03:25)")
D50A_DIGIT = ROOT / "paper1-d50-a" / "digit.npz"
ARMS = ("split", "beta", "factor")
ARM_NAMES = {"ideal": "Ideal code (reference)", "split": "Supervised split VAE", "beta": "beta-VAE, beta 4 (no labels)",
             "factor": "FactorVAE, gamma 10 (no labels)", "strong": "Split VAE, stronger adversary"}

# ---------------------------------------------------------------------------------------------------------------------------------------
# The design, copied before anything trains

LATENT, SHAPE_DIM, COLOUR_DIM = 20, 16, 4
BETA_B, GAMMA_F = 4.0, 10.0
SWAP_GATE = 0.80              # study 4: "If both are right on under 0.80 ... the study stops there"
SWAP_PER_PAIR = 20
GAIN_BAR = 0.03               # 03:25 item 1: "gain at most 0.03 on each, or the latent is not separated"
IDEAL_GAIN_MAX = 0.01         # 03:25 item 1: "its gain must be at most 0.01, or the probe is fixed before any VAE is read"
PROBE_SEEDS = (0, 1, 2)
KSG_K, KSG_N, SHUFFLES = 5, 5000, 20
INDEPENDENT_PCT = 95
PIXEL_PLAIN_K20 = 0.637       # D48's pixel plain sum with the corrector, unseen both right
SUPPORT_LEAD = 0.10           # study 4: "beats ... by at least 0.10 on unseen both-right, interval over the 50 combinations above 0"
NULL_BAND = 0.05              # study 4: "Null: within 0.05"
INTERVAL = 95.0
BOOTSTRAP, BOOTSTRAP_SEED = 10000, 5301
BAR_TEXT = ("Swap gate: the shape code of a digit-d picture with the colour code of a colour-c picture, decoded, on all 50 unseen pairs "
            "20 each; both right under 0.80 stops the study. Separated: the probe gain (probe given code and own true label minus "
            "probe given the label alone, mean over seeds 0 to 2) at most 0.03 each way; a latent that is not separated has its "
            "composition read reported, labelled so, and cannot support Bradley's condition. The ideal code's gain must be at most "
            "0.01. Supports Bradley's condition: the latent plain sum with D48's corrector beats the pixel plain sum with the "
            "corrector (0.637) by at least 0.10 on unseen both-right, the 95 percent interval over the 50 combinations above 0, and "
            "the latent separated. Null: within 0.05. Beside, deciding nothing: DCI, MIG, independence given the labels, the "
            "unsupervised arms, the oracle.")
PREDICTION = ("The gate passes at about 0.6; if it passes, supports at about 0.6. The supervised latent: gain 0.00 to 0.02 on each "
              "(separated, at about 0.6), mutual information inside the within-cell baseline, DCI within 0.1 of the ideal code's. "
              "The unsupervised arms: gain above 0.10 and the swap gate failing, at about 0.7.")

# Fixed here (not the design's numbers; the design leaves them open)
VAE_EPOCHS, VAE_BATCH, VAE_LR, VAE_SEED = 40, 256, 1e-3, 0
OWN_WEIGHT, ADV_WEIGHT = 10.0, 10.0
FACTOR_DISC_LR = 1e-4
PROBE_EPOCHS, PROBE_BATCH, PROBE_LR = 20, 256, 1e-3
DCI_FIT = 4000                # of the 6,000 validation codes; the rest test
MIG_BINS = 20
IDEAL_SEED, IDEAL_NOISE = 5302, 0.05
SWAP_SEED, KSG_SEED = 5303, 5304
DISC_EPOCHS = 30
# the latent experts: D44's EDM2 recipe adapted
EXPERT_SEED, EXPERT_BATCH, EXPERT_NIMG = 20261124, 256, 2000896
P_MEAN, P_STD, SIGMA_DATA = -0.8, 1.6, 0.5
EXPERT_LR, EXPERT_BETAS, EXPERT_DECAY_BATCHES = 1e-3, (0.9, 0.99), 35000
EXPERT_RAMP_IMAGES = 10e6 * EXPERT_NIMG / (1024 << 20)   # edm2_scaled_ramp.py's rule
EMA_STD = 0.100
WIDTH, BLOCKS, FOURIER = 512, 4, 64
K_MAIN, CORR_SIZE = 20, 0.05
SEALED = (90000, 91999)
ORACLE_PER_PAIR = 100
SMOKE = False


def set_smoke():
    global SMOKE, VAE_EPOCHS, PROBE_EPOCHS, DCI_FIT, KSG_N, SHUFFLES, DISC_EPOCHS, EXPERT_NIMG, SWAP_PER_PAIR, ORACLE_PER_PAIR, BOOTSTRAP
    SMOKE = True
    VAE_EPOCHS, PROBE_EPOCHS, DCI_FIT, KSG_N, SHUFFLES, DISC_EPOCHS = 1, 1, 300, 400, 3, 2
    EXPERT_NIMG, SWAP_PER_PAIR, ORACLE_PER_PAIR, BOOTSTRAP = 256 * 40, 2, 4, 200


# ---------------------------------------------------------------------------------------------------------------------------------------
# helpers


def folder(run, *parts):
    f = ROOT.joinpath(run, *parts)
    f.mkdir(parents=True, exist_ok=True)
    return f


def write_json(path, obj):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1) + "\n")
    tmp.replace(path)


def log(**kw):
    print(json.dumps(kw), flush=True)


_DATA = {}


def data():
    """D44's pictures (28 by 28, uint8) and labels: training (seen half) and validation (held-out seen pairs)."""
    if not _DATA:
        z = d44.load_data()
        tr, va = z["train_idx"], z["val_idx"]
        if SMOKE:
            tr, va = tr[:3000], va[:1200]
        _DATA.update(tr_x=z["train_x"][tr], tr_d=z["train_digit"][tr], tr_c=z["train_colour"][tr],
                     va_x=z["train_x"][va], va_d=z["train_digit"][va], va_c=z["train_colour"][va])
    return _DATA


def to_t(x_uint8):
    return torch.from_numpy(np.ascontiguousarray(x_uint8)).permute(0, 3, 1, 2).float() / 255.0


def to_uint8(p):
    return (p.clamp(0, 1) * 255).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()


def unseen_pairs():
    seen = json.loads(d44.SEEN_JSON.read_text())
    return [tuple(x) for x in seen["unseen"]]


# ---------------------------------------------------------------------------------------------------------------------------------------
# the VAE


class GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -g


class VAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = nn.Sequential(nn.Conv2d(3, 32, 4, 2, 1), nn.ReLU(), nn.Conv2d(32, 64, 4, 2, 1), nn.ReLU(), nn.Flatten(),
                                 nn.Linear(64 * 49, 256), nn.ReLU(), nn.Linear(256, 2 * LATENT))
        self.dec_in = nn.Sequential(nn.Linear(LATENT, 256), nn.ReLU(), nn.Linear(256, 64 * 49), nn.ReLU())
        self.dec = nn.Sequential(nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.ReLU(), nn.ConvTranspose2d(32, 3, 4, 2, 1))

    def encode(self, x):
        h = self.enc(x)
        return h[:, :LATENT], h[:, LATENT:].clamp(-12, 8)

    def decode_logits(self, z):
        return self.dec(self.dec_in(z).view(-1, 64, 7, 7))

    def decode(self, z):
        return torch.sigmoid(self.decode_logits(z))


def mlp(i, o, h=128):
    return nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Linear(h, o))


class SplitHeads(nn.Module):
    def __init__(self):
        super().__init__()
        self.own_digit = nn.Linear(SHAPE_DIM, 10)
        self.own_colour = nn.Linear(COLOUR_DIM, 10)
        self.adv_colour = mlp(SHAPE_DIM + 10, 10)    # colour <- (shape code, true digit)
        self.adv_digit = mlp(COLOUR_DIM + 10, 10)    # digit <- (colour code, true colour)


def cmd_vae_train(args):
    out = folder(args.run, f"vae-{args.arm}")
    if (out / "codes.npz").exists():
        log(already_trained=str(out))
        return
    D = data()
    x = to_t(D["tr_x"])
    dg, co = torch.from_numpy(D["tr_d"]), torch.from_numpy(D["tr_c"])
    torch.manual_seed(VAE_SEED)
    vae = VAE().to(DEV)
    heads = SplitHeads().to(DEV) if args.arm == "split" else None
    params = list(vae.parameters()) + (list(heads.parameters()) if heads else [])
    opt = torch.optim.Adam(params, lr=VAE_LR)
    disc = dopt = None
    if args.arm == "factor":
        disc = nn.Sequential(nn.Linear(LATENT, 512), nn.LeakyReLU(0.2), nn.Linear(512, 512), nn.LeakyReLU(0.2), nn.Linear(512, 2)).to(DEV)
        dopt = torch.optim.Adam(disc.parameters(), lr=FACTOR_DISC_LR, betas=(0.5, 0.9))
    gen = torch.Generator().manual_seed(VAE_SEED)
    curve, begin = [], time.time()
    for epoch in range(VAE_EPOCHS):
        order = torch.randperm(len(x), generator=gen)
        sums, n = {}, 0
        for i in range(0, len(x), VAE_BATCH):
            b = order[i:i + VAE_BATCH]
            xb, db, cb = x[b].to(DEV), dg[b].to(DEV), co[b].to(DEV)
            mu, lv = vae.encode(xb)
            z = mu + (0.5 * lv).exp() * torch.randn_like(mu)
            rec = F.binary_cross_entropy_with_logits(vae.decode_logits(z), xb, reduction="none").sum((1, 2, 3)).mean()
            kl = (0.5 * (mu ** 2 + lv.exp() - 1 - lv)).sum(1).mean()
            terms = {"reconstruction": rec, "kl": kl}
            if args.arm == "split":
                s, c = mu[:, :SHAPE_DIM], mu[:, SHAPE_DIM:]
                terms["own"] = F.cross_entropy(heads.own_digit(s), db) + F.cross_entropy(heads.own_colour(c), cb)
                terms["adversary"] = (F.cross_entropy(heads.adv_colour(torch.cat([GradReverse.apply(s), F.one_hot(db, 10).float()], 1)), cb)
                                      + F.cross_entropy(heads.adv_digit(torch.cat([GradReverse.apply(c), F.one_hot(cb, 10).float()], 1)), db))
                loss = rec + kl + OWN_WEIGHT * terms["own"] + ADV_WEIGHT * terms["adversary"]
            elif args.arm == "beta":
                loss = rec + BETA_B * kl
            else:
                logits = disc(z)
                terms["tc"] = (logits[:, 0] - logits[:, 1]).mean()
                loss = rec + kl + GAMMA_F * terms["tc"]
            opt.zero_grad()
            loss.backward()
            opt.step()
            if args.arm == "factor":
                zd = z.detach()
                zp = torch.stack([zd[torch.randperm(len(zd), device=DEV), j] for j in range(LATENT)], 1)
                dl = 0.5 * (F.cross_entropy(disc(zd), torch.zeros(len(zd), dtype=torch.long, device=DEV))
                            + F.cross_entropy(disc(zp), torch.ones(len(zp), dtype=torch.long, device=DEV)))
                dopt.zero_grad()
                dl.backward()
                dopt.step()
                terms["discriminator"] = dl
            for k, v in terms.items():
                sums[k] = sums.get(k, 0.0) + float(v) * len(b)
            n += len(b)
        row = {"epoch": epoch + 1, **{k: round(v / n, 4) for k, v in sums.items()}, "seconds": round(time.time() - begin, 1)}
        curve.append(row)
        log(**row)
    vae.eval()
    torch.save({"vae": vae.state_dict(), "heads": heads.state_dict() if heads else None, "arm": args.arm}, out / "vae.pt")
    tr_mu, va_mu = encode_all(vae, D["tr_x"]), encode_all(vae, D["va_x"])
    np.savez(out / "codes.npz", train=tr_mu, val=va_mu)
    write_json(out / "train.json", {"arm": args.arm, "curve": curve, "epochs": VAE_EPOCHS, "batch": VAE_BATCH, "lr": VAE_LR,
                                    "seed": VAE_SEED, "weights": {"own": OWN_WEIGHT, "adversary": ADV_WEIGHT, "beta": BETA_B,
                                                                  "gamma": GAMMA_F}, "seconds": round(time.time() - begin, 1),
                                    "device": ps.device_name(), "smoke": SMOKE})


@torch.no_grad()
def encode_all(vae, x_uint8):
    out = []
    for i in range(0, len(x_uint8), 1000):
        out.append(vae.encode(to_t(x_uint8[i:i + 1000]).to(DEV))[0].cpu())
    return torch.cat(out).numpy()


@torch.no_grad()
def decode_all(vae, z):
    out = []
    for i in range(0, len(z), 1000):
        out.append(to_uint8(vae.decode(torch.as_tensor(z[i:i + 1000], dtype=torch.float32, device=DEV))))
    return np.concatenate(out)


def load_vae(run, arm):
    ck = torch.load(ROOT / run / f"vae-{arm}" / "vae.pt", map_location="cpu")
    vae = VAE()
    vae.load_state_dict(ck["vae"])
    return vae.to(DEV).eval()


# ---------------------------------------------------------------------------------------------------------------------------------------
# the scores


def ideal_codes(digits, colours):
    rng = np.random.default_rng(IDEAL_SEED)
    es, ec = rng.normal(size=(10, SHAPE_DIM)), rng.normal(size=(10, COLOUR_DIM))
    return np.concatenate([es[digits], ec[colours]], 1)


def ideal_pair():
    D = data()
    rng = np.random.default_rng(IDEAL_SEED + 1)
    tr = ideal_codes(D["tr_d"], D["tr_c"]) + IDEAL_NOISE * rng.normal(size=(len(D["tr_d"]), LATENT))
    va = ideal_codes(D["va_d"], D["va_c"]) + IDEAL_NOISE * rng.normal(size=(len(D["va_d"]), LATENT))
    return tr, va


def probe_accuracy(xtr, ytr, xte, yte, seed):
    torch.manual_seed(seed)
    net = mlp(xtr.shape[1], 10).to(DEV)
    opt = torch.optim.Adam(net.parameters(), lr=PROBE_LR)
    xtr_t, ytr_t = torch.as_tensor(xtr, dtype=torch.float32), torch.as_tensor(ytr, dtype=torch.long)
    gen = torch.Generator().manual_seed(seed)
    for _ in range(PROBE_EPOCHS):
        order = torch.randperm(len(xtr_t), generator=gen)
        for i in range(0, len(order), PROBE_BATCH):
            b = order[i:i + PROBE_BATCH]
            loss = F.cross_entropy(net(xtr_t[b].to(DEV)), ytr_t[b].to(DEV))
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        pred = net(torch.as_tensor(xte, dtype=torch.float32, device=DEV)).argmax(1).cpu().numpy()
    return float((pred == yte).mean())


def standardise(tr, te):
    m, s = tr.mean(0), tr.std(0) + 1e-8
    return (tr - m) / s, (te - m) / s


def gain_probe(tr_codes, va_codes, shape_idx, colour_idx):
    """03:25 item 1, both ways, with 03:18's unconditional probe beside."""
    D = data()
    oh = lambda y: np.eye(10)[y]                          # noqa: E731
    out = {}
    for name, idx, own_tr, own_va, tgt_tr, tgt_va in (
            ("colour_from_shape_code", shape_idx, D["tr_d"], D["va_d"], D["tr_c"], D["va_c"]),
            ("digit_from_colour_code", colour_idx, D["tr_c"], D["va_c"], D["tr_d"], D["va_d"])):
        if len(idx) == 0:
            out[name] = {"group_empty": True, "gain": None, "separated_this_way": False}
            continue
        ctr, cva = standardise(tr_codes[:, idx], va_codes[:, idx])
        rows = []
        for s in PROBE_SEEDS:
            a = probe_accuracy(np.hstack([ctr, oh(own_tr)]), tgt_tr, np.hstack([cva, oh(own_va)]), tgt_va, s)
            b = probe_accuracy(oh(own_tr), tgt_tr, oh(own_va), tgt_va, s)
            u = probe_accuracy(ctr, tgt_tr, cva, tgt_va, s)
            rows.append({"seed": s, "code_and_own_label": round(a, 5), "own_label_alone": round(b, 5), "gain": round(a - b, 5),
                         "code_alone_unconditional": round(u, 5)})
            log(probe=name, **rows[-1])
        gain = float(np.mean([r["gain"] for r in rows]))
        out[name] = {"group_size": int(len(idx)), "per_seed": rows, "gain": round(gain, 5),
                     "unconditional_mean": round(float(np.mean([r["code_alone_unconditional"] for r in rows])), 5)}
    return out


def dci(va_codes):
    """Locatello et al.'s DCI on the validation codes (fit on the first DCI_FIT of a fixed order, test on the rest)."""
    from scipy.stats import entropy
    from sklearn.ensemble import GradientBoostingClassifier
    D = data()
    order = np.random.default_rng(KSG_SEED + 1).permutation(len(va_codes))
    fit, test = order[:DCI_FIT], order[DCI_FIT:]
    imp = np.zeros((va_codes.shape[1], 2))
    acc = []
    for j, y in enumerate((D["va_d"], D["va_c"])):
        m = GradientBoostingClassifier(random_state=0).fit(va_codes[fit], y[fit])
        imp[:, j] = np.abs(m.feature_importances_)
        acc.append(float(m.score(va_codes[test], y[test])))
    per_code = 1.0 - entropy(imp.T + 1e-11, base=2)
    code_w = imp.sum(1) / imp.sum()
    per_factor = 1.0 - entropy(imp + 1e-11, base=imp.shape[0])
    factor_w = imp.sum(0) / imp.sum()
    return {"disentanglement": round(float((per_code * code_w).sum()), 5), "completeness": round(float((per_factor * factor_w).sum()), 5),
            "informativeness_test_accuracy": {"digit": round(acc[0], 5), "colour": round(acc[1], 5), "mean": round(float(np.mean(acc)), 5)},
            "importance": np.round(imp, 5).tolist(), "fit_codes": int(len(fit)), "test_codes": int(len(test))}


def mig(va_codes):
    from sklearn.metrics import mutual_info_score
    D = data()
    disc = np.stack([np.digitize(va_codes[:, i], np.histogram(va_codes[:, i], MIG_BINS)[1][:-1]) for i in range(va_codes.shape[1])])
    gaps = {}
    for name, y in (("digit", D["va_d"]), ("colour", D["va_c"])):
        mi = np.array([mutual_info_score(y, disc[i]) for i in range(len(disc))])
        h = mutual_info_score(y, y)
        top = np.sort(mi)[::-1]
        gaps[name] = round(float((top[0] - top[1]) / h), 5)
    return {"mig": round(float(np.mean(list(gaps.values()))), 5), "per_factor": gaps, "bins": MIG_BINS}


def ksg(x, y, k=KSG_K):
    from scipy.spatial import cKDTree
    from scipy.special import digamma
    x = (x - x.mean(0)) / (x.std(0) + 1e-8)
    y = (y - y.mean(0)) / (y.std(0) + 1e-8)
    xy = np.hstack([x, y])
    eps = cKDTree(xy).query(xy, k=k + 1, p=np.inf)[0][:, -1]
    nx = cKDTree(x).query_ball_point(x, eps - 1e-12, p=np.inf, return_length=True) - 1
    ny = cKDTree(y).query_ball_point(y, eps - 1e-12, p=np.inf, return_length=True) - 1
    n = len(x)
    return float(digamma(k) + digamma(n) - np.mean(digamma(nx + 1) + digamma(ny + 1)))


def within_cell_shuffle(digits, colours, seed):
    rng = np.random.default_rng(seed)
    perm = np.arange(len(digits))
    for d in range(10):
        for c in range(10):
            idx = np.flatnonzero((digits == d) & (colours == c))
            if len(idx) > 1:
                perm[idx] = idx[rng.permutation(len(idx))]
    return perm


def disc_estimate(s, c, pos_perm, neg_perm, train_mask, seed):
    """Mean logit on held-out positive pairs of a classifier telling (s, c[pos_perm]) from (s, c[neg_perm])."""
    pos = np.hstack([s, c[pos_perm]])
    neg = np.hstack([s, c[neg_perm]])
    xtr = np.vstack([pos[train_mask], neg[train_mask]])
    ytr = np.r_[np.ones(train_mask.sum()), np.zeros(train_mask.sum())]
    m, sd = xtr.mean(0), xtr.std(0) + 1e-8
    torch.manual_seed(seed)
    net = mlp(xtr.shape[1], 1).to(DEV)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    xt = torch.as_tensor((xtr - m) / sd, dtype=torch.float32)
    yt = torch.as_tensor(ytr, dtype=torch.float32)
    gen = torch.Generator().manual_seed(seed)
    for _ in range(DISC_EPOCHS):
        order = torch.randperm(len(xt), generator=gen)
        for i in range(0, len(order), 256):
            b = order[i:i + 256]
            loss = F.binary_cross_entropy_with_logits(net(xt[b].to(DEV))[:, 0], yt[b].to(DEV))
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        return float(net(torch.as_tensor((pos[~train_mask] - m) / sd, dtype=torch.float32, device=DEV))[:, 0].mean())


def independence(va_codes, shape_idx, colour_idx):
    D = data()
    if len(shape_idx) == 0 or len(colour_idx) == 0:
        return {"group_empty": True}
    pick = np.sort(np.random.default_rng(KSG_SEED).permutation(len(va_codes))[:KSG_N])
    s, c = va_codes[pick][:, shape_idx], va_codes[pick][:, colour_idx]
    dg, co = D["va_d"][pick], D["va_c"][pick]
    est = ksg(s, c)
    shuf = [ksg(s, c[within_cell_shuffle(dg, co, j)]) for j in range(1, SHUFFLES + 1)]
    p95 = float(np.percentile(shuf, INDEPENDENT_PCT))
    train_mask = np.random.default_rng(KSG_SEED + 2).random(len(s)) < 0.8
    ident = np.arange(len(s))
    d_true = disc_estimate(s, c, ident, within_cell_shuffle(dg, co, 1000), train_mask, 0)
    d_base = [disc_estimate(s, c, within_cell_shuffle(dg, co, j), within_cell_shuffle(dg, co, 1000 + j), train_mask, j)
              for j in range(1, SHUFFLES + 1)]
    d95 = float(np.percentile(d_base, INDEPENDENT_PCT))
    return {"images": int(len(s)), "ksg_nats": round(est, 5), "ksg_within_cell_shuffles": [round(v, 5) for v in shuf],
            "ksg_shuffles_95th": round(p95, 5), "independent_given_labels_ksg": bool(est <= p95),
            "discriminator_nats": round(d_true, 5), "discriminator_shuffle_baseline": [round(v, 5) for v in d_base],
            "discriminator_baseline_95th": round(d95, 5), "independent_given_labels_discriminator": bool(d_true <= d95)}


def pca2(x):
    x = x - x.mean(0)
    if x.shape[1] == 1:
        return np.hstack([x, np.zeros_like(x)])
    u, s, vt = np.linalg.svd(x, full_matrices=False)
    return x @ vt[:2].T


def groups_for(arm, imp):
    if arm in ("split", "ideal", "strong"):
        return np.arange(SHAPE_DIM), np.arange(SHAPE_DIM, LATENT)
    imp = np.asarray(imp)
    digit_dims = np.flatnonzero(imp[:, 0] >= imp[:, 1])
    colour_dims = np.flatnonzero(imp[:, 0] < imp[:, 1])
    return digit_dims, colour_dims


def all_scores(tr_codes, va_codes, arm):
    t0 = time.time()
    res = {"dci": dci(va_codes)}
    log(stage="dci", arm=arm, seconds=round(time.time() - t0, 1), **{k: v for k, v in res["dci"].items() if k != "importance"})
    res["mig"] = mig(va_codes)
    sh, co = groups_for(arm, res["dci"]["importance"])
    res["groups"] = {"shape": sh.tolist(), "colour": co.tolist(),
                     "rule": "fixed 16 and 4" if arm in ("split", "ideal", "strong") else "each number to the factor of larger DCI importance"}
    res["gain_probe"] = gain_probe(tr_codes, va_codes, sh, co)
    g = [res["gain_probe"][k]["gain"] for k in ("colour_from_shape_code", "digit_from_colour_code")]
    res["separated"] = bool(all(x is not None and x <= GAIN_BAR for x in g))
    res["independence"] = independence(va_codes, sh, co)
    log(stage="scores", arm=arm, seconds=round(time.time() - t0, 1), separated=res["separated"], gains=g,
        ksg=res["independence"].get("ksg_nats"))
    return res, sh, co


def cmd_ideal(args):
    out = folder(args.run, "ideal")
    f = out / "ideal.json"
    if f.exists():
        r = json.loads(f.read_text())
        log(already=str(f), passes=r["probe_check_passes"])
        if not r["probe_check_passes"] and not SMOKE:
            raise SystemExit("the ideal code's gain exceeds 0.01; the probe is fixed before any VAE is read")
        return
    tr, va = ideal_pair()
    res, _, _ = all_scores(tr, va, "ideal")
    g = [res["gain_probe"][k]["gain"] for k in ("colour_from_shape_code", "digit_from_colour_code")]
    res["probe_check_passes"] = bool(all(x <= IDEAL_GAIN_MAX for x in g))
    res["ideal_code"] = {"seed": IDEAL_SEED, "noise": IDEAL_NOISE, "rule": "16 numbers a random embedding of the digit, 4 of the colour"}
    np.savez(out / "codes.npz", train=tr, val=va)
    write_json(f, res)
    log(ideal_probe_check=res["probe_check_passes"], gains=g)
    if not res["probe_check_passes"] and not SMOKE:          # a smoke's one-epoch probes are noise; it checks the code, never the probe
        raise SystemExit("the ideal code's gain exceeds 0.01; the probe is fixed before any VAE is read")


def wait_for(paths, hours):
    end = time.time() + hours * 3600
    while True:
        for p in paths:
            os.listdir(p.parent) if p.parent.exists() else None
        missing = [str(p) for p in paths if not p.exists()]
        if not missing:
            return
        if time.time() > end:
            raise SystemExit(f"still missing after {hours} hours: {missing}")
        time.sleep(30)


def swap_sources():
    """For each unseen pair, SWAP_PER_PAIR (shape source, colour source) validation indices, the same for every arm."""
    D = data()
    rng = np.random.default_rng(SWAP_SEED)
    rows = []
    for d, c in unseen_pairs():
        a = np.flatnonzero(D["va_d"] == d)
        b = np.flatnonzero(D["va_c"] == c)
        for i in range(SWAP_PER_PAIR):
            rows.append((d, c, int(a[rng.integers(len(a))]), int(b[rng.integers(len(b))])))
    return np.array(rows)


def swap_gate(vae, va_codes, sh, co):
    scorer = d44.load_scorer()
    rows = swap_sources()
    z = va_codes[rows[:, 3]].copy()                       # colour source
    z[:, sh] = va_codes[rows[:, 2]][:, sh]                 # shape group from the shape source
    pics = decode_all(vae, z)
    pd_, pc_ = d44.score(scorer, pics)
    both = (pd_ == rows[:, 0]) & (pc_ == rows[:, 1])
    per = d44.per_combo_shares(both, rows[:, 0], rows[:, 1], unseen_pairs())
    D = data()
    rec = decode_all(vae, va_codes)
    rd, rc = d44.score(scorer, rec)
    real_d, real_c = d44.score(scorer, D["va_x"])
    return pics, rows, {
        "pairs": len(per), "per_pair": SWAP_PER_PAIR, "pictures": int(len(both)), "both_right": round(float(both.mean()), 5),
        "digit_right": round(float((pd_ == rows[:, 0]).mean()), 5), "colour_right": round(float((pc_ == rows[:, 1]).mean()), 5),
        "no_stroke": int((pc_ == -1).sum()), "per_pair_min_max": [round(float(per.min()), 3), round(float(per.max()), 3)],
        "gate": SWAP_GATE, "passes": bool(both.mean() >= SWAP_GATE),
        "reconstruction_of_validation_both_right": round(float(((rd == D["va_d"]) & (rc == D["va_c"])).mean()), 5),
        "real_validation_both_right": round(float(((real_d == D["va_d"]) & (real_c == D["va_c"])).mean()), 5),
        "shape_group_size": int(len(sh)), "colour_group_size": int(len(co))}


def cmd_scores(args):
    out = folder(args.run, f"vae-{args.arm}")
    f = out / "scores.json"
    if f.exists():
        log(already=str(f))
        return
    ideal = ROOT / args.run / "ideal" / "ideal.json"
    wait_for([ideal], 3)
    if not json.loads(ideal.read_text())["probe_check_passes"] and not SMOKE:
        raise SystemExit("the ideal code's probe check failed; no VAE is read")
    z = np.load(out / "codes.npz")
    res, sh, co = all_scores(z["train"], z["val"], args.arm)
    vae = load_vae(args.run, args.arm)
    pics, rows, res["swap"] = swap_gate(vae, z["val"], sh, co)
    np.savez(out / "swap.npz", pictures=pics, digit=rows[:, 0], colour=rows[:, 1], shape_source=rows[:, 2], colour_source=rows[:, 3])
    res["arm"] = args.arm
    write_json(f, res)
    log(arm=args.arm, swap=res["swap"]["both_right"], gate_passes=res["swap"]["passes"], separated=res["separated"])


# ---------------------------------------------------------------------------------------------------------------------------------------
# the latent experts


def std_to_exp(std):
    t = std ** -2
    return float(np.roots([1, 7, 16 - t, 12 - t]).real.max())


EMA_EXP = std_to_exp(EMA_STD)


class Denoiser(nn.Module):
    """EDM preconditioning around a residual MLP on dim numbers (20; D53 study 4b: 16 or 4); label_dim 0 is the unconditioned model."""

    def __init__(self, label_dim, dim=LATENT):
        super().__init__()
        g = torch.Generator().manual_seed(0)
        self.register_buffer("freqs", torch.randn(FOURIER, generator=g))
        self.register_buffer("phases", torch.rand(FOURIER, generator=g))
        self.inp = nn.Linear(dim, WIDTH)
        self.emb_noise = nn.Linear(FOURIER, WIDTH)
        self.emb_label = nn.Linear(label_dim, WIDTH, bias=False) if label_dim else None
        self.blocks = nn.ModuleList([nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, WIDTH), nn.SiLU(), nn.Linear(WIDTH, WIDTH))
                                     for _ in range(BLOCKS)])
        self.out = nn.Sequential(nn.LayerNorm(WIDTH), nn.SiLU(), nn.Linear(WIDTH, dim))
        self.logvar_fc = nn.Linear(FOURIER, 1)

    def fourier(self, c_noise):
        return torch.cos(2 * math.pi * (c_noise[:, None] * self.freqs[None] + self.phases[None]))

    def forward(self, x, sigma, label=None, return_logvar=False):
        sigma = sigma.reshape(-1).float().expand(len(x)) if sigma.numel() == 1 else sigma.reshape(-1).float()
        s2 = sigma[:, None] ** 2
        c_skip = SIGMA_DATA ** 2 / (s2 + SIGMA_DATA ** 2)
        c_out = sigma[:, None] * SIGMA_DATA / (s2 + SIGMA_DATA ** 2).sqrt()
        c_in = 1 / (SIGMA_DATA ** 2 + s2).sqrt()
        ff = self.fourier(sigma.log() / 4)
        e = self.emb_noise(ff)
        if self.emb_label is not None:
            e = e + self.emb_label(label)
        h = self.inp(c_in * x) + e
        for blk in self.blocks:
            h = h + blk(h + e)
        d = c_skip * x + c_out * self.out(h)
        return (d, self.logvar_fc(ff)) if return_logvar else d


def expert_lr(cur_nimg):
    lr = EXPERT_LR / np.sqrt(max(cur_nimg / (EXPERT_DECAY_BATCHES * EXPERT_BATCH), 1))
    return lr * min(cur_nimg / EXPERT_RAMP_IMAGES, 1)


def train_expert(model_name, codes, labels):
    torch.manual_seed(EXPERT_SEED)
    net = Denoiser(0 if model_name == "uncond" else 10, codes.shape[1]).to(DEV)
    ema = Denoiser(0 if model_name == "uncond" else 10, codes.shape[1]).to(DEV)
    ema.load_state_dict(net.state_dict())
    ema.requires_grad_(False)
    opt = torch.optim.Adam(net.parameters(), lr=EXPERT_LR, betas=EXPERT_BETAS)
    x = torch.as_tensor(codes, dtype=torch.float32, device=DEV)
    lab = None if labels is None else F.one_hot(torch.as_tensor(labels, device=DEV), 10).float()
    gen = torch.Generator(device=DEV).manual_seed(EXPERT_SEED)
    updates = EXPERT_NIMG // EXPERT_BATCH
    nimg, losses, order, pos = 0, [], None, len(x)
    for u in range(updates):
        if pos + EXPERT_BATCH > len(x):
            order, pos = torch.randperm(len(x), generator=gen, device=DEV), 0
        b = order[pos:pos + EXPERT_BATCH]
        pos += EXPERT_BATCH
        x0 = x[b]
        sigma = (torch.randn(len(b), generator=gen, device=DEV) * P_STD + P_MEAN).exp()
        noise = torch.randn(x0.shape, generator=gen, device=DEV) * sigma[:, None]
        d, lv = net(x0 + noise, sigma, None if lab is None else lab[b], return_logvar=True)
        w = (sigma ** 2 + SIGMA_DATA ** 2) / (sigma * SIGMA_DATA) ** 2
        loss = ((w[:, None] / lv.exp()) * (d - x0) ** 2 + lv).mean()
        nimg += len(b)
        for gp in opt.param_groups:
            gp["lr"] = expert_lr(nimg)
        opt.zero_grad()
        loss.backward()
        opt.step()
        beta = (1 - EXPERT_BATCH / nimg) ** (EMA_EXP + 1)
        with torch.no_grad():
            for pe, pn in zip(ema.parameters(), net.parameters()):
                pe.copy_(pn.detach().lerp(pe, beta))
        if (u + 1) % 500 == 0 or u + 1 == updates:
            losses.append({"update": u + 1, "loss": round(float(loss), 5)})
            log(expert=model_name, **losses[-1])
    return ema.eval(), losses


def cmd_experts(args):
    out = folder(args.run, "experts")
    if (out / "experts.json").exists():
        log(already=str(out / "experts.json"))
        return
    sc = json.loads((ROOT / args.run / "vae-split" / "scores.json").read_text())
    if not sc["swap"]["passes"] and not SMOKE:        # a smoke goes past the gate to check the code after it
        write_json(out / "experts.json", {"stopped": True, "reason": f"split swap gate {sc['swap']['both_right']} below {SWAP_GATE}"})
        log(stopped="swap gate below 0.80; the study stops here")
        return
    D = data()
    z = np.load(ROOT / args.run / "vae-split" / "codes.npz")["train"]
    mean, std = z.mean(0), z.std(0)
    codes = (z - mean) / std * SIGMA_DATA
    rec = {"stopped": False, "scale": {"mean": mean.tolist(), "std": std.tolist(), "times": SIGMA_DATA}, "models": {}}
    begin = time.time()
    for name, labels in (("digit", D["tr_d"]), ("colour", D["tr_c"]), ("uncond", None)):
        net, losses = train_expert(name, codes, labels)
        torch.save(net.state_dict(), out / f"{name}.pt")
        rec["models"][name] = {"losses": losses, "updates": EXPERT_NIMG // EXPERT_BATCH}
    rec.update(recipe={"seed": EXPERT_SEED, "batch": EXPERT_BATCH, "samples": EXPERT_NIMG, "P_mean": P_MEAN, "P_std": P_STD,
                       "sigma_data": SIGMA_DATA, "lr": EXPERT_LR, "betas": EXPERT_BETAS, "ramp_images": EXPERT_RAMP_IMAGES,
                       "decay_batches": EXPERT_DECAY_BATCHES, "ema_std": EMA_STD, "width": WIDTH, "blocks": BLOCKS},
               seconds=round(time.time() - begin, 1), device=ps.device_name(), training_codes=int(len(codes)))
    write_json(out / "experts.json", rec)


def load_experts(run):
    nets = {}
    for name in ("digit", "colour", "uncond"):
        n = Denoiser(0 if name == "uncond" else 10)
        n.load_state_dict(torch.load(ROOT / run / "experts" / f"{name}.pt", map_location="cpu"))
        nets[name] = n.to(DEV).eval()
    return nets


def latent_denoiser(nets, d, c, n):
    ld = F.one_hot(torch.full((n,), d, device=DEV), 10).float()
    lc = F.one_hot(torch.full((n,), c, device=DEV), 10).float()

    def den(x, s, step, second=False):
        return nets["digit"](x, s, ld) + nets["colour"](x, s, lc) - nets["uncond"](x, s, None)
    return den


def latent_start(seeds):
    z = [torch.randn([LATENT], generator=torch.Generator(DEV).manual_seed(int(s) % (1 << 32)), device=DEV) for s in seeds]
    return torch.stack(z) * ps.sigmas()[0]


def request_rows(setname):
    rows = d48.seeds_of(setname)
    if SMOKE:
        rows = d48.cut(rows, per_combination=2)
    bad = [s for *_, s in rows if SEALED[0] <= s <= SEALED[1] or SEALED[0] <= s + ps.CORRECTOR_SEED_OFFSET <= SEALED[1]]
    if bad:
        raise SystemExit(f"seeds in the sealed range: {bad[:5]}")
    return rows


@torch.no_grad()
def cmd_sample(args):
    out = folder(args.run, "samples")
    f = out / f"{args.set}-k{args.k}.npz"
    if f.exists():
        log(already=str(f))
        return
    ex = json.loads((ROOT / args.run / "experts" / "experts.json").read_text())
    if ex["stopped"]:
        log(stopped="no experts: the swap gate stopped the study")
        return
    nets = load_experts(args.run)
    vae = load_vae(args.run, "split")
    mean = torch.tensor(ex["scale"]["mean"], device=DEV)
    std = torch.tensor(ex["scale"]["std"], device=DEV)
    rows = request_rows(args.set)
    pics, lat, order, begin = [], [], [], time.time()
    for d, c in d48.combos_of(rows):
        ss = sorted(s for dd, cc, s in rows if (dd, cc) == (d, c))
        den = latent_denoiser(nets, d, c, len(ss))
        hook = ps.push_corrector(den, ss, args.k, CORR_SIZE) if args.k > 0 else None
        x = ps.heun(den, latent_start(ss), ps.sigmas(), after_step=hook)
        mu = x / SIGMA_DATA * std + mean
        pics.append(to_uint8(vae.decode(mu)))
        lat.append(mu.cpu().numpy())
        order += [(d, c, s) for s in ss]
    r = np.array(order)
    np.savez(f, pictures=np.concatenate(pics), latent=np.concatenate(lat), digit=r[:, 0], colour=r[:, 1], seed=r[:, 2])
    log(set=args.set, k=args.k, pictures=int(len(r)), seconds=round(time.time() - begin, 1))


def cmd_wait(args):
    wait_for([ROOT / args.run / p for p in args.files.split(",")], args.hours)
    log(all_present=args.files)


# ---------------------------------------------------------------------------------------------------------------------------------------
# the read


def oracle(scorer, rows):
    """03:18 item 6: D50 stage A's digit-expert pictures greyed and repainted, ORACLE_PER_PAIR per unseen pair."""
    z = np.load(D50A_DIGIT)
    pics, dg, co = [], [], []
    for d, c in unseen_pairs():
        src = z["pictures"][z["label"] == d][:ORACLE_PER_PAIR]
        grey = src.max(-1)
        pics.append(((grey.astype(np.float32) / 255.0 > d44.STROKE_GREY)[..., None] * d44.RGB[c][None, None, None]).astype(np.uint8))
        dg += [d] * len(src)
        co += [c] * len(src)
    x, dg, co = np.concatenate(pics), np.array(dg), np.array(co)
    pd_, pc_ = d44.score(scorer, x)
    both = (pd_ == dg) & (pc_ == co)
    return x, dg, co, both


def bootstrap_interval(per, boot):
    bs = per[boot].mean(1)
    lo, hi = (100 - INTERVAL) / 2, 100 - (100 - INTERVAL) / 2
    return [round(float(np.percentile(bs, lo)), 5), round(float(np.percentile(bs, hi)), 5)]


def sheet_png(path, tiles, row_labels, col_labels, scale=3, gap=4):
    from PIL import Image, ImageDraw
    rows, cols = len(tiles), max(len(r) for r in tiles)
    t = 28 * scale
    left, top = 150, 30
    W, H = left + cols * (t + gap), top + rows * (t + gap)
    im = Image.new("RGB", (W, H), (255, 255, 255))
    dr = ImageDraw.Draw(im)
    for j, lab in enumerate(col_labels):
        if lab:
            dr.text((left + j * (t + gap), 8), lab, fill=(0, 0, 0))
    for i, r in enumerate(tiles):
        dr.text((4, top + i * (t + gap) + t // 2 - 5), row_labels[i], fill=(0, 0, 0))
        for j, tile in enumerate(r):
            if tile is None:
                continue
            im.paste(Image.fromarray(tile).resize((t, t), Image.NEAREST), (left + j * (t + gap), top + i * (t + gap)))
    im.save(path)


def first_pair_per_digit():
    seen = {}
    for d, c in unseen_pairs():
        seen.setdefault(d, (d, c))
    return [seen[d] for d in sorted(seen)]


def cmd_read(args):
    base = folder(args.run)
    if (base / "d53v-read.json").exists():
        raise SystemExit("d53v-read.json exists")
    names = [n for n, _ in d44.PALETTE]
    ideal = json.loads((base / "ideal" / "ideal.json").read_text())
    arms = {a: json.loads((base / f"vae-{a}" / "scores.json").read_text()) for a in ARMS}
    trains = {a: json.loads((base / f"vae-{a}" / "train.json").read_text()) for a in ARMS}
    scorer = d44.load_scorer()
    combos = unseen_pairs()
    boot = np.random.default_rng(BOOTSTRAP_SEED).integers(0, len(combos), size=(BOOTSTRAP, len(combos)))
    res = {"design": DESIGN, "bars": BAR_TEXT, "prediction": PREDICTION, "smoke": SMOKE,
           "bootstrap": f"{BOOTSTRAP} resamples of the 50 unseen combinations (seed {BOOTSTRAP_SEED}), {INTERVAL} percent percentile",
           "ideal_reference": {k: ideal[k] for k in ("dci", "mig", "gain_probe", "independence", "probe_check_passes")},
           "arms": {}}
    for a in ARMS:
        s = arms[a]
        res["arms"][a] = {"name": ARM_NAMES[a], "final_epoch": trains[a]["curve"][-1], "swap_gate": s["swap"],
                          "separated": s["separated"], "gain_probe": s["gain_probe"], "dci": s["dci"], "mig": s["mig"],
                          "groups": s["groups"], "independence": s["independence"]}
    split = arms["split"]
    gate = split["swap"]["passes"]
    ex = json.loads((base / "experts" / "experts.json").read_text())
    comp = None
    oracle_x = None
    if (gate or SMOKE) and not ex["stopped"]:
        rows = request_rows("unseen")
        lab_d, lab_c = np.array([d for d, _, _ in rows]), np.array([c for _, c, _ in rows])
        pixel = d48.arm_pictures("plain", 20, "unseen", rows)
        px_d, px_c = d44.score(scorer, pixel)
        px_both = (px_d == lab_d) & (px_c == lab_c)

        def latent_arm(setname, k, rws):
            z = np.load(base / "samples" / f"{setname}-k{k}.npz")
            at = {int(s): i for i, s in enumerate(z["seed"])}
            idx = np.array([at[s] for *_, s in rws])
            x = z["pictures"][idx]
            dd, cc = np.array([r[0] for r in rws]), np.array([r[1] for r in rws])
            pd_, pc_ = d44.score(scorer, x)
            return x, (pd_ == dd) & (pc_ == cc), pd_ == dd, pc_ == cc, pc_ == -1

        lx, l_both, l_dr, l_cr, l_ns = latent_arm("unseen", K_MAIN, rows)
        per_l = d44.per_combo_shares(l_both, lab_d, lab_c, combos)
        per_p = d44.per_combo_shares(px_both, lab_d, lab_c, combos)
        diff = per_l - per_p
        d_int = bootstrap_interval(diff, boot)
        lead = float(diff.mean())
        sep = split["separated"]
        verdict = {"latent_minus_pixel": round(lead, 5), "interval": d_int,
                   "lead_at_least_0.10": lead >= SUPPORT_LEAD, "interval_above_0": d_int[0] > 0, "latent_separated": sep,
                   "supports": bool(lead >= SUPPORT_LEAD and d_int[0] > 0 and sep),
                   "null_within_0.05": bool(abs(lead) <= NULL_BAND)}
        verdict["outcome"] = ("supports" if verdict["supports"] else "null" if verdict["null_within_0.05"] else
                              "neither supports nor null")
        if not sep:
            verdict["label"] = "not separated: this latent cannot support Bradley's condition"
        k0x, k0_both, *_ = latent_arm("unseen", 0, rows)
        seen_rows = request_rows("seen")
        sx, s_both, *_ = latent_arm("seen", K_MAIN, seen_rows)
        px_seen = d48.arm_pictures("plain", 20, "seen", seen_rows)
        psd, psc = d44.score(scorer, px_seen)
        ox, od, oc, o_both = oracle(scorer, rows)
        per_o = d44.per_combo_shares(o_both, od, oc, combos)
        comp = {"requests": int(len(rows)),
                "pixel_plain_sum_k20": {"both_right": round(float(px_both.mean()), 5), "interval": bootstrap_interval(per_p, boot),
                                        "registered_value": PIXEL_PLAIN_K20,
                                        "rescored_equals_registered": bool(abs(px_both.mean() - PIXEL_PLAIN_K20) < 5e-4) if not SMOKE else None},
                "latent_plain_sum_k20": {"both_right": round(float(l_both.mean()), 5), "interval": bootstrap_interval(per_l, boot),
                                         "digit_right": round(float(l_dr.mean()), 5), "colour_right": round(float(l_cr.mean()), 5),
                                         "no_stroke": int(l_ns.sum()), "per_combination_min_max": [round(float(per_l.min()), 3),
                                                                                                   round(float(per_l.max()), 3)]},
                "against_the_bar": verdict,
                "beside_deciding_nothing": {
                    "latent_plain_sum_k0_unseen_both_right": round(float(k0_both.mean()), 5),
                    "latent_plain_sum_k20_seen_both_right": round(float(s_both.mean()), 5),
                    "pixel_plain_sum_k20_seen_both_right": round(float(((psd == np.array([r[0] for r in seen_rows]))
                                                                        & (psc == np.array([r[1] for r in seen_rows]))).mean()), 5),
                    "oracle": {"source": "D50 stage A's digit-expert pictures (paper1-d50-a/digit.npz), greyed and repainted: a model "
                                         "ceiling", "pictures": int(len(o_both)), "both_right": round(float(o_both.mean()), 5),
                               "interval": bootstrap_interval(per_o, boot)}}}
        if not SMOKE and not comp["pixel_plain_sum_k20"]["rescored_equals_registered"]:
            raise SystemExit(f"D48's pixel pictures re-score to {px_both.mean()}, not {PIXEL_PLAIN_K20}")
        # the composition sheet: one unseen pair per digit, the same six seeds for the pixel and the latent sum, three oracle pictures
        tiles, labels = [], []
        for d, c in first_pair_per_digit():
            m = np.flatnonzero((lab_d == d) & (lab_c == c))[:6]
            om = np.flatnonzero((od == d) & (oc == c))[:3]
            tiles.append(list(pixel[m]) + [None] + list(lx[m]) + [None] + list(ox[om]))
            labels.append(f"{d} in {names[c]}")
        npx = len(np.flatnonzero((lab_d == first_pair_per_digit()[0][0]) & (lab_c == first_pair_per_digit()[0][1]))[:6])
        sheet_png(base / "d53v-composition-sheet.png", tiles, labels,
                  ["Pixel plain sum, corrector"] + [""] * npx + ["Latent plain sum, corrector"] + [""] * npx + ["Oracle (repainted)"])
        oracle_x = True
    res["composition"] = comp if comp else {"stopped": True, "reason": ex.get("reason", "swap gate below 0.80")}
    # the swap sheet: one unseen pair per digit, first draw; shape source, colour source, each arm's swap
    sw = {a: np.load(base / f"vae-{a}" / "swap.npz") for a in ARMS}
    D = data()
    tiles, labels = [], []
    for d, c in first_pair_per_digit():
        i = int(np.flatnonzero((sw["split"]["digit"] == d) & (sw["split"]["colour"] == c))[0])
        tiles.append([D["va_x"][sw["split"]["shape_source"][i]], D["va_x"][sw["split"]["colour_source"][i]], None]
                     + [sw[a]["pictures"][i] for a in ARMS])
        labels.append(f"want {d} in {names[c]}")
    sheet_png(base / "d53v-swap-sheet.png", tiles, labels,
              ["Shape from", "Colour from", "", "Split VAE", "beta-VAE", "FactorVAE"])
    pca_sheet(base, ideal, arms, names)
    res["sheets"] = {k: str(base / f"d53v-{k}-sheet.png") for k in (["composition"] if oracle_x else []) + ["swap", "pca"]}
    sep_rows = {a: {"gain_colour_from_shape": arms[a]["gain_probe"]["colour_from_shape_code"]["gain"],
                    "gain_digit_from_colour": arms[a]["gain_probe"]["digit_from_colour_code"]["gain"],
                    "separated": arms[a]["separated"], "swap_both_right": arms[a]["swap"]["both_right"],
                    "swap_gate_passes": arms[a]["swap"]["passes"]} for a in ARMS}
    res["summary"] = {"ideal_probe_check_passes": ideal["probe_check_passes"], "split_swap_gate_passes": gate, "per_arm": sep_rows,
                      "composition_outcome": comp["against_the_bar"]["outcome"] if comp else "stopped at the swap gate"}
    write_json(base / "d53v-read.json", res)
    write_md(base, res)
    log(summary=res["summary"])


def pca_sheet(base, ideal, arms, names):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    D = data()
    rgb = d44.RGB / 255.0
    cmap = plt.get_cmap("tab10")
    srcs = [("ideal", np.load(base / "ideal" / "codes.npz")["val"], ideal)] + \
           [(a, np.load(base / f"vae-{a}" / "codes.npz")["val"], arms[a]) for a in ARMS]
    fig, ax = plt.subplots(len(srcs), 2, figsize=(11.5, 4.2 * len(srcs)))
    rng = np.random.default_rng(0)
    pick = rng.permutation(len(D["va_d"]))[:3000]
    for i, (a, z, sc) in enumerate(srcs):
        sh, co = sc["groups"]["shape"], sc["groups"]["colour"]
        g = sc["gain_probe"]
        for j, (idx, lab, title, colours, gkey) in enumerate((
                (sh, D["va_c"], "shape code, dots coloured by the picture's colour", rgb[D["va_c"]], "colour_from_shape_code"),
                (co, D["va_d"], "colour code, dots coloured by the picture's digit", cmap(D["va_d"] % 10), "digit_from_colour_code"))):
            axx = ax[i, j]
            if len(idx) == 0:
                axx.set_title(f"{ARM_NAMES[a]}: {title}\n(group empty)", fontsize=8)
                axx.axis("off")
                continue
            p = pca2(z[:, idx])
            axx.scatter(p[pick, 0], p[pick, 1], c=colours[pick], s=3, alpha=0.6, edgecolors="none")
            gain = g[gkey]["gain"]
            axx.set_title(f"{ARM_NAMES[a]}: {title}\n{len(idx)} numbers; gain beyond own label {gain:+.3f} (bar 0.03)", fontsize=8)
            axx.set_xlabel("first principal component", fontsize=7)
            axx.set_ylabel("second principal component", fontsize=7)
            axx.tick_params(labelsize=6)
    fig.tight_layout()
    fig.savefig(base / "d53v-pca-sheet.png", dpi=110)
    plt.close(fig)


def write_md(base, res):
    L = ["# D53 study 4 read: a VAE latent where each label owns its coordinates", "",
         f"Design: {res['design']}.", "", f"Bars: {res['bars']}", "", f"Prediction: {res['prediction']}", ""]
    if res["smoke"]:
        L += ["**SMOKE RUN: sizes shrunk, nothing here is a result.**", ""]
    ir = res["ideal_reference"]
    L += ["## The probe and the scores", "",
          "Gain = probe given (code, own true label) minus probe given the label alone, on the 6,000 validation pictures, mean over "
          "probe seeds 0 to 2. Bar: at most 0.03 each way (separated). Swap gate: both right at least 0.80 over 50 unseen pairs x 20.", "",
          "| Latent | Gain, colour from shape code | Gain, digit from colour code | Separated | Swap both right | Gate | DCI D / C / I | MIG | "
          "KSG nats (within-cell 95th) | Discriminator nats (95th) |", "|---|---|---|---|---|---|---|---|---|---|"]

    def row(name, s, swap):
        g = s["gain_probe"]
        ind = s["independence"]
        return (f"| {name} | {g['colour_from_shape_code']['gain']} | {g['digit_from_colour_code']['gain']} | "
                f"{s.get('separated', '')} | {swap.get('both_right', '-') if swap else '-'} | "
                f"{swap.get('passes', '-') if swap else '-'} | "
                f"{s['dci']['disentanglement']:.3f} / {s['dci']['completeness']:.3f} / {s['dci']['informativeness_test_accuracy']['mean']:.3f} | "
                f"{s['mig']['mig']:.3f} | {ind.get('ksg_nats')} ({ind.get('ksg_shuffles_95th')}) | "
                f"{ind.get('discriminator_nats')} ({ind.get('discriminator_baseline_95th')}) |")
    L.append(row(ARM_NAMES["ideal"], {**ir, "separated": "reference"}, None))
    for a, s in res["arms"].items():
        L.append(row(s["name"], s, s["swap_gate"]))
    L += ["", f"Ideal code probe check (gain at most 0.01 each way): {ir['probe_check_passes']}.", ""]
    for a, s in res["arms"].items():
        sw = s["swap_gate"]
        L.append(f"- {s['name']}: groups {len(s['groups']['shape'])} shape and {len(s['groups']['colour'])} colour numbers; "
                 f"reconstructions of validation pictures both right {sw['reconstruction_of_validation_both_right']} (real pictures "
                 f"{sw['real_validation_both_right']}); unconditional probe (03:18's, deciding nothing) colour from shape "
                 f"{s['gain_probe']['colour_from_shape_code'].get('unconditional_mean')}, digit from colour "
                 f"{s['gain_probe']['digit_from_colour_code'].get('unconditional_mean')}.")
    L += ["", "## The composition", ""]
    c = res["composition"]
    if c.get("stopped"):
        L.append(f"Stopped: {c['reason']}.")
    else:
        v = c["against_the_bar"]
        L += [f"On {c['requests']} unseen requests (D44's seeds, the same as D48's pixel plain sum at K 20), D44's scorer:", "",
              "| System | Unseen both right [95% over combinations] |", "|---|---|",
              f"| Pixel plain sum, corrector K 20 (D48) | {c['pixel_plain_sum_k20']['both_right']} {c['pixel_plain_sum_k20']['interval']} |",
              f"| Latent plain sum, corrector K 20 | {c['latent_plain_sum_k20']['both_right']} {c['latent_plain_sum_k20']['interval']} |",
              f"| Oracle, repainted stage A digits (deciding nothing) | {c['beside_deciding_nothing']['oracle']['both_right']} "
              f"{c['beside_deciding_nothing']['oracle']['interval']} |", "",
              f"Latent minus pixel: {v['latent_minus_pixel']:+.4f}, interval {v['interval']}. Outcome against the bar: "
              f"**{v['outcome']}**{'; ' + v['label'] if 'label' in v else ''}.", "",
              f"Beside, deciding nothing: {json.dumps({k: v2 for k, v2 in c['beside_deciding_nothing'].items() if k != 'oracle'})}"]
    L += ["", "## Sheets", ""] + [f"- {k}: `{p}`" for k, p in res["sheets"].items()]
    L += ["", "## Summary", "", "```", json.dumps(res["summary"], indent=1), "```"]
    (base / "d53v-read.md").write_text("\n".join(L) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--smoke", action="store_true")
    sub = ap.add_subparsers(dest="stage", required=True)
    for name in ("ideal", "experts", "read"):
        sub.add_parser(name).add_argument("--run", required=True)
    for name in ("vae-train", "scores"):
        p = sub.add_parser(name)
        p.add_argument("--run", required=True)
        p.add_argument("--arm", choices=ARMS, required=True)
    p = sub.add_parser("sample")
    p.add_argument("--run", required=True)
    p.add_argument("--set", choices=("unseen", "seen"), required=True)
    p.add_argument("--k", type=int, choices=(0, 20), required=True)
    p = sub.add_parser("wait")
    p.add_argument("--run", required=True)
    p.add_argument("--files", required=True)
    p.add_argument("--hours", type=float, default=4.0)
    args = ap.parse_args(argv)
    if args.smoke:
        set_smoke()
    if not args.run.startswith("paper1-d53v"):
        raise SystemExit("--run must be paper1-d53v or paper1-d53v-smoke")
    if args.run == "paper1-d53v" and SMOKE:
        raise SystemExit("a smoke run never writes into paper1-d53v")
    {"ideal": cmd_ideal, "vae-train": cmd_vae_train, "scores": cmd_scores, "experts": cmd_experts, "sample": cmd_sample,
     "wait": cmd_wait, "read": cmd_read}[args.stage](args)


if __name__ == "__main__":
    main()
