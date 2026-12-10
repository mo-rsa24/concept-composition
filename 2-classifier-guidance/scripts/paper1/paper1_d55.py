#!/usr/bin/env python3
"""Paper 1, design D55: an improved split VAE and the decoder ceiling (after Montero et al.), on D44's Coloured MNIST split
(artifacts/notes/paper-1-investigation/review-experiment-designs.md, section "2026-12-10 07:12 UTC: D55, an improved split VAE
and the decoder ceiling", commit f4b60a6a; the choices below and the build notes are the section "2026-12-10 D55 build: choices
fixed before anything trains" appended to the same file before the run). The owner approved the launch on 10 December: about 1
GPU-hour on `batch`, no rival training.

It reuses paper1_d53v.py (study 4's VAE, data, scorer helpers, gain probe, expert recipe), paper1_d53diag.py (the diagnostics'
fixed row builders: shape paths seed 5310, variety seed 5312, swap decoding seed 5313) and paper1_d53v2.py (study 4b's block
experts), and changes none of them.

The five candidates, each one change to study 4's recipe (paper1_d53v.cmd_vae_train, arm split), seeds 0, 1 and 2:
  V0  control, the recipe unchanged. Seed 0 must reproduce study 4's codes.npz to within REPRO_TOL, or V0's three VAEs are study
      4's own (paper1-d53v/vae-split) plus seeds 1 and 2, and the read says so.
  V1  cycle consistency on swapped codes: each batch's colour blocks permuted (torch generator seeded AUX_SEED + seed on the
      device), the swapped mean codes (held fixed) decoded, the decoded pictures encoded again, CYCLE_WEIGHT x the squared
      difference between the re-encoded mean code and the swapped code, summed over the 20 numbers, mean over the batch.
  V2  the decoder's widths doubled (256 to 512, 64 to 128 and 32 to 64 channels) and one more 3 x 3 convolution (64 to 64, ReLU)
      at 14 x 14. Both decoders' weight counts go in train.json.
  V3  a traversal penalty: pairs (a, b) = (the batch, the batch under a seeded permutation); the shape block moved from a's mean
      code to b's at 1/3, 2/3 and 1 with a's colour block fixed; at each step the decoded picture's stroke colour (mean RGB
      weighted by each pixel's largest channel, on the 0 to 1 scale the VAE draws in) against a's own decode's (held fixed),
      squared difference summed over channels and the three steps, mean over the batch, TRAVERSAL_WEIGHT. The codes are held
      fixed, so the penalty reaches the decoder only, as V1's.
  V4  the colour block's own head a linear map from code numbers 16 to 18 to the picture's palette RGB scaled to -1 to 1,
      squared error summed over the three channels, mean over the batch, weight OWN_WEIGHT; number 19 free; the digit head and
      both gradient-reversed heads unchanged.

Reads, per candidate and seed, all on the encoder's mean codes and D44's scorer (paper1_d44.score), with the diagnostics' fixed
seeds: swap decoding on the 50 unseen pairs at 100 per pair (seed 5313, the decision read: both right, per colour, per cell, the
colour confusion table); reconstruction of the 6,000 seen validation pictures; label-only mean codes (50) and variety (100 per
pair, seed 5312); shape traversals (600 paths, seed 5310, colour kept per source colour); the registered swap gate (20 per pair,
seed 5303); the leakage gain by the 03:25 gain probe (paper1_d53v.gain_probe, groups 16 and 4), the mean of its two directions.

Subcommands (outputs under /datasets/mmolefe/poe_repair_min/paper1/<run>/, run paper1-d55 or paper1-d55-smoke; nothing is
overwritten; a stage whose output exists says so and returns):
  step0     CPU: the colour confusion of study 4's swap read and the mean stroke RGB of the wrong yellows and magentas, against
            the prediction; study 4b's pictures against study 4's variety floor
  train     --cand V0..V4 --seed 0|1|2, or --all
  read      --cand --seed, or --all
  bars      every bar and prediction; d55-read.json and d55-read.md
  experts   study 4b's block experts on the best candidate that passes "raises" (seed 0); records a skip when none passes
--smoke shrinks every size (a check of the code, never read).
"""
import argparse
import json
import subprocess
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
import paper1_d53v as v  # noqa: E402
import paper1_d53diag as dg  # noqa: E402
import paper1_d53v2 as v2  # noqa: E402

DEV = ps.DEV
ROOT = ps.PAPER1_ROOT
DESIGN = "review-experiment-designs.md, D55 (commit f4b60a6a), build choices appended before the run"
STUDY4 = ("paper1-d53v", "split")             # study 4's VAE: run folder and arm
STUDY4B = ROOT / "paper1-d53v2" / "leaky-block"
SH, CO = np.arange(v.SHAPE_DIM), np.arange(v.SHAPE_DIM, v.LATENT)
NAMES = [n for n, _ in d44.PALETTE]
YELLOW, MAGENTA, ORANGE, ROSE = NAMES.index("yellow"), NAMES.index("magenta"), NAMES.index("orange"), NAMES.index("rose")
CANDS = ("V0", "V1", "V2", "V3", "V4")
SEEDS = (0, 1, 2)
CAND_NAMES = {"V0": "control, study 4's recipe", "V1": "cycle consistency on swapped codes", "V2": "decoder widths doubled, one more convolution",
              "V3": "traversal penalty on stroke colour", "V4": "colour code regressed on palette RGB"}

# ---------------------------------------------------------------------------------------------------------------------------------------
# The design's bars and predictions, copied before anything trains

REPRO_TOL = 1e-3                 # V0 seed 0 against study 4's codes.npz
INTERVAL_BARS = 98.75            # four candidates against one control
INTERVAL_FLOOR = 95.0            # the variety floor
RAISE_LEAD = 0.05                # "ahead by at least 0.05 with the interval above 0"
RECON_DROP_MAX = 0.02            # "seen reconstruction no more than 0.02 below V0's"
LEAK_RISE_MAX = 0.03             # "the leakage gain no more than 0.03 above V0's"
CLOSE_GAP = 0.03                 # "swap both-right at least the candidate's own seen reconstruction minus 0.03"
LOWER_LEAD = 0.05                # "Lowers it: V0 ahead by at least 0.05"
YM_COLOUR_RIGHT_MIN = 0.80       # "swap colour right at least 0.80 in each colour, with the interval of the difference from V0 above 0"
STEP0_SHARE_MIN = 0.7            # "wrong yellows read as orange and wrong magentas as rose on at least 0.7 of them"
EXPERTS_TRACK = 0.03             # "They track the swap read (within 0.03)"
STUDY4B_K0, STUDY4B_K20, STUDY4_VARIETY = 0.861, 0.884, 0.877   # the ladder's numbers, recomputed here and checked to 0.0015
BAR_TEXT = ("Each candidate's swap both-right (unseen pairs, 100 per pair, seed 5313), mean over its three seeds, minus V0's, "
            "bootstrap over the 50 unseen pairs at 98.75 percent. Raises unseen swap: ahead by at least 0.05 with the interval above "
            "0, while seen reconstruction is no more than 0.02 below V0's and the leakage gain no more than 0.03 above V0's. Closes "
            "the gap: in addition, swap both-right at least the candidate's own seen reconstruction minus 0.03. Lowers it: V0 ahead "
            "by at least 0.05. Null: otherwise. Yellow and magenta: on the 10 unseen pairs in those two colours, swap colour right "
            "at least 0.80 in each colour, with the interval of the difference from V0 above 0. The floor every expert-based latent "
            "arm must beat: the label-only variety read on the same VAE, ahead with the 95 percent interval over the 50 pairs above "
            "0.")
PREDICTIONS = {
    "step0": "Wrong yellows read as orange and wrong magentas as rose on at least 0.7 of them, at about 0.7.",
    "V1": "Raises at about 0.5 (swap 0.88 to 0.92); closes the gap at about 0.2.",
    "V2": "Null at about 0.6, with reconstruction up 0.01 to 0.03 and swap within 0.03 of V0. A surprise is V2 closing the gap.",
    "V3": "Raises at about 0.35.",
    "V4": "Raises at about 0.45; fixes yellow and magenta at about 0.5.",
    "any_closes": "Any candidate closes the gap: about 0.3.",
    "experts": "The experts on the best VAE beat its variety floor: about 0.4. They track the swap read (within 0.03).",
}

# Fixed here, before anything trains (the design leaves them open)
CYCLE_WEIGHT, TRAVERSAL_WEIGHT = 10.0, 10.0
TRAVERSAL_STEPS = (1 / 3, 2 / 3, 1.0)
AUX_SEED = 5500                  # V1's and V3's per-batch permutations: a device generator seeded AUX_SEED + seed
BOOTSTRAP, BOOTSTRAP_SEED = 10000, 5501
EXPERT_KS = (0, 20)              # study 4b's registered K 0, and K 20 beside (its 0.884)
SMOKE = False


def set_smoke():
    global SMOKE, BOOTSTRAP
    SMOKE = True
    BOOTSTRAP = 200
    v.set_smoke()
    dg.set_smoke()


def run_name():
    return "paper1-d55-smoke" if SMOKE else "paper1-d55"


def base():
    return v.folder(run_name())


def vae_dir(cand, seed):
    return v.folder(run_name(), f"vae-{cand}-s{seed}")


def log(**kw):
    print(json.dumps(kw), flush=True)


def r5(x):
    return round(float(x), 5)


def provenance():
    repo = subprocess.run(["git", "-C", str(HERE), "rev-parse", "--show-toplevel"], capture_output=True, text=True).stdout.strip()
    head = subprocess.run(["git", "-C", repo, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    branch = subprocess.run(["git", "-C", repo, "branch", "--show-current"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", repo, "status", "--porcelain", "--untracked-files=no", "--", "2-classifier-guidance/scripts/paper1"],
                           capture_output=True, text=True).stdout.strip()
    return {"worktree": repo, "branch": branch, "commit": head, "uncommitted_changes_in_scripts": bool(dirty), "device": ps.device_name(),
            "utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())}


def interval(per, boot, pct):
    bs = per[boot].mean(1)
    lo, hi = (100 - pct) / 2, 100 - (100 - pct) / 2
    return [r5(np.percentile(bs, lo)), r5(np.percentile(bs, hi))]


def boot_index(n, seed_offset=0):
    return np.random.default_rng(BOOTSTRAP_SEED + seed_offset).integers(0, n, size=(BOOTSTRAP, n))


# ---------------------------------------------------------------------------------------------------------------------------------------
# the candidates' models


class WideVAE(v.VAE):
    """V2: study 4's encoder; the decoder's widths doubled and one more 3 x 3 convolution at 14 x 14."""

    def __init__(self):
        nn.Module.__init__(self)
        L = v.LATENT
        self.enc = nn.Sequential(nn.Conv2d(3, 32, 4, 2, 1), nn.ReLU(), nn.Conv2d(32, 64, 4, 2, 1), nn.ReLU(), nn.Flatten(),
                                 nn.Linear(64 * 49, 256), nn.ReLU(), nn.Linear(256, 2 * L))
        self.dec_in = nn.Sequential(nn.Linear(L, 512), nn.ReLU(), nn.Linear(512, 128 * 49), nn.ReLU())
        self.dec = nn.Sequential(nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.ReLU(), nn.Conv2d(64, 64, 3, 1, 1), nn.ReLU(),
                                 nn.ConvTranspose2d(64, 3, 4, 2, 1))

    def decode_logits(self, z):
        return self.dec(self.dec_in(z).view(-1, 128, 7, 7))


class RGBHeads(nn.Module):
    """V4: the digit head and the reversed heads as study 4's; the colour head a linear map from numbers 16 to 18 to RGB."""

    def __init__(self):
        super().__init__()
        self.own_digit = nn.Linear(v.SHAPE_DIM, 10)
        self.own_colour_rgb = nn.Linear(3, 3)
        self.adv_colour = v.mlp(v.SHAPE_DIM + 10, 10)
        self.adv_digit = v.mlp(v.COLOUR_DIM + 10, 10)


def new_vae(cand):
    return WideVAE() if cand == "V2" else v.VAE()


def decoder_weights(vae):
    return int(sum(p.numel() for p in list(vae.dec_in.parameters()) + list(vae.dec.parameters())))


def stroke_colour(p):
    """(n, 3, 28, 28) pictures on 0 to 1 to their mean RGB weighted by each pixel's largest channel, (n, 3)."""
    w = p.max(1)[0]
    return (p * w[:, None]).sum((2, 3)) / w.sum((1, 2)).clamp_min(1e-6)[:, None]


def load_cand_vae(cand, seed):
    if cand == "V0" and seed == 0 and v0_is_study4():
        return v.load_vae(*STUDY4)
    ck = torch.load(vae_dir(cand, seed) / "vae.pt", map_location="cpu")
    vae = new_vae(cand)
    vae.load_state_dict(ck["vae"])
    return vae.to(DEV).eval()


def cand_codes_path(cand, seed):
    if cand == "V0" and seed == 0 and v0_is_study4():
        return ROOT / STUDY4[0] / f"vae-{STUDY4[1]}" / "codes.npz"
    return vae_dir(cand, seed) / "codes.npz"


def v0_is_study4():
    """The design's rule: V0 seed 0 reproduces study 4's codes to within REPRO_TOL, or study 4's own VAE takes its place."""
    f = ROOT / run_name() / "vae-V0-s0" / "train.json"
    if not f.exists():
        raise SystemExit("V0 seed 0 has not trained; its reproduction check decides which VAE is the control")
    return not json.loads(f.read_text())["reproduces_study4"]


# ---------------------------------------------------------------------------------------------------------------------------------------
# training


def train_one(cand, seed):
    out = vae_dir(cand, seed)
    if (out / "codes.npz").exists():
        log(already_trained=str(out))
        return
    D = v.data()
    x = v.to_t(D["tr_x"])
    dgt, col = torch.from_numpy(D["tr_d"]), torch.from_numpy(D["tr_c"])
    rgb_target = torch.as_tensor(d44.RGB.astype(np.float32) / 255.0 * 2 - 1, device=DEV)
    torch.manual_seed(seed)                                   # study 4's order: seed, VAE, heads, optimiser, order generator
    vae = new_vae(cand).to(DEV)
    heads = (RGBHeads() if cand == "V4" else v.SplitHeads()).to(DEV)
    opt = torch.optim.Adam(list(vae.parameters()) + list(heads.parameters()), lr=v.VAE_LR)
    gen = torch.Generator().manual_seed(seed)
    aux = torch.Generator(device=DEV).manual_seed(AUX_SEED + seed)
    curve, begin = [], time.time()
    for epoch in range(v.VAE_EPOCHS):
        order = torch.randperm(len(x), generator=gen)
        sums, n = {}, 0
        for i in range(0, len(x), v.VAE_BATCH):
            b = order[i:i + v.VAE_BATCH]
            xb, db, cb = x[b].to(DEV), dgt[b].to(DEV), col[b].to(DEV)
            mu, lv = vae.encode(xb)
            z = mu + (0.5 * lv).exp() * torch.randn_like(mu)
            rec = F.binary_cross_entropy_with_logits(vae.decode_logits(z), xb, reduction="none").sum((1, 2, 3)).mean()
            kl = (0.5 * (mu ** 2 + lv.exp() - 1 - lv)).sum(1).mean()
            s, c = mu[:, :v.SHAPE_DIM], mu[:, v.SHAPE_DIM:]
            if cand == "V4":
                own = F.cross_entropy(heads.own_digit(s), db) + ((heads.own_colour_rgb(c[:, :3]) - rgb_target[cb]) ** 2).sum(1).mean()
            else:
                own = F.cross_entropy(heads.own_digit(s), db) + F.cross_entropy(heads.own_colour(c), cb)
            adv = (F.cross_entropy(heads.adv_colour(torch.cat([v.GradReverse.apply(s), F.one_hot(db, 10).float()], 1)), cb)
                   + F.cross_entropy(heads.adv_digit(torch.cat([v.GradReverse.apply(c), F.one_hot(cb, 10).float()], 1)), db))
            loss = rec + kl + v.OWN_WEIGHT * own + v.ADV_WEIGHT * adv
            terms = {"reconstruction": rec, "kl": kl, "own": own, "adversary": adv}
            if cand == "V1":
                perm = torch.randperm(len(b), generator=aux, device=DEV)
                sw = torch.cat([mu[:, :v.SHAPE_DIM], mu[perm, v.SHAPE_DIM:]], 1).detach()
                mu2, _ = vae.encode(vae.decode(sw))
                cyc = ((mu2 - sw) ** 2).sum(1).mean()
                loss = loss + CYCLE_WEIGHT * cyc
                terms["cycle"] = cyc
            elif cand == "V3":
                perm = torch.randperm(len(b), generator=aux, device=DEV)
                za = mu.detach()
                with torch.no_grad():
                    ca = stroke_colour(vae.decode(za))
                pen = 0.0
                for t in TRAVERSAL_STEPS:
                    zt = za.clone()
                    zt[:, :v.SHAPE_DIM] = (1 - t) * za[:, :v.SHAPE_DIM] + t * za[perm, :v.SHAPE_DIM]
                    pen = pen + ((stroke_colour(vae.decode(zt)) - ca) ** 2).sum(1)
                pen = pen.mean()
                loss = loss + TRAVERSAL_WEIGHT * pen
                terms["traversal"] = pen
            opt.zero_grad()
            loss.backward()
            opt.step()
            for k, val in terms.items():
                sums[k] = sums.get(k, 0.0) + float(val) * len(b)
            n += len(b)
        row = {"epoch": epoch + 1, **{k: round(val / n, 4) for k, val in sums.items()}, "seconds": round(time.time() - begin, 1)}
        curve.append(row)
        log(cand=cand, seed=seed, **row)
    vae.eval()
    torch.save({"vae": vae.state_dict(), "heads": heads.state_dict(), "cand": cand, "seed": seed}, out / "vae.pt")
    tr_mu, va_mu = v.encode_all(vae, D["tr_x"]), v.encode_all(vae, D["va_x"])
    np.savez(out / "codes.npz", train=tr_mu, val=va_mu)
    rec = {"cand": cand, "seed": seed, "what": CAND_NAMES[cand], "curve": curve, "epochs": v.VAE_EPOCHS, "batch": v.VAE_BATCH,
           "lr": v.VAE_LR, "weights": {"own": v.OWN_WEIGHT, "adversary": v.ADV_WEIGHT, "cycle": CYCLE_WEIGHT if cand == "V1" else None,
                                       "traversal": TRAVERSAL_WEIGHT if cand == "V3" else None},
           "aux_seed": AUX_SEED + seed if cand in ("V1", "V3") else None, "decoder_weights": decoder_weights(vae),
           "seconds": round(time.time() - begin, 1), "device": ps.device_name(), "smoke": SMOKE, "provenance": provenance()}
    if cand == "V2":
        rec["decoder_weights_study4"] = decoder_weights(v.VAE())
        rec["decoder_weights_v2"] = decoder_weights(vae)
    if cand == "V0" and seed == 0:
        s4 = np.load(ROOT / STUDY4[0] / f"vae-{STUDY4[1]}" / "codes.npz")
        if SMOKE:
            diff = None
        else:
            diff = float(max(np.abs(tr_mu - s4["train"]).max(), np.abs(va_mu - s4["val"]).max()))
        rec["largest_code_difference_from_study4"] = diff
        rec["reproduces_study4"] = bool(SMOKE or diff <= REPRO_TOL)
        rec["reproduction_tolerance"] = REPRO_TOL
        log(v0_seed0_largest_code_difference=diff, reproduces=rec["reproduces_study4"])
    v.write_json(out / "train.json", rec)


def cmd_train(args):
    jobs = [(c, s) for c in CANDS for s in SEEDS] if args.all else [(args.cand, args.seed)]
    for c, s in jobs:
        train_one(c, s)


# ---------------------------------------------------------------------------------------------------------------------------------------
# reads


def confusion(true_c, read_c):
    """Rows: the asked colour; columns: the scorer's colour, then 'no stroke'."""
    m = np.zeros((10, 11), int)
    for t, r in zip(true_c, read_c):
        m[t, r if r >= 0 else 10] += 1
    return m.tolist()


def wrong_colour_detail(pics, true_c, read_c):
    out = {}
    stroke = d44.stroke_of(pics)
    n = stroke.sum((1, 2))
    rgb = (pics.astype(np.float64) * stroke[..., None]).sum((1, 2)) / np.maximum(n, 1)[:, None]
    for name, k, nb in (("yellow", YELLOW, ORANGE), ("magenta", MAGENTA, ROSE)):
        wrong = (true_c == k) & (read_c != k)
        reads = read_c[wrong]
        out[name] = {"asked": int((true_c == k).sum()), "wrong": int(wrong.sum()),
                     "read_as": {("no stroke" if r < 0 else NAMES[r]): int((reads == r).sum()) for r in sorted(set(reads.tolist()))},
                     "neighbour": NAMES[nb], "share_read_as_neighbour": r5((reads == nb).mean()) if wrong.any() else None,
                     "mean_stroke_rgb_of_wrong": [round(float(x), 1) for x in rgb[wrong & (n > 0)].mean(0)] if (wrong & (n > 0)).any() else None,
                     "mean_stroke_rgb_of_right": [round(float(x), 1) for x in rgb[(true_c == k) & (read_c == k)].mean(0)]
                     if ((true_c == k) & (read_c == k)).any() else None}
    return out


def swap_decode(vae, va, rows):
    z = va[rows[:, 3]].copy()
    z[:, SH] = va[rows[:, 2]][:, SH]
    return v.decode_all(vae, z.astype(np.float32))


def read_one(cand, seed):
    out = vae_dir(cand, seed)
    f = out / "read.json"
    if f.exists():
        log(already=str(f))
        return
    vae, codes = load_cand_vae(cand, seed), dict(np.load(cand_codes_path(cand, seed)))
    t0 = time.time()
    D = v.data()
    net = d44.load_scorer()
    seen = dg.seen_set()
    pairs = v.unseen_pairs()
    res = {"cand": cand, "seed": seed, "what": CAND_NAMES[cand], "vae": str(cand_codes_path(cand, seed).parent), "smoke": SMOKE}
    # the decision read: swap decoding, 100 per pair, seed 5313
    rows = dg.split_swap_rows()
    pics = swap_decode(vae, codes["val"], rows)
    sd, sc = d44.score(net, pics)
    both = (sd == rows[:, 0]) & (sc == rows[:, 1])
    np.savez(out / "swap-100.npz", pictures=pics, digit=rows[:, 0], colour=rows[:, 1], shape_source=rows[:, 2], colour_source=rows[:, 3],
             read_digit=sd, read_colour=sc)
    res["swap"] = {"pictures": int(len(rows)), "seed": dg.SPLIT_SWAP_SEED, "both_right": r5(both.mean()),
                   "digit_right": r5((sd == rows[:, 0]).mean()), "colour_right": r5((sc == rows[:, 1]).mean()),
                   "per_pair_both_right": [r5(x) for x in d44.per_combo_shares(both, rows[:, 0], rows[:, 1], pairs)],
                   "per_pair_colour_right": [r5(x) for x in d44.per_combo_shares(sc == rows[:, 1], rows[:, 0], rows[:, 1], pairs)],
                   "pairs": [list(map(int, p)) for p in pairs],
                   "per_colour": dg.table_rows("colour", rows[:, 1], sd, sc, rows[:, 0], rows[:, 1]),
                   "per_digit": dg.table_rows("digit", rows[:, 0], sd, sc, rows[:, 0], rows[:, 1]),
                   "colour_confusion": confusion(rows[:, 1], sc), "wrong_yellow_magenta": wrong_colour_detail(pics, rows[:, 1], sc)}
    # reconstruction of the 6,000 seen validation pictures
    rx = v.decode_all(vae, codes["val"])
    rd, rc = d44.score(net, rx)
    res["reconstruction_seen"] = {"pictures": int(len(rx)), "both_right": r5(((rd == D["va_d"]) & (rc == D["va_c"])).mean()),
                                  "per_colour": dg.table_rows("colour", D["va_c"], rd, rc, D["va_d"], D["va_c"])}
    # label-only: mean codes and variety (seed 5312)
    tr = codes["train"]
    ms = np.stack([tr[D["tr_d"] == d][:, SH].mean(0) for d in range(10)])
    mc = np.stack([tr[D["tr_c"] == c][:, CO].mean(0) for c in range(10)])
    dt, ct = np.array([d for d, _ in pairs]), np.array([c for _, c in pairs])
    mx = v.decode_all(vae, np.concatenate([ms[dt], mc[ct]], 1).astype(np.float32))
    md, mcol = d44.score(net, mx)
    vrows = dg.variety_rows()
    vx = v.decode_all(vae, np.concatenate([tr[vrows[:, 2]][:, SH], tr[vrows[:, 3]][:, CO]], 1).astype(np.float32))
    vd, vc = d44.score(net, vx)
    vb = (vd == vrows[:, 0]) & (vc == vrows[:, 1])
    res["label_only"] = {"mean_code_both_right": r5(((md == dt) & (mcol == ct)).mean()),
                         "variety": {"pictures": int(len(vrows)), "seed": dg.VARIETY_SEED, "both_right": r5(vb.mean()),
                                     "per_pair_both_right": [r5(x) for x in d44.per_combo_shares(vb, vrows[:, 0], vrows[:, 1], pairs)]}}
    # shape traversals (seed 5310)
    st, _, _, _ = dg.diag_shape(vae, codes, net, dg.shape_paths(), seen)
    res["shape_traversal"] = {k: st[k] for k in ("paths", "colour_kept_along_path", "colour_kept_at_every_step", "digit_reached_at_end",
                                                 "stroke_rgb_drift_per_step", "per_source_colour")}
    # the registered swap gate (20 per pair, seed 5303)
    grow = v.swap_sources()
    gd, gc = d44.score(net, swap_decode(vae, codes["val"], grow))
    res["registered_swap_gate"] = {"pictures": int(len(grow)), "seed": v.SWAP_SEED, "both_right": r5(((gd == grow[:, 0]) & (gc == grow[:, 1])).mean())}
    # the leakage gain (03:25 probe, groups 16 and 4)
    gp = v.gain_probe(codes["train"], codes["val"], SH, CO)
    g = [gp["colour_from_shape_code"]["gain"], gp["digit_from_colour_code"]["gain"]]
    res["leakage"] = {"gain_colour_from_shape_code": g[0], "gain_digit_from_colour_code": g[1], "gain_mean_of_two": r5(np.mean(g)),
                      "probe": gp}
    res["seconds"] = round(time.time() - t0, 1)
    res["device"] = ps.device_name()
    res["provenance"] = provenance()
    v.write_json(f, res)
    log(cand=cand, seed=seed, swap=res["swap"]["both_right"], recon=res["reconstruction_seen"]["both_right"],
        variety=res["label_only"]["variety"]["both_right"], leak=res["leakage"]["gain_mean_of_two"], seconds=res["seconds"])


def cmd_read(args):
    jobs = [(c, s) for c in CANDS for s in SEEDS] if args.all else [(args.cand, args.seed)]
    for c, s in jobs:
        read_one(c, s)


# ---------------------------------------------------------------------------------------------------------------------------------------
# step 0, on the CPU


def cmd_step0(args):
    out = v.folder(run_name(), "step0")
    f = out / "step0.json"
    if f.exists():
        log(already=str(f))
        return
    net = d44.load_scorer()
    vae = v.load_vae(*STUDY4)
    codes = dict(np.load(ROOT / STUDY4[0] / f"vae-{STUDY4[1]}" / "codes.npz"))
    pairs = v.unseen_pairs()
    res = {"vae": f"{STUDY4[0]}/vae-{STUDY4[1]}", "prediction": PREDICTIONS["step0"], "share_min": STEP0_SHARE_MIN, "smoke": SMOKE,
           "rule": "held when, on both picture sets, at least 0.7 of the wrong yellows read as orange and at least 0.7 of the wrong "
                   "magentas read as rose"}
    sets = {}
    z = np.load(ROOT / STUDY4[0] / f"vae-{STUDY4[1]}" / "swap.npz")
    sets["registered_swap_npz"] = (z["pictures"], z["colour"], z["digit"])
    rows = dg.split_swap_rows()
    sets["diagnostics_100_per_pair_seed5313"] = (swap_decode(vae, codes["val"], rows), rows[:, 1], rows[:, 0])
    held = []
    for name, (pics, tc, td) in sets.items():
        pd_, pc_ = d44.score(net, pics)
        det = wrong_colour_detail(pics, tc, pc_)
        ok = all(det[k]["share_read_as_neighbour"] is not None and det[k]["share_read_as_neighbour"] >= STEP0_SHARE_MIN for k in ("yellow", "magenta"))
        held.append(ok)
        res[name] = {"pictures": int(len(pics)), "both_right": r5(((pd_ == td) & (pc_ == tc)).mean()), "colour_confusion": confusion(tc, pc_),
                     "colour_right_per_colour": {NAMES[k]: r5((pc_ == tc)[tc == k].mean()) for k in range(10) if (tc == k).any()},
                     "wrong_yellow_magenta": det, "prediction_holds_here": ok}
    res["prediction_held"] = bool(all(held))
    # study 4b's block experts against study 4's variety floor
    D = v.data()
    vrows = dg.variety_rows()
    tr = codes["train"]
    vx = v.decode_all(vae, np.concatenate([tr[vrows[:, 2]][:, SH], tr[vrows[:, 3]][:, CO]], 1).astype(np.float32))
    vd, vc = d44.score(net, vx)
    vper = d44.per_combo_shares((vd == vrows[:, 0]) & (vc == vrows[:, 1]), vrows[:, 0], vrows[:, 1], pairs)
    res["study4_variety"] = {"both_right": r5(np.mean((vd == vrows[:, 0]) & (vc == vrows[:, 1]))), "ladder": STUDY4_VARIETY}
    req = v.request_rows("unseen")
    boot = boot_index(len(pairs))
    res["study4b_against_floor"] = {}
    for k, ladder in ((0, STUDY4B_K0), (20, STUDY4B_K20)):
        f4b = STUDY4B / f"unseen-k{k}.npz"
        if not f4b.exists():
            res["study4b_against_floor"][f"k{k}"] = {"missing": str(f4b)}
            continue
        zb = np.load(f4b)
        at = {int(s): i for i, s in enumerate(zb["seed"])}
        x = zb["pictures"][np.array([at[s] for *_, s in req])]
        dd, cc = np.array([r[0] for r in req]), np.array([r[1] for r in req])
        pd_, pc_ = d44.score(net, x)
        b = (pd_ == dd) & (pc_ == cc)
        per = d44.per_combo_shares(b, dd, cc, pairs)
        diff = per - vper
        iv = interval(diff, boot, INTERVAL_FLOOR)
        res["study4b_against_floor"][f"k{k}"] = {"pictures": int(len(x)), "both_right": r5(b.mean()), "ladder": ladder,
                                                  "minus_variety": r5(diff.mean()), "interval_95": iv, "clears_floor": bool(diff.mean() > 0 and iv[0] > 0)}
    if not SMOKE:
        for key, val in (("study4_variety", res["study4_variety"]["both_right"]),):
            if abs(val - STUDY4_VARIETY) > 0.0015:
                raise SystemExit(f"study 4's variety read recomputes to {val}, not {STUDY4_VARIETY}")
    res["provenance"] = provenance()
    v.write_json(f, res)
    log(step0_prediction_held=res["prediction_held"], **{k: res[k]["wrong_yellow_magenta"]["yellow"]["share_read_as_neighbour"] for k in sets},
        study4b=res["study4b_against_floor"])


# ---------------------------------------------------------------------------------------------------------------------------------------
# the bars


def load_reads():
    reads = {}
    for c in CANDS:
        for s in SEEDS:
            f = vae_dir(c, s) / "read.json"
            if not f.exists():
                raise SystemExit(f"missing read: {f}")
            reads[(c, s)] = json.loads(f.read_text())
    return reads


def summarise(reads, cand):
    rs = [reads[(cand, s)] for s in SEEDS]
    pairs = [tuple(p) for p in rs[0]["swap"]["pairs"]]
    per = np.mean([r["swap"]["per_pair_both_right"] for r in rs], 0)
    per_col = np.mean([r["swap"]["per_pair_colour_right"] for r in rs], 0)
    ym = {}
    for name, k in (("yellow", YELLOW), ("magenta", MAGENTA)):
        ym[name] = r5(np.mean([[row["colour_right"] for row in r["swap"]["per_colour"]][k] for r in rs]))
    return {"swap_both_right_mean": r5(per.mean()), "swap_per_seed": [r["swap"]["both_right"] for r in rs],
            "recon_mean": r5(np.mean([r["reconstruction_seen"]["both_right"] for r in rs])),
            "recon_per_seed": [r["reconstruction_seen"]["both_right"] for r in rs],
            "leak_mean": r5(np.mean([r["leakage"]["gain_mean_of_two"] for r in rs])),
            "leak_per_seed": [r["leakage"]["gain_mean_of_two"] for r in rs],
            "variety_per_seed": [r["label_only"]["variety"]["both_right"] for r in rs],
            "mean_code_per_seed": [r["label_only"]["mean_code_both_right"] for r in rs],
            "registered_gate_per_seed": [r["registered_swap_gate"]["both_right"] for r in rs],
            "colour_kept_per_seed": [r["shape_traversal"]["colour_kept_along_path"] for r in rs],
            "yellow_magenta_colour_right": ym}, per, per_col, pairs


def cmd_bars(args):
    out = base()
    if (out / "d55-read.json").exists():
        raise SystemExit("d55-read.json exists")
    reads = load_reads()
    v0_study4 = v0_is_study4()
    s0 = json.loads((out / "step0" / "step0.json").read_text()) if (out / "step0" / "step0.json").exists() else None
    tr0 = json.loads((vae_dir("V0", 0) / "train.json").read_text())
    summ, per, per_col = {}, {}, {}
    for c in CANDS:
        summ[c], per[c], per_col[c], pairs = summarise(reads, c)
    boot = boot_index(len(pairs))
    v0 = summ["V0"]
    table = {}
    for c in CANDS[1:]:
        S = summ[c]
        diff = per[c] - per["V0"]
        lead = float(diff.mean())
        iv = interval(diff, boot, INTERVAL_BARS)
        recon_ok = S["recon_mean"] >= v0["recon_mean"] - RECON_DROP_MAX
        leak_ok = S["leak_mean"] <= v0["leak_mean"] + LEAK_RISE_MAX
        raises = bool(lead >= RAISE_LEAD and iv[0] > 0 and recon_ok and leak_ok)
        closes = bool(raises and S["swap_both_right_mean"] >= S["recon_mean"] - CLOSE_GAP)
        lowers = bool(-lead >= LOWER_LEAD)
        verdict = "closes the gap" if closes else "raises unseen swap" if raises else "lowers it" if lowers else "null"
        ym = {}
        for name, k in (("yellow", YELLOW), ("magenta", MAGENTA)):
            m = np.array([cc == k for _, cc in pairs])
            dcol = per_col[c][m] - per_col["V0"][m]
            ivc = interval(dcol, boot_index(int(m.sum()), seed_offset=1 + k), INTERVAL_BARS)
            ym[name] = {"colour_right": S["yellow_magenta_colour_right"][name], "v0": v0["yellow_magenta_colour_right"][name],
                        "minus_v0": r5(dcol.mean()), "interval_98_75": ivc,
                        "passes": bool(S["yellow_magenta_colour_right"][name] >= YM_COLOUR_RIGHT_MIN and ivc[0] > 0)}
        table[c] = {**S, "minus_v0": r5(lead), "interval_98_75": iv, "recon_minus_v0": r5(S["recon_mean"] - v0["recon_mean"]),
                    "leak_minus_v0": r5(S["leak_mean"] - v0["leak_mean"]), "recon_condition": bool(recon_ok), "leak_condition": bool(leak_ok),
                    "raises": raises, "closes": closes, "lowers": lowers, "verdict": verdict,
                    "yellow_magenta": ym, "yellow_magenta_passes": bool(all(x["passes"] for x in ym.values())),
                    "gap_swap_minus_own_recon": r5(S["swap_both_right_mean"] - S["recon_mean"])}
    passing = [c for c in CANDS[1:] if table[c]["raises"]]
    best = max(passing, key=lambda c: table[c]["minus_v0"]) if passing else None
    floors = {}
    for c in CANDS:
        for s in SEEDS:
            floors[f"{c}-s{s}"] = reads[(c, s)]["label_only"]["variety"]["both_right"]
    preds = predictions_against(table, s0)
    res = {"design": DESIGN, "bars": BAR_TEXT, "predictions": PREDICTIONS, "smoke": SMOKE,
           "v0": {**v0, "seed0_is_study4": v0_study4, "seed0_largest_code_difference_from_study4": tr0.get("largest_code_difference_from_study4"),
                  "reproduction_tolerance": REPRO_TOL},
           "table": table, "passing_raises": passing, "best": best,
           "recipe_for_d54_arm6": (f"{best} ({CAND_NAMES[best]})" if best else "study 4's recipe (no candidate passes 'raises')"),
           "variety_floor_per_vae": floors, "step0": s0, "predictions_against_outcomes": preds,
           "bootstrap": f"{BOOTSTRAP} resamples of the 50 unseen pairs (seed {BOOTSTRAP_SEED}), {INTERVAL_BARS} percent percentile; "
                        f"yellow and magenta: resamples of that colour's 5 unseen pairs (seed {BOOTSTRAP_SEED} + 1 + colour index)",
           "weights": {"V2_decoder_weights_study4": json.loads((vae_dir("V2", 0) / "train.json").read_text()).get("decoder_weights_study4"),
                       "V2_decoder_weights_v2": json.loads((vae_dir("V2", 0) / "train.json").read_text()).get("decoder_weights_v2")},
           "train_seconds": {f"{c}-s{s}": json.loads((vae_dir(c, s) / "train.json").read_text())["seconds"] for c in CANDS for s in SEEDS},
           "provenance": provenance()}
    v.write_json(out / "d55-read.json", res)
    write_md(out, res)
    log(best=best, verdicts={c: table[c]["verdict"] for c in table})


def predictions_against(table, s0):
    out = {}
    if s0:
        out["step0"] = "held" if s0["prediction_held"] else "failed"
    for c in ("V1", "V3", "V4"):
        t = table[c]
        out[c] = f"verdict {t['verdict']}; swap mean {t['swap_both_right_mean']:.3f}"
    t = table["V2"]
    out["V2"] = (f"verdict {t['verdict']}; reconstruction {t['recon_minus_v0']:+.3f} against V0 (predicted +0.01 to +0.03); swap "
                 f"{t['minus_v0']:+.3f} against V0 (predicted within 0.03)")
    out["V4_yellow_magenta"] = "fixed" if table["V4"]["yellow_magenta_passes"] else "not fixed"
    out["any_closes"] = "yes" if any(table[c]["closes"] for c in table) else "no"
    return out


def g4(x):
    return "not computed (smoke)" if x is None else f"{x:.4g}"


def fmt_iv(iv):
    return f"[{iv[0]:+.3f}, {iv[1]:+.3f}]"


def write_md(out, res):
    v0, T = res["v0"], res["table"]
    L = ["# D55: an improved split VAE and the decoder ceiling, the read", ""]
    if res["smoke"]:
        L += ["**SMOKE RUN: sizes shrunk, nothing here is a result.**", ""]
    P = res["provenance"]
    L += [f"Design: {res['design']}. Made by `2-classifier-guidance/scripts/paper1/paper1_d55.py` on branch `{P['branch']}`, commit "
          f"`{P['commit'][:8]}`, {P['utc']} UTC. Every number below is in `d55-read.json` beside this file, and each VAE's own read "
          "(`vae-<candidate>-s<seed>/read.json`) carries its candidate and seed beside every metric.", "",
          f"**The bars, as registered.** {res['bars']}", ""]
    if v0["seed0_is_study4"]:
        L += [f"**The control.** V0 seed 0 did not reproduce study 4's codes to within {res['v0']['reproduction_tolerance']} (largest "
              f"difference {g4(v0['seed0_largest_code_difference_from_study4'])}), so, as the design sets out, V0 is study 4's own VAE "
              "(`paper1-d53v/vae-split`) plus seeds 1 and 2. The retrained seed 0 is kept in `vae-V0-s0/` and not used in any bar.", ""]
    else:
        L += [f"**The control.** V0 seed 0 reproduces study 4's codes to within {res['v0']['reproduction_tolerance']} (largest difference "
              f"{g4(v0['seed0_largest_code_difference_from_study4'])}).", ""]
    L += ["## The five candidates", "",
          "Swap both right is the share of the 5,000 swap pictures (unseen pairs, 100 per pair, seed 5313) that D44's scorer reads as "
          "the asked digit in the asked colour, mean over seeds 0, 1 and 2. The difference from V0 is per pair, bootstrapped over the "
          "50 unseen pairs at 98.75 percent. Seen reconstruction is both right on the 6,000 seen validation pictures. Leakage gain is "
          "the 03:25 gain probe's mean over its two directions. Yellow and magenta are swap colour right in those colours.", "",
          "| Candidate | Swap both right (seeds 0, 1, 2) | Minus V0 [98.75%] | Seen reconstruction | Leakage gain | Yellow / magenta colour right | Verdict |",
          "|---|---|---|---|---|---|---|",
          f"| V0: {CAND_NAMES['V0']} | {v0['swap_both_right_mean']:.3f} ({', '.join(f'{x:.3f}' for x in v0['swap_per_seed'])}) | | "
          f"{v0['recon_mean']:.3f} | {v0['leak_mean']:.4f} | {v0['yellow_magenta_colour_right']['yellow']:.3f} / "
          f"{v0['yellow_magenta_colour_right']['magenta']:.3f} | control |"]
    for c, t in T.items():
        L.append(f"| {c}: {CAND_NAMES[c]} | {t['swap_both_right_mean']:.3f} ({', '.join(f'{x:.3f}' for x in t['swap_per_seed'])}) | "
                 f"{t['minus_v0']:+.3f} {fmt_iv(t['interval_98_75'])} | {t['recon_mean']:.3f} ({t['recon_minus_v0']:+.3f}) | "
                 f"{t['leak_mean']:.4f} ({t['leak_minus_v0']:+.4f}) | {t['yellow_magenta_colour_right']['yellow']:.3f} / "
                 f"{t['yellow_magenta_colour_right']['magenta']:.3f} | {t['verdict']} |")
    L += ["", "## Each bar's verdict", ""]
    for c, t in T.items():
        L.append(f"- **{c}, {t['verdict']}.** Ahead of V0 by {t['minus_v0']:+.4f}, interval {fmt_iv(t['interval_98_75'])} "
                 f"(raise needs at least +0.05 with the interval above 0). Seen reconstruction {t['recon_minus_v0']:+.4f} against V0 "
                 f"(no lower than -0.02: {'met' if t['recon_condition'] else 'not met'}); leakage gain {t['leak_minus_v0']:+.4f} against "
                 f"V0 (no higher than +0.03: {'met' if t['leak_condition'] else 'not met'}). Swap minus its own reconstruction "
                 f"{t['gap_swap_minus_own_recon']:+.3f} (closing needs at least -0.03). Yellow and magenta bar: "
                 + "; ".join(f"{k} {y['colour_right']:.3f} (V0 {y['v0']:.3f}, {y['minus_v0']:+.3f} {fmt_iv(y['interval_98_75'])}, "
                             f"{'passes' if y['passes'] else 'fails'})" for k, y in t["yellow_magenta"].items())
                 + f"; {'passes' if t['yellow_magenta_passes'] else 'fails'}.")
    L += ["", f"**Passing 'raises':** {', '.join(res['passing_raises']) or 'none'}. **Recipe for D54's arm 6:** {res['recipe_for_d54_arm6']}.", "",
          "## The variety floor", "",
          "The label-only variety read (a random digit-d training picture's shape block with a random colour-c training picture's "
          "colour block, 100 per unseen pair, seed 5312) per VAE; an expert-based latent arm counts as adding something only when "
          "ahead of its own VAE's floor with the 95 percent interval over the 50 pairs above 0.", "",
          "| VAE | Variety both right |", "|---|---|"]
    for k, val in res["variety_floor_per_vae"].items():
        L.append(f"| {k} | {val:.3f} |")
    s0 = res["step0"]
    if s0:
        L += ["", "## Step 0: what the wrong yellows and magentas read as (study 4's VAE)", ""]
        for name in ("registered_swap_npz", "diagnostics_100_per_pair_seed5313"):
            d = s0[name]
            for col in ("yellow", "magenta"):
                w = d["wrong_yellow_magenta"][col]
                L.append(f"- {name}, {col}: {w['wrong']} wrong of {w['asked']}; read as {w['read_as']}; share read as {w['neighbour']} "
                         f"{w['share_read_as_neighbour']}; mean stroke RGB of the wrong ones {w['mean_stroke_rgb_of_wrong']}, of the right "
                         f"ones {w['mean_stroke_rgb_of_right']}.")
        L.append(f"\nPrediction ({s0['prediction']}): **{'held' if s0['prediction_held'] else 'failed'}**.")
        for k, r in s0["study4b_against_floor"].items():
            if "missing" in r:
                continue
            L.append(f"\nStudy 4b's block experts at {k.upper()}: both right {r['both_right']:.4f} against study 4's variety "
                     f"{s0['study4_variety']['both_right']:.4f}: {r['minus_variety']:+.4f}, 95 percent interval {fmt_iv(r['interval_95'])}; "
                     f"{'clears' if r['clears_floor'] else 'does not clear'} the floor.")
    L += ["", "## Predictions against outcomes", ""]
    for k, p in res["predictions"].items():
        L.append(f"- **{k}.** Predicted: {p} Outcome: {res['predictions_against_outcomes'].get(k, 'see the experts section')}.")
    L += ["", f"V2's decoder weights: study 4's {res['weights']['V2_decoder_weights_study4']:,}, V2's {res['weights']['V2_decoder_weights_v2']:,}.", ""]
    ex = out / "experts" / "experts-read.json"
    if ex.exists():
        e = json.loads(ex.read_text())
        L += ["## The experts on the best VAE", ""]
        if e.get("skipped"):
            L.append(f"Skipped: {e['reason']}")
        else:
            L.append(f"Study 4b's block experts on {e['vae']} (seed 0), D44's 5,000 unseen requests. Ceiling (its swap read, 100 per "
                     f"pair): {e['ceiling']:.4f}. Floor (its variety read): {e['floor']:.4f}.")
            L.append("")
            L.append("| Read | Both right | Minus floor [95%] | Clears floor | Minus ceiling |")
            L.append("|---|---|---|---|---|")
            for k, r in e["reads"].items():
                L.append(f"| {k} | {r['both_right']:.4f} | {r['minus_floor']:+.4f} {fmt_iv(r['interval_95'])} | {r['clears_floor']} | "
                         f"{r['minus_ceiling']:+.4f} |")
    (out / "d55-read.md").write_text("\n".join(L) + "\n")


# ---------------------------------------------------------------------------------------------------------------------------------------
# the experts on the best VAE


@torch.no_grad()
def sample_block(ex_dir, vae, k):
    f = ex_dir / f"unseen-k{k}.npz"
    if f.exists():
        return np.load(f)
    ex = json.loads((ex_dir / "experts.json").read_text())
    nets = v2.load_set(ex_dir)
    mean = torch.tensor(ex["scale"]["mean"], device=DEV)
    std = torch.tensor(ex["scale"]["std"], device=DEV)
    rows = v.request_rows("unseen")
    pics, order = [], []
    for d, c in d48.combos_of(rows):
        ss = sorted(s for dd, cc, s in rows if (dd, cc) == (d, c))
        den = v2.make_denoiser("block", nets, d, c, len(ss))
        hook = ps.push_corrector(den, ss, k, v.CORR_SIZE) if k > 0 else None
        x = ps.heun(den, v.latent_start(ss), ps.sigmas(), after_step=hook)
        pics.append(v.to_uint8(vae.decode(x / v.SIGMA_DATA * std + mean)))
        order += [(d, c, s) for s in ss]
    r = np.array(order)
    np.savez(f, pictures=np.concatenate(pics), digit=r[:, 0], colour=r[:, 1], seed=r[:, 2])
    return np.load(f)


def cmd_experts(args):
    out = v.folder(run_name(), "experts")
    f = out / "experts-read.json"
    rd = json.loads((base() / "d55-read.json").read_text())
    if f.exists():
        if "experts" not in rd:                                  # fold a recorded result or skip into the read
            fold_experts(rd, json.loads(f.read_text()))
        log(already=str(f))
        return
    best = rd["best"]
    if best is None and not SMOKE:
        res = {"skipped": True, "reason": "no candidate passes 'raises'; the design runs this step only if one does"}
        v.write_json(f, res)
        fold_experts(rd, res)
        log(experts="skipped, no candidate passes raises")
        return
    best = best or "V1"                                        # a smoke goes past the rule to check the code after it
    vdir = vae_dir(best, 0)
    vae = load_cand_vae(best, 0)
    codes = np.load(cand_codes_path(best, 0))["train"]
    D = v.data()
    if not (out / "experts.json").exists():
        mean, std = codes.mean(0), codes.std(0)
        sc = (codes - mean) / std * v.SIGMA_DATA
        rec = {"kind": "block", "vae": str(vdir), "stopped": False, "scale": {"mean": mean.tolist(), "std": std.tolist(), "times": v.SIGMA_DATA},
               "models": {}}
        begin = time.time()
        for name, c, lab in (("digit", sc[:, :v.SHAPE_DIM], D["tr_d"]), ("colour", sc[:, v.SHAPE_DIM:], D["tr_c"])):
            net, losses = v.train_expert(name, c, lab)
            torch.save(net.state_dict(), out / f"{name}.pt")
            rec["models"][name] = {"dim": int(c.shape[1]), "losses": losses}
        rec.update(seconds=round(time.time() - begin, 1), device=ps.device_name())
        v.write_json(out / "experts.json", rec)
    net = d44.load_scorer()
    pairs = v.unseen_pairs()
    read = json.loads((vdir / "read.json").read_text())
    floor_per = np.array(read["label_only"]["variety"]["per_pair_both_right"])
    ceil_per = np.array(read["swap"]["per_pair_both_right"])
    boot = boot_index(len(pairs))
    req = v.request_rows("unseen")
    res = {"skipped": False, "vae": f"{best} seed 0 ({vdir})", "best": best, "ceiling": read["swap"]["both_right"],
           "floor": read["label_only"]["variety"]["both_right"], "reads": {}, "smoke": SMOKE}
    for k in EXPERT_KS:
        z = sample_block(out, vae, k)
        at = {int(s): i for i, s in enumerate(z["seed"])}
        x = z["pictures"][np.array([at[s] for *_, s in req])]
        dd, cc = np.array([r[0] for r in req]), np.array([r[1] for r in req])
        pd_, pc_ = d44.score(net, x)
        b = (pd_ == dd) & (pc_ == cc)
        per = d44.per_combo_shares(b, dd, cc, pairs)
        diff = per - floor_per
        iv = interval(diff, boot, INTERVAL_FLOOR)
        res["reads"][f"K {k}" + (" (registered)" if k == 0 else " (beside)")] = {
            "pictures": int(len(x)), "both_right": r5(b.mean()), "minus_floor": r5(diff.mean()), "interval_95": iv,
            "clears_floor": bool(diff.mean() > 0 and iv[0] > 0), "minus_ceiling": r5(per.mean() - ceil_per.mean()),
            "tracks_ceiling_within_0_03": bool(abs(per.mean() - ceil_per.mean()) <= EXPERTS_TRACK)}
    res["provenance"] = provenance()
    v.write_json(f, res)
    fold_experts(rd, res)
    log(experts=res["reads"])


def fold_experts(rd, res):
    rd["experts"] = res
    if res.get("skipped"):
        rd["predictions_against_outcomes"]["experts"] = f"not run: {res['reason']}"
    else:
        rd["predictions_against_outcomes"]["experts"] = "; ".join(
            f"{k}: {'beats' if r['clears_floor'] else 'does not beat'} its floor, {r['minus_ceiling']:+.3f} from the ceiling"
            for k, r in res["reads"].items())
    v.write_json(base() / "d55-read.json", rd)
    write_md(base(), rd)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--smoke", action="store_true")
    sub = ap.add_subparsers(dest="stage", required=True)
    for name in ("train", "read"):
        p = sub.add_parser(name)
        p.add_argument("--run", required=True)
        p.add_argument("--cand", choices=CANDS)
        p.add_argument("--seed", type=int, choices=SEEDS)
        p.add_argument("--all", action="store_true")
    for name in ("step0", "bars", "experts"):
        sub.add_parser(name).add_argument("--run", required=True)
    args = ap.parse_args(argv)
    if args.smoke:
        set_smoke()
    if args.run != run_name():
        raise SystemExit("--run is paper1-d55, or paper1-d55-smoke with --smoke")
    if args.stage in ("train", "read") and not args.all and (args.cand is None or args.seed is None):
        raise SystemExit("give --cand and --seed, or --all")
    prov = provenance()
    if prov["uncommitted_changes_in_scripts"] and not SMOKE:
        raise SystemExit("uncommitted changes in 2-classifier-guidance/scripts/paper1; commit before the run")
    {"train": cmd_train, "read": cmd_read, "step0": cmd_step0, "bars": cmd_bars, "experts": cmd_experts}[args.stage](args)


if __name__ == "__main__":
    main()
