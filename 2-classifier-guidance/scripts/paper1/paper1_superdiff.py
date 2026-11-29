#!/usr/bin/env python3
"""Paper 1's training-free baseline: SuperDiff's AND composition of the red and blue experts with the empty-scene model.

SuperDiff (Skreta et al., "The Superposition of Diffusion Models Using the Ito Density Estimator", arXiv 2412.17762, ICLR 2025)
composes models at sampling time, with no training. Along a stochastic reverse sampler it tracks each model's log density of the
current sample with the Ito density estimator, and AND picks, at every step, the weight kappa that makes both models' log densities
change by the same amount, so the sample stays equally likely under both. This file follows the authors' Stable Diffusion AND code
(notebooks/superposition_AND.ipynb in github.com/necludov/super-diffusion, the stochastic cell, lift 0), with the empty-scene model in
the role of the unconditional model.

The composed score. With s_j = (D_j(x, sigma) - x) / sigma^2 the score of expert j (EDM2's denoised-picture form) and w the guidance
scale:
    s = s_empty + w * [kappa (s_red - s_empty) + (1 - kappa) (s_blue - s_empty)]
the authors' vf = uncond + w * ((bg - uncond) + kappa (obj - bg)) with red as obj and blue as bg. At w = 2 and kappa = 0.5 this is
s_red + s_blue - s_empty, the plain sum, so the default (--guidance 2) is the plain sum with kappa chosen per step and per picture.

The sampler. EDM2's noise levels with rho 7 from sigma 80 down to 0.002 (paper1_sample's schedule) in --steps levels (default 200,
since a stochastic sampler needs more steps than Heun's 32), the variance-exploding reverse SDE taken by Euler-Maruyama: from sigma
to the next level sigma', h = sigma^2 - sigma'^2 and
    dx = h s + sqrt(h) z,   z standard normal from the seed's own CPU generator (NOISE_SEED_OFFSET + seed),
then a last step to sigma 0 that returns the composed denoised picture at sigma 0.002 with the last kappa. Starting noise is
paper1_sample.starting_noise at each seed, the same as every other row.

The Ito density estimator (Theorem 1, with zero drift): along this sampler, d log q_j(x) = <s_j, dx> - (h / 2) |s_j|^2, so no
divergence is needed. AND asks d log q_red = d log q_blue at every step. With Delta = s_red - s_blue and a = s_empty + w (s_blue -
s_empty), dx = h (a + w kappa Delta) + sqrt(h) z is linear in kappa and the condition solves to
    kappa = [ (h / 2) (|s_red|^2 - |s_blue|^2) - <Delta, h a + sqrt(h) z> ] / (w h |Delta|^2)
summed over every pixel and channel of one picture; the authors' cell, written in scores instead of noise predictions. Kappa is not
clipped, as in their code; a picture with Delta exactly 0 keeps kappa 0.5. The running log densities are accumulated and their
difference is logged.

--kappa K fixes kappa at K for every step (no density read), the control: at --kappa 0.5 and --guidance 2 it is the plain sum
through this same stochastic sampler, which separates what kappa does from what the sampler does.

Outputs <run>/count-<k>/<seed:06d>.png (the layout the contact, overlap and count reads take), timing.jsonl, and kappa.json: per
count, per step, the median and the 5th and 95th percentiles of kappa over pictures, and the median final log-density gap
(log q_red - log q_blue) per picture.

Usage (cluster, through paper1_gpu.sbatch; folders absolute or under /datasets/mmolefe/poe_repair_min/paper1/):
  python paper1_superdiff.py sample --run paper1-superdiff-and-rows \
      --split paper1-first-lone-red/split.json --set evaluation --side touching --counts 1,2,3
  python paper1_superdiff.py sample --run paper1-superdiff-k05-rows --kappa 0.5 \
      --split paper1-first-lone-red/split.json --set evaluation --side touching --counts 1,2,3
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paper1_sample as ps  # noqa: E402

DEV = ps.DEV
STEPS = 200
GUIDANCE = 2.0
NOISE_SEED_OFFSET = 300000


def levels(steps, device=None):
    """`steps` EDM2 noise levels with rho 7 from sigma 80 to 0.002 (paper1_sample.sigmas' formula at another step count)."""
    i = torch.arange(steps, dtype=torch.float64)
    lo, hi, rho = ps.SIGMA_MIN, ps.SIGMA_MAX, ps.RHO
    return ((hi ** (1 / rho) + i / (steps - 1) * (lo ** (1 / rho) - hi ** (1 / rho))) ** rho).to(device or DEV)


def flat_dot(a, b):
    return (a * b).flatten(1).sum(1)


@torch.no_grad()
def superdiff_and(nets, x, k, seeds, steps=STEPS, guidance=GUIDANCE, kappa_fixed=None):
    """One batch of SuperDiff AND samples at count k from starting noise x (at sigma 80). Returns the final picture (n, 3, 64, 64) on
    EDM2's -1 to 1 scale, the kappa per step (steps - 1, n) and the final log-density gap per picture. Arithmetic in float64."""
    red, blue, empty = nets
    n = len(x)
    labels = ps.one_hot(k, n)
    gens = [torch.Generator().manual_seed(NOISE_SEED_OFFSET + int(s)) for s in seeds]
    t = levels(steps)
    x = x.double()
    ll_r = torch.zeros(n, dtype=torch.float64, device=DEV)
    ll_b = torch.zeros_like(ll_r)
    kappas = []
    kappa = torch.full((n,), 0.5, dtype=torch.float64, device=DEV)

    def guesses(x, sigma):
        sv = torch.full((n,), float(sigma), device=DEV)
        xf = x.float()
        return red(xf, sv, labels).double(), blue(xf, sv, labels).double(), empty(xf, sv, None).double()

    for i in range(steps - 1):
        sigma, nxt = t[i], t[i + 1]
        h = sigma ** 2 - nxt ** 2
        d_r, d_b, d_e = guesses(x, sigma)
        s_r, s_b, s_e = (d_r - x) / sigma ** 2, (d_b - x) / sigma ** 2, (d_e - x) / sigma ** 2
        z = torch.stack([torch.randn(3, 64, 64, generator=g) for g in gens]).to(DEV).double()
        delta = s_r - s_b
        a = s_e + guidance * (s_b - s_e)
        if kappa_fixed is None:
            denom = guidance * h * flat_dot(delta, delta)
            numer = 0.5 * h * (flat_dot(s_r, s_r) - flat_dot(s_b, s_b)) - flat_dot(delta, h * a + h.sqrt() * z)
            kappa = torch.where(denom > 0, numer / denom.clamp_min(1e-300), torch.full_like(numer, 0.5))
        else:
            kappa = torch.full((n,), float(kappa_fixed), dtype=torch.float64, device=DEV)
        s = a + guidance * kappa.view(-1, 1, 1, 1) * delta
        dx = h * s + h.sqrt() * z
        ll_r += flat_dot(s_r, dx) - 0.5 * h * flat_dot(s_r, s_r)
        ll_b += flat_dot(s_b, dx) - 0.5 * h * flat_dot(s_b, s_b)
        x = x + dx
        kappas.append(kappa)
    d_r, d_b, d_e = guesses(x, t[-1])                         # the last step, to sigma 0: the composed denoised picture
    k4 = kappa.view(-1, 1, 1, 1)
    x = d_e + guidance * (k4 * (d_r - d_e) + (1 - k4) * (d_b - d_e))
    return x.float(), torch.stack(kappas), ll_r - ll_b


def cmd_sample(args):
    if args.steps < 2 or args.guidance <= 0:
        raise SystemExit("--steps must be 2 or more and --guidance above 0")
    folder = ps.run_dir(args)
    nets, encoder = ps.load_three(args)
    counts = ps.parse_counts(args.counts)
    record, pictures, begin = {}, 0, time.time()
    for k in counts:
        ks, gaps = [], []
        for batch in ps.batches(ps.seeds_for(args, k), args.batch):
            x, _ = ps.starting_noise(batch)
            x, kap, gap = superdiff_and(nets, x, k, batch, args.steps, args.guidance, args.kappa)
            ps.save(ps.to_uint8(encoder, x), folder / f"count-{k}", batch)
            ks.append(kap.cpu())
            gaps += gap.cpu().tolist()
            pictures += len(batch)
        kap = torch.cat(ks, 1).numpy()
        record[f"count-{k}"] = {"kappa_median": np.round(np.median(kap, 1), 4).tolist(),
                                "kappa_p05": np.round(np.percentile(kap, 5, 1), 4).tolist(),
                                "kappa_p95": np.round(np.percentile(kap, 95, 1), 4).tolist(),
                                "log_density_gap_median": round(float(np.median(gaps)), 3),
                                "log_density_gap_abs_p95": round(float(np.percentile(np.abs(gaps), 95)), 3)}
    record["sigmas"] = np.round(levels(args.steps).cpu().numpy(), 5).tolist()
    (folder / "kappa.json").write_text(json.dumps(record) + "\n")
    seconds = time.time() - begin
    ps.log_json(folder, "timing", {"stage": "superdiff-and", "steps": args.steps, "guidance": args.guidance,
                                   "kappa": "fixed " + str(args.kappa) if args.kappa is not None else "AND, solved per step",
                                   "noise": f"one CPU generator per seed, seeded {NOISE_SEED_OFFSET} + seed", "counts": counts,
                                   "denoiser_calls_per_picture": 3 * args.steps,
                                   "seed_choice": {"seeds": args.seeds, "split": args.split, "set": args.set, "side": args.side,
                                                   "limit": args.limit},
                                   "pictures": pictures, "seconds": round(seconds, 1),
                                   "seconds_per_picture": round(seconds / max(1, pictures), 4), "device": ps.device_name()})


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)
    p = sub.add_parser("sample")
    p.add_argument("--run", required=True, help="the run name; outputs go to <root>/<run>/")
    p.add_argument("--root", default=str(ps.PAPER1_ROOT), help="where runs write (default %(default)s)")
    p.add_argument("--red-net", default=str(ps.RED_NET))
    p.add_argument("--blue-net", default=str(ps.BLUE_NET))
    p.add_argument("--empty-net", default=str(ps.EMPTY_NET))
    p.add_argument("--edm2", default=str(ps.EDM2_DIR), help="EDM2 checkout, for its pickles and seeding")
    p.add_argument("--batch", type=int, default=ps.BATCH)
    p.add_argument("--steps", type=int, default=STEPS, help="noise levels of the stochastic sampler (default %(default)s)")
    p.add_argument("--guidance", type=float, default=GUIDANCE,
                   help="w in s_empty + w [kappa (s_red - s_empty) + (1 - kappa)(s_blue - s_empty)] (default %(default)s: the plain "
                        "sum's total weight)")
    p.add_argument("--kappa", type=float, default=None, help="fix kappa (the control; default: AND, solved every step)")
    p.add_argument("--counts", default="1,2,3")
    p.add_argument("--seeds", help="seed ranges such as 20000-20255; or choose them from a split file below")
    p.add_argument("--split", help="split.json from paper1_sample.py split")
    p.add_argument("--set", choices=ps.SEED_SETS)
    p.add_argument("--side", choices=["touching", "apart"], default="touching")
    p.add_argument("--limit", type=int, help="the first N seeds in seed order, per count")
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    {"sample": cmd_sample}[args.stage](args)


if __name__ == "__main__":
    main()
