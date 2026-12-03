#!/usr/bin/env python3
"""P1-bg: the exact split of the learned correction's target on the 16 by 16 squares toy, in closed form, on CPU.

The question. Method A learns delta = D_joint - (D_red + D_blue - D_empty). That target mixes two parts:
  sampling gap   D_product - (D_red + D_blue - D_empty): the exact denoiser of the noised product p_red p_blue / p_empty minus the
                 plain sum of the noised experts' denoisers (the plain sum is exact only for the clean product, sigma 0)
  interaction    D_joint - D_product: the joint data's exact denoiser minus the exact noised-product denoiser
so correction = gap + interaction, exactly. On this toy every term is a Gaussian mixture and all of them are computed in closed form.

The toy (toy/squares_toy.py): 16 by 16 RGB on the -1 to 1 scale, black background, a 4 by 4 red square (1, -1, -1) or blue square
(-1, -1, 1) at each of 169 positions, and 12,588 joint scenes where the two squares share an edge or overlap by 1 or 2 pixels, with
the overlap drawn twice (red in front, blue in front). Every picture of each set is one mixture component, no subsampling.

The models (float64 throughout):
  red, blue  equal-weight mixtures, one component per lone picture, covariance s^2 I
  empty      one Gaussian at the black canvas, covariance v^2 I
  product    p_red p_blue / p_empty: one Gaussian per (red i, blue j) pair, precision lam = 1/s^2 + 1/s^2 - 1/v^2 (must be positive for
             every pair; the run refuses otherwise), mean m_ij = ((a_i + b_j) / s^2 - e / v^2) / lam, log weight from the Gaussian
             product formula (log of the integral of the pair's unnormalised product)
  joint      equal-weight mixture over the 12,588 joint scenes, covariance s^2 I
  noised     every component's covariance grows by sigma^2; a mixture's denoiser E[x0 | x] is
             sum_k post_k(x) [m_k + c2 / (c2 + sigma^2) (x - m_k)], post_k = softmax_k(log w_k - |x - m_k|^2 / (2 (c2 + sigma^2)))
  plain sum  D_red + D_blue - D_empty in the denoised-picture form paper1_interaction.combined() uses

S = 1e-3 (pixel value units on the -1 to 1 scale): half of the sampler's smallest noise level (0.002), so at every level on the
grid each mixture behaves like the toy's finite training set (the toy's own exact denoisers are point masses, s = 0) while every
density stays proper. V_OVER_S = 1 (v = s): the clean product's component means are then exactly the overlays a_i + b_j - e (the
plain sum of the two pictures, purple where they overlap), which is what the toy's point-mass empty gives; any wider empty leaves the
background counted twice and dims the squares (at v = 2s a red square's R value is 1/7 in place of 1). V_SENSITIVITY reruns the split
at v = 2s for that reason, and only for that.

Queries: at each of the 32 noise levels of the sampler's EDM schedule (80 to 0.002, rho 7; squares_toy.sigmas), N_QUERY points
x = x0 + sigma eps with x0 drawn from the joint mixture (a joint scene plus s-noise), one generator per level (seed 1000 + level),
shared by every v. Overlap pixels: the pixels inside both the red and the blue square of the query's joint scene (none for the
edge-sharing scenes). Sizes are root mean square over pixel values (3 channels) pooled over the queries' pixels in the region; shares
are projection shares, gap . c / |c|^2 and interaction . c / |c|^2 summed over the region, which add to 1 exactly; the cosine is
between gap and interaction, pooled the same way.

Sanity checks, run first; the run stops if one fails:
  nearest      each noised mixture (red, blue, joint, product) at sigma 0.002, 0.01, 0.05 and 0.2, at a component mean plus sigma
               noise, gives the largest posterior to the nearest component (Euclidean) and lands within sigma (rms per value) of it
  product      one red and one blue component in all 768 dimensions: log N(a, s^2) + log N(b, s^2) - log N(e, v^2) minus
               log N(m, 1/lam) is the formula's log normaliser at every test point; and in one dimension, two by two components with
               unequal weights, the closed-form noised-product denoiser matches numerical quadrature of E[x0 | x]
  plain sum    with experts on disjoint coordinates and the empty broad (v toward infinity), the plain sum matches the product's
               denoiser by two-dimensional quadrature; with both experts on the same coordinate it does not (the check has teeth)

Outputs: /datasets/mmolefe/poe_repair_min/paper1/paper1-p1bg-exact-split/split.json and split.png.

  /home-mscluster/mmolefe/miniforge3/envs/co3/bin/python 2-classifier-guidance/scripts/paper1/paper1_exact_split.py
"""
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "toy"))
import squares_toy as st  # noqa: E402

OUT = Path(os.environ.get("P1BG_OUT", "/datasets/mmolefe/poe_repair_min/paper1/paper1-p1bg-exact-split"))
S = 1e-3
V_OVER_S = 1.0
V_SENSITIVITY = (2.0,)
N_QUERY = 384
CHUNK = 4096                      # components per block when forming posteriors
torch.set_num_threads(int(os.environ.get("P1BG_THREADS", "8")))
DT = torch.float64


# -------------------------------------------------------------------------------------------------------------------------------------
# Gaussian mixtures with one shared isotropic component variance


class Mixture:
    def __init__(self, means, logw, c2):
        self.M = means.to(DT)
        self.lw = logw.to(DT)
        self.c2 = float(c2)
        self.sq = (self.M ** 2).sum(1)

    def denoise(self, x, sigma, return_argmax=False):
        """E[x0 | x] under x = x0 + sigma eps, x0 from the mixture. x is (n, d) float64."""
        var = self.c2 + sigma ** 2
        xsq = (x ** 2).sum(1, keepdim=True)
        # streaming log-sum-exp over component blocks
        run_max = torch.full((len(x), 1), -math.inf, dtype=DT)
        run_sum = torch.zeros(len(x), 1, dtype=DT)
        run_mean = torch.zeros_like(x)
        best_val = torch.full((len(x),), -math.inf, dtype=DT)
        best_idx = torch.zeros(len(x), dtype=torch.long)
        for k in range(0, len(self.M), CHUNK):
            M, sq, lw = self.M[k:k + CHUNK], self.sq[k:k + CHUNK], self.lw[k:k + CHUNK]
            d2 = (xsq - 2 * x @ M.T + sq[None]).clamp_min(0)
            lg = lw[None] - d2 / (2 * var)
            bmax = lg.max(1, keepdim=True).values
            new_max = torch.maximum(run_max, bmax)
            scale = torch.exp(run_max - new_max)
            e = torch.exp(lg - new_max)
            run_sum = run_sum * scale + e.sum(1, keepdim=True)
            run_mean = run_mean * scale + e @ M
            run_max = new_max
            v, i = lg.max(1)
            upd = v > best_val
            best_val = torch.where(upd, v, best_val)
            best_idx = torch.where(upd, i + k, best_idx)
        mbar = run_mean / run_sum
        D = mbar + (self.c2 / var) * (x - mbar)
        return (D, best_idx) if return_argmax else D


def equal_mixture(pics, s):
    X = pics.flatten(1).to(DT)
    return Mixture(X, torch.full((len(X),), -math.log(len(X)), dtype=DT), s ** 2)


def empty_denoiser(e, v):
    def D(x, sigma):
        return e[None] + (v ** 2 / (v ** 2 + sigma ** 2)) * (x - e[None])
    return D


def product_pair_terms(a, b, e, sa2, sb2, v2):
    """For one red component a (d,) and a block of blue components b (n, d): precision lam, means m (n, d) and the full log
    normaliser log Z = log integral N(x; a, sa2) N(x; b, sb2) / N(x; e, v2) dx (constants included)."""
    d = a.shape[-1]
    lam = 1 / sa2 + 1 / sb2 - 1 / v2
    eta = a[None] / sa2 + b / sb2 - e[None] / v2
    C = (a ** 2).sum() / sa2 + (b ** 2).sum(1) / sb2 - (e ** 2).sum() / v2
    logZ = (-0.5 * d * math.log(2 * math.pi * sa2) - 0.5 * d * math.log(2 * math.pi * sb2) + 0.5 * d * math.log(2 * math.pi * v2)
            + 0.5 * d * math.log(2 * math.pi / lam) - 0.5 * (C - (eta ** 2).sum(1) / lam))
    return lam, eta / lam, logZ


def product_mixture(red, blue, e, v):
    """p_red p_blue / p_empty as a mixture over every (red, blue) pair. Refuses unless every pair's combined precision is positive."""
    s2r = torch.full((len(red.M),), red.c2, dtype=DT)       # per-component variances (shared here, checked per pair anyway)
    s2b = torch.full((len(blue.M),), blue.c2, dtype=DT)
    lam_all = 1 / s2r[:, None] + 1 / s2b[None, :] - 1 / v ** 2
    n_bad = int((lam_all <= 0).sum())
    if n_bad:
        raise SystemExit(f"refusing to run: {n_bad} of {lam_all.numel()} red-blue pairs have combined precision <= 0 (v = {v})")
    means, logw = [], []
    for i in range(len(red.M)):
        lam, m, logZ = product_pair_terms(red.M[i], blue.M, e, red.c2, blue.c2, v ** 2)
        means.append(m)
        logw.append(red.lw[i] + blue.lw + logZ)
    logw = torch.cat(logw)
    logw = logw - torch.logsumexp(logw, 0)
    return Mixture(torch.cat(means), logw, 1 / lam), {"pairs": int(lam_all.numel()), "pairs_with_positive_precision":
                                                      int((lam_all > 0).sum()), "min_combined_precision": float(lam_all.min()),
                                                      "product_component_std": float((1 / lam) ** 0.5)}


# -------------------------------------------------------------------------------------------------------------------------------------
# Sanity checks


def check_nearest(name, mix, n=64, seed=0):
    g = torch.Generator().manual_seed(seed)
    idx = torch.randint(0, len(mix.M), (n,), generator=g)
    rows = []
    for sigma in (0.002, 0.01, 0.05, 0.2):
        x = mix.M[idx] + sigma * torch.randn(n, mix.M.shape[1], generator=g, dtype=DT)
        D, am = mix.denoise(x, sigma, return_argmax=True)
        # nearest component by plain Euclidean distance, computed separately
        d2 = torch.cat([((x[:, None] - mix.M[None, k:k + 512]) ** 2).sum(-1) for k in range(0, len(mix.M), 512)], 1)
        nearest = d2.argmin(1)
        rms = ((D - mix.M[nearest]) ** 2).mean(1).sqrt()
        ok = bool((am == nearest).all()) and bool((rms <= sigma).all())
        rows.append({"sigma": sigma, "argmax_is_nearest": int((am == nearest).sum()), "of": n,
                     "max_rms_to_nearest": float(rms.max()), "passed": ok})
    return {"mixture": name, "rows": rows, "passed": all(r["passed"] for r in rows)}


def check_product_fulldim(a, b, e, s, v, seed=1):
    """One red and one blue component in all dimensions: the log ratio of the direct product to the formula's Gaussian is the
    formula's log normaliser at every point."""
    d = a.shape[0]
    lam, m, logZ = product_pair_terms(a, b[None], e, s ** 2, s ** 2, v ** 2)
    m, logZ = m[0], float(logZ[0])

    def logN(x, mu, var):
        return -0.5 * d * math.log(2 * math.pi * var) - ((x - mu) ** 2).sum(-1) / (2 * var)
    g = torch.Generator().manual_seed(seed)
    x = m[None] + 3 * s * torch.randn(50, d, generator=g, dtype=DT)
    direct = logN(x, a, s ** 2) + logN(x, b, s ** 2) - logN(x, e, v ** 2)
    ratio = direct - logN(x, m, 1 / lam)
    err = float((ratio - logZ).abs().max())
    return {"v_over_s": v / s, "log_normaliser": logZ, "max_abs_error": err, "passed": err < 1e-6 * max(1.0, abs(logZ))}


def check_product_quadrature_1d():
    """One dimension, two red and two blue components with unequal weights: closed-form noised-product denoiser against
    numerical quadrature of E[x0 | x]."""
    a, wa = torch.tensor([[-1.0], [0.8]], dtype=DT), torch.tensor([0.3, 0.7], dtype=DT)
    b, wb = torch.tensor([[-0.5], [1.2]], dtype=DT), torch.tensor([0.6, 0.4], dtype=DT)
    e, s, v = torch.tensor([0.0], dtype=DT), 0.3, 0.5
    red, blue = Mixture(a, wa.log(), s ** 2), Mixture(b, wb.log(), s ** 2)
    prod, _ = product_mixture(red, blue, e, v)
    grid = torch.linspace(-8, 8, 160001, dtype=DT)

    def logmix(x, M, w, var):
        return torch.logsumexp(w.log()[None] - (x[:, None] - M[None, :, 0]) ** 2 / (2 * var) - 0.5 * math.log(2 * math.pi * var), 1)
    logq = logmix(grid, a, wa, s ** 2) + logmix(grid, b, wb, s ** 2) - (-(grid - e[0]) ** 2 / (2 * v ** 2)
                                                                      - 0.5 * math.log(2 * math.pi * v ** 2))
    worst = 0.0
    for sigma in (0.05, 0.5, 3.0):
        xs = torch.linspace(-2, 2, 9, dtype=DT)
        lw = logq[None] - (xs[:, None] - grid[None]) ** 2 / (2 * sigma ** 2)
        w = torch.softmax(lw, 1)
        quad = (w * grid[None]).sum(1)
        closed = prod.denoise(xs[:, None], sigma)[:, 0]
        worst = max(worst, float((quad - closed).abs().max()))
    return {"max_abs_error": worst, "passed": worst < 1e-6}


def check_plain_sum_identity():
    """Experts on disjoint coordinates (red on x1, blue on x2), empty broad (V = 1e4 standing in for infinity): the plain sum
    D_red + D_blue - D_empty matches the product's denoiser computed by two-dimensional quadrature. Then both experts on x1: it
    does not. Analytically: with p_red = f(x1) u(x2), p_blue = u(x1) g(x2), p_empty = u(x1) u(x2), the product is f(x1) g(x2);
    isotropic noise factorises across coordinates, so D_product = (D_f, D_g), while D_red = (D_f, D_u), D_blue = (D_u, D_g) and
    D_empty = (D_u, D_u), whose plain sum is (D_f, D_g). This holds for any factorised empty u, including v = s in the main run."""
    V, s = 1e4, 0.3
    fa, fw = torch.tensor([-1.0, 0.7]), torch.tensor([0.5, 0.5])
    gb, gw = torch.tensor([-0.4, 1.1]), torch.tensor([0.25, 0.75])

    def d1(M, w, var, x, sigma):                    # 1-D mixture denoiser
        mix = Mixture(M[:, None].to(DT), w.log().to(DT), var)
        return mix.denoise(x[:, None], sigma)[:, 0]

    def dbroad(x, sigma):                           # broad Gaussian at 0, variance V^2
        return V ** 2 / (V ** 2 + sigma ** 2) * x
    grid = torch.linspace(-6, 6, 1201, dtype=DT)
    G1, G2 = torch.meshgrid(grid, grid, indexing="ij")

    def logm(x, M, w, var):
        return torch.logsumexp(w.log().to(DT)[None] - (x.reshape(-1, 1) - M.to(DT)[None]) ** 2 / (2 * var), 1).reshape(x.shape)
    out = {}
    for case in ("disjoint", "same_coordinate"):
        if case == "disjoint":
            logq = logm(G1, fa, fw, s ** 2) + logm(G2, gb, gw, s ** 2)      # f(x1) g(x2); the broad factors cancel to within 1e-8
        else:
            logq = logm(G1, fa, fw, s ** 2) + logm(G1, gb, gw, s ** 2)      # both on x1, flat in x2 (x2 is then left out)
        worst = 0.0
        for sigma in (0.1, 0.5, 2.0):
            pts = torch.tensor([[-1.0, 0.5], [0.3, -0.2], [0.9, 1.3]], dtype=DT)
            if case == "disjoint":
                lw = logq[None] - ((pts[:, 0, None, None] - G1[None]) ** 2 + (pts[:, 1, None, None] - G2[None]) ** 2) / (2 * sigma ** 2)
                w = torch.softmax(lw.reshape(len(pts), -1), 1).reshape(lw.shape)
                quad = torch.stack([(w * G1[None]).sum((1, 2)), (w * G2[None]).sum((1, 2))], 1)
                plain = torch.stack([d1(fa, fw, s ** 2, pts[:, 0], sigma) + dbroad(pts[:, 0], sigma) - dbroad(pts[:, 0], sigma),
                                     dbroad(pts[:, 1], sigma) + d1(gb, gw, s ** 2, pts[:, 1], sigma) - dbroad(pts[:, 1], sigma)], 1)
            else:
                lq = logq[:, 0]
                lw = lq[None] - (pts[:, 0, None] - grid[None]) ** 2 / (2 * sigma ** 2)
                quad = (torch.softmax(lw, 1) * grid[None]).sum(1)[:, None]
                plain = (d1(fa, fw, s ** 2, pts[:, 0], sigma) + d1(gb, gw, s ** 2, pts[:, 0], sigma)
                         - dbroad(pts[:, 0], sigma))[:, None]
            worst = max(worst, float((quad - plain).abs().max()))
        out[case] = worst
    return {"disjoint_max_abs_error": out["disjoint"], "same_coordinate_max_abs_difference": out["same_coordinate"],
            "passed": out["disjoint"] < 1e-6 and out["same_coordinate"] > 1e-2}


# -------------------------------------------------------------------------------------------------------------------------------------
# The split


def overlap_mask(meta_row):
    rr, rc, br, bc = (int(t) for t in meta_row[:4])
    m = torch.zeros(st.H, st.H, dtype=torch.bool)
    r0, r1 = max(rr, br), min(rr, br) + st.SIDE
    c0, c1 = max(rc, bc), min(rc, bc) + st.SIDE
    if r1 > r0 and c1 > c0:
        m[r0:r1, c0:c1] = True
    return m


def split_at(levels, queries, red, blue, empty, prod, joint):
    rows = []
    for li, (sigma, (x, masks)) in enumerate(zip(levels, queries)):
        t0 = time.time()
        Dr, Db, De = red.denoise(x, sigma), blue.denoise(x, sigma), empty(x, sigma)
        plain = Dr + Db - De
        Dp, Dj = prod.denoise(x, sigma), joint.denoise(x, sigma)
        c, g, i = Dj - plain, Dp - plain, Dj - Dp
        inside = masks[:, None].expand(-1, 3, -1, -1).reshape(len(x), -1)
        row = {"sigma": sigma}
        for name, sel in (("inside", inside), ("outside", ~inside), ("all", torch.ones_like(inside))):
            n = int(sel.sum())
            if n == 0:
                row[name] = None
                continue
            cs, gs, is_ = c[sel], g[sel], i[sel]
            cc, gg, ii = float((cs * cs).sum()), float((gs * gs).sum()), float((is_ * is_).sum())
            gc, ic, gi = float((gs * cs).sum()), float((is_ * cs).sum()), float((gs * is_).sum())
            row[name] = {
                "n_values": n,
                "rms_correction": math.sqrt(cc / n), "rms_sampling_gap": math.sqrt(gg / n), "rms_interaction": math.sqrt(ii / n),
                "share_sampling_gap": gc / cc if cc > 0 else None, "share_interaction": ic / cc if cc > 0 else None,
                "cosine_gap_interaction": gi / math.sqrt(gg * ii) if gg > 1e-30 and ii > 1e-30 else None,
                "max_abs_sampling_gap": float(gs.abs().max()),
            }
        rows.append(row)
        a = row["all"]
        print(f"  level {li:2d} sigma {sigma:9.4f}  rms corr {a['rms_correction']:.4f} gap {a['rms_sampling_gap']:.2e} "
              f"int {a['rms_interaction']:.4f}  ({time.time() - t0:.1f}s)", flush=True)
    return rows


def make_queries(levels, joint_pics, meta):
    J = joint_pics.flatten(1).to(DT)
    out = []
    for li, sigma in enumerate(levels):
        g = torch.Generator().manual_seed(1000 + li)
        idx = torch.randint(0, len(J), (N_QUERY,), generator=g)
        x0 = J[idx] + S * torch.randn(N_QUERY, J.shape[1], generator=g, dtype=DT)
        x = x0 + sigma * torch.randn(N_QUERY, J.shape[1], generator=g, dtype=DT)
        masks = torch.stack([overlap_mask(meta[k]) for k in idx.tolist()])
        out.append((x, masks))
    return out


def figure(result, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    main = result["runs"][f"v_over_s={V_OVER_S:g}"]["levels"]
    sens = result["runs"][f"v_over_s={V_SENSITIVITY[0]:g}"]["levels"]
    floor = 1e-8
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, region, title in ((axes[0], "inside", "inside the overlap pixels"), (axes[1], "outside", "outside the overlap pixels")):
        s_ = [r["sigma"] for r in main if r[region]]
        get = lambda rows, k: [max(r[region][k], floor) for r in rows if r[region]]  # noqa: E731
        ax.plot(s_, get(main, "rms_correction"), "k-", lw=2, label="full correction (joint minus plain sum)")
        ax.plot(s_, get(main, "rms_interaction"), "-", color="#c0392b", lw=1.5, label="interaction (joint minus exact product)")
        ax.plot(s_, get(main, "rms_sampling_gap"), "-", color="#2471a3", lw=1.5,
                label="sampling gap (exact product minus plain sum), v = s")
        ax.plot(s_, get(sens, "rms_sampling_gap"), ":", color="#2471a3", lw=1.5,
                label="sampling gap if the empty model is twice as wide (v = 2s)")
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_ylim(floor * 0.5, 3)
        ax.set_xlabel("noise level sigma (log scale)"); ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3, which="both", lw=0.4)
    axes[0].set_ylabel("size: root mean square per pixel value\n(-1 to 1 scale; values below 1e-8 drawn at 1e-8)")
    axes[1].legend(fontsize=7.5, loc="lower right")
    fig.suptitle("16 by 16 squares toy, closed form: what the correction is made of at each noise level "
                 f"({N_QUERY} queries per level from the noised joint data)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main():
    t_start = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    red_p, blue_p, empty_p = st.single_set(st.RED), st.single_set(st.BLUE), st.empty_set()
    joint_p, meta = st.joint_set()
    e = empty_p.flatten(1)[0].to(DT)
    red, blue, joint = equal_mixture(red_p, S), equal_mixture(blue_p, S), equal_mixture(joint_p, S)
    print(f"sets: red {len(red_p)}, blue {len(blue_p)}, joint {len(joint_p)} "
          f"(edge {int((meta[:, 4] == 0).sum())}, overlap {int((meta[:, 4] > 0).sum())})", flush=True)

    # ---- sanity checks first
    print("sanity checks", flush=True)
    checks = {}
    checks["product_fulldim"] = [check_product_fulldim(red.M[40], blue.M[45], e, S, S * k) for k in (1.0, 2.0, 10.0)]
    checks["product_fulldim_nonorthogonal"] = check_product_fulldim(red.M[40], red.M[41], e, S, S * 2.0)
    checks["product_quadrature_1d"] = check_product_quadrature_1d()
    checks["plain_sum_identity"] = check_plain_sum_identity()
    prod_main, prod_info = product_mixture(red, blue, e, S * V_OVER_S)
    checks["nearest"] = [check_nearest(n, m) for n, m in (("red", red), ("blue", blue), ("joint", joint), ("product", prod_main))]
    flat = (checks["product_fulldim"] + [checks["product_fulldim_nonorthogonal"], checks["product_quadrature_1d"],
                                         checks["plain_sum_identity"]] + checks["nearest"])
    for c in flat:
        print("  ", json.dumps(c)[:300], flush=True)
    if not all(c["passed"] for c in flat):
        raise SystemExit("a sanity check failed; no split computed")

    levels = [float(t) for t in st.sigmas(torch.device("cpu"))[:-1]]
    queries = make_queries(levels, joint_p, meta)
    result = {
        "question": "P1-bg: split of the correction D_joint - (D_red + D_blue - D_empty) into sampling gap (D_product - plain sum) "
                    "and interaction (D_joint - D_product), all in closed form",
        "toy": "16 by 16 squares toy (2-classifier-guidance/scripts/paper1/toy/squares_toy.py): 4 by 4 squares, pixel values -1 to 1",
        "components": {"red": len(red_p), "blue": len(blue_p), "joint": len(joint_p),
                       "joint_edge_sharing": int((meta[:, 4] == 0).sum()), "joint_overlapping": int((meta[:, 4] > 0).sum()),
                       "product_pairs": prod_info["pairs"]},
        "s": S, "s_reason": "half the sampler's smallest noise level (0.002): every grid level sees the finite training sets",
        "v_main": S * V_OVER_S, "v_reason": "v = s makes the product's component means the overlays a + b - e exactly",
        "levels": levels, "n_query_per_level": N_QUERY,
        "query_rule": "x0 = joint scene (uniform) + s noise, x = x0 + sigma eps; generator seed 1000 + level index",
        "overlap_rule": "pixels inside both the red and the blue square of the query's joint scene (edge-sharing scenes have none)",
        "share_rule": "projection shares: sum(gap * correction) / sum(correction^2) and sum(interaction * correction) / "
                      "sum(correction^2) over the region; they add to 1",
        "sanity_checks": checks, "runs": {},
    }
    for k in (V_OVER_S,) + V_SENSITIVITY:
        v = S * k
        print(f"split at v = {k:g} s", flush=True)
        prod, info = (prod_main, prod_info) if k == V_OVER_S else product_mixture(red, blue, e, v)
        rows = split_at(levels, queries, red, blue, empty_denoiser(e, v), prod, joint)
        result["runs"][f"v_over_s={k:g}"] = {"v": v, "product": info, "levels": rows}
    result["seconds"] = time.time() - t_start
    (OUT / "split.json").write_text(json.dumps(result, indent=1))
    figure(result, OUT / "split.png")
    print(f"wrote {OUT / 'split.json'} and {OUT / 'split.png'} in {result['seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
