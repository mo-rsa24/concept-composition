#!/usr/bin/env python3
"""Paper 1 investigation, MATH items: tractable toys with KNOWN NONZERO sampling gaps, their negative controls, and checks of the
external assessment's equations (artifacts/notes/paper-1-investigation/03-mathematical-investigation.md owns the write-up).

Words. Experts red (R), blue (B), empty (E). u = sigma^2 (variance-exploding noise, as EDM2). For each expert p_{i,u} = p_i * N(0, uI),
score s_i = grad log p_{i,u}, denoiser D_i = x + u s_i. The plain sum D_sum = D_R + D_B - D_E (paper1_interaction.combined()). The clean
product p_P proportional to p_R p_B / p_E; the noised clean product P_u p_P; its denoiser D_P. The sampling gap is D_P - D_sum, the
interaction gap D_J - D_P for a joint distribution J. The expert-only interaction term C_u = <s_R - s_E, s_B - s_E>
= <D_R - D_E, D_B - D_E> / u^2.

Families, each with a closed form or exact enumeration for every term:
  gaussian   experts are Gaussians N(mu_i, S_i). The noised product of noised experts is Gaussian with precision
             sum_i +-(S_i + uI)^-1, the noised clean product is N(mu_P, S_P + uI); D_P, D_sum, C_u, KL and the plain-sum sampler's final
             distribution (probability-flow ODE and reverse SDE, by moment equations) are all closed form.
  lighting   a 3-pixel linear-Gaussian scene (background pixel, red-object pixel, blue-object pixel) with a shared lighting level;
             object brightness may scale with the lighting. A special case of gaussian with an interpretable joint.
  pixels     experts are mixtures over object layouts with one shared component covariance K, and the empty expert is ONE component
             at the background. Then (proved in the write-up, checked here numerically) both the product of noised experts and the
             noised clean product are mixtures over the same pair components m_ij = r_i + b_j - e with covariance K + uI, and differ
             only in the pair log weights: (r_i - e)' (K + uI)^-1 (b_j - e) for the plain sum against (r_i - e)' K^-1 (b_j - e) for
             the product. Covers the shared background (a), overlapping squares in shared channels (d), shadows, and the colour-angle
             coupling sweep (e).
  counting   1-D strip, single-pixel objects, two per colour; exact probability that the exact product miscounts.
  support    1-D grids: non-normalisable products, a vanishing empty density, disjoint supports, empirical (atom) experts.
  checks     the assessment's PDE, its Duhamel total-variation bound, and a KL identity linking the integrated squared denoiser gap
             to C_u, all on 1-D grids and Gaussians.
  fk         a numpy copy of paper1_fk_product.py's weight (delta log w = (t_i^2 - t_(i+1)^2) <D_R - D_E, D_B - D_E> / t_hat^4, EDM2's
             32-step rho-7 schedule, S_churn) run on these toys, against a trapezoid variant, an exact initial weight, a sigma floor,
             and argmax against multinomial picking; and the positive-control test the implementation must pass (FK_BARS).

Outputs: <OUT>/<family>.json and <OUT>/summary.json, OUT = /datasets/mmolefe/poe_repair_min/paper1/paper1-investigation-gap-toys.
CPU only, float64 throughout.

  /home-mscluster/mmolefe/miniforge3/envs/co3/bin/python 2-classifier-guidance/scripts/paper1/paper1_gap_toys.py all
  /home-mscluster/mmolefe/miniforge3/envs/co3/bin/python 2-classifier-guidance/scripts/paper1/paper1_gap_toys.py fk
"""
import argparse
import itertools
import json
import math
import os
import time
from pathlib import Path

import numpy as np

OUT = Path(os.environ.get("P1_GAP_TOYS_OUT", "/datasets/mmolefe/poe_repair_min/paper1/paper1-investigation-gap-toys"))
SIGMA_MAX, SIGMA_MIN, RHO, STEPS = 80.0, 0.002, 7.0, 32
N_QUERY = 2000
SQRT2_1 = math.sqrt(2.0) - 1.0

# The positive-control bar a Feynman-Kac implementation must meet on the d = 16 coupled Gaussian (gaussian G3) and on the counting
# strip at s = 0.5, colour angle 60 degrees, with 20,000 particles in one group, S_churn 40 and the 256-step schedule. Written
# before any run of this file. The unweighted sampler must FAIL the same bar, or the toy is not a valid positive control.
FK_BARS = {"mean_rms_error_max": 0.02, "variance_ratio_range": [0.95, 1.05], "miscount_abs_error_max": 0.02}


def edm_sigmas(steps=STEPS):
    """EDM2's rho-7 noise levels from 80 to 0.002, then 0 (paper1_sample.sigmas)."""
    i = np.arange(steps, dtype=np.float64)
    t = (SIGMA_MAX ** (1 / RHO) + i / (steps - 1) * (SIGMA_MIN ** (1 / RHO) - SIGMA_MAX ** (1 / RHO))) ** RHO
    return np.append(t, 0.0)


def r4(v):
    return float(f"{float(v):.4g}")


def save(name, obj):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(obj, indent=1) + "\n")
    print(f"wrote {OUT / (name + '.json')}", flush=True)


# =====================================================================================================================================
# Gaussian experts


def gkl(m0, V0, m1, V1):
    """KL(N(m0, V0) || N(m1, V1))."""
    d = len(m0)
    V1i = np.linalg.inv(V1)
    dm = m1 - m0
    return 0.5 * (np.trace(V1i @ V0) + dm @ V1i @ dm - d + np.linalg.slogdet(V1)[1] - np.linalg.slogdet(V0)[1])


class GaussToy:
    """mu, S: dicts over 'red', 'blue', 'empty' (and optionally 'joint')."""

    def __init__(self, mu, S):
        self.mu = {k: np.asarray(v, dtype=np.float64) for k, v in mu.items()}
        self.S = {k: np.asarray(v, dtype=np.float64) for k, v in S.items()}
        self.d = len(self.mu["red"])
        self.I = np.eye(self.d)

    def prec(self, k, u):
        return np.linalg.inv(self.S[k] + u * self.I)

    def lam_eta(self, u):
        """Precision and linear term of h_u = p_R,u p_B,u / p_E,u: log h_u = -x'Lam x / 2 + eta'x + const."""
        P = {k: self.prec(k, u) for k in ("red", "blue", "empty")}
        lam = P["red"] + P["blue"] - P["empty"]
        eta = P["red"] @ self.mu["red"] + P["blue"] @ self.mu["blue"] - P["empty"] @ self.mu["empty"]
        return lam, eta

    def min_eig(self, u):
        return float(np.linalg.eigvalsh(self.lam_eta(u)[0]).min())

    def product(self):
        lam, eta = self.lam_eta(0.0)
        if np.linalg.eigvalsh(lam).min() <= 0:
            return None
        SP = np.linalg.inv(lam)
        return SP @ eta, SP

    def q_u(self, u):
        lam, eta = self.lam_eta(u)
        V = np.linalg.inv(lam)
        return V @ eta, V

    def affine_ab(self, u):
        """a = s_R - s_E = Aa x + ca, b = s_B - s_E = Ab x + cb (scores of the noised experts)."""
        P = {k: self.prec(k, u) for k in ("red", "blue", "empty")}
        Aa, ca = P["empty"] - P["red"], P["red"] @ self.mu["red"] - P["empty"] @ self.mu["empty"]
        Ab, cb = P["empty"] - P["blue"], P["blue"] @ self.mu["blue"] - P["empty"] @ self.mu["empty"]
        return Aa, ca, Ab, cb

    def C_moments(self, u, m, V):
        """Mean and variance of C_u = a'b under N(m, V)."""
        Aa, ca, Ab, cb = self.affine_ab(u)
        Q = 0.5 * (Aa.T @ Ab + Ab.T @ Aa)
        l = Aa.T @ cb + Ab.T @ ca
        k = ca @ cb
        mean = np.trace(Q @ V) + m @ Q @ m + l @ m + k
        g = 2 * Q @ m + l
        var = 2 * np.trace(Q @ V @ Q @ V) + g @ V @ g
        return float(mean), float(var)

    def gap(self, u, which="sampling"):
        """Root mean square per coordinate of D_P - D_sum (sampling) or D_J - D_P (interaction), under x ~ P_u p_P
        (sampling) or x ~ P_u p_J (interaction); and the same divided by sigma."""
        prod = self.product()
        muP, SP = prod
        AP = self.I - u * np.linalg.inv(SP + u * self.I)
        cP = u * np.linalg.inv(SP + u * self.I) @ muP
        if which == "sampling":
            lam, eta = self.lam_eta(u)
            A2, c2 = self.I - u * lam, u * eta
            m, V = muP, SP + u * self.I
            dA, dc = AP - A2, cP - c2
        else:
            muJ, SJ = self.mu["joint"], self.S["joint"]
            AJ = self.I - u * np.linalg.inv(SJ + u * self.I)
            cJ = u * np.linalg.inv(SJ + u * self.I) @ muJ
            m, V = muJ, SJ + u * self.I
            dA, dc = AJ - AP, cJ - cP
        e2 = np.trace(dA @ V @ dA.T) + np.sum((dA @ m + dc) ** 2)
        return float(np.sqrt(max(e2, 0.0) / self.d))

    def sampler_final(self, start="exact", kind="ode", n=6000, u_max=SIGMA_MAX ** 2):
        """Final mean and covariance of the plain-sum sampler (drift from h_u's score), integrated exactly by moment equations from
        u_max to 0 on a geometric grid with RK4. ODE: dm/du = (Lam m - eta)/2, dK/du = (Lam K + K Lam)/2. Reverse SDE:
        dm/du = Lam m - eta, dK/du = Lam K + K Lam - I. start 'exact': N(mu_P, S_P + u_max I); 'edm': N(0, u_max I)."""
        muP, SP = self.product()
        m, K = (muP.copy(), SP + u_max * self.I) if start == "exact" else (np.zeros(self.d), u_max * self.I)
        us = np.concatenate([np.geomspace(u_max, 1e-10, n), [0.0]])

        def f(u, m, K):
            lam, eta = self.lam_eta(u)
            if kind == "ode":
                return 0.5 * (lam @ m - eta), 0.5 * (lam @ K + K @ lam)
            return lam @ m - eta, lam @ K + K @ lam - self.I

        for u0, u1 in zip(us[:-1], us[1:]):
            h = u1 - u0
            k1 = f(u0, m, K)
            k2 = f(u0 + h / 2, m + h / 2 * k1[0], K + h / 2 * k1[1])
            k3 = f(u0 + h / 2, m + h / 2 * k2[0], K + h / 2 * k2[1])
            k4 = f(u1, m + h * k3[0], K + h * k3[1])
            m = m + h / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
            K = K + h / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
        K = 0.5 * (K + K.T)
        return m, K

    def report(self, name, note, sigmas, with_joint=False, sampler=True):
        prod = self.product()
        out = {"name": name, "note": note, "d": self.d}
        out["min_eig_product_precision_at_u"] = {str(r4(u)): r4(self.min_eig(u)) for u in (0.0, 0.01, 0.1, 1.0)}
        if prod is None:
            out["product"] = "not normalisable: Lam_0 = S_R^-1 + S_B^-1 - S_E^-1 is not positive definite"
            return out
        muP, SP = prod
        out["product"] = {"mean": [r4(v) for v in muP], "cov_diag": [r4(v) for v in np.diag(SP)]}
        rows = []
        for s in sigmas:
            u = s * s
            mp, Vp = muP, SP + u * self.I
            Cp = self.C_moments(u, mp, Vp)
            row = {"sigma": r4(s), "gap_rms": r4(self.gap(u)), "gap_rms_over_sigma": r4(self.gap(u) / s),
                   "C_mean_under_p": r4(Cp[0]), "product_of_noised_normalisable": self.min_eig(u) > 0}
            if row["product_of_noised_normalisable"]:
                mq, Vq = self.q_u(u)
                Cq = self.C_moments(u, mq, Vq)
                row.update({"kl_noised_product_vs_product_of_noised": r4(gkl(mp, Vp, mq, Vq)),
                            "C_mean_under_q": r4(Cq[0]), "C_var_under_q": r4(Cq[1])})
            if with_joint:
                row["interaction_rms"] = r4(self.gap(u, "interaction"))
            rows.append(row)
        out["per_sigma"] = rows
        out["gap_rms_max"] = max(r["gap_rms"] for r in rows)
        bad = [r["sigma"] for r in rows if not r["product_of_noised_normalisable"]]
        fine = np.geomspace(1e-4, 100.0, 400)
        badfine = [float(v) for v in fine if self.min_eig(v * v) <= 0]
        out["sigmas_where_product_of_noised_is_not_normalisable"] = bad
        out["sigma_range_not_normalisable_fine_grid"] = [r4(min(badfine)), r4(max(badfine))] if badfine else None
        if sampler:
            res = {}
            for start in ("exact", "edm"):
                for kind in ("ode", "sde"):
                    m, K = self.sampler_final(start, kind)
                    res[f"{kind}/{start}-start"] = {
                        "mean_rms_error": r4(np.sqrt(np.mean((m - muP) ** 2))),
                        "variance_ratio_per_dim": [r4(v) for v in np.diag(K) / np.diag(SP)],
                        "kl_final_vs_product": r4(gkl(m, K, muP, SP))}
            out["plain_sum_sampler_final"] = res
        if with_joint:
            out["kl_joint_vs_product"] = r4(gkl(self.mu["joint"], self.S["joint"], muP, SP))
        return out


def rot2(theta_deg):
    th = math.radians(theta_deg)
    return np.array([math.cos(th), math.sin(th)])


def narrow(d, dirs, var):
    """Identity covariance narrowed to variance `var` along each unit vector in dirs (orthonormalised)."""
    S = np.eye(d)
    if len(dirs):
        Qd, _ = np.linalg.qr(np.array(dirs, dtype=np.float64).T)
        S = S - (1 - var) * Qd @ Qd.T
    return S


def gaussian_toys():
    sig = edm_sigmas()[:STEPS]
    toys = {}
    # G0a: identical covariances, shifted means in OVERLAPPING directions. a = s_R - s_E is a constant vector, C_u = a'b is a nonzero
    # constant: the PDF's "constant inner product" clause. Negative control: gap exactly zero although a'b != 0.
    toys["G0a-shared-cov"] = (GaussToy({"red": [1.0, 0.5], "blue": [0.5, 1.0], "empty": [0.0, 0.0]},
                                       {"red": np.eye(2), "blue": np.eye(2), "empty": np.eye(2)}),
                              "negative control: equal covariances, overlapping mean shifts; C constant and nonzero")
    # G0b: red changes only coordinate 1, blue only coordinate 2 (disjoint coordinates). Negative control: a'b = 0.
    toys["G0b-disjoint"] = (GaussToy({"red": [1.0, 0.0], "blue": [0.0, 1.0], "empty": [0.0, 0.0]},
                                     {"red": np.diag([0.25, 1.0]), "blue": np.diag([1.0, 0.36]), "empty": np.eye(2)}),
                            "negative control: red and blue change disjoint coordinates; C = 0")
    # G1: the P1-bj toy (paper1_fk_product.TOY): isotropic experts sharing both coordinates. Positive control.
    toys["G1-p1bj-toy"] = (GaussToy({"red": [1.0, 0.0], "blue": [0.0, 1.0], "empty": [0.0, 0.0]},
                                    {"red": 0.25 * np.eye(2), "blue": 0.49 * np.eye(2), "empty": 2.25 * np.eye(2)}),
                           "positive control: paper1_fk_product.py's toy, isotropic experts on shared coordinates")
    # G2: coupling sweep. Each expert narrows the empty's unit covariance to variance 0.25 along its own direction (red e1, blue at
    # angle theta from e1) and shifts its mean by 1 along it. theta 90: disjoint (zero gap); theta 0: aligned.
    for th in (90, 75, 60, 45, 30, 15, 0):
        vR, vB = rot2(0), rot2(th)
        toys[f"G2-angle-{th:02d}"] = (GaussToy({"red": vR, "blue": vB, "empty": [0.0, 0.0]},
                                               {"red": narrow(2, [vR], 0.25), "blue": narrow(2, [vB], 0.25), "empty": np.eye(2)}),
                                      f"coupling sweep: expert directions {th} degrees apart")
    # G3: d = 16, red narrows coordinates 0-3, blue narrows 2-5 (two shared), means shifted on their own blocks. The FK test toy.
    toys["G3-d16-coupled"] = (g3(), "positive control in 16 dimensions: red and blue each narrow 4 coordinates, 2 of them shared; "
                                    "the Feynman-Kac test toy (FK_BARS)")
    out = {"what": "Gaussian experts: exact sampling gap per noise level, the expert-only C_u, and the plain-sum sampler's final "
                   "distribution by exact moment equations",
           "gap_rms": "root mean square per coordinate of D_P - D_sum under x ~ P_u p_P (the noised clean product), pixel units",
           "toys": {}}
    for name, (toy, note) in toys.items():
        out["toys"][name] = toy.report(name, note, sig)
        print(name, out["toys"][name].get("gap_rms_max"), flush=True)
    # Non-normalisable: 1-D, red and blue unit variance, empty variance 0.4 (narrower than both).
    nn = GaussToy({"red": [0.0], "blue": [0.0], "empty": [0.0]}, {"red": [[1.0]], "blue": [[1.0]], "empty": [[0.4]]})
    us = np.array([0.0, 0.05, 0.1, 0.15, 0.19, 0.2, 0.21, 0.3, 1.0])
    out["toys"]["G-nonnormalisable"] = {
        "note": "1-D, red and blue variance 1, empty variance 0.4: the product precision 2/(1+u) - 1/(0.4+u) is negative for u < 0.2",
        "precision_at_u": {str(r4(u)): r4(nn.min_eig(u)) for u in us},
        "normalisable_for": "u > 0.2 only (sigma > 0.447); the Feynman-Kac target path leaves the space of distributions before u = 0"}
    save("gaussian", out)
    return out


def g3():
    d = 16
    I = np.eye(d)
    S_R = narrow(d, [I[0], I[1], I[2], I[3]], 0.2)
    S_B = narrow(d, [I[2], I[3], I[4], I[5]], 0.3)
    mu_R = np.zeros(d)
    mu_R[:4] = [1.0, -0.5, 0.8, 0.3]
    mu_B = np.zeros(d)
    mu_B[2:6] = [-0.6, 0.9, 0.5, -0.7]
    return GaussToy({"red": mu_R, "blue": mu_B, "empty": np.zeros(d)}, {"red": S_R, "blue": S_B, "empty": I})


def lighting_toys():
    """Coordinates (g, r, b): background pixel, red-object pixel, blue-object pixel. Lighting l ~ N(0, 0.25). In the red expert
    r = alpha l + m_R and b = l (the blue pixel shows background); blue expert r = l, b = beta l + m_B; empty r = b = l; joint
    r = alpha l + m_R, b = beta l + m_B. Object pixels carry noise variance tau = 0.01; the background pixel tau_g."""
    sig = edm_sigmas()[:STEPS]
    out = {"what": "lighting model: background and object features correlated through a shared lighting level", "toys": {}}

    def build(alpha, beta, tau_g, tau=0.01, sl2=0.25, mR=0.8, mB=-0.6):
        def lg(A, m):
            A = np.array(A, dtype=np.float64)
            return np.array(m, dtype=np.float64), sl2 * np.outer(A, A) + np.diag([tau_g, tau, tau])
        R, B, E, J = lg([1, alpha, 1], [0, mR, 0]), lg([1, 1, beta], [0, 0, mB]), lg([1, 1, 1], [0, 0, 0]), \
            lg([1, alpha, beta], [0, mR, mB])
        return GaussToy({"red": R[0], "blue": B[0], "empty": E[0], "joint": J[0]},
                        {"red": R[1], "blue": B[1], "empty": E[1], "joint": J[1]})

    cases = {"L0-offset-only": (1.0, 1.0, 1e-6, "negative control: objects are background plus a constant (alpha = beta = 1)"),
             "L1-scaled-exact-bg": (1.8, 0.4, 1e-6, "object brightness scales with lighting; background pixel nearly noise-free "
                                                    "(variance 1e-6): clean product equals the joint, sampling gap nonzero"),
             "L2-scaled-bg-noise-1e-4": (1.8, 0.4, 1e-4, "as L1 with background pixel noise 1e-4: both gaps nonzero"),
             "L3-scaled-bg-noise-0.01": (1.8, 0.4, 0.01, "as L1 with background pixel noise 0.01: the clean product does not exist")}
    for name, (a, b, tg, note) in cases.items():
        toy = build(a, b, tg)
        out["toys"][name] = toy.report(name, note, sig, with_joint=True)
        print(name, out["toys"][name].get("gap_rms_max"), out["toys"][name].get("kl_joint_vs_product"),
              out["toys"][name].get("sigma_range_not_normalisable_fine_grid"), flush=True)
    save("lighting", out)
    return out


# =====================================================================================================================================
# Pixel mixtures: one shared component covariance K, a single empty component at the background e


class PairToy:
    def __init__(self, R, B, e, K, J=None, wJ=None):
        R, B, e, K = (np.asarray(v, dtype=np.float64) for v in (R, B, e, K))
        self.lam, self.Q = np.linalg.eigh(K)
        rot = lambda X: X @ self.Q                      # noqa: E731  coordinates in K's eigenbasis; isotropic noise stays isotropic
        self.R, self.B, self.e = rot(R), rot(B), rot(e[None])[0]
        self.d = R.shape[1]
        self.nR, self.nB = len(R), len(B)
        self.dR, self.dB = self.R - self.e, self.B - self.e
        self.pair_means = (self.R[:, None, :] + self.B[None, :, :] - self.e).reshape(-1, self.d)
        self.J = rot(np.asarray(J, dtype=np.float64)) if J is not None else None
        self.wJ = None if J is None else (np.full(len(J), -math.log(len(J))) if wJ is None else np.log(np.asarray(wJ) / np.sum(wJ)))

    def pair_logw(self, u):
        return (-math.log(self.nR) - math.log(self.nB) + (self.dR / (self.lam + u)) @ self.dB.T).ravel()

    def pair_index(self, k):
        return divmod(int(k), self.nB)

    @staticmethod
    def mix(z, means, logw, lam, u, chunk=200000):
        var = lam + u
        zs, ms = z / np.sqrt(var), means / np.sqrt(var)
        d2 = (zs ** 2).sum(1)[:, None] - 2 * zs @ ms.T + (ms ** 2).sum(1)[None, :]
        lg = logw[None, :] - 0.5 * d2
        lg -= lg.max(1, keepdims=True)
        post = np.exp(lg)
        post /= post.sum(1, keepdims=True)
        mbar = post @ means
        return mbar + (lam / var) * (z - mbar), post

    def experts(self, z, u):
        dR = self.mix(z, self.R, np.full(self.nR, -math.log(self.nR)), self.lam, u)[0]
        dB = self.mix(z, self.B, np.full(self.nB, -math.log(self.nB)), self.lam, u)[0]
        dE = self.e + (self.lam / (self.lam + u)) * (z - self.e)
        return dR, dB, dE

    def D_sum(self, z, u):
        dR, dB, dE = self.experts(z, u)
        return dR + dB - dE

    def D_P(self, z, u):
        return self.mix(z, self.pair_means, self.pair_logw(0.0), self.lam, u)[0]

    def D_J(self, z, u):
        return self.mix(z, self.J, self.wJ, self.lam, u)[0]

    def sample(self, means, logw, u, n, rng):
        p = np.exp(logw - logw.max())
        p /= p.sum()
        k = rng.choice(len(means), size=n, p=p)
        return means[k] + np.sqrt(self.lam + u) * rng.standard_normal((n, self.d)), k

    def product_probs(self, u=0.0):
        lw = self.pair_logw(u)
        p = np.exp(lw - lw.max())
        return p / p.sum()

    def gap_table(self, sigmas, rng, with_joint=True):
        rows = []
        for s in sigmas:
            u = s * s
            z, _ = self.sample(self.pair_means, self.pair_logw(0.0), u, N_QUERY, rng)
            g = self.D_P(z, u) - self.D_sum(z, u)
            row = {"sigma": r4(s), "gap_rms": r4(np.sqrt(np.mean(g ** 2))), "gap_rms_over_sigma": r4(np.sqrt(np.mean(g ** 2)) / s)}
            dR, dB, dE = self.experts(z, u)
            C = np.sum((dR - dE) * (dB - dE), 1) / u ** 2
            zq, _ = self.sample(self.pair_means, self.pair_logw(u), u, N_QUERY, rng)
            dR, dB, dE = self.experts(zq, u)
            Cq = np.sum((dR - dE) * (dB - dE), 1) / u ** 2
            row.update({"C_mean_under_p": r4(C.mean()), "C_mean_under_q": r4(Cq.mean()), "C_sd_under_q": r4(Cq.std())})
            if with_joint and self.J is not None:
                zj, _ = self.sample(self.J, self.wJ, u, N_QUERY, rng)
                dP, dS, dJ = self.D_P(zj, u), self.D_sum(zj, u), self.D_J(zj, u)
                corr, gap, inter = dJ - dS, dP - dS, dJ - dP
                cc = np.sum(corr ** 2)
                row.update({"under_joint_gap_rms": r4(np.sqrt(np.mean(gap ** 2))),
                            "under_joint_interaction_rms": r4(np.sqrt(np.mean(inter ** 2))),
                            "under_joint_gap_share": r4(np.sum(gap * corr) / cc) if cc > 0 else None})
            rows.append(row)
        return rows

    def identity_check(self, rng, us=(0.01, 1.0, 100.0)):
        """D_R + D_B - D_E equals the pair-mixture denoiser with pair log weights at temperature K + uI (the write-up's MATH-05)."""
        err = 0.0
        for u in us:
            z, _ = self.sample(self.pair_means, self.pair_logw(0.0), u, 200, rng)
            a = self.D_sum(z, u)
            b = self.mix(z, self.pair_means, self.pair_logw(u), self.lam, u)[0]
            err = max(err, float(np.abs(a - b).max()))
        return err


def heun_plain(toy, n, rng, steps=STEPS, churn=0.0):
    """EDM2's Heun sampler on D_sum from N(0, 80^2 I); churn as paper1_fk_product. Returns final states."""
    t = edm_sigmas(steps)
    z = rng.standard_normal((n, toy.d)) * t[0]
    gamma = min(churn / steps, SQRT2_1) if churn > 0 else 0.0
    for i in range(steps):
        tc, tn = t[i], t[i + 1]
        th = tc * (1 + gamma)
        zh = z + math.sqrt(th ** 2 - tc ** 2) * rng.standard_normal(z.shape) if gamma > 0 else z
        dcur = (zh - toy.D_sum(zh, th * th)) / th
        zn = zh + (tn - th) * dcur
        if i < steps - 1:
            zn = zh + (tn - th) * 0.5 * (dcur + (zn - toy.D_sum(zn, tn * tn)) / tn)
        z = zn
    return z


def nearest_pair(toy, z, chunk=4000):
    """Index of the pair component nearest to each final state (in K's metric)."""
    ms = toy.pair_means / np.sqrt(toy.lam)
    m2 = (ms ** 2).sum(1)[None, :]
    out = []
    for a in range(0, len(z), chunk):
        zs = z[a:a + chunk] / np.sqrt(toy.lam)
        out.append(((zs ** 2).sum(1)[:, None] - 2 * zs @ ms.T + m2).argmin(1))
    return np.concatenate(out)


def squares(theta=90.0, s=0.05, H=8, size=2, amp=1.0, halves=False, shadow=0.0):
    """H x H image, 2 channels, background 0 (so an image IS its deviation from the empty picture). Red square colour amp (1, 0), blue
    amp (cos theta, sin theta). shadow > 0: each square darkens the column to its right by shadow * amp in both channels. halves:
    red only in the left half, blue only in the right half. Joint: every pair whose squares do not overlap, drawn with objects over
    shadows. Returns a PairToy and per-pair overlap pixel counts."""
    cR = amp * np.array([1.0, 0.0])
    cB = amp * np.array([math.cos(math.radians(theta)), math.sin(math.radians(theta))])
    pos = [(y, x) for y in range(H - size + 1) for x in range(H - size + 1)]
    posR = [p for p in pos if not halves or p[1] + size <= H // 2]
    posB = [p for p in pos if not halves or p[1] >= H // 2]

    def masks(p):
        m = np.zeros((H, H))
        m[p[0]:p[0] + size, p[1]:p[1] + size] = 1
        sh = np.zeros((H, H))
        if shadow > 0 and p[1] + size < H:
            sh[p[0]:p[0] + size, p[1] + size] = 1
        return m, sh

    def img(p, c):
        m, sh = masks(p)
        x = m[..., None] * c[None, None, :] - shadow * amp * sh[..., None] * (1 - m[..., None]) * np.ones(2)
        return x.reshape(-1)

    R = np.array([img(p, cR) for p in posR])
    B = np.array([img(p, cB) for p in posB])
    ov = np.array([[float((masks(p)[0] * masks(q)[0]).sum()) for q in posB] for p in posR]).ravel()
    J = []
    for p in posR:
        for q in posB:
            mp, sp = masks(p)
            mq, sq = masks(q)
            if (mp * mq).sum() > 0:
                continue
            obj = mp[..., None] * cR + mq[..., None] * cB
            shade = np.clip(sp + sq, 0, 1) * (1 - np.clip(mp + mq, 0, 1))
            J.append((obj - shadow * amp * shade[..., None] * np.ones(2)).reshape(-1))
    d = H * H * 2
    return PairToy(R, B, np.zeros(d), (s * s) * np.eye(d), J=np.array(J)), ov


def pixel_toys(rng):
    sig = edm_sigmas()[:STEPS]
    out = {"what": "pixel-mixture toys with one empty component: exact D_P, D_sum, D_J per noise level (Monte Carlo only over the "
                   f"{N_QUERY} query points per level); final plain-sum Heun samples (32 steps, 4,000 particles) read by nearest pair",
           "gap_rms": "root mean square per pixel value of D_P - D_sum, queries from the noised clean product",
           "under_joint": "the same with queries from the noised joint, as P1-bg reports (gap share: projection of the gap on the "
                          "correction D_J - D_sum)",
           "toys": {}}
    cases = {
        "P0a-disjoint-channels": dict(theta=90, s=0.05),
        "P0b-shared-channel-never-overlap": dict(theta=0, s=0.05, halves=True),
        "P1-shared-60deg-s0.05": dict(theta=60, s=0.05),
        "P1-shared-60deg-s0.5": dict(theta=60, s=0.5),
        "P2-orthogonal-with-shadows-s0.05": dict(theta=90, s=0.05, shadow=0.5),
        "P2-orthogonal-with-shadows-s0.5": dict(theta=90, s=0.5, shadow=0.5),
    }
    for th in (75, 45, 30, 0):
        cases[f"E-angle-{th:02d}-s0.5"] = dict(theta=th, s=0.5)
    cases["E-angle-90-s0.5"] = dict(theta=90, s=0.5)
    for name, kw in cases.items():
        t0 = time.time()
        toy, ov = squares(**kw)
        rec = {"params": kw, "pairs": int(len(ov)), "joint_scenes": int(len(toy.J)),
               "identity_max_abs_error": r4(toy.identity_check(rng))}
        pp = toy.product_probs(0.0)
        rec["exact_product_overlap_probability"] = r4(pp @ (ov > 0))
        rec["independent_layouts_overlap_probability"] = r4(np.mean(ov > 0))
        rec["per_sigma"] = toy.gap_table(sig, rng)
        rec["gap_rms_max"] = max(r["gap_rms"] for r in rec["per_sigma"])
        zf = heun_plain(toy, 4000, rng)
        k = nearest_pair(toy, zf)
        emp = np.bincount(k, minlength=len(ov)) / len(k)
        rec["plain_sum_heun32_overlap_probability"] = r4(emp @ (ov > 0))
        rec["plain_sum_heun32_pair_tv_to_product"] = r4(0.5 * np.abs(emp - pp).sum())
        rec["seconds"] = round(time.time() - t0, 1)
        out["toys"][name] = rec
        print(name, rec["gap_rms_max"], rec["exact_product_overlap_probability"], rec["plain_sum_heun32_overlap_probability"],
              rec["seconds"], flush=True)
    out["toys"]["A-background"] = background_toys(rng, sig)
    save("pixels", out)
    return out


def background_toys(rng, sig):
    """(a) shared independent background. 1-D strip of 16 pixels, one channel; red objects (2 pixels, value 1) start in 0..6, blue
    in 8..14, so they never overlap. Every expert adds the SAME background b ~ N(0, K_bg), independent of the objects, plus pixel
    noise 0.05^2. White background: K_bg = 0.09 I. Correlated: K_bg = 0.09 exp(-|p - q| / 3) (Ornstein-Uhlenbeck, whose inverse is
    tridiagonal: it couples only neighbouring pixels in the clean product)."""
    L = 16
    p = np.arange(L)
    res = {}
    for kind in ("white", "correlated"):
        Kbg = 0.09 * (np.eye(L) if kind == "white" else np.exp(-np.abs(p[:, None] - p[None, :]) / 3.0))
        K = Kbg + 0.0025 * np.eye(L)
        R = np.array([np.isin(p, [i, i + 1]).astype(float) for i in range(0, 7)])
        B = np.array([np.isin(p, [i, i + 1]).astype(float) for i in range(8, 15)])
        toy = PairToy(R, B, np.zeros(L), K)
        lw0 = toy.pair_logw(0.0).reshape(7, 7)
        rec = {"identity_max_abs_error": r4(toy.identity_check(rng)),
               "clean_pair_log_weight_spread": r4(lw0.max() - lw0.min()),
               "clean_pair_log_weight_red_end_6_vs_blue_start_8": r4(lw0[6, 0] - lw0[0, 6]),
               "per_sigma": toy.gap_table(sig, rng, with_joint=False)}
        rec["gap_rms_max"] = max(r["gap_rms"] for r in rec["per_sigma"])
        res[kind] = rec
        print("background", kind, rec["gap_rms_max"], rec["clean_pair_log_weight_spread"], flush=True)
    return res


# =====================================================================================================================================
# Counting


def counting_strip(theta, s, L=10, n=2, amp=1.0):
    cR = amp * np.array([1.0, 0.0])
    cB = amp * np.array([math.cos(math.radians(theta)), math.sin(math.radians(theta))])
    lay = list(itertools.combinations(range(L), n))

    def img(pos, c):
        x = np.zeros((L, 2))
        x[list(pos)] = c
        return x.reshape(-1)

    R = np.array([img(q, cR) for q in lay])
    B = np.array([img(q, cB) for q in lay])
    ov = np.array([[len(set(a) & set(b)) for b in lay] for a in lay], dtype=float).ravel()
    J = [img(a, cR) + img(b, cB) for a in lay for b in lay if not set(a) & set(b)]
    return PairToy(R, B, np.zeros(2 * L), s * s * np.eye(2 * L), J=np.array(J)), ov, cR, cB


def read_counts(z, cR, cB, L=10, radius=0.5):
    """Each pixel is red, blue or background when within `radius` of that colour, else unrecognised (a hybrid). Counts are numbers
    of red and blue pixels (objects are single pixels)."""
    x = z.reshape(len(z), L, 2)
    dist = lambda c: np.linalg.norm(x - c, axis=2)          # noqa: E731
    red, blue, bg = dist(cR) < radius, dist(cB) < radius, dist(np.zeros(2)) < radius
    return red.sum(1), blue.sum(1), (~(red | blue | bg)).sum(1)


def counting(rng):
    out = {"what": "counting counterexample: 1-D strip of 10 pixels, 2 colour channels, background 0, two single-pixel red objects "
                   "(colour (1, 0)) and two blue (colour (cos theta, sin theta)); experts are mixtures over the 45 layouts with pixel "
                   "standard deviation s; the joint is every pair of layouts that share no pixel",
           "count_rule": "a pixel is red or blue within distance 0.5 of that colour, else background within 0.5 of 0, else unrecognised; "
                         "a picture counts correctly when it has exactly 2 red, 2 blue and no unrecognised pixel",
           "cases": {}}
    for th in (60, 90, 120):
        for s in (0.5, 0.1, 0.03):
            toy, ov, cR, cB = counting_strip(th, s)
            pp = toy.product_probs(0.0)
            rec = {"theta": th, "s": s, "exact_product_miscount_probability": r4(pp @ (ov > 0)),
                   "exact_product_probability_all_four_objects_merged_into_two_hybrids": r4(pp @ (ov == 2)),
                   "independent_layouts_overlap_probability": r4(np.mean(ov > 0))}
            # experts count perfectly: read the red expert's own samples (component plus s-noise)
            zR = toy.R[rng.integers(0, toy.nR, 4000)] + s * rng.standard_normal((4000, toy.d))
            zR = zR @ toy.Q.T
            r_, b_, h_ = read_counts(zR, cR, cB)
            rec["red_expert_samples_counted_correctly"] = r4(np.mean((r_ == 2) & (b_ == 0) & (h_ == 0)))
            # the exact product's samples read through the counter (component means plus s-noise)
            zP, k = toy.sample(toy.pair_means, toy.pair_logw(0.0), 0.0, 20000, rng)
            r_, b_, h_ = read_counts(zP @ toy.Q.T, cR, cB)
            rec["exact_product_samples_read_correct"] = r4(np.mean((r_ == 2) & (b_ == 2) & (h_ == 0)))
            zf = heun_plain(toy, 4000, rng)
            r_, b_, h_ = read_counts(zf @ toy.Q.T, cR, cB)
            rec["plain_sum_heun32_read_correct"] = r4(np.mean((r_ == 2) & (b_ == 2) & (h_ == 0)))
            out["cases"][f"theta{th}-s{s}"] = rec
            print("counting", th, s, rec, flush=True)
    save("counting", out)
    return out


# =====================================================================================================================================
# Support and normalisability on 1-D grids, and the assessment's PDE, TV bound and a KL identity


def npdf(x, m, v):
    return np.exp(-(x - m) ** 2 / (2 * v)) / np.sqrt(2 * np.pi * v)


def mixpdf(x, atoms, v, w=None):
    atoms = np.asarray(atoms, dtype=np.float64)
    w = np.full(len(atoms), 1 / len(atoms)) if w is None else np.asarray(w)
    return sum(wi * npdf(x, a, v) for wi, a in zip(w, atoms))


def heat(grid, f, u):
    """Gaussian convolution of a grid density f by N(0, u), by quadrature on the grid."""
    h = grid[1] - grid[0]
    Kmat = npdf(grid[:, None], grid[None, :], u)
    return Kmat @ f * h


def support_toys():
    out = {}
    # S1: bounded supports, empty density vanishing at an edge: p_R = p_B = U[0,1], p_E(x) = 2x on [0,1].
    g = np.linspace(-1.5, 2.5, 4001)
    h = g[1] - g[0]
    pR = ((g >= 0) & (g <= 1)).astype(float)
    pE = np.where((g >= 0) & (g <= 1), 2 * g, 0.0)
    rows = []
    for u in (1e-1, 1e-2, 1e-3, 3e-4):
        a, e = heat(g, pR, u), heat(g, pE, u)
        hu = a * a / np.maximum(e, 1e-300)
        Z = hu.sum() * h
        q = hu / Z
        rows.append({"u": u, "Z_u": r4(Z), "mass_within_0.05_of_0": r4(q[(g > -0.05) & (g < 0.05)].sum() * h)})
    out["S1-vanishing-empty"] = {"note": "red = blue = uniform on [0,1], empty density 2x on [0,1]: the clean product 1/(2x) is not "
                                         "integrable; the noised products are, and their normaliser grows without bound as u -> 0",
                                 "rows": rows}
    # S2: disjoint supports: red U[0,1], blue U[2,3], empty U[-1,4]. Clean product is zero everywhere.
    g2 = np.linspace(-1.5, 4.5, 6001)
    h2 = g2[1] - g2[0]
    pR2 = ((g2 >= 0) & (g2 <= 1)).astype(float)
    pB2 = ((g2 >= 2) & (g2 <= 3)).astype(float)
    pE2 = ((g2 >= -1) & (g2 <= 4)).astype(float) / 5
    rows = []
    for u in (1.0, 0.1, 0.01, 0.001):
        a, b, e = heat(g2, pR2, u), heat(g2, pB2, u), heat(g2, pE2, u)
        q = a * b / np.maximum(e, 1e-300)
        q /= q.sum() * h2
        m = (g2 * q).sum() * h2
        sd = np.sqrt(((g2 - m) ** 2 * q).sum() * h2)
        rows.append({"u": u, "mean": r4(m), "sd": r4(sd)})
    out["S2-disjoint-supports"] = {"note": "red U[0,1], blue U[2,3], empty U[-1,4]: the clean product is zero everywhere (undefined); "
                                           "the normalised product of noised experts collapses onto x = 1.5, a point neither expert "
                                           "produces (the minimiser of the summed squared distances to the two supports)",
                                   "rows": rows}
    # S3: atom (empirical) experts with a two-atom empty. Prediction: as u -> 0 the mass goes to points x = r_i + b_j - e_k with k the
    # empty atom nearest x, maximising F(x) = max_ij [c_ijk - (x - m_ijk)^2 / 2], c_ijk = (r_i - e_k)(b_j - e_k).
    rA, bA, eA = [0.0, 1.0], [0.5, 3.0], [0.0, 2.0]
    g3 = np.linspace(-4, 8, 24001)
    h3 = g3[1] - g3[0]
    kstar = np.argmin(np.abs(g3[:, None] - np.array(eA)[None, :]), 1)
    F = np.full_like(g3, -np.inf)
    for r in rA:
        for b in bA:
            for k, e in enumerate(eA):
                Fk = (r - e) * (b - e) - (g3 - (r + b - e)) ** 2 / 2
                F = np.where(kstar == k, np.maximum(F, Fk), F)
    def logmix(x, atoms, v):
        L = np.stack([-(x - a) ** 2 / (2 * v) for a in atoms])
        mx = L.max(0)
        return mx + np.log(np.exp(L - mx).mean(0))
    xpred = float(g3[np.argmax(F)])
    rows = []
    for u in (0.3, 0.1, 0.03, 0.01, 0.003):
        lq = logmix(g3, rA, u) + logmix(g3, bA, u) - logmix(g3, eA, u)
        q = np.exp(lq - lq.max())
        q /= q.sum() * h3
        rows.append({"u": u, "mode": r4(g3[np.argmax(q)]), "mass_within_0.2_of_predicted": r4(q[np.abs(g3 - xpred) < 0.2].sum() * h3)})
    out["S3-atom-experts"] = {"note": "red atoms {0, 1}, blue {0.5, 3}, empty {0, 2}, each noised by u: the normalised product of "
                                      "noised experts concentrates on one point as u -> 0",
                              "predicted_limit_point": r4(xpred), "rows": rows}
    # S4: single atoms: q_u = N(r + b - e, u) exactly.
    out["S4-single-atoms"] = {"note": "p_R = delta_r, p_B = delta_b, p_E = delta_e: N(r,u) N(b,u) / N(e,u) = N(r + b - e, u) "
                                      "exp((r - e)(b - e) / u); normalised, q_u = N(r + b - e, u) -> delta at r + b - e, pixel "
                                      "arithmetic (red picture + blue picture - empty picture)"}
    save("support", out)
    return out


def checks():
    """MATH-02/03/07 numerical checks on 1-D grids with mixture experts of unequal component variances and a two-atom empty."""
    out = {}
    g = np.linspace(-8, 10, 4001)
    h = g[1] - g[0]
    rA, bA, eA = [-1.0, 1.0], [0.5, 2.0], [0.0, 0.7]
    vR, vB, vE = 0.05, 0.08, 0.3

    def dens(u):
        return mixpdf(g, rA, vR + u), mixpdf(g, bA, vB + u), mixpdf(g, eA, vE + u)

    def grad(f):
        return np.gradient(f, h)

    # PDE: d/du h = h''/2 - h a b
    rows = []
    for u in (0.05, 0.3, 1.0):
        du = 1e-5
        hp = np.divide(*(lambda a, b, e: (a * b, e))(*dens(u + du)))
        hm = np.divide(*(lambda a, b, e: (a * b, e))(*dens(u - du)))
        a, b, e = dens(u)
        hu = a * b / e
        sR, sB, sE = grad(np.log(a)), grad(np.log(b)), grad(np.log(e))
        lhs = (hp - hm) / (2 * du)
        rhs = 0.5 * np.gradient(np.gradient(hu, h), h) - hu * (sR - sE) * (sB - sE)
        core = np.abs(g) < 6
        rows.append({"u": u, "max_abs_residual_over_max_abs_lhs": r4(np.abs(lhs - rhs)[core].max() / np.abs(lhs[core]).max()),
                     "wrong_sign_variant_residual": r4(np.abs(lhs - (0.5 * np.gradient(np.gradient(hu, h), h)
                                                                     + hu * (sR - sE) * (sB - sE)))[core].max()
                                                       / np.abs(lhs[core]).max())})
    out["pde"] = {"claim": "d/du h_u = (1/2) h_u'' - h_u (s_R - s_E)(s_B - s_E) for h_u = p_R,u p_B,u / p_E,u (PDF page 6)",
                  "rows": rows}

    # Duhamel TV bound and the KL identity: q_u (normalised product of noised) against p_u = P_u q_0 (noised clean product).
    a0, b0, e0 = (np.maximum(f, 1e-300) for f in dens(0.0))
    q0 = a0 * b0 / e0
    q0 /= q0.sum() * h
    vs = np.concatenate([[0.0], np.geomspace(1e-5, 4.0, 220)])
    bound_int, kl_rhs, fisher = [], [], []
    tv, kl = [], []
    for v in vs:
        a, b, e = (np.maximum(f, 1e-300) for f in dens(v))
        q = a * b / e
        q /= q.sum() * h
        p = q0 if v == 0 else heat(g, q0, v)
        p = np.maximum(p, 1e-300)
        q = np.maximum(q, 1e-300)
        sR, sB, sE = grad(np.log(a)), grad(np.log(b)), grad(np.log(e))
        C = (sR - sE) * (sB - sE)
        EqC = (q * C).sum() * h
        EpC = (p * C).sum() * h
        bound_int.append((q * np.abs(C - EqC)).sum() * h)
        kl_rhs.append(EpC - EqC)
        fisher.append((p * (grad(np.log(p)) - grad(np.log(q))) ** 2).sum() * h)
        tv.append(0.5 * np.abs(q - p).sum() * h)
        kl.append((p * (np.log(p) - np.log(np.maximum(q, 1e-300)))).sum() * h)
    cum = lambda y: np.concatenate([[0.0], np.cumsum(0.5 * (np.array(y)[1:] + np.array(y)[:-1]) * np.diff(vs))])  # noqa: E731
    B, R_, Fi = 0.5 * cum(bound_int), cum(kl_rhs), cum(fisher)
    rows = []
    for target in (0.05, 0.3, 1.0, 4.0):
        k = int(np.argmin(np.abs(vs - target)))
        rows.append({"u": r4(vs[k]), "tv": r4(tv[k]), "duhamel_bound": r4(B[k]), "bound_holds": bool(tv[k] <= B[k] + 1e-6),
                     "kl_p_q": r4(kl[k]), "half_integrated_fisher": r4(0.5 * Fi[k]), "integrated_C_difference": r4(R_[k]),
                     "kl_identity_residual": r4(kl[k] + 0.5 * Fi[k] - R_[k])})
    out["tv_bound_and_kl_identity"] = {
        "claims": ["TV(q_u, P_u q_0) <= (1/2) int_0^u E_q|C_v - E_q C_v| dv (PDF page 8)",
                   "KL(P_u q_0 || q_u) + (1/2) int_0^u E_p|s_P - s_sum|^2 dv = int_0^u (E_p C_v - E_q C_v) dv (this write-up, MATH-08)"],
        "experts": {"red_atoms": rA, "red_var": vR, "blue_atoms": bA, "blue_var": vB, "empty_atoms": eA, "empty_var": vE},
        "rows": rows}

    # Gaussian check of the KL identity in 16 dimensions (closed form for every term).
    toy = g3()
    muP, SP = toy.product()
    vs = np.concatenate([[0.0], np.geomspace(1e-6, 50.0, 3000)])
    I_, J_ = [], []
    for v in vs:
        mp, Vp = muP, SP + v * toy.I
        mq, Vq = toy.q_u(v)
        I_.append((toy.gap(v) ** 2 * toy.d) / v ** 2 if v > 0 else 0.0)
        J_.append(toy.C_moments(v, mp, Vp)[0] - toy.C_moments(v, mq, Vq)[0])
    cumI, cumJ = cum(I_), cum(J_)
    rows = []
    for target in (0.1, 1.0, 10.0, 50.0):
        k = int(np.argmin(np.abs(vs - target)))
        mq, Vq = toy.q_u(vs[k])
        klv = gkl(muP, SP + vs[k] * toy.I, mq, Vq)
        rows.append({"u": r4(vs[k]), "kl": r4(klv), "half_integrated_fisher": r4(0.5 * cumI[k]), "integrated_C_difference": r4(cumJ[k]),
                     "residual": r4(klv + 0.5 * cumI[k] - cumJ[k])})
    out["kl_identity_gaussian_G3"] = rows
    save("checks", out)
    return out


# =====================================================================================================================================
# Feynman-Kac


def systematic(logw, rng):
    w = np.exp(logw - logw.max())
    w /= w.sum()
    n = len(w)
    pos = (rng.random() + np.arange(n)) / n
    return np.minimum(np.searchsorted(np.cumsum(w), pos), n - 1)


def ess(logw):
    w = np.exp(logw - logw.max())
    w /= w.sum()
    return 1.0 / np.sum(w ** 2)


def fk_run(experts, z, rng, N, steps=STEPS, churn=40.0, weight="p1bj", init=None, floor=0.0, equal=False, ess_frac=0.5):
    """experts(z, u) -> (D_R, D_B, D_E). weight 'p1bj': paper1_fk_product.product_increment (left point at (x_hat, t_hat));
    'trap': the noise-adding half at (x_hat, t_hat), the denoising half by the trapezoid rule using Heun's second evaluation.
    init: None or a function z -> exact initial log weight. floor: no weight below this sigma (the regularised product)."""
    t = edm_sigmas(steps)
    n = len(z)
    G = n // N
    logw = np.zeros(n) if init is None else init(z)
    origin = np.tile(np.arange(N), G)
    gamma = min(churn / steps, SQRT2_1) if churn > 0 else 0.0
    ess_trace, resamples = [], 0
    for i in range(steps):
        tc, tn = t[i], t[i + 1]
        th = tc * (1 + gamma)
        zh = z + math.sqrt(th ** 2 - tc ** 2) * rng.standard_normal(z.shape) if gamma > 0 else z
        dR, dB, dE = experts(zh, th * th)
        C0 = np.sum((dR - dE) * (dB - dE), 1) / th ** 4
        dcur = (zh - (dR + dB - dE)) / th
        zn = zh + (tn - th) * dcur
        C1 = None
        if i < steps - 1:
            dR2, dB2, dE2 = experts(zn, tn * tn)
            C1 = np.sum((dR2 - dE2) * (dB2 - dE2), 1) / tn ** 4
            zn = zh + (tn - th) * 0.5 * (dcur + (zn - (dR2 + dB2 - dE2)) / tn)
        if weight == "p1bj":
            inc = (tc ** 2 - tn ** 2) * C0
        else:
            inc = -(th ** 2 - tc ** 2) * C0 + (th ** 2 - tn ** 2) * (C0 if C1 is None else 0.5 * (C0 + C1))
        if tc < floor:
            inc = 0.0 * inc
        z = zn
        if not equal:
            logw = logw + inc
        es = []
        for c in range(G):
            sl = slice(c * N, (c + 1) * N)
            e_ = ess(logw[sl])
            es.append(e_)
            if N > 1 and e_ < ess_frac * N and i < steps - 1:
                idx = systematic(logw[sl], rng) + c * N
                z[sl] = z[idx]
                origin[sl] = origin[idx]
                logw[sl] = 0.0
                resamples += 1
        ess_trace.append(float(np.mean(es)))
    distinct = float(np.mean([len(set(origin[c * N:(c + 1) * N])) for c in range(G)]))
    return z, logw, {"ess_mean_per_step": [round(v, 2) for v in ess_trace], "resamplings": resamples, "distinct_origins_at_end": distinct}


def gauss_experts(toy):
    def ex(z, u):
        out = []
        for k in ("red", "blue", "empty"):
            S, m = toy.S[k], toy.mu[k]
            A = S @ np.linalg.inv(S + u * toy.I)
            out.append(m + (z - m) @ A.T)
        return out
    return ex


def gauss_init(toy):
    """Exact initial log weight log q_U(x) - log N(x; 0, U I), U = 80^2."""
    U = SIGMA_MAX ** 2
    lam, eta = toy.lam_eta(U)

    def f(z):
        return -0.5 * np.einsum("ni,ij,nj->n", z, lam - np.eye(toy.d) / U, z) + z @ eta
    return f


def weighted_moments(z, logw, N):
    G = len(z) // N
    w = np.exp(logw.reshape(G, N) - logw.reshape(G, N).max(1, keepdims=True))
    w = (w / w.sum(1, keepdims=True)).reshape(-1) / G
    m = (w[:, None] * z).sum(0)
    v = (w[:, None] * (z - m) ** 2).sum(0)
    return m, v


def fk_tests(rng, parts=("gaussian", "counting", "degeneracy")):
    if set(parts) != {"gaussian", "counting", "degeneracy"} and (OUT / "fk.json").exists():
        out = json.loads((OUT / "fk.json").read_text())
        out["bars"] = FK_BARS
        for k in parts:
            out[k] = {}
        return _fk_parts(rng, parts, out)
    out = {"weight_p1bj": "delta log w_i = (t_i^2 - t_(i+1)^2) <D_R - D_E, D_B - D_E> / t_hat_i^4 (paper1_fk_product.product_increment)",
           "weight_trap": "-(t_hat^2 - t_i^2) C(x_hat, t_hat) + (t_hat^2 - t_(i+1)^2) (C(x_hat, t_hat) + C(x_euler, t_(i+1))) / 2",
           "bars": FK_BARS, "gaussian": {}, "counting": {}, "degeneracy": {}}
    return _fk_parts(rng, parts, out)


def _fk_parts(rng, parts, out):
    # Gaussian tests: the P1-bj toy (G1) and the 16-dimensional coupled toy (G3)
    toys = {"G1-p1bj-toy": GaussToy({"red": [1.0, 0.0], "blue": [0.0, 1.0], "empty": [0.0, 0.0]},
                                    {"red": 0.25 * np.eye(2), "blue": 0.49 * np.eye(2), "empty": 2.25 * np.eye(2)}),
            "G3-d16-coupled": g3()}
    for name, toy in (toys.items() if "gaussian" in parts else []):
        muP, SP = toy.product()
        ex = gauss_experts(toy)
        res = {}
        for steps in (32, 256):
            for churn in (0.0, 40.0):
                for mode in ("equal", "p1bj", "trap", "trap+init"):
                    n = 20000
                    z = rng.standard_normal((n, toy.d)) * SIGMA_MAX
                    zf, lw, info = fk_run(ex, z, rng, n, steps=steps, churn=churn, weight="p1bj" if mode == "p1bj" else "trap",
                                          init=gauss_init(toy) if mode == "trap+init" else None, equal=(mode == "equal"))
                    m, v = weighted_moments(zf, lw, n)
                    mre = float(np.sqrt(np.mean((m - muP) ** 2)))
                    vr = v / np.diag(SP)
                    passed = (mre <= FK_BARS["mean_rms_error_max"] and vr.min() >= FK_BARS["variance_ratio_range"][0]
                              and vr.max() <= FK_BARS["variance_ratio_range"][1])
                    res[f"steps-{steps}/churn-{int(churn)}/{mode}"] = {
                        "mean_rms_error": r4(mre), "variance_ratio_min": r4(vr.min()), "variance_ratio_max": r4(vr.max()),
                        "ess_final": r4(ess(lw)), "passes_bar": bool(passed)}
                    print(name, steps, churn, mode, res[f"steps-{steps}/churn-{int(churn)}/{mode}"], flush=True)
        out["gaussian"][name] = res
    # Counting strip, s = 0.5, theta = 60: multimodal target with a known miscount probability.
    if "counting" in parts:
        out["counting"]["theta60-s0.5"] = _fk_counting(rng)
    if "degeneracy" in parts:
        out["degeneracy"]["squares-theta60-s0.05"] = _fk_degeneracy(rng)
    save("fk", out)
    return out


def _fk_counting(rng):
    """The estimand is the probability that a final picture's NEAREST pair component overlaps (pixel noise s = 0.5 makes the nearest
    pair differ from the generating pair often), so the exact value is that read on 200,000 exact product samples."""
    toy, ov, cR, cB = counting_strip(60, 0.5)
    pp = toy.product_probs(0.0)
    zx, _ = toy.sample(toy.pair_means, toy.pair_logw(0.0), 0.0, 200000, rng)
    exact = float(np.mean(ov[nearest_pair(toy, zx)] > 0))
    res = {"exact_product_overlap_probability_of_generating_pair": r4(pp @ (ov > 0)),
           "exact_product_overlap_probability_as_read_by_nearest_pair": r4(exact),
           "estimand": "share of final pictures whose nearest pair component overlaps"}
    for steps in (32, 256):
        for mode in ("equal", "p1bj", "trap"):
            n = 20000
            z = rng.standard_normal((n, toy.d)) * SIGMA_MAX
            zf, lw, info = fk_run(toy.experts, z, rng, n, steps=steps, churn=40.0, weight="trap" if mode == "trap" else "p1bj",
                                  equal=(mode == "equal"))
            k = nearest_pair(toy, zf)
            w = np.exp(lw - lw.max())
            w /= w.sum()
            est = float(w @ (ov[k] > 0))
            res[f"steps-{steps}/churn-40/{mode}"] = {"weighted_miscount": r4(est), "abs_error": r4(abs(est - exact)),
                                                     "passes_bar": bool(abs(est - exact) <= FK_BARS["miscount_abs_error_max"]),
                                                     "ess_final": r4(ess(lw))}
            print("counting", steps, mode, res[f"steps-{steps}/churn-40/{mode}"], flush=True)
    # groups of 8: argmax pick (P1-bj) against a multinomial pick, 256 steps, trap weight
    for pick in ("argmax", "multinomial"):
        N, G = 8, 2500
        z = rng.standard_normal((N * G, toy.d)) * SIGMA_MAX
        zf, lw, info = fk_run(toy.experts, z, rng, N, steps=256, churn=40.0, weight="trap")
        k = nearest_pair(toy, zf).reshape(G, N)
        L = lw.reshape(G, N)
        if pick == "argmax":
            j = L.argmax(1)
        else:
            w = np.exp(L - L.max(1, keepdims=True))
            w /= w.sum(1, keepdims=True)
            j = np.array([rng.choice(N, p=row) for row in w])
        picked = k[np.arange(G), j]
        res[f"groups-of-8/steps-256/{pick}-pick"] = {"miscount_of_picked": r4(np.mean(ov[picked] > 0)),
                                                     "distinct_origins_at_end": info["distinct_origins_at_end"]}
        print("pick", pick, res[f"groups-of-8/steps-256/{pick}-pick"], flush=True)
    return res


def _fk_degeneracy(rng):
    # Degeneracy: near-memorising experts (s = 0.05) on the 8 x 8 squares at 60 degrees, groups of 8, the 32-step P1-bj setting, with
    # and without a sigma floor (the regularised product).
    toy, ov = squares(theta=60, s=0.05)
    pp = toy.product_probs(0.0)
    res = {"exact_product_overlap_probability": r4(pp @ (ov > 0)),
           "total_log_weight_scale_for_one_overlapping_pixel_nats": r4(0.5 / 0.05 ** 2)}
    for floor in (0.0, 0.05, 0.2, 0.5):
        N, G = 8, 500
        z = rng.standard_normal((N * G, toy.d)) * SIGMA_MAX
        zf, lw, info = fk_run(toy.experts, z, rng, N, steps=32, churn=40.0, weight="p1bj", floor=floor)
        k = nearest_pair(toy, zf).reshape(G, N)
        j = lw.reshape(G, N).argmax(1)
        res[f"floor-{floor}"] = {"ess_mean_last_8_steps": info["ess_mean_per_step"][-8:],
                                 "distinct_origins_at_end": info["distinct_origins_at_end"],
                                 "argmax_pick_overlap_probability": r4(np.mean(ov[k[np.arange(G), j]] > 0))}
        print("degeneracy", floor, res[f"floor-{floor}"], flush=True)
    return res


# =====================================================================================================================================


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("what", choices=["all", "gaussian", "lighting", "pixels", "counting", "support", "checks", "fk", "fk-counting"])
    ap.add_argument("--seed", type=int, default=20261203)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    runs = {"gaussian": gaussian_toys, "lighting": lighting_toys, "pixels": lambda: pixel_toys(rng),
            "counting": lambda: counting(rng), "support": support_toys, "checks": checks, "fk": lambda: fk_tests(rng),
            "fk-counting": lambda: fk_tests(rng, ("counting", "degeneracy"))}
    todo = [k for k in runs if not k.startswith("fk")] if args.what == "all" else [args.what]
    t0 = time.time()
    for k in todo:
        runs[k]()
    if args.what == "all":
        summ = {k: json.loads((OUT / f"{k}.json").read_text()) for k in todo}
        (OUT / "summary.json").write_text(json.dumps({"files": [f"{k}.json" for k in todo], "seconds": round(time.time() - t0, 1),
                                                      "seed": args.seed}, indent=1) + "\n")
        del summ
    print(f"done in {time.time() - t0:.1f} s", flush=True)


if __name__ == "__main__":
    main()
