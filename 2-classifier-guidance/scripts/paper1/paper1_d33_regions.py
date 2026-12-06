#!/usr/bin/env python3
"""Paper 1, D33: each expert weighted by place (artifacts/notes/paper-1-investigation/review-experiment-designs.md, section 'D33: each
expert weighted by place (region-wise weights, after Divide-and-Denoise)', design commit 5acc9b8e). Nothing here changes the design;
this file writes down how D33 is drawn, checked and read, committed before any D33 picture exists and before any reviewer exists. The
paper's rule with page and equation numbers: /datasets/mmolefe/poe_repair_min/paper1/paper1-d33-rule/rule.md.

Question (the design's). With no correction and no joint scene, does letting each colour expert's region adapt during sampling,
starting from the rule layout, draw better pictures than holding the same regions fixed?

Common to both arms. The colour experts and the empty-scene expert of paper1_sample.py (RED_NET, BLUE_NET, EMPTY_NET), each colour
expert given the count label k; paper1_sample.py's 32-step deterministic Heun sampler (sigma 80 to 0.002, 63 evaluations, 3 network
calls each: 189 calls per picture), starting noise paper1_sample.starting_noise(case seed). No correction, no repair, no removal, no
pick, one try. The layout of case (k, s) is D15's rule layout for try 0, paper1_d15_rule.centres(k, s) (constants fixed there). Every
evaluation composes
    D = Q_red D_red + Q_blue D_blue + (1 - Q_red - Q_blue) D_empty      (= D_empty + sum_i Q_i (D_i - D_empty))
in float32, written as region_denoiser writes it, with per-pixel weights Q (n, 3, 64, 64) over the three players red, blue, empty.

The starting weights (start_weights). For colour c, d_c(pixel) is the distance from the pixel's integer (row, column) to the nearest
centre of colour c; the disk value is 1 where d_c <= R_c (R_RED or R_BLUE, D15's measured median radii) and exp(-(d_c - R_c)^2 / (2
EDGE^2)) outside, EDGE = 1 pixel. Raw weights: red = max(disk_red, FLOOR), blue = max(disk_blue, FLOOR), empty = max(1 - disk_red -
disk_blue, FLOOR), FLOOR = 0.01; Q is the raw weights divided by their sum at each pixel (float64). So Q_red + Q_blue < 1 at every
pixel and the empty-scene expert takes the remainder; inside a lone disk Q is 1/1.02 = 0.980 for its colour and 0.0098 for the other
two players.

(a) fixed: the starting weights for all 63 evaluations (a soft-edged region sampler built from the layout; region_denoiser, which
    reads lone pictures' outlines, is not used).
(b) adapt: the starting weights updated once per sampler step, at the step's first evaluation (from x at that step's sigma,
    including step 0, as Algorithm 1 updates at every step from its starting allocation), and the step's second evaluation uses the
    same weights. The update is the paper's Theorem 3.1, equation 4 (page 4), over the three players:
        Q_kj  proportional to  Q_prev_kj exp(u_kj / BETA + lam_k u_kj),   normalised over k at each pixel j, lam_empty = 0
    which is exp(-<lam, phi_kj> + u_kj / beta) Q_prev_kj with Example 1 item 2's proportional constraint for colour c, b = 0 and
    phi_kj = -u_cj I(k = c) + u_cj / 2 (the u_cj / 2 term is the same for every k at a pixel and cancels in the normalisation).
    Fairness (each colour at least FAIR_SHARE = 1/2 of its total utility): sum_j Q_cj u_cj >= 1/2 sum_j u_cj. lam* solves equation
    5's dual, which is concave in lam >= 0 with gradient (target_c - achieved share_c); solve_lambda maximises it per picture by
    projected Newton with a backtracking line search, LAMBDA_NEWTON iterations at most (lam_c stays 0 when the constraint already
    holds there). A colour whose constraint is still short by more than FAIR_TOL afterwards, or whose lam_c reached LAMBDA_MAX, is
    counted as infeasible at that step.
    Utilities (the design's substitution 1, utilities): for colour c, e_c(pixel) = sum over the 3 channels of (D_c - D_empty)^2 at
    the step's first evaluation, blurred with a Gaussian of kernel 5 (sigma 1.1, torchvision's default for kernel 5, reflect
    padding), clipped at its own 99th percentile over the picture's 4,096 pixels, then divided by its sum (so it sums to 1). The
    empty-scene expert stands where the paper's fictitious player stands: uniform utility 1/4096 at every pixel, no fairness
    constraint (section 3.4, page 5). BETA = 0.01 (section 4.2, score-based utilities). No guidance term (gamma = 0).

Identities (`identity`, seeds 0 to 7, counts 1 to 3, one batch of 8 per count, before any 626 picture):
  1. (b) with every utility set to zero (all three players) against (a): registered exact. Pictures compared by uint8 array; the
     largest difference of the sampler's output x is reported too.
  2. (a) with Q_red = Q_blue = 1 and no floor against paper1_sample.plainsum_denoiser: registered within 1 grey level.
  identity.json; exits 1 on a failure, so the job stops before the 626.

The 626 (`sample --arm fixed|adapt`): the evaluation touching cases of paper1-first-lone-red/split.json, per count in seed order, in
batches of 128. paper1-d33-626/<arm>/count-<k>/<seed:06d>.png. adapt also writes its final weights per batch (float16) under
paper1-d33-626/adapt/allocation/ and per-step update records (pictures with an active fairness constraint, infeasible colours, mean
absolute change of Q from the start, share of pixels whose largest weight changed player).

The automatic read (`auto`, before any reviewer), on the 626: contact by the pixel rule (paper1_sample.contact: some red pixel within
1 pixel of some blue pixel) and counts by the learned counter (P1-ai, paper1_best_sampler.LearnedCounter), as paper1_d25_moved.py
reads them. Sets: fixed, adapt, and beside them, deciding nothing, the paste of lone pictures on the same 626 cases at the same seeds:
paper1-first-row-paste (blue's foreground over red, paper1_sample.py paste) and paper1-first-row-paste-lower (the object lower in the
frame on top). The paste never sees D15's layout: the lone experts place their own objects.
  The design's lines, counted in pictures, applied to (b) adapt minus (a) fixed on counts right and on contact:
    better      (b) ahead by more than LINE_AHEAD (10) on counts right or on contact, and neither more than LINE_BEHIND (5) behind
    no better   within LINE_WITHIN (10) on both
    worse       (a) ahead by more than LINE_AHEAD (10) on either
  The reader reports which of these line tests hold, on the 626 and on the 150; it writes no verdict word.
  Also deciding nothing: per count, paired tables, too few, too many, wrong split, network calls per picture, the strip picture.

The blind round (items, build, lists, recheck, read): D25's sheet. random.Random(CASE_DRAW_SEED 1503) draws 150 distinct cases of the
626 in one sample; the first 75 drawn show their adapt picture, the other 75 their fixed picture, so no case appears twice. P1-da's
brief word for word (P1-cy's strict contact rule, P1-cx's count rules), 8x nearest neighbour to 512 x 512, P1-dd's 60
renderer-known controls, fresh letter-only names (SHUFFLE_SEED 1500, assignment random.Random(1501)) checked against every earlier
sheet's names, N_LISTS = 3 lists of 70 (210 pictures) dealt from LIST_SEED 1504, overlap lists o1 and o2 (10 percent of the
non-control pictures and of the controls, OVERLAP_SEED 1502): 5 reviewer lists. `build` refuses if any of 1500 to 1504 appears as an
earlier */key.json shuffle seed or in an earlier */lists.json 'seeds'. The leak check searches sheet/ and calls/ for row names,
source paths, file names, case numbers and source folder names; any hit exits 1.
  read: per side (75 pictures each, different cases) blind contact (touching == yes) and counts right ((red, blue) == (k, k)), the
  pixel rule and learned counter on the same 150, the line tests on the blind counts, controls overall and per list (below 0.85
  flagged), overlap agreement, and the automatic 626 numbers beside.

Folders (under /datasets/mmolefe/poe_repair_min/paper1/):
  paper1-d33-identity       identity.json, the identity pictures
  paper1-d33-626            fixed/, adapt/ (each count-<k>/ and summary.json), auto-read/auto-read.json, auto-read/strip.png
  paper1-d33-blind-150      the blind sheet and blind-read.json

  python paper1_d33_regions.py identity --run paper1-d33-identity
  python paper1_d33_regions.py sample --arm {fixed,adapt} --run paper1-d33-626/<arm>
  python paper1_d33_regions.py auto --run paper1-d33-626/auto-read
  python paper1_d33_regions.py items|build|lists|recheck|read --run paper1-d33-blind-150
"""
import argparse
import hashlib
import json
import math
import random
import re
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "investigation"))
import paper1_d15_rule as rule  # noqa: E402

DESIGN = "review-experiment-designs.md, D33: each expert weighted by place (region-wise weights, after Divide-and-Denoise), commit 5acc9b8e"
RULE_NOTE = "/datasets/mmolefe/poe_repair_min/paper1/paper1-d33-rule/rule.md"
ROOT = rule.PAPER1_ROOT
RUNS = ROOT / "paper1-d33-626"
ARMS = ("fixed", "adapt")
PASTES = {"paste_blue_over_red": ROOT / "paper1-first-row-paste", "paste_lower_on_top": ROOT / "paper1-first-row-paste-lower"}
COUNTER = ROOT / "paper1-p1ai-counter" / "counter.pt"
SPLIT = ROOT / "paper1-first-lone-red" / "split.json"
COUNTS = (1, 2, 3)
BATCH = 128
IDENTITY_SEEDS = tuple(range(8))
FORBIDDEN_SEEDS = (90000, 91999)   # never sampled
# ---- the rule's settings (the design's), fixed before any D33 picture ---------------------------------------------------------------
FLOOR = 0.01                 # every player's raw starting weight is at least this
EDGE = 1.0                   # pixels: the disks' Gaussian edge
BETA = 0.01                  # equation 3's beta for score-based utilities (section 4.2, page 6)
BLUR_KERNEL = 5              # the paper's Gaussian blur of the utilities (section 4.1, page 6)
BLUR_SIGMA = 0.3 * ((BLUR_KERNEL - 1) * 0.5 - 1) + 0.8   # 1.1, torchvision's default sigma for kernel 5
CLIP_QUANTILE = 0.99         # utilities clipped at their 99th percentile before normalising (the design's)
FAIR_SHARE = 0.5             # proportional fairness: each colour at least 1/2 of its total utility
GAMMA = 0.0                  # no guidance term
LAMBDA_NEWTON = 100          # projected Newton iterations on the dual per update
LAMBDA_MAX = 1e9             # a colour whose constraint fails at this lam is counted infeasible at that step
FAIR_TOL = 1e-9              # a constraint counts as holding when the achieved share is at most this below its target
IDENTITY_GREY = 1            # identity 2: the plain sum, within 1 grey level
# ---- the design's lines, counted in pictures (read on (b) adapt minus (a) fixed) -----------------------------------------------------
LINE_AHEAD = 10              # better: (b) ahead by more than 10 on counts right or contact; worse: (a) ahead by more than 10 on either
LINE_BEHIND = 5              # better also needs neither more than 5 behind
LINE_WITHIN = 10             # no better: within 10 on both
PREDICTION = ("No better: the layout's regions already put each colour in its place, and adapting them moves only the borders, where "
              "contact is decided, by a few pixels. A surprise would be (b) above the paste on contact")
# ---- the blind sheet ----------------------------------------------------------------------------------------------------------------
BLIND_CASES, BLIND_PER_SIDE = 150, 75
SHUFFLE_SEED, OVERLAP_SEED, CASE_DRAW_SEED, LIST_SEED = 1500, 1502, 1503, 1504     # 1501 = SHUFFLE_SEED + 1, the name assignment
OWN_SEEDS = tuple(range(1500, 1505))
N_LISTS = 3
ADAPT_ROW, FIXED_ROW = "adapt_one_try", "fixed_one_try"
ROWS = (ADAPT_ROW, FIXED_ROW)
ROW_ARM = {ADAPT_ROW: "adapt", FIXED_ROW: "fixed"}
# The bare arm words "fixed" and "adapt" are not leak words: P1-da's brief, copied word for word, says "The rule for touching, fixed
# before any picture was shown". The row names (fixed_one_try, adapt_one_try) and every run folder name stay leak words.
SOURCE_NAMES = ("paper1-d33-626", "paper1-d33-identity", "paper1-d33-rule", "paper1-first-row-paste", "paper1-first-row-paste-lower",
                "auto-read", "allocation", "rule-count", "paper1-d33-626/fixed", "paper1-d33-626/adapt")


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def resolve(path):
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def write_new(path, obj):
    path = Path(path)
    if path.exists():
        raise SystemExit(f"{path} exists; refusing to overwrite")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1) + "\n")


def cases():
    split = json.loads(SPLIT.read_text())["evaluation"]
    out = [(k, s) for k in COUNTS for s in sorted(split[f"count-{k}"]["touching"])]
    if len(out) != 626:
        raise SystemExit(f"the split holds {len(out)} evaluation touching cases, not 626")
    return out


def check_seeds(seeds):
    bad = [s for s in seeds if FORBIDDEN_SEEDS[0] <= s <= FORBIDDEN_SEEDS[1]]
    if bad:
        raise SystemExit(f"seeds {bad[:5]} fall in {FORBIDDEN_SEEDS[0]} to {FORBIDDEN_SEEDS[1]}, which is never sampled")


# ---------------------------------------------------------------------------------------------------------------------------------------
# the weights


def start_weights(k, seeds, device):
    """(n, 3, 64, 64) float64 starting weights over (red, blue, empty) from D15's rule layout for try 0 of each seed."""
    import torch
    rows, cols = torch.meshgrid(torch.arange(rule.SIZE, dtype=torch.float64), torch.arange(rule.SIZE, dtype=torch.float64),
                                indexing="ij")
    out = []
    for s in seeds:
        c = rule.centres(k, s)
        disks = []
        for colour, radius in (("red", rule.R_RED), ("blue", rule.R_BLUE)):
            d = torch.stack([torch.sqrt((rows - r) ** 2 + (cols - cc) ** 2) for r, cc in c[colour]]).min(0).values
            disks.append(torch.where(d <= radius, torch.ones_like(d), torch.exp(-(d - radius) ** 2 / (2 * EDGE ** 2))))
        raw = torch.stack([disks[0].clamp(min=FLOOR), disks[1].clamp(min=FLOOR), (1 - disks[0] - disks[1]).clamp(min=FLOOR)])
        out.append(raw / raw.sum(0, keepdim=True))
    return torch.stack(out).to(device)


def _blur(e):
    """Separable Gaussian blur of (n, 64, 64), kernel BLUR_KERNEL, sigma BLUR_SIGMA, reflect padding (torchvision's gaussian_blur)."""
    import torch
    import torch.nn.functional as F
    half = BLUR_KERNEL // 2
    x = torch.arange(-half, half + 1, dtype=e.dtype, device=e.device)
    g = torch.exp(-x ** 2 / (2 * BLUR_SIGMA ** 2))
    g = g / g.sum()
    y = F.pad(e[:, None], (half, half, half, half), mode="reflect")
    y = F.conv2d(y, g.view(1, 1, 1, -1))
    y = F.conv2d(y, g.view(1, 1, -1, 1))
    return y[:, 0]


def utilities(d_r, d_b, d_e, zero=False):
    """(n, 3, 64, 64) float64 utilities of (red, blue, empty); each colour's sums to 1 over its picture's pixels, empty is 1/4096."""
    import torch
    n = d_r.shape[0]
    if zero:
        return torch.zeros(n, 3, rule.SIZE, rule.SIZE, dtype=torch.float64, device=d_r.device)
    us = []
    for d in (d_r, d_b):
        e = _blur(((d.double() - d_e.double()) ** 2).sum(1))
        cap = torch.quantile(e.flatten(1), CLIP_QUANTILE, dim=1).view(n, 1, 1)
        e = torch.minimum(e, cap)
        us.append(e / e.flatten(1).sum(1).clamp(min=1e-300).view(n, 1, 1))
    us.append(torch.full_like(us[0], 1.0 / (rule.SIZE * rule.SIZE)))
    return torch.stack(us, 1)


def _alloc(q_prev, u, lam):
    """Equation 4 over the three players at lam (n, 2): Q_prev exp(u / BETA + lam u), normalised per pixel."""
    import torch
    a = u / BETA
    a = torch.cat([a[:, :2] + lam.view(-1, 2, 1, 1) * u[:, :2], a[:, 2:]], 1)
    a = a - a.max(1, keepdim=True).values
    w = q_prev * torch.exp(a)
    return w / w.sum(1, keepdim=True)


def solve_lambda(q_prev, u):
    """lam* (n, 2) for the proportional constraints sum_j Q_cj u_cj >= FAIR_SHARE sum_j u_cj: equation 5's dual, maximised over
    lam >= 0 per picture by projected Newton with a backtracking line search (the dual is concave; its gradient is target_c minus
    the achieved share_c and its Hessian minus the sum over pixels of the covariance of (Q_c u_c)). A colour sitting at lam_c = 0
    whose constraint already holds stays there. Returns lam, the infeasible mask (n, 2: a constraint still short by more than
    FAIR_TOL after LAMBDA_NEWTON iterations, or lam_c at LAMBDA_MAX) and the largest remaining violation (n, 2)."""
    import torch
    n = q_prev.shape[0]
    dev = q_prev.device
    lam = torch.zeros(n, 2, dtype=torch.float64, device=dev)
    target = FAIR_SHARE * u[:, :2].flatten(2).sum(2)
    logq = torch.log(q_prev)
    a = u / BETA

    def dual(lm):
        z = logq + torch.cat([a[:, :2] + lm.view(-1, 2, 1, 1) * u[:, :2], a[:, 2:]], 1)
        return (lm * target).sum(1) - torch.logsumexp(z, 1).flatten(1).sum(1)

    for _ in range(LAMBDA_NEWTON):
        q = _alloc(q_prev, u, lam)
        qu = q[:, :2] * u[:, :2]                                         # (n, 2, 64, 64)
        g = target - qu.flatten(2).sum(2)                                # ascent direction of the dual
        h = torch.empty(n, 2, 2, dtype=torch.float64, device=dev)       # minus the Hessian (positive semi-definite)
        for c in (0, 1):
            for d in (0, 1):
                h[:, c, d] = ((qu[:, c] * u[:, c]).flatten(1).sum(1) if c == d else 0) - (qu[:, c] * qu[:, d]).flatten(1).sum(1)
        free = ~((lam <= 0) & (g <= FAIR_TOL))
        done = (~free | (g.abs() <= FAIR_TOL)).all(1)
        if bool(done.all()):
            break
        hf = h * (free[:, :, None] & free[:, None, :]) + torch.diag_embed((~free).double())
        hf = hf + torch.diag_embed(torch.full((n, 2), 1e-12, dtype=torch.float64, device=dev)) * h.abs().amax((1, 2)).view(n, 1, 1) \
            + 1e-300
        step = torch.linalg.solve(hf, (g * free).unsqueeze(-1)).squeeze(-1) * free
        step = torch.where(done[:, None], torch.zeros_like(step), step)
        base = dual(lam)
        t = torch.ones(n, dtype=torch.float64, device=dev)
        accepted = torch.zeros(n, dtype=torch.bool, device=dev)
        new = lam.clone()
        for _ in range(60):
            trial = (lam + t[:, None] * step).clamp(min=0, max=LAMBDA_MAX)
            ok = (dual(trial) >= base - 1e-12 * base.abs()) & ~accepted
            new = torch.where(ok[:, None], trial, new)
            accepted |= ok
            if bool(accepted.all()):
                break
            t = torch.where(accepted, t, t / 2)
        lam = new
    q = _alloc(q_prev, u, lam)
    viol = (target - (q[:, :2] * u[:, :2]).flatten(2).sum(2)).clamp(min=0)
    infeasible = (viol > FAIR_TOL) | (lam >= LAMBDA_MAX)
    return lam, infeasible, viol


class Weights:
    """The weights one batch is composed with. mode: fixed (the start for every evaluation), adapt (the update at each step's first
    evaluation), adapt-zero (the update with every utility zero), ones (Q_red = Q_blue = 1, no floor)."""

    def __init__(self, q0, mode):
        import torch
        self.mode, self.q0, self.q = mode, q0, q0.clone()
        if mode == "ones":
            ones = torch.ones_like(q0[:, :1]).float()
            self.qr, self.qb = ones, ones
        else:
            self._cast()
        self.steps = []

    def _cast(self):
        q32 = self.q.float()
        self.qr, self.qb = q32[:, 0:1], q32[:, 1:2]

    def update(self, step, sigma, d_r, d_b, d_e):
        u = utilities(d_r, d_b, d_e, zero=self.mode == "adapt-zero")
        lam, infeasible, viol = solve_lambda(self.q, u)
        new = _alloc(self.q, u, lam)
        self.steps.append({"step": step, "sigma": round(float(sigma), 5),
                           "active_red": int((lam[:, 0] > 0).sum()), "active_blue": int((lam[:, 1] > 0).sum()),
                           "infeasible_red": int(infeasible[:, 0].sum()), "infeasible_blue": int(infeasible[:, 1].sum()),
                           "largest_violation": float(viol.max()), "lambda_max": float(lam.max()),
                           "mean_abs_change_from_start": float((new - self.q0).abs().mean()),
                           "share_pixels_largest_player_changed": float((new.argmax(1) != self.q0.argmax(1)).double().mean())})
        self.q = new
        self._cast()


def weighted_denoiser(nets, labels, weights):
    """D = Q_red D_red + Q_blue D_blue + (1 - Q_red - Q_blue) D_empty; adapt modes update the weights at each step's first evaluation."""
    red, blue, empty = nets

    def denoise(x, s, step, second=False):
        sv = s.expand(len(x))
        d_r, d_b, d_e = red(x, sv, labels), blue(x, sv, labels), empty(x, sv, None)
        if weights.mode in ("adapt", "adapt-zero") and not second:
            weights.update(step, s, d_r, d_b, d_e)
        qr, qb = weights.qr, weights.qb
        return (qr * d_r + qb * d_b + (1 - qr - qb) * d_e).float()
    return denoise


def load_models():
    import paper1_sample as ps
    args = SimpleNamespace(edm2=ps.EDM2_DIR, red_net=ps.RED_NET, blue_net=ps.BLUE_NET, empty_net=ps.EMPTY_NET)
    nets, encoder = ps.load_three(args)
    return ps, nets, encoder


def settings():
    import paper1_sample as ps
    return {"design": DESIGN, "rule_note": RULE_NOTE, "floor": FLOOR, "edge_pixels": EDGE, "beta": BETA, "blur_kernel": BLUR_KERNEL,
            "blur_sigma": BLUR_SIGMA, "clip_quantile": CLIP_QUANTILE, "fair_share": FAIR_SHARE, "gamma": GAMMA,
            "lambda_newton": LAMBDA_NEWTON, "lambda_max": LAMBDA_MAX,
            "experts": {"red": str(ps.RED_NET), "blue": str(ps.BLUE_NET), "empty": str(ps.EMPTY_NET)},
            "sampler": f"paper1_sample.heun, {ps.STEPS} steps, sigma {ps.SIGMA_MAX} to {ps.SIGMA_MIN}, rho {ps.RHO}, no added noise",
            "network_calls_per_picture": 3 * (2 * ps.STEPS - 1),
            "layout": "paper1_d15_rule.centres(k, case seed): D15's rule layout for try 0",
            "rule_constants": rule.constants_record(), "source_sha256": sha_file(Path(__file__))}


# ---------------------------------------------------------------------------------------------------------------------------------------
# identity


def cmd_identity(args):
    import torch
    folder = resolve(args.run)
    target = folder / "identity.json"
    if target.exists():
        raise SystemExit(f"{target} exists; refusing to overwrite")
    seeds = list(IDENTITY_SEEDS)
    check_seeds(seeds)
    ps, nets, encoder = load_models()
    t = ps.sigmas()
    per = {}
    with torch.no_grad():
        for k in COUNTS:
            x0, _ = ps.starting_noise(seeds)
            labels = ps.one_hot(k, len(seeds))
            q0 = start_weights(k, seeds, ps.DEV)
            xs, imgs = {}, {}
            for mode in ("fixed", "adapt-zero", "ones"):
                w = Weights(q0, mode)
                xs[mode] = ps.heun(weighted_denoiser(nets, labels, w), x0.clone(), t)
                if mode == "adapt-zero":
                    zero_steps = w.steps
            xs["plainsum"] = ps.heun(ps.plainsum_denoiser(nets, labels, labels), x0.clone(), t)
            for mode, x in xs.items():
                imgs[mode] = ps.to_uint8(encoder, x)
                ps.save(imgs[mode], folder / mode / f"count-{k}", seeds)
            same = [bool(np.array_equal(a, b)) for a, b in zip(imgs["adapt-zero"], imgs["fixed"])]
            grey = int(np.abs(imgs["ones"].astype(int) - imgs["plainsum"].astype(int)).max())
            per[str(k)] = {"adapt_zero_vs_fixed_identical_pictures": sum(same), "pictures": len(seeds),
                           "adapt_zero_vs_fixed_largest_x_difference": float((xs["adapt-zero"] - xs["fixed"]).abs().max()),
                           "adapt_zero_updates_with_active_constraint": sum(s["active_red"] + s["active_blue"] for s in zero_steps),
                           "ones_vs_plainsum_largest_grey_difference": grey,
                           "ones_vs_plainsum_largest_x_difference_0_to_1": float(((xs["ones"] - xs["plainsum"]).abs() / 2).max())}
    one = all(v["adapt_zero_vs_fixed_identical_pictures"] == v["pictures"] for v in per.values())
    two = all(v["ones_vs_plainsum_largest_grey_difference"] <= IDENTITY_GREY for v in per.values())
    out = {"design": DESIGN, "seeds": seeds, "counts": list(COUNTS),
           "identity_1": "(b) with every utility zero against (a), pictures equal as uint8 arrays (registered: exact)",
           "identity_2": f"(a) with Q_red = Q_blue = 1 and no floor against the plain sum, within {IDENTITY_GREY} grey level",
           "per_count": per, "identity_1_pass": one, "identity_2_pass": two, "pass": one and two, "settings": settings(),
           "device": str(ps.DEV)}
    write_new(target, out)
    print(json.dumps({kk: out[kk] for kk in ("per_count", "identity_1_pass", "identity_2_pass", "pass")}), flush=True)
    if not out["pass"]:
        raise SystemExit("D33 IDENTITY FAILED")


# ---------------------------------------------------------------------------------------------------------------------------------------
# sample


def cmd_sample(args):
    import torch
    folder = resolve(args.run)
    if (folder / "summary.json").exists():
        raise SystemExit(f"{folder / 'summary.json'} exists; refusing to overwrite")
    ident = json.loads((ROOT / "paper1-d33-identity" / "identity.json").read_text())
    if not ident.get("pass") or ident["settings"]["source_sha256"] != sha_file(Path(__file__)):
        raise SystemExit("the identity has not passed with this file's code")
    cs = cases()
    counts = [int(c) for c in args.counts.split(",")]
    ps, nets, encoder = load_models()
    t = ps.sigmas()
    begin, steps, pictures = time.time(), {}, 0
    with torch.no_grad():
        for k in counts:
            seeds = [s for kk, s in cs if kk == k]
            check_seeds(seeds)
            steps[str(k)] = []
            for batch in ps.batches(seeds, args.batch):
                if any((folder / f"count-{k}" / f"{s:06d}.png").exists() for s in batch):
                    raise SystemExit(f"count {k} batch from {batch[0]}: pictures exist; never overwrite")
                x0, _ = ps.starting_noise(batch)
                labels = ps.one_hot(k, len(batch))
                w = Weights(start_weights(k, batch, ps.DEV), args.arm)
                x = ps.heun(weighted_denoiser(nets, labels, w), x0, t)
                ps.save(ps.to_uint8(encoder, x), folder / f"count-{k}", batch)
                if args.arm == "adapt":
                    alloc = folder / "allocation" / f"count-{k}"
                    alloc.mkdir(parents=True, exist_ok=True)
                    torch.save({"seeds": batch, "players": ["red", "blue", "empty"], "final": w.q.half().cpu()},
                               alloc / f"{batch[0]:06d}-{batch[-1]:06d}.pt")
                    steps[str(k)].append({"seeds": [batch[0], batch[-1]], "n": len(batch), "steps": w.steps})
                pictures += len(batch)
                print(json.dumps({"arm": args.arm, "count": k, "batch": [batch[0], batch[-1]], "pictures": pictures,
                                  "seconds": round(time.time() - begin, 1)}), flush=True)
    summary = {"arm": args.arm, "counts": counts, "cases": {str(k): sum(kk == k for kk, _ in cs) for k in counts},
               "pictures": pictures, "seconds": round(time.time() - begin, 1), "batch": args.batch, "settings": settings(),
               "identity": str(ROOT / "paper1-d33-identity" / "identity.json"), "device": str(ps.DEV),
               "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    if args.arm == "adapt":
        allsteps = [s for v in steps.values() for b in v for s in b["steps"]]
        summary["updates"] = {"records": len(allsteps),
                              "infeasible_colour_updates": sum(s["infeasible_red"] + s["infeasible_blue"] for s in allsteps),
                              "active_constraint_picture_updates": sum(s["active_red"] + s["active_blue"] for s in allsteps),
                              "largest_violation": max(s["largest_violation"] for s in allsteps)}
        (folder / "update-steps.json").write_text(json.dumps(steps) + "\n")
    write_new(folder / "summary.json", summary)


# ---------------------------------------------------------------------------------------------------------------------------------------
# the automatic read


def picture_path(arm, k, s):
    return RUNS / arm / f"count-{k}" / f"{s:06d}.png"


def source_path(name, k, s):
    return picture_path(name, k, s) if name in ARMS else PASTES[name] / f"count-{k}" / f"{s:06d}.png"


def pixel_and_counts(paths):
    import paper1_sample as ps
    import paper1_count_read as pcr
    import paper1_best_sampler as pbs
    empty = ps.load_mean_empty(pcr.MEAN_EMPTY)
    counter = pbs.LearnedCounter(COUNTER)
    touch, counts = [], []
    for i in range(0, len(paths), 512):
        pics = pcr.load_paths(paths[i:i + 512])
        touch += [bool(v) for v in ps.contact(pics, empty).tolist()]
        rc, bc = counter.counts(pics.numpy())
        counts += [(int(a), int(b)) for a, b in zip(rc, bc)]
    return touch, counts


def kinds(counts, ks):
    out = []
    for (r, b), k in zip(counts, ks):
        out.append("right" if (r, b) == (k, k) else "too few" if r + b < 2 * k else "too many" if r + b > 2 * k else "wrong split")
    return out


def line_tests(counts_b, counts_a, contact_b, contact_a):
    dc, dt = counts_b - counts_a, contact_b - contact_a
    return {"adapt_minus_fixed_counts_right": dc, "adapt_minus_fixed_contact": dt,
            "better_line_holds": (dc > LINE_AHEAD or dt > LINE_AHEAD) and dc >= -LINE_BEHIND and dt >= -LINE_BEHIND,
            "no_better_line_holds": abs(dc) <= LINE_WITHIN and abs(dt) <= LINE_WITHIN,
            "worse_line_holds": dc < -LINE_AHEAD or dt < -LINE_AHEAD,
            "lines": {"ahead": LINE_AHEAD, "behind": LINE_BEHIND, "within": LINE_WITHIN, "unit": "pictures"}}


def paired(a, b):
    return {"both": sum(x and y for x, y in zip(a, b)), "only_fixed": sum(x and not y for x, y in zip(a, b)),
            "only_adapt": sum(y and not x for x, y in zip(a, b)), "neither": sum(not x and not y for x, y in zip(a, b))}


def cmd_auto(args):
    folder = resolve(args.run)
    target = folder / "auto-read.json"
    if target.exists():
        raise SystemExit(f"{target} exists; refusing to overwrite")
    cs = cases()
    ks = [k for k, _ in cs]
    sums = {}
    for arm in ARMS:
        s = json.loads((RUNS / arm / "summary.json").read_text())
        if s.get("arm") != arm or s.get("pictures") != 626 or s["settings"]["source_sha256"] != sha_file(Path(__file__)):
            raise SystemExit(f"{RUNS / arm / 'summary.json'}: arm {s.get('arm')}, {s.get('pictures')} pictures, or other code")
        sums[arm] = s
    reads = {}
    for name in ARMS + tuple(PASTES):
        paths = [source_path(name, k, s) for k, s in cs]
        missing = [str(p) for p in paths if not p.is_file()]
        if missing:
            raise SystemExit(f"{name}: {len(missing)} pictures missing, first {missing[:2]}")
        touch, counts = pixel_and_counts(paths)
        kd = kinds(counts, ks)
        reads[name] = {"touch": touch, "counts": counts, "kinds": kd}
    table = {}
    for name, r in reads.items():
        table[name] = {"counts_right_learned": r["kinds"].count("right"), "contact_pixel": sum(r["touch"]),
                       "too_few": r["kinds"].count("too few"), "too_many": r["kinds"].count("too many"),
                       "wrong_split": r["kinds"].count("wrong split"),
                       "per_count": {str(k): {"cases": ks.count(k),
                                              "counts_right": sum(x == "right" for x, kk in zip(r["kinds"], ks) if kk == k),
                                              "contact": sum(x for x, kk in zip(r["touch"], ks) if kk == k)} for k in COUNTS}}
    a, b = reads["fixed"], reads["adapt"]
    out = {"design": DESIGN, "cases": len(cs),
           "reads": "contact: paper1_sample.contact (pixel rule, some red pixel within 1 pixel of some blue pixel); counts: the learned "
                    "counter (P1-ai) as paper1_d25_moved.py reads them; counts right = (red, blue) == (k, k)",
           "table": table,
           "line_tests_626": line_tests(table["adapt"]["counts_right_learned"], table["fixed"]["counts_right_learned"],
                                        table["adapt"]["contact_pixel"], table["fixed"]["contact_pixel"]),
           "paired_deciding_nothing": {"contact": paired(a["touch"], b["touch"]),
                                       "counts_right": paired([x == "right" for x in a["kinds"]], [x == "right" for x in b["kinds"]])},
           "paste_beside_deciding_nothing": {
               p: {"adapt_minus_paste_contact": table["adapt"]["contact_pixel"] - table[p]["contact_pixel"],
                   "adapt_minus_paste_counts_right": table["adapt"]["counts_right_learned"] - table[p]["counts_right_learned"],
                   "source": str(PASTES[p]),
                   "note": "the paste of lone pictures at the same case seeds; the lone experts placed their own objects (no layout)"}
               for p in PASTES},
           "network_calls_per_picture": {arm: sums[arm]["settings"]["network_calls_per_picture"] for arm in ARMS},
           "adapt_updates": sums["adapt"].get("updates"),
           "prediction_deciding_nothing": PREDICTION,
           "per_case": [{"count": k, "seed": s, **{f"{n}_contact": reads[n]["touch"][i] for n in reads},
                         **{f"{n}_learned": list(reads[n]["counts"][i]) for n in reads}} for i, (k, s) in enumerate(cs)]}
    strip(folder, cs)
    out["strip"] = str(folder / "strip.png")
    write_new(target, out)
    print(json.dumps({kk: out[kk] for kk in ("table", "line_tests_626", "paired_deciding_nothing", "paste_beside_deciding_nothing",
                                             "adapt_updates")}, indent=1), flush=True)


def strip(folder, cs):
    """The first 6 cases of each count, one row each: the starting weights (red Q_red, blue Q_blue), (a) fixed, (b) adapt, the final
    adapted weights, and the blue-over-red paste. 4x nearest neighbour."""
    import torch
    from PIL import Image, ImageDraw
    scale, gap, label = 4, 4, 14
    cell = rule.SIZE * scale
    finals = {}
    for p in sorted((RUNS / "adapt" / "allocation").glob("count-*/*.pt")):
        d = torch.load(p, map_location="cpu")
        for i, s in enumerate(d["seeds"]):
            finals[(int(p.parent.name.split("-")[1]), int(s))] = d["final"][i].float()
    chosen = [(k, s) for k in COUNTS for s in sorted(x for kk, x in cs if kk == k)[:6]]
    heads = ["start weights", "(a) fixed", "(b) adapt", "final weights", "paste (blue over red)"]
    W = len(heads) * (cell + gap) + gap
    H = label + len(chosen) * (cell + gap + label) + gap
    sheet = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(sheet)
    for j, h in enumerate(heads):
        d.text((gap + j * (cell + gap), 2), h, fill=(0, 0, 0))

    def weights_img(q):
        a = np.zeros((rule.SIZE, rule.SIZE, 3), np.float32)
        a[..., 0], a[..., 2] = q[0].numpy(), q[1].numpy()
        return Image.fromarray((a.clip(0, 1) * 255).round().astype(np.uint8)).resize((cell, cell), Image.NEAREST)

    for i, (k, s) in enumerate(chosen):
        y = label + i * (cell + gap + label)
        d.text((gap, y), f"count {k}, case seed {s}", fill=(0, 0, 0))
        y += label
        tiles = [weights_img(start_weights(k, [s], "cpu")[0].float()),
                 Image.open(picture_path("fixed", k, s)).convert("RGB").resize((cell, cell), Image.NEAREST),
                 Image.open(picture_path("adapt", k, s)).convert("RGB").resize((cell, cell), Image.NEAREST),
                 weights_img(finals[(k, s)]),
                 Image.open(source_path("paste_blue_over_red", k, s)).convert("RGB").resize((cell, cell), Image.NEAREST)]
        for j, tile in enumerate(tiles):
            sheet.paste(tile, (gap + j * (cell + gap), y))
    sheet.save(folder / "strip.png")


# ---------------------------------------------------------------------------------------------------------------------------------------
# the blind sheet: items, build, lists, recheck (D25's, with this design's draw, seeds, rows and leak words)


def drawn_cases():
    rng = random.Random(CASE_DRAW_SEED)
    drawn = rng.sample(cases(), BLIND_CASES)
    return {ADAPT_ROW: sorted(drawn[:BLIND_PER_SIDE]), FIXED_ROW: sorted(drawn[BLIND_PER_SIDE:])}


def cmd_items(args):
    import paper1_cy_blind as cy
    folder = resolve(args.run)
    if (folder / "items.json").exists():
        raise SystemExit(f"{folder / 'items.json'} exists; refusing to overwrite")
    auto = json.loads((RUNS / "auto-read" / "auto-read.json").read_text())
    if auto.get("cases") != 626:
        raise SystemExit("the automatic read is not in place")
    draw = drawn_cases()
    items = []
    for row, cl in draw.items():
        for k, s in cl:
            items.append({"row": row, "sets": [row], "seed": s, "count": k, "side": "touching",
                          "path": str(picture_path(ROW_ARM[row], k, s)), "arm": ROW_ARM[row]})
    ctl = cy.controls()
    dd = cy.ROOT / "paper1-p1dd-blind-626" / "items.json"
    if sorted(c["path"] for c in ctl) != sorted(it["path"] for it in json.loads(dd.read_text())["items"] if it["row"] == cy.CTL):
        raise SystemExit("the 60 controls differ from P1-dd's")
    items += ctl
    missing = [it["path"] for it in items if not Path(it["path"]).is_file()]
    summary = {"items": len(items), **{r: sum(it["row"] == r for it in items) for r in ROWS}, cy.CTL: len(ctl),
               "draw": f"random.Random({CASE_DRAW_SEED}).sample(the 626 in count-then-seed order, {BLIND_CASES}); the first "
                       f"{BLIND_PER_SIDE} drawn show the adapt picture, the rest the fixed picture; no case twice",
               "per_count": {r: {k: sum(kk == k for kk, _ in v) for k in COUNTS} for r, v in draw.items()},
               "missing_files": len(missing), "control": {"source": str(cy.F08_TRUTH), "same_as_p1dd": True,
                                                          "touching": sum(c["truth_touching"] for c in ctl)},
               "sources": {arm: str(RUNS / arm) for arm in ARMS}}
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "items.json").write_text(json.dumps({"set": "evaluation", "summary": summary, "items": items}, indent=1) + "\n")
    print(json.dumps(summary), flush=True)
    if missing:
        raise SystemExit(f"missing, first: {missing[:1]}")


def earlier_seeds(folder):
    """Every seed an earlier sheet recorded: key.json shuffle seeds and the numbers in lists.json 'seeds'."""
    used = {}
    for kp in ROOT.glob("*/key.json"):
        if kp.parent == folder:
            continue
        try:
            v = json.loads(kp.read_text()).get("shuffle_seed")
            if isinstance(v, int):
                used.setdefault(v, []).append(str(kp))
        except (ValueError, AttributeError):
            continue
    for lp in ROOT.glob("*/lists.json"):
        if lp.parent == folder:
            continue
        try:
            for v in (json.loads(lp.read_text()).get("seeds") or {}).values():
                for n in re.findall(r"\d+", str(v)):
                    used.setdefault(int(n), []).append(str(lp))
        except (ValueError, AttributeError):
            continue
    return used


def cmd_build(args):
    import paper1_cy_blind as cy
    import paper1_da_blind as da
    import paper1_sheets as sh
    from PIL import Image
    folder = resolve(args.run)
    sheet, key_path = folder / sh.SHEET_DIR, folder / "key.json"
    if key_path.exists() or (sheet.exists() and any(sheet.iterdir())):
        raise SystemExit(f"{folder} already holds a sheet; never overwrite")
    used = earlier_seeds(folder)
    clash_seeds = {s: used[s] for s in OWN_SEEDS if s in used}
    if clash_seeds:
        raise SystemExit(f"seeds {sorted(clash_seeds)} were used by an earlier sheet: {clash_seeds}")
    items = json.loads((folder / "items.json").read_text())["items"]
    names = [f"{n}.png" for n in sh.neutral_names(len(items), SHUFFLE_SEED)]
    clash = sorted(set(names) & cy.earlier_names(folder))
    if clash:
        raise SystemExit(f"{len(clash)} names repeat an earlier sheet's, first {clash[:3]}")
    order = list(range(len(items)))
    random.Random(SHUFFLE_SEED + 1).shuffle(order)
    sheet.mkdir(parents=True, exist_ok=True)
    key = []
    for name, i in zip(names, order):
        item = items[i]
        pixels = np.asarray(Image.open(item["path"]).convert("RGB"))
        if pixels.shape != (64, 64, 3):
            raise SystemExit(f"{item['path']}: shape {pixels.shape}, expected 64 x 64")
        Image.fromarray(pixels.repeat(da.SCALE, 0).repeat(da.SCALE, 1), "RGB").save(sheet / name)
        key.append({"picture": name, **item})
    key_path.write_text(json.dumps({"rule": "D33: P1-da's brief (P1-cy contact rule and P1-cx count rules); 75 adapt and 75 fixed "
                                            "one-try pictures of 150 distinct cases, and P1-dd's 60 controls", "scale": da.SCALE,
                                    "shuffle_seed": SHUFFLE_SEED, "key": key}, indent=1) + "\n")
    print(json.dumps({"pictures": len(key), "sheet": str(sheet), "key": str(key_path), "size": 64 * da.SCALE,
                      "names_checked_against_earlier_sheets": True, "seeds_1500_to_1504_unused_before": True,
                      "earlier_key_and_lists_files_scanned": len({p for v in used.values() for p in v})}), flush=True)


def leak_patterns(key):
    import paper1_sheets as sh
    pats = sh.leak_patterns(key)
    for s in SOURCE_NAMES + ROWS:
        pats[f"source {s}"] = re.compile(rf"(?<![A-Za-z0-9]){re.escape(s)}(?![A-Za-z0-9])", re.I)
    return pats


def cmd_lists(args):
    import paper1_cy_blind as cy
    import paper1_da_blind as da
    import paper1_sheets as sh
    folder = resolve(args.run)
    sheet, calls = folder / sh.SHEET_DIR, folder / "calls"
    if calls.exists() and any(calls.iterdir()):
        raise SystemExit(f"{calls} is not empty; never overwrite")
    calls.mkdir(exist_ok=True)
    key = json.loads((folder / "key.json").read_text())["key"]
    rng = random.Random(LIST_SEED)
    ctl = sorted(e["picture"] for e in key if e["row"] == cy.CTL)
    main = sorted(e["picture"] for e in key if e["row"] != cy.CTL)
    rng.shuffle(ctl)
    rng.shuffle(main)
    lists = [[] for _ in range(N_LISTS)]
    for j, name in enumerate(ctl + main):
        lists[j % N_LISTS].append(name)
    written = {}
    for n, names in enumerate(lists, 1):
        (calls / f"list-{n:02d}.txt").write_text("\n".join(sorted(names)) + "\n")
        written[f"list-{n:02d}"] = sorted(names)
    orng = random.Random(OVERLAP_SEED)
    om = sorted(orng.sample(sorted(main), math.ceil(len(main) * da.OVERLAP_PERCENT / 100)))
    oc = sorted(orng.sample(sorted(ctl), math.ceil(len(ctl) * da.OVERLAP_PERCENT / 100)))
    hm, hc = -(-len(om) // 2), -(-len(oc) // 2)
    for tag, part in (("o1", om[:hm] + oc[:hc]), ("o2", om[hm:] + oc[hc:])):
        (calls / f"list-{tag}.txt").write_text("\n".join(sorted(part)) + "\n")
        written[f"list-{tag}"] = sorted(part)
    (calls / "reviewer-brief.md").write_text(da.BRIEF.format(folder=folder, root=ROOT))
    sets = {}
    for e in key:
        sets.setdefault(e["row"], []).append({"picture": e["picture"], "seed": e["seed"], "count": e["count"],
                                              **({"truth_touching": e["truth_touching"]} if e["row"] == cy.CTL else {})})
    for v in sets.values():
        v.sort(key=lambda r: (r["count"], r["seed"]))
    (folder / "sets.json").write_text(json.dumps(sets, indent=1) + "\n")
    pats = leak_patterns(key)
    sheet_hits, calls_hits = cy.leak_hits(folder, sh.SHEET_DIR, pats), cy.leak_hits(folder, "calls", pats)
    on_sheet = sorted(p.name for p in sheet.iterdir())
    listed = sorted(x for n, v in written.items() if not n.startswith("list-o") for x in v)
    row_of = {e["picture"]: e["row"] for e in key}
    csv_in_calls = sorted(p.name for p in calls.rglob("*.csv"))
    out = {"lists": {n: {"pictures": len(v), "controls": sum(row_of[x] == cy.CTL for x in v),
                         **{r: sum(row_of[x] == r for x in v) for r in ROWS}} for n, v in written.items()},
           "assignment": written, "pictures_on_sheet": len(on_sheet), "pictures_listed": len(listed),
           "every_picture_once": listed == on_sheet, "sheet_holds_only_png": all(n.endswith(".png") for n in on_sheet),
           "overlap": len(om) + len(oc), "overlap_controls": len(oc), "rows": {k: len(v) for k, v in sets.items()},
           "seeds": {"shuffle": SHUFFLE_SEED, "name_assignment": SHUFFLE_SEED + 1, "overlap": OVERLAP_SEED, "case_draw": CASE_DRAW_SEED,
                     "control": f"{cy.CONTROL_SEED} (P1-cy's draw, reused)", "list": LIST_SEED},
           "leak_patterns": len(pats), "sheet_leak_hit_count": len(sheet_hits), "calls_leak_hit_count": len(calls_hits),
           "sheet_leak_hits": sheet_hits[:20], "calls_leak_hits": calls_hits[:20], "csv_in_calls": csv_in_calls}
    (folder / "lists.json").write_text(json.dumps(out, indent=1) + "\n")
    (folder / "check.json").write_text(json.dumps({k: out[k] for k in ("leak_patterns", "sheet_leak_hit_count", "calls_leak_hit_count",
                                                                       "sheet_leak_hits", "calls_leak_hits", "csv_in_calls")},
                                                  indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "assignment"}), flush=True)
    bad = sheet_hits or calls_hits or csv_in_calls or not out["every_picture_once"] or not out["sheet_holds_only_png"]
    raise SystemExit(1 if bad else 0)


def cmd_recheck(args):
    import paper1_cy_blind as cy
    import paper1_da_blind as da
    import paper1_sheets as sh
    folder = resolve(args.run)
    out_path = folder / "check-recheck.json"
    if out_path.exists():
        raise SystemExit(f"{out_path} exists; refusing to overwrite")
    key = json.loads((folder / "key.json").read_text())["key"]
    assignment = json.loads((folder / "lists.json").read_text())["assignment"]
    pats = leak_patterns(key)
    sheet_hits, calls_hits = cy.leak_hits(folder, sh.SHEET_DIR, pats), cy.leak_hits(folder, "calls", pats)
    on_sheet = sorted(p.name for p in (folder / sh.SHEET_DIR).iterdir())
    listed = sorted(x for n, v in assignment.items() if not n.startswith("list-o") for x in v)
    on_disk = {n: sorted((folder / "calls" / f"{n}.txt").read_text().split()) for n in assignment}
    csv_in_calls = sorted(p.name for p in (folder / "calls").rglob("*.csv"))
    out = {"leak_patterns": len(pats), "source_names": list(SOURCE_NAMES), "sheet_leak_hit_count": len(sheet_hits),
           "calls_leak_hit_count": len(calls_hits), "sheet_leak_hits": sheet_hits[:20], "calls_leak_hits": calls_hits[:20],
           "csv_in_calls": csv_in_calls, "pictures_on_sheet": len(on_sheet), "every_picture_once": listed == on_sheet,
           "list_files_match_lists_json": all(on_disk[n] == sorted(v) for n, v in assignment.items()),
           "brief_is_p1da_brief": (folder / "calls" / "reviewer-brief.md").read_text() == da.BRIEF.format(folder=folder, root=ROOT)}
    out_path.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "source_names"}), flush=True)
    bad = (sheet_hits or calls_hits or csv_in_calls or not out["every_picture_once"] or not out["list_files_match_lists_json"]
           or not out["brief_is_p1da_brief"])
    raise SystemExit(1 if bad else 0)


# ---------------------------------------------------------------------------------------------------------------------------------------
# read (the blind 150, after every reviewer has written its calls)


def cmd_read(args):
    import csv
    import exp_f_blind as eb
    import paper1_cx_blind as cx
    import paper1_cy_blind as cy
    import paper1_da_blind as da
    import paper1_sheets as sh
    folder = resolve(args.run)
    out_path = folder / "blind-read.json"
    if out_path.exists():
        raise SystemExit(f"{out_path} exists; refusing to overwrite")
    fields = da.NUMBERS + da.YESNO
    key = json.loads((folder / "key.json").read_text())["key"]
    assignment = json.loads((folder / "lists.json").read_text())["assignment"]
    by_list, problems = {}, []
    for name, pictures in assignment.items():
        path = folder / "calls" / f"calls-{name}.csv"
        if not path.is_file():
            problems.append(f"{path.name} missing")
            continue
        with open(path, newline="") as f:
            rows = [{"picture": (r.get("picture") or "").strip(), **{k: sh.normalise(r.get(k)) for k in fields}}
                    for r in csv.DictReader(f)]
        got = [r["picture"] for r in rows]
        if sorted(got) != sorted(pictures) or len(set(got)) != len(got):
            problems.append(f"{path.name}: pictures differ from {name}.txt")
        bad = [r["picture"] for r in rows if not (all(r[k] in ("yes", "no") for k in da.YESNO)
                                                   and all(re.fullmatch(r"\d+", r[k] or "") for k in da.NUMBERS))]
        if bad:
            problems.append(f"{path.name}: {len(bad)} malformed calls, first {bad[:3]}")
        by_list[name] = {r["picture"]: r for r in rows if r["picture"] in set(pictures)}
    if problems:
        raise SystemExit("cannot read: " + "; ".join(problems))
    calls = {p: c for n, v in by_list.items() if not n.startswith("list-o") for p, c in v.items()}
    second = {p: c for n, v in by_list.items() if n.startswith("list-o") for p, c in v.items()}
    missing = [e["picture"] for e in key if e["picture"] not in calls]
    if missing:
        raise SystemExit(f"{len(missing)} pictures without a call, first {missing[:3]}")
    yes = lambda c, f: c[f] == "yes"  # noqa: E731
    out = {"sheet": str(folder), "design": DESIGN,
           "call_rule": "list reviewer's call; contact = touching yes; counts right = (red_count, blue_count) == (k, k); overlap calls "
                        "for agreement and their lists' control accuracy only",
           "rows": {}}
    for row in ROWS:
        es = sorted((e for e in key if e["row"] == row), key=lambda e: (e["count"], e["seed"]))
        c = [calls[e["picture"]] for e in es]
        blind = np.array([yes(x, "touching") for x in c], bool)
        pix, learned = pixel_and_counts([e["path"] for e in es])
        pix = np.array(pix, bool)
        kd = [cx.kind(x, e["count"], eb.to_int) for x, e in zip(c, es)]
        lk = kinds(learned, [e["count"] for e in es])
        out["rows"][row] = {"arm": ROW_ARM[row], "pictures": len(es), "blind_contact": int(blind.sum()),
                            "blind_counts_right": kd.count("right"), "too_many": kd.count("too many"), "too_few": kd.count("too few"),
                            "wrong_split": kd.count("wrong split"), "blended": sum(yes(x, "blended") for x in c),
                            "pixel_contact_same_pictures": int(pix.sum()), "learned_counts_right_same_pictures": lk.count("right"),
                            "pixel_yes_blind_yes": int((pix & blind).sum()), "pixel_yes_blind_no": int((pix & ~blind).sum()),
                            "pixel_no_blind_yes": int((~pix & blind).sum()), "pixel_no_blind_no": int((~pix & ~blind).sum()),
                            "pictures_by_count": [sum(e["count"] == k for e in es) for k in COUNTS],
                            "blind_contact_by_count": [int(sum(b for b, e in zip(blind, es) if e["count"] == k)) for k in COUNTS],
                            "blind_counts_right_by_count": [sum(x == "right" for x, e in zip(kd, es) if e["count"] == k) for k in COUNTS]}
    ra, rf = out["rows"][ADAPT_ROW], out["rows"][FIXED_ROW]
    out["line_tests_150"] = {**line_tests(ra["blind_counts_right"], rf["blind_counts_right"], ra["blind_contact"], rf["blind_contact"]),
                             "note": f"{BLIND_PER_SIDE} different cases per side, so these differences carry case-to-case spread the "
                                     f"paired 626 read does not"}
    ap = RUNS / "auto-read" / "auto-read.json"
    if ap.is_file():
        a = json.loads(ap.read_text())
        out["automatic_626"] = {"table": {n: {kk: v[kk] for kk in ("counts_right_learned", "contact_pixel")} for n, v in a["table"].items()},
                                "line_tests_626": a["line_tests_626"], "source": str(ap)}
    ctl = [e for e in key if e["row"] == cy.CTL]
    right = lambda e, c: yes(c, "touching") == e["truth_touching"]  # noqa: E731
    hits = sum(right(e, calls[e["picture"]]) for e in ctl)
    ctl_by_pic = {e["picture"]: e for e in ctl}
    per_list = {}
    for name, pictures in assignment.items():
        here = [ctl_by_pic[p] for p in pictures if p in ctl_by_pic]
        h = sum(right(e, by_list[name][e["picture"]]) for e in here)
        acc = h / len(here) if here else None
        per_list[name] = {"controls": len(here), "right": h, "accuracy": None if acc is None else round(acc, 4),
                          "flagged_below_0_85": acc is not None and acc < da.CONTROL_FLAG}
    out["control"] = {"pictures": len(ctl), "right": hits, "accuracy": round(hits / len(ctl), 4), "interval_exact": cy.interval(hits, len(ctl)),
                      "touching_truth": {"n": sum(e["truth_touching"] for e in ctl),
                                         "called_touching": sum(right(e, calls[e["picture"]]) for e in ctl if e["truth_touching"])},
                      "apart_truth": {"n": sum(not e["truth_touching"] for e in ctl),
                                      "called_apart": sum(right(e, calls[e["picture"]]) for e in ctl if not e["truth_touching"])},
                      "per_list": per_list, "flagged_lists": [n for n, v in per_list.items() if v["flagged_below_0_85"]]}
    both = sorted(p for p in second if p in calls)
    row_of = {e["picture"]: e["row"] for e in key}
    out["overlap_agreement"] = {"pictures": len(both), "same_touching": sum(calls[p]["touching"] == second[p]["touching"] for p in both),
                                "per_row": {r: {"pictures": sum(row_of[p] == r for p in both),
                                                "same_touching": sum(row_of[p] == r and calls[p]["touching"] == second[p]["touching"]
                                                                     for p in both)} for r in ROWS + (cy.CTL,)}}
    out["prediction_deciding_nothing"] = PREDICTION
    write_new(out_path, out)
    print(json.dumps({k: out[k] for k in ("rows", "line_tests_150", "overlap_agreement")}, indent=1), flush=True)
    print(json.dumps({k: out["control"][k] for k in ("right", "accuracy", "interval_exact", "flagged_lists")}), flush=True)


# ---------------------------------------------------------------------------------------------------------------------------------------
# selftest (CPU, no networks): the weight rule's own checks


def cmd_selftest(args):
    import torch
    torch.manual_seed(0)
    q0 = start_weights(2, [20000, 20001], "cpu")
    checks = {"start_sums_to_one": float((q0.sum(1) - 1).abs().max()) < 1e-12,
              "start_floor_after_normalising": float(q0.min()) >= FLOOR / (2 + FLOOR) - 1e-15,
              "start_colours_below_one": bool(((q0[:, 0] + q0[:, 1]) < 1).all())}
    zero = torch.zeros(2, 3, 64, 64, dtype=torch.float64)
    lam, inf, viol = solve_lambda(q0, zero)
    q1 = _alloc(q0, zero, lam)
    checks["zero_utilities_keep_weights"] = bool((q1.float() == q0.float()).all())
    checks["zero_utilities_lambda_zero"] = bool((lam == 0).all())
    d = [torch.randn(2, 3, 64, 64) for _ in range(3)]
    u = utilities(*d)
    checks["utilities_sum_to_one"] = float((u[:, :2].flatten(2).sum(2) - 1).abs().max()) < 1e-9
    lam, inf, viol = solve_lambda(q0, u)
    checks["fairness_met_or_flagged"] = bool(((viol < 1e-6) | inf).all())
    q = _alloc(q0, u, lam)
    share = (q[:, :2] * u[:, :2]).flatten(2).sum(2)
    checks["complementary_slackness"] = bool(((lam == 0) | ((share - FAIR_SHARE).abs() < 1e-6)).all())
    print(json.dumps({"checks": checks, "lambda": lam.tolist(), "share": share.tolist(), "infeasible": inf.tolist()}), flush=True)
    raise SystemExit(0 if all(checks.values()) else 1)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)
    p = sub.add_parser("sample")
    p.add_argument("--run", required=True)
    p.add_argument("--arm", required=True, choices=ARMS)
    p.add_argument("--counts", default="1,2,3")
    p.add_argument("--batch", type=int, default=BATCH)
    for stage in ("identity", "auto", "items", "build", "lists", "recheck", "read", "selftest"):
        sub.add_parser(stage).add_argument("--run", required=stage != "selftest")
    args = ap.parse_args(argv)
    {"identity": cmd_identity, "sample": cmd_sample, "auto": cmd_auto, "items": cmd_items, "build": cmd_build, "lists": cmd_lists,
     "recheck": cmd_recheck, "read": cmd_read, "selftest": cmd_selftest}[args.stage](args)


if __name__ == "__main__":
    main()
