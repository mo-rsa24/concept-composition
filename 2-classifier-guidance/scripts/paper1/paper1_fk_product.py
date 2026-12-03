#!/usr/bin/env python3
"""Paper 1, P1-bj: Feynman-Kac particle weighting toward the exact noised product of the red and blue experts over the empty one.

The target. At every noise level sigma the sampler should hold the exact product of the noised experts,

    p_sigma(x)  proportional to  q_red,sigma(x) q_blue,sigma(x) / q_empty,sigma(x),

whose score is exactly s_red + s_blue - s_empty (s = grad log q = (D(x; sigma) - x) / sigma^2 for each expert's denoiser D). The
plain sum follows that score, but following the product's score does not keep the particles on the product's marginals, because the
product of noised densities is not the noised product. Feynman-Kac correctors (Skreta et al., arXiv 2503.02819, section 3.4 and
Table 1) put the difference into a weight per particle.

The weight. Proposition 3.3 of the paper (beta = 1) gives, for two experts q1 q2 simulated with the summed score,
dw = sigma_t^2 <grad log q1, grad log q2> dt. The same derivation for any product prod_i q_i^beta_i simulated with drift
sigma_t^2 sum_i beta_i grad log q_i gives (worked here from the paper's conversion rules, eqs. 12 and 13; the divergence term
(sum_i beta_i - 1) <grad, f> vanishes because sum_i beta_i = 1 and EDM's drift f is zero)

    g_t(x) = (sigma_t^2 / 2) ( |sum_i beta_i s_i|^2 - sum_i beta_i |s_i|^2 ),

and with beta = (1, 1, -1) for (red, blue, empty) this is

    g_t(x) = sigma_t^2 < s_red - s_empty , s_blue - s_empty >.

The Laplacian terms cancel for the probability-flow ODE as well as for the SDE, so the same g is the weight of the deterministic Heun
sampler; in EDM's variance-exploding form sigma_t^2 dt is the drop in sigma^2 over a step. Per sampler step i, evaluated (Euler,
left point, as the paper's section 4) at the state and noise level of the step's first denoiser call:

    delta log w_i = (t_i^2 - t_(i+1)^2) < D_red - D_empty , D_blue - D_empty > / t_hat_i^4,

the inner product taken over all 3 x 64 x 64 values on the -1 to 1 scale, t_hat_i = t_i without churn. A particle's log weight is the
sum of its increments since the last resampling.

Why the stochastic sampler. The weight is valid for the ODE, but resampling copies particles, and under the deterministic sampler two
copies stay identical forever. The runs therefore use EDM2's stochastic sampler on the same 32-step schedule (edm_sampler in EDM2's
generate_images.py: S_churn, gamma = min(S_churn / 32, sqrt 2 - 1), t_hat = t_i (1 + gamma), fresh noise of variance
t_hat^2 - t_i^2 from the seed's own generator, then the same Heun step from t_hat to t_(i+1)). The paper's EDM2 experiments use
S_churn 10, 40 and 80 at 32 steps; --churn 40 (gamma 0.414 at every step) is the default. The noise-adding half of a churned step
carries weight -(t_hat^2 - t_i^2) g and the denoising half +(t_hat^2 - t_(i+1)^2) g, which sum to the formula above. --churn 0 is
the deterministic Heun sampler.

Particles. N particles per case (--particles, 8); particle j of case s starts from seed s + 1,000,000 j, the same starting noise as
best-of-N try j (paper1_best_sampler.TRY_OFFSET), and draws its churn noise from that seed's generator. After each step, within each
case, the effective sample size 1 / sum w^2 of the normalised weights is read; below --ess (4) the case's particles are resampled
systematically (twisted_smc.sampler.systematic_resample, from Paper 2's code) and their log weights set to 0. No resampling after the
last step. Two final pictures per case: count-<k>/ holds the highest-weight particle (log weights since the last resampling; a tie
takes the lowest slot), pick-draw/count-<k>/ one particle drawn in proportion to those weights (the self-normalised sample; seed +
60,000,000). --equal-weights forces every increment to 0: no resampling, and both picks are slot 0 (the draw is uniform).
--weight-stop sigma adds no weight on steps whose sigma is below it (the paper's active interval, section 4). --steps N runs the same
rho-7 schedule with N steps (layout repair moved to the step nearest the 32-step repair's sigma, held until the step nearest its
hold's end sigma). Every case records its number of distinct starting particles (ancestors) after each step.

The two samplers weighted. --base plain: D = D_red + D_blue - D_empty (paper1_sample.plainsum_denoiser's arithmetic, through
paper1_interaction.combined). --base corrected: B442, the centre-head correction applied twice per step
(paper1_interaction.interaction_denoiser, applications 2) with layout repair at step 14 held 8 steps (paper1_best_sampler.best_heun's
lines, blob counter). The weight is the same product weight in both: it reads only the three experts' guesses inside the denoiser call.
For --base corrected it is not the exact Feynman-Kac weight for that sampler, which would add -(div delta + <s_product, delta>) per
unit of sigma (the correction delta moves particles off the product's score, and its divergence is not computed here); the run uses
the product weight to choose among the corrected sampler's particles. The repair's edit is not weighted either.

The twist (P1-bk). --twist <twist.pt> (paper1_twist_weight.py train) adds a learned log-ratio log psi_t(x_t) to the weights as twisted
sequential Monte Carlo does (twisted_smc.sampler.run_particles): log w starts at log psi at sigma 80 and each step adds
log psi(x_(i+1), t_(i+1)) - log psi(x_i, t_i); the clean picture after the last step is read at sigma t_31 (0.002).
--twist-temperature multiplies it.

Subcommands:
  sample     the particle sampler on split or listed seeds. Writes <run>/count-<k>/<seed>.png (the pick), particles/p-<j>/count-<k>/
             <seed + 1,000,000 j>.png (every slot's final picture), fk-c<k>.jsonl (one row per case: effective sample size and
             increment spread per step, resampling steps, final log weights, the picked slot and the starting particle it descends
             from), summary-c<k>.json (compute per picture, effective sample size per step).
  repick     the weighted-draw pick for a folder sampled before pick-draw existed, from its fk-c<k>.jsonl and particles/.
  summarize  joins a sample folder's summary-c<k>.json files (--folder) into <run>/summary.json.
  toy        the 2-D check: Gaussian experts with closed-form denoisers, the same sampler loop, weighted moments against the true
             product's mean and variance, with and without churn. toy.json.
  best8      B442 best of 8 on the tuning cases from P1-aj's tries 0 to 3 (paper1-p1aj-screen-n4/rows) and a second run of tries 4
             to 7 drawn at seeds moved up by 4,000,000 (one run per count, --more <folder holding c<k>/>), picked by P1-aj's rule
             (first try whose blob count of the step-22 prediction is (k, k), else try 0); first re-derives P1-aj's best of 4 and
             refuses to go on unless it matches P1-aj's picks.json and pick-blob pictures byte for byte.

  python paper1_fk_product.py sample --run paper1-p1bj-plain/rows --base plain --counts 1 --split <split.json> --set tuning --side touching --limit 128
  python paper1_fk_product.py sample --run paper1-p1bj-check/plain-n1 --base plain --particles 1 --equal-weights --churn 0 --seeds 10000-10127 --counts 1
  python paper1_fk_product.py toy --run paper1-p1bj-check/toy
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO))
import paper1_sample as ps  # noqa: E402
import paper1_interaction as pi  # noqa: E402
import paper1_count_read as pcr  # noqa: E402
import paper1_layout_repair as lr  # noqa: E402
import paper1_best_sampler as pbs  # noqa: E402
from poe_repair.experiments.twisted_smc.sampler import systematic_resample, effective_sample_size  # noqa: E402

DEV = ps.DEV
ROOT = ps.PAPER1_ROOT
TRY_OFFSET = pbs.TRY_OFFSET           # particle j of case s starts from seed s + 1,000,000 j, as best-of-N try j
RESAMPLE_SEED_OFFSET = 50_000_000      # the case's resampling generator is seeded seed + this
DRAW_SEED_OFFSET = 60_000_000          # the case's final weighted draw is seeded seed + this
CHURN = 40.0                           # EDM2's S_churn; the paper's EDM2 runs use 10, 40, 80 at 32 steps
SQRT2_1 = float(np.sqrt(2) - 1)
P1AJ = ROOT / "paper1-p1aj-screen-n4" / "rows"

# ---------------------------------------------------------------------------------------------------------------------------------------
# The experts' guesses, read inside the denoiser call. paper1_interaction's denoiser looks expert_guesses up in its own module at call
# time, so wrapping that one name records D_red, D_blue, D_empty of every call without changing any arithmetic.

STASH = {}
_expert_guesses = pi.expert_guesses


def _recording_expert_guesses(nets, x, sigma, labels, labels_blue=None):
    out = _expert_guesses(nets, x, sigma, labels, labels_blue)
    STASH["experts"] = out
    return out


pi.expert_guesses = _recording_expert_guesses


def plain_denoiser(nets, k, n):
    """paper1_sample.plainsum_denoiser's arithmetic ((red + blue - empty).float(), red and blue told k), through the recorder."""
    labels = ps.one_hot(k, n)

    def denoise(x, s, step, second=False):
        d_r, d_b, d_e = pi.expert_guesses(nets, x, s.expand(len(x)), labels)
        return pi.combined(d_r, d_b, d_e)
    return denoise


def product_increment(experts, t_cur, t_next, t_hat):
    """delta log w per row: (t_i^2 - t_(i+1)^2) <D_red - D_empty, D_blue - D_empty> / t_hat^4, in float64."""
    d_r, d_b, d_e = (v.double().flatten(1) for v in experts)
    dot = ((d_r - d_e) * (d_b - d_e)).sum(1)
    t_cur, t_next, t_hat = float(t_cur), float(t_next), float(t_hat)
    return dot * ((t_cur ** 2 - t_next ** 2) / t_hat ** 4)


# ---------------------------------------------------------------------------------------------------------------------------------------
# The particle sampler


class Particles:
    """Bookkeeping for n_cases x N rows (case-major: row c N + j is slot j of case c)."""

    def __init__(self, n_cases, N, device):
        self.n_cases, self.N = n_cases, N
        self.log_w = torch.zeros(n_cases * N, dtype=torch.float64, device=device)
        self.origin = torch.arange(n_cases * N, device=device) % N      # the starting slot each row descends from
        self.ess = [[] for _ in range(n_cases)]
        self.resampled = [[] for _ in range(n_cases)]
        self.inc_std = [[] for _ in range(n_cases)]
        self.twist_std = [[] for _ in range(n_cases)]
        self.ancestors = [[] for _ in range(n_cases)]

    def group(self, c):
        return slice(c * self.N, (c + 1) * self.N)


@torch.no_grad()
def fk_sample(denoise, x, t, N, case_seeds, rnd, args, repair=None, twist=None, sigma_feature=None, equal=False, generators=None,
              experts_of=None):
    """The particle sampler. x (n_cases N, ...) at sigma t[0]; rnd: a generator object with randn_like (EDM2's per-seed generator);
    denoise(x, sigma, step, second) -> D; experts_of() -> (D_red, D_blue, D_empty) of the last call. repair: None or a dict holding
    paper1_best_sampler.best_heun's repair inputs. twist: None or f(x, sigma) -> log psi per row. Returns x, Particles, records."""
    n = len(x)
    n_cases = len(case_seeds)
    P = Particles(n_cases, N, x.device)
    churn = args.churn
    gamma = min(churn / ps.STEPS, SQRT2_1) if churn > 0 else 0.0
    steps = pbs.parse_steps(repair["steps"]) if repair else []
    records = [{"evaluations": 2 * ps.STEPS - 1, "repaired": False, "repairs": []} for _ in range(n)]
    hold_t = hold_m = None
    hold_from, hold_to = [-1] * n, [-1] * n
    lp_prev = None
    if twist is not None:
        lp_prev = twist(x, t[0]).double()
        P.log_w = P.log_w + lp_prev

    def held(d, i):
        active = [j for j in range(n) if hold_from[j] <= i < hold_to[j]]
        if not active:
            return d
        d = d.clone()
        d[active] = d[active] + hold_m[active] * (hold_t[active] - d[active])
        return d

    for i in range(ps.STEPS):
        t_cur, t_next = t[i], t[i + 1]
        if churn > 0:
            t_hat = t_cur + gamma * t_cur
            x_hat = x + (t_hat ** 2 - t_cur ** 2).sqrt() * rnd.randn_like(x)
        else:
            t_hat, x_hat = t_cur, x
        d = denoise(x_hat, t_hat, i, False)
        inc = product_increment(experts_of(), t_cur, t_next, t_hat)
        if i in steps:                                         # paper1_best_sampler.best_heun's repair lines, one repair step
            tt = t
            if churn > 0:
                tt = t.clone()
                tt[i] = t_hat
            d0 = held(d, i)
            preview, extra = lr.look_ahead(denoise, x_hat, d0, tt, i, repair["preview_steps"])
            p01 = lr.to01(repair["encoder"], preview)
            edits, masks, chosen = d0.clone(), [], []
            for j in range(n):
                out, edited, rec = lr.plan_repair(p01[j], preview[j].cpu(), d0[j].cpu(), repair["k"], repair["empty01"],
                                                  repair["empty_model"], repair["prior"], True)
                records[j]["evaluations"] += extra
                records[j]["repairs"].append({"step": i, **rec})
                if rec["repaired"]:
                    edits[j] = out.to(d.device)
                    masks.append(torch.from_numpy(edited).to(d.device))
                    chosen.append(j)
            if chosen:
                idx = chosen
                x_hat = x_hat.clone()
                x_hat[idx] = x_hat[idx] + 1.0 * (edits[idx] - d[idx])
                d_again = denoise(x_hat, t_hat, i, False)
                if hold_t is None:
                    hold_t, hold_m = torch.zeros_like(d), torch.zeros((n, 1, 64, 64), device=d.device)
                for j, m in zip(idx, masks):
                    records[j]["repaired"] = True
                    records[j]["evaluations"] += 1
                    still = hold_from[j] <= i < hold_to[j]
                    new_m = m[None].float()
                    hold_m[j] = torch.maximum(hold_m[j], new_m) if still else new_m
                    hold_t[j] = edits[j]
                    hold_from[j], hold_to[j] = i, i + repair["hold"]
                d = d.clone()
                d[idx] = d_again[idx]
        d = held(d, i)
        d_cur = (x_hat - d) / t_hat
        x_next = x_hat + (t_next - t_hat) * d_cur
        if i < ps.STEPS - 1:
            d_eval = held(denoise(x_next, t_next, i, True), i)
            x_next = x_hat + (t_next - t_hat) * 0.5 * (d_cur + (x_next - d_eval) / t_next)
        x = x_next
        if equal or float(t_cur) < getattr(args, "weight_stop", 0.0):
            inc = torch.zeros_like(inc)
        P.log_w = P.log_w + inc
        tw_inc = None
        if twist is not None:
            lp_new = twist(x, t_next if i < ps.STEPS - 1 else t[ps.STEPS - 1]).double()
            tw_inc = lp_new - lp_prev
            lp_prev = lp_new
            if not equal:
                P.log_w = P.log_w + tw_inc
        for c in range(n_cases):
            g = P.group(c)
            P.inc_std[c].append(float(inc[g].std(unbiased=False)) if N > 1 else 0.0)
            if tw_inc is not None:
                P.twist_std[c].append(float(tw_inc[g].std(unbiased=False)) if N > 1 else 0.0)
            ess = effective_sample_size(P.log_w[g])
            P.ess[c].append(round(ess, 4))
            if N > 1 and ess < args.ess and i < ps.STEPS - 1:
                idx = systematic_resample(P.log_w[g], generators[c]).to(x.device) + c * N
                rows = torch.arange(c * N, (c + 1) * N, device=x.device)
                x[rows] = x[idx]
                P.origin[rows] = P.origin[idx]
                if lp_prev is not None:
                    lp_prev[rows] = lp_prev[idx]
                if hold_t is not None:
                    hold_t[rows] = hold_t[idx]
                    hold_m[rows] = hold_m[idx]
                src = idx.tolist()
                hf, ht = [hold_from[s] for s in src], [hold_to[s] for s in src]
                for r, a, b in zip(rows.tolist(), hf, ht):
                    hold_from[r], hold_to[r] = a, b
                P.log_w[g] = 0.0
                P.resampled[c].append(i)
            P.ancestors[c].append(len(set(P.origin[g].tolist())))
    return x, P, records


# ---------------------------------------------------------------------------------------------------------------------------------------
# sample


def weighted_draw(log_w, seed):
    """One slot drawn in proportion to exp(log_w) (the case's weights since its last resampling), from its own generator."""
    p = torch.softmax(torch.as_tensor(log_w, dtype=torch.float64).cpu(), 0)
    return int(torch.multinomial(p, 1, generator=torch.Generator().manual_seed(int(seed) + DRAW_SEED_OFFSET)))


def cmd_repick(args):
    """For a sample folder drawn before pick-draw existed: the weighted-draw pick from its fk-c<k>.jsonl final log weights (rounded to
    4 decimals there) and its particles/ pictures, into <run>/count-<k>/, with the slots in repick.json."""
    import shutil
    src, out = Path(args.folder), ps.run_dir(args)
    rows = []
    for k in ps.parse_counts(args.counts):
        (out / f"count-{k}").mkdir(parents=True, exist_ok=True)
        for line in (src / f"fk-c{k}.jsonl").read_text().splitlines():
            r = json.loads(line)
            N = len(r["final_log_w"])
            j = weighted_draw(r["final_log_w"], r["seed"]) if N > 1 else 0
            f = (src / "particles" / f"p-{j}" / f"count-{k}" / f"{r['seed'] + TRY_OFFSET * j:06d}.png") if N > 1 else \
                (src / f"count-{k}" / f"{r['seed']:06d}.png")
            shutil.copyfile(f, out / f"count-{k}" / f"{r['seed']:06d}.png")
            rows.append({"seed": r["seed"], "count": k, "drawn_slot": j, "drawn_origin": r["origins"][j], "max_slot": r["picked_slot"],
                         "same_as_max": j == r["picked_slot"], "ancestors_at_end": len(set(r["origins"]))})
    res = {"folder": str(src), "cases": len(rows), "drawn_equals_max": sum(r["same_as_max"] for r in rows),
           "cases_with_one_ancestor_at_end": sum(1 for r in rows if r["ancestors_at_end"] == 1),
           "ancestors_at_end_mean": round(float(np.mean([r["ancestors_at_end"] for r in rows])), 3), "rows": rows}
    (out / "repick.json").write_text(json.dumps(res) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k != "rows"}))


def cmd_sample(args):
    if args.particles < 1 or args.batch % args.particles:
        raise SystemExit("--particles 1 or more, dividing --batch")
    folder = ps.run_dir(args)
    t32 = ps.sigmas()
    step_map = None
    if args.steps != ps.STEPS:
        ps.STEPS = args.steps              # the same rho-7 schedule with more steps; churn gamma = S_churn / steps as in EDM2
        tn = ps.sigmas()
        r32 = [int(v) for v in str(args.repair_steps).split(",") if int(v) >= 0]
        if r32:
            if len(r32) != 1:
                raise SystemExit("--steps other than 32 maps one repair step only")
            r_new = int((tn[:ps.STEPS] - t32[r32[0]]).abs().argmin())
            end = int((tn[:ps.STEPS] - t32[r32[0] + args.hold]).abs().argmin())
            step_map = {"repair_step_32": r32[0], "repair_sigma": round(float(t32[r32[0]]), 4), "repair_step": r_new,
                        "repair_sigma_mapped": round(float(tn[r_new]), 4), "hold_32": args.hold, "hold": end - r_new,
                        "hold_end_sigma": round(float(t32[r32[0] + args.hold]), 4), "hold_end_sigma_mapped": round(float(tn[end]), 4)}
            args.repair_steps, args.hold = str(r_new), end - r_new
    nets, encoder = ps.load_three(args)
    N = args.particles
    if args.base == "corrected":
        model, ck = pi.load_interaction(args.checkpoint)
        make = lambda k, n: pi.interaction_denoiser(nets, model, k, n, applications=lr.APPLICATIONS)   # noqa: E731
        loaded = {"checkpoint": str(args.checkpoint), "checkpoint_update": ck.get("update"), "applications": lr.APPLICATIONS}
    else:
        make = lambda k, n: plain_denoiser(nets, k, n)   # noqa: E731
        loaded = {}
    twist, twist_rec = None, None
    if args.twist:
        import paper1_twist_weight as ptw
        head, twist_rec = ptw.load_twist(args.twist)
    repair = None
    if args.base == "corrected" and pbs.parse_steps(args.repair_steps):
        empty01 = ps.load_mean_empty(args.mean_empty)
        empty_model = ((empty01 * 255.0 - 128.0) / 127.5).permute(2, 0, 1).contiguous()
        prior, _ = lr.centre_prior(args.prior_split, empty01)
        repair = {"steps": args.repair_steps, "hold": args.hold, "preview_steps": args.preview_steps, "encoder": encoder,
                  "empty01": empty01, "empty_model": empty_model, "prior": prior}
    t = ps.sigmas()
    per_batch = args.batch // N
    counts = ps.parse_counts(args.counts)
    for k in counts:
        begin = time.time()
        rows_out, ess_steps, inc_steps, tw_steps, resample_steps, evals = [], [], [], [], [0] * ps.STEPS, []
        (folder / f"fk-c{k}.jsonl").unlink(missing_ok=True)
        for batch in ps.batches(ps.seeds_for(args, k), per_batch):
            seeds = [s + TRY_OFFSET * j for s in batch for j in range(N)]
            x, rnd = ps.starting_noise(seeds)
            denoise = make(k, len(seeds))
            if repair:
                repair["k"] = k
            tw = None
            if twist_rec is not None:
                cond = ptw.count_cond(k, len(seeds))
                tw = lambda z, s: ptw.log_psi(head, z, s, cond) * args.twist_temperature   # noqa: E731
            gens = [torch.Generator().manual_seed(int(s) + RESAMPLE_SEED_OFFSET) for s in batch]
            x, P, recs = fk_sample(denoise, x, t, N, batch, rnd, args, repair=repair, twist=tw, equal=args.equal_weights,
                                   generators=gens, experts_of=lambda: STASH["experts"])
            pics = ps.to_uint8(encoder, x)
            lw = P.log_w.view(len(batch), N)
            pick = lw.argmax(1).tolist() if not args.equal_weights else [0] * len(batch)
            ps.save(np.stack([pics[c * N + pick[c]] for c in range(len(batch))]), folder / f"count-{k}", batch)
            draw = [weighted_draw(lw[c], s) for c, s in enumerate(batch)]
            ps.save(np.stack([pics[c * N + draw[c]] for c in range(len(batch))]), folder / "pick-draw" / f"count-{k}", batch)
            if N > 1:
                for j in range(N):
                    ps.save(pics[j::N], folder / "particles" / f"p-{j}" / f"count-{k}", [s + TRY_OFFSET * j for s in batch])
            with open(folder / f"fk-c{k}.jsonl", "a") as f:
                for c, s in enumerate(batch):
                    g = P.group(c)
                    row = {"seed": int(s), "count": k, "ess": P.ess[c], "resampled_at": P.resampled[c],
                           "increment_std": [float(f"{v:.4g}") for v in P.inc_std[c]],
                           "final_log_w": [round(float(v), 4) for v in lw[c]], "picked_slot": pick[c],
                           "picked_origin": int(P.origin[c * N + pick[c]]), "origins": P.origin[g].tolist(),
                           "drawn_slot": draw[c], "drawn_origin": int(P.origin[c * N + draw[c]]), "ancestors": P.ancestors[c],
                           "evaluations": int(sum(recs[r]["evaluations"] for r in range(c * N, (c + 1) * N))),
                           "repaired_slots": [int(recs[r]["repaired"]) for r in range(c * N, (c + 1) * N)]}
                    if P.twist_std[c]:
                        row["twist_increment_std"] = [float(f"{v:.4g}") for v in P.twist_std[c]]
                    f.write(json.dumps(row) + "\n")
                    rows_out.append(row)
                    ess_steps.append(P.ess[c])
                    inc_steps.append(P.inc_std[c])
                    if P.twist_std[c]:
                        tw_steps.append(P.twist_std[c])
                    for st in P.resampled[c]:
                        resample_steps[st] += 1
                    evals.append(row["evaluations"])
        seconds = time.time() - begin
        cases = len(rows_out)
        summary = {"stage": "p1bj-fk-product", "base": args.base, **loaded, "count": k, "cases": cases, "particles": N,
                   "ess_threshold": args.ess, "churn": args.churn,
                   "gamma": min(args.churn / ps.STEPS, SQRT2_1) if args.churn > 0 else 0.0,
                   "equal_weights": args.equal_weights, "repair_steps": pbs.parse_steps(args.repair_steps) if repair else [],
                   "hold": args.hold if repair else None, "twist": args.twist, "twist_temperature": args.twist_temperature if args.twist else None,
                   "twist_record": twist_rec,
                   "weight": "delta log w_i = (t_i^2 - t_(i+1)^2) <D_red - D_empty, D_blue - D_empty> / t_hat_i^4",
                   "pick": "highest log weight since the last resampling (slot 0 under --equal-weights)",
                   "sigmas": [round(float(v), 5) for v in t[:ps.STEPS]],
                   "ess_mean_per_step": [round(float(np.mean([e[i] for e in ess_steps])), 3) for i in range(ps.STEPS)],
                   "ess_median_per_step": [round(float(np.median([e[i] for e in ess_steps])), 3) for i in range(ps.STEPS)],
                   "cases_resampled_per_step": resample_steps,
                   "resamplings_per_case_mean": round(float(np.mean([len(r["resampled_at"]) for r in rows_out])), 3),
                   "increment_std_median_per_step": [float(f"{np.median([e[i] for e in inc_steps]):.4g}") for i in range(ps.STEPS)],
                   "twist_increment_std_median_per_step": [float(f"{np.median([e[i] for e in tw_steps]):.4g}")
                                                           for i in range(ps.STEPS)] if tw_steps else None,
                   "picked_slot_histogram": {str(j): sum(1 for r in rows_out if r["picked_slot"] == j) for j in range(N)},
                   "picked_origin_histogram": {str(j): sum(1 for r in rows_out if r["picked_origin"] == j) for j in range(N)},
                   "ancestors_mean_per_step": [round(float(np.mean([r["ancestors"][i] for r in rows_out])), 3) for i in range(ps.STEPS)],
                   "cases_with_one_ancestor_at_end": sum(1 for r in rows_out if r["ancestors"][-1] == 1),
                   "weight_stop": args.weight_stop, "steps": ps.STEPS, "step_map": step_map,
                   "picks": "count-<k>/: highest log weight since the last resampling; pick-draw/count-<k>/: one draw in proportion "
                            "to those weights (generator seed + 60,000,000)",
                   "drawn_origin_histogram": {str(j): sum(1 for r in rows_out if r["drawn_origin"] == j) for j in range(N)},
                   "distinct_origins_at_end_mean": round(float(np.mean([len(set(r["origins"])) for r in rows_out])), 3),
                   "evaluations_per_picture": round(float(np.mean(evals)), 3),
                   "evaluations_per_particle": round(float(np.mean(evals)) / N, 3),
                   "seconds": round(seconds, 1), "seconds_per_picture": round(seconds / max(1, cases), 4),
                   "seed_choice": {"seeds": args.seeds, "split": args.split, "set": args.set, "side": args.side, "limit": args.limit},
                   "device": ps.device_name()}
        (folder / f"summary-c{k}.json").write_text(json.dumps(summary, indent=1) + "\n")
        print(json.dumps({kk: v for kk, v in summary.items() if kk not in ("sigmas", "twist_record")}), flush=True)


def cmd_summarize(args):
    folder = ps.run_dir(args)
    src = Path(args.folder) if args.folder else folder
    parts = [json.loads((src / f"summary-c{k}.json").read_text()) for k in ps.parse_counts(args.counts)]
    cases = sum(p["cases"] for p in parts)
    out = {"stage": "p1bj-fk-product-summary", "folder": str(src), "parts": {f"count-{p['count']}": p for p in parts}, "cases": cases,
           "evaluations_per_picture": round(sum(p["evaluations_per_picture"] * p["cases"] for p in parts) / cases, 3),
           "seconds_per_picture": round(sum(p["seconds"] for p in parts) / cases, 4),
           "ess_mean_per_step": [round(sum(p["ess_mean_per_step"][i] * p["cases"] for p in parts) / cases, 3) for i in range(ps.STEPS)],
           "cases_resampled_per_step": [sum(p["cases_resampled_per_step"][i] for p in parts) for i in range(ps.STEPS)],
           "devices": sorted({p["device"] for p in parts})}
    (folder / "summary.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "parts"}, indent=1))


# ---------------------------------------------------------------------------------------------------------------------------------------
# toy: Gaussian experts with closed-form denoisers through the same loop

TOY = {"red": ([1.0, 0.0], 0.5), "blue": ([0.0, 1.0], 0.7), "empty": ([0.0, 0.0], 1.5)}   # mean, standard deviation per dimension


class ToyRandom:
    def __init__(self, seed, device):
        self.gen = torch.Generator(device=device).manual_seed(seed)

    def randn_like(self, x):
        return torch.randn(x.shape, generator=self.gen, device=x.device, dtype=x.dtype)


def cmd_toy(args):
    folder = ps.run_dir(args)
    dev = torch.device("cpu")
    mu = {k: torch.tensor(v[0], dtype=torch.float64) for k, v in TOY.items()}
    sd = {k: v[1] for k, v in TOY.items()}
    prec = 1 / sd["red"] ** 2 + 1 / sd["blue"] ** 2 - 1 / sd["empty"] ** 2
    true_var = 1 / prec
    true_mean = true_var * (mu["red"] / sd["red"] ** 2 + mu["blue"] / sd["blue"] ** 2 - mu["empty"] / sd["empty"] ** 2)
    stash = {}

    def denoise(x, s, step, second=False):
        s = float(s)
        out = [mu[c] + sd[c] ** 2 / (sd[c] ** 2 + s * s) * (x - mu[c]) for c in ("red", "blue", "empty")]
        stash["experts"] = out
        return out[0] + out[1] - out[2]

    res = {"experts": {k: {"mean": v[0], "sd": v[1]} for k, v in TOY.items()},
           "true_product": {"mean": true_mean.tolist(), "variance_per_dim": true_var}}
    base_steps = ps.STEPS
    for steps in [int(v) for v in args.steps.split(",")]:
      ps.STEPS = steps                     # the same rho-7 schedule with more steps, to separate discretisation error from the weight
      t = ps.sigmas(dev).double()
      runs = (("groups-of-8", 8, args.cases), ("one-group", args.big, 1)) if steps == base_steps else (("one-group", args.big, 1),)
      for churn in (0.0, CHURN):          # EDM2 divides S_churn by the step count itself
        for name, N, cases in runs:
            for equal in (True, False):
                a = argparse.Namespace(churn=churn, ess=args.ess if N == 8 else N / 2)
                gen = torch.Generator(device=dev).manual_seed(args.seed)
                x = torch.randn((cases * N, 2), generator=gen, dtype=torch.float64) * t[0]
                gens = [torch.Generator().manual_seed(args.seed + 1 + c) for c in range(cases)]
                x, P, _ = fk_sample(denoise, x, t, N, list(range(cases)), ToyRandom(args.seed + 7, dev), a, equal=equal,
                                    generators=gens, experts_of=lambda: stash["experts"])
                w = torch.softmax(P.log_w.view(cases, N), 1).reshape(-1) / cases   # self-normalised within each case, cases pooled
                m = (w[:, None] * x).sum(0)
                v = (w[:, None] * (x - m) ** 2).sum(0)
                ess = np.array([e for e in P.ess])
                res[f"steps-{steps}/churn-{int(churn)}/{name}/{'equal' if equal else 'weighted'}"] = {
                    "particles": N, "cases": cases, "mean": [round(float(q), 4) for q in m],
                    "variance_per_dim": [round(float(q), 4) for q in v],
                    "mean_error": [round(float(q), 4) for q in m - true_mean],
                    "variance_ratio": [round(float(q / true_var), 4) for q in v],
                    "ess_mean_at_quarter_points": [round(float(ess[:, i].mean()), 3) for i in (0, steps // 4, steps // 2, 3 * steps // 4, steps - 1)],
                    "resamplings_per_case": round(float(np.mean([len(r) for r in P.resampled])), 2)}
    ps.STEPS = base_steps
    (folder / "toy.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


# ---------------------------------------------------------------------------------------------------------------------------------------
# best8: B442 best of 8 on the tuning cases


def _records(path, start, offset):
    out = {}
    for line in Path(path).read_text().splitlines():
        r = json.loads(line)
        j = r["try"] + start
        base = r["base_seed"] - offset
        if r["seed"] != base + TRY_OFFSET * j:
            raise SystemExit(f"{path}: seed {r['seed']} is not base {base} + {TRY_OFFSET} x try {j}")
        out[(r["count"], base, j)] = r | {"local_try": r["try"], "file": str(Path(path).parent)}
    return out


def cmd_best8(args):
    import shutil
    out = Path(args.root) / args.run
    first = Path(args.first)
    recs = _records(first / "repairs.jsonl", 0, 0)
    for k in ps.parse_counts(args.counts):
        recs |= _records(Path(args.more) / f"c{k}" / "repairs.jsonl", 4, 4 * TRY_OFFSET)
    logged = {(p["count"], p["seed"]): p["try"] for p in json.loads((first / "picks.json").read_text()) if p["counter"] == "blob"}
    check, picks, hist = {}, [], {}
    for k in ps.parse_counts(args.counts):
        seeds = ps.seeds_for(args, k)
        missing = [(s, j) for s in seeds for j in range(8) if (k, s, j) not in recs]
        if missing:
            raise SystemExit(f"count {k}: {len(missing)} (seed, try) missing, first {missing[:3]}")

        def pick(s, tries):
            return next((j for j in range(tries) if tuple(recs[(k, s, j)]["pick_read"]["blob"]) == (k, k)), 0)

        def pic(s, j):
            r = recs[(k, s, j)]
            return Path(r["file"]) / "tries" / f"try-{r['local_try']}" / f"count-{k}" / f"{r['seed']:06d}.png"
        own = {s: pick(s, 4) for s in seeds}
        differ = [s for s in seeds if own[s] != logged[(k, s)]]
        bytes_differ = [s for s in seeds if pic(s, own[s]).read_bytes() != (first / "pick-blob" / f"count-{k}" / f"{s:06d}.png").read_bytes()]
        check[f"count-{k}"] = {"cases": len(seeds), "pick_differs": len(differ), "picture_differs": len(bytes_differ)}
        if differ or bytes_differ:
            raise SystemExit(f"count {k}: re-derived best of 4 differs from P1-aj's ({check[f'count-{k}']})")
        (out / f"count-{k}").mkdir(parents=True, exist_ok=True)
        for s in seeds:
            j = pick(s, 8)
            shutil.copyfile(pic(s, j), out / f"count-{k}" / f"{s:06d}.png")
            picks.append({"seed": s, "count": k, "try": j})
            hist[str(j)] = hist.get(str(j), 0) + 1
    ev = [r["evaluations"] for r in recs.values()]
    summary = {"stage": "p1bj-b442-best8", "first": str(first), "more": args.more, "tries": 8, "pick_step": pbs.PICK_STEP,
               "pick_rule": "first try whose blob (red, blue) count of the step-22 clean-picture prediction is (k, k); try 0 when none",
               "check_best_of_4_against_p1aj": check, "pick_try_histogram": hist, "cases": len(picks),
               "evaluations_per_try_mean": round(float(np.mean(ev)), 3), "evaluations_per_picture": round(8 * float(np.mean(ev)), 3)}
    (out / "picks.json").write_text(json.dumps(picks) + "\n")
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


# ---------------------------------------------------------------------------------------------------------------------------------------


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)
    p = sub.add_parser("sample")
    p.add_argument("--run", required=True)
    p.add_argument("--root", default=str(ROOT))
    p.add_argument("--base", choices=["plain", "corrected"], required=True)
    p.add_argument("--red-net", default=str(ps.RED_NET))
    p.add_argument("--blue-net", default=str(ps.BLUE_NET))
    p.add_argument("--empty-net", default=str(ps.EMPTY_NET))
    p.add_argument("--edm2", default=str(ps.EDM2_DIR))
    p.add_argument("--checkpoint", default=str(pbs.B442_CHECKPOINT))
    p.add_argument("--batch", type=int, default=ps.BATCH, help="rows per batch: cases x particles")
    p.add_argument("--particles", type=int, default=8)
    p.add_argument("--ess", type=float, default=4.0, help="resample a case when its effective sample size falls below this")
    p.add_argument("--churn", type=float, default=CHURN, help="EDM2's S_churn; 0 is the deterministic Heun sampler")
    p.add_argument("--equal-weights", action="store_true")
    p.add_argument("--weight-stop", type=float, default=0.0, help="add no weight on steps whose sigma is below this (0: every step)")
    p.add_argument("--steps", type=int, default=32, help="sampler steps on the same rho-7 schedule; the repair step and hold are mapped by sigma")
    p.add_argument("--twist", help="a paper1_twist_weight.py twist.pt whose log-odds are added to the weights")
    p.add_argument("--twist-temperature", type=float, default=1.0)
    p.add_argument("--counts", default="1,2,3")
    p.add_argument("--seeds")
    p.add_argument("--split")
    p.add_argument("--set", choices=ps.SEED_SETS)
    p.add_argument("--side", choices=["touching", "apart"], default="touching")
    p.add_argument("--limit", type=int)
    p.add_argument("--repair-steps", default=str(lr.REPAIR_STEP), help="for --base corrected (B442: 14); -1 for none")
    p.add_argument("--hold", type=int, default=8)
    p.add_argument("--preview-steps", type=int, default=lr.PREVIEW_STEPS)
    p.add_argument("--mean-empty", default=str(pcr.MEAN_EMPTY))
    p.add_argument("--prior-split", default=str(lr.SPLIT))
    p = sub.add_parser("summarize")
    p.add_argument("--run", required=True, help="where summary.json goes")
    p.add_argument("--root", default=str(ROOT))
    p.add_argument("--folder", help="the sample folder holding summary-c<k>.json (default: the run folder)")
    p.add_argument("--counts", default="1,2,3")
    p = sub.add_parser("toy")
    p.add_argument("--run", required=True)
    p.add_argument("--root", default=str(ROOT))
    p.add_argument("--cases", type=int, default=4096, help="cases of 8 particles")
    p.add_argument("--big", type=int, default=20000, help="particles in the one-group run")
    p.add_argument("--ess", type=float, default=4.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", default="32,256", help="schedules to run; only the 32-step one runs the groups of 8")
    p = sub.add_parser("repick")
    p.add_argument("--run", required=True)
    p.add_argument("--root", default=str(ROOT))
    p.add_argument("--folder", required=True, help="a sample folder with fk-c<k>.jsonl and particles/")
    p.add_argument("--counts", default="1,2,3")
    p = sub.add_parser("best8")
    p.add_argument("--run", required=True)
    p.add_argument("--root", default=str(ROOT))
    p.add_argument("--first", default=str(P1AJ))
    p.add_argument("--more", required=True, help="the folder holding c<k>/ runs of tries 4 to 7 at seeds + 4,000,000")
    p.add_argument("--counts", default="1,2,3")
    p.add_argument("--seeds")
    p.add_argument("--split")
    p.add_argument("--set", choices=ps.SEED_SETS)
    p.add_argument("--side", choices=["touching", "apart"], default="touching")
    p.add_argument("--limit", type=int)
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    {"sample": cmd_sample, "summarize": cmd_summarize, "toy": cmd_toy, "best8": cmd_best8, "repick": cmd_repick}[args.stage](args)


if __name__ == "__main__":
    main()
