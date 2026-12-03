#!/usr/bin/env python3
"""EXP-A-03 (Paper 1 investigation, master register draft, commit 85829943): the expert-only interaction diagnostic C_u on CLEVR.
Where and at which noise levels do the red and blue experts' departures from the empty expert align, and does the trained correction
act where they do?

The quantity (MATH-09). At each sampler step's first denoiser call, at noise level t_hat:
    a = D_red - D_empty,  b = D_blue - D_empty       (the three experts' clean-picture guesses, 3 x 64 x 64, -1 to 1 scale)
    C_u = <a, b> / t_hat^4                            (the inner product of the score differences)
    per-pixel map  m_p = sum over channels of a_p b_p (C_u = sum_p m_p / t_hat^4)
    cosine = <a, b> / (|a| |b|)
paper1_fk_product.py already computes <a, b> inside product_increment; this file wraps that function (and the sampler loop and the
resampler) to record these, without changing any arithmetic, so the run's pictures and weights are paper1_fk_product's own. This is
the register's "--dump-cu flag", kept in a new file.

Runs (the row's training_and_sampling_settings): paper1_fk_product.py sample, 8 particles, churn 40, 32 steps,
  --base plain --equal-weights     the plain sum, equal weights (no resampling): C_u under the plain-sum proposal
  --base corrected                 B442's corrected sum (centre head twice per step, layout repair at step 14 held 8), weighted and
                                   resampled as P1-bj (b): C_u under an approximation of the product's path
each on two case types:
  touching  128 of the 384 tuning touching screen cases (the first 128 per count, P1-bj's cases). The row holds counts controlled,
            and the apart tuning cases are 118, 18 and 3 at counts 1, 2, 3, so the 128 keep the apart set's count shares
            (paper1_subset_pack.shares: 109, 16, 3), each count's first in seed order
  apart     every apart tuning case (118, 18, 3). The 626 evaluation cases are not read.
Particles start from seed + 1,000,000 j, the resampler from seed + 50,000,000 and the final draw from seed + 60,000,000, as P1-bj.

What is recorded per step and particle: C_u, |a|, |b|, the cosine; for --base corrected the Pearson correlation over the 4,096 pixels
between m_p and |correction|_p (the correction = the corrected denoiser's output minus D_red + D_blue - D_empty, summed |.| over
channels); and the per-pixel maps m of every step for every final particle, carried through every resampling (a resampled row takes
its parent's history), so each map is read against the particle's own final picture:
  contact band  pixels within 3 pixels (7 by 7) of both the final picture's red pixels and its blue pixels (paper1_sample.colour_masks
                against the mean empty scene)
  band mass     sum of |m_p| over the band / sum of |m_p| over the picture, per particle and step (0 when the band is empty)
Example maps (the first 4 cases of each run, slot 0's lineage, every step) are kept for the sheet.

The read (cu.json), fixed here before any run:
  spread        at each step, the standard deviation of C_u pooled over every particle of every case of a case type (the row's
                "spread of C_u across particles and cases"); secondary: the median over cases of the standard deviation across a
                case's 8 particles (MATH-09's within-case spread)
  ratio         spread(touching) / spread(apart) per step, with a 95% bootstrap interval over cases (2,000 resamples of cases within
                each type, numpy default_rng(BOOT_SEED)); per-step medians of |C_u|, cosine and band mass with 95% bootstrap intervals
  criteria      the row's numbers are reported against its own thresholds: success needs the ratio above 3 at three or more of steps
                14 to 20 and contact-band mass above 0.5; failure is the ratio below 1.5 at every step 14 to 20; inconclusive between
                1.5 and 3, or when the toy controls fail (then nothing on CLEVR is read). The band mass reported for the criterion is
                the median over the touching particles at each of steps 14 to 20.

Toy controls (subcommand toy, CPU), through the same sampler loop (paper1_fk_product.fk_sample), the same recording function and
the same pooled spread: the 8 by 8 squares toys of paper1_gap_toys (MATH-16), exact denoisers, 64 cases of 8 particles, equal
weights, churn 40, 32 steps.
  negative  P0a, orthogonal colours (theta 90, s 0.05; gap 1e-16): C_u spread must read zero: TOY_BARS["negative_max_spread"]
  positive  P2, orthogonal colours with shadows (theta 90, s 0.05, shadow 0.5; gap 0.152): spread must read above
            TOY_BARS["positive_min_spread"] at some step
Both bars are written here before the toys run.

Subcommands:
  sample   one GPU run: --base, --case-type, --counts; writes <run>/cu-c<k>.npz (per-step per-particle scalars and band masses),
           <run>/cu-maps-c<k>.npz (example maps) beside paper1_fk_product's own outputs
  toy      the two toy controls: toy.json
  read     joins the four runs and the toys into cu.json and the per-step map sheet cu-maps.png

  python a03_cu_diagnostic.py sample --run paper1-exp-a03-cu/plain-touching --base plain --case-type touching --counts 1,2,3
  python a03_cu_diagnostic.py toy --run paper1-exp-a03-cu/toy
  python a03_cu_diagnostic.py read --run paper1-exp-a03-cu
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
PAPER1 = HERE.parent
sys.path.insert(0, str(PAPER1))

ROOT = Path("/datasets/mmolefe/poe_repair_min/paper1")
SPLIT = ROOT / "paper1-first-lone-red" / "split.json"
MEAN_EMPTY = ROOT / "paper1-first-lone-red" / "mean-empty.pt"
APART_SHARES = {1: 118, 2: 18, 3: 3}
TOUCHING_TOTAL = 128
SCREEN_PER_COUNT = 128          # the 384 tuning touching screen cases: the first 128 per count
BAND = 3
STEPS_CRITERION = list(range(14, 21))
BOOT, BOOT_SEED = 2000, 20261203
EXAMPLE_CASES = 4
TOY_BARS = {"negative_max_spread": 1e-9, "positive_min_spread": 1e-3}


def case_seeds(case_type):
    split = json.loads(SPLIT.read_text())["tuning"]
    if case_type == "apart":
        return {k: sorted(split[f"count-{k}"]["apart"]) for k in (1, 2, 3)}
    import paper1_subset_pack as psp
    share = psp.shares(APART_SHARES, TOUCHING_TOTAL)
    return {k: sorted(split[f"count-{k}"]["touching"])[:SCREEN_PER_COUNT][:share[k]] for k in (1, 2, 3)}


# ---------------------------------------------------------------------------------------------------------------------------------------
# The recorder: wraps paper1_fk_product's product_increment, systematic_resample and fk_sample (module globals looked up at call time)

REC = {}


def install(pfk, pi=None, ps=None):
    orig_inc, orig_res, orig_fk = pfk.product_increment, pfk.systematic_resample, pfk.fk_sample

    def product_increment(experts, t_cur, t_next, t_hat):
        out = orig_inc(experts, t_cur, t_next, t_hat)
        if REC.get("active"):
            i = REC["step"]
            REC["step"] += 1
            d_r, d_b, d_e = (v.double() for v in experts)
            a, b = (d_r - d_e).flatten(1), (d_b - d_e).flatten(1)
            dot = (a * b).sum(1)
            th = float(t_hat)
            na, nb = a.norm(dim=1), b.norm(dim=1)
            REC["cu"][i] = (dot / th ** 4).cpu().numpy()
            REC["cos"][i] = (dot / (na * nb).clamp_min(1e-300)).cpu().numpy()
            REC["na"][i], REC["nb"][i] = na.cpu().numpy(), nb.cpu().numpy()
            REC["t_hat"][i] = th
            m = REC["to_map"](((d_r - d_e) * (d_b - d_e)))
            REC["hist"][i] = m.float()
            if REC.get("corrected") and "d" in REC["stash"]:
                corr = REC["to_map"]((REC["stash"]["d"].double() - (d_r + d_b - d_e)).abs())
                x, y = m.flatten(1), corr.flatten(1)
                x, y = x - x.mean(1, keepdim=True), y - y.mean(1, keepdim=True)
                REC["corr"][i] = ((x * y).sum(1) / (x.norm(dim=1) * y.norm(dim=1)).clamp_min(1e-300)).cpu().numpy()
        return out

    def systematic_resample(log_w, generator):
        idx = orig_res(log_w, generator)
        if REC.get("active"):
            c = REC["gen_case"][id(generator)]
            N = REC["N"]
            rows = torch.arange(c * N, (c + 1) * N, device=REC["hist"].device)
            REC["hist"][:, rows] = REC["hist"][:, idx.to(REC["hist"].device) + c * N]
            REC["resampled"] += 1
        return idx

    def fk_sample(denoise, x, t, N, case_seeds_, rnd, args, **kw):
        n = len(x)
        gens = kw.get("generators") or []
        REC.update({"active": True, "step": 0, "N": N, "resampled": 0, "gen_case": {id(g): c for c, g in enumerate(gens)},
                    "cu": np.zeros((32, n)), "cos": np.zeros((32, n)), "na": np.zeros((32, n)), "nb": np.zeros((32, n)),
                    "corr": np.full((32, n), np.nan), "t_hat": np.zeros(32)})
        H, W = REC["map_shape"]
        REC["hist"] = torch.zeros((32, n, H, W), device=x.device)
        out = orig_fk(denoise, x, t, N, case_seeds_, rnd, args, **kw)
        REC["active"] = False
        REC["after_batch"](out[0], case_seeds_, N)
        return out

    pfk.product_increment, pfk.systematic_resample, pfk.fk_sample = product_increment, systematic_resample, fk_sample
    if pi is not None:                       # the corrected denoiser's output, for the correction map
        orig_den = pi.interaction_denoiser

        def interaction_denoiser(*a, **kw):
            inner = orig_den(*a, **kw)

            def den(x, s, step, second=False):
                d = inner(x, s, step, second)
                REC["stash"]["d"] = d
                return d
            return den
        pi.interaction_denoiser = interaction_denoiser
    if ps is not None:                       # the decoder, caught when paper1_fk_product loads the three experts
        orig_load = ps.load_three

        def load_three(args):
            nets, enc = orig_load(args)
            REC["encoder"] = enc
            return nets, enc
        ps.load_three = load_three


def cmd_sample(args):
    import torch.nn.functional as F
    import paper1_sample as ps
    import paper1_interaction as pi
    import paper1_fk_product as pfk
    install(pfk, pi, ps)
    empty = ps.load_mean_empty(str(MEAN_EMPTY))
    seeds = case_seeds(args.case_type)
    REC.update({"map_shape": (64, 64), "to_map": lambda v: v.sum(1), "corrected": args.base == "corrected", "stash": {}})
    folder = ROOT / args.run
    folder.mkdir(parents=True, exist_ok=True)
    for k in ps.parse_counts(args.counts):
        if not seeds[k]:
            continue
        rows = {"seed": [], "slot": [], "cu": [], "cos": [], "na": [], "nb": [], "corr": [], "band_mass": [], "band_pixels": [],
                "final_contact": []}
        examples = {"seed": [], "maps": [], "final": []}

        def after_batch(x, batch_seeds, N):
            pics = ps.to_uint8(REC["encoder"], x)
            p01 = torch.from_numpy(pics).float() / 255.0
            red, blue = ps.colour_masks(p01, empty)
            grow = lambda m: F.max_pool2d(m.float()[:, None], 2 * BAND + 1, 1, BAND)[:, 0] > 0   # noqa: E731
            band = (grow(red) & grow(blue)).to(REC["hist"].device)
            contact = ps.contact(p01, empty)
            mabs = REC["hist"].abs()
            total = mabs.flatten(2).sum(2)
            inside = (mabs * band[None].float()).flatten(2).sum(2)
            mass = torch.where(total > 0, inside / total.clamp_min(1e-30), torch.zeros_like(total)).cpu().numpy()
            for c, s in enumerate(batch_seeds):
                for j in range(N):
                    r = c * N + j
                    rows["seed"].append(int(s))
                    rows["slot"].append(j)
                    for key in ("cu", "cos", "na", "nb", "corr"):
                        rows[key].append(REC[key][:, r].copy())
                    rows["band_mass"].append(mass[:, r])
                    rows["band_pixels"].append(int(band[r].sum()))
                    rows["final_contact"].append(bool(contact[r]))
                if len(examples["seed"]) < EXAMPLE_CASES:
                    examples["seed"].append(int(s))
                    examples["maps"].append(REC["hist"][:, c * N].cpu().numpy().astype(np.float32))
                    examples["final"].append(pics[c * N])
            REC.setdefault("t_hat_all", REC["t_hat"].copy())
            REC["resamplings_total"] = REC.get("resamplings_total", 0) + REC["resampled"]
        REC["after_batch"] = after_batch
        argv = ["sample", "--run", args.run, "--base", args.base, "--counts", str(k), "--seeds", ",".join(map(str, seeds[k])),
                "--particles", "8", "--churn", "40", "--steps", "32"] + (["--equal-weights"] if args.equal_weights else [])
        pfk.cmd_sample(pfk.build_parser().parse_args(argv))
        np.savez_compressed(folder / f"cu-c{k}.npz", **{key: np.asarray(v) for key, v in rows.items()},
                            t_hat=REC["t_hat_all"], count=k, base=args.base, case_type=args.case_type,
                            equal_weights=args.equal_weights, resamplings_total=REC.get("resamplings_total", 0))
        np.savez_compressed(folder / f"cu-maps-c{k}.npz", seed=np.asarray(examples["seed"]), maps=np.asarray(examples["maps"]),
                            final=np.asarray(examples["final"]))
        REC.pop("t_hat_all", None)
        REC.pop("resamplings_total", None)
        print(json.dumps({"count": k, "cases": len(seeds[k]), "rows": len(rows["seed"]), "case_type": args.case_type,
                          "base": args.base}), flush=True)


# ---------------------------------------------------------------------------------------------------------------------------------------
# toy controls


def pooled_spread(cu):
    """cu (steps, rows): per step the standard deviation over every row."""
    return cu.std(1)


def cmd_toy(args):
    import paper1_sample as ps
    import paper1_fk_product as pfk
    import paper1_gap_toys as gt
    install(pfk)
    out = {"bars": TOY_BARS, "toys": {}}
    cases, N = 64, 8
    for name, kw in (("negative P0a", dict(theta=90, s=0.05)), ("positive P2", dict(theta=90, s=0.05, shadow=0.5))):
        toy, _ = gt.squares(**kw)
        Hs = 8
        stash = {}

        def denoise(x, s, step, second=False, toy=toy, stash=stash):
            u = float(s) ** 2
            dR, dB, dE = (torch.from_numpy(v) for v in toy.experts(x.numpy(), u))
            stash["experts"] = (dR, dB, dE)
            return dR + dB - dE

        def after_batch(x, batch_seeds, N_):
            REC["out_cu"] = REC["cu"].copy()
        REC.update({"map_shape": (Hs, Hs), "to_map": lambda v: v.reshape(len(v), Hs, Hs, 2).sum(-1), "corrected": False,
                    "stash": {}, "after_batch": after_batch})
        a = argparse.Namespace(churn=40.0, ess=4.0, weight_stop=0.0)
        gen = torch.Generator().manual_seed(0)
        t = ps.sigmas(torch.device("cpu")).double()
        x = torch.randn((cases * N, toy.d), generator=gen, dtype=torch.float64) * t[0]
        gens = [torch.Generator().manual_seed(1 + c) for c in range(cases)]
        pfk.fk_sample(denoise, x, t, N, list(range(cases)), pfk.ToyRandom(7, torch.device("cpu")), a, equal=True, generators=gens,
                      experts_of=lambda: stash["experts"])
        sp = pooled_spread(REC["out_cu"])
        rec = {"params": kw, "cases": cases, "particles": N, "pooled_spread_per_step": [float(f"{v:.6g}") for v in sp],
               "max_spread": float(sp.max())}
        rec["passes"] = rec["max_spread"] <= TOY_BARS["negative_max_spread"] if name.startswith("negative") else \
            rec["max_spread"] >= TOY_BARS["positive_min_spread"]
        out["toys"][name] = rec
        print(name, rec["max_spread"], rec["passes"], flush=True)
    out["both_pass"] = all(v["passes"] for v in out["toys"].values())
    folder = ROOT / args.run
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "toy.json").write_text(json.dumps(out, indent=1) + "\n")


# ---------------------------------------------------------------------------------------------------------------------------------------
# read


def load_run(folder):
    parts = [np.load(f) for f in sorted(folder.glob("cu-c*.npz"))]
    out = {}
    for key in ("seed", "slot", "cu", "cos", "na", "nb", "corr", "band_mass", "band_pixels", "final_contact"):
        out[key] = np.concatenate([p[key] for p in parts])
    out["count"] = np.concatenate([np.full(len(p["seed"]), int(p["count"])) for p in parts])
    out["t_hat"] = parts[0]["t_hat"]
    out["case"] = np.array([f"{c}-{s}" for c, s in zip(out["count"], out["seed"])])
    return out


def boot_cases(run, fn, rng):
    cases = np.unique(run["case"])
    idx = {c: np.nonzero(run["case"] == c)[0] for c in cases}
    vals = []
    for _ in range(BOOT):
        pick = rng.choice(cases, len(cases), replace=True)
        rows = np.concatenate([idx[c] for c in pick])
        vals.append(fn(rows))
    return np.array(vals)


def cmd_read(args):
    folder = ROOT / args.run
    toy = json.loads((folder / "toy" / "toy.json").read_text())
    out = {"experiment": "EXP-A-03", "toys": toy, "toy_controls_pass": toy["both_pass"], "bases": {}}
    rng = np.random.default_rng(BOOT_SEED)
    for base in ("plain", "corrected"):
        T, A = load_run(folder / f"{base}-touching"), load_run(folder / f"{base}-apart")
        steps = T["cu"].shape[1]
        spread_T, spread_A = T["cu"].std(0), A["cu"].std(0)
        bT = boot_cases(T, lambda r: T["cu"][r].std(0), rng)
        bA = boot_cases(A, lambda r: A["cu"][r].std(0), rng)
        ratio_boot = bT / bA

        def within(run):
            cases = np.unique(run["case"])
            return np.median(np.stack([run["cu"][run["case"] == c].std(0) for c in cases]), 0)

        def med_ci(run, key, absval=False):
            v = np.abs(run[key]) if absval else run[key]
            med = np.nanmedian(v, 0)
            b = boot_cases(run, lambda r: np.nanmedian(v[r], 0), rng)
            return med, np.nanpercentile(b, 2.5, 0), np.nanpercentile(b, 97.5, 0)
        per = []
        mT, mT_lo, mT_hi = med_ci(T, "band_mass")
        mA, _, _ = med_ci(A, "band_mass")
        cT, _, _ = med_ci(T, "cos")
        cA, _, _ = med_ci(A, "cos")
        uT, _, _ = med_ci(T, "cu", True)
        uA, _, _ = med_ci(A, "cu", True)
        rT, _, _ = med_ci(T, "corr") if base == "corrected" else (np.full(steps, np.nan),) * 3
        wT, wA = within(T), within(A)
        for i in range(steps):
            per.append({"step": i, "t_hat": float(f"{T['t_hat'][i]:.5g}"),
                        "spread_touching": float(f"{spread_T[i]:.5g}"), "spread_apart": float(f"{spread_A[i]:.5g}"),
                        "ratio": float(f"{spread_T[i] / spread_A[i]:.4g}"),
                        "ratio_ci95": [float(f"{np.percentile(ratio_boot[:, i], 2.5):.4g}"),
                                       float(f"{np.percentile(ratio_boot[:, i], 97.5):.4g}")],
                        "within_case_spread_median_touching": float(f"{wT[i]:.5g}"),
                        "within_case_spread_median_apart": float(f"{wA[i]:.5g}"),
                        "within_case_ratio": float(f"{wT[i] / wA[i]:.4g}") if wA[i] > 0 else None,
                        "abs_cu_median_touching": float(f"{uT[i]:.5g}"), "abs_cu_median_apart": float(f"{uA[i]:.5g}"),
                        "cosine_median_touching": float(f"{cT[i]:.4g}"), "cosine_median_apart": float(f"{cA[i]:.4g}"),
                        "band_mass_median_touching": float(f"{mT[i]:.4g}"),
                        "band_mass_ci95_touching": [float(f"{mT_lo[i]:.4g}"), float(f"{mT_hi[i]:.4g}")],
                        "band_mass_median_apart": float(f"{mA[i]:.4g}"),
                        "corr_m_with_abs_correction_median_touching": None if np.isnan(rT[i]) else float(f"{rT[i]:.4g}")})
        crit = [p for p in per if p["step"] in STEPS_CRITERION]
        out["bases"][base] = {
            "touching_cases": int(len(np.unique(T["case"]))), "apart_cases": int(len(np.unique(A["case"]))),
            "touching_final_contact_share": float(np.mean(T["final_contact"])),
            "apart_final_contact_share": float(np.mean(A["final_contact"])),
            "touching_band_empty_share": float(np.mean(T["band_pixels"] == 0)),
            "steps_14_to_20": {"ratio": [p["ratio"] for p in crit], "ratio_ci95": [p["ratio_ci95"] for p in crit],
                               "steps_ratio_above_3": sum(p["ratio"] > 3 for p in crit),
                               "steps_ratio_below_1_5": sum(p["ratio"] < 1.5 for p in crit),
                               "band_mass_median_touching": [p["band_mass_median_touching"] for p in crit]},
            "per_step": per}
    out["row_thresholds"] = {"success": "ratio above 3 at three or more of steps 14 to 20 and contact-band mass above 0.5",
                             "failure": "ratio below 1.5 at every step 14 to 20",
                             "inconclusive": "ratio between 1.5 and 3, or toy controls fail (then nothing on CLEVR is read)"}
    (folder / "cu.json").write_text(json.dumps(out, indent=1) + "\n")
    sheet(folder)
    print(json.dumps({b: v["steps_14_to_20"] for b, v in out["bases"].items()}, indent=1))
    print(json.dumps({"toy_controls_pass": out["toy_controls_pass"]}))


def sheet(folder, steps=(10, 12, 14, 16, 18, 20, 22, 24, 26)):
    """Per-step maps m_p of the example cases (slot 0's lineage), each panel scaled to its own largest |m|, red positive and blue
    negative on white, with the final picture at the right. Rows: plain then corrected, touching then apart."""
    from PIL import Image, ImageDraw
    S, rows = 128, []
    for base in ("plain", "corrected"):
        for ct in ("touching", "apart"):
            for f in sorted((folder / f"{base}-{ct}").glob("cu-maps-c*.npz")):
                z = np.load(f)
                for s, maps, fin in zip(z["seed"], z["maps"], z["final"]):
                    rows.append((f"{base} {ct} c{f.stem[-1]} seed {s}", maps, fin))
    rows = rows[:24]
    img = Image.new("RGB", (220 + (len(steps) + 1) * (S + 4), 20 + len(rows) * (S + 4)), "white")
    dr = ImageDraw.Draw(img)
    for j, st in enumerate(steps):
        dr.text((220 + j * (S + 4), 4), f"step {st}", fill="black")
    dr.text((220 + len(steps) * (S + 4), 4), "final", fill="black")
    for r, (label, maps, fin) in enumerate(rows):
        y = 20 + r * (S + 4)
        dr.text((4, y + S // 2), label, fill="black")
        for j, st in enumerate(steps):
            m = maps[st]
            v = np.abs(m).max() or 1.0
            q = np.clip(m / v, -1, 1)
            rgb = np.ones((64, 64, 3))
            rgb[..., 1] -= np.abs(q)
            rgb[..., 2] -= np.clip(q, 0, 1)
            rgb[..., 0] -= np.clip(-q, 0, 1)
            tile = Image.fromarray((rgb * 255).astype(np.uint8)).resize((S, S), Image.NEAREST)
            img.paste(tile, (220 + j * (S + 4), y))
        img.paste(Image.fromarray(fin).resize((S, S), Image.NEAREST), (220 + len(steps) * (S + 4), y))
    img.save(folder / "cu-maps.png")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)
    p = sub.add_parser("sample")
    p.add_argument("--run", required=True)
    p.add_argument("--base", choices=["plain", "corrected"], required=True)
    p.add_argument("--equal-weights", action="store_true")
    p.add_argument("--case-type", choices=["touching", "apart"], required=True)
    p.add_argument("--counts", default="1,2,3")
    p = sub.add_parser("toy")
    p.add_argument("--run", required=True)
    p = sub.add_parser("read")
    p.add_argument("--run", required=True)
    a = ap.parse_args(argv)
    {"sample": cmd_sample, "toy": cmd_toy, "read": cmd_read}[a.stage](a)


if __name__ == "__main__":
    main()
