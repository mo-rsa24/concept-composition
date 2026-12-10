#!/usr/bin/env python3
"""Paper 1, design D53 study 4c: a leakage dose on study 4's frozen VAE (does independence itself matter?)
(artifacts/notes/paper-1-investigation/review-experiment-designs.md, section "2026-12-10 04:26 UTC: D53 study 4c, a leakage dose
(does independence itself matter?)", commit 61a99bfd; the owner's yes relayed by the supervisor, 10 December). The readings, the
bars and the predictions are the design's and are copied into the constants below before any expert trains. It reuses
paper1_d53v.py (study 4: the frozen VAE and its codes, the gain probe, the swap gate, the expert recipe, the sampler) and
paper1_d53v2.py (4b's block denoiser), and writes under /datasets/mmolefe/poe_repair_min/paper1/paper1-d53v4c/.

The latent: study 4's split VAE (paper1-d53v/vae-split), encoder and decoder frozen; its mean codes of D44's seen-half training
pictures (and of the validation pictures, for the probe and the swap gate). Each dose transforms the codes before any expert trains:
  erased     conditional mean erasure: shape z_s <- z_s - mu_s(d, c) + mu_s(d), colour z_c <- z_c - mu_c(d, c) + mu_c(c), the means
             of the training codes per (digit, colour) cell and per label, applied to training and validation codes alike
  as-is      the codes unchanged
  added-*    z_c <- z_c + alpha s_c v(d) and z_s <- z_s + alpha s_s u(c): v(d) a unit vector in the 4 colour numbers per digit and
             u(c) one in the 16 shape numbers per colour, drawn once from DIRECTION_SEED; s the group's standard deviation over the
             training codes (root of the mean per-number variance); one alpha per dose for both groups
Calibration (before any expert trains; calibration.json first): the gain of 03:25 (probe given (group code, own true label) minus
probe given the label alone, trained on training codes and tested on validation codes) at probe seed 0, mean of the two directions,
on the grid ALPHA_GRID; each target's alpha by linear interpolation at the first crossing of the target (0.15, 0.25, 0.40). Every
dose's x-axis is then its measured gain by the full probe (seeds 0, 1, 2, both directions, the mean of the two), not the target.

The decoder at each dose: the frozen decoder first, with that dose's swap gate (study 4's: the shape block of a digit-d validation
picture and the colour block of a colour-c one, both dosed, decoded, D44's scorer, 50 unseen pairs x 20, the same source pictures as
study 4). Below 0.80: a copy of the decoder fine-tuned on that dose's training codes (seen-half pictures, 5 epochs, Adam FT_LR, batch
256, Bernoulli cross-entropy, seed 0, the mean codes as input), its gate re-measured, the dose labelled "fine-tuned decoder"; still
below 0.80: reported and left off the curves. Each dose's gate is the ceiling read beside its compositions.

At each dose on the curves, both designs, on that dose's codes, each number standardised over the dose's training codes and times
0.5: full, study 4's digit, colour and unconditioned experts on all 20 numbers (paper1_d53v.train_expert), plain sum with D48's
corrector at K 20; block, 4b's digit expert on the 16 shape numbers and colour expert on the 4 colour numbers, each block sampled from
its own expert (one 20-number denoiser of the two, K 0, as 4b). D44's 5,000 unseen requests and 1,000 seen, study 4's starting
noise per seed, D44's scorer.

Subcommands (run paper1-d53v4c or paper1-d53v4c-smoke):
  doses    the five doses: calibration, codes, measured gains, swap gates, fine-tuned decoders where needed
  experts  both designs' experts and samples at every dose on the curves
  read     the slopes, the bars, the figure, the sheet; d53v4c-read.json and d53v4c-read.md
"""
import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paper1_sample as ps  # noqa: E402
import paper1_d44 as d44  # noqa: E402
import paper1_d48 as d48  # noqa: E402
import paper1_d53v as v  # noqa: E402
import paper1_d53v2 as v2  # noqa: E402

DEV = ps.DEV
ROOT = ps.PAPER1_ROOT
DESIGN = "review-experiment-designs.md, D53 study 4c (commit 61a99bfd), on study 4 (75ec9423, 57e3af36, b64244e5) and 4b (627de900)"
LEAKY_RUN = "paper1-d53v"

# ---------------------------------------------------------------------------------------------------------------------------------------
# The design, copied before any expert trains

DOSES = ("erased", "as-is", "added-0.15", "added-0.25", "added-0.40")
TARGETS = {"added-0.15": 0.15, "added-0.25": 0.25, "added-0.40": 0.40}
DOSE_NAMES = {"erased": "Erased", "as-is": "As is", "added-0.15": "Added, gain about 0.15", "added-0.25": "Added, gain about 0.25",
              "added-0.40": "Added, gain about 0.40"}
SWAP_GATE = 0.80
FT_EPOCHS = 5
PIXEL_PLAIN_K20 = 0.637
INTERVAL = 95.0
# Readings, by the slope of unseen both-right against measured gain (least squares through the doses on the curves, bootstrap over
# the 50 combinations, 95 percent):
INDEP_ALONE_ERASED_WITHIN = 0.05      # full at the erased dose within 0.05 of block at the erased dose ...
INDEP_ALONE_FULL_SLOPE_MAX = -1.0     # ... and the full design's slope at or below -1.0, interval below 0
RESTRICTION_SLOPE_BAND = 0.3          # block slope between -0.3 and 0.3 with its interval including 0 ...
RESTRICTION_GAP_MIN = 0.15            # ... and full at least 0.15 below block at every dose
ON_TOP_BLOCK_SLOPE_MAX = -0.3         # block slope at or below -0.3, interval below 0
READINGS_TEXT = (
    "Independence alone fixes composition: the full design at the erased dose within 0.05 of the block design at the same dose, and "
    "the full design's slope at or below -1.0, interval below 0. Restriction is the lever: the block design's slope interval "
    "includes 0, with the slope between -0.3 and 0.3, and the full design at least 0.15 below the block design at every dose. "
    "Independence matters on top of restriction: the block design's slope at or below -0.3, interval below 0. Otherwise reported "
    "as found; more than one can hold.")
PREDICTION = ("Restriction is the lever, at about 0.6: the block design stays near its gate at each dose, and the full design stays "
              "between 0.4 and 0.5 even when erased. Independence matters on top of restriction, at about 0.35: at the largest dose "
              "the block design loses about 0.1. Independence alone fixes composition, at about 0.1. Erasure brings the gain under "
              "0.03, at about 0.6.")
ERASED_GAIN_PREDICTED_UNDER = 0.03

# Fixed here
ALPHA_GRID = (0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
DIRECTION_SEED = 5401
FT_LR, FT_SEED = 5e-4, 0
SHEET_SEEDS = 2
S, C = v.SHAPE_DIM, v.COLOUR_DIM


def log(**kw):
    print(json.dumps(kw), flush=True)


def base_codes():
    z = np.load(ROOT / LEAKY_RUN / "vae-split" / "codes.npz")
    D = v.data()
    return z["train"][:len(D["tr_d"])].astype(np.float64), z["val"][:len(D["va_d"])].astype(np.float64)


# ---------------------------------------------------------------------------------------------------------------------------------------
# the doses


def erase(tr, va):
    D = v.data()
    out = []
    mu_cell = {}
    for d in range(10):
        for c in range(10):
            m = (D["tr_d"] == d) & (D["tr_c"] == c)
            if m.any():
                mu_cell[(d, c)] = tr[m].mean(0)
    mu_d = {d: tr[D["tr_d"] == d].mean(0) for d in range(10)}
    mu_c = {c: tr[D["tr_c"] == c].mean(0) for c in range(10)}
    for z, dg, co in ((tr, D["tr_d"], D["tr_c"]), (va, D["va_d"], D["va_c"])):
        z = z.copy()
        cell = np.stack([mu_cell[(d, c)] for d, c in zip(dg, co)])
        z[:, :S] = z[:, :S] - cell[:, :S] + np.stack([mu_d[d] for d in dg])[:, :S]
        z[:, S:] = z[:, S:] - cell[:, S:] + np.stack([mu_c[c] for c in co])[:, S:]
        out.append(z)
    return out


def directions():
    rng = np.random.default_rng(DIRECTION_SEED)
    vd = rng.normal(size=(10, C))
    uc = rng.normal(size=(10, S))
    return vd / np.linalg.norm(vd, axis=1, keepdims=True), uc / np.linalg.norm(uc, axis=1, keepdims=True)


def add(tr, va, alpha):
    D = v.data()
    vd, uc = directions()
    s_s = float(np.sqrt(tr[:, :S].var(0).mean()))
    s_c = float(np.sqrt(tr[:, S:].var(0).mean()))
    out = []
    for z, dg, co in ((tr, D["tr_d"], D["tr_c"]), (va, D["va_d"], D["va_c"])):
        z = z.copy()
        z[:, S:] += alpha * s_c * vd[dg]
        z[:, :S] += alpha * s_s * uc[co]
        out.append(z)
    return out, {"s_shape": s_s, "s_colour": s_c}


def quick_gain(tr, va, b0):
    """The 03:25 gain at probe seed 0, mean of the two directions (calibration only); b0 the label-alone accuracies at seed 0."""
    D = v.data()
    oh = np.eye(10)
    out = []
    for idx, own_tr, own_va, t_tr, t_va, key in ((np.arange(S), D["tr_d"], D["va_d"], D["tr_c"], D["va_c"], "c"),
                                                  (np.arange(S, S + C), D["tr_c"], D["va_c"], D["tr_d"], D["va_d"], "d")):
        ctr, cva = v.standardise(tr[:, idx], va[:, idx])
        a = v.probe_accuracy(np.hstack([ctr, oh[own_tr]]), t_tr, np.hstack([cva, oh[own_va]]), t_va, 0)
        out.append(a - b0[key])
    return float(np.mean(out)), out


def calibrate(folder, tr, va):
    f = folder / "calibration.json"
    if f.exists():
        return json.loads(f.read_text())
    D = v.data()
    oh = np.eye(10)
    b0 = {"c": v.probe_accuracy(oh[D["tr_d"]], D["tr_c"], oh[D["va_d"]], D["va_c"], 0),
          "d": v.probe_accuracy(oh[D["tr_c"]], D["tr_d"], oh[D["va_c"]], D["va_d"], 0)}
    grid = [{"alpha": 0.0, "gain": quick_gain(tr, va, b0)[0]}]
    for a in ALPHA_GRID:
        g = quick_gain(*add(tr, va, a)[0], b0)[0]
        grid.append({"alpha": a, "gain": round(g, 5)})
        log(calibration_alpha=a, gain=round(g, 5))
    chosen = {}
    for name, target in TARGETS.items():
        alpha = None
        for lo, hi in zip(grid[:-1], grid[1:]):
            if lo["gain"] < target <= hi["gain"]:
                alpha = lo["alpha"] + (target - lo["gain"]) / (hi["gain"] - lo["gain"]) * (hi["alpha"] - lo["alpha"])
                break
        chosen[name] = None if alpha is None else round(float(alpha), 5)
    rec = {"rule": "gain at probe seed 0, mean of two directions, on the grid; linear interpolation at the first crossing",
           "label_alone_seed0": b0, "grid": grid, "targets": TARGETS, "alpha": chosen,
           "directions_seed": DIRECTION_SEED}
    v.write_json(f, rec)
    log(calibration=chosen)
    return rec


def finetune_decoder(vae, tr_codes):
    D = v.data()
    dec = copy.deepcopy(vae).train()
    params = list(dec.dec_in.parameters()) + list(dec.dec.parameters())
    opt = torch.optim.Adam(params, lr=FT_LR)
    x = v.to_t(D["tr_x"])
    z = torch.as_tensor(tr_codes, dtype=torch.float32)
    gen = torch.Generator().manual_seed(FT_SEED)
    curve = []
    for epoch in range(FT_EPOCHS):
        order = torch.randperm(len(x), generator=gen)
        tot, n = 0.0, 0
        for i in range(0, len(x), v.VAE_BATCH):
            b = order[i:i + v.VAE_BATCH]
            rec = F.binary_cross_entropy_with_logits(dec.decode_logits(z[b].to(DEV)), x[b].to(DEV), reduction="none").sum((1, 2, 3)).mean()
            opt.zero_grad()
            rec.backward()
            opt.step()
            tot += float(rec) * len(b)
            n += len(b)
        curve.append({"epoch": epoch + 1, "reconstruction": round(tot / n, 4)})
        log(finetune=curve[-1])
    return dec.eval(), curve


def dose_vae(run, dose):
    vae = v.load_vae(LEAKY_RUN, "split")
    f = ROOT / run / f"dose-{dose}" / "decoder.pt"
    if f.exists():
        vae.load_state_dict(torch.load(f, map_location="cpu"))
        vae = vae.to(DEV).eval()
    return vae


def cmd_doses(args):
    base = v.folder(args.run)
    tr0, va0 = base_codes()
    cal = calibrate(base, tr0, va0)
    vae0 = v.load_vae(LEAKY_RUN, "split")
    sh, co = np.arange(S), np.arange(S, S + C)
    for dose in DOSES:
        out = v.folder(args.run, f"dose-{dose}")
        if (out / "dose.json").exists():
            log(already=str(out / "dose.json"))
            continue
        rec = {"dose": dose}
        if dose == "erased":
            tr, va = erase(tr0, va0)
            rec["transform"] = "conditional mean erasure (cell and label means of the training codes)"
        elif dose == "as-is":
            tr, va = tr0, va0
            rec["transform"] = "none"
        else:
            alpha = cal["alpha"][dose]
            if alpha is None:
                v.write_json(out / "dose.json", {**rec, "on_curve": False, "reason": "calibration found no alpha reaching the target"})
                continue
            (tr, va), sd = add(tr0, va0, alpha)
            rec.update(transform="added label offsets", alpha=alpha, target=TARGETS[dose], **sd)
        np.savez(out / "codes.npz", train=tr.astype(np.float32), val=va.astype(np.float32))
        gp = v.gain_probe(tr, va, sh, co)
        rec["gain_probe"] = gp
        rec["measured_gain"] = round((gp["colour_from_shape_code"]["gain"] + gp["digit_from_colour_code"]["gain"]) / 2, 5)
        pics, rows, gate = v.swap_gate(vae0, va.astype(np.float32), sh, co)
        rec["swap_frozen"] = gate
        rec["decoder"] = "frozen"
        if not gate["passes"]:
            dec, curve = finetune_decoder(vae0, tr.astype(np.float32))
            torch.save(dec.state_dict(), out / "decoder.pt")
            pics, rows, gate2 = v.swap_gate(dec, va.astype(np.float32), sh, co)
            rec.update(decoder="fine-tuned decoder", finetune={"epochs": FT_EPOCHS, "lr": FT_LR, "curve": curve}, swap_finetuned=gate2)
            gate = gate2
        rec["swap"] = gate
        rec["on_curve"] = bool(gate["passes"])
        if not gate["passes"]:
            rec["reason"] = f"swap gate {gate['both_right']} below {SWAP_GATE} after the fine-tuned decoder"
        np.savez(out / "swap.npz", pictures=pics, digit=rows[:, 0], colour=rows[:, 1])
        v.write_json(out / "dose.json", rec)
        log(dose=dose, measured_gain=rec["measured_gain"], swap=gate["both_right"], decoder=rec["decoder"], on_curve=rec["on_curve"])


# ---------------------------------------------------------------------------------------------------------------------------------------
# experts and samples


def train_design(out, kind, tr):
    if (out / "experts.json").exists():
        log(already=str(out / "experts.json"))
        return
    D = v.data()
    mean, std = tr.mean(0), tr.std(0)
    codes = (tr - mean) / std * v.SIGMA_DATA
    plan = ((("digit", codes, D["tr_d"]), ("colour", codes, D["tr_c"]), ("uncond", codes, None)) if kind == "full" else
            (("digit", codes[:, :S], D["tr_d"]), ("colour", codes[:, S:], D["tr_c"])))
    rec = {"kind": kind, "scale": {"mean": mean.tolist(), "std": std.tolist(), "times": v.SIGMA_DATA}, "models": {}, "stopped": False}
    begin = time.time()
    for name, c, lab in plan:
        net, losses = v.train_expert(name, c.astype(np.float32), lab)
        torch.save(net.state_dict(), out / f"{name}.pt")
        rec["models"][name] = {"dim": int(c.shape[1]), "losses": losses}
    rec.update(seconds=round(time.time() - begin, 1), device=ps.device_name())
    v.write_json(out / "experts.json", rec)


@torch.no_grad()
def sample_design(out, kind, vae, setname, k):
    f = out / f"{setname}-k{k}.npz"
    if f.exists():
        log(already=str(f))
        return
    ex = json.loads((out / "experts.json").read_text())
    nets = v2.load_set(out)
    mean = torch.tensor(ex["scale"]["mean"], device=DEV, dtype=torch.float32)
    std = torch.tensor(ex["scale"]["std"], device=DEV, dtype=torch.float32)
    rows = v.request_rows(setname)
    pics, order, begin = [], [], time.time()
    for d, c in d48.combos_of(rows):
        ss = sorted(s for dd, cc, s in rows if (dd, cc) == (d, c))
        den = v2.make_denoiser(kind, nets, d, c, len(ss))
        hook = ps.push_corrector(den, ss, k, v.CORR_SIZE) if k > 0 else None
        x = ps.heun(den, v.latent_start(ss), ps.sigmas(), after_step=hook)
        pics.append(v.to_uint8(vae.decode(x / v.SIGMA_DATA * std + mean)))
        order += [(d, c, s) for s in ss]
    r = np.array(order)
    np.savez(f, pictures=np.concatenate(pics), digit=r[:, 0], colour=r[:, 1], seed=r[:, 2])
    log(kind=kind, set=setname, k=k, pictures=int(len(r)), seconds=round(time.time() - begin, 1))


DRAWS = {"full": (("unseen", 20), ("seen", 20)), "block": (("unseen", 0), ("seen", 0))}


def cmd_experts(args):
    for dose in DOSES:
        rec = json.loads((ROOT / args.run / f"dose-{dose}" / "dose.json").read_text())
        if not rec["on_curve"] and not v.SMOKE:             # a smoke goes past the gate to check the code after it
            log(skipped=dose, reason=rec.get("reason"))
            continue
        if "on_curve" in rec and not (ROOT / args.run / f"dose-{dose}" / "codes.npz").exists():
            log(skipped=dose, reason=rec.get("reason"))
            continue
        tr = np.load(ROOT / args.run / f"dose-{dose}" / "codes.npz")["train"].astype(np.float64)
        vae = dose_vae(args.run, dose)
        for kind in ("full", "block"):
            out = v.folder(args.run, f"dose-{dose}", kind)
            train_design(out, kind, tr)
            for setname, k in DRAWS[kind]:
                sample_design(out, kind, vae, setname, k)


# ---------------------------------------------------------------------------------------------------------------------------------------
# the read


def cmd_read(args):
    base = v.folder(args.run)
    if (base / "d53v4c-read.json").exists():
        raise SystemExit("d53v4c-read.json exists")
    scorer = d44.load_scorer()
    combos = v.unseen_pairs()
    boot = np.random.default_rng(v.BOOTSTRAP_SEED).integers(0, len(combos), size=(v.BOOTSTRAP, len(combos)))
    rows = {s: v.request_rows(s) for s in ("unseen", "seen")}
    lab = {s: (np.array([r[0] for r in rows[s]]), np.array([r[1] for r in rows[s]])) for s in rows}

    def from_npz(f, setname):
        z = np.load(f)
        at = {int(s): i for i, s in enumerate(z["seed"])}
        return z["pictures"][np.array([at[s] for *_, s in rows[setname]])]

    def both_right(x, setname):
        pd_, pc_ = d44.score(scorer, x)
        dd, cc = lab[setname]
        return (pd_ == dd) & (pc_ == cc), pd_ == dd, pc_ == cc

    pixel = d48.arm_pictures("plain", 20, "unseen", rows["unseen"])
    px_b = both_right(pixel, "unseen")[0]
    per_p = d44.per_combo_shares(px_b, *lab["unseen"], combos)
    cal = json.loads((base / "calibration.json").read_text())
    doses, per, sheet = {}, {}, {}
    for dose in DOSES:
        rec = json.loads((base / f"dose-{dose}" / "dose.json").read_text())
        row = {"name": DOSE_NAMES[dose], "on_curve": rec["on_curve"], "measured_gain": rec.get("measured_gain"),
               "gain_colour_from_shape": rec.get("gain_probe", {}).get("colour_from_shape_code", {}).get("gain"),
               "gain_digit_from_colour": rec.get("gain_probe", {}).get("digit_from_colour_code", {}).get("gain"),
               "alpha": rec.get("alpha"), "decoder": rec.get("decoder"),
               "swap_frozen": rec.get("swap_frozen", {}).get("both_right"), "swap": rec.get("swap", {}).get("both_right"),
               "reason": rec.get("reason")}
        if rec["on_curve"] or (v.SMOKE and (base / f"dose-{dose}" / "full" / "unseen-k20.npz").exists()):
            for kind, k in (("full", 20), ("block", 0)):
                folder = base / f"dose-{dose}" / kind
                xu = from_npz(folder / f"unseen-k{k}.npz", "unseen")
                b, dr, cr = both_right(xu, "unseen")
                pc = d44.per_combo_shares(b, *lab["unseen"], combos)
                per[(dose, kind)] = pc
                sheet[(dose, kind)] = xu
                row[kind] = {"unseen_both_right": round(float(b.mean()), 5), "interval": v.bootstrap_interval(pc, boot),
                             "digit_right": round(float(dr.mean()), 5), "colour_right": round(float(cr.mean()), 5),
                             "seen_both_right": round(float(both_right(from_npz(folder / f"seen-k{k}.npz", "seen"), "seen")[0].mean()), 5),
                             "minus_pixel": round(float((pc - per_p).mean()), 5),
                             "minus_pixel_interval": v.bootstrap_interval(pc - per_p, boot)}
            row["full_below_block"] = round(row["block"]["unseen_both_right"] - row["full"]["unseen_both_right"], 5)
        doses[dose] = row
        log(dose=dose, **{k: row.get(k) for k in ("measured_gain", "swap")},
            full=row.get("full", {}).get("unseen_both_right"), block=row.get("block", {}).get("unseen_both_right"))
    curve = [d for d in DOSES if (d, "full") in per]
    xs = np.array([doses[d]["measured_gain"] for d in curve])
    lo_q, hi_q = (100 - INTERVAL) / 2, 100 - (100 - INTERVAL) / 2
    slopes = {}
    for kind in ("full", "block"):
        if len(curve) < 2:
            slopes[kind] = None
            continue
        ys = np.array([per[(d, kind)].mean() for d in curve])
        slope = float(np.polyfit(xs, ys, 1)[0])
        yb = np.stack([per[(d, kind)][boot].mean(1) for d in curve], 1)          # (BOOTSTRAP, doses)
        xc = xs - xs.mean()
        sb = (yb - yb.mean(1, keepdims=True)) @ xc / (xc ** 2).sum()
        slopes[kind] = {"slope": round(slope, 5), "interval": [round(float(np.percentile(sb, lo_q)), 5),
                                                               round(float(np.percentile(sb, hi_q)), 5)],
                        "per_0.1_gain": round(slope / 10, 5)}
    readings = {}
    if slopes["full"] and slopes["block"] and "erased" in curve:
        fs, bs = slopes["full"], slopes["block"]
        er = doses["erased"]
        a1 = abs(er["full"]["unseen_both_right"] - er["block"]["unseen_both_right"]) <= INDEP_ALONE_ERASED_WITHIN
        readings["independence_alone_fixes_composition"] = {
            "full_within_0.05_of_block_at_erased": bool(a1), "full_slope_at_most_-1.0": fs["slope"] <= INDEP_ALONE_FULL_SLOPE_MAX,
            "full_slope_interval_below_0": fs["interval"][1] < 0}
        readings["independence_alone_fixes_composition"]["holds"] = all(readings["independence_alone_fixes_composition"].values())
        readings["restriction_is_the_lever"] = {
            "block_slope_interval_includes_0": bs["interval"][0] <= 0 <= bs["interval"][1],
            "block_slope_between_-0.3_and_0.3": abs(bs["slope"]) <= RESTRICTION_SLOPE_BAND,
            "full_at_least_0.15_below_block_at_every_dose": all(doses[d]["full_below_block"] >= RESTRICTION_GAP_MIN for d in curve)}
        readings["restriction_is_the_lever"]["holds"] = all(readings["restriction_is_the_lever"].values())
        readings["independence_matters_on_top_of_restriction"] = {
            "block_slope_at_most_-0.3": bs["slope"] <= ON_TOP_BLOCK_SLOPE_MAX, "block_slope_interval_below_0": bs["interval"][1] < 0}
        readings["independence_matters_on_top_of_restriction"]["holds"] = all(
            readings["independence_matters_on_top_of_restriction"].values())
        held = [k for k, r in readings.items() if r["holds"]]
        readings["held"] = held or ["none of the three: reported as found"]
    res = {"design": DESIGN, "readings_text": READINGS_TEXT, "prediction": PREDICTION, "smoke": v.SMOKE,
           "pixel_plain_sum_k20": {"unseen_both_right": round(float(px_b.mean()), 5), "interval": v.bootstrap_interval(per_p, boot)},
           "calibration": cal, "doses": doses, "doses_on_curves": curve, "slopes": slopes, "readings": readings,
           "erased_gain_under_0.03": (doses["erased"]["measured_gain"] is not None and doses["erased"]["measured_gain"] < ERASED_GAIN_PREDICTED_UNDER),
           "bootstrap": f"{v.BOOTSTRAP} resamples of the 50 unseen combinations (seed {v.BOOTSTRAP_SEED}), 95 percent percentile; the "
                        "slope's interval refits the line on each resample with the measured gains held fixed"}
    figure(base, res, curve)
    comp_sheet(base, pixel, sheet, curve, lab)
    res["figure"] = str(base / "d53v4c-dose-curve.png")
    res["sheet"] = str(base / "d53v4c-composition-sheet.png")
    v.write_json(base / "d53v4c-read.json", res)
    write_md(base, res)
    log(readings=res["readings"].get("held"), slopes=slopes)


def figure(base, res, curve):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.5, 5))
    styles = {"full": ("#c0392b", "Experts on all 20 numbers, plain sum with corrector"),
              "block": ("#1f6fb2", "Each block from its own expert")}
    for kind, (col, label) in styles.items():
        xs = [res["doses"][d]["measured_gain"] for d in curve]
        ys = [res["doses"][d][kind]["unseen_both_right"] for d in curve]
        lo = [y - res["doses"][d][kind]["interval"][0] for d, y in zip(curve, ys)]
        hi = [res["doses"][d][kind]["interval"][1] - y for d, y in zip(curve, ys)]
        ax.errorbar(xs, ys, yerr=[lo, hi], color=col, marker="o", capsize=3, label=label)
    gx = [res["doses"][d]["measured_gain"] for d in curve]
    gy = [res["doses"][d]["swap"] for d in curve]
    ax.scatter(gx, gy, marker="_", s=300, color="0.4", label="Swap decoding at that dose (the ceiling)")
    ax.axhline(res["pixel_plain_sum_k20"]["unseen_both_right"], color="0.5", ls="--", lw=1, label="Pixel plain sum with corrector")
    for d in curve:
        ax.annotate(DOSE_NAMES[d].replace("Added, gain about ", "added "), (res["doses"][d]["measured_gain"], 0.02),
                    fontsize=7, ha="center", rotation=90, color="0.3")
    ax.set_xlabel("Measured leakage: probe gain beyond the code's own label (mean of the two directions)")
    ax.set_ylabel("Unseen pairs with digit and colour both right")
    ax.set_ylim(0, 1)
    ax.set_title("Composition in study 4's latent as each code group leaks the other label\n"
                 "5,000 unseen requests per point; bars are 95% intervals over the 50 unseen pairs", fontsize=9)
    ax.legend(fontsize=7, loc="center right")
    fig.tight_layout()
    fig.savefig(base / "d53v4c-dose-curve.png", dpi=130)
    plt.close(fig)


def comp_sheet(base, pixel, sheet, curve, lab):
    names = [n for n, _ in d44.PALETTE]
    du, cu = lab["unseen"]
    idx = []
    heads = []
    for d, c in v.first_pair_per_digit():
        m = np.flatnonzero((du == d) & (cu == c))[:SHEET_SEEDS]
        idx += list(m)
        heads += [f"{d} in {names[c]}"] + [""] * (len(m) - 1)
    tiles = [list(pixel[idx])]
    labels = ["Pixel plain sum"]
    for d in [x for x in DOSES if (x, "full") in sheet]:
        for kind, short in (("full", "all 20"), ("block", "blocks")):
            tiles.append(list(sheet[(d, kind)][idx]))
            labels.append(f"{DOSE_NAMES[d].replace('Added, gain about ', 'Added ')}: {short}")
    v.sheet_png(base / "d53v4c-composition-sheet.png", tiles, labels, heads)


def write_md(base, res):
    L = ["# D53 study 4c read: a leakage dose on study 4's frozen VAE", "", f"Design: {res['design']}.", "",
         f"Readings: {res['readings_text']}", "", f"Prediction: {res['prediction']}", ""]
    if res["smoke"]:
        L += ["**SMOKE RUN: sizes shrunk, nothing here is a result.**", ""]
    p = res["pixel_plain_sum_k20"]
    L += [f"Pixel plain sum with D48's corrector at K 20, beside: {p['unseen_both_right']} {p['interval']}.", "",
          "| Dose | Alpha | Measured gain (colour / digit; mean) | Decoder | Swap gate | Full: unseen [95%] | Full: seen | "
          "Block: unseen [95%] | Block: seen | Block minus full |", "|---|---|---|---|---|---|---|---|---|---|"]
    for d, r in res["doses"].items():
        g = (f"{r['gain_colour_from_shape']} / {r['gain_digit_from_colour']}; {r['measured_gain']}"
             if r["measured_gain"] is not None else "-")
        if "full" in r:
            L.append(f"| {r['name']} | {r['alpha'] if r['alpha'] is not None else '-'} | {g} | {r['decoder']} | {r['swap']} | "
                     f"{r['full']['unseen_both_right']:.4f} {r['full']['interval']} | {r['full']['seen_both_right']:.3f} | "
                     f"{r['block']['unseen_both_right']:.4f} {r['block']['interval']} | {r['block']['seen_both_right']:.3f} | "
                     f"{r['full_below_block']:+.4f} |")
        else:
            L.append(f"| {r['name']} | {r['alpha'] if r['alpha'] is not None else '-'} | {g} | {r['decoder']} | {r['swap']} | "
                     f"off the curves: {r['reason']} | | | | |")
    L += ["", "Slopes of unseen both-right against measured gain (least squares through the doses on the curves):", ""]
    for k, s in res["slopes"].items():
        L.append(f"- {k}: {s['slope'] if s else None}, interval {s['interval'] if s else None}" +
                 (f" ({s['per_0.1_gain']:+.4f} per 0.1 of gain)" if s else ""))
    L += ["", "Readings against the bars:", "```", json.dumps(res["readings"], indent=1), "```", "",
          f"Erasure brought the gain under 0.03 (a prediction, deciding nothing): {res['erased_gain_under_0.03']}.", "",
          f"Calibration (written before any expert trained): alpha {json.dumps(res['calibration']['alpha'])}.", "",
          f"Figure: `{res['figure']}`", "", f"Sheet: `{res['sheet']}`"]
    (base / "d53v4c-read.md").write_text("\n".join(L) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--smoke", action="store_true")
    sub = ap.add_subparsers(dest="stage", required=True)
    for name in ("doses", "experts", "read"):
        sub.add_parser(name).add_argument("--run", required=True)
    args = ap.parse_args(argv)
    if args.smoke:
        v.set_smoke()
    if args.run not in ("paper1-d53v4c", "paper1-d53v4c-smoke") or (args.run == "paper1-d53v4c") == args.smoke:
        raise SystemExit("--run is paper1-d53v4c, or paper1-d53v4c-smoke with --smoke")
    {"doses": cmd_doses, "experts": cmd_experts, "read": cmd_read}[args.stage](args)


if __name__ == "__main__":
    main()
