#!/usr/bin/env python3
"""Paper 1, design D53 study 4b and the stronger-adversary VAE, on Coloured MNIST
(artifacts/notes/paper-1-investigation/review-experiment-designs.md, section "2026-12-10 03:49 UTC: D53 rulings after study 4 and
study 1's CLEVR read, a contact read, and study 4b", commit 627de900; the owner's yes relayed by the supervisor, 10 December). It
reuses paper1_d53v.py (study 4: the VAE, the scores, the swap gate, the expert recipe, the sampler) and paper1_d48.py (the pixel
plain sum's pictures and the seeds), and writes under /datasets/mmolefe/poe_repair_min/paper1/paper1-d53v2/.

Study 4b, as registered: on study 4's split VAE, unchanged (paper1-d53v/vae-split), a digit expert modelling only the 16 shape
numbers, told the digit, and a colour expert modelling only the 4 colour numbers, told the colour; a request (d, c) samples each
block from its own expert and decodes the joined code. The design: "the product of experts on disjoint blocks is exact, so no
corrector is needed (it would change nothing between independent blocks)". So the registered 4b read is K 0: the two experts run
as one 20-number denoiser, D(x) = (D_digit(x[:16]), D_colour(x[16:])), through D44's 32-step Heun from study 4's starting noise.
Beside it, deciding nothing: the same denoiser with D48's corrector at K 20 (size 0.05, noise seeded 200,000 + seed), since the
supervisor's relay mentions the corrector.

The stronger-adversary VAE, as offered there and approved: study 4's split VAE with the adversary trained 5 steps per encoder step
(on the batch's detached mean codes, its own Adam at 1e-3), each adversary a two-hidden-layer MLP of 256 units, given its own
label as now ((shape code, true digit) -> colour; (colour code, true colour) -> digit). The encoder step then minimises
reconstruction + KL + 10 x own-label cross-entropy - 10 x the adversaries' cross-entropy, the adversaries held fixed in that step
(the reversed gradient). Everything else is study 4's (architecture, 40 epochs, batch 256, Adam 1e-3, seed 0). Then study 4's whole
pipeline on it: the ideal-code check, the gain probe, KSG, DCI and MIG, the swap gate; if the gate passes, study 4's experts (all 20
numbers, plain sum with the corrector at K 20) and 4b's block experts, read against the same bars.

Experts in every case: paper1_d53v.train_expert (D44's EDM2 recipe adapted), on the VAE's training mean codes standardised per
number and times 0.5; 4b's experts take the 16 or 4 numbers of that same scaling.

Subcommands (run paper1-d53v2 or paper1-d53v2-smoke):
  leaky-block   4b's experts on study 4's VAE, then its samples (unseen and seen at K 0; unseen at K 20 beside)
  ideal         the ideal-code probe check (paper1_d53v.cmd_ideal) in this folder
  strong-train  the stronger-adversary VAE
  strong-scores the scores and the swap gate (paper1_d53v.cmd_scores, groups fixed 16 and 4)
  strong-experts  both expert sets on the strong VAE and their samples; records a stop if the swap gate is below 0.80
  read          the one table, the bars, the composition sheet; d53v2-read.json and d53v2-read.md
"""
import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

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

DEV = ps.DEV
ROOT = ps.PAPER1_ROOT
DESIGN = "review-experiment-designs.md, D53 rulings and study 4b (commit 627de900), on study 4 (75ec9423, 57e3af36, b64244e5)"
LEAKY_RUN = "paper1-d53v"                # study 4's folder: its VAE, its samples, its read

# ---------------------------------------------------------------------------------------------------------------------------------------
# The design, copied before anything trains

PIXEL_PLAIN_K20 = 0.637
SUPPORT_LEAD, NULL_BAND, WORSE_BELOW = 0.10, 0.05, -0.05
SWAP_GATE, GAIN_BAR = v.SWAP_GATE, v.GAIN_BAR
STUDY4_LEAKY_UNSEEN = 0.4116             # study 4's read; recomputed here and checked
BAR_TEXT = ("Each latent composition against the pixel plain sum with D48's corrector (0.637) on D44's 5,000 unseen requests, the "
            "difference per combination with the 95 percent bootstrap interval over the 50: at least 0.10 ahead with the interval "
            "above 0 passes. A pass in a separated latent (gain at most 0.03 each way) supports Bradley's condition; a pass in a "
            "latent that is not separated reads 'composes in a leaky latent' (the mechanism, not the condition). Null: within "
            "0.05. More than 0.05 behind is reported as the latent composing worse (the bars have no 'against' line). The strong "
            "latent's experts train only if its swap gate reaches 0.80, and the ideal code's gain must be at most 0.01.")
PREDICTION_DESIGN = "4b on study 4's latent: 0.75 to 0.85 on unseen pairs, above the pixel sum at about 0.7 (the design's)."
PREDICTION_BUILDER = ("The builder's, written before any read (the design gives none for the strong latent): the stronger "
                      "adversary reaches the gain bar on both sides at about 0.5; its swap gate passes at about 0.7; study 4's "
                      "experts on it compose below the pixel sum again at about 0.7 (the digit expert keeps its seen colours on "
                      "the colour numbers whatever the encoder does); 4b on it reaches 0.75 to 0.85 and passes at about 0.6, "
                      "which in a separated latent supports Bradley's condition at about 0.4 overall.")

# Fixed here
ADV_STEPS, ADV_HIDDEN, ADV_LR = 5, 256, 1e-3
SHEET_SEEDS = 4


def log(**kw):
    print(json.dumps(kw), flush=True)


def adv_mlp(i):
    return nn.Sequential(nn.Linear(i, ADV_HIDDEN), nn.ReLU(), nn.Linear(ADV_HIDDEN, ADV_HIDDEN), nn.ReLU(), nn.Linear(ADV_HIDDEN, 10))


# ---------------------------------------------------------------------------------------------------------------------------------------
# the stronger-adversary VAE


def cmd_strong_train(args):
    out = v.folder(args.run, "vae-strong")
    if (out / "codes.npz").exists():
        log(already_trained=str(out))
        return
    D = v.data()
    x = v.to_t(D["tr_x"])
    dg, co = torch.from_numpy(D["tr_d"]), torch.from_numpy(D["tr_c"])
    torch.manual_seed(v.VAE_SEED)
    vae = v.VAE().to(DEV)
    own_d, own_c = nn.Linear(v.SHAPE_DIM, 10).to(DEV), nn.Linear(v.COLOUR_DIM, 10).to(DEV)
    adv_c, adv_d = adv_mlp(v.SHAPE_DIM + 10).to(DEV), adv_mlp(v.COLOUR_DIM + 10).to(DEV)
    opt = torch.optim.Adam(list(vae.parameters()) + list(own_d.parameters()) + list(own_c.parameters()), lr=v.VAE_LR)
    aopt = torch.optim.Adam(list(adv_c.parameters()) + list(adv_d.parameters()), lr=ADV_LR)
    gen = torch.Generator().manual_seed(v.VAE_SEED)
    curve, begin = [], time.time()

    def adv_loss(s, c, db, cb):
        return (F.cross_entropy(adv_c(torch.cat([s, F.one_hot(db, 10).float()], 1)), cb)
                + F.cross_entropy(adv_d(torch.cat([c, F.one_hot(cb, 10).float()], 1)), db))

    for epoch in range(v.VAE_EPOCHS):
        order = torch.randperm(len(x), generator=gen)
        sums, n = {}, 0
        for i in range(0, len(x), v.VAE_BATCH):
            b = order[i:i + v.VAE_BATCH]
            xb, db, cb = x[b].to(DEV), dg[b].to(DEV), co[b].to(DEV)
            mu, lv = vae.encode(xb)
            s, c = mu[:, :v.SHAPE_DIM], mu[:, v.SHAPE_DIM:]
            for _ in range(ADV_STEPS):                       # the adversaries catch up on this batch's codes
                la = adv_loss(s.detach(), c.detach(), db, cb)
                aopt.zero_grad()
                la.backward()
                aopt.step()
            z = mu + (0.5 * lv).exp() * torch.randn_like(mu)
            rec = F.binary_cross_entropy_with_logits(vae.decode_logits(z), xb, reduction="none").sum((1, 2, 3)).mean()
            kl = (0.5 * (mu ** 2 + lv.exp() - 1 - lv)).sum(1).mean()
            own = F.cross_entropy(own_d(s), db) + F.cross_entropy(own_c(c), cb)
            adv = adv_loss(s, c, db, cb)
            loss = rec + kl + v.OWN_WEIGHT * own - v.ADV_WEIGHT * adv   # adversaries fixed here: only opt steps
            opt.zero_grad()
            loss.backward()
            opt.step()
            terms = {"reconstruction": rec, "kl": kl, "own": own, "adversary_after_its_steps": la, "adversary_seen_by_encoder": adv}
            for k, val in terms.items():
                sums[k] = sums.get(k, 0.0) + float(val) * len(b)
            n += len(b)
        row = {"epoch": epoch + 1, **{k: round(val / n, 4) for k, val in sums.items()}, "seconds": round(time.time() - begin, 1)}
        curve.append(row)
        log(**row)
    vae.eval()
    torch.save({"vae": vae.state_dict(), "heads": None, "arm": "strong"}, out / "vae.pt")
    np.savez(out / "codes.npz", train=v.encode_all(vae, D["tr_x"]), val=v.encode_all(vae, D["va_x"]))
    v.write_json(out / "train.json", {"arm": "strong", "curve": curve, "epochs": v.VAE_EPOCHS, "batch": v.VAE_BATCH, "lr": v.VAE_LR,
                                      "seed": v.VAE_SEED, "adversary": {"steps_per_encoder_step": ADV_STEPS, "hidden": [ADV_HIDDEN, ADV_HIDDEN],
                                                                        "lr": ADV_LR, "input": "group code and own true label"},
                                      "weights": {"own": v.OWN_WEIGHT, "adversary": v.ADV_WEIGHT},
                                      "seconds": round(time.time() - begin, 1), "device": ps.device_name(), "smoke": v.SMOKE})


def cmd_ideal(args):
    v.cmd_ideal(SimpleNamespace(run=args.run))


def cmd_strong_scores(args):
    v.cmd_scores(SimpleNamespace(run=args.run, arm="strong"))


# ---------------------------------------------------------------------------------------------------------------------------------------
# experts and sampling, for any VAE


def scaled_codes(vae_run, vae_arm):
    z = np.load(ROOT / vae_run / f"vae-{vae_arm}" / "codes.npz")["train"]
    mean, std = z.mean(0), z.std(0)
    return (z - mean) / std * v.SIGMA_DATA, mean, std


def train_set(out, kind, vae_run, vae_arm):
    """kind 'full': study 4's three experts on 20 numbers; kind 'block': 4b's digit expert on 16 and colour expert on 4."""
    if (out / "experts.json").exists():
        log(already=str(out / "experts.json"))
        return
    D = v.data()
    codes, mean, std = scaled_codes(vae_run, vae_arm)
    if v.SMOKE:                                              # a smoke's labels are the first 3,000 training pictures, in code order
        codes = codes[:len(D["tr_d"])]
    if kind == "full":
        plan = (("digit", codes, D["tr_d"]), ("colour", codes, D["tr_c"]), ("uncond", codes, None))
    else:
        plan = (("digit", codes[:, :v.SHAPE_DIM], D["tr_d"]), ("colour", codes[:, v.SHAPE_DIM:], D["tr_c"]))
    if len(codes) != len(D["tr_d"]):
        raise SystemExit("codes and training labels differ in length")
    rec = {"kind": kind, "vae": f"{vae_run}/vae-{vae_arm}", "stopped": False,
           "scale": {"mean": mean.tolist(), "std": std.tolist(), "times": v.SIGMA_DATA}, "models": {}}
    begin = time.time()
    for name, c, lab in plan:
        net, losses = v.train_expert(name, c, lab)
        torch.save(net.state_dict(), out / f"{name}.pt")
        rec["models"][name] = {"dim": int(c.shape[1]), "losses": losses}
    rec.update(seconds=round(time.time() - begin, 1), device=ps.device_name())
    v.write_json(out / "experts.json", rec)


def load_set(out):
    nets = {}
    for f in sorted(out.glob("*.pt")):
        sd = torch.load(f, map_location="cpu")
        n = v.Denoiser(0 if f.stem == "uncond" else 10, sd["inp.weight"].shape[1])
        n.load_state_dict(sd)
        nets[f.stem] = n.to(DEV).eval()
    return nets


def make_denoiser(kind, nets, d, c, n):
    if kind == "full":
        return v.latent_denoiser(nets, d, c, n)
    ld = F.one_hot(torch.full((n,), d, device=DEV), 10).float()
    lc = F.one_hot(torch.full((n,), c, device=DEV), 10).float()

    def den(x, s, step, second=False):                       # the product of experts on disjoint blocks
        return torch.cat([nets["digit"](x[:, :v.SHAPE_DIM], s, ld), nets["colour"](x[:, v.SHAPE_DIM:], s, lc)], 1)
    return den


@torch.no_grad()
def sample_set(out, kind, vae_run, vae_arm, setname, k):
    f = out / f"{setname}-k{k}.npz"
    if f.exists():
        log(already=str(f))
        return
    ex = json.loads((out / "experts.json").read_text())
    nets = load_set(out)
    vae = v.load_vae(vae_run, vae_arm)
    mean = torch.tensor(ex["scale"]["mean"], device=DEV)
    std = torch.tensor(ex["scale"]["std"], device=DEV)
    rows = v.request_rows(setname)
    pics, order, begin = [], [], time.time()
    for d, c in d48.combos_of(rows):
        ss = sorted(s for dd, cc, s in rows if (dd, cc) == (d, c))
        den = make_denoiser(kind, nets, d, c, len(ss))
        hook = ps.push_corrector(den, ss, k, v.CORR_SIZE) if k > 0 else None
        x = ps.heun(den, v.latent_start(ss), ps.sigmas(), after_step=hook)
        pics.append(v.to_uint8(vae.decode(x / v.SIGMA_DATA * std + mean)))
        order += [(d, c, s) for s in ss]
    r = np.array(order)
    np.savez(f, pictures=np.concatenate(pics), digit=r[:, 0], colour=r[:, 1], seed=r[:, 2])
    log(kind=kind, vae=vae_arm, set=setname, k=k, pictures=int(len(r)), seconds=round(time.time() - begin, 1))


DRAWS = {"full": (("unseen", 20), ("seen", 20)), "block": (("unseen", 0), ("seen", 0), ("unseen", 20))}


def cmd_leaky_block(args):
    out = v.folder(args.run, "leaky-block")
    train_set(out, "block", LEAKY_RUN, "split")
    for setname, k in DRAWS["block"]:
        sample_set(out, "block", LEAKY_RUN, "split", setname, k)


def cmd_strong_experts(args):
    sc = json.loads((ROOT / args.run / "vae-strong" / "scores.json").read_text())
    for kind in ("full", "block"):
        out = v.folder(args.run, f"strong-{kind}")
        if not sc["swap"]["passes"] and not v.SMOKE:          # a smoke goes past the gate to check the code after it
            v.write_json(out / "experts.json", {"kind": kind, "stopped": True,
                                                "reason": f"strong swap gate {sc['swap']['both_right']} below {SWAP_GATE}"})
            log(stopped=f"strong {kind}: swap gate below 0.80")
            continue
        train_set(out, kind, args.run, "strong")
        for setname, k in DRAWS[kind]:
            sample_set(out, kind, args.run, "strong", setname, k)


# ---------------------------------------------------------------------------------------------------------------------------------------
# the read


def outcome(lead, lo, separated):
    if lead >= SUPPORT_LEAD and lo > 0:
        return "supports Bradley's condition" if separated else "composes in a leaky latent (the mechanism, not the condition)"
    if abs(lead) <= NULL_BAND:
        return "null"
    if lead < WORSE_BELOW:
        return "composes worse than the pixel sum"
    return "between the bars"


def cmd_read(args):
    base = v.folder(args.run)
    if (base / "d53v2-read.json").exists():
        raise SystemExit("d53v2-read.json exists")
    scorer = d44.load_scorer()
    combos = v.unseen_pairs()
    boot = np.random.default_rng(v.BOOTSTRAP_SEED).integers(0, len(combos), size=(v.BOOTSTRAP, len(combos)))
    rows = {s: v.request_rows(s) for s in ("unseen", "seen")}
    lab = {s: (np.array([r[0] for r in rows[s]]), np.array([r[1] for r in rows[s]])) for s in rows}

    def read_pics(x, setname):
        pd_, pc_ = d44.score(scorer, x)
        dd, cc = lab[setname]
        return (pd_ == dd) & (pc_ == cc), pd_ == dd, pc_ == cc

    def from_npz(f, setname):
        z = np.load(f)
        at = {int(s): i for i, s in enumerate(z["seed"])}
        return z["pictures"][np.array([at[s] for *_, s in rows[setname]])]

    pixel = {s: d48.arm_pictures("plain", 20, s, rows[s]) for s in rows}
    px_both = read_pics(pixel["unseen"], "unseen")[0]
    per_p = d44.per_combo_shares(px_both, *lab["unseen"], combos)
    leaky_sc = json.loads((ROOT / LEAKY_RUN / "vae-split" / "scores.json").read_text())
    strong_sc_f = base / "vae-strong" / "scores.json"
    strong_sc = json.loads(strong_sc_f.read_text())
    lat = {"leaky": leaky_sc, "strong": strong_sc}
    entries = (("Study 4: all-20 experts, plain sum, corrector K 20", "leaky", ROOT / LEAKY_RUN / "samples", "k20"),
               ("Study 4b: block experts, K 0 (registered)", "leaky", base / "leaky-block", "k0"),
               ("Study 4: all-20 experts, plain sum, corrector K 20", "strong", base / "strong-full", "k20"),
               ("Study 4b: block experts, K 0 (registered)", "strong", base / "strong-block", "k0"))
    table, pics_for_sheet = [], {}
    for name, latent, folder, kk in entries:
        sc = lat[latent]
        g = sc["gain_probe"]
        row = {"experiment": name, "latent": "study 4's split VAE (leaky)" if latent == "leaky" else "stronger-adversary VAE",
               "gain_colour_from_shape": g["colour_from_shape_code"]["gain"], "gain_digit_from_colour": g["digit_from_colour_code"]["gain"],
               "separated": sc["separated"], "swap_gate": sc["swap"]["both_right"], "swap_gate_passes": sc["swap"]["passes"]}
        exf = folder / "experts.json" if latent == "strong" or "block" in str(folder) else ROOT / LEAKY_RUN / "experts" / "experts.json"
        ex = json.loads(exf.read_text()) if exf.exists() else {"stopped": True, "reason": "no experts"}
        if ex.get("stopped"):
            row.update(stopped=True, reason=ex.get("reason"))
            table.append(row)
            continue
        if folder.name == "samples":                         # study 4's own files
            fu, fs = folder / f"unseen-{kk}.npz", folder / "seen-k20.npz"
        else:
            fu, fs = folder / f"unseen-{kk}.npz", folder / f"seen-{kk}.npz"
        xu, xs = from_npz(fu, "unseen"), from_npz(fs, "seen")
        b, dr, cr = read_pics(xu, "unseen")
        per = d44.per_combo_shares(b, *lab["unseen"], combos)
        diff = per - per_p
        di = v.bootstrap_interval(diff, boot)
        lead = float(diff.mean())
        row.update(stopped=False, unseen_both_right=round(float(b.mean()), 5), unseen_interval=v.bootstrap_interval(per, boot),
                   digit_right=round(float(dr.mean()), 5), colour_right=round(float(cr.mean()), 5),
                   seen_both_right=round(float(read_pics(xs, "seen")[0].mean()), 5),
                   minus_pixel=round(lead, 5), minus_pixel_interval=di,
                   passes_lead=bool(lead >= SUPPORT_LEAD and di[0] > 0), outcome=outcome(lead, di[0], sc["separated"]))
        if "block" in str(folder):
            f20 = folder / "unseen-k20.npz"
            if f20.exists():
                row["beside_with_corrector_k20_unseen_both_right"] = round(float(read_pics(from_npz(f20, "unseen"), "unseen")[0].mean()), 5)
        if latent == "leaky" and folder.name == "samples" and not v.SMOKE and abs(row["unseen_both_right"] - STUDY4_LEAKY_UNSEEN) > 5e-4:
            raise SystemExit(f"study 4's pictures re-score to {row['unseen_both_right']}, not {STUDY4_LEAKY_UNSEEN}")
        pics_for_sheet[(name, latent)] = xu
        table.append(row)
        log(**{k: row[k] for k in ("experiment", "latent", "unseen_both_right", "minus_pixel", "outcome")})
    res = {"design": DESIGN, "bars": BAR_TEXT, "prediction_design": PREDICTION_DESIGN, "prediction_builder": PREDICTION_BUILDER,
           "smoke": v.SMOKE, "pixel_plain_sum_k20": {"unseen_both_right": round(float(px_both.mean()), 5),
                                                    "interval": v.bootstrap_interval(per_p, boot),
                                                    "seen_both_right": round(float(read_pics(pixel["seen"], "seen")[0].mean()), 5)},
           "table": table,
           "strong_latent": {"train_final_epoch": json.loads((base / "vae-strong" / "train.json").read_text())["curve"][-1],
                             "dci": strong_sc["dci"], "mig": strong_sc["mig"], "independence": strong_sc["independence"],
                             "gain_probe": strong_sc["gain_probe"], "swap": strong_sc["swap"]},
           "ideal_reference": {k: json.loads((base / "ideal" / "ideal.json").read_text())[k]
                               for k in ("gain_probe", "dci", "mig", "probe_check_passes")},
           "bootstrap": f"{v.BOOTSTRAP} resamples of the 50 unseen combinations (seed {v.BOOTSTRAP_SEED}), 95 percent percentile"}
    # the sheet: one unseen pair per digit, the same first seeds for every system
    names = [n for n, _ in d44.PALETTE]
    du, cu = lab["unseen"]
    cols = [("Pixel plain sum", pixel["unseen"])] + [(f"{'Leaky' if l == 'leaky' else 'Strong'}: {'4b' if '4b' in n else '4'}", x)
                                                     for (n, l), x in pics_for_sheet.items()]
    tiles, labels = [], []
    for d, c in v.first_pair_per_digit():
        m = np.flatnonzero((du == d) & (cu == c))[:SHEET_SEEDS]
        r = []
        for _, x in cols:
            r += list(x[m]) + [None]
        tiles.append(r)
        labels.append(f"{d} in {names[c]}")
    heads = []
    for t, _ in cols:
        heads += [t] + [""] * len(m)
    v.sheet_png(base / "d53v2-composition-sheet.png", tiles, labels, heads)
    res["sheet"] = str(base / "d53v2-composition-sheet.png")
    v.write_json(base / "d53v2-read.json", res)
    write_md(base, res)


def write_md(base, res):
    p = res["pixel_plain_sum_k20"]
    L = ["# D53 study 4b and the stronger-adversary VAE: read", "", f"Design: {res['design']}.", "", f"Bars: {res['bars']}", "",
         f"Prediction: {res['prediction_design']} {res['prediction_builder']}", ""]
    if res["smoke"]:
        L += ["**SMOKE RUN: sizes shrunk, nothing here is a result.**", ""]
    L += [f"Pixel plain sum with D48's corrector at K 20, the comparison for every row: unseen both right {p['unseen_both_right']} "
          f"{p['interval']}, seen {p['seen_both_right']}.", "",
          "| Experiment | Latent | Gain colour / digit (bar 0.03) | Swap gate (0.80) | Unseen both right [95%] | Digit / colour right | "
          "Seen both right | Minus pixel [95%] | Outcome |", "|---|---|---|---|---|---|---|---|---|"]
    for r in res["table"]:
        head = (f"| {r['experiment']} | {r['latent']} | {r['gain_colour_from_shape']:.3f} / {r['gain_digit_from_colour']:.3f} "
                f"({'separated' if r['separated'] else 'not separated'}) | {r['swap_gate']:.3f} |")
        if r["stopped"]:
            L.append(head + f" stopped: {r['reason']} | | | | |")
        else:
            L.append(head + f" {r['unseen_both_right']:.4f} {r['unseen_interval']} | {r['digit_right']:.3f} / {r['colour_right']:.3f} | "
                     f"{r['seen_both_right']:.3f} | {r['minus_pixel']:+.4f} {r['minus_pixel_interval']} | {r['outcome']} |")
    for r in res["table"]:
        if "beside_with_corrector_k20_unseen_both_right" in r:
            L.append(f"\nBeside, deciding nothing: {r['experiment']} on the {r['latent']} with D48's corrector at K 20: unseen both "
                     f"right {r['beside_with_corrector_k20_unseen_both_right']}.")
    s, ir = res["strong_latent"], res["ideal_reference"]
    L += ["", "## The stronger-adversary latent beside the ideal code", "",
          "| Latent | DCI D / C / I | MIG | KSG nats (within-cell 95th) | Discriminator nats (95th) | Reconstructions both right |",
          "|---|---|---|---|---|---|",
          f"| Ideal code | {ir['dci']['disentanglement']:.3f} / {ir['dci']['completeness']:.3f} / "
          f"{ir['dci']['informativeness_test_accuracy']['mean']:.3f} | {ir['mig']['mig']:.3f} | | | |",
          f"| Stronger adversary | {s['dci']['disentanglement']:.3f} / {s['dci']['completeness']:.3f} / "
          f"{s['dci']['informativeness_test_accuracy']['mean']:.3f} | {s['mig']['mig']:.3f} | {s['independence'].get('ksg_nats')} "
          f"({s['independence'].get('ksg_shuffles_95th')}) | {s['independence'].get('discriminator_nats')} "
          f"({s['independence'].get('discriminator_baseline_95th')}) | {s['swap']['reconstruction_of_validation_both_right']} |", "",
          f"Ideal code probe check (gain at most 0.01 each way): {ir['probe_check_passes']}. Final training epoch of the stronger "
          f"adversary: {json.dumps(s['train_final_epoch'])}.", "", f"Sheet: `{res['sheet']}`"]
    (base / "d53v2-read.md").write_text("\n".join(L) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--smoke", action="store_true")
    sub = ap.add_subparsers(dest="stage", required=True)
    for name in ("leaky-block", "ideal", "strong-train", "strong-scores", "strong-experts", "read"):
        sub.add_parser(name).add_argument("--run", required=True)
    args = ap.parse_args(argv)
    if args.smoke:
        v.set_smoke()
    if args.run not in ("paper1-d53v2", "paper1-d53v2-smoke") or (args.run == "paper1-d53v2") == args.smoke:
        raise SystemExit("--run is paper1-d53v2, or paper1-d53v2-smoke with --smoke")
    {"leaky-block": cmd_leaky_block, "ideal": cmd_ideal, "strong-train": cmd_strong_train, "strong-scores": cmd_strong_scores,
     "strong-experts": cmd_strong_experts, "read": cmd_read}[args.stage](args)


if __name__ == "__main__":
    main()
