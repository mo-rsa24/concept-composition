#!/usr/bin/env python3
"""Paper 1, CT9 revision 1, P1-df part (a): the discriminator gate (supervisor page, 2026-12-04 21:04 UTC, the entry 'CT9: P1-ci, the
adversarial fine-tune, FAILS'). No fine-tune runs before this gate passes.

Why: P1-ci's patch discriminator never learned (balanced accuracy on low-noise pairs at most 0.504, real and fake mean scores equal),
so no adversarial gradient reached the correction, and its starting weights were unseeded. This file trains the same discriminator,
seeded, against a FROZEN correction, and asks whether it can tell the correction's one-step guess from a real scene on held-out
scenes before any fine-tune leans on it.

What is the same as P1-ci (paper1_adversarial_ft.py at 3c85a333, imported, not copied):
  the architecture (PatchDisc: 16 by 16 grid of scores, each from a 16 by 16 pixel patch, conditioned on sigma; 1,175,681 weights);
  the inputs: real = the clean training scene x0 re-noised to the example's training sigma, x0 + sigma n_r; fake = the corrected
  one-step guess D_new at that sigma re-noised the same way, D_new + sigma n_f (P1-ci's matched re-noising, kept so the gate's
  discriminator is the one part (b) warm-starts); D_new from paper1_interaction.training_loss(..., return_d=True), the exact call
  P1-ci's fine-tune makes, one application of delta;
  the draws: scene indices, sigmas and noise from paper1_rollout_train.draw_update with the CPU generator seeded --seed (0), the
  control's own draws; n_r and n_f from the discriminator's generator seeded --seed + 6000;
  the loss: hinge on the mean over patches, R1 on real every 4 updates as 4 * 0.5 * R1 weight * |d score / d y|^2, Adam betas (0, 0.99),
  batch 64; the training split only (the centre run's 6,546 training scenes; paper1_rollout_train.load_data checks the split).
What differs (the registered changes): the correction is frozen (paper1-methodA-joint4-w192-u48k-centre/interaction.pt, the best
correction; its centre head plays no part in D_new); the discriminator's starting weights are seeded (torch.manual_seed(--seed + 6000)
immediately before PatchDisc is built); and at most two settings from {discriminator learning rate x10, R1 weight /10}.

THE GATE RULE (fixed here, committed before any run):
  setting 1: discriminator learning rate 2e-3 (P1-ci's 2e-4 x 10), R1 weight 1.0 (P1-ci's);
  setting 2, run only if setting 1 misses: learning rate 2e-3 and R1 weight 0.1 (P1-ci's 1.0 / 10).
  Each setting trains 5,000 updates. Every 500 updates (10 readings) it is scored on the held-out set below.
  A setting passes if any of its 10 readings has held-out balanced accuracy on sigma below 1 of at least 0.80.
  The gate passes if setting 1 passes, or else setting 2 passes; it fails if neither does, and then CT9 closes with no fine-tune.
  The discriminator part (b) warm-starts from: the passing setting's weights at its reading with the highest held-out balanced
  accuracy (the earliest such reading on a tie).
Held-out set: the 728 held-out scenes of the centre run's split, at the four fixed (sigma, noise) draws per scene its validation loss
uses (paper1_interaction.validation_set, seed 12345), keeping the pairs with sigma below 1 (about 69 percent of the 2,912). The fake
is the frozen D_new at that (sigma, noise); both sides are re-noised with draws from a generator seeded 7,000, fixed for both
settings, so every reading of every setting scores the same pictures.
Balanced accuracy: a real picture is called right when its mean patch score is above 0, a fake when below 0; the mean of the real
and fake accuracies. Recorded beside it, not part of the rule: real and fake accuracies, mean scores, the area under the ROC curve
of the mean score (threshold-free), and the balanced accuracy in sigma bands [0, 0.1), [0.1, 0.3), [0.3, 0.6), [0.6, 1), and on the
held-out pairs with sigma 1 or above.

Subcommands:
  train  one setting: --disc-lr, --r1, --updates, --eval-every into --run; writes heldout.jsonl, blocks.jsonl, disc-u<update>.pt at
         every reading, result.json. Used by the gate and for a short debug.
  gate   the rule above: setting 1 into <run>/s1-lr2e-3-r1-1, setting 2 (if needed) into <run>/s2-lr2e-3-r1-0.1, gate.json at <run>.

Usage (through paper1_gpu.sbatch on batch; launch_p1df.sh holds the real lines):
  python paper1_p1df_gate.py gate --run paper1-p1df-gate
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paper1_sample as ps  # noqa: E402
import paper1_disc as pdisc  # noqa: E402
import paper1_interaction as pi  # noqa: E402
import paper1_rollout_train as pr  # noqa: E402
import paper1_adversarial_ft as adv  # noqa: E402

DEV = ps.DEV
ROOT = ps.PAPER1_ROOT
CODE = "P1-df gate"
GATE_BAR = 0.80
GATE_SIGMA_MAX = 1.0
GATE_UPDATES = 5000
GATE_EVAL_EVERY = 500
SETTINGS = [{"name": "s1-lr2e-3-r1-1", "label": "discriminator learning rate x10", "disc_lr": adv.ADV_D_LR * 10, "r1": adv.ADV_R1},
            {"name": "s2-lr2e-3-r1-0.1", "label": "discriminator learning rate x10 and R1 weight /10", "disc_lr": adv.ADV_D_LR * 10,
             "r1": adv.ADV_R1 / 10}]
HELDOUT_RENOISE_SEED = 7000
BANDS = [(0.0, 0.1), (0.1, 0.3), (0.3, 0.6), (0.6, 1.0)]
CHUNK = 32


def seeded_disc(seed):
    """P1-ci's PatchDisc with its starting weights drawn from torch's generator seeded seed + ADV_SEED_OFFSET."""
    torch.manual_seed(seed + adv.ADV_SEED_OFFSET)
    return adv.PatchDisc().to(DEV)


@torch.no_grad()
def frozen_guess(nets, model, x0, count, sigma, noise):
    """The frozen correction's D_new at (x0 + sigma noise), by the fine-tune's own call, in chunks."""
    out = []
    for c in torch.arange(len(x0), device=x0.device).chunk(max(1, math.ceil(len(x0) / CHUNK))):
        _, d = pi.training_loss(nets, model, x0[c], count[c], sigma[c], noise[c], return_d=True)
        out.append(d.float())
    return torch.cat(out)


@torch.no_grad()
def build_heldout(nets, model, val):
    """Real and fake pictures for every held-out (scene, draw) pair, re-noised with the fixed generator; all sigmas kept, the
    rule reads sigma < GATE_SIGMA_MAX."""
    x0, counts, sigma, noise = val
    gen = torch.Generator().manual_seed(HELDOUT_RENOISE_SEED)
    n_r, n_f = torch.randn(x0.shape, generator=gen), torch.randn(x0.shape, generator=gen)
    reals, fakes = [], []
    for i in range(0, len(x0), 128):
        xb, cb, sb, nb = (t[i:i + 128].to(DEV) for t in (x0, counts, sigma, noise))
        d = frozen_guess(nets, model, xb, cb, sb, nb)
        s4 = sb.view(-1, 1, 1, 1)
        reals.append(xb.float() + s4 * n_r[i:i + 128].to(DEV))
        fakes.append(d + s4 * n_f[i:i + 128].to(DEV))
    return torch.cat(reals), torch.cat(fakes), sigma.to(DEV)


def auc(pos, neg):
    """Area under the ROC curve: the chance a real picture scores above a fake one (ties count half)."""
    s = torch.cat([pos, neg]).double()
    order = s.argsort()
    ranks = torch.empty_like(s)
    ranks[order] = torch.arange(1, len(s) + 1, dtype=torch.float64, device=s.device)
    _, inv = s.unique(return_inverse=True)                  # average ranks over ties
    total = torch.zeros(int(inv.max()) + 1, dtype=torch.float64, device=s.device).scatter_add_(0, inv, ranks)
    count = torch.zeros_like(total).scatter_add_(0, inv, torch.ones_like(ranks))
    ranks = (total / count)[inv]
    n1, n0 = len(pos), len(neg)
    return float((ranks[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


@torch.no_grad()
def score_heldout(disc, held):
    real, fake, sigma = held
    sr, sf = [], []
    for i in range(0, len(real), 256):
        sr.append(disc(real[i:i + 256], sigma[i:i + 256]).mean((1, 2)))
        sf.append(disc(fake[i:i + 256], sigma[i:i + 256]).mean((1, 2)))
    sr, sf = torch.cat(sr), torch.cat(sf)

    def read(mask):
        if int(mask.sum()) == 0:
            return None
        ar, af = float((sr[mask] > 0).float().mean()), float((sf[mask] < 0).float().mean())
        return {"pairs": int(mask.sum()), "balanced_accuracy": round(0.5 * (ar + af), 5), "acc_real": round(ar, 5),
                "acc_fake": round(af, 5), "real_score": round(float(sr[mask].mean()), 5), "fake_score": round(float(sf[mask].mean()), 5),
                "auc": round(auc(sr[mask], sf[mask]), 5)}

    below = sigma < GATE_SIGMA_MAX
    out = {"below_1": read(below), "at_or_above_1": read(~below)}
    for lo, hi in BANDS:
        out[f"band_{lo}_{hi}"] = read((sigma >= lo) & (sigma < hi))
    return out


def train_setting(args, folder, nets, model, tr_x, tr_c, held, disc_lr, r1_weight, updates, eval_every, wb=None, label="",
                  step0=0):
    """One setting: the discriminator alone against the frozen correction. Returns the result record."""
    if (folder / "heldout.jsonl").exists() or (folder / "result.json").exists():
        raise SystemExit(f"{folder} already holds a run (nothing is overwritten)")
    folder.mkdir(parents=True, exist_ok=True)
    disc = seeded_disc(args.seed)
    opt = torch.optim.Adam(disc.parameters(), lr=disc_lr, betas=adv.ADV_D_BETAS)
    dgen = torch.Generator().manual_seed(args.seed + adv.ADV_SEED_OFFSET)
    gen = torch.Generator().manual_seed(args.seed)
    rgen = torch.Generator().manual_seed(args.seed + pr.ROLLOUT_SEED_OFFSET)
    first_weight = float(next(disc.parameters()).flatten()[:4].sum())
    readings, blocks, rows = [], [], []
    h_log, b_log = open(folder / "heldout.jsonl", "w"), open(folder / "blocks.jsonl", "w")

    def reading(update):
        disc.eval()
        r = {"update": update, **score_heldout(disc, held)}
        disc.train()
        readings.append(r)
        h_log.write(json.dumps(r) + "\n")
        h_log.flush()
        torch.save(disc.state_dict(), folder / f"disc-u{update}.pt")
        b = r["below_1"]
        print(json.dumps({"setting": folder.name, "update": update, "heldout_balanced_accuracy_below_1": b["balanced_accuracy"],
                          "acc_real": b["acc_real"], "acc_fake": b["acc_fake"], "auc": b["auc"]}), flush=True)
        if wb is not None:
            wb.log({f"{label}/heldout_bacc_below1": b["balanced_accuracy"], f"{label}/heldout_auc_below1": b["auc"],
                    f"{label}/update": update}, step=step0 + update)

    reading(0)
    begin = time.time()
    for update in range(1, updates + 1):
        idx, sigma, noise, _, _ = pr.draw_update(gen, rgen, len(tr_x), args.batch, "control")
        x0, count = tr_x[idx].to(DEV), tr_c[idx].to(DEV)
        sigma, noise = sigma.to(DEV), noise.to(DEV)
        n_r = torch.randn(x0.shape, generator=dgen).to(DEV)
        n_f = torch.randn(x0.shape, generator=dgen).to(DEV)
        d_new = frozen_guess(nets, model, x0, count, sigma, noise)
        s4 = sigma.view(-1, 1, 1, 1)
        y_r, y_f = x0 + s4 * n_r, d_new + s4 * n_f
        opt.zero_grad(set_to_none=True)
        sr, sf = disc(y_r, sigma), disc(y_f, sigma)
        loss = F.relu(1 - sr).mean() + F.relu(1 + sf).mean()
        loss.backward()
        rec = {"d_loss": float(loss.detach())}
        if update % adv.ADV_R1_EVERY == 0:
            yg = y_r.detach().requires_grad_(True)
            g, = torch.autograd.grad(disc(yg, sigma).mean((1, 2)).sum(), yg, create_graph=True)
            r1 = adv.ADV_R1_EVERY * 0.5 * r1_weight * g.pow(2).flatten(1).sum(1).mean()
            r1.backward()
            rec["r1"] = float(r1.detach())
        opt.step()
        pr_, pf_ = sr.detach().mean((1, 2)), sf.detach().mean((1, 2))
        right_r, right_f = (pr_ > 0).float(), (pf_ < 0).float()
        rec.update({"real_score": float(pr_.mean()), "fake_score": float(pf_.mean()), "acc": float(0.5 * (right_r.mean() + right_f.mean()))})
        for name, m in (("acc_low", sigma <= adv.ACC_SIGMA_MAX), ("acc_below_1", sigma < GATE_SIGMA_MAX)):
            if bool(m.any()):
                rec[name] = float(0.5 * (right_r[m].mean() + right_f[m].mean()))
        rows.append(rec)
        if update % adv.ACC_EVERY == 0:
            blk = {"update": update, "seconds": round(time.time() - begin, 1)}
            for k in ("d_loss", "real_score", "fake_score", "acc", "acc_low", "acc_below_1"):
                vals = [r[k] for r in rows if k in r]
                blk[k] = round(float(np.mean(vals)), 5) if vals else None
            r1s = [r["r1"] for r in rows if "r1" in r]
            blk["r1"] = round(float(np.mean(r1s)), 6) if r1s else None
            rows = []
            blocks.append(blk)
            b_log.write(json.dumps(blk) + "\n")
            b_log.flush()
            if wb is not None:
                wb.log({**{f"{label}/train_{k}": v for k, v in blk.items() if k not in ("update", "seconds") and v is not None},
                        f"{label}/update": update}, step=step0 + update)
        if update % eval_every == 0 or update == updates:
            reading(update)
    h_log.close()
    b_log.close()
    best = max(readings, key=lambda r: (r["below_1"]["balanced_accuracy"], -r["update"]))
    result = {"code": CODE, "setting": folder.name, "disc_lr": disc_lr, "r1_weight": r1_weight, "updates": updates,
              "eval_every": eval_every, "seed": args.seed, "disc_init_seed": args.seed + adv.ADV_SEED_OFFSET,
              "disc_init_check": round(first_weight, 6), "seconds": round(time.time() - begin, 1),
              "seconds_per_update": round((time.time() - begin) / max(1, updates), 4),
              "heldout_curve_below_1": [{"update": r["update"], **{k: r["below_1"][k] for k in
                                         ("balanced_accuracy", "acc_real", "acc_fake", "real_score", "fake_score", "auc")}}
                                        for r in readings],
              "best_reading": {"update": best["update"], "balanced_accuracy_below_1": best["below_1"]["balanced_accuracy"],
                               "weights": str(folder / f"disc-u{best['update']}.pt")},
              "reaches_bar": best["below_1"]["balanced_accuracy"] >= GATE_BAR, "bar": GATE_BAR,
              "readings_full": readings, "device": ps.device_name()}
    (folder / "result.json").write_text(json.dumps(result, indent=1) + "\n")
    return result


def load_everything(args):
    tr_x, tr_c, _, val, data_record = pr.load_data(pdisc.resolve(args.root, args.positives), pdisc.resolve(args.root, args.start))
    nets, _ = ps.load_three(args)
    model, _, start_record = pr.load_start(pdisc.resolve(args.root, args.start))
    model.eval().requires_grad_(False)
    held = build_heldout(nets, model, val)
    return tr_x, tr_c, nets, model, held, {**data_record, "start": str(pdisc.resolve(args.root, args.start)),
                                           "start_update": start_record["update"], "heldout_pairs": int(len(held[0])),
                                           "heldout_pairs_below_1": int((held[2] < GATE_SIGMA_MAX).sum())}


def open_wandb(args, settings):
    if not args.wandb:
        return None
    try:
        import wandb
        return wandb.init(entity=pi.WANDB_ENTITY, project=pi.WANDB_PROJECT, job_type="paper1-disc-gate", config=settings,
                          name=f"P1-df gate: {args.run}", group="method improvements", tags=["P1-df", "gate"],
                          notes="P1-df (CT9 revision 1) part (a): P1-ci's patch discriminator, seeded, trained against the frozen "
                                "best correction's one-step guesses and real scenes; gate held-out balanced accuracy >= 0.80 on "
                                "sigma < 1 within 5,000 updates (supervisor page, 2026-12-04 21:04 UTC).")
    except Exception as error:
        print(json.dumps({"wandb": f"not logging: {error}"}), flush=True)
        return None


def cmd_train(args):
    folder = ps.run_dir(args)
    tr_x, tr_c, nets, model, held, record = load_everything(args)
    print(json.dumps(record), flush=True)
    r = train_setting(args, folder, nets, model, tr_x, tr_c, held, args.disc_lr, args.r1, args.updates, args.eval_every)
    print(json.dumps({k: r[k] for k in ("setting", "best_reading", "reaches_bar", "seconds_per_update")}), flush=True)


def cmd_gate(args):
    folder = ps.run_dir(args)
    if (folder / "gate.json").exists():
        raise SystemExit(f"{folder}/gate.json exists (nothing is overwritten)")
    tr_x, tr_c, nets, model, held, record = load_everything(args)
    settings = {"code": CODE, "bar": GATE_BAR, "sigma_max": GATE_SIGMA_MAX, "updates": GATE_UPDATES, "eval_every": GATE_EVAL_EVERY,
                "settings": SETTINGS, "seed": args.seed, "batch": args.batch, "heldout_renoise_seed": HELDOUT_RENOISE_SEED, **record}
    print(json.dumps(settings), flush=True)
    wb = open_wandb(args, settings)
    results, chosen = [], None
    for i, s in enumerate(SETTINGS):
        r = train_setting(args, folder / s["name"], nets, model, tr_x, tr_c, held, s["disc_lr"], s["r1"], GATE_UPDATES,
                          GATE_EVAL_EVERY, wb=wb, label=f"s{i + 1}", step0=i * (GATE_UPDATES + 1))
        results.append({"setting": s, "best_reading": r["best_reading"], "reaches_bar": r["reaches_bar"],
                        "heldout_curve_below_1": r["heldout_curve_below_1"], "seconds": r["seconds"]})
        if r["reaches_bar"]:
            chosen = {"setting": s, "warm_start_weights": r["best_reading"]["weights"], "reading_update": r["best_reading"]["update"],
                      "heldout_balanced_accuracy_below_1": r["best_reading"]["balanced_accuracy_below_1"]}
            break
    gate = {"code": CODE, "rule": f"a setting passes if any of its {GATE_UPDATES // GATE_EVAL_EVERY} readings (every "
                                  f"{GATE_EVAL_EVERY} updates) has held-out balanced accuracy on sigma < {GATE_SIGMA_MAX} of at least "
                                  f"{GATE_BAR}; setting 2 runs only if setting 1 misses; warm start = best reading of the passing setting",
            "passes": chosen is not None, "chosen": chosen, "results": results, "settings_record": settings,
            "device": ps.device_name(), "wandb_run": wb.url if wb is not None else None}
    (folder / "gate.json").write_text(json.dumps(gate, indent=1) + "\n")
    print(json.dumps({"gate_passes": gate["passes"], "chosen": chosen,
                      "best_per_setting": [(x["setting"]["name"], x["best_reading"]) for x in results]}), flush=True)
    if wb is not None:
        wb.summary["gate_passes"] = gate["passes"]
        wb.finish()


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)

    def common(p):
        p.add_argument("--run", required=True)
        p.add_argument("--root", default=str(ROOT))
        p.add_argument("--red-net", default=str(ps.RED_NET))
        p.add_argument("--blue-net", default=str(ps.BLUE_NET))
        p.add_argument("--empty-net", default=str(ps.EMPTY_NET))
        p.add_argument("--edm2", default=str(ps.EDM2_DIR))
        p.add_argument("--start", default=str(pr.START))
        p.add_argument("--positives", default=str(pr.POSITIVES))
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--batch", type=int, default=pi.BATCH)
        p.add_argument("--no-wandb", dest="wandb", action="store_false")

    p = sub.add_parser("train")
    common(p)
    p.add_argument("--disc-lr", type=float, required=True)
    p.add_argument("--r1", type=float, required=True)
    p.add_argument("--updates", type=int, required=True)
    p.add_argument("--eval-every", type=int, required=True)
    p = sub.add_parser("gate")
    common(p)
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    {"train": cmd_train, "gate": cmd_gate}[args.stage](args)


if __name__ == "__main__":
    main()
