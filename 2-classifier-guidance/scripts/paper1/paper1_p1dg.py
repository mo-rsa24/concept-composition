#!/usr/bin/env python3
"""Paper 1, P1-dg: a measurement with no bar that separates two readings of why P1-df's discriminator gate failed (supervisor page,
2026-12-05 02:08 UTC, the entry 'CT9 closes: P1-df's discriminator gate FAILS'). Numbers only; no verdict is written by this file.

The two readings: (i) the frozen best correction's one-step guess at sigma below 1 really is indistinguishable from a real scene;
(ii) this discriminator and loss collapse to a constant output whatever the input (P1-df's hinge loss settled at 2.00, the value of
a constant output inside the margin).

Reused, not copied: paper1_p1df_gate.py at 5e71ff42 (seeded_disc, frozen_guess, build_heldout, score_heldout, auc, load_everything;
through it P1-ci's PatchDisc, R1 schedule and Adam betas) and investigation/qi_measure.py (QI5's DINOv2 features, kernel, kid_from
and bootstrap). Nothing in either file is changed.

THE FOUR ITEMS AND EVERY CHOICE, fixed here and committed before any number:

Common to every training (items 1 to 3): P1-df setting 1's discriminator: PatchDisc with starting weights from torch.manual_seed(seed +
6000), seed 0; Adam lr 2e-3, betas (0, 0.99); 64 real and 64 fake pictures per update; 5,000 updates; a held-out reading at update 0
and every 500 updates (11 readings), each reporting balanced accuracy (real right when its mean patch score is above 0, fake when
below 0; mean of the two), real and fake accuracy, mean scores, and the ROC area of the mean patch score, on sigma below 1 (and in
P1-df's sigma bands, and at sigma 1 or above where any); the training loss, mean scores, training accuracy and R1 averaged over each
500-update block.
  loss 'hinge' (item 1): relu(1 - s_real).mean() + relu(1 + s_fake).mean() over patches, R1 on real every 4 updates as
      4 * 0.5 * 1.0 * |d mean-score / d y|^2 (P1-df setting 1 exactly). A constant output inside the margin gives 2.0.
  loss 'bce' (items 2 and 3): the image's logit is its mean patch score (the quantity every reading thresholds at 0);
      BCE-with-logits(logit_real, 1) + BCE-with-logits(logit_fake, 0), batch means; no R1. A constant output gives 2 ln 2 = 1.386.

Items 1 and 2 data (subcommand 'finals'): fake = B442's finished single-try pictures already on disk from P1-cj's states job,
  paper1-p1cj-states/c<k>/count-<k>/<seed>.png, seeds 60000 to 61023 (1,024: 342 at count 1, 341 at counts 2 and 3). These seeds lie
  outside the tuning (10000s, holding the 384), evaluation (20000s, holding the 626) and check (30000s) sets and every other seed range
  the paper1 scripts use; they are not filtered to touching cases (paper1_methodc_push.py's docstring). No new sampling.
  Real = the 6,546 training scenes of the centre run's split (paper1_rollout_train.load_data, the real pool P1-df trained on; the 728
  held-out scenes are not used here). Both sides go through paper1_disc.load_folder's conversion (8-bit PNG to -1..1), so neither side
  carries a quantisation difference.
  Hold-out: per count, a fixed permutation (numpy default_rng(SPLIT_SEED = 8000)) holds out floor(0.2 n) of the fakes (68, 68, 68:
  204) and floor(0.2 n) of that count's real scenes; the held-out READING uses all 204 held-out fakes and, per count, as many held-out
  real scenes as held-out fakes at that count (the first ones of the same permutation), paired one to one by position.
  Training batches: 64 fakes drawn uniformly from the training fakes (generator seeded seed), then for each fake one training real of
  the same count drawn uniformly (same generator), so each batch's count mix is equal on both sides and a count cue cannot separate.
  Two noise arms:
    'clean'    no noise: both sides as they are, the discriminator's sigma input set to 0.002 (the sampler's final sigma; the
               conditioning takes log sigma, so 0 is not allowed).
    'renoised' both sides re-noised as P1-df did: per update sigma ~ paper1_interaction.draw_sigma (P1-df's training draws, all
               levels, shared by the real and fake halves), y = x + sigma n with n_r, n_f from the discriminator's generator (seed +
               6000). Held-out: each held-out pair at 4 fixed sigma draws (draw_sigma, generator seeded 12345, P1-df's validation
               seed) re-noised with a generator seeded 7000 (P1-df's held-out re-noise seed); the reading is on the pairs with sigma
               below 1, as P1-df's was.
  Arms run in this order into <run>/<loss>-<noise>: hinge-clean, hinge-renoised (item 1), bce-clean, bce-renoised (item 2).
Item 3 (subcommand 'guess'): P1-df's exact data: paper1_p1df_gate.load_everything (the frozen best correction's D_new, the 6,546
  training scenes, the same draw_update and re-noise generators in the same call order, the same 2,016 held-out pairs with sigma
  below 1), with loss 'bce' and no R1; everything else as P1-df setting 1. --loss hinge with --r1 1.0 reproduces P1-df setting 1, and
  is used only by the debug job to check that this trainer matches P1-df's first block (d_loss 2.22969 over updates 1 to 50).
Item 4 (subcommand 'kid'): the KID floor with QI5's features (DINOv2 ViT-B/14 with registers, class token, 64 to 224 bicubic, ImageNet
  normalisation), kernel ((x.y)/d + 1)^3, unbiased squared MMD with same-picture pairs left out (qi_measure.kid_from), 2,000 bootstrap
  replicates from a generator seeded qi_measure.SEED, percentile 95 percent interval, reported x1000.
  Pairs: (a) the 728 held-out real joint renders split in two random halves of 364 by numpy default_rng(s).permutation(728), first
  364 against the rest, for s = 0, 1, 2; (b) a random 728 of the 6,546 training joint renders (default_rng(0).choice, no
  replacement) against the 728 held-out.
  Weighting: QI5 weights the real side to the evaluation's count mix (134, 236, 256) and leaves the generated side unweighted because
  it already has that mix. Here both sides are real renders with the real count mix, so BOTH sides are weighted to the evaluation's mix
  (w = evaluation share of the count / that set's share of the count): point estimate with both weights, bootstrap drawing each side
  with probability proportional to its weight (QI5's real-side resampling, applied to both). The unweighted KID with uniform bootstrap
  is reported beside it.

Subcommands:
  finals  --run <run> [--arms hinge-clean,hinge-renoised,bce-clean,bce-renoised] [--updates 5000 --eval-every 500 --block-every 500]
  guess   --run <run> [--loss bce --r1 0] [--updates 5000 --eval-every 500 --block-every 500]
  kid     --run <run> [--boot 2000]
Every subcommand refuses to write into a folder that already holds its result (nothing is overwritten).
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
sys.path.insert(0, str(HERE / "investigation"))
import paper1_sample as ps  # noqa: E402
import paper1_disc as pdisc  # noqa: E402
import paper1_interaction as pi  # noqa: E402
import paper1_rollout_train as pr  # noqa: E402
import paper1_adversarial_ft as adv  # noqa: E402
import paper1_p1df_gate as gate  # noqa: E402

DEV = ps.DEV
ROOT = ps.PAPER1_ROOT
CODE = "P1-dg"
DISC_LR = gate.SETTINGS[0]["disc_lr"]          # 2e-3, P1-df setting 1
R1_HINGE = gate.SETTINGS[0]["r1"]              # 1.0, P1-df setting 1
FINALS = ROOT / "paper1-p1cj-states"
FINAL_SEEDS = (60000, 61023)
SPLIT_SEED = 8000
HOLD_FRACTION = 0.2
CLEAN_SIGMA = ps.SIGMA_MIN                     # 0.002
HELD_DRAWS = pi.VAL_DRAWS                      # 4
HELD_SIGMA_SEED = pi.VAL_SEED                  # 12345
HELD_RENOISE_SEED = gate.HELDOUT_RENOISE_SEED  # 7000
ARMS = ["hinge-clean", "hinge-renoised", "bce-clean", "bce-renoised"]


# ---------------------------------------------------------------------------------------------------------------------------------------
# The trainer shared by items 1 to 3


def loss_of(kind, sr, sf):
    if kind == "hinge":
        return F.relu(1 - sr).mean() + F.relu(1 + sf).mean()
    lr_, lf_ = sr.mean((1, 2)), sf.mean((1, 2))
    return F.binary_cross_entropy_with_logits(lr_, torch.ones_like(lr_)) + F.binary_cross_entropy_with_logits(lf_, torch.zeros_like(lf_))


def train(folder, seed, loss_kind, r1_weight, updates, eval_every, block_every, batch_fn, held, extra=None):
    """batch_fn() -> (y_real, y_fake, sigma) on DEV for one update; held = (real, fake, sigma) for gate.score_heldout."""
    if (folder / "result.json").exists() or (folder / "heldout.jsonl").exists():
        raise SystemExit(f"{folder} already holds a run (nothing is overwritten)")
    folder.mkdir(parents=True, exist_ok=True)
    disc = gate.seeded_disc(seed)
    opt = torch.optim.Adam(disc.parameters(), lr=DISC_LR, betas=adv.ADV_D_BETAS)
    first_weight = float(next(disc.parameters()).flatten()[:4].sum())
    readings, blocks, rows = [], [], []
    h_log, b_log = open(folder / "heldout.jsonl", "w"), open(folder / "blocks.jsonl", "w")

    def reading(update):
        disc.eval()
        r = {"update": update, **gate.score_heldout(disc, held)}
        disc.train()
        readings.append(r)
        h_log.write(json.dumps(r) + "\n")
        h_log.flush()
        b = r["below_1"]
        print(json.dumps({"run": folder.name, "update": update, "heldout_bacc_below_1": b["balanced_accuracy"], "auc": b["auc"],
                          "real_score": b["real_score"], "fake_score": b["fake_score"]}), flush=True)

    reading(0)
    begin = time.time()
    for update in range(1, updates + 1):
        y_r, y_f, sigma = batch_fn()
        opt.zero_grad(set_to_none=True)
        sr, sf = disc(y_r, sigma), disc(y_f, sigma)
        loss = loss_of(loss_kind, sr, sf)
        loss.backward()
        rec = {"loss": float(loss.detach())}
        if r1_weight > 0 and update % adv.ADV_R1_EVERY == 0:
            yg = y_r.detach().requires_grad_(True)
            g, = torch.autograd.grad(disc(yg, sigma).mean((1, 2)).sum(), yg, create_graph=True)
            r1 = adv.ADV_R1_EVERY * 0.5 * r1_weight * g.pow(2).flatten(1).sum(1).mean()
            r1.backward()
            rec["r1"] = float(r1.detach())
        opt.step()
        pr_, pf_ = sr.detach().mean((1, 2)), sf.detach().mean((1, 2))
        rec.update({"real_score": float(pr_.mean()), "fake_score": float(pf_.mean()),
                    "acc": float(0.5 * ((pr_ > 0).float().mean() + (pf_ < 0).float().mean()))})
        rows.append(rec)
        if update % block_every == 0:
            blk = {"updates": [update - block_every + 1, update], "seconds": round(time.time() - begin, 1)}
            for k in ("loss", "real_score", "fake_score", "acc", "r1"):
                vals = [r[k] for r in rows if k in r]
                blk[k] = round(float(np.mean(vals)), 6) if vals else None
            rows = []
            blocks.append(blk)
            b_log.write(json.dumps(blk) + "\n")
            b_log.flush()
            print(json.dumps({"run": folder.name, **blk}), flush=True)
        if update % eval_every == 0 or update == updates:
            reading(update)
    h_log.close()
    b_log.close()
    torch.save(disc.state_dict(), folder / f"disc-u{updates}.pt")
    result = {"code": CODE, "run": str(folder), "loss": loss_kind, "r1_weight": r1_weight, "disc_lr": DISC_LR, "betas": adv.ADV_D_BETAS,
              "updates": updates, "eval_every": eval_every, "block_every": block_every, "seed": seed,
              "disc_init_seed": seed + adv.ADV_SEED_OFFSET, "disc_init_check": round(first_weight, 6),
              "seconds": round(time.time() - begin, 1), "heldout_pairs": int(len(held[0])),
              "heldout_pairs_below_1": int((held[2] < gate.GATE_SIGMA_MAX).sum()),
              "curve_below_1": [{"update": r["update"], **{k: r["below_1"][k] for k in
                                 ("balanced_accuracy", "acc_real", "acc_fake", "real_score", "fake_score", "auc")}}
                                for r in readings],
              "blocks": blocks, "readings_full": readings, "device": ps.device_name(), **(extra or {})}
    (folder / "result.json").write_text(json.dumps(result, indent=1) + "\n")
    return result


# ---------------------------------------------------------------------------------------------------------------------------------------
# Items 1 and 2: B442's finished pictures against real training scenes


def load_finals():
    xs, cs, names = [], [], []
    for k in (1, 2, 3):
        x, c, n = pdisc.load_folder(FINALS / f"c{k}")
        xs.append(x)
        cs.append(c)
        names += n
    x, c = torch.cat(xs), torch.cat(cs)
    seeds = [pdisc.file_number(n) for n in names]
    if len(x) != 1024 or min(seeds) != FINAL_SEEDS[0] or max(seeds) != FINAL_SEEDS[1] or len(set(seeds)) != 1024:
        raise SystemExit(f"expected B442's 1,024 finals at seeds {FINAL_SEEDS}; found {len(x)} ({min(seeds)} to {max(seeds)})")
    return x, c, seeds


def hold_out(counts, rng):
    """Per count, a permutation; the first floor(0.2 n) held out. Returns (train indices, held-out indices per count in order)."""
    train, held = [], {}
    for k in (1, 2, 3):
        idx = np.nonzero(counts.numpy() == k)[0]
        perm = idx[rng.permutation(len(idx))]
        h = int(math.floor(HOLD_FRACTION * len(idx)))
        held[k] = perm[:h].tolist()
        train += perm[h:].tolist()
    return sorted(train), held


def finals_data(seed):
    fx, fc, seeds = load_finals()
    rx, rc, _, _, record = pr.load_data()
    rng = np.random.default_rng(SPLIT_SEED)
    f_tr, f_ho = hold_out(fc, rng)
    r_tr, r_ho = hold_out(rc, rng)
    ho_f, ho_r = [], []
    for k in (1, 2, 3):
        ho_f += f_ho[k]
        ho_r += r_ho[k][:len(f_ho[k])]
    split = {"fake_pictures": len(fx), "fake_seeds": f"{FINAL_SEEDS[0]}-{FINAL_SEEDS[1]}", "fake_source": str(FINALS),
             "fake_train": len(f_tr), "fake_heldout": len(ho_f), "real_pool": len(rx), "real_train": len(r_tr),
             "real_heldout_pool": sum(len(v) for v in r_ho.values()), "real_heldout_read": len(ho_r),
             "heldout_per_count": {k: len(f_ho[k]) for k in (1, 2, 3)}, "split_seed": SPLIT_SEED,
             "fake_counts": {k: int((fc == k).sum()) for k in (1, 2, 3)}, "real_counts": {k: int((rc == k).sum()) for k in (1, 2, 3)},
             "real_split_record": record}
    return fx, fc, rx, rc, f_tr, r_tr, ho_f, ho_r, split


def finals_held(fx, rx, ho_f, ho_r, noise):
    real, fake = rx[ho_r].to(DEV), fx[ho_f].to(DEV)
    if noise == "clean":
        return real, fake, torch.full((len(real),), CLEAN_SIGMA, device=DEV)
    g = torch.Generator().manual_seed(HELD_SIGMA_SEED)
    real, fake = real.repeat(HELD_DRAWS, 1, 1, 1), fake.repeat(HELD_DRAWS, 1, 1, 1)
    sigma = pi.draw_sigma(len(real), g).to(DEV)
    rg = torch.Generator().manual_seed(HELD_RENOISE_SEED)
    n_r, n_f = torch.randn(real.shape, generator=rg).to(DEV), torch.randn(real.shape, generator=rg).to(DEV)
    s4 = sigma.view(-1, 1, 1, 1)
    return real + s4 * n_r, fake + s4 * n_f, sigma


def finals_batches(fx, fc, rx, rc, f_tr, r_tr, noise, seed, batch):
    gen = torch.Generator().manual_seed(seed)
    dgen = torch.Generator().manual_seed(seed + adv.ADV_SEED_OFFSET)
    f_tr_t = torch.tensor(f_tr)
    r_by_k = {k: torch.tensor([i for i in r_tr if int(rc[i]) == k]) for k in (1, 2, 3)}

    def batch_fn():
        fi = f_tr_t[torch.randint(len(f_tr_t), (batch,), generator=gen)]
        ri = torch.empty(batch, dtype=torch.long)
        for j, k in enumerate(fc[fi].tolist()):
            pool = r_by_k[k]
            ri[j] = pool[torch.randint(len(pool), (1,), generator=gen)]
        y_r, y_f = rx[ri].to(DEV), fx[fi].to(DEV)
        if noise == "clean":
            return y_r, y_f, torch.full((batch,), CLEAN_SIGMA, device=DEV)
        sigma = pi.draw_sigma(batch, gen).to(DEV)
        n_r = torch.randn(y_r.shape, generator=dgen).to(DEV)
        n_f = torch.randn(y_f.shape, generator=dgen).to(DEV)
        s4 = sigma.view(-1, 1, 1, 1)
        return y_r + s4 * n_r, y_f + s4 * n_f, sigma

    return batch_fn


def cmd_finals(args):
    folder = ps.run_dir(args)
    fx, fc, rx, rc, f_tr, r_tr, ho_f, ho_r, split = finals_data(args.seed)
    print(json.dumps({k: v for k, v in split.items() if k != "real_split_record"}), flush=True)
    out = {}
    for arm in args.arms.split(","):
        loss_kind, noise = arm.split("-")
        r1 = R1_HINGE if loss_kind == "hinge" else 0.0
        held = finals_held(fx, rx, ho_f, ho_r, noise)
        fn = finals_batches(fx, fc, rx, rc, f_tr, r_tr, noise, args.seed, args.batch)
        res = train(folder / arm, args.seed, loss_kind, r1, args.updates, args.eval_every, args.block_every, fn, held,
                    extra={"item": 1 if loss_kind == "hinge" else 2, "noise": noise, "clean_sigma": CLEAN_SIGMA, "split": split})
        out[arm] = {"curve_below_1": res["curve_below_1"], "blocks": [{k: b[k] for k in ("updates", "loss", "real_score", "fake_score")}
                                                                     for b in res["blocks"]]}
    (folder / f"summary-{args.arms.replace(',', '+')}.json").write_text(json.dumps({"code": CODE, "split": split, "arms": out}, indent=1) + "\n")


# ---------------------------------------------------------------------------------------------------------------------------------------
# Item 3: P1-df's one-step guesses with the BCE head


def cmd_guess(args):
    folder = ps.run_dir(args)
    tr_x, tr_c, nets, model, held, record = gate.load_everything(args)
    print(json.dumps(record), flush=True)
    gen = torch.Generator().manual_seed(args.seed)
    rgen = torch.Generator().manual_seed(args.seed + pr.ROLLOUT_SEED_OFFSET)
    dgen = torch.Generator().manual_seed(args.seed + adv.ADV_SEED_OFFSET)

    def batch_fn():
        idx, sigma, noise, _, _ = pr.draw_update(gen, rgen, len(tr_x), args.batch, "control")
        x0, count = tr_x[idx].to(DEV), tr_c[idx].to(DEV)
        sigma, noise = sigma.to(DEV), noise.to(DEV)
        n_r = torch.randn(x0.shape, generator=dgen).to(DEV)
        n_f = torch.randn(x0.shape, generator=dgen).to(DEV)
        d_new = gate.frozen_guess(nets, model, x0, count, sigma, noise)
        s4 = sigma.view(-1, 1, 1, 1)
        return x0 + s4 * n_r, d_new + s4 * n_f, sigma

    train(folder, args.seed, args.loss, args.r1, args.updates, args.eval_every, args.block_every, batch_fn, held,
          extra={"item": 3, "data": "P1-df's exact data (paper1_p1df_gate.load_everything and its draw order)", **record})


# ---------------------------------------------------------------------------------------------------------------------------------------
# Item 4: the KID floor


def cmd_kid(args):
    import paper1_count_read as pcr
    import qi_measure as qm
    folder = ps.run_dir(args)
    if (folder / "kid.json").exists():
        raise SystemExit(f"{folder}/kid.json exists (nothing is overwritten)")
    held_names = qm.real_names()
    all_names = [f"count-{k}/{p.name}" for k in (1, 2, 3) for p in sorted((qm.REAL_PACK / f"count-{k}").glob("*.png"))]
    train_names = sorted(set(all_names) - set(held_names))
    if len(held_names) != 728 or len(train_names) != 6546:
        raise SystemExit(f"expected 728 held-out and 6,546 training renders, found {len(held_names)} and {len(train_names)}")
    pick = sorted(np.random.default_rng(0).choice(len(train_names), 728, replace=False).tolist())
    t728 = [train_names[i] for i in pick]
    qm._cache["p1dg_train728"] = pcr.load_paths([qm.REAL_PACK / n for n in t728])
    f_real = qm.features("real")
    f_train = qm.features("p1dg_train728")
    k_real = qm.counts_of("real")
    k_train = np.array([int(n.split("/")[0].split("-")[1]) for n in t728])
    k_eval = qm.counts_of("ours_s0")

    def weights(k):
        return np.array([(k_eval == c).mean() / (k == c).mean() for c in k])

    def kid2(fx, fy, kx, ky):
        fx, fy = fx.to(DEV), fy.to(DEV)
        d = fx.shape[1]
        kern = lambda a, b: (a @ b.T / d + 1) ** 3
        Kxx, Kyy, Kxy = kern(fx, fx), kern(fy, fy), kern(fx, fy)
        nx, ny = len(fx), len(fy)
        wx = torch.tensor(weights(kx), dtype=torch.float64, device=DEV)
        wy = torch.tensor(weights(ky), dtype=torch.float64, device=DEV)
        ax, ay = torch.arange(nx, device=DEV), torch.arange(ny, device=DEV)
        mx = (ax[:, None] != ax[None, :]).double()
        my = (ay[:, None] != ay[None, :]).double()
        wxx, wyy = wx[:, None] * wx[None, :] * mx, wy[:, None] * wy[None, :] * my
        kid_w = float((Kxx * wxx).sum() / wxx.sum() + (Kyy * wyy).sum() / wyy.sum()
                      - 2 * (wx[:, None] * Kxy * wy[None, :]).sum() / (wx.sum() * wy.sum()))
        kid_u = qm.kid_from(Kxx, Kyy, Kxy, ax, ay)
        g = torch.Generator(device=DEV).manual_seed(qm.SEED)
        px, py = wx / wx.sum(), wy / wy.sum()
        bw, bu = [], []
        for _ in range(args.boot):
            bw.append(qm.kid_from(Kxx, Kyy, Kxy, torch.multinomial(px, nx, replacement=True, generator=g),
                                  torch.multinomial(py, ny, replacement=True, generator=g)))
            bu.append(qm.kid_from(Kxx, Kyy, Kxy, torch.randint(0, nx, (nx,), generator=g, device=DEV),
                                  torch.randint(0, ny, (ny,), generator=g, device=DEV)))
        pct = lambda v: [round(float(np.percentile(v, q)) * 1000, 4) for q in (2.5, 97.5)]
        return {"n_x": nx, "n_y": ny, "counts_x": {c: int((kx == c).sum()) for c in (1, 2, 3)},
                "counts_y": {c: int((ky == c).sum()) for c in (1, 2, 3)},
                "kid_x1000": round(kid_w * 1000, 4), "ci95_x1000": pct(bw),
                "kid_unweighted_x1000": round(kid_u * 1000, 4), "ci95_unweighted_x1000": pct(bu)}

    out = {"code": CODE, "item": 4, "rule": "QI5's features, kernel, kid_from and bootstrap (2,000, seed qi_measure.SEED); both sides "
           "weighted to the evaluation count mix (see the docstring); unweighted beside it", "boot": args.boot,
           "features": str(qm.DINO_WEIGHTS), "evaluation_counts": {c: int((k_eval == c).sum()) for c in (1, 2, 3)}, "pairs": {}}
    for s in (0, 1, 2):
        perm = np.random.default_rng(s).permutation(len(k_real))
        a, b = np.sort(perm[:364]), np.sort(perm[364:])
        r = kid2(f_real[a], f_real[b], k_real[a], k_real[b])
        out["pairs"][f"heldout_half_vs_half_seed{s}"] = r
        print(json.dumps({"pair": f"heldout_half_vs_half_seed{s}", **r}), flush=True)
    r = kid2(f_train, f_real, k_train, k_real)
    out["pairs"]["train728_vs_heldout728"] = {**r, "train728_draw": "numpy default_rng(0).choice(6546, 728, replace=False)"}
    print(json.dumps({"pair": "train728_vs_heldout728", **r}), flush=True)
    (folder / "kid.json").write_text(json.dumps(out, indent=1) + "\n")


# ---------------------------------------------------------------------------------------------------------------------------------------


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)

    def common(p):
        p.add_argument("--run", required=True)
        p.add_argument("--root", default=str(ROOT))
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--batch", type=int, default=pi.BATCH)
        p.add_argument("--updates", type=int, default=gate.GATE_UPDATES)
        p.add_argument("--eval-every", type=int, default=gate.GATE_EVAL_EVERY)
        p.add_argument("--block-every", type=int, default=gate.GATE_EVAL_EVERY)

    p = sub.add_parser("finals")
    common(p)
    p.add_argument("--arms", default=",".join(ARMS))
    p = sub.add_parser("guess")
    common(p)
    p.add_argument("--red-net", default=str(ps.RED_NET))
    p.add_argument("--blue-net", default=str(ps.BLUE_NET))
    p.add_argument("--empty-net", default=str(ps.EMPTY_NET))
    p.add_argument("--edm2", default=str(ps.EDM2_DIR))
    p.add_argument("--start", default=str(pr.START))
    p.add_argument("--positives", default=str(pr.POSITIVES))
    p.add_argument("--loss", choices=("bce", "hinge"), default="bce")
    p.add_argument("--r1", type=float, default=0.0)
    p = sub.add_parser("kid")
    p.add_argument("--run", required=True)
    p.add_argument("--root", default=str(ROOT))
    p.add_argument("--boot", type=int, default=2000)
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    {"finals": cmd_finals, "guess": cmd_guess, "kid": cmd_kid}[args.stage](args)


if __name__ == "__main__":
    main()
