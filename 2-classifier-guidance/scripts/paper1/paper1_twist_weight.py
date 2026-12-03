#!/usr/bin/env python3
"""Paper 1, P1-bk: a classifier on noisy pictures whose log-odds become an extra particle weight on top of P1-bj (b).

What it is trained to tell apart. Positives: the joint training scenes (paper1-pack-joint4-touching/s1, count-<k>/<index>.png, k red
and k blue objects, touching). Negatives: pictures drawn by the corrected sampler P1-bj (b) moves its particles with (B442's
centre-head correction twice per step, layout repair at step 14 held 8, EDM2's stochastic sampler at S_churn 40, one particle, equal
weights: paper1_fk_product.py sample --base corrected --particles 1 --equal-weights), at seeds 30,000,000 and up, which no tuning,
evaluation, check, negatives or best-of-N try seed reaches. Both are noised to the same level: x = x0 + sigma n, n standard normal,
sigma log-uniform on [0.002, 80 (1 + 0.414)] (the sampler's levels, including the churned ones), fresh per example and per epoch.
At its optimum a classifier trained this way, with each (count, class) cell weighted to the same total, returns
logit = log q_joint,sigma(x | k) - log q_corrected,sigma(x | k), the twist a twisted sequential Monte Carlo sampler with the corrected
sampler as proposal needs (twisted_smc/twist.py says the same for Paper 2's SDXL twist).

The network. Paper 2's TwistHead (poe_repair/experiments/twisted_smc/twist.py), unchanged, with 3 input channels (the noisy picture
scaled by EDM2's c_in(sigma) = 1 / sqrt(sigma^2 + 0.25)), its timestep input given the noise level as
1000 (ln sigma - ln 0.002) / (ln 113.14 - ln 0.002), and its conditioning vector the asked count as a one-hot of 3.

Held-out accuracy. Every tenth picture of each class and count (sorted file order, index mod 10 = 0) is held out of training. After
training, each held-out picture is noised at each of the 32 sampler levels with 4 fixed noise draws; accuracy (logit above 0 means
joint) is reported per level, as plain accuracy and as balanced accuracy (the mean of the two classes' accuracies), with the counts.
Written to accuracy.json before the twist is used anywhere.

  python paper1_twist_weight.py train --run paper1-p1bk-twist --negatives /datasets/.../paper1-p1bk-negatives/rows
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
from PIL import Image

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO))
import paper1_sample as ps  # noqa: E402
from poe_repair.experiments.twisted_smc.twist import TwistHead  # noqa: E402

DEV = ps.DEV
ROOT = ps.PAPER1_ROOT
POSITIVES = ROOT / "paper1-pack-joint4-touching" / "s1"
SIGMA_LO, SIGMA_HI = 0.002, 80.0 * math.sqrt(2)          # 113.14: sigma 80 churned by gamma 0.414
SIGMA_DATA = 0.5
HOLD_NTH = 10


def sigma_feature(sigma):
    return 1000.0 * (torch.log(sigma) - math.log(SIGMA_LO)) / (math.log(SIGMA_HI) - math.log(SIGMA_LO))


def count_cond(k, n, device=None):
    return F.one_hot(torch.full((n,), k - 1, device=device or DEV), 3).float()


def log_psi(head, x, sigma, cond):
    """The twist's logit per row for noisy pictures x (n, 3, 64, 64) at noise level sigma (a number or 0-d tensor)."""
    s = torch.as_tensor(sigma, dtype=torch.float32, device=x.device).expand(len(x))
    return head((x.float() / (s ** 2 + SIGMA_DATA ** 2).sqrt().view(-1, 1, 1, 1)), sigma_feature(s), cond)


def load_twist(path):
    ck = torch.load(path, map_location="cpu")
    head = TwistHead(**ck["config"])
    head.load_state_dict(ck["head"])
    head = head.to(DEV).eval().requires_grad_(False)
    return head, {"path": str(path), "config": ck["config"], "heldout_balanced_accuracy_mean": ck.get("heldout_balanced_accuracy_mean")}


def load_folder(folder, k):
    files = sorted((Path(folder) / f"count-{k}").glob("*.png"))
    if not files:
        raise SystemExit(f"no pictures in {folder}/count-{k}")
    imgs = np.stack([np.asarray(Image.open(f).convert("RGB")) for f in files])
    x = torch.from_numpy(imgs).permute(0, 3, 1, 2).float() / 127.5 - 1.0     # EDM2's encoder: uint8 to -1 to 1
    return x, [f.name for f in files]


def cmd_train(args):
    torch.manual_seed(args.seed)
    gen = torch.Generator().manual_seed(args.seed)
    folder = ps.run_dir(args)
    xs, ys, ks, held = [], [], [], []
    cells = {}
    for k in (1, 2, 3):
        for label, src in ((1, args.positives), (0, args.negatives)):
            x, names = load_folder(src, k)
            h = torch.tensor([i % HOLD_NTH == 0 for i in range(len(x))])
            xs.append(x)
            ys.append(torch.full((len(x),), label))
            ks.append(torch.full((len(x),), k))
            held.append(h)
            cells[f"count-{k}/{'joint' if label else 'corrected'}"] = {"pictures": len(x), "held_out": int(h.sum()), "folder": str(src)}
    x, y, kk, held = torch.cat(xs), torch.cat(ys), torch.cat(ks), torch.cat(held)
    tr, te = torch.nonzero(~held)[:, 0], torch.nonzero(held)[:, 0]
    # each (count, class) cell carries the same total weight in the loss
    w = torch.zeros(len(x))
    for k in (1, 2, 3):
        for label in (0, 1):
            sel = (kk == k) & (y == label) & ~held
            w[sel] = 1.0 / sel.sum()
    w = w / w[tr].mean()
    config = {"in_channels": 3, "width": args.width, "cond_dim": 3, "time_dim": 128, "emb_dim": 256, "dropout": args.dropout,
              "num_blocks": 4}
    head = TwistHead(**config).to(DEV)
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=1e-4)
    per_epoch = len(tr) // args.batch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.epochs * per_epoch, pct_start=0.05)
    xd, yd, kd, wd = x.to(DEV), y.float().to(DEV), kk.to(DEV), w.to(DEV)
    log, begin = [], time.time()
    for ep in range(args.epochs):
        head.train()
        perm = tr[torch.randperm(len(tr), generator=gen)]
        tot = 0.0
        for b in range(per_epoch):
            ids = perm[b * args.batch:(b + 1) * args.batch].to(DEV)
            u = torch.rand(len(ids), generator=gen).to(DEV)
            sigma = torch.exp(math.log(SIGMA_LO) + u * (math.log(SIGMA_HI) - math.log(SIGMA_LO)))
            noisy = xd[ids] + sigma.view(-1, 1, 1, 1) * torch.randn(xd[ids].shape, generator=gen).to(DEV)
            logit = head(noisy / (sigma ** 2 + SIGMA_DATA ** 2).sqrt().view(-1, 1, 1, 1), sigma_feature(sigma),
                         F.one_hot(kd[ids] - 1, 3).float())
            loss = (F.binary_cross_entropy_with_logits(logit, yd[ids], reduction="none") * wd[ids]).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += float(loss)
        row = {"epoch": ep, "train_loss": round(tot / per_epoch, 4), "seconds": round(time.time() - begin, 1)}
        print(json.dumps(row), flush=True)
        log.append(row)
    head.eval()
    sig = ps.sigmas()[:ps.STEPS]
    tgen = torch.Generator().manual_seed(args.seed + 99)
    per_level = []
    with torch.no_grad():
        for i, s in enumerate(sig):
            correct = {0: 0, 1: 0}
            total = {0: 0, 1: 0}
            for draw in range(args.test_draws):
                for b in range(0, len(te), 512):
                    ids = te[b:b + 512]
                    noise = torch.randn(x[ids].shape, generator=tgen).to(DEV)
                    lg = log_psi(head, xd[ids.to(DEV)] + s * noise, s, F.one_hot(kd[ids.to(DEV)] - 1, 3).float())
                    pred = (lg > 0).long().cpu()
                    for label in (0, 1):
                        sel = y[ids] == label
                        correct[label] += int((pred[sel] == label).sum())
                        total[label] += int(sel.sum())
            acc = (correct[0] + correct[1]) / (total[0] + total[1])
            bal = 0.5 * (correct[0] / total[0] + correct[1] / total[1])
            per_level.append({"step": i, "sigma": round(float(s), 5), "accuracy": round(acc, 4), "balanced_accuracy": round(bal, 4),
                              "joint_accuracy": round(correct[1] / total[1], 4), "corrected_accuracy": round(correct[0] / total[0], 4)})
    res = {"cells": cells, "held_out_rule": f"index mod {HOLD_NTH} = 0 within each (count, class), sorted file order",
           "held_out_pictures": {"joint": int((y[te] == 1).sum()), "corrected": int((y[te] == 0).sum())},
           "test_draws_per_level": args.test_draws, "per_level": per_level,
           "balanced_accuracy_mean_over_levels": round(float(np.mean([r["balanced_accuracy"] for r in per_level])), 4),
           "config": config, "settings": {k: v for k, v in vars(args).items()}, "train_log": log,
           "weights": sum(p.numel() for p in head.parameters()), "seconds": round(time.time() - begin, 1), "device": ps.device_name()}
    torch.save({"head": {k: v.cpu() for k, v in head.state_dict().items()}, "config": config,
                "heldout_balanced_accuracy_mean": res["balanced_accuracy_mean_over_levels"], "accuracy": per_level}, folder / "twist.pt")
    (folder / "accuracy.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k not in ("train_log",)}, indent=1))


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)
    p = sub.add_parser("train")
    p.add_argument("--run", required=True)
    p.add_argument("--root", default=str(ROOT))
    p.add_argument("--positives", default=str(POSITIVES))
    p.add_argument("--negatives", required=True, help="a folder holding count-<k>/ pictures from the corrected sampler")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--test-draws", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    {"train": cmd_train}[args.stage](args)


if __name__ == "__main__":
    main()
