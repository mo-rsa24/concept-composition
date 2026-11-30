#!/usr/bin/env python3
"""Dial probe D4 (supervisor page, 2026-11-30 12:55 UTC): a count adapter on the red expert.

A rank-4 LoRA on every MPConv layer of the red expert's U-Net, trained briefly on the red expert's own drawings whose red count
matches the asked count, at high noise levels only; then the red expert alone is sampled with the adapter's strength scaled.
The evidence rule, written before any run: red 3-object accuracy rises with strength (about 0.64 at strength 0).

The adapter. EDM2's MPConv computes w = normalize(W) * gain / sqrt(fan_in) (networks_edm2.py MPConv.forward); the adapter adds
s * (B @ A) reshaped to W's shape to normalize(W) before the gain scaling, so the low-rank change is measured in the same units
as the normalised weights (each element about 1). A (rank by fan_in) starts as a standard normal draw, B (out by rank) at zero, so
an untrained adapter changes nothing. The strength s acts only while sigma is at or above the band's low end (BAND, 4.5 by
default, the high-noise band of paper1_interaction.py train --high-noise-band); below it, and at strength 0, the layer runs its own
forward unchanged, so strength 0 is the red expert exactly.

Subcommands (outputs under --root/--run, /datasets/mmolefe/poe_repair_min/dial-probes/d4 by default):
  draw    red alone at --seeds for each count, through paper1_sample's Heun sampler and starting noise (as paper1_sample.py lone):
          count-<k>/<seed>.png and x0-count-<k>.pt (the final samples before decoding, the training targets).
  filter  paper1_count_read's counter on the drawings: keep a drawing at asked count k when its red count is k and its blue count
          is 0; keep.json lists the kept seeds and the share kept per count.
  train   the adapter on the kept drawings: EDM2's loss lambda(sigma) (D - x0)^2 with sigma log-uniform on the band, the red expert
          told the drawing's count, Adam at --lr, --batch pictures an update, until --minutes of wall clock or --max-updates.
          lora.pt and train.json (loss per block of 100 updates).
  sample  red alone at --strengths on split seeds (as paper1_count_read read chooses them): s-<strength>/count-<k>/<seed>.png,
          and own-count.json, the share of pictures whose red count equals the asked count, per strength and count.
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
import paper1_count_read as pcr  # noqa: E402

DEV = ps.DEV
ROOT = Path("/datasets/mmolefe/poe_repair_min/dial-probes/d4")
RANK, BAND, LR, BATCH = 4, (4.5, 80.0), 1e-4, 64
STATE = {"strength": 0.0}


def attach_lora(net, rank=RANK, seed=0):
    """Rank-`rank` adapters on every MPConv of net; returns the list of (name, module). Strength is read from STATE."""
    from training.networks_edm2 import normalize
    gen = torch.Generator().manual_seed(seed)
    layers = []
    for name, m in net.named_modules():
        if type(m).__name__ != "MPConv":
            continue
        w = m.weight
        m.lora_A = torch.nn.Parameter(torch.randn(rank, w[0].numel(), generator=gen).to(w.device))
        m.lora_B = torch.nn.Parameter(torch.zeros(w.shape[0], rank, device=w.device))
        orig = m.forward

        def forward(x, gain=1, m=m, orig=orig):
            s = STATE["strength"]
            if s == 0:
                return orig(x, gain)
            w = normalize(m.weight.to(torch.float32))
            w = (w + s * (m.lora_B @ m.lora_A).reshape(w.shape)) * (gain / np.sqrt(w[0].numel()))
            w = w.to(x.dtype)
            if w.ndim == 2:
                return x @ w.t()
            return F.conv2d(x, w, padding=(w.shape[-1] // 2,))
        m.forward = forward
        layers.append((name, m))
    return layers


def lora_state(layers):
    return {name: {"A": m.lora_A.detach().cpu(), "B": m.lora_B.detach().cpu()} for name, m in layers}


def load_red(args):
    ps.use_edm2(args.edm2)
    net, encoder = ps.load_net(args.red_net)
    return net, encoder


def gated(net, labels, strength, lo):
    """Red's denoiser for heun with the adapter at `strength` only while sigma >= lo."""
    def denoise(z, s, step, second):
        STATE["strength"] = strength if float(s) >= lo else 0.0
        return net(z, s.expand(len(z)), labels)
    return denoise


@torch.no_grad()
def cmd_draw(args):
    folder = ps.run_dir(args)
    net, encoder = load_red(args)
    t = ps.sigmas()
    seeds = ps.parse_seeds(args.seeds)
    begin = time.time()
    for k in ps.parse_counts(args.counts):
        x0s = []
        for batch in ps.batches(seeds, args.batch):
            x, _ = ps.starting_noise(batch)
            labels = ps.one_hot(k, len(batch))
            x = ps.heun(lambda z, s, step, second: net(z, s.expand(len(z)), labels), x, t)
            ps.save(ps.to_uint8(encoder, x), folder / f"count-{k}", batch)
            x0s.append(x.half().cpu())
        torch.save({"seeds": seeds, "x0": torch.cat(x0s)}, folder / f"x0-count-{k}.pt")
    ps.log_json(folder, "timing", {"stage": "d4-draw", "seeds": args.seeds, "seconds": round(time.time() - begin, 1),
                                   "device": ps.device_name()})


def cmd_filter(args):
    folder = ps.run_dir(args)
    empty = ps.load_mean_empty(args.mean_empty)
    out = {"rule": "kept when the red count is the asked count and the blue count is 0 (paper1_count_read count_objects)"}
    for k in ps.parse_counts(args.counts):
        seeds = torch.load(folder / f"x0-count-{k}.pt")["seeds"]
        rc, bc = pcr.count_objects(ps.load_pictures(folder / f"count-{k}", seeds), empty)
        keep = [s for s, r, b in zip(seeds, rc, bc) if r == k and b == 0]
        out[f"count-{k}"] = {"drawn": len(seeds), "kept": len(keep), "share": round(len(keep) / len(seeds), 4), "seeds": keep}
        print(k, len(keep), len(seeds), flush=True)
    (folder / "keep.json").write_text(json.dumps(out, indent=1) + "\n")


def cmd_train(args):
    folder = ps.run_dir(args)
    net, _ = load_red(args)
    keep = json.loads((folder / "keep.json").read_text())
    xs, ks = [], []
    for k in ps.parse_counts(args.counts):
        d = torch.load(folder / f"x0-count-{k}.pt")
        idx = [d["seeds"].index(s) for s in keep[f"count-{k}"]["seeds"]]
        xs.append(d["x0"][idx].float())
        ks += [k] * len(idx)
    x_all, k_all = torch.cat(xs).to(DEV), torch.tensor(ks, device=DEV)
    layers = attach_lora(net, args.rank, args.seed)
    params = [p for _, m in layers for p in (m.lora_A, m.lora_B)]
    opt = torch.optim.Adam(params, lr=args.lr)
    lo, hi = [float(v) for v in args.band.split(",")]
    gen = torch.Generator(device=DEV).manual_seed(args.seed)
    STATE["strength"] = 1.0
    losses, curve, begin, update = [], [], time.time(), 0
    while update < args.max_updates and time.time() - begin < args.minutes * 60:
        update += 1
        i = torch.randint(len(x_all), (args.batch,), device=DEV, generator=gen)
        x0, k = x_all[i], k_all[i]
        sigma = torch.exp(math.log(lo) + (math.log(hi) - math.log(lo)) * torch.rand(args.batch, device=DEV, generator=gen))
        n = torch.randn(x0.shape, device=DEV, generator=gen)
        s4 = sigma.view(-1, 1, 1, 1)
        d = net(x0 + s4 * n, sigma, F.one_hot(k - 1, 3).float(), force_fp32=True)
        weight = (s4 ** 2 + 0.25) / (s4 * 0.5) ** 2
        loss = (weight * (d - x0) ** 2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(loss.item())
        if update % 100 == 0:
            curve.append([update, round(float(np.mean(losses[-100:])), 6)])
            print(json.dumps({"update": update, "loss": curve[-1][1], "minutes": round((time.time() - begin) / 60, 2)}), flush=True)
    torch.save({"rank": args.rank, "band": [lo, hi], "seed": args.seed, "layers": lora_state(layers)}, folder / "lora.pt")
    rec = {"updates": update, "minutes": round((time.time() - begin) / 60, 2), "rank": args.rank, "band": [lo, hi], "lr": args.lr,
           "batch": args.batch, "layers": len(layers), "adapter_weights": sum(p.numel() for p in params),
           "examples": {f"count-{k}": keep[f"count-{k}"]["kept"] for k in ps.parse_counts(args.counts)},
           "loss_curve_every_100": curve, "device": ps.device_name()}
    (folder / "train.json").write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps({k: v for k, v in rec.items() if k != "loss_curve_every_100"}), flush=True)


@torch.no_grad()
def cmd_sample(args):
    folder = ps.run_dir(args)
    net, encoder = load_red(args)
    saved = torch.load(folder / "lora.pt")
    layers = attach_lora(net, saved["rank"], saved["seed"])
    for name, m in layers:
        m.lora_A.data.copy_(saved["layers"][name]["A"].to(DEV))
        m.lora_B.data.copy_(saved["layers"][name]["B"].to(DEV))
    lo = saved["band"][0]
    t = ps.sigmas()
    empty = ps.load_mean_empty(args.mean_empty)
    result = {"rule": "own count right: the red count of the picture equals the asked count (paper1_count_read count_objects)",
              "adapter_acts_while_sigma_at_least": lo, "seed_choice": {"split": args.split, "set": args.set, "side": args.side,
                                                                        "limit": args.limit}, "rows": {}}
    for strength in [float(v) for v in args.strengths.split(",")]:
        row = {}
        for k in ps.parse_counts(args.counts):
            seeds = ps.seeds_for(args, k)
            out = folder / f"s-{strength:g}" / f"count-{k}"
            for batch in ps.batches(seeds, args.batch):
                x, _ = ps.starting_noise(batch)
                x = ps.heun(gated(net, ps.one_hot(k, len(batch)), strength, lo), x, t)
                ps.save(ps.to_uint8(encoder, x), out, batch)
            rc, bc = pcr.count_objects(ps.load_pictures(out, seeds), empty)
            row[f"count-{k}"] = {"seeds": len(seeds), "own_count_right": sum(r == k for r in rc),
                                 "share": round(sum(r == k for r in rc) / len(seeds), 4),
                                 "red_counts": {str(c): rc.count(c) for c in sorted(set(rc))}, "blue_nonzero": sum(b > 0 for b in bc)}
        result["rows"][f"{strength:g}"] = row
        print(json.dumps({f"{strength:g}": {c: v["share"] for c, v in row.items()}}), flush=True)
    STATE["strength"] = 0.0
    (folder / "own-count.json").write_text(json.dumps(result, indent=1) + "\n")


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)
    for name in ("draw", "filter", "train", "sample"):
        p = sub.add_parser(name)
        p.add_argument("--run", default="d4")
        p.add_argument("--root", default=str(ROOT.parent))
        p.add_argument("--red-net", default=str(ps.RED_NET))
        p.add_argument("--edm2", default=str(ps.EDM2_DIR))
        p.add_argument("--mean-empty", default=str(pcr.MEAN_EMPTY))
        p.add_argument("--counts", default="1,2,3")
        p.add_argument("--batch", type=int, default=128 if name != "train" else BATCH)
        if name == "draw":
            p.add_argument("--seeds", default="700000-700999", help="training-drawing seeds, outside every split's seed sets")
        if name == "train":
            p.add_argument("--rank", type=int, default=RANK)
            p.add_argument("--band", default=f"{BAND[0]},{BAND[1]}")
            p.add_argument("--lr", type=float, default=LR)
            p.add_argument("--minutes", type=float, default=30.0)
            p.add_argument("--max-updates", type=int, default=100000)
            p.add_argument("--seed", type=int, default=0)
        if name == "sample":
            p.add_argument("--strengths", default="0,0.5,1,1.5")
            p.add_argument("--split", default=str(pcr.LONE_RED / "split.json"))
            p.add_argument("--set", default="tuning", choices=ps.SEED_SETS)
            p.add_argument("--side", default="touching", choices=["touching", "apart"])
            p.add_argument("--limit", type=int, default=128)
            p.add_argument("--seeds", default=None)
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    {"draw": cmd_draw, "filter": cmd_filter, "train": cmd_train, "sample": cmd_sample}[args.stage](args)


if __name__ == "__main__":
    main()
