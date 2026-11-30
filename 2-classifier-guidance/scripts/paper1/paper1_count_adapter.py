#!/usr/bin/env python3
"""Paper 1, queue item P1-r (supervisor page; design fixed 2026-11-29 22:25 UTC, run in RunPod batch two, 2026-11-30 13:35 UTC):
count adapters on the red and the blue expert, trained fully, to raise the experts' own count ceiling.

Bar (written before any run, unchanged): on the 626 touching evaluation seeds, both lone experts right on the same seed on at least
480, from 411 (paper1-expert-count-ceiling), with each expert's picture quality unchanged by eye on 16 seeds.

The adapter is dial probe D4's (paper1_count_lora.attach_lora: a rank-4 LoRA on every MPConv layer, added to the normalised weight
before EDM2's gain scaling, B starting at zero so an untrained adapter changes nothing, strength 0 the expert exactly). What this
script adds to D4, as the 22:25 design fixes it:
  both experts      --colour red or blue; the blue expert's own count is the blue count of its picture
  training data     the expert's own count-correct drawings (own count = asked k, other colour 0), DRAWS_PER_COUNT seeds per count
                    from DRAW_SEEDS (outside every split's seeds), kept drawings balanced to the same number per count (the smallest
                    count's kept number, at most KEEP_PER_COUNT, so about 2,000 in all), mixed 1 to 1 in every batch with real lone
                    scenes from the expert's own training set (r-full.zip or b-full.zip, labels 0 to 2 for counts 1 to 3)
  noise band        the adapter is trained, and acts when sampling, only at sigma at or above BAND_LO = 0.189, the sampler's step 23,
                    where P1-i found the count settled (first step with a settled share of 0.9); below it the plain expert finishes
                    the picture. Training sigmas are log-uniform on [BAND_LO, 80], D4's draw, with EDM2's loss weight
  length            UPDATES (5,000) updates of batch 64 at lr 1e-4, a checkpoint every CKPT_EVERY (1,000); the checkpoint kept is the
                    one with the most own-count-right pictures on the 629 touching tuning seeds (ties: the earlier)
Subcommands (outputs under --root/<run>, /datasets/mmolefe/poe_repair_min/paper1/paper1-count-adapter-<colour> by default):
  draw     the expert alone at DRAW_SEEDS for counts 1 to 3: count-<k>/<seed>.png and x0-count-<k>.pt
  filter   the counter (paper1_count_read.count_objects, settings unchanged) on the drawings; keep.json
  train    the adapter, logging loss to W&B; ckpt-<update>.pt
  pick     each checkpoint (and strength 0) on the tuning touching seeds; pick.json and adapter.pt (the kept one)
  read     strength 0 and the kept adapter on the 626 touching evaluation seeds: eval-s0/ and eval-s1/ count-<k>/<seed>.png
  both     (CPU) both experts' eval reads joined: own count right per expert and both right on the same seed, per count and pooled,
           against the bar; also against the original lone folders (paper1-first-lone-red and -blue); quality sheets of 16 seeds
"""
import argparse
import io
import json
import math
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paper1_sample as ps  # noqa: E402
import paper1_count_read as pcr  # noqa: E402
import paper1_count_lora as lora  # noqa: E402

DEV = ps.DEV
P = ps.PAPER1_ROOT
SPLIT = P / "paper1-first-lone-red" / "split.json"
DATA = {"red": Path("/datasets/mmolefe/poe_repair_min/loop-6/m10/data/r-full.zip"),
        "blue": Path("/datasets/mmolefe/poe_repair_min/loop-6/m10/data/b-full.zip")}
NET = {"red": ps.RED_NET, "blue": ps.BLUE_NET}
DRAW_SEEDS = {"red": "720000-721099", "blue": "722000-723099"}
DRAWS_PER_COUNT = 1100
KEEP_PER_COUNT = 667
BAND_LO, BAND_HI = 0.189, 80.0
RANK, LR, BATCH, UPDATES, CKPT_EVERY = 4, 1e-4, 64, 5000, 1000
BAR_BOTH, CEILING_BEFORE = 480, 411
WANDB = ("prime_lab", "poe-repair-animals-compose")


def own_other(colour, rc, bc):
    return (rc, bc) if colour == "red" else (bc, rc)


def folder_of(a):
    return ps.run_dir(argparse.Namespace(root=a.root, run=a.run or f"paper1-count-adapter-{a.colour}"))


def load(a):
    ps.use_edm2(a.edm2)
    return ps.load_net(str(NET[a.colour]))


def draw_into(net, encoder, seeds, k, out, strength=0.0):
    t = ps.sigmas()
    x0s = []
    for batch in ps.batches(seeds, 128):
        x, _ = ps.starting_noise(batch)
        x = ps.heun(lora.gated(net, ps.one_hot(k, len(batch)), strength, BAND_LO), x, t)
        ps.save(ps.to_uint8(encoder, x), out, batch)
        x0s.append(x.half().cpu())
    lora.STATE["strength"] = 0.0
    return torch.cat(x0s)


def own_right(colour, folder, k, seeds, empty):
    rc, bc = pcr.count_objects(ps.load_pictures(folder, seeds), empty)
    own, other = own_other(colour, rc, bc)
    return [int(o == k) for o in own], own, other


@torch.no_grad()
def cmd_draw(a):
    folder = folder_of(a)
    net, encoder = load(a)
    lora.attach_lora(net, RANK, 0)
    seeds = ps.parse_seeds(DRAW_SEEDS[a.colour])
    begin = time.time()
    for k in ps.COUNTS:
        x0 = draw_into(net, encoder, seeds, k, folder / "draw" / f"count-{k}")
        torch.save({"seeds": seeds, "x0": x0}, folder / "draw" / f"x0-count-{k}.pt")
    ps.log_json(folder, "timing", {"stage": "draw", "colour": a.colour, "seeds": len(seeds), "seconds": round(time.time() - begin, 1),
                                   "device": ps.device_name()})


def cmd_filter(a):
    folder = folder_of(a)
    empty = ps.load_mean_empty(a.mean_empty)
    out = {"rule": "kept when the expert's own colour count is the asked count and the other colour's count is 0 "
                   "(paper1_count_read.count_objects, settings unchanged); then the first n per count in seed order, n the smallest "
                   f"count's kept number, at most {KEEP_PER_COUNT}"}
    kept = {}
    for k in ps.COUNTS:
        seeds = torch.load(folder / "draw" / f"x0-count-{k}.pt")["seeds"]
        rc, bc = pcr.count_objects(ps.load_pictures(folder / "draw" / f"count-{k}", seeds), empty)
        own, other = own_other(a.colour, rc, bc)
        kept[k] = [s for s, o, x in zip(seeds, own, other) if o == k and x == 0]
        out[f"count-{k}"] = {"drawn": len(seeds), "right": len(kept[k]), "share": round(len(kept[k]) / len(seeds), 4)}
    n = min(KEEP_PER_COUNT, *(len(v) for v in kept.values()))
    for k in ps.COUNTS:
        out[f"count-{k}"]["seeds"] = kept[k][:n]
    out["kept_per_count"] = n
    print(json.dumps({k: v if not isinstance(v, dict) else {x: y for x, y in v.items() if x != "seeds"} for k, v in out.items()}))
    (folder / "keep.json").write_text(json.dumps(out, indent=1) + "\n")


def real_scenes(colour):
    """The expert's own training scenes as (x0 on -1 to 1, count), read from its EDM2 dataset zip."""
    z = zipfile.ZipFile(DATA[colour])
    labels = json.loads(z.read("dataset.json"))["labels"]
    xs = np.stack([np.asarray(Image.open(io.BytesIO(z.read(name))).convert("RGB")) for name, _ in labels])
    x = torch.from_numpy(xs).permute(0, 3, 1, 2).float() / 127.5 - 1
    return x, torch.tensor([lab + 1 for _, lab in labels])


def cmd_train(a):
    import torch.nn.functional as F
    folder = folder_of(a)
    net, _ = load(a)
    keep = json.loads((folder / "keep.json").read_text())
    xs, ks = [], []
    for k in ps.COUNTS:
        d = torch.load(folder / "draw" / f"x0-count-{k}.pt")
        idx = [d["seeds"].index(s) for s in keep[f"count-{k}"]["seeds"]]
        xs.append(d["x0"][idx].float())
        ks += [k] * len(idx)
    own_x, own_k = torch.cat(xs).to(DEV), torch.tensor(ks, device=DEV)
    real_x, real_k = real_scenes(a.colour)
    real_x, real_k = real_x.to(DEV), real_k.to(DEV)
    layers = lora.attach_lora(net, a.rank, a.seed)
    params = [p for _, m in layers for p in (m.lora_A, m.lora_B)]
    opt = torch.optim.Adam(params, lr=a.lr)
    gen = torch.Generator(device=DEV).manual_seed(a.seed)
    config = {"item": "P1-r", "colour": a.colour, "rank": a.rank, "lr": a.lr, "batch": BATCH, "updates": a.updates, "band": [BAND_LO, BAND_HI], "sigma_draw": a.sigma_draw, "real_share": a.real_share,
              "own_drawings": len(own_x), "real_scenes": len(real_x), "mix": "half of each batch own count-correct drawings, half real "
              "lone scenes", "adapter_weights": sum(p.numel() for p in params), "layers": len(layers)}
    wb = None
    try:
        import wandb
        wb = wandb.init(entity=WANDB[0], project=WANDB[1], name=f"paper1-count-adapter-{a.colour}", job_type="paper1-count-adapter",
                        dir=str(folder), config=config)
    except Exception as error:
        print(json.dumps({"wandb": f"not logging: {error}"}), flush=True)
    lora.STATE["strength"] = 1.0
    half = round(BATCH * (1 - a.real_share))           # own count-correct drawings per batch; the rest real lone scenes
    losses, curve, begin = [], [], time.time()
    for update in range(1, a.updates + 1):
        i = torch.randint(len(own_x), (half,), device=DEV, generator=gen)
        j = torch.randint(len(real_x), (BATCH - half,), device=DEV, generator=gen)
        x0, k = torch.cat([own_x[i], real_x[j]]), torch.cat([own_k[i], real_k[j]])
        if a.sigma_draw == "loguniform":     # D4's draw: log-uniform on the band, weighted to high noise
            u = torch.rand(BATCH, device=DEV, generator=gen)
            sigma = torch.exp(math.log(BAND_LO) + (math.log(BAND_HI) - math.log(BAND_LO)) * u)
        else:                                 # the experts' own draw (EDM2 edm2-img64-xs, log-normal -0.8, 1.6), kept on the band
            sigma = torch.exp(torch.randn(4 * BATCH, device=DEV, generator=gen) * 1.6 - 0.8)
            sigma = sigma[(sigma >= BAND_LO) & (sigma <= BAND_HI)][:BATCH]
        n = torch.randn(x0.shape, device=DEV, generator=gen)
        s4 = sigma.view(-1, 1, 1, 1)
        d = net(x0 + s4 * n, sigma, F.one_hot(k - 1, 3).float(), force_fp32=True)
        loss = ((s4 ** 2 + 0.25) / (s4 * 0.5) ** 2 * (d - x0) ** 2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(loss.item())
        if update % 50 == 0 and wb is not None:
            wb.log({"loss": float(np.mean(losses[-50:]))}, step=update)
        if update % 100 == 0:
            curve.append([update, round(float(np.mean(losses[-100:])), 6)])
        if update % a.ckpt_every == 0:
            torch.save({"rank": a.rank, "band": [BAND_LO, BAND_HI], "seed": a.seed, "update": update,
                        "layers": lora.lora_state(layers)}, folder / f"ckpt-{update:05d}.pt")
            print(json.dumps({"update": update, "loss": curve[-1][1], "minutes": round((time.time() - begin) / 60, 2)}), flush=True)
    lora.STATE["strength"] = 0.0
    rec = {**config, "minutes": round((time.time() - begin) / 60, 2), "loss_curve_every_100": curve, "device": ps.device_name(),
           "wandb_run": wb.url if wb is not None else None}
    (folder / "train.json").write_text(json.dumps(rec, indent=1) + "\n")
    if wb is not None:
        wb.finish()


def load_adapter(layers, path):
    """Copy a saved adapter into layers already attached (lora.attach_lora, once per network)."""
    saved = torch.load(path)
    for name, m in layers:
        m.lora_A.data.copy_(saved["layers"][name]["A"].to(DEV))
        m.lora_B.data.copy_(saved["layers"][name]["B"].to(DEV))


def seeds_of(split, which, k):
    return sorted(json.loads(Path(split).read_text())[which][f"count-{k}"]["touching"])


def grid_png(folder_a, folder_b, seeds_by_k, path, labels):
    """Rows per count: the first pictures of folder_a, then the same seeds from folder_b, 64 by 64 each, 2 pixel gaps."""
    rows = []
    for k, seeds in seeds_by_k.items():
        for f in (folder_a, folder_b):
            row = [np.asarray(Image.open(Path(f) / f"count-{k}" / f"{s:06d}.png").convert("RGB")) for s in seeds]
            rows.append(np.concatenate([np.pad(r, ((2, 2), (2, 2), (0, 0)), constant_values=255) for r in row], 1))
    Image.fromarray(np.concatenate(rows, 0)).resize((rows[0].shape[1] * 2, len(rows) * 68 * 2), Image.NEAREST).save(path)


@torch.no_grad()
def cmd_pick(a):
    folder = folder_of(a)
    net, encoder = load(a)
    empty = ps.load_mean_empty(a.mean_empty)
    ckpts = sorted(folder.glob("ckpt-*.pt"))
    table = {}
    wb = None
    try:
        import wandb
        wb = wandb.init(entity=WANDB[0], project=WANDB[1], name=f"paper1-count-adapter-{a.colour}-pick", job_type="paper1-count-adapter",
                        dir=str(folder), config={"item": "P1-r", "colour": a.colour, "stage": "pick on tuning seeds"})
    except Exception as error:
        print(json.dumps({"wandb": f"not logging: {error}"}), flush=True)
    layers = lora.attach_lora(net, torch.load(ckpts[0])["rank"], 0)
    for c in [None] + ckpts:
        name = "s0" if c is None else c.stem
        if c is not None:
            load_adapter(layers, c)
        strength = 0.0 if c is None else 1.0
        row = {}
        for k in ps.COUNTS:
            seeds = seeds_of(a.split, "tuning", k)
            out = folder / "tune" / name / f"count-{k}"
            draw_into(net, encoder, seeds, k, out, strength)
            right, _, _ = own_right(a.colour, out, k, seeds, empty)
            row[f"count-{k}"] = {"seeds": len(seeds), "right": sum(right)}
        row["right"] = sum(v["right"] for v in row.values())
        row["seeds"] = sum(row[f"count-{k}"]["seeds"] for k in ps.COUNTS)
        table[name] = row
        print(json.dumps({name: row}), flush=True)
        if wb is not None:
            wb.log({"tuning/own_count_right": row["right"], **{f"tuning/{k}": row[k]["right"] for k in ("count-1", "count-2", "count-3")},
                    "checkpoint_update": 0 if c is None else int(c.stem.split("-")[1])})
    best = max((n for n in table if n != "s0"), key=lambda n: (table[n]["right"], -int(n.split("-")[1])))
    import shutil
    shutil.copy2(folder / f"{best}.pt", folder / "adapter.pt")
    (folder / "pick.json").write_text(json.dumps({"rule": "most own-count-right pictures on the touching tuning seeds; ties the earlier",
                                                  "table": table, "picked": best}, indent=1) + "\n")
    if wb is not None:
        wb.summary["picked"] = best
        wb.finish()


@torch.no_grad()
def cmd_read(a):
    folder = folder_of(a)
    net, encoder = load(a)
    layers = lora.attach_lora(net, torch.load(folder / "adapter.pt")["rank"], 0)
    for k in ps.COUNTS:
        draw_into(net, encoder, seeds_of(a.split, "evaluation", k), k, folder / "eval-s0" / f"count-{k}", 0.0)
    load_adapter(layers, folder / "adapter.pt")
    for k in ps.COUNTS:
        draw_into(net, encoder, seeds_of(a.split, "evaluation", k), k, folder / "eval-s1" / f"count-{k}", 1.0)
    print("read drawn", flush=True)


def cmd_both(a):
    empty = ps.load_mean_empty(a.mean_empty)
    root = Path(a.root)
    rows = {}
    per_seed = {}
    for label, red_dir, blue_dir in (("original lone (paper1-first-lone-*)", P / "paper1-first-lone-red", P / "paper1-first-lone-blue"),
                                     ("strength 0, redrawn on the pod", root / "paper1-count-adapter-red" / "eval-s0",
                                      root / "paper1-count-adapter-blue" / "eval-s0"),
                                     ("count adapters", root / "paper1-count-adapter-red" / "eval-s1",
                                      root / "paper1-count-adapter-blue" / "eval-s1")):
        row = {}
        for k in ps.COUNTS:
            seeds = seeds_of(a.split, "evaluation", k)
            r, _, _ = own_right("red", red_dir / f"count-{k}", k, seeds, empty)
            b, _, _ = own_right("blue", blue_dir / f"count-{k}", k, seeds, empty)
            row[f"count-{k}"] = {"seeds": len(seeds), "red_right": sum(r), "blue_right": sum(b),
                                 "both_right": sum(x and y for x, y in zip(r, b))}
            per_seed[f"{label}|{k}"] = [[s, x, y] for s, x, y in zip(seeds, r, b)]
        for key in ("seeds", "red_right", "blue_right", "both_right"):
            row[key] = sum(row[f"count-{k}"][key] for k in ps.COUNTS)
        rows[label] = row
        print(label, json.dumps({k: row[k] for k in ("seeds", "red_right", "blue_right", "both_right")}), flush=True)
    got = rows["count adapters"]["both_right"]
    out = {"bar": f"both lone experts right on at least {BAR_BOTH} of the 626 touching evaluation seeds, from {CEILING_BEFORE}; picture "
                  "quality unchanged by eye on 16 seeds (sheets quality-red.png and quality-blue.png)",
           "rows": rows, "count_bar_met": got >= BAR_BOTH, "per_seed": per_seed}
    sheet_dir = root / "paper1-count-adapter-read"
    sheet_dir.mkdir(parents=True, exist_ok=True)
    (sheet_dir / "both.json").write_text(json.dumps(out, indent=1) + "\n")
    pick16 = {k: seeds_of(a.split, "evaluation", k)[:6 if k < 3 else 4] for k in ps.COUNTS}
    for colour in ("red", "blue"):
        d = root / f"paper1-count-adapter-{colour}"
        grid_png(d / "eval-s0", d / "eval-s1", pick16, sheet_dir / f"quality-{colour}.png", None)
    print(json.dumps({"both_right": got, "bar": BAR_BOTH, "met": got >= BAR_BOTH}), flush=True)


@torch.no_grad()
def cmd_check(a):
    """Does an adapter change anything? Its checkpoint (--ckpt) against strength 0 on the first 32 touching tuning seeds per
    count: the mean absolute pixel change in grey levels (0 to 255) and own-count right at both strengths; check.json."""
    folder = folder_of(a)
    net, encoder = load(a)
    empty = ps.load_mean_empty(a.mean_empty)
    layers = lora.attach_lora(net, torch.load(a.ckpt)["rank"], 0)
    load_adapter(layers, a.ckpt)
    name = Path(a.ckpt).stem
    out = {"ckpt": a.ckpt, "rows": {}}
    for k in ps.COUNTS:
        seeds = seeds_of(a.split, "tuning", k)[:32]
        row = {}
        for st in (0.0, 1.0):
            d = folder / "check" / name / f"s{st:g}" / f"count-{k}"
            draw_into(net, encoder, seeds, k, d, st)
            row[f"s{st:g}"] = sum(own_right(a.colour, d, k, seeds, empty)[0])
        p0 = ps.load_pictures(folder / "check" / name / "s0" / f"count-{k}", seeds)
        p1 = ps.load_pictures(folder / "check" / name / "s1" / f"count-{k}", seeds)
        row["mean_abs_change_grey"] = round(float((p1 - p0).abs().mean() * 255), 3)
        row["seeds"] = len(seeds)
        out["rows"][f"count-{k}"] = row
    print(json.dumps(out), flush=True)
    with open(folder / "check.jsonl", "a") as f:
        f.write(json.dumps(out) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("stage", choices=["draw", "filter", "train", "pick", "read", "both", "check"])
    ap.add_argument("--lr", type=float, default=LR)
    ap.add_argument("--rank", type=int, default=RANK)
    ap.add_argument("--sigma-draw", choices=["loguniform", "lognormal"], default="loguniform")
    ap.add_argument("--ckpt-every", type=int, default=CKPT_EVERY)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--real-share", type=float, default=0.5, help="share of each batch from real lone scenes (design: 0.5)")
    ap.add_argument("--colour", choices=["red", "blue"], default="red")
    ap.add_argument("--run", default=None)
    ap.add_argument("--root", default=str(P))
    ap.add_argument("--edm2", default=str(ps.EDM2_DIR))
    ap.add_argument("--mean-empty", default=str(pcr.MEAN_EMPTY))
    ap.add_argument("--split", default=str(SPLIT))
    ap.add_argument("--updates", type=int, default=UPDATES)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    {"draw": cmd_draw, "filter": cmd_filter, "train": cmd_train, "pick": cmd_pick, "read": cmd_read, "both": cmd_both, "check": cmd_check}[a.stage](a)


if __name__ == "__main__":
    main()
