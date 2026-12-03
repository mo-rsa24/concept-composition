#!/usr/bin/env python3
"""Paper 1, queue item P1-bf (supervisor page, 2026-12-03 08:41 UTC, item 2): the count adapters retrained with three gaps fixed.

P1-r (paper1_count_adapter.py) trained a rank-16 LoRA on each expert for 5,000 updates, on drawings the colour-blob counter kept,
acting from sigma 80 down to 0.189 (sampler step 23). This file keeps P1-r's adapter (paper1_count_lora.attach_lora), loss (EDM2's
weighted denoising loss on the expert's own kept drawings, real_share 0), rate (3e-3), batch (64) and noise draw (the experts' own
log-normal, mean -0.8, spread 1.6, kept to the band), and changes three things, as the bar fixes them:
  (a) longer        UPDATES = 15,000 with a checkpoint every 1,000; the kept checkpoint is the one with the highest own-count share
                    on the 629 touching tuning seeds (ties to the earlier update), read by the colour-blob counter as P1-r's pick
                    and its 527 were (the learned counter's share is written beside it and decides nothing)
  (b) cleaner data  a drawing is kept when the learned counter (P1-ai, paper1_best_sampler.LearnedCounter,
                    paper1-p1ai-counter/counter.pt) reads the expert's own colour at the asked count and the other colour at 0; the
                    blob counter's decision on the same drawing is recorded beside it (keep.json: kept by each, kept by one only)
  (c) high noise    BAND_LO = 2.17: the adapter is trained on sigma in [2.17, 80] and, when sampling, acts on every expert call with
                    sigma at or above 2.17. Sampler step 16 sits at sigma 2.1739 and step 17 at 1.6086 (paper1_sample.sigmas), so
                    the adapter acts on steps 0 to 15 and step 16's first evaluation, and the plain expert does step 16's Heun
                    correction and every step from 17 (the P-GRAFT hand-off)
New training drawings start from seeds outside every split (evaluation 20,000s, tuning 10,000s, check 30,000s), the mixed-count
seeds (40,000s), best-of-N try offsets (seed + 1,000,000 j), D4 (700,000s) and P1-r (720,000 to 723,099): DRAW_SEEDS below,
DRAWS_PER_COUNT per count per expert, kept balanced to the same number per count (the smallest count's learned-kept number, at most
KEEP_PER_COUNT, so about 2,000 per expert and under 5,000).

Subcommands (outputs under --root/paper1-p1bf-adapter-<colour>, or --run):
  draw     the expert alone at DRAW_SEEDS for counts 1 to 3 (plain expert): draw/count-<k>/<seed>.png and draw/x0-count-<k>.pt
  filter   both counters on the drawings; keep.json (kept seeds by the learned counter, the blob counter's numbers beside)
  train    the adapter; ckpt-<update>.pt every --ckpt-every; train.json (loss every 100, peak GPU memory, minutes)
  pick     strength 0 and every checkpoint on the touching tuning seeds; pick.json and adapter.pt (the kept checkpoint)
  read     the kept adapter on the 626 touching evaluation seeds: eval-s1/count-<k>/<seed>.png
  both     (both experts) the read joined against the bar: both own counts right on the same seed, for the original lone
           experts (411), P1-r's adapters (527) and these; blob counter (the bar's read) with the learned counter beside it;
           paper1-p1bf-read/both.json, both.md, quality-<colour>.png (16 seeds, original lone above, P1-bf below)
  screen   only when both.json's P1-bf both-right reaches BAR_BOTH (560): the 384 tuning touching cases through
           paper1_adapted_best.py with these adapters, single try and best of 4 (pick at step 22), read with paper1_count_read.py
           beside B442, P1-aj's best of 4 and P1-be; below the bar it writes screen.json saying it did not run
"""
import argparse
import json
import math
import shutil
import subprocess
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
import paper1_count_lora as lora  # noqa: E402
import paper1_count_adapter as pca  # noqa: E402

DEV = ps.DEV
P = ps.PAPER1_ROOT
SPLIT = P / "paper1-first-lone-red" / "split.json"
COUNTER = P / "paper1-p1ai-counter" / "counter.pt"
DRAW_SEEDS = {"red": "740000-741499", "blue": "742000-743499"}
KEEP_PER_COUNT = 667
BAND_LO, BAND_HI = 2.17, 80.0
LOGNORMAL_MEAN, LOGNORMAL_STD = -0.8, 1.6
RANK, LR, BATCH, UPDATES, CKPT_EVERY = 16, 3e-3, 64, 15000, 1000
BAR_BOTH, P1R_BOTH, CEILING_BEFORE = 560, 527, 411
WANDB = ("prime_lab", "poe-repair-animals-compose")
TUNE = ["--split", str(SPLIT), "--set", "tuning", "--side", "touching", "--counts", "1,2,3"]


def folder_of(a, colour=None):
    return ps.run_dir(argparse.Namespace(root=a.root, run=a.run or f"{a.adapter_prefix}-{colour or a.colour}"))


def draw_gated(net, encoder, seeds, k, out, strength, lo=BAND_LO, batch=128):
    """The expert alone at count k from each seed's starting noise, adapter at `strength` on calls with sigma >= lo."""
    t = ps.sigmas()
    x0s = []
    for b in ps.batches(seeds, batch):
        x, _ = ps.starting_noise(b)
        x = ps.heun(lora.gated(net, ps.one_hot(k, len(b)), strength, lo), x, t)
        ps.save(ps.to_uint8(encoder, x), out, b)
        x0s.append(x.half().cpu())
    lora.STATE["strength"] = 0.0
    return torch.cat(x0s)


def learned_counter(path):
    import paper1_best_sampler as pbs
    return pbs.LearnedCounter(path)


def own_counts(colour, pics, empty, counter):
    """(own, other) counts by the blob counter, then by the learned counter."""
    rc, bc = pcr.count_objects(pics, empty)
    lrc, lbc = counter.counts(pics)
    return pca.own_other(colour, rc, bc), pca.own_other(colour, lrc, lbc)


@torch.no_grad()
def cmd_draw(a):
    folder = folder_of(a)
    net, encoder = pca.load(a)
    seeds = ps.parse_seeds(a.seeds or DRAW_SEEDS[a.colour])
    begin = time.time()
    for k in ps.COUNTS:
        x0 = draw_gated(net, encoder, seeds, k, folder / "draw" / f"count-{k}", 0.0)
        torch.save({"seeds": seeds, "x0": x0}, folder / "draw" / f"x0-count-{k}.pt")
    ps.log_json(folder, "timing", {"stage": "p1bf-draw", "colour": a.colour, "seeds": len(seeds), "per_count": True,
                                   "seconds": round(time.time() - begin, 1), "device": ps.device_name()})


def cmd_filter(a):
    folder = folder_of(a)
    empty = ps.load_mean_empty(a.mean_empty)
    counter = learned_counter(a.counter)
    out = {"rule": "kept when the learned counter (P1-ai) reads the expert's own colour at the asked count and the other colour at "
                   "0; then the first n per count in seed order, n the smallest count's kept number, at most "
                   f"{a.keep_per_count}. The blob counter's decision (paper1_count_read.count_objects, settings unchanged, P1-r's "
                   "rule) is recorded beside it and decides nothing", "counter": str(a.counter)}
    kept = {}
    for k in ps.COUNTS:
        seeds = torch.load(folder / "draw" / f"x0-count-{k}.pt")["seeds"]
        pics = ps.load_pictures(folder / "draw" / f"count-{k}", seeds)
        (own_b, oth_b), (own_l, oth_l) = own_counts(a.colour, pics, empty, counter)
        keep_b = [o == k and x == 0 for o, x in zip(own_b, oth_b)]
        keep_l = [o == k and x == 0 for o, x in zip(own_l, oth_l)]
        kept[k] = [s for s, y in zip(seeds, keep_l) if y]
        out[f"count-{k}"] = {
            "drawn": len(seeds), "kept_learned": sum(keep_l), "kept_blob": sum(keep_b),
            "share_learned": round(sum(keep_l) / len(seeds), 4), "share_blob": round(sum(keep_b) / len(seeds), 4),
            "kept_by_both": sum(x and y for x, y in zip(keep_l, keep_b)),
            "kept_by_learned_only": sum(x and not y for x, y in zip(keep_l, keep_b)),
            "kept_by_blob_only": sum(y and not x for x, y in zip(keep_l, keep_b)),
            "keep_decisions_differ": sum(x != y for x, y in zip(keep_l, keep_b)),
            "own_count_differs": sum(x != y for x, y in zip(own_l, own_b)),
            "learned_own_counts": {str(c): own_l.count(c) for c in sorted(set(own_l))},
            "blob_own_counts": {str(c): own_b.count(c) for c in sorted(set(own_b))}}
    n = min(a.keep_per_count, *(len(v) for v in kept.values()))
    for k in ps.COUNTS:
        out[f"count-{k}"]["seeds"] = kept[k][:n]
    out["kept_per_count"] = n
    out["kept_total"] = 3 * n
    tot = {key: sum(out[f"count-{k}"][key] for k in ps.COUNTS) for key in
           ("drawn", "kept_learned", "kept_blob", "kept_by_both", "kept_by_learned_only", "kept_by_blob_only",
            "keep_decisions_differ", "own_count_differs")}
    out["totals"] = tot
    print(json.dumps({k: v if not isinstance(v, dict) else {x: y for x, y in v.items() if x != "seeds"} for k, v in out.items()
                      if k != "rule"}), flush=True)
    (folder / "keep.json").write_text(json.dumps(out, indent=1) + "\n")


def band_sigmas(n, gen):
    """sigma from the experts' own log-normal (ln sigma ~ N(-0.8, 1.6^2)) restricted to [BAND_LO, BAND_HI], drawn exactly by the
    inverse normal CDF on the restricted range."""
    lo = torch.special.ndtr(torch.tensor((math.log(BAND_LO) - LOGNORMAL_MEAN) / LOGNORMAL_STD, device=DEV))
    hi = torch.special.ndtr(torch.tensor((math.log(BAND_HI) - LOGNORMAL_MEAN) / LOGNORMAL_STD, device=DEV))
    u = lo + (hi - lo) * torch.rand(n, device=DEV, generator=gen)
    return torch.exp(LOGNORMAL_MEAN + LOGNORMAL_STD * torch.special.ndtri(u)).clamp(BAND_LO, BAND_HI)


def cmd_train(a):
    folder = folder_of(a)
    net, _ = pca.load(a)
    keep = json.loads((folder / "keep.json").read_text())
    xs, ks = [], []
    for k in ps.COUNTS:
        d = torch.load(folder / "draw" / f"x0-count-{k}.pt")
        idx = [d["seeds"].index(s) for s in keep[f"count-{k}"]["seeds"]]
        xs.append(d["x0"][idx].float())
        ks += [k] * len(idx)
    own_x, own_k = torch.cat(xs).to(DEV), torch.tensor(ks, device=DEV)
    layers = lora.attach_lora(net, a.rank, a.seed)
    params = [p for _, m in layers for p in (m.lora_A, m.lora_B)]
    opt = torch.optim.Adam(params, lr=a.lr)
    gen = torch.Generator(device=DEV).manual_seed(a.seed)
    micro = a.micro_batch or BATCH
    config = {"item": "P1-bf", "colour": a.colour, "rank": a.rank, "lr": a.lr, "batch": BATCH, "micro_batch": micro,
              "updates": a.updates, "ckpt_every": a.ckpt_every, "band": [BAND_LO, BAND_HI],
              "sigma_draw": f"log-normal ({LOGNORMAL_MEAN}, {LOGNORMAL_STD}) restricted to the band", "real_share": 0.0,
              "own_drawings": len(own_x), "per_count": {str(k): ks.count(k) for k in ps.COUNTS},
              "adapter_weights": sum(p.numel() for p in params), "layers": len(layers)}
    wb = None
    try:
        import wandb
        wb = wandb.init(entity=WANDB[0], project=WANDB[1], name=f"{folder.name}", job_type="paper1-count-adapter", dir=str(folder),
                        group="count fixes", tags=["P1-bf", "count-adapter", "paper1"], config=config,
                        notes="P1-r's count adapter retrained with three changes: 15,000 updates with checkpoints every 1,000, "
                              "training drawings kept by the learned counter, and the adapter trained and used only at sigma >= 2.17 "
                              "(sampler steps 0 to 16), the plain expert finishing. Bar: both experts alone right on at least 560 of "
                              "the 626 touching evaluation seeds (P1-r 527), then +20 over B442 on the 384 tuning screen.")
    except Exception as error:
        print(json.dumps({"wandb": f"not logging: {error}"}), flush=True)
    lora.STATE["strength"] = 1.0
    torch.cuda.reset_peak_memory_stats()
    losses, curve, begin = [], [], time.time()
    for update in range(1, a.updates + 1):
        i = torch.randint(len(own_x), (BATCH,), device=DEV, generator=gen)
        x0, k = own_x[i], own_k[i]
        sigma = band_sigmas(BATCH, gen)
        n = torch.randn(x0.shape, device=DEV, generator=gen)
        opt.zero_grad(set_to_none=True)
        total = 0.0
        for j in range(0, BATCH, micro):
            s4 = sigma[j:j + micro].view(-1, 1, 1, 1)
            d = net(x0[j:j + micro] + s4 * n[j:j + micro], sigma[j:j + micro], F.one_hot(k[j:j + micro] - 1, 3).float(),
                    force_fp32=True)
            loss = ((s4 ** 2 + 0.25) / (s4 * 0.5) ** 2 * (d - x0[j:j + micro]) ** 2).mean() * (len(s4) / BATCH)
            loss.backward()
            total += loss.item()
        opt.step()
        losses.append(total)
        if update % 50 == 0 and wb is not None:
            wb.log({"loss": float(np.mean(losses[-50:]))}, step=update)
        if update % 100 == 0:
            curve.append([update, round(float(np.mean(losses[-100:])), 6)])
        if update % a.ckpt_every == 0:
            torch.save({"rank": a.rank, "band": [BAND_LO, BAND_HI], "seed": a.seed, "update": update,
                        "layers": lora.lora_state(layers)}, folder / f"ckpt-{update:05d}.pt")
            print(json.dumps({"update": update, "loss": curve[-1][1] if curve else round(total, 6),
                              "minutes": round((time.time() - begin) / 60, 2),
                              "peak_gib": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)}), flush=True)
    lora.STATE["strength"] = 0.0
    rec = {**config, "minutes": round((time.time() - begin) / 60, 2), "peak_gib": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2),
           "loss_curve_every_100": curve, "device": ps.device_name(), "wandb_run": wb.url if wb is not None else None}
    (folder / "train.json").write_text(json.dumps(rec, indent=1) + "\n")
    if wb is not None:
        wb.finish()


def tuning_seeds(a, k):
    seeds = pca.seeds_of(a.split, "tuning", k)
    return seeds[:a.limit] if a.limit else seeds


@torch.no_grad()
def cmd_pick(a):
    folder = folder_of(a)
    net, encoder = pca.load(a)
    empty = ps.load_mean_empty(a.mean_empty)
    counter = learned_counter(a.counter)
    ckpts = sorted(folder.glob("ckpt-*.pt"))
    layers = lora.attach_lora(net, torch.load(ckpts[0])["rank"], 0)
    table, begin = {}, time.time()
    for c in [None] + ckpts:
        name = "s0" if c is None else c.stem
        if c is not None:
            pca.load_adapter(layers, c)
        row = {}
        for k in ps.COUNTS:
            seeds = tuning_seeds(a, k)
            out = folder / "tune" / name / f"count-{k}"
            draw_gated(net, encoder, seeds, k, out, 0.0 if c is None else 1.0)
            (own_b, _), (own_l, _) = own_counts(a.colour, ps.load_pictures(out, seeds), empty, counter)
            row[f"count-{k}"] = {"seeds": len(seeds), "right": sum(o == k for o in own_b), "right_learned": sum(o == k for o in own_l)}
        for key in ("seeds", "right", "right_learned"):
            row[key] = sum(row[f"count-{k}"][key] for k in ps.COUNTS)
        row["share"] = round(row["right"] / row["seeds"], 4)
        row["share_learned"] = round(row["right_learned"] / row["seeds"], 4)
        table[name] = row
        print(json.dumps({name: {x: row[x] for x in ("right", "right_learned", "seeds")}}), flush=True)
    best = max((n for n in table if n != "s0"), key=lambda n: (table[n]["share"], -int(n.split("-")[1])))
    shutil.copy2(folder / f"{best}.pt", folder / "adapter.pt")
    (folder / "pick.json").write_text(json.dumps({
        "rule": "the highest own-count share on the touching tuning seeds by the blob counter (P1-r's pick read), ties to the earlier "
                "update; the learned counter's share is beside it and decides nothing", "band": [BAND_LO, BAND_HI],
        "table": table, "picked": best, "seconds": round(time.time() - begin, 1), "device": ps.device_name()}, indent=1) + "\n")
    print(json.dumps({"picked": best, "share": table[best]["share"], "s0": table["s0"]["share"]}), flush=True)


@torch.no_grad()
def cmd_read(a):
    folder = folder_of(a)
    net, encoder = pca.load(a)
    layers = lora.attach_lora(net, torch.load(folder / "adapter.pt")["rank"], 0)
    pca.load_adapter(layers, folder / "adapter.pt")
    for k in ps.COUNTS:
        seeds = pca.seeds_of(a.split, "evaluation", k)
        draw_gated(net, encoder, seeds[:a.limit] if a.limit else seeds, k, folder / "eval-s1" / f"count-{k}", 1.0)
    print("read drawn", flush=True)


def cmd_both(a):
    empty = ps.load_mean_empty(a.mean_empty)
    counter = learned_counter(a.counter)
    root = Path(a.root)
    rows, per_seed = {}, {}
    for label, red_dir, blue_dir in (
            ("original lone experts (paper1-first-lone-*)", P / "paper1-first-lone-red", P / "paper1-first-lone-blue"),
            ("P1-r count adapters (paper1-count-adapter-*/eval-s1)", P / "paper1-count-adapter-red" / "eval-s1",
             P / "paper1-count-adapter-blue" / "eval-s1"),
            (f"P1-bf count adapters ({a.adapter_prefix}-*/eval-s1)", root / f"{a.adapter_prefix}-red" / "eval-s1",
             root / f"{a.adapter_prefix}-blue" / "eval-s1")):
        row = {}
        for k in ps.COUNTS:
            seeds = pca.seeds_of(a.split, "evaluation", k)
            seeds = seeds[:a.limit] if a.limit else seeds
            (rb, _), (rl, _) = own_counts("red", ps.load_pictures(red_dir / f"count-{k}", seeds), empty, counter)
            (bb, _), (bl, _) = own_counts("blue", ps.load_pictures(blue_dir / f"count-{k}", seeds), empty, counter)
            r, b = [o == k for o in rb], [o == k for o in bb]
            r_l, b_l = [o == k for o in rl], [o == k for o in bl]
            row[f"count-{k}"] = {"seeds": len(seeds), "red_right": sum(r), "blue_right": sum(b),
                                 "both_right": sum(x and y for x, y in zip(r, b)),
                                 "red_right_learned": sum(r_l), "blue_right_learned": sum(b_l),
                                 "both_right_learned": sum(x and y for x, y in zip(r_l, b_l))}
            per_seed[f"{label}|{k}"] = [[s, int(x), int(y), int(xl), int(yl)] for s, x, y, xl, yl in zip(seeds, r, b, r_l, b_l)]
        for key in row["count-1"]:
            row[key] = sum(row[f"count-{k}"][key] for k in ps.COUNTS)
        rows[label] = row
        print(label, json.dumps({k: row[k] for k in ("seeds", "red_right", "blue_right", "both_right", "both_right_learned")}),
              flush=True)
    got = rows[list(rows)[2]]["both_right"]
    out = {"bar": f"both lone experts own count right on the same seed on at least {BAR_BOTH} of the 626 touching evaluation seeds "
                  f"(P1-r {P1R_BOTH}, original {CEILING_BEFORE}), read by the blob counter as P1-r's 527 was; then the 384 tuning "
                  "screen at +20 over B442", "counter_columns": "blob (the bar's read); *_learned: the P1-ai counter, beside it",
           "rows": rows, "p1bf_both_right": got, "count_bar_reached": got >= BAR_BOTH,
           "per_seed_columns": ["seed", "red right", "blue right", "red right learned", "blue right learned"], "per_seed": per_seed}
    sheet = root / (a.run or "paper1-p1bf-read")
    sheet.mkdir(parents=True, exist_ok=True)
    (sheet / "both.json").write_text(json.dumps(out, indent=1) + "\n")
    lines = ["| experts | seeds | red right | blue right | both right | by count (1, 2, 3) | both right, learned counter |",
             "|---|---:|---:|---:|---:|---|---:|"]
    for label, row in rows.items():
        lines.append(f"| {label} | {row['seeds']} | {row['red_right']} | {row['blue_right']} | {row['both_right']} | "
                     f"{', '.join(str(row[f'count-{k}']['both_right']) for k in ps.COUNTS)} | {row['both_right_learned']} |")
    (sheet / "both.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    pick16 = {k: pca.seeds_of(a.split, "evaluation", k)[:6 if k < 3 else 4] for k in ps.COUNTS}
    for colour in ("red", "blue"):
        quality_sheet(P / f"paper1-first-lone-{colour}", root / f"{a.adapter_prefix}-{colour}" / "eval-s1", pick16,
                      sheet / f"quality-{colour}.png")


def quality_sheet(folder_a, folder_b, seeds_by_k, path):
    """paper1_count_adapter.grid_png with short rows padded white, so counts with fewer seeds still join: per count, a row of
    folder_a's pictures over the same seeds from folder_b, 64 by 64 each with 2 pixel gaps, shown at twice size."""
    from PIL import Image
    rows = []
    for k, seeds in seeds_by_k.items():
        for f in (folder_a, folder_b):
            row = [np.asarray(Image.open(Path(f) / f"count-{k}" / f"{s:06d}.png").convert("RGB")) for s in seeds]
            rows.append(np.concatenate([np.pad(r, ((2, 2), (2, 2), (0, 0)), constant_values=255) for r in row], 1))
    width = max(r.shape[1] for r in rows)
    rows = [np.pad(r, ((0, 0), (0, width - r.shape[1]), (0, 0)), constant_values=255) for r in rows]
    grid = np.concatenate(rows, 0)
    Image.fromarray(grid).resize((grid.shape[1] * 2, grid.shape[0] * 2), Image.NEAREST).save(path)


def cmd_screen(a):
    root = Path(a.root)
    both = json.loads(Path(a.both_json or root / "paper1-p1bf-read" / "both.json").read_text())
    out_dir = root / (a.run or "paper1-p1bf-screen")
    out_dir.mkdir(parents=True, exist_ok=True)
    rec = {"p1bf_both_right": both["p1bf_both_right"], "bar": BAR_BOTH, "ran": bool(both["count_bar_reached"])}
    if not rec["ran"]:
        rec["why"] = f"the experts-alone read gave {both['p1bf_both_right']}, under {BAR_BOTH}; the screen runs only at or above it"
        (out_dir / "screen.json").write_text(json.dumps(rec, indent=1) + "\n")
        print(json.dumps(rec), flush=True)
        return
    run = out_dir.relative_to(root)
    adapters = ["--adapters", "on", "--adapter-red", str(root / f"{a.adapter_prefix}-red"),
                "--adapter-blue", str(root / f"{a.adapter_prefix}-blue"), "--root", str(root)]
    py = sys.executable
    for part, extra in (("single", []), ("best4", ["--tries", "4", "--pick-step", "22"])):
        subprocess.run([py, str(HERE / "paper1_adapted_best.py"), *adapters, "--run", f"{run}/{part}", *TUNE, "--limit", a.screen_limit, *extra], check=True)
    folders = [out_dir / "single", out_dir / "best4", root / "paper1-p1ah-screen-b442" / "rows",
               root / "paper1-p1aj-screen-n4" / "rows", root / "paper1-p1be-single" / "rows", root / "paper1-p1be-best4" / "rows"]
    folders = [str(f) for f in folders if (f / "count-1").exists()]
    subprocess.run([py, str(HERE / "paper1_count_read.py"), "read", "--root", str(root), "--run", f"{run}/read",
                    "--mean-empty", str(a.mean_empty), "--folders", ",".join(folders), *TUNE, "--limit", a.screen_limit], check=True)
    rec["read"] = str(out_dir / "read" / "count-read.json")
    (out_dir / "screen.json").write_text(json.dumps(rec, indent=1) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("stage", choices=["draw", "filter", "train", "pick", "read", "both", "screen"])
    ap.add_argument("--colour", choices=["red", "blue"], default="red")
    ap.add_argument("--run", default=None)
    ap.add_argument("--root", default=str(P))
    ap.add_argument("--edm2", default=str(ps.EDM2_DIR))
    ap.add_argument("--mean-empty", default=str(pcr.MEAN_EMPTY))
    ap.add_argument("--split", default=str(SPLIT))
    ap.add_argument("--counter", default=str(COUNTER))
    ap.add_argument("--adapter-prefix", default="paper1-p1bf-adapter", help="adapter folders <prefix>-red and <prefix>-blue")
    ap.add_argument("--both-json", default=None, help="screen: the both.json to gate on (default paper1-p1bf-read/both.json)")
    ap.add_argument("--screen-limit", default="128", help="screen: tuning seeds per count (128, the 384 screen)")
    ap.add_argument("--seeds", default=None, help="draw only: in place of DRAW_SEEDS (smoke)")
    ap.add_argument("--keep-per-count", type=int, default=KEEP_PER_COUNT)
    ap.add_argument("--limit", type=int, default=None, help="pick, read, both: the first n seeds per count (smoke)")
    ap.add_argument("--rank", type=int, default=RANK)
    ap.add_argument("--lr", type=float, default=LR)
    ap.add_argument("--updates", type=int, default=UPDATES)
    ap.add_argument("--ckpt-every", type=int, default=CKPT_EVERY)
    ap.add_argument("--micro-batch", type=int, default=None, help="split each batch of 64 into micro-batches (same gradient)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    {"draw": cmd_draw, "filter": cmd_filter, "train": cmd_train, "pick": cmd_pick, "read": cmd_read, "both": cmd_both,
     "screen": cmd_screen}[a.stage](a)


if __name__ == "__main__":
    main()
