#!/usr/bin/env python3
"""When does identity lock during CO3 sampling on SDXL: branch one CO3 trajectory at several steps with fresh noise.

For each pair and seed, CO3 alone (no adapter attached, the identity dial's draw-co3 rollout and decode from
paper2_identity_dial.py) runs once from the seed's starting noise, and its state is kept at each branch step k (the
state before step k runs; step 0 is the starting noise). From each kept state, two branches continue to the finished
picture, each with its own fresh noise:

    eps   = CO3's guided joint-prompt prediction at step k (the same prediction its step k makes after correcting)
    x0    = (x_k - sqrt(1 - a_k) * eps) / sqrt(a_k)          the estimate of the finished latent at step k
    x_k'  = sqrt(a_k) * x0 + sqrt(1 - a_k) * z,  z fresh     the same estimate, its noise part replaced

so x_k' = x_k + sqrt(1 - a_k) * (z - eps), computed in that form. Each branch then runs CO3's own steps k to 49
(its corrector included where k is below 6), with every random source seeded from the branch's own seed first, since
the corrector draws noise of its own. If the two branches from step k come out alike, what the picture shows was
already decided by step k; if they differ as much as two unrelated draws, it was not.

Branch seeds are 100 * seed + 2 * k + branch (branch 0 or 1), the same for every pair at a seed, as the starting
noise is. The unbranched trajectory's own picture is saved as reference.png beside the branches, kept off the sheet.

    python3 paper2_identity_lock.py choose --key <paper2-first-identity-test>/blind/key/key.json --test 10 --ceiling 10 \\
        --seed 0 --out <paper2-identity-lock>/pairs.txt
    python3 paper2_identity_lock.py draw --pairs-file <part>.txt --seeds 13001 13002 --steps 0 5 10 15 20 30 40 \\
        --branches 2 --out <paper2-identity-lock>/draw
    python3 paper2_identity_lock.py collect --draw <paper2-identity-lock>/draw --out <paper2-identity-lock>

With --save-latents, `draw` also saves each branch's finished latent (the state after step 49, before the decode) as
step-KK-branch-B.pt beside its picture, for the preference route (paper2_pick_sheets.py, then
paper2_identity_dial.py train --objective dpo). Off by default; nothing else changes.

`collect` writes pictures.csv (the branch pictures only, for paper2_sheets.py; step and branch go to the key) and
proxy.json: for every branch step, the mean absolute difference between the two branches' pictures in grey levels
(0 to 255, over every pixel and channel), per pair and seed and summarised over them. Needs no GPU.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

STEPS = (0, 5, 10, 15, 20, 30, 40)
BRANCHES = 2


def branch_seed(seed: int, k: int, b: int) -> int:
    return 100 * seed + 2 * k + b


def choose(a: argparse.Namespace) -> None:
    """Pick the pairs: `--test` of the dial's test pairs and `--ceiling` of its ceiling pairs, by a seeded shuffle of
    each set's sorted pair list. Writes one "slug" per line and a JSON record of the choice beside it."""
    from paper2_identity_dial import slug_of
    key = json.loads(Path(a.key).read_text())["pictures"]
    by_set: dict[str, set[str]] = {}
    for e in key.values():
        by_set.setdefault(e["set"], set()).add(e["pair"])
    rng = random.Random(a.seed)
    chosen = []
    for set_, n in (("test", a.test), ("ceiling", a.ceiling)):
        pairs = sorted(by_set.get(set_, ()))
        rng.shuffle(pairs)
        if n > len(pairs):
            raise SystemExit(f"asked {n} {set_} pairs; the key holds {len(pairs)}")
        chosen += [(set_, p) for p in pairs[:n]]
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(f"{slug_of(*p.split('|'))}\n" for _, p in chosen))
    out.with_suffix(".json").write_text(json.dumps({"key": str(a.key), "seed": a.seed,
                                                    "pairs": [{"set": s, "pair": p} for s, p in chosen]}, indent=1))
    print(f"{len(chosen)} pairs -> {out}")


def draw(a: argparse.Namespace) -> None:
    """Every pair at every seed: the reference trajectory, then `--branches` fresh-noise branches from each step."""
    import torch
    from composers.utils_custom import seed_everything
    from paper2_identity_dial import co3_sampler, read_pairs, slug_of, to_pil, DialLinear

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sampler = co3_sampler(a.device, out)
    if any(isinstance(m, DialLinear) for m in sampler.unet.modules()):
        raise SystemExit("CO3 here is drawn by a U-Net with no adapter attached")
    steps = sorted(set(a.steps))
    if steps[0] < 0 or steps[-1] >= sampler.n_steps:
        raise SystemExit(f"branch steps must lie in 0 to {sampler.n_steps - 1}")
    for pa, pb, _ in read_pairs(a.pairs_file):
        sampler.set_pair(pa, pb)
        for seed in a.seeds:
            folder = out / slug_of(pa, pb) / f"seed-{seed}"
            done = folder / "draw.json"
            if done.exists():
                print(f"{pa} and {pb} seed {seed}: drawn, skipped", flush=True)
                continue
            if folder.exists():
                aside = folder.with_name(f"{folder.name}.part-{time.strftime('%Y%m%dT%H%M%S')}")
                folder.rename(aside)
                print(f"moved a part-drawn {folder} aside to {aside}", flush=True)
            folder.mkdir(parents=True)
            t0 = time.time()
            # the reference trajectory, keeping the state before each branch step
            x = sampler.start(seed)
            kept = {}
            for i in range(sampler.n_steps):
                if i in steps:
                    kept[i] = x.detach().clone()
                x = sampler.rollout(x, i, i + 1, None, sampler.n_steps, 0.0)
            to_pil(sampler.finish(x)).save(folder / "reference.png")
            t_ref = time.time() - t0
            pictures = []
            for k in steps:
                xk = kept[k]
                with torch.no_grad():
                    eps = sampler.guided_eps(xk, k).float()
                ak = sampler.alpha(k)
                for b in range(a.branches):
                    s = branch_seed(seed, k, b)
                    g = torch.Generator(device=xk.device).manual_seed(s)
                    z = torch.randn(xk.shape, generator=g, device=xk.device, dtype=torch.float32)
                    xb = (xk.float() + (1 - ak).sqrt() * (z - eps)).to(xk.dtype)
                    seed_everything(s)
                    xb = sampler.rollout(xb, k, sampler.n_steps, None, sampler.n_steps, 0.0)
                    path = folder / f"step-{k:02d}-branch-{b}.png"
                    to_pil(sampler.finish(xb)).save(path)
                    entry = {"picture": str(path), "step": k, "branch": b, "branch_seed": s}
                    if a.save_latents:   # the finished latent, for the preference route's training (default off)
                        latent = path.with_suffix(".pt")
                        torch.save(xb.detach().cpu(), latent)
                        entry["latent"] = str(latent)
                    pictures.append(entry)
            secs = time.time() - t0
            done.write_text(json.dumps({"a": pa, "b": pb, "pair": f"{pa}|{pb}", "seed": seed, "steps": steps,
                                        "branches": a.branches, "attention": sampler.attention,
                                        "reference": str(folder / "reference.png"), "pictures": pictures,
                                        "seconds_reference": round(t_ref, 1), "seconds": round(secs, 1)}, indent=1))
            print(f"{pa} and {pb} seed {seed}: {len(pictures)} branches in {secs:.0f} s (reference {t_ref:.0f} s)",
                  flush=True)


def mad(p: str, q: str) -> float:
    """Mean absolute difference of two pictures in grey levels, over every pixel and channel."""
    import numpy as np
    from PIL import Image
    x = np.asarray(Image.open(p).convert("RGB"), dtype=np.float32)
    y = np.asarray(Image.open(q).convert("RGB"), dtype=np.float32)
    return float(np.abs(x - y).mean())


def collect(a: argparse.Namespace) -> None:
    """pictures.csv for the blind sheet and proxy.json, the two-branch difference per step."""
    draws = sorted(Path(a.draw).glob("*/seed-*/draw.json"))
    if not draws:
        raise SystemExit(f"no finished draws under {a.draw}")
    rows, per_step, per_item, seconds = [], {}, [], 0.0
    for d in draws:
        r = json.loads(d.read_text())
        seconds += r["seconds"]
        by_step: dict[int, dict[int, str]] = {}
        for p in r["pictures"]:
            rows.append({"picture": p["picture"], "a": r["a"], "b": r["b"], "pair": r["pair"], "seed": r["seed"],
                         "step": p["step"], "branch": p["branch"]})
            by_step.setdefault(p["step"], {})[p["branch"]] = p["picture"]
        item = {"pair": r["pair"], "seed": r["seed"], "seconds": r["seconds"], "mad": {}, "mad_to_reference": {}}
        for k, br in sorted(by_step.items()):
            if 0 in br and 1 in br:
                item["mad"][k] = round(mad(br[0], br[1]), 3)
                per_step.setdefault(k, []).append(item["mad"][k])
            item["mad_to_reference"][k] = round(statistics.fmean(mad(br[b], r["reference"]) for b in br), 3)
        per_item.append(item)
    out = Path(a.out)
    with open(out / "pictures.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["picture", "a", "b", "pair", "seed", "step", "branch"])
        w.writeheader()
        w.writerows(rows)
    summary = {str(k): {"n": len(v), "mean": round(statistics.fmean(v), 2), "median": round(statistics.median(v), 2),
                        "min": round(min(v), 2), "max": round(max(v), 2)} for k, v in sorted(per_step.items())}
    (out / "proxy.json").write_text(json.dumps({
        "what": "mean absolute difference between the two fresh-noise branches from each step, grey levels 0 to 255",
        "pairs_and_seeds": len(per_item), "pictures": len(rows), "gpu_seconds": round(seconds, 1),
        "by_step": summary, "items": per_item}, indent=1))
    print(f"{len(rows)} pictures from {len(per_item)} pairs and seeds; {seconds / 3600:.2f} GPU hours")
    for k, s in summary.items():
        print(f"  from step {k:>2}: mean {s['mean']:6.2f}, median {s['median']:6.2f} grey levels (n {s['n']})")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("choose")
    c.add_argument("--key", type=Path, required=True)
    c.add_argument("--test", type=int, default=10)
    c.add_argument("--ceiling", type=int, default=10)
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--out", type=Path, required=True)
    d = sub.add_parser("draw")
    d.add_argument("--pairs-file", type=Path, required=True)
    d.add_argument("--seeds", type=int, nargs="+", required=True)
    d.add_argument("--steps", type=int, nargs="+", default=list(STEPS))
    d.add_argument("--branches", type=int, default=BRANCHES)
    d.add_argument("--save-latents", action="store_true",
                   help="also save each branch's finished latent beside its picture (<picture>.pt), for "
                        "paper2_identity_dial.py train --objective dpo")
    d.add_argument("--out", type=Path, required=True)
    d.add_argument("--device", default="cuda")
    o = sub.add_parser("collect")
    o.add_argument("--draw", type=Path, required=True)
    o.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    return {"choose": choose, "draw": draw, "collect": collect}[a.cmd](a)


if __name__ == "__main__":
    main()
