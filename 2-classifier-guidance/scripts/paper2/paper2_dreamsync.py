#!/usr/bin/env python3
"""P2-m's positive-only dial: DreamSync-style fine-tuning of the identity dial on verified two-clear pictures.

After Sun et al., DreamSync (NAACL 2025): generate, keep what a judge accepts, fine-tune a LoRA on the kept pictures with the
ordinary denoising loss. Here the judge is the blind kind calls (rules version 4) and the kept pictures are positives.jsonl from
paper2_varied_select.py: every training-pair picture of the varied pairs called two clear, each with the finished latent CO3
produced for it.

Everything but the objective is the Diffusion-DPO dial's (paper2_identity_dial.py --objective dpo, the oracle test's settings):
the same rank-4 adapter on every attention projection, the same window (steps 6 to 15 of CO3's 50, the dial on from step 6),
the same closeness term on the same cache at the same weight, the same learning rate, optimiser, gradient clip, number of
updates and checkpoints. Each update:

    for each of --per-update positives (2, so an update passes two training latents through the dial, as one DPO preference
    passes its winner and loser):
        k     drawn from the window;  z fresh noise (seed * 1,000,000 + 10 * update + j)
        x_k = sqrt(a_k) * x0 + sqrt(1 - a_k) * z               x0 the positive's saved finished latent
        e   = mean((eps_dial(x_k, k) - z)^2)                  the joint prompt's own prediction, no guidance, dial at strength 1
    task  = task_weight * mean of e over the positives
    loss  = task + closeness_weight * drift                   drift as in the DPO run, on 4 cached states of other prompts

The prediction is the one the DPO loss trains (cond_eps: "a A and a B" alone, no guidance), so the two dials differ only in
the objective and in which latents they see (DPO: the matched winner and loser; DreamSync: every two-clear training picture).
--task-weight defaults to 1, the ordinary loss. Each backward is scaled against fp16 underflow as the DPO and closeness terms
are. The guards are the DPO run's: a closeness weight of 0 or less stops before step 1; the task term and the adapter's gradient
must not be exactly 0 at step 1; the closeness term must not be exactly 0 at the first step after the dial moved.

Checkpoints are written as paper2_identity_dial.save_dial writes them (dial_from_step, window, rank and targets included), so
`paper2_identity_dial.py draw --ckpt` and `paper2_oracle_test.py measure --ckpts` read them unchanged.

    python paper2_dreamsync.py train --dry-run --out <dir>                                  # stand-in model, CPU, a few steps
    python paper2_dreamsync.py train --positives <select>/positives.jsonl --window 6 16 \\
        --closeness-cache <paper2-early-window-closeness-cache>/closeness-cache.pt --closeness-weight 13874.134604052408 \\
        --lr 1e-4 --steps 1000 --ckpt-steps 250 500 1000 --out <paper2-p2m-dreamsync>
"""
from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paper2_identity_dial as dm  # noqa: E402

DEFAULT_PER_UPDATE = 2


def read_positives(path: Path) -> list[dict]:
    out = []
    for n, ln in enumerate(Path(path).read_text().splitlines(), 1):
        if not ln.strip():
            continue
        r = json.loads(ln)
        for need in ("a", "b", "seed", "latent"):
            if need not in r:
                raise SystemExit(f"{path} line {n}: no {need!r}")
        if r.get("kind", "two_clear") != "two_clear":
            raise SystemExit(f"{path} line {n}: kind {r.get('kind')!r}; positives are two clear only")
        out.append({**r, "x0": torch.load(str(r["latent"]), map_location="cpu", weights_only=False)})
    if not out:
        raise SystemExit(f"{path}: no positives")
    shapes = {tuple(r["x0"].shape) for r in out}
    if len(shapes) != 1:
        raise SystemExit(f"{path}: latents of several shapes {shapes}")
    return out


def stand_in_positives(sampler: dm.Sampler, out: Path) -> Path:
    folder = out / "stand-in-latents"
    folder.mkdir(parents=True, exist_ok=True)
    lines = []
    for i, (pa, pb, seed) in enumerate((("cheetah", "cougar", 16001), ("duck", "goose", 16002), ("cheetah", "cougar", 16003))):
        path = folder / f"{i}.pt"
        torch.save(sampler.start(seed), path)
        lines.append(json.dumps({"a": pa, "b": pb, "seed": seed, "latent": str(path), "kind": "two_clear"}))
    path = out / "stand-in-positives.jsonl"
    path.write_text("\n".join(lines) + "\n")
    return path


def denoise_backward(sampler: dm.Sampler, dial: dm.Dial, params, items: list[tuple], weight: float,
                     scale: float = dm.CLOSENESS_GRAD_SCALE) -> dict:
    """The task term's gradient added to the dial's parameters: weight * mean over items of the denoising error, each item
    (positive, k, noise) backward on its own graph, scaled against fp16 underflow and unscaled after. Dial at strength 1."""
    dial.set_strength(1.0)
    before = dm.grad_snapshot(params)
    device = next(sampler.unet.parameters()).device
    while True:
        for p in params:
            p.grad = None
        errs = []
        for pos, k, noise in items:
            sampler.set_pair(pos["a"], pos["b"])
            x0 = pos["x0"].to(device)
            at = sampler.alpha(k)
            xk = (at.sqrt() * x0.float() + (1 - at).sqrt() * noise).to(x0.dtype)
            e = ((sampler.cond_eps(xk, k).float() - noise) ** 2).mean()
            (scale * weight * e / len(items)).backward()
            errs.append(float(e.detach()))
        finite = all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in params)
        if finite or scale <= 1.0:
            break
        scale /= 2.0
    if not finite:
        raise SystemExit("the denoising term's gradient is not finite even unscaled")
    for p, b in zip(params, before):
        p.grad = b + (torch.zeros_like(p) if p.grad is None else p.grad) / scale
    return {"errors": errs, "task": weight * statistics.fmean(errs), "grad_scale": scale}


def train(a: argparse.Namespace) -> dict:
    if a.closeness_weight is None or a.closeness_weight <= 0:
        raise SystemExit("closeness weight must be above 0: every dial run carries the closeness term")
    if a.task_weight <= 0:
        raise SystemExit("--task-weight must be above 0")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(a.seed)
    torch.manual_seed(a.seed)
    mem = dm.MemoryLog(a.device)
    if a.dry_run:
        window = tuple(a.window) if a.window else (2, 5)
        sampler = dm.stand_in_sampler(a.seed)
        cache_path = a.closeness_cache
        if cache_path is None:
            import subprocess
            cache_path = out / "closeness-cache.pt"
            r = subprocess.run([sys.executable, str(HERE / "paper2_identity_dial.py"), "closeness-cache", "--dry-run",
                                "--window", str(window[0]), str(window[1]), "--out", str(cache_path)],
                               capture_output=True, text=True)
            if r.returncode != 0:
                raise SystemExit(f"the stand-in closeness cache failed: {r.stdout}{r.stderr}")
        pos_path = a.positives or stand_in_positives(sampler, out)
    else:
        for need in ("positives", "window", "closeness_cache"):
            if not getattr(a, need):
                raise SystemExit(f"--{need.replace('_', '-')} is required unless --dry-run")
        window, cache_path, pos_path = tuple(a.window), a.closeness_cache, a.positives
        sampler = dm.co3_sampler(a.device, out)
        mem.mark("after_model")
    positives = read_positives(pos_path)
    cache = dm.load_closeness_cache(cache_path, sampler.kind, sampler.n_steps)
    outside = sorted({e["k"] for e in cache if not window[0] <= e["k"] < window[1]})
    if outside:
        raise SystemExit(f"{cache_path} holds states at steps {outside}, outside the window {window}")
    if not sampler.corrected_steps <= window[0] < window[1] <= sampler.n_steps:
        raise SystemExit(f"window {window} must sit in {sampler.corrected_steps}..{sampler.n_steps}")
    dial_from = window[0]
    per_update = min(a.per_update, len(positives))

    dial = dm.attach_dial(sampler.unet, dm.RANK)
    params = dial.parameters()
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.AdamW(params, lr=a.lr)
    ckpt_steps = sorted(set(a.ckpt_steps or []) | {a.steps})
    pairs = sorted({f"{r['a']}|{r['b']}" for r in positives})
    meta = {"objective": "dreamsync", "route": None, "reward": None, "window": list(window), "dial_from_step": dial_from,
            "closeness_weight": a.closeness_weight, "task_weight": a.task_weight, "lr": a.lr, "steps": a.steps,
            "seed": a.seed, "dry_run": a.dry_run, "n_layers": len(dial.layers), "per_update": per_update,
            "positives": str(pos_path), "n_positives": len(positives), "n_animal_pairs": len(pairs),
            "pairs": {p: sum(f"{r['a']}|{r['b']}" == p for r in positives) for p in pairs},
            "attention": sampler.attention, "closeness_cache": str(cache_path), "closeness_batch": a.closeness_batch,
            "closeness_grad_scale": a.closeness_grad_scale, "closeness_prompts": sorted({e["prompt"] for e in cache}),
            "grad_clip": a.grad_clip,
            "dreamsync_prediction": "the joint prompt's own prediction, no guidance (cond_eps), dial at strength 1",
            "dreamsync_noise": "a fresh noise per positive from --seed * 1,000,000 + 10 * update + j; k drawn per positive",
            "sampling": "positives drawn uniformly without replacement within an update, with replacement across updates"}
    (out / "run.json").write_text(json.dumps({**meta, "ckpt_steps": ckpt_steps,
                                              "started": time.strftime("%Y-%m-%dT%H:%M:%S")}, indent=1))
    tracker = dm.Tracker("disabled" if a.dry_run and a.wandb_mode == "online" else a.wandb_mode, a.wandb_project,
                         out.name, meta, out)
    print(f"DreamSync dial: {len(dial.layers)} attention projections at rank {dm.RANK}, "
          f"{sum(p.numel() for p in params):,} trainable weights; {len(positives)} positives over {len(pairs)} animal pairs, "
          f"{per_update} an update; window {window}; task weight {a.task_weight}; closeness on {a.closeness_batch} of "
          f"{len(cache)} cached states, weight {a.closeness_weight}", flush=True)

    log = open(out / "train-log.jsonl", "a")
    device = next(sampler.unet.parameters()).device
    task_checked = closeness_checked = False
    moved_at = None
    errs_by_pair: dict[str, list[float]] = {}
    t0 = time.time()
    for step in range(1, a.steps + 1):
        chosen = rng.sample(positives, per_update)
        items = []
        for j, pos in enumerate(chosen):
            k = rng.randrange(window[0], window[1])
            g = torch.Generator().manual_seed(a.seed * 1_000_000 + 10 * step + j)
            items.append((pos, k, torch.randn(pos["x0"].shape, generator=g).to(device, torch.float32)))
        batch = rng.sample(cache, min(a.closeness_batch, len(cache)))
        opt.zero_grad(set_to_none=True)
        if step == 1:
            mem.mark("before_task")
            mem.reset_peak()
        before = dm.grad_snapshot(params)
        info = denoise_backward(sampler, dial, params, items, a.task_weight)
        task_grad = dm.grad_norm_since(params, before)
        if step == 1:
            mem.peak("task_peak")
            mem.mark("before_closeness")
            mem.reset_peak()
        dial.set_strength(1.0)
        before = dm.grad_snapshot(params)
        drift, close_scale = dm.closeness_backward(sampler, params, batch, a.closeness_weight, a.closeness_grad_scale,
                                                   check_graph=step == 1)
        close_grad = dm.grad_norm_since(params, before)
        term = a.closeness_weight * drift
        dial.set_strength(0.0)
        if step == 1:
            mem.peak("closeness_peak")
        gnorm = float(torch.nn.utils.clip_grad_norm_(params, a.grad_clip))
        opt.step()

        if not task_checked:
            if info["task"] == 0.0 or task_grad == 0.0 or gnorm == 0.0:
                raise SystemExit(f"the denoising term is not reaching the dial at step {step} (value {info['task']}, "
                                 f"gradient norm {task_grad}, total {gnorm})")
            task_checked = True
        if not closeness_checked and moved_at is not None and step > moved_at:
            if term == 0.0 or close_grad == 0.0:
                raise SystemExit(f"closeness term is exactly 0 at step {step}, after the dial moved at step {moved_at}")
            closeness_checked = True
        if moved_at is None and task_grad > 0:
            moved_at = step

        share = term / (info["task"] + term) if info["task"] + term > 0 else 0.0
        for (pos, k, _), e in zip(items, info["errors"]):
            errs_by_pair.setdefault(f"{pos['a']}|{pos['b']}", []).append(e)
        row = {"step": step, "positives": [{"id": pos.get("id"), "pair": f"{pos['a']}|{pos['b']}", "seed": pos["seed"],
                                            "k": k, "error": e} for (pos, k, _), e in zip(items, info["errors"])],
               "closeness_states": [f"{e['prompt']}|{e['seed']}|{e['k']}" for e in batch],
               "task_loss": info["task"], "task_grad_norm": task_grad, "task_grad_scale": info["grad_scale"],
               "drift": drift, "closeness_term": term, "closeness_grad_norm": close_grad, "closeness_share": share,
               "closeness_grad_scale": close_scale, "grad_norm": gnorm, "seconds": round(time.time() - t0, 2)}
        log.write(json.dumps(row) + "\n")
        log.flush()
        tracker.log({"train/task_loss": info["task"], "train/drift": drift, "train/closeness_share": share,
                     "train/grad_norm": gnorm, "train/task_grad_norm": task_grad, "train/closeness_grad_norm": close_grad},
                    step)
        if step % a.log_every == 0 or step <= 2:
            print(f"step {step}/{a.steps}: denoising {info['task']:.4f} (grad {task_grad:.3g}); closeness drift {drift:.3g}, "
                  f"share {share:.3f} (grad {close_grad:.3g}); {time.time() - t0:.0f} s", flush=True)
        if step == min(dm.CLOSENESS_REPORT_STEP, a.steps):
            (out / "closeness.json").write_text(json.dumps(
                {"step": step, "closeness_weight": a.closeness_weight, "drift": drift, "closeness_term": term,
                 "task_loss": info["task"], "closeness_share": share, "task_grad_norm": task_grad,
                 "closeness_grad_norm": close_grad}, indent=1))
        if step in ckpt_steps:
            path = out / f"ckpt-{step}" / "dial.pt"
            dm.save_dial(dial.state(), path, {**meta, "step": step})
            print(f"checkpoint {path} (norm {dm.state_norm(dial.state()):.6g})", flush=True)
    log.close()
    every = [e for v in errs_by_pair.values() for e in v]
    summary = {**meta, "error_per_pair": {k: {"n": len(v), "mean": statistics.fmean(v)} for k, v in sorted(errs_by_pair.items())},
               "error_mean": statistics.fmean(every), "seconds": round(time.time() - t0, 2),
               "seconds_per_step": round((time.time() - t0) / a.steps, 3), "memory": mem.summary(),
               "final_norm": dm.state_norm(dial.state())}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    tracker.finish({"error_mean": summary["error_mean"]})
    print(f"done: {summary['seconds_per_step']} s a step; memory {json.dumps(summary['memory'])}", flush=True)
    return summary


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--dry-run", action="store_true", help="stand-in CO3 and positives, CPU")
    t.add_argument("--positives", type=Path, default=None, help="positives.jsonl from paper2_varied_select.py")
    t.add_argument("--window", type=int, nargs=2, default=None, metavar=("LO", "HI"))
    t.add_argument("--closeness-cache", type=Path, default=None)
    t.add_argument("--closeness-batch", type=int, default=4)
    t.add_argument("--closeness-weight", type=float, default=None)
    t.add_argument("--closeness-grad-scale", type=float, default=dm.CLOSENESS_GRAD_SCALE)
    t.add_argument("--task-weight", type=float, default=1.0, help="the denoising term's weight (1: the ordinary loss)")
    t.add_argument("--per-update", type=int, default=DEFAULT_PER_UPDATE, help="positives per update")
    t.add_argument("--steps", type=int, default=1000)
    t.add_argument("--ckpt-steps", type=int, nargs="*", default=None)
    t.add_argument("--lr", type=float, default=1e-4)
    t.add_argument("--grad-clip", type=float, default=1.0)
    t.add_argument("--log-every", type=int, default=10)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--device", default="cuda")
    t.add_argument("--wandb-mode", choices=("online", "offline", "disabled"), default="online")
    t.add_argument("--wandb-project", default=dm.WANDB_PROJECT)
    a = p.parse_args(argv)
    if a.dry_run:
        a.device = "cpu"
    train(a)


if __name__ == "__main__":
    main()
