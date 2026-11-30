#!/usr/bin/env python3
"""Paper 1, queue item P1-m (supervisor page, the count queue, 2026-11-29 20:00 UTC; run in RunPod batch two, 2026-11-30 13:35 UTC):
a preference fine-tune of the candidate's correction on count-right against count-wrong pictures, and the cheaper fine-tune on the
count-right pictures alone. Each is one change from the candidate recipe (width 192, 7,274 scenes, 48,000 updates; the candidate's
interaction.pt is the start), read twice per step on the 626 touching evaluation seeds against the shared bar, unchanged: counts
right at least 340 with red meets blue at least 517.

The pictures. The candidate, sampled with the correction applied twice per step (paper1_interaction.py sample --delta-applications 2),
at DRAW_SEEDS for each count (outside every split's seeds). label reads each picture with the automatic counter
(paper1_count_read.count_objects, settings unchanged): count-right when its red count and its blue count both equal the asked count.
Pairs: within each count, the count-right and count-wrong pictures in seed order, zipped (as many pairs as the smaller side).

The two fine-tunes (train --variant):
  dpo      Diffusion-DPO (Wallace et al., 2311.12908, as Paper 2's paper2_identity_dial.py --objective dpo) on delta, the reference
           the frozen candidate delta:
               loss = -log sigmoid(-beta/2 * [(e(w) - e_ref(w)) - (e(l) - e_ref(l))])
           e(x0) = mean over pixels of lambda(sigma) (D_new(x0 + sigma n) - x0)^2, Method A's own weighted denoising error, one sigma
           (the experts' log-normal draw) and one noise n shared by the winner and the loser; beta DPO_BETA (5,000, Paper 2's)
  winners  Method A's own denoising loss (training_loss) on the count-right pictures only, as if they were real joint scenes
Both: Adam at LR (1e-5, a fine-tune), BATCH pictures an update (16 pairs for dpo, 32 pictures for winners, so both see 32
pictures), UPDATES (2,000) updates, ckpt-<update>.pt every CKPT_EVERY (500) in paper1_interaction's checkpoint format; the kept one is
chosen by count on the touching tuning seeds (paper1_count_read.py pick), as P1-l chooses. W&B logs the loss, and for dpo the
implicit accuracy (share of pairs with a positive inside term) and the inside term.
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
import paper1_interaction as pi  # noqa: E402
import paper1_count_read as pcr  # noqa: E402

DEV = ps.DEV
P = ps.PAPER1_ROOT
CANDIDATE = P / "paper1-methodA-joint4-w192-u48k" / "interaction.pt"
DRAW_SEEDS = "740000-741023"
DPO_BETA, LR, UPDATES, CKPT_EVERY = 5000.0, 1e-5, 2000, 500
BATCH = 32


def load_pics(folder, k):
    files = sorted((Path(folder) / f"count-{k}").glob("*.png"))
    seeds = [int(f.stem) for f in files]
    return seeds, ps.load_pictures(Path(folder) / f"count-{k}", seeds)


def cmd_label(a):
    empty = ps.load_mean_empty(a.mean_empty)
    out = {"rule": "count-right when the red count and the blue count both equal the asked count (paper1_count_read.count_objects)"}
    for k in ps.COUNTS:
        seeds, pics = load_pics(a.draws, k)
        rc, bc = pcr.count_objects(pics, empty)
        right = [s for s, r, b in zip(seeds, rc, bc) if r == k and b == k]
        wrong = [s for s, r, b in zip(seeds, rc, bc) if not (r == k and b == k)]
        out[f"count-{k}"] = {"drawn": len(seeds), "right": right, "wrong": wrong, "pairs": min(len(right), len(wrong))}
        print(k, len(seeds), len(right), len(wrong), flush=True)
    Path(a.draws, "labels.json").write_text(json.dumps(out, indent=1) + "\n")


def to_x0(pics):
    """ps.load_pictures' (n, 64, 64, 3) on 0 to 1 as Method A's training pictures (n, 3, 64, 64) on -1 to 1."""
    return pics.float().permute(0, 3, 1, 2).contiguous() * 2 - 1


def weighted_error(nets, model, x0, k, sigma, noise):
    s4 = sigma.view(-1, 1, 1, 1)
    xt = x0 + s4 * noise
    with torch.no_grad():
        d_r, d_b, d_e = pi.expert_guesses(nets, xt, sigma, *pi.count_labels(k))
    d_new = pi.combined(d_r, d_b, d_e, model(xt, sigma, k, d_r, d_b, d_e))
    return (pi.loss_weight(s4) * (d_new - x0) ** 2).mean((1, 2, 3)), (d_r, d_b, d_e)


def cmd_train(a):
    folder = ps.run_dir(a)
    labels = json.loads(Path(a.draws, "labels.json").read_text())
    W, L, KW, KL = [], [], [], []
    for k in ps.COUNTS:
        seeds, pics = load_pics(a.draws, k)
        x = to_x0(pics)
        pos = {s: i for i, s in enumerate(seeds)}
        r, w = labels[f"count-{k}"]["right"], labels[f"count-{k}"]["wrong"]
        if a.variant == "dpo":
            n = min(len(r), len(w))
            W.append(x[[pos[s] for s in r[:n]]]); L.append(x[[pos[s] for s in w[:n]]]); KW += [k] * n
        else:
            W.append(x[[pos[s] for s in r]]); KW += [k] * len(r)
    xw, kw = torch.cat(W).to(DEV), torch.tensor(KW, device=DEV)
    xl = torch.cat(L).to(DEV) if L else None
    nets, _ = ps.load_three(a)
    model, record = pi.load_interaction(a.start)
    model = model.train().requires_grad_(True)
    ref = copy.deepcopy(model).eval().requires_grad_(False) if a.variant == "dpo" else None
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, betas=pi.BETAS)
    settings = {**record.get("settings", {}), "fine_tune": {"item": "P1-m", "variant": a.variant, "start": str(a.start),
                "start_update": record.get("update"), "draws": a.draws, "lr": a.lr, "updates": a.updates, "batch_pictures": BATCH,
                "examples": len(xw), **({"dpo_beta": a.beta, "pairs": len(xw)} if a.variant == "dpo" else {})}}
    wb = None
    try:
        import wandb
        wb = wandb.init(entity=pi.WANDB_ENTITY, project=pi.WANDB_PROJECT, name=f"paper1-count-pref-{a.variant}",
                        job_type="paper1-count-preference", dir=str(folder), config=settings["fine_tune"])
    except Exception as error:
        print(json.dumps({"wandb": f"not logging: {error}"}), flush=True)
    gen = torch.Generator().manual_seed(a.seed)
    curve, begin = [], time.time()
    pi.save_checkpoint(folder / "ckpt-000000.pt", model, settings, 0, None)
    for update in range(1, a.updates + 1):
        n = BATCH // 2 if a.variant == "dpo" else BATCH
        idx = torch.randint(len(xw), (n,), generator=gen).to(DEV)
        sigma = pi.draw_sigma(n, gen).to(DEV)
        noise = torch.randn((n, 3, 64, 64), generator=gen).to(DEV)
        if a.variant == "dpo":
            k = kw[idx]
            ew, _ = weighted_error(nets, model, xw[idx], k, sigma, noise)
            el, _ = weighted_error(nets, model, xl[idx], k, sigma, noise)
            with torch.no_grad():
                rw, _ = weighted_error(nets, ref, xw[idx], k, sigma, noise)
                rl, _ = weighted_error(nets, ref, xl[idx], k, sigma, noise)
            inside = -0.5 * a.beta * ((ew - rw) - (el - rl))
            loss = -F.logsigmoid(inside).mean()
            extra = {"implicit_acc": float((inside > 0).float().mean()), "inside": float(inside.mean())}
        else:
            loss = pi.training_loss(nets, model, xw[idx], kw[idx], sigma, noise)
            extra = {}
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        curve.append([update, float(loss.detach()), *extra.values()])
        if wb is not None and update % 10 == 0:
            wb.log({"loss": float(np.mean([c[1] for c in curve[-10:]])), **extra}, step=update)
        if update % CKPT_EVERY == 0:
            pi.save_checkpoint(folder / f"ckpt-{update:06d}.pt", model, settings, update, None)
            print(json.dumps({"update": update, "loss": round(float(np.mean([c[1] for c in curve[-100:]])), 6), **extra,
                              "minutes": round((time.time() - begin) / 60, 2)}), flush=True)
    rec = {"settings": settings["fine_tune"], "curve_every_10": curve[::10], "minutes": round((time.time() - begin) / 60, 2),
           "device": ps.device_name(), "wandb_run": wb.url if wb is not None else None}
    (folder / "train.json").write_text(json.dumps(rec, indent=1) + "\n")
    if wb is not None:
        wb.finish()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)
    lab = sub.add_parser("label")
    lab.add_argument("--draws", required=True)
    lab.add_argument("--mean-empty", default=str(pcr.MEAN_EMPTY))
    t = sub.add_parser("train")
    t.add_argument("--variant", choices=("dpo", "winners"), required=True)
    t.add_argument("--draws", required=True)
    t.add_argument("--run", required=True)
    t.add_argument("--root", default=str(P))
    t.add_argument("--start", default=str(CANDIDATE))
    t.add_argument("--lr", type=float, default=LR)
    t.add_argument("--updates", type=int, default=UPDATES)
    t.add_argument("--beta", type=float, default=DPO_BETA)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--red-net", default=str(ps.RED_NET))
    t.add_argument("--blue-net", default=str(ps.BLUE_NET))
    t.add_argument("--empty-net", default=str(ps.EMPTY_NET))
    t.add_argument("--edm2", default=str(ps.EDM2_DIR))
    a = ap.parse_args()
    {"label": cmd_label, "train": cmd_train}[a.stage](a)


if __name__ == "__main__":
    main()
