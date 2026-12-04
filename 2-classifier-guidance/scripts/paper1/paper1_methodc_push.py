#!/usr/bin/env python3
"""Paper 1, CT9 item P1-cj: the fair Method C push, sampling only (supervisor page, 2026-12-04 04:21 UTC, the QI7 entry; bar and
prediction there). A noise-aware classifier learns to tell the composed sampler's own half-drawn states from real joint scenes
noised to the same level, and its gradient pushes B442's sampler toward the real side.

B442 is paper1_best_sampler.py sample with every switch at its default (centre-head correction applied twice per step, layout repair
at step 14 held 8, single try). This file imports paper1_best_sampler.py, paper1_counter_guide.py (its guided_heun: best_heun line
for line with a hook after each step's first evaluation), paper1_interaction.py, paper1_sample.py, paper1_disc.py and
investigation/qi_measure.py, and changes none of them.

Subcommands:

  states    B442's sampler on the given seeds and count, saving the noisy state x at every sampler step 0 to 31 (the state the
            step starts from, at sigma t[i], after any earlier repair or hold has acted) as float16, states/count-<k>/<first>-<last>.pt
            holding {"seeds", "count", "states" (n, 32, 3, 64, 64)}; the finished pictures go to count-<k>/ as usual. The hook
            returns x and D unchanged, so the pictures are B442's. Seeds: 60000 to 61023 (1,024), outside the tuning (10000s),
            evaluation (20000s) and check (30000s) sets and every other seed range the paper1 scripts use (50000 to 51023 is
            paper1_countsteer's fit set). Count 1 takes 60000-60341, count 2 60342-60682, count 3 60683-61023. CHOICE: the seeds are
            not filtered to touching cases, since that needs lone samples these seeds do not have; at counts 2 and 3 the split's
            touching share is 0.93 and 0.99, at count 1 0.54.

  train     the classifier (NoiseClassifier below): logit of "real" for a noisy picture x at noise level sigma and count k.
            Fake examples: the saved states, each at its step's sigma. Real examples: the 6,546 training scenes of the training pack
            (paper1-pack-joint4-touching/s1 less the 728 held out, paper1_interaction.split_scenes, the split every correction
            trained on; the 728 stay untouched for the reads) noised x0 + sigma n to the same sigma: each update draws 128 states
            (seed and step uniform) and 128 real scenes, the real scenes taking the fake half's steps one for one, with the scene's
            own count. Binary cross-entropy, Adam 2e-4, betas (0.9, 0.99), CLS_UPDATES updates, one CPU generator. Held out for its
            validation: seeds with seed mod 10 = 0 (103 trajectories) and training scenes with index mod 10 = 0; the validation
            reports balanced accuracy per sampler step on every held-out state against as many real scenes noised to that sigma.
            --fake-source state (the first run, paper1-p1cj-cls) uses the saved states as they are. Its held-out check failed: on
            the 103 held-out trajectories it called the states real (mean p(real) 1.00, balanced accuracy 0.50) at steps 0 to 19,
            and separated them only from step 23 (0.88), while training batches read 1.0. A state is a fixed function of its seed's
            starting noise, so the network learned the 921 training seeds' noise patterns, and the real side's noise is fresh each
            draw. Two repairs keep the comparison (the sampler's own output against real scenes at the same sigma) and give the
            fake side fresh noise: --fake-source renoised builds the step-i example from the first later state whose sigma is at
            most half of t[i], topped up with fresh noise to t[i] (fresh noise at least 3/4 of the noise variance); --fake-source
            final builds it from the step-31 state (sigma 0.002, the finished picture) noised fresh to t[i] (discriminator
            guidance's recipe, Kim et al. 2023). RULE, stated before either was trained: the push uses the one with the higher mean
            held-out balanced accuracy on the sampler's actual states (balanced_accuracy, what the push sees) over steps 4 to 24;
            ties to renoised. The validation also reports balanced_accuracy_training_construction.

  sample    B442's sampler with the push: at sampler steps --push-steps (4 to 24), every evaluation of the composed denoiser D (both
            of a Heun step's evaluations, and the repair's look-ahead preview evaluations at those steps) becomes
                D'(x; sigma) = D(x; sigma) + w * c(sigma) * grad_x log p(real | x, sigma, k),   c(sigma) = sigma^2,
            log p(real | ...) = log sigmoid(classifier logit), the gradient through the classifier only (the experts and the
            correction are not differentiated). CHOICE, c(sigma) = sigma^2: D relates to the score by score = (D - x) / sigma^2, so
            adding w sigma^2 grad log p(real | x) to D adds w grad log p(real | x) to the score; w = 1 is Bayes' rule's posterior
            p(x | real), the classifier-guidance form. With w = 0 the gradient is still computed and w * c(sigma) times it (exact
            zeros) is added, so --push-weight 0 must give B442's pictures byte for byte (the identity check). Records per step:
            mean p(real) before the push and the push's root-mean-square size on the 0-to-1 picture scale, in push.json.
            --push-weight-from choice.json takes w from `choose`.

  choose    w on the 33 check cases (split check set, touching, first 11 per count), after the grid was sampled and read by
            paper1_improved_sampler.py read-learned. RULE (stated before any grid picture exists): a w is allowed when its counts
            right and its pixel contact (learned read, pooled over the 33) are each at least w = 0's; among the allowed, the lowest
            mean QI6-style fake score wins, ties to the smaller w; w = 0 is always allowed, so if nothing beats it the push is off.
            The QI6-style fake score: qi_measure's group-norm network and training (train_cnn: Adam 1e-3, 40 epochs, batch 64,
            flips) trained once, real (0) against generated (1): real = 384 training-pack scenes (128 per count, fixed draw, never
            the 728), generated = B442's 384 tuning screen pictures; the score of a picture is its sigmoid output; a w's score is
            the mean over its 33 pictures. The classifier never sees a check case or the push's classifier.

Outputs: <run>/states/, <run>/count-<k>/ (states and sample), cls.pt and train.json (train), push.json and summary.json (sample),
choice.json (choose).
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "investigation"))
import paper1_sample as ps  # noqa: E402
import paper1_disc as pdisc  # noqa: E402
import paper1_interaction as pi  # noqa: E402
import paper1_best_sampler as pbs  # noqa: E402
import paper1_counter_guide as pcg  # noqa: E402

DEV = ps.DEV
ROOT = ps.PAPER1_ROOT
POSITIVES = ROOT / "paper1-pack-joint4-touching" / "s1"
B442_SCREEN = ROOT / "paper1-p1ah-screen-b442" / "rows"
CLS_WIDTH = 64
CLS_UPDATES = 8000
CLS_BATCH = 128                  # per class per update
CLS_LR = 2e-4
CLS_SEED = 7
VAL_MOD = 10
PUSH = {}                        # the push settings, the classifier and the per-step log, set by cmd_sample


# ---------------------------------------------------------------------------------------------------------------------------------------
# The classifier


class NoiseClassifier(nn.Module):
    """logit of real for x (n, 3, 64, 64) at sigma (n,) and count (n,): c_in(sigma) x, a 3 by 3 convolution to w channels, then
    paper1_interaction.Block (group norm, scale and shift from the conditioning, SiLU, convolutions, skip) at 64 (w), 32 (2w),
    16 (2w) and 8 (4w) with average pools between, group norm, SiLU, the mean over the grid and one linear output. Conditioning:
    32 Fourier features of log(sigma) / 4 and the count one-hot, through a two-layer MLP to 256."""

    def __init__(self, w=CLS_WIDTH):
        super().__init__()
        self.cond = nn.Sequential(nn.Linear(pi.FOURIER + 3, pi.EMB), nn.SiLU(), nn.Linear(pi.EMB, pi.EMB), nn.SiLU())
        self.conv_in = nn.Conv2d(3, w, 3, padding=1)
        self.blocks = nn.ModuleList([pi.Block(w, w), pi.Block(w, 2 * w), pi.Block(2 * w, 2 * w), pi.Block(2 * w, 4 * w)])
        self.norm = nn.GroupNorm(pi.GROUPS, 4 * w)
        self.lin = nn.Linear(4 * w, 1)

    def forward(self, x, sigma, count):
        e = self.cond(torch.cat([pi.fourier(sigma.float()), F.one_hot(count.long() - 1, 3).float()], 1))
        h = self.conv_in(pi.c_in(sigma.float().view(-1, 1, 1, 1)) * x.float())
        for j, b in enumerate(self.blocks):
            if j:
                h = F.avg_pool2d(h, 2)
            h = b(h, e)
        return self.lin(F.silu(self.norm(h)).mean((2, 3)))[:, 0]


def load_classifier(path):
    ck = torch.load(path, map_location="cpu")
    net = NoiseClassifier(ck["width"])
    net.load_state_dict(ck["state"])
    return net.to(DEV).eval().requires_grad_(False), ck


# ---------------------------------------------------------------------------------------------------------------------------------------
# states


def base_args(args, rest):
    base = pbs.build_parser().parse_args(["sample", "--run", args.run, "--root", args.root] + rest)
    if base.tries != 1 or base.counter != "blob" or pbs.parse_steps(base.repair_steps) != [14] or base.hold != 8 \
            or base.correction != "centre" or Path(base.checkpoint) != pbs.B442_CHECKPOINT:
        raise SystemExit("P1-cj runs B442's sampler: single try, blob counter, repair at step 14 held 8, the centre correction")
    return base


def cmd_states(args, rest):
    base = base_args(args, rest)
    folder = Path(args.root) / args.run
    store = {}

    def save_hook(denoise, x, d, t_cur, i, k, records):
        key = tuple(r["seed"] for r in records)
        store.setdefault(key, [None] * ps.STEPS)[i] = x.detach().to(torch.float16).cpu()
        if i == ps.STEPS - 1:
            states = torch.stack(store.pop(key), 1)
            out = folder / "states" / f"count-{k}" / f"{key[0]:06d}-{key[-1]:06d}.pt"
            out.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"seeds": list(key), "count": k, "states": states,
                        "sigmas": [round(float(s), 6) for s in ps.sigmas()[:ps.STEPS]]}, out)
            print(json.dumps({"saved": str(out), "shape": list(states.shape)}), flush=True)
        return x, d

    pcg.GUIDE.clear()
    pcg.GUIDE.update({"steps": set(range(ps.STEPS)), "hook": save_hook})
    original = pbs.best_heun
    pbs.best_heun = pcg.guided_heun
    try:
        pbs.cmd_sample(base)
    finally:
        pbs.best_heun = original
        pcg.GUIDE.clear()
    s = json.loads((folder / "summary.json").read_text())
    s.update({"wrapper": "paper1_methodc_push.py states", "states": "x at the start of every sampler step 0-31, float16, "
                                                                     "states/count-<k>/<first>-<last>.pt"})
    (folder / "summary.json").write_text(json.dumps(s, indent=1) + "\n")


# ---------------------------------------------------------------------------------------------------------------------------------------
# train


def load_states(folders):
    xs, seeds, counts = [], [], []
    for f in folders:
        for p in sorted(Path(f).glob("states/count-*/*.pt")):
            d = torch.load(p, map_location="cpu")
            xs.append(d["states"])
            seeds += d["seeds"]
            counts += [d["count"]] * len(d["seeds"])
    return torch.cat(xs), torch.tensor(seeds), torch.tensor(counts)


def training_scenes():
    pics, counts, names = pdisc.load_folder(POSITIVES)
    train_idx, val_idx = pi.split_scenes(pics, names)
    return pics[train_idx], counts[train_idx], [names[i] for i in train_idx], [names[i] for i in val_idx]


FAKE_SOURCES = ("state", "renoised", "final")


def source_steps(t, source):
    """The saved step each sampler step's fake example is built from: itself (state), the first later step whose sigma is at
    most half of it (renoised), or step 31 (final)."""
    if source == "state":
        return torch.arange(ps.STEPS)
    if source == "final":
        return torch.full((ps.STEPS,), ps.STEPS - 1)
    return torch.tensor([next((j for j in range(i + 1, ps.STEPS) if t[j] <= t[i] / 2), ps.STEPS - 1) if i < ps.STEPS - 1
                         else ps.STEPS - 1 for i in range(ps.STEPS)])


def fake_examples(states, fi, st, t, src, source, gen):
    """Fake examples at sigma t[st] from trajectories fi: the saved state itself, or the state at src[st] topped up with fresh
    noise sqrt(t[st]^2 - t[src]^2) n to sigma t[st]."""
    if source == "state":
        return states[fi, st].float()
    j = src[st]
    extra = (t[st] ** 2 - t[j] ** 2).clamp(min=0).sqrt()
    return states[fi, j].float() + extra.view(-1, 1, 1, 1) * torch.randn((len(fi), 3, 64, 64), generator=gen)


def cmd_train(args):
    folder = ps.run_dir(args)
    t = ps.sigmas().cpu()[:ps.STEPS]
    src = source_steps(t, args.fake_source)
    states, seeds, scounts = load_states(args.states.split(","))
    real, rcounts, rnames, held728 = training_scenes()
    recorded = json.loads((pi.ps.PAPER1_ROOT / "paper1-methodA-joint4-w192-u48k-centre" / "train.json").read_text())["settings"]
    if held728 != recorded["validation_names"]:
        raise SystemExit("the held-out 728 differ from the centre run's")
    fv = seeds % VAL_MOD == 0
    rv = torch.arange(len(real)) % VAL_MOD == 0
    f_tr, f_va = (~fv).nonzero().squeeze(1), fv.nonzero().squeeze(1)
    r_tr, r_va = (~rv).nonzero().squeeze(1), rv.nonzero().squeeze(1)
    gen = torch.Generator().manual_seed(CLS_SEED)
    torch.manual_seed(CLS_SEED)
    net = NoiseClassifier().to(DEV)
    opt = torch.optim.Adam(net.parameters(), lr=CLS_LR, betas=pi.BETAS)
    curve, begin = [], time.time()
    for u in range(1, args.updates + 1):
        fi = f_tr[torch.randint(len(f_tr), (CLS_BATCH,), generator=gen)]
        st = torch.randint(ps.STEPS, (CLS_BATCH,), generator=gen)
        ri = r_tr[torch.randint(len(r_tr), (CLS_BATCH,), generator=gen)]
        noise = torch.randn((CLS_BATCH, 3, 64, 64), generator=gen)
        xf = fake_examples(states, fi, st, t, src, args.fake_source, gen)
        sig = t[st]
        xr = real[ri] + sig.view(-1, 1, 1, 1) * noise
        x = torch.cat([xr, xf]).to(DEV)
        s2 = torch.cat([sig, sig]).to(DEV)
        c2 = torch.cat([rcounts[ri], scounts[fi]]).to(DEV)
        y = torch.cat([torch.ones(CLS_BATCH), torch.zeros(CLS_BATCH)]).to(DEV)
        logit = net(x, s2, c2)
        loss = F.binary_cross_entropy_with_logits(logit, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if u % 100 == 0:
            acc = float(((logit > 0).float() == y).float().mean())
            curve.append({"update": u, "loss": round(float(loss), 5), "batch_accuracy": round(acc, 4)})
            print(json.dumps(curve[-1]), flush=True)
    seconds = time.time() - begin
    net.eval()
    vgen = torch.Generator().manual_seed(CLS_SEED + 1)
    per_step = []
    with torch.no_grad():
        for i in range(ps.STEPS):
            xf = states[f_va, i].float()                    # the sampler's actual held-out states: what the push sees
            n = len(xf)
            ri = r_va[torch.randint(len(r_va), (n,), generator=vgen)]
            xr = real[ri] + t[i] * torch.randn((n, 3, 64, 64), generator=vgen)
            sv = torch.full((n,), float(t[i]), device=DEV)
            lf = net(xf.to(DEV), sv, scounts[f_va].to(DEV))
            lr_ = net(xr.to(DEV), sv, rcounts[ri].to(DEV))
            xc = fake_examples(states, f_va, torch.full((n,), i), t, src, args.fake_source, vgen)   # the training construction
            lc = net(xc.to(DEV), sv, scounts[f_va].to(DEV))
            tpr, tnr, tnc = float((lr_ > 0).float().mean()), float((lf < 0).float().mean()), float((lc < 0).float().mean())
            per_step.append({"step": i, "sigma": round(float(t[i]), 4), "source_step": int(src[i]),
                             "balanced_accuracy": round(0.5 * (tpr + tnr), 4),
                             "real_called_real": round(tpr, 4), "states_called_fake": round(tnr, 4),
                             "mean_p_real_states": round(float(torch.sigmoid(lf).mean()), 4),
                             "balanced_accuracy_training_construction": round(0.5 * (tpr + tnc), 4)})
    torch.save({"state": net.state_dict(), "width": CLS_WIDTH}, folder / "cls.pt")
    out = {"code": "P1-cj classifier", "fake_source": args.fake_source, "source_steps": src.tolist(), "states": args.states, "fake_trajectories": len(seeds), "fake_train": len(f_tr),
           "fake_validation_trajectories": len(f_va), "real_train": len(r_tr), "real_validation": len(r_va),
           "positives": str(POSITIVES), "held_out_728_untouched": True, "updates": args.updates, "batch_per_class": CLS_BATCH,
           "lr": CLS_LR, "seed": CLS_SEED, "width": CLS_WIDTH, "weights": sum(p.numel() for p in net.parameters()),
           "seconds": round(seconds, 1), "curve": curve, "validation_per_step": per_step,
           "validation_mean_balanced_accuracy_steps_4_24": round(float(np.mean([r["balanced_accuracy"] for r in per_step[4:25]])), 4),
           "device": ps.device_name()}
    (folder / "train.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: out[k] for k in ("fake_train", "real_train", "seconds", "validation_mean_balanced_accuracy_steps_4_24")}),
          flush=True)


# ---------------------------------------------------------------------------------------------------------------------------------------
# sample


def pushed_factory(make):
    """Wrap the composed denoiser factory: f(k, n) -> denoise with the push at PUSH['steps']."""
    cls, w, steps, log = PUSH["cls"], PUSH["w"], PUSH["steps"], PUSH["log"]

    def factory(k, n):
        inner = make(k, n)

        def denoise(x, s, step, second=False):
            d = inner(x, s, step, second)
            if step not in steps:
                return d
            sv = s.reshape(1).expand(len(x)).float()
            with torch.enable_grad():
                xg = x.detach().float().requires_grad_(True)
                logit = cls(xg, sv, torch.full((len(x),), k, device=x.device))
                g, = torch.autograd.grad(F.logsigmoid(logit).sum(), xg)
            push = (w * float(s) ** 2) * g
            e = log.setdefault(str(step), {"evaluations": 0, "p_real": 0.0, "push_rms_01": 0.0})
            e["evaluations"] += len(x)
            e["p_real"] += float(torch.sigmoid(logit).sum())
            e["push_rms_01"] += float((push / 2).pow(2).mean((1, 2, 3)).sqrt().sum())   # -1..1 pictures: half on 0..1
            return d + push.to(d.dtype)
        return denoise
    return factory


def parse_range(text):
    first, last = (int(v) for v in text.split("-"))
    if not 0 <= first <= last < ps.STEPS:
        raise SystemExit("--push-steps a-b within 0 to 31")
    return set(range(first, last + 1))


def cmd_sample(args, rest):
    base = base_args(args, rest)
    w = args.push_weight
    if args.push_weight_from:
        w = json.loads(Path(args.push_weight_from).read_text())["chosen_w"]
    if w < 0:
        raise SystemExit("--push-weight 0 or more")
    cls, ck = load_classifier(args.classifier)
    PUSH.clear()
    PUSH.update({"cls": cls, "w": float(w), "steps": parse_range(args.push_steps), "log": {}})
    original = pbs.load_correction

    def load_correction(a, nets):
        make, loaded = original(a, nets)
        return pushed_factory(make), loaded
    pbs.load_correction = load_correction
    begin = time.time()
    try:
        pbs.cmd_sample(base)
    finally:
        pbs.load_correction = original
    folder = Path(args.root) / args.run
    log = PUSH["log"]
    per_step = {s: {"evaluations": e["evaluations"], "mean_p_real": round(e["p_real"] / max(1, e["evaluations"]), 4),
                    "push_rms_01": round(e["push_rms_01"] / max(1, e["evaluations"]), 6)} for s, e in sorted(log.items(), key=lambda kv: int(kv[0]))}
    push = {"w": float(w), "w_from": args.push_weight_from, "steps": sorted(PUSH["steps"]), "c_sigma": "sigma^2",
            "classifier": str(args.classifier), "rule": "D' = D + w sigma^2 grad_x log sigmoid(logit); every evaluation at those "
                                                        "steps, both Heun evaluations and the repair's preview",
            "per_step": per_step, "wall_seconds": round(time.time() - begin, 1)}
    (folder / "push.json").write_text(json.dumps(push, indent=1) + "\n")
    s = json.loads((folder / "summary.json").read_text())
    s.update({"wrapper": "paper1_methodc_push.py sample", "push_w": float(w), "push_steps": sorted(PUSH["steps"]),
              "push_classifier": str(args.classifier), "push_backward_passes_per_evaluation_in_window": 1})
    (folder / "summary.json").write_text(json.dumps(s, indent=1) + "\n")
    print(json.dumps({"w": w, "per_step_4": per_step.get("4"), "per_step_24": per_step.get("24"),
                      "seconds_per_picture": s.get("seconds_per_picture")}), flush=True)


# ---------------------------------------------------------------------------------------------------------------------------------------
# choose


def cmd_choose(args):
    import qi_measure as qm
    import paper1_count_read as pcr
    folder = ps.run_dir(args)
    read = json.loads(Path(args.learned_read).read_text())
    # the QI6-style network, trained once: 384 training-pack scenes (128 per count) against B442's 384 tuning screen pictures
    _, counts, names, _ = training_scenes()
    rng = np.random.default_rng(qm.SEED + 20)
    real_idx = np.concatenate([np.sort(rng.choice(np.nonzero(counts.numpy() == k)[0], 128, replace=False)) for k in (1, 2, 3)])
    real_x = pcr.load_paths([POSITIVES / names[i] for i in real_idx]).permute(0, 3, 1, 2)   # 0 to 1, as qi_measure reads pictures
    split = json.loads(Path(args.split).read_text())
    tune = [(k, s) for k in (1, 2, 3) for s in sorted(split["tuning"][f"count-{k}"]["touching"])[:128]]
    gen_x = pcr.load_paths([B442_SCREEN / f"count-{k}" / f"{s:06d}.png" for k, s in tune]).permute(0, 3, 1, 2)
    x = torch.cat([real_x.float(), gen_x.float()])
    y = torch.cat([torch.zeros(len(real_x)), torch.ones(len(gen_x))])
    net = qm.train_cnn(x.clone(), y, qm.SEED + 21)
    check = [(k, s) for k in (1, 2, 3) for s in sorted(split["check"][f"count-{k}"]["touching"])[:11]]
    grid = []
    for v in args.grid.split(","):
        key = f"{args.grid_root}/w-{v}"
        if key not in read:
            raise SystemExit(f"{key} is not in {args.learned_read}")
        pooled = read[key]["pooled"]
        imgs = pcr.load_paths([Path(key) / f"count-{k}" / f"{s:06d}.png" for k, s in check]).permute(0, 3, 1, 2)
        with torch.no_grad():
            score = torch.sigmoid(net(imgs.to(DEV).float())).cpu().numpy()
        grid.append({"w": float(v), "folder": key, "counts_right": pooled["counts_right"], "contact": pooled["contact"],
                     "cases": pooled["seeds"], "fake_score_mean": round(float(score.mean()), 4),
                     "fake_score_per_case": [round(float(a), 4) for a in score]})
    base = next((g for g in grid if g["w"] == 0), None)
    if base is None:
        raise SystemExit("the grid must hold w 0 (B442)")
    allowed = [g for g in grid if g["counts_right"] >= base["counts_right"] and g["contact"] >= base["contact"]]
    best = sorted(allowed, key=lambda g: (g["fake_score_mean"], g["w"]))[0]
    out = {"rule": "allowed: counts right and pixel contact (learned read, pooled over the 33) each at least w 0's; among the "
                   "allowed, the lowest mean QI6-style fake score, ties to the smaller w; w 0 always allowed",
           "fake_score_network": "qi_measure.train_cnn (group norm SmallCNN, Adam 1e-3, 40 epochs, batch 64, flips), real 384 "
                                 "training-pack scenes (128 per count, rng seed SEED + 20) against B442's 384 tuning screen pictures",
           "cases": "check set, touching, first 11 per asked count (33)", "grid": grid,
           "allowed": [g["w"] for g in allowed], "chosen_w": best["w"]}
    (folder / "choice.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: out[k] for k in ("allowed", "chosen_w")} | {"grid": [{k: g[k] for k in ("w", "counts_right", "contact",
                                                                                            "fake_score_mean")} for g in grid]},
                     indent=1), flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)
    p = sub.add_parser("states", help="B442 saving every step's state; other flags go to paper1_best_sampler.py sample")
    p.add_argument("--run", required=True)
    p.add_argument("--root", default=str(ROOT))
    p = sub.add_parser("train")
    p.add_argument("--run", required=True)
    p.add_argument("--root", default=str(ROOT))
    p.add_argument("--states", required=True, help="comma-separated states run folders")
    p.add_argument("--updates", type=int, default=CLS_UPDATES)
    p.add_argument("--fake-source", choices=FAKE_SOURCES, default="state",
                   help="the fake examples: the saved states (state), a later state topped up with fresh noise (renoised), or the "
                        "step-31 state noised fresh (final); see the docstring")
    p = sub.add_parser("sample", help="B442 with the push; other flags go to paper1_best_sampler.py sample")
    p.add_argument("--run", required=True)
    p.add_argument("--root", default=str(ROOT))
    p.add_argument("--classifier", required=True)
    p.add_argument("--push-weight", type=float, default=0.0)
    p.add_argument("--push-weight-from")
    p.add_argument("--push-steps", default="4-24")
    p = sub.add_parser("choose")
    p.add_argument("--run", required=True)
    p.add_argument("--root", default=str(ROOT))
    p.add_argument("--learned-read", required=True)
    p.add_argument("--grid", required=True)
    p.add_argument("--grid-root", required=True)
    p.add_argument("--split", default=str(ROOT / "paper1-first-lone-red" / "split.json"))
    args, rest = ap.parse_known_args(argv)
    if args.stage == "states":
        cmd_states(args, rest)
    elif args.stage == "sample":
        cmd_sample(args, rest)
    else:
        if rest:
            ap.error(f"unrecognised arguments: {' '.join(rest)}")
        {"train": cmd_train, "choose": cmd_choose}[args.stage](args)


if __name__ == "__main__":
    main()
