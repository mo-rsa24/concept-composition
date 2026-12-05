#!/usr/bin/env python3
"""Paper 1, D4, D6 and D8: sampler options on P1-cz's code path. Designs, bars and predictions:
artifacts/notes/paper-1-investigation/review-experiment-designs.md, sections "D4: which single steps make contact and which make
the colour damage", "D6: when each property of the picture is fixed" and "D8: fresh noise late, and a corrector in place of the
second application", kept by the owner in that file's 2026-12-05 05:33 UTC entry (commit 80ba6539). Nothing here changes a design;
this file writes down how the sampler options are built, before any number exists.

P1-cz is paper1_halved_look_undo.py --late-weight 0.5 wrapping paper1_look_undo.py sample --mode b442-look-undo-both (commit
6db97342): P1-ct's loop (paper1_look_undo.cn_heun: B442's repair at step 14, the step-18 removal with the look-ahead undo, hold 8)
with the denoiser paper1_late_band.late_masked_denoiser in mode halved (the second application's contribution c2 multiplied by 0.5 on
steps 16 to 31, everywhere the sampler evaluates the denoiser). This file runs that same path with two swaps, and changes nothing in
any other file:
  - paper1_best_sampler.load_correction returns scheduled_denoiser below: late_masked_denoiser's lines with the multiplier taken from
    a per-step table W (steps 0 to 31). W defaults to P1-cz's (1 on steps 0 to 15, 0.5 on 16 to 31); a step whose W is 1 is not
    multiplied at all, as late_masked_denoiser does not multiply steps 0 to 15, so P1-cz's arithmetic is unchanged.
  - paper1_look_undo.cn_heun is replaced by options_heun below: cn_heun line for line, with the four options added. Each option at
    its off value (no --second-weights, --churn 0 without --churn-exercise, --restarts 0, --corrector-steps 0, no snapshot, no fork)
    skips its branch, so the loop runs cn_heun's operations in cn_heun's order.

Options (given before `sample`; everything from `sample` on goes to paper1_look_undo.py unchanged; only --mode b442-look-undo-both):

  --second-weights SPEC   D4 and D8 arms 5 and 6. Comma-separated 'a-b:w' or 'a:w' entries over steps 0 to 31, applied in order
                          onto P1-cz's table (later entries override). '0-31:0' is one application everywhere (D4's base A);
                          '0-31:1' is P1-ct's two applications everywhere (D4's base B); '0-31:0,5:1' adds the second application at
                          step 5 only; '0-31:1,5:0' removes it at step 5 only; '0-31:0,16-21:1' is D4's third family at k = 21.
                          The multiplier acts at every evaluation labelled with that step: both Heun evaluations of the main path,
                          the repairs' look-ahead previews at their own steps, the step-18 removal re-evaluations, and corrector steps.

  --churn G               D8 arms 1 and 2 (G = 0.1, 0.3). EDM's stochastic step (Karras et al. 2022, Algorithm 2) on steps 16 to 31:
                          before step i's first evaluation, sigma_hat = (1 + G) sigma_i and x <- x + sqrt(sigma_hat^2 - sigma_i^2) e;
                          the whole step then runs from sigma_hat (its first evaluation, the step-18 repair's preview, removal
                          re-evaluations and the Heun step to sigma_(i+1) all use sigma_hat in place of sigma_i). e is unit Gaussian
                          from one CPU generator per seed, seeded CHURN_SEED_OFFSET + seed, one (3, 64, 64) draw per step in step order.
  --churn-exercise        with --churn 0: the identity run for "noise 0". The churn branch runs (sigma_hat = sigma_i * 1, the noise
                          drawn and multiplied by 0, the step's noise-level table copied), so the check covers the branch's code.

  --restarts N            D8 arms 3 and 4 (N = 1, 3). Restart sampling (Xu et al. 2023): when the loop reaches the start of step 25
                          (x at sigma_25 = 0.0774), x <- x + sqrt(sigma_21^2 - sigma_25^2) e lifts it to sigma_21 = 0.4154, and
                          steps 21 to 24 are run again with their own noise levels, labels, and the repair's holds as they stand
                          (the step-14 hold runs to step 21, the step-18 hold to step 25); then step 25 is reached again. This is
                          done N times, then the loop continues from step 25. No repair step lies in 21 to 24, so neither repair runs
                          twice. e from one CPU generator per seed, seeded RESTART_SEED_OFFSET + seed, one draw per restart.

  --corrector-steps K --corrector-size S
                          D8 arms 5 and 6 (K = 2, S = 0.05 and 0.01). paper1_interaction.langevin_step's arithmetic (the squares
                          toy's rung 6): K steps of x <- x + eta score + sqrt(2 eta) z, score = (D(x, sigma) - x) / sigma^2,
                          eta = S sigma^2, at the noise level sigma_i of each step i = 0 to 15, before step i's first evaluation
                          (the design's "per noise level on steps 0 to 15"). D is the denoiser the sampler uses at that step,
                          labelled with step i and held as step i holds it (from step 15 the step-14 hold applies), so the corrector
                          works on the composed guess with the correction and the repair's edit in it. z is paper1_interaction.
                          corrector's: one CPU generator per seed, seeded CORRECTOR_SEED_OFFSET + seed (200,000 + seed), drawing
                          (K, 3, 64, 64) per level. K evaluations per level, 16 K per picture.

  --snapshot-steps LIST   D6's reference run: at the start of each listed step (before its first evaluation) the loop state is
                          saved: x, and the repair's hold (hold_t, hold_m, hold_from, hold_to). Written to <run>/snapshots/count-<k>.pt
                          per batch, keyed by the batch's seeds.
  --fork-from RUN --fork-step K --fork-draw D [--fork-noise 0]
                          D6's continuations: the batch's state at the start of step K is loaded from RUN's snapshots (the same
                          seeds in the same batch). With noise (the default), x <- x_K + sqrt(sigma_(K-2)^2 - sigma_K^2) e returns
                          it to step K - 2's noise level and the sampler runs from step K - 2 to the end, repairs included where
                          they fall (step 14 when K - 2 <= 14, step 18 when K - 2 <= 18). The hold is restored as saved at step K,
                          which equals the hold at the start of K - 2 for every fork step D6 uses (5, 10, 14, 18, 21, 25: holds
                          change only during steps 14 and 18). --fork-step 0 is the floor: x = sigma_0 e, the whole sampler.
                          --fork-noise 0 is D6's identity: the sampler runs from step K with the saved state unchanged, and must
                          reproduce the reference picture byte for byte. e from one CPU generator per (seed, fork step, draw),
                          seeded FORK_SEED_BASE + 1000 seed + 10 K + D.

  joint ...               D6's second row: the default joint model as EXP-F-04 and EXP-F-05 use it (EXP-F-05's DEFAULT,
                          ema0.100-0001003-gnone-r14: paper1-joint-rival network snapshot 1,003 kimg, EMA 0.100, no guidance, the
                          layout repair at step 14 held 8 steps, paper1_layout_repair.repaired_heun), through joint_heun below
                          (repaired_heun line for line, with the snapshot and fork options above; the hold restored is
                          (held_target, held_mask, idx)).

Every run writes <run>/sampler-options.json (the options, the multiplier table, the generators' offsets) beside the usual outputs.
Outputs go to /datasets/mmolefe/poe_repair_min/paper1/<--run>/; a run folder that already holds pictures is refused.

Usage (co3 python):
  python paper1_sampler_options.py --second-weights 0-31:0 sample --run paper1-d4-single-steps/base-a --mode b442-look-undo-both \
      --split <split.json> --set tuning --side touching --counts 1,2,3 --limit 32
  python paper1_sampler_options.py --churn 0.1 sample --run paper1-d8-samplers/arm1 --mode b442-look-undo-both <384 flags>
  python paper1_sampler_options.py joint --run paper1-d6-forks/joint-ref --snapshot-steps 5,10,14,18,21,25 --limit 32
"""
import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paper1_sample as ps  # noqa: E402
import paper1_interaction as pi  # noqa: E402
import paper1_layout_repair as lr  # noqa: E402
import paper1_best_sampler as pbs  # noqa: E402
import paper1_look_undo as plu  # noqa: E402

ROOT = ps.PAPER1_ROOT
CHURN_STEPS = range(16, 32)
RESTART_AT, RESTART_TO = 25, 21
CORRECTOR_STEPS = range(0, 16)
CHURN_SEED_OFFSET = 300000
RESTART_SEED_OFFSET = 400000
CORRECTOR_SEED_OFFSET = pi.CORRECTOR_SEED_OFFSET     # 200,000, as paper1_interaction.corrector
FORK_SEED_BASE = 10 ** 9
JOINT_NET = ROOT / "paper1-joint-rival" / "edm2" / "network-snapshot-0001003-0.100.pkl"
JOINT_REPAIR_STEP, JOINT_HOLD = 14, 8

OPT = {}


def p1cz_weights():
    return [1.0] * 16 + [0.5] * 16


def parse_weights(spec):
    w = p1cz_weights()
    if not spec:
        return w
    for part in spec.split(","):
        rng, _, val = part.partition(":")
        a, _, b = rng.partition("-")
        lo, hi = int(a), int(b or a)
        if not (0 <= lo <= hi < ps.STEPS):
            raise SystemExit(f"--second-weights: steps out of 0 to 31 in {part}")
        for i in range(lo, hi + 1):
            w[i] = float(val)
    return w


def scheduled_denoiser(nets, model, k, n, weights):
    """paper1_late_band.late_masked_denoiser's lines (applications 2, scale 1, one count) with c2 multiplied by weights[step] where
    that is not 1. With P1-cz's table this is the halved mode's arithmetic exactly."""
    if getattr(model, "two_count", False) or getattr(model, "inputs", "experts") != "experts":
        raise SystemExit("the sampler options run the one-count centre-head correction with expert inputs only")
    labels = ps.one_hot(k, n)
    count = torch.full((n,), k, device=pi.DEV)
    scale = 1.0

    def denoise(x, s, step, second=False):
        sv = s.expand(len(x))
        d_r, d_b, d_e = pi.expert_guesses(nets, x, sv, labels, None)
        d = pi.combined(d_r, d_b, d_e, model(x, sv, count, d_r, d_b, d_e), scale)
        plain = pi.combined(d_r, d_b, d_e)
        half = (d - plain) / 2
        c2 = scale * model(x, sv, count, d_r + half, d_b + half, d_e)
        m = weights[int(step)]
        if m != 1.0:
            c2 = c2 * m
        return d + c2
    return denoise


def unit_draws(offset, seeds, shape):
    gens = [torch.Generator().manual_seed(offset + int(s)) for s in seeds]
    return lambda: torch.stack([torch.randn(*shape, generator=g) for g in gens])


def fork_noise(seeds, step, draw):
    return torch.stack([torch.randn(3, 64, 64, generator=torch.Generator().manual_seed(FORK_SEED_BASE + 1000 * int(s) + 10 * step
                                                                                        + draw)) for s in seeds])


def load_fork(k, seeds):
    path = ROOT / OPT["fork_from"] / "snapshots" / f"count-{k}.pt"
    snaps = torch.load(path, map_location="cpu")
    key = ",".join(str(int(s)) for s in seeds)
    if key not in snaps:
        raise SystemExit(f"{path}: no snapshot for the batch {key}")
    return snaps[key][OPT["fork_step"]]


def keep_snapshot(k, seeds, i, state):
    key = ",".join(str(int(s)) for s in seeds)
    OPT["snapshots"].setdefault(k, {}).setdefault(key, {})[i] = {
        name: (v.detach().to("cpu", copy=True) if torch.is_tensor(v) else (list(v) if isinstance(v, list) else v))
        for name, v in state.items()}


@torch.no_grad()
def options_heun(denoise, x, t, k, seeds, encoder, empty01, empty_model, prior, args, folder, counter=None, read_at=None, tag=""):
    """paper1_look_undo.cn_heun line for line, with the options in the docstring."""
    if args.counter != "blob" or args.dry_run or read_at is not None:
        raise SystemExit("P1-cn: single try, blob base counter, no dry run")
    CN = plu.CN
    CN["denoise"] = denoise
    n = len(x)
    steps = pbs.parse_steps(args.repair_steps)
    many = len(steps) > 1
    records = [{"seed": int(s), "count": k, "repaired": False, "evaluations": lr.EVALS_BASE, "repairs": []} for s in seeds]
    hold_t = hold_m = None
    hold_from, hold_to = [-1] * n, [-1] * n
    start = 0
    if OPT.get("fork_from") is not None or OPT.get("fork_step") == 0:
        K = OPT["fork_step"]
        if K == 0:
            x = fork_noise(seeds, 0, OPT["fork_draw"]).to(x.device) * t[0]
        else:
            st = load_fork(k, seeds)
            x = st["x"].to(x.device)
            if st["hold_t"] is not None:
                hold_t, hold_m = st["hold_t"].to(x.device), st["hold_m"].to(x.device)
            hold_from, hold_to = list(st["hold_from"]), list(st["hold_to"])
            if OPT["fork_noise"]:
                start = K - 2
                x = x + (t[start] ** 2 - t[K] ** 2).sqrt() * fork_noise(seeds, K, OPT["fork_draw"]).to(x.device)
            else:
                start = K
        for r in records:
            r["evaluations"] = 2 * (ps.STEPS - start) - 1
            r["fork"] = {"step": K, "start": start, "draw": OPT["fork_draw"], "noise": bool(OPT["fork_noise"])}
    churn = OPT.get("churn", 0.0)
    churn_on = churn > 0 or OPT.get("churn_exercise", False)
    churn_draw = unit_draws(CHURN_SEED_OFFSET, seeds, (3, 64, 64)) if churn_on else None
    restarts = OPT.get("restarts", 0)
    restart_draw = unit_draws(RESTART_SEED_OFFSET, seeds, (3, 64, 64)) if restarts > 0 else None
    kc = OPT.get("corrector_steps", 0)
    corr_draw = unit_draws(CORRECTOR_SEED_OFFSET, seeds, (kc, 3, 64, 64)) if kc > 0 else None
    snap_steps = OPT.get("snapshot_steps", ())
    restarts_done = 0

    def held(d, i):
        active = [j for j in range(n) if hold_from[j] <= i < hold_to[j]]
        if not active:
            return d
        d = d.clone()
        d[active] = d[active] + hold_m[active] * (hold_t[active] - d[active])
        return d

    i = start
    while i < ps.STEPS:
        if i in snap_steps:
            keep_snapshot(k, seeds, i, {"x": x, "hold_t": hold_t, "hold_m": hold_m, "hold_from": hold_from, "hold_to": hold_to})
        if restarts_done < restarts and i == RESTART_AT:
            x = x + (t[RESTART_TO] ** 2 - t[RESTART_AT] ** 2).sqrt() * restart_draw().to(x.device)
            restarts_done += 1
            for r in records:
                r["evaluations"] += 2 * (RESTART_AT - RESTART_TO)
            i = RESTART_TO
            continue
        if kc > 0 and i in CORRECTOR_STEPS:
            z = corr_draw().to(x.device)
            s_c = t[i]
            eta = OPT["corrector_size"] * s_c ** 2
            for c in range(kc):
                score = (held(denoise(x, s_c, i, True), i) - x) / s_c ** 2
                x = x + eta * score + (2 * eta).sqrt() * z[:, c]
            for r in records:
                r["evaluations"] += kc
        tt = t
        t_cur, t_next = t[i], t[i + 1]
        if churn_on and i in CHURN_STEPS:
            s_hat = t_cur * (1 + churn)
            x = x + (s_hat ** 2 - t_cur ** 2).sqrt() * churn_draw().to(x.device)
            tt = t.clone()
            tt[i] = s_hat
            t_cur = tt[i]
        d = denoise(x, t_cur, i, False)
        if i in steps:
            d0 = held(d, i)
            if CN["mode"] != "off" and i == CN["remove_step"]:
                preview, edits, mask_list, chosen, recs = plu.look_undo(x, d, d0, tt, i, k, seeds, encoder, empty01, empty_model,
                                                                        prior, args, folder, records,
                                                                        (hold_t, hold_m, hold_from, hold_to), CN["log"])
                masks = [mask_list[j] for j in chosen]
                for j in range(n):
                    rec = {"step": i, **recs[j]}
                    records[j]["repairs"].append(rec)
                    if len(records[j]["repairs"]) == 1:
                        records[j].update({kk: v for kk, v in rec.items() if kk not in ("step", "repaired")})
            else:
                preview, extra = lr.look_ahead(denoise, x, d0, tt, i, args.preview_steps)
                p01 = lr.to01(encoder, preview)
                edits, masks, chosen = d0.clone(), [], []
                for j in range(n):
                    out, edited, rec = lr.plan_repair(p01[j], preview[j].cpu(), d0[j].cpu(), k, empty01, empty_model, prior,
                                                      not args.keep_extra)
                    records[j]["evaluations"] += extra
                    rec = {"step": i, **rec}
                    records[j]["repairs"].append(rec)
                    if len(records[j]["repairs"]) == 1:
                        records[j].update({kk: v for kk, v in rec.items() if kk not in ("step", "repaired")})
                    if rec["repaired"]:
                        edits[j] = out.to(d.device)
                        masks.append(torch.from_numpy(edited).to(d.device))
                        chosen.append(j)
            if chosen:
                idx = chosen
                x = x.clone()
                x[idx] = x[idx] + args.strength * (edits[idx] - d[idx])
                d_again = denoise(x, t_cur, i, False)
                if hold_t is None:
                    hold_t, hold_m = torch.zeros_like(d), torch.zeros((n, 1, 64, 64), device=d.device)
                for j, m in zip(idx, masks):
                    records[j]["repaired"] = True
                    records[j]["evaluations"] += 1
                    records[j]["edited_pixels"] = records[j].get("edited_pixels", 0) + int(m.sum())
                    stem = folder / "repairs" / f"count-{k}" / f"{tag}{seeds[j]:06d}"
                    if many:
                        stem = Path(f"{stem}-s{i:02d}")
                    for part, img in (("before", d0[j]), ("preview", preview[j]), ("edited", edits[j]), ("after", d_again[j])):
                        lr.save_one(encoder, img, Path(f"{stem}-{part}.png"))
                    still = hold_from[j] <= i < hold_to[j]
                    new_m = m[None].float()
                    hold_m[j] = torch.maximum(hold_m[j], new_m) if still else new_m
                    hold_t[j] = edits[j]
                    hold_from[j], hold_to[j] = i, i + args.hold
                d = d.clone()
                d[idx] = d_again[idx]
        d = held(d, i)
        d_cur = (x - d) / t_cur
        x_next = x + (t_next - t_cur) * d_cur
        if i < ps.STEPS - 1:
            d_eval = held(denoise(x_next, t_next, i, True), i)
            x_next = x + (t_next - t_cur) * 0.5 * (d_cur + (x_next - d_eval) / t_next)
        x = x_next
        i += 1
    return x, records, None


# ---------------------------------------------------------------------------------------------------------------------------------------
# D6's second row: the default joint model


@torch.no_grad()
def joint_heun(denoise, x, t, k, seeds, encoder, empty01, empty_model, prior, args, folder):
    """paper1_layout_repair.repaired_heun line for line, with the snapshot and fork options (hold = held_target, held_mask, idx)."""
    n = len(x)
    records = [{"seed": int(s), "count": k, "repaired": False, "evaluations": lr.EVALS_BASE} for s in seeds]
    held_target, held_mask, idx = None, None, []
    start = 0
    if OPT.get("fork_from") is not None or OPT.get("fork_step") == 0:
        K = OPT["fork_step"]
        if K == 0:
            x = fork_noise(seeds, 0, OPT["fork_draw"]).to(x.device) * t[0]
        else:
            st = load_fork(k, seeds)
            x = st["x"].to(x.device)
            if st["held_target"] is not None:
                held_target, held_mask = st["held_target"].to(x.device), st["held_mask"].to(x.device)
            idx = list(st["idx"])
            if OPT["fork_noise"]:
                start = K - 2
                x = x + (t[start] ** 2 - t[K] ** 2).sqrt() * fork_noise(seeds, K, OPT["fork_draw"]).to(x.device)
            else:
                start = K
        for r in records:
            r["evaluations"] = 2 * (ps.STEPS - start) - 1
            r["fork"] = {"step": K, "start": start, "draw": OPT["fork_draw"], "noise": bool(OPT["fork_noise"])}
    snap_steps = OPT.get("snapshot_steps", ())

    def held(d, i):
        if held_target is None or not idx or not (args.repair_step <= i < args.repair_step + args.hold):
            return d
        d = d.clone()
        d[idx] = d[idx] + held_mask * (held_target - d[idx])
        return d

    for i in range(start, ps.STEPS):
        if i in snap_steps:
            keep_snapshot(k, seeds, i, {"x": x, "held_target": held_target, "held_mask": held_mask, "idx": list(idx)})
        t_cur, t_next = t[i], t[i + 1]
        d = denoise(x, t_cur, i, False)
        if i == args.repair_step:
            preview, extra = lr.look_ahead(denoise, x, d, t, i, args.preview_steps)
            p01 = lr.to01(encoder, preview)
            edits, masks, chosen = d.clone(), [], []
            for j in range(n):
                out, edited, rec = lr.plan_repair(p01[j], preview[j].cpu(), d[j].cpu(), k, empty01, empty_model, prior,
                                                  not args.keep_extra)
                records[j].update(rec)
                records[j]["evaluations"] = records[j]["evaluations"] + extra
                if rec["repaired"]:
                    edits[j] = out.to(d.device)
                    masks.append(torch.from_numpy(edited).to(d.device))
                    chosen.append(j)
            if chosen:
                idx = chosen
                x = x.clone()
                x[idx] = x[idx] + args.strength * (edits[idx] - d[idx])
                d_again = denoise(x, t_cur, i, False)
                for j, m in zip(idx, masks):
                    records[j]["evaluations"] += 1
                    records[j]["edited_pixels"] = int(m.sum())
                    stem = folder / "repairs" / f"count-{k}" / f"{seeds[j]:06d}"
                    lr.save_one(encoder, d[j], Path(f"{stem}-before.png"))
                    lr.save_one(encoder, preview[j], Path(f"{stem}-preview.png"))
                    lr.save_one(encoder, edits[j], Path(f"{stem}-edited.png"))
                    lr.save_one(encoder, d_again[j], Path(f"{stem}-after.png"))
                d = d.clone()
                d[idx] = d_again[idx]
                held_target = edits[idx]
                held_mask = torch.stack(masks)[:, None].float()
        d = held(d, i)
        d_cur = (x - d) / t_cur
        x_next = x + (t_next - t_cur) * d_cur
        if i < ps.STEPS - 1:
            d_eval = held(denoise(x_next, t_next, i, True), i)
            x_next = x + (t_next - t_cur) * 0.5 * (d_cur + (x_next - d_eval) / t_next)
        x = x_next
    return x, records


def cmd_joint(a):
    import paper1_count_read as pcr
    folder = ROOT / a.run
    if (folder / "count-1").exists():
        raise SystemExit(f"{folder} holds pictures; refusing to overwrite")
    folder.mkdir(parents=True, exist_ok=True)
    ps.use_edm2(ps.EDM2_DIR)
    empty01 = ps.load_mean_empty(pcr.MEAN_EMPTY)
    empty_model = ((empty01 * 255.0 - 128.0) / 127.5).permute(2, 0, 1).contiguous()
    prior, _ = lr.centre_prior(lr.SPLIT, empty01)
    net, encoder = ps.load_net(JOINT_NET)
    import paper1_joint_model as pj
    t = ps.sigmas()
    rargs = SimpleNamespace(repair_step=JOINT_REPAIR_STEP, hold=JOINT_HOLD, strength=1.0, dry_run=False,
                            preview_steps=lr.PREVIEW_STEPS, keep_extra=False)
    rows = []
    (folder / "repairs.jsonl").unlink(missing_ok=True)
    for k in ps.COUNTS:
        seeds = sorted(json.loads(Path(a.split).read_text())["tuning"][f"count-{k}"]["touching"])[:a.limit]
        for b in ps.batches(seeds, a.batch):
            labels = pj.labels6(torch.full((len(b),), k, device=ps.DEV), torch.full((len(b),), k, device=ps.DEV))

            def denoise(z, s, step, second, labels=labels):
                return net(z, s.expand(len(z)), labels).float()
            x, _ = ps.starting_noise(b)
            x, recs = joint_heun(denoise, x, t, k, b, encoder, empty01, empty_model, prior, rargs, folder)
            ps.save(ps.to_uint8(encoder, x), folder / f"count-{k}", b)
            with open(folder / "repairs.jsonl", "a") as f:
                for rec in recs:
                    f.write(json.dumps(rec) + "\n")
            rows += recs
    return folder, {"model": "default joint model (EXP-F-05 DEFAULT ema0.100-0001003-gnone-r14)", "network": str(JOINT_NET),
                    "repair_step": JOINT_REPAIR_STEP, "hold": JOINT_HOLD, "cases": len(rows), "batch": a.batch,
                    "repaired": sum(r["repaired"] for r in rows), "device": ps.device_name()}


def save_snapshots(folder):
    if not OPT.get("snapshots"):
        return
    (folder / "snapshots").mkdir(parents=True, exist_ok=True)
    for k, d in OPT["snapshots"].items():
        torch.save(d, folder / "snapshots" / f"count-{k}.pt")


def options_record(a, weights):
    return {"design": "review-experiment-designs.md, D4, D6 and D8 (kept 2026-12-05 05:33 UTC, commit 80ba6539)",
            "second_weights_spec": a.second_weights, "second_weights": weights,
            "churn": a.churn, "churn_exercise": a.churn_exercise, "churn_steps": f"{CHURN_STEPS.start}-{CHURN_STEPS.stop - 1}",
            "churn_seed_offset": CHURN_SEED_OFFSET, "restarts": a.restarts,
            "restart": f"at the start of step {RESTART_AT} to sigma of step {RESTART_TO}, steps {RESTART_TO}-{RESTART_AT - 1} again",
            "restart_seed_offset": RESTART_SEED_OFFSET, "corrector_steps": a.corrector_steps, "corrector_size": a.corrector_size,
            "corrector_levels": f"sigma_i of steps {CORRECTOR_STEPS.start}-{CORRECTOR_STEPS.stop - 1}, before the step",
            "corrector_seed_offset": CORRECTOR_SEED_OFFSET, "snapshot_steps": a.snapshot_steps, "fork_from": a.fork_from,
            "fork_step": a.fork_step, "fork_draw": a.fork_draw, "fork_noise": a.fork_noise,
            "fork_seed": f"{FORK_SEED_BASE} + 1000 seed + 10 fork_step + draw"}


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--second-weights", default="")
    ap.add_argument("--churn", type=float, default=0.0)
    ap.add_argument("--churn-exercise", action="store_true")
    ap.add_argument("--restarts", type=int, default=0)
    ap.add_argument("--corrector-steps", type=int, default=0)
    ap.add_argument("--corrector-size", type=float, default=pi.CORRECTOR_SIZE)
    ap.add_argument("--snapshot-steps", default="")
    ap.add_argument("--fork-from")
    ap.add_argument("--fork-step", type=int)
    ap.add_argument("--fork-draw", type=int, default=0)
    ap.add_argument("--fork-noise", type=int, choices=[0, 1], default=1)
    if "sample" in argv:
        cut = argv.index("sample")
        mine, rest, joint = argv[:cut], argv[cut:], None
    elif "joint" in argv:
        cut = argv.index("joint")
        mine, rest = argv[:cut] + argv[cut + 1:], []
        ap.add_argument("--run", required=True)
        ap.add_argument("--split", default=str(lr.SPLIT))
        ap.add_argument("--limit", type=int, default=32)
        ap.add_argument("--batch", type=int, default=ps.BATCH)
        joint = True
    else:
        raise SystemExit("usage: paper1_sampler_options.py [options] sample <paper1_look_undo.py sample flags> | [options] joint ...")
    a = ap.parse_args(mine)
    if a.churn < 0 or a.restarts < 0 or a.corrector_steps < 0 or a.corrector_size <= 0:
        raise SystemExit("--churn, --restarts, --corrector-steps 0 or more; --corrector-size above 0")
    if a.churn_exercise and a.churn != 0:
        raise SystemExit("--churn-exercise is the identity run at --churn 0")
    if a.fork_step is not None and a.fork_step != 0 and not a.fork_from:
        raise SystemExit("--fork-step above 0 needs --fork-from")
    if a.fork_from and (a.fork_step is None or a.fork_step < 2):
        raise SystemExit("--fork-from needs --fork-step of 2 or more")
    snap = tuple(int(s) for s in a.snapshot_steps.split(",") if s)
    weights = parse_weights(a.second_weights)
    OPT.clear()
    OPT.update({"churn": a.churn, "churn_exercise": a.churn_exercise, "restarts": a.restarts, "corrector_steps": a.corrector_steps,
                "corrector_size": a.corrector_size, "snapshot_steps": snap, "fork_from": a.fork_from, "fork_step": a.fork_step,
                "fork_draw": a.fork_draw, "fork_noise": a.fork_noise, "snapshots": {}})
    record = options_record(a, weights)
    if joint:
        if a.second_weights or a.churn or a.churn_exercise or a.restarts or a.corrector_steps:
            raise SystemExit("joint takes the snapshot and fork options only")
        folder, info = cmd_joint(a)
        save_snapshots(folder)
        (folder / "sampler-options.json").write_text(json.dumps({**record, **info}, indent=1) + "\n")
        print(json.dumps(info), flush=True)
        return
    if "--mode" not in rest or rest[rest.index("--mode") + 1] != "b442-look-undo-both":
        raise SystemExit("the sampler options run P1-ct's mode only: --mode b442-look-undo-both")
    run = rest[rest.index("--run") + 1]
    root = Path(rest[rest.index("--root") + 1]) if "--root" in rest else ROOT
    folder = root / run
    if (folder / "count-1").exists():
        raise SystemExit(f"{folder} holds pictures; refusing to overwrite")

    def load_correction(args, nets):
        if args.correction != "centre":
            raise SystemExit("the sampler options run the centre-head correction only (--correction centre)")
        if lr.APPLICATIONS != 2:
            raise SystemExit(f"written for B442's two applications; paper1_layout_repair.APPLICATIONS is {lr.APPLICATIONS}")
        model, rec = pi.load_interaction(args.checkpoint)
        return (lambda k, n: scheduled_denoiser(nets, model, k, n, weights)), \
            {"correction": "centre", "checkpoint": str(args.checkpoint), "checkpoint_update": rec.get("update"),
             "second_weights": weights, "wrapper_outer": "paper1_sampler_options.py (D4, D6, D8)"}

    pbs.load_correction = load_correction
    plu.cn_heun = options_heun
    plu.main(rest)
    save_snapshots(folder)
    (folder / "sampler-options.json").write_text(json.dumps(record, indent=1) + "\n")


if __name__ == "__main__":
    main()
