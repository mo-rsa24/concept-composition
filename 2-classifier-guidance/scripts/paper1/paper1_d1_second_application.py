#!/usr/bin/env python3
"""Paper 1, D1: what the second application of the correction adds, at the same noisy picture. Design, bars and decision rule:
artifacts/notes/paper-1-investigation/review-experiment-designs.md, section "D1: what the second application adds, at the same noisy
picture", kept by the owner in that file's 2026-12-05 05:19 UTC entry (commit 95dee0cd). Nothing here changes the design; this file
writes down the choices the design leaves open, before any number exists.

The two applications, as paper1_interaction.interaction_denoiser and paper1_late_band.late_masked_denoiser run them at one noisy
picture x and noise level sigma, count k, with the experts called once:
  S   = D_red + D_blue - D_empty                                    the plain sum
  d1  = delta(x, sigma, k, D_red, D_blue, D_empty)                  the first application; D1 = S + d1
  g2  = delta(x, sigma, k, D_red + f d1, D_blue + f d1, D_empty)    the second application at shift fraction f; D2 = D1 + g2
The sampler uses f = 0.5 (half = (D1 - S) / 2). This file also computes f = 0, 0.25 and 1. At f = 0 the second call has the first
call's inputs, so g2 must equal d1 exactly: the identity check (cudnn deterministic, same batch, same shapes).

Parts (each a subcommand, each writing into /datasets/mmolefe/poe_repair_min/paper1/<--run>/, refusing to overwrite):

  states    P1-cz re-run on its 384 tuning touching cases (paper1_halved_look_undo.py --late-weight 0.5, mode b442-look-undo-both,
            the same flags and batch of 128 as launch_p1cz.sh), with a recorder on the denoiser. It keeps, for the first 32 seeds of
            each count (the tuning seeds in seed order, so 96 trajectories), the noisy picture x the main path evaluates at each
            sampler step 0 to 31, at sigma_i. The main path's x at step i is identified, not assumed: among the full-batch first
            evaluations at step i since step i - 1's corrector call, the one whose output d reproduces the Heun corrector's input
            x_e = x + (t_(i+1) - t_i) (x - d_held) / t_i on the most elements (d_held equals d outside the repair's held pixels).
            At step 31, which has no corrector call, the last full-batch evaluation at step 31. The match share is saved per step.
            The re-run's pictures must equal P1-cz's rows (paper1-p1cz-screen/rows) byte for byte (paper1_look_undo.py same-bytes,
            run after this in the same job), or the states are not P1-cz's.

  measure   --part real: 96 held-out real joint scenes from paper1-g04-subsets/validation-300.txt, the first 32 per count in
            the file's order (count-1 holds exactly 32). Each scene x0 (pack picture / 127.5 - 1) is noised once at each of the 32
            sampler noise levels with one unit Gaussian e per scene shared across the levels (torch CPU generator seeded
            20261205 + the scene's file number): x = x0 + sigma_i e. 3,072 states with the true scene known.
            --part trajectories: the 96 recorded P1-cz states per step from `states`. No true scene.

  decide    the per-level table, the decision rule, and the figure, from the two parts' files.

Reads, per noise level (32 levels, sigma_0 = 80 to sigma_31 = 0.002), over the level's 96 states, f = 0.5 unless named:
  ratio       |g2| / |d1| per state (norms over the 3 x 64 x 64 values); the level's mean and median.
  cosine      cos(g2, d1) per state; the level's value is the mean over its 96 states (median and 10th/90th percentiles beside).
  unexplained the share of g2 that the best single multiple of d1 leaves unexplained: one multiple a per level, fitted over the
              level's 96 states by least squares (a = sum <g2, d1> / sum |d1|^2), share = sum |g2 - a d1|^2 / sum |g2|^2. A per-state
              multiple would make this 1 - cos^2 and repeat the cosine; one multiple per level also tests that the size is shared.
              The per-state 1 - cos^2 mean is reported beside it.
  size        |d1 + g2| / |d1| per state, mean per level: how much larger the two-application correction is than one application.
              This is the number D2's fifth arm reads if D1 says "more of the same".
  error       (real only) mean squared error to the true scene x0, per value on the -1 to 1 scale, of S, D1, D2, S + 1.5 d1 and
              S + 2 d1 (and D2 at f = 0.25 and 1), mean over the 96 states; D2 minus D1 with a 2,000-sample bootstrap 95 percent
              interval over scenes, and the number of states where D2's error exceeds D1's.
  colour      the change g2 makes in median saturation and brightness inside object bodies: D1 and D2 decoded to 0 to 1
              ((d 127.5 + 128) / 255, clamped), HSV saturation (max - min) / max and value max over the three channels; body
              pixels of one colour are its object pixels at least 3 pixels (Chebyshev) from every pixel of the other colour (the
              other colour's mask grown by 2 pixels, 5 by 5, is removed). Real: the renderer's per-object masks (an object pixel is
              one at least half covered, paper1_centre_maps.objects). Trajectories: no renderer masks exist, so the colour masks
              (paper1_sample.colour_masks against the mean empty scene) of P1-cz's finished picture for that seed. Per state and
              colour: median over body pixels of D2 minus median over body pixels of D1; per level: mean over states that have
              body pixels, red and blue separately and pooled.

Decision rule (the design's, unchanged), applied to the per-level cosine and unexplained share above at f = 0.5:
  "more of the same"           cosine >= 0.9 and unexplained <= 0.3 on at least 24 of the 32 levels;
  "a different signal late"    cosine <= 0.6 on at least 8 of the 16 late levels (sampler steps 16 to 31);
  "mixed"                      anything else, reported per level.
The rules are checked in that order; the first that holds is the outcome, and the other's truth value is printed beside it. The rule
is applied to the real noised scenes and to the P1-cz trajectories separately. The real scenes are the design's main measurement (the
identity and the true-scene errors live there), so the real-scene outcome is the one that sets D2's fifth arm; the trajectory outcome
is reported beside it, and a disagreement between the two is reported, not resolved here.

Usage (co3 python; through paper1_gpu.sbatch on the batch partition):
  python paper1_d1_second_application.py states --run paper1-d1-second-application/p1cz-states-2
  python paper1_d1_second_application.py measure --part real --run paper1-d1-second-application/real
  python paper1_d1_second_application.py measure --part trajectories --run paper1-d1-second-application/trajectories \
      --states paper1-d1-second-application/p1cz-states-2
  python paper1_d1_second_application.py decide --run paper1-d1-second-application/decide
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paper1_sample as ps  # noqa: E402

ROOT = Path("/datasets/mmolefe/poe_repair_min/paper1")
CHECKPOINT = ROOT / "paper1-methodA-joint4-w192-u48k-centre" / "interaction.pt"
SPLIT = ROOT / "paper1-first-lone-red" / "split.json"
VALIDATION = ROOT / "paper1-g04-subsets" / "validation-300.txt"
SUBSETS = ROOT / "paper1-g04-subsets" / "subsets.json"
PACK = ROOT / "paper1-pack-joint4-touching" / "s1"
P1CZ_ROWS = ROOT / "paper1-p1cz-screen" / "rows"
PER_COUNT = 32
FRACTIONS = (0.0, 0.25, 0.5, 1.0)
CODE_FRACTION = 0.5
NOISE_SEED = 20261205
BODY_GAP = 2                 # the other colour's mask grown by 2 pixels is removed: body pixels are at least 3 pixels from it
LATE = range(16, 32)
BOOT = 2000
RULE = {"same_cos": 0.9, "same_unexplained": 0.3, "same_levels": 24, "late_cos": 0.6, "late_levels": 8}


def refuse(path):
    if Path(path).exists():
        raise SystemExit(f"{path} exists; refusing to overwrite")


# ---------------------------------------------------------------------------------------------------------------------------------------
# states: P1-cz re-run with a recorder

def cmd_states(argv):
    import paper1_halved_look_undo as phl
    import paper1_late_band as plb
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    a = ap.parse_args(argv)
    out = ROOT / a.run
    refuse(out / "states")
    t = ps.sigmas()
    last_seeds = {}
    original_noise = ps.starting_noise

    def starting_noise(seeds):
        last_seeds["seeds"] = list(seeds)
        return original_noise(seeds)
    ps.starting_noise = starting_noise
    recorders = []
    original_make = plb.late_masked_denoiser

    def recording(nets, model, k, n, mode, empty, log):
        inner = original_make(nets, model, k, n, mode, empty, log)
        keep = min(PER_COUNT, n)
        rec = {"k": k, "n": n, "seeds": last_seeds["seeds"][:keep], "cands": {}, "states": {}, "match": {}, "picked": {},
               "candidates": {}}
        recorders.append(rec)

        def denoise(x, s, step, second=False):
            i = int(step)
            d = inner(x, s, step, second)
            if len(x) == n and not second:
                rec["cands"].setdefault(i, []).append((x[:keep].detach().clone(), d[:keep].detach().clone()))
                if i == ps.STEPS - 1:
                    rec["states"][i] = x[:keep].detach().to("cpu", torch.float32, copy=True)
                    rec["match"][i], rec["picked"][i] = None, len(rec["cands"][i]) - 1
                    rec["candidates"][i] = len(rec["cands"][i])
            elif len(x) == n and second:
                cands = rec["cands"].pop(i, [])
                if not cands:
                    raise SystemExit(f"recorder: no full-batch first evaluation at step {i} before its corrector call")
                xe = x[:keep].detach()
                h = t[i + 1] - t[i]
                shares = []
                for xc, dc in cands:
                    d_from = xc - (xe - xc) * t[i] / h
                    tol = 1e-3 * (1 + xc.abs())
                    shares.append(float(((d_from - dc).abs() <= tol).float().mean()))
                j = int(np.argmax(shares))
                rec["states"][i] = cands[j][0].to("cpu", torch.float32, copy=True)
                rec["match"][i], rec["picked"][i], rec["candidates"][i] = shares[j], j, len(cands)
                for later in [kk for kk in rec["cands"] if kk <= i]:
                    rec["cands"].pop(later)
            return d
        return denoise
    plb.late_masked_denoiser = recording
    flags = ["--late-weight", "0.5", "sample", "--run", a.run, "--mode", "b442-look-undo-both", "--split", str(SPLIT),
             "--set", "tuning", "--side", "touching", "--counts", "1,2,3", "--limit", "128"]
    phl.main(flags)
    folder = out / "states"
    folder.mkdir(parents=True, exist_ok=True)
    summary = {}
    # The step-18 removal tries make further denoisers on parts of the batch; their recorders see no corrector call and keep
    # nothing. The main path's recorder is the one per count that saw corrector calls (a state at step 0).
    main = [rec for rec in recorders if 0 in rec["states"]]
    if sorted(rec["k"] for rec in main) != list(ps.COUNTS):
        raise SystemExit(f"recorder: main-path recorders for counts {sorted(rec['k'] for rec in main)}, want one per count")
    for rec in main:
        k = rec["k"]
        missing = [i for i in range(ps.STEPS) if i not in rec["states"]]
        if missing:
            raise SystemExit(f"count {k}: no state recorded at steps {missing}")
        match = [rec["match"][i] for i in range(ps.STEPS)]
        torch.save({"count": k, "seeds": rec["seeds"], "steps": list(range(ps.STEPS)),
                    "sigmas": t[:ps.STEPS].float().cpu(),
                    "states": torch.stack([rec["states"][i] for i in range(ps.STEPS)], 1),
                    "match_share": match, "picked": [rec["picked"][i] for i in range(ps.STEPS)],
                    "candidates": [rec["candidates"][i] for i in range(ps.STEPS)]}, folder / f"count-{k}.pt")
        summary[f"count-{k}"] = {"seeds": rec["seeds"], "match_share_min_steps_0_30": min(m for m in match if m is not None),
                                 "candidates_per_step": [rec["candidates"][i] for i in range(ps.STEPS)],
                                 "picked_per_step": [rec["picked"][i] for i in range(ps.STEPS)]}
    (folder / "states.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps({k: v["match_share_min_steps_0_30"] for k, v in summary.items()}), flush=True)
    worst = min(v["match_share_min_steps_0_30"] for v in summary.values())
    if worst < 0.5:
        raise SystemExit(f"recorder: a step's best candidate reproduces the corrector input on only {worst:.3f} of elements")


# ---------------------------------------------------------------------------------------------------------------------------------------
# measure

def load_models():
    import paper1_interaction as pi
    import paper1_best_sampler as pbs
    args = pbs.build_parser().parse_args(["sample", "--run", "unused"])
    nets, encoder = ps.load_three(args)
    model, rec = pi.load_interaction(CHECKPOINT)
    if getattr(model, "two_count", False) or getattr(model, "inputs", "experts") != "experts":
        raise SystemExit("D1 reads the one-count centre-head correction with expert inputs")
    return pi, nets, model, rec


def hsv_sv(d):
    img = ((d.float() * 127.5 + 128) / 255).clamp(0, 1)
    mx, mn = img.amax(1), img.amin(1)
    sat = torch.where(mx > 0, (mx - mn) / mx.clamp_min(1e-12), torch.zeros_like(mx))
    return sat, mx


def bodies(red, blue):
    """(n, 64, 64) bool masks -> body masks, each colour's pixels at least 3 pixels from the other colour."""
    k = 2 * BODY_GAP + 1
    grow = lambda m: F.max_pool2d(m.float()[:, None], k, 1, BODY_GAP)[:, 0] > 0  # noqa: E731
    return red & ~grow(blue), blue & ~grow(red)


def colour_change(d1, d2, body_red, body_blue):
    """Per state and colour: median over body pixels of D2 minus of D1, for saturation and value; NaN where no body pixel."""
    s1, v1 = hsv_sv(d1)
    s2, v2 = hsv_sv(d2)
    res = {}
    for name, body in (("red", body_red), ("blue", body_blue)):
        for q, a1, a2 in (("saturation", s1, s2), ("value", v1, v2)):
            vals = []
            for j in range(len(d1)):
                m = body[j]
                vals.append(float(a2[j][m].median() - a1[j][m].median()) if m.any() else float("nan"))
            res[f"{name}_{q}"] = vals
    return res


@torch.no_grad()
def reads_one_batch(pi, nets, model, x, sv, k, x0=None, body=None):
    """All per-state numbers for one batch of states at one level."""
    n = len(x)
    labels = ps.one_hot(k, n)
    count = torch.full((n,), k, device=pi.DEV)
    d_r, d_b, d_e = pi.expert_guesses(nets, x, sv, labels, None)
    plain = pi.combined(d_r, d_b, d_e)
    d1 = model(x, sv, count, d_r, d_b, d_e)
    D1 = pi.combined(d_r, d_b, d_e, d1, 1.0)
    c = D1 - plain
    g2 = {}
    for f in FRACTIONS:
        shift = c / 2 if f == CODE_FRACTION else c * f
        g2[f] = model(x, sv, count, d_r + shift, d_b + shift, d_e)
    flat = lambda v: v.float().flatten(1)  # noqa: E731
    a, b = flat(d1), flat(g2[CODE_FRACTION])
    out = {
        "identity_max_abs": float((g2[0.0] - d1).abs().max()),
        "identity_exact": bool(torch.equal(g2[0.0], d1)),
        "d1_norm": a.norm(dim=1).tolist(), "g2_norm": b.norm(dim=1).tolist(),
        "dot": (a * b).sum(1).tolist(), "d1_sq": (a * a).sum(1).tolist(), "g2_sq": (b * b).sum(1).tolist(),
        "size": (a + b).norm(dim=1).div(a.norm(dim=1)).tolist(),
        "by_fraction": {str(f): {"cosine": F.cosine_similarity(a, flat(g2[f]), dim=1).tolist(),
                                 "ratio": flat(g2[f]).norm(dim=1).div(a.norm(dim=1)).tolist()} for f in FRACTIONS},
    }
    D2 = D1 + g2[CODE_FRACTION]
    if x0 is not None:
        mse = lambda d: (d.float() - x0).pow(2).flatten(1).mean(1).tolist()  # noqa: E731
        out["error"] = {"S": mse(plain), "D1": mse(D1), "D2": mse(D2), "S+1.5d1": mse(plain + 1.5 * d1),
                        "S+2d1": mse(plain + 2 * d1), "D2_f0.25": mse(D1 + g2[0.25]), "D2_f1": mse(D1 + g2[1.0])}
    if body is not None:
        out["colour"] = colour_change(D1.cpu(), D2.cpu(), body[0], body[1])
    return out


def real_scenes():
    import paper1_centre_maps as pcm
    names = VALIDATION.read_text().split()
    meta = {s["name"]: s for s in json.loads(SUBSETS.read_text())["validation"]["scenes"]}
    chosen = {k: [nm for nm in names if nm.startswith(f"count-{k}/")][:PER_COUNT] for k in ps.COUNTS}
    out = {}
    from PIL import Image
    for k, nms in chosen.items():
        if len(nms) != PER_COUNT:
            raise SystemExit(f"count-{k}: {len(nms)} validation scenes, need {PER_COUNT}")
        pics, reds, blues, nums = [], [], [], []
        for nm in nms:
            num = int(Path(nm).stem)
            colours, masks, _, idx = pcm.objects(num)
            m = meta[nm]
            source = next(src for src in pcm.SOURCES if num >= src[0])
            if idx != m["render_index"] or f"/{m['render_set']}/" not in str(source[1]):
                raise SystemExit(f"{nm}: renderer mapping disagrees with subsets.json ({m})")
            if sum(c == "red" for c in colours) != k or sum(c == "blue" for c in colours) != k:
                raise SystemExit(f"{nm}: scene does not hold {k} red and {k} blue objects")
            pics.append(np.asarray(Image.open(PACK / nm).convert("RGB")))
            reds.append(np.any([mm for mm, c in zip(masks, colours) if c == "red"], axis=0))
            blues.append(np.any([mm for mm, c in zip(masks, colours) if c == "blue"], axis=0))
            nums.append(num)
        x0 = torch.from_numpy(np.stack(pics)).permute(0, 3, 1, 2).float() / 127.5 - 1
        red, blue = torch.from_numpy(np.stack(reds)), torch.from_numpy(np.stack(blues))
        eps = torch.stack([torch.randn((3, 64, 64), generator=torch.Generator().manual_seed(NOISE_SEED + n)) for n in nums])
        out[k] = {"names": nms, "x0": x0, "body": bodies(red, blue), "eps": eps}
    return out


def trajectory_states(states_run):
    from PIL import Image
    import paper1_count_read as pcr
    empty = ps.load_mean_empty(pcr.MEAN_EMPTY)
    out = {}
    for k in ps.COUNTS:
        st = torch.load(ROOT / states_run / "states" / f"count-{k}.pt")
        if st["count"] != k or len(st["seeds"]) != PER_COUNT:
            raise SystemExit(f"{states_run}: count-{k} states are not {PER_COUNT} seeds of count {k}")
        pics = torch.from_numpy(np.stack([np.asarray(Image.open(P1CZ_ROWS / f"count-{k}" / f"{s:06d}.png").convert("RGB"))
                                          for s in st["seeds"]])).float() / 255.0
        red, blue = ps.colour_masks(pics, empty)
        out[k] = {"names": [f"count-{k}/{s:06d}" for s in st["seeds"]], "states": st["states"], "body": bodies(red, blue),
                  "match_share": st["match_share"]}
    return out


def cmd_measure(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["real", "trajectories"], required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--states", help="trajectories: the states run folder under the root")
    a = ap.parse_args(argv)
    out = ROOT / a.run
    target = out / f"d1-{a.part}.json"
    refuse(target)
    out.mkdir(parents=True, exist_ok=True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    pi, nets, model, rec = load_models()
    t = ps.sigmas()
    data = real_scenes() if a.part == "real" else trajectory_states(a.states)
    levels = []
    for i in range(ps.STEPS):
        sigma = t[i]
        per = []
        for k in ps.COUNTS:
            dk = data[k]
            if a.part == "real":
                x = (dk["x0"] + float(sigma) * dk["eps"]).to(pi.DEV)
                x0 = dk["x0"].to(pi.DEV)
            else:
                x = dk["states"][:, i].to(pi.DEV)
                x0 = None
            per.append(reads_one_batch(pi, nets, model, x, sigma.expand(len(x)), k, x0, dk["body"]))
        merged = {}
        for key in ("d1_norm", "g2_norm", "dot", "d1_sq", "g2_sq", "size"):
            merged[key] = sum((p[key] for p in per), [])
        merged["by_fraction"] = {f: {q: sum((p["by_fraction"][f][q] for p in per), []) for q in ("cosine", "ratio")}
                                 for f in per[0]["by_fraction"]}
        merged["identity_max_abs"] = max(p["identity_max_abs"] for p in per)
        merged["identity_exact"] = all(p["identity_exact"] for p in per)
        if "error" in per[0]:
            merged["error"] = {kk: sum((p["error"][kk] for p in per), []) for kk in per[0]["error"]}
        merged["colour"] = {kk: sum((p["colour"][kk] for p in per), []) for kk in per[0]["colour"]}
        levels.append({"step": i, "sigma": float(sigma), "states": merged})
        print(f"step {i:2d} sigma {float(sigma):8.3f} identity exact {merged['identity_exact']} "
              f"(max {merged['identity_max_abs']:.2e})", flush=True)
    res = {"design": "review-experiment-designs.md, D1 (commit 95dee0cd)", "part": a.part, "checkpoint": str(CHECKPOINT),
           "checkpoint_update": rec.get("update"), "fractions": list(FRACTIONS), "code_fraction": CODE_FRACTION,
           "cases": {f"count-{k}": data[k]["names"] for k in ps.COUNTS}, "noise_seed": NOISE_SEED if a.part == "real" else None,
           "states_run": a.states, "levels": levels}
    if a.part == "trajectories":
        res["match_share"] = {f"count-{k}": data[k]["match_share"] for k in ps.COUNTS}
    target.write_text(json.dumps(res) + "\n")
    print("wrote", target, flush=True)


# ---------------------------------------------------------------------------------------------------------------------------------------
# decide

def summarise(level, boot_rng):
    s = level["states"]
    cos = np.array(s["by_fraction"][str(CODE_FRACTION)]["cosine"])
    ratio = np.array(s["by_fraction"][str(CODE_FRACTION)]["ratio"])
    dot, d1sq, g2sq = (np.array(s[k]) for k in ("dot", "d1_sq", "g2_sq"))
    a = dot.sum() / d1sq.sum()
    unexplained = float((g2sq - 2 * a * dot + a * a * d1sq).sum() / g2sq.sum())
    row = {"step": level["step"], "sigma": level["sigma"], "cosine_mean": float(cos.mean()), "cosine_median": float(np.median(cos)),
           "cosine_p10": float(np.percentile(cos, 10)), "cosine_p90": float(np.percentile(cos, 90)),
           "unexplained_one_multiple": unexplained, "multiple": float(a), "unexplained_per_state_mean": float((1 - cos ** 2).mean()),
           "ratio_mean": float(ratio.mean()), "ratio_median": float(np.median(ratio)), "size_mean": float(np.mean(s["size"])),
           "identity_exact": s["identity_exact"], "identity_max_abs": s["identity_max_abs"],
           "by_fraction": {f: {"cosine_mean": float(np.mean(v["cosine"])), "ratio_mean": float(np.mean(v["ratio"]))}
                           for f, v in s["by_fraction"].items()}}
    if "error" in s:
        err = {kk: np.array(v) for kk, v in s["error"].items()}
        row["error_mean"] = {kk: float(v.mean()) for kk, v in err.items()}
        diff = err["D2"] - err["D1"]
        idx = boot_rng.integers(0, len(diff), (BOOT, len(diff)))
        boots = diff[idx].mean(1)
        row["D2_minus_D1"] = {"mean": float(diff.mean()), "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
                              "states_D2_worse": int((diff > 0).sum()), "states": int(len(diff))}
    col = {}
    for kk, v in s["colour"].items():
        v = np.array(v, dtype=float)
        col[kk] = {"mean": float(np.nanmean(v)) if np.isfinite(v).any() else None, "states": int(np.isfinite(v).sum())}
    for q in ("saturation", "value"):
        both = np.concatenate([np.array(s["colour"][f"red_{q}"], float), np.array(s["colour"][f"blue_{q}"], float)])
        col[f"pooled_{q}"] = {"mean": float(np.nanmean(both)), "states": int(np.isfinite(both).sum())}
    row["colour_change"] = col
    return row


def rule(rows):
    same = [r["cosine_mean"] >= RULE["same_cos"] and r["unexplained_one_multiple"] <= RULE["same_unexplained"] for r in rows]
    late = [r["cosine_mean"] <= RULE["late_cos"] for r in rows if r["step"] in LATE]
    same_holds = sum(same) >= RULE["same_levels"]
    late_holds = sum(late) >= RULE["late_levels"]
    outcome = "more of the same" if same_holds else "a different signal late" if late_holds else "mixed"
    return {"outcome": outcome, "levels_meeting_same": int(sum(same)), "same_holds": same_holds,
            "late_levels_cosine_at_most_0.6": int(sum(late)), "late_holds": late_holds,
            "per_level_same": [bool(v) for v in same], "rule": RULE}


def cmd_decide(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--real", default="paper1-d1-second-application/real/d1-real.json")
    ap.add_argument("--trajectories", default="paper1-d1-second-application/trajectories/d1-trajectories.json")
    a = ap.parse_args(argv)
    out = ROOT / a.run
    refuse(out / "d1-decision.json")
    out.mkdir(parents=True, exist_ok=True)
    res = {"design": "review-experiment-designs.md, D1 (commit 95dee0cd)", "fifth_arm_set_by": "real"}
    for part, path in (("real", a.real), ("trajectories", a.trajectories)):
        p = ROOT / path
        if not p.exists():
            res[part] = None
            continue
        d = json.loads(p.read_text())
        rng = np.random.default_rng(0)
        rows = [summarise(lv, rng) for lv in d["levels"]]
        res[part] = {"file": str(p), "identity_exact_all_levels": all(r["identity_exact"] for r in rows),
                     "identity_max_abs": max(r["identity_max_abs"] for r in rows), "decision": rule(rows), "levels": rows}
        if part == "trajectories":
            res[part]["match_share"] = d.get("match_share")
    if res["real"] and res["trajectories"]:
        res["agree"] = res["real"]["decision"]["outcome"] == res["trajectories"]["decision"]["outcome"]
    (out / "d1-decision.json").write_text(json.dumps(res, indent=1) + "\n")
    write_table(res, out / "d1-levels.md")
    figure(res, out / "d1-reads-against-sigma.png")
    for part in ("real", "trajectories"):
        if res[part]:
            print(part, json.dumps({kk: v for kk, v in res[part]["decision"].items() if kk != "per_level_same"}), flush=True)


def write_table(res, path):
    lines = []
    for part in ("real", "trajectories"):
        if not res[part]:
            continue
        dec = res[part]["decision"]
        lines += [f"## {part}", "", f"Outcome: {dec['outcome']} (levels meeting 'more of the same': {dec['levels_meeting_same']} of 32, "
                  f"need 24; late levels with cosine <= 0.6: {dec['late_levels_cosine_at_most_0.6']} of 16, need 8). Identity g2(f=0) "
                  f"== d1 exactly on every level: {res[part]['identity_exact_all_levels']} (max abs {res[part]['identity_max_abs']:.2e}).",
                  ""]
        head = "| step | sigma | cosine mean | cos p10-p90 | unexplained (one multiple) | multiple | ratio mean | size mean | sat change | value change |"
        if part == "real":
            head += " MSE S | MSE D1 | MSE D2 | MSE S+1.5d1 | MSE S+2d1 | D2-D1 [95% CI] | D2 worse |"
        lines += [head, "|" + "---|" * (head.count("|") - 1)]
        for r in res[part]["levels"]:
            c = r["colour_change"]
            line = (f"| {r['step']} | {r['sigma']:.3f} | {r['cosine_mean']:.3f} | {r['cosine_p10']:.2f} to {r['cosine_p90']:.2f} | "
                    f"{r['unexplained_one_multiple']:.3f} | {r['multiple']:.3f} | {r['ratio_mean']:.3f} | {r['size_mean']:.3f} | "
                    f"{c['pooled_saturation']['mean']:+.4f} | {c['pooled_value']['mean']:+.4f} |")
            if part == "real":
                e, dd = r["error_mean"], r["D2_minus_D1"]
                line += (f" {e['S']:.5f} | {e['D1']:.5f} | {e['D2']:.5f} | {e['S+1.5d1']:.5f} | {e['S+2d1']:.5f} | "
                         f"{dd['mean']:+.5f} [{dd['ci95'][0]:+.5f}, {dd['ci95'][1]:+.5f}] | {dd['states_D2_worse']}/{dd['states']} |")
            lines.append(line)
        lines.append("")
    Path(path).write_text("\n".join(lines) + "\n")


def figure(res, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 5, figsize=(24, 4.4))
    for part, style in (("real", "-"), ("trajectories", "--")):
        if not res[part]:
            continue
        rows = res[part]["levels"]
        sig = [r["sigma"] for r in rows]
        axes[0].plot(sig, [r["ratio_mean"] for r in rows], style, label=f"|g2|/|d1|, {part}")
        axes[1].plot(sig, [r["cosine_mean"] for r in rows], style, label=f"cos(g2, d1), {part}")
        axes[2].plot(sig, [r["unexplained_one_multiple"] for r in rows], style, label=f"unexplained, {part}")
        for q in ("saturation", "value"):
            axes[4].plot(sig, [r["colour_change"][f"pooled_{q}"]["mean"] for r in rows], style, label=f"{q}, {part}")
        if part == "real":
            for kk in ("D1", "D2", "S+1.5d1", "S+2d1"):
                axes[3].plot(sig, [r["error_mean"][kk] for r in rows], label=kk)
    axes[1].axhline(0.9, color="grey", lw=0.8)
    axes[1].axhline(0.6, color="grey", lw=0.8, ls=":")
    axes[2].axhline(0.3, color="grey", lw=0.8)
    titles = ["size of g2 over size of d1", "cosine between g2 and d1", "share of g2 one multiple of d1 leaves",
              "mean squared error to the true scene (real)", "median body change D2 minus D1 (0 to 1)"]
    for ax, title in zip(axes, titles):
        ax.set_xscale("log")
        ax.invert_xaxis()
        ax.set_xlabel("noise level sigma (sampler step 0 at left)")
        ax.set_title(title, fontsize=10)
        ax.legend(fontsize=7)
    axes[3].set_yscale("log")
    fig.suptitle("D1: the second application g2 against the first d1, per noise level; 96 real noised scenes (solid), "
                 "96 P1-cz trajectories (dashed); shift fraction 0.5", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=110)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        raise SystemExit(__doc__)
    {"states": cmd_states, "measure": cmd_measure, "decide": cmd_decide}[argv[0]](argv[1:])


if __name__ == "__main__":
    main()
