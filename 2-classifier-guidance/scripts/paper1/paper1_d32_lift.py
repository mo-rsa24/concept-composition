#!/usr/bin/env python3
"""Paper 1, D32: the pick with no trained counter (CompLift's per-expert lift). The design and its lines are in
artifacts/notes/paper-1-investigation/review-experiment-designs.md, section 'D32: the pick with no trained counter (CompLift's
per-expert lift)', registered at commit 95e9124e. Nothing here changes the design; every choice the design leaves open is fixed
below, in this file, before any number exists. This file holds stage 1 only; stage 2 runs only if stage 1's line is 'go'.

What the lift count is (the design's words, made exact).
  The experts. The red and blue colour experts of the sealed recipe (paper1-sealed-recipe.json: expert_red, expert_blue), loaded
      as paper1_sample.load_net loads them (EDM2 Precond, EMA weights, fp16 inside the network on a GPU as in every sampler here).
      Their sha256s are checked against the sealed recipe before any call. The empty-scene expert is not called: CompLift's lift is
      (unconditional error) minus (error told k), and the unconditional term is the same for every k at the same draws, so the k
      with the largest lift is the k with the smallest error told k. The empty expert would only add a constant per render.
  How an expert is told a count. Each expert is class-conditional on its count label: k = 1, 2 or 3 is EDM2's one-hot class vector
      with a one at position k - 1 (paper1_sample.one_hot, paper1_sample.COUNTS; the lone sampler calls net(x, sigma, one_hot(k))).
  The picture. The held-out joint render as uint8 (64, 64, 3), encoded as the experts' own StandardRGBEncoder encodes it:
      x0 = pixel / 127.5 - 1 (checked: decoding x0 gives back the same uint8 picture for every render).
  The noise levels. NOISE_LEVELS: 8 levels geometrically spaced from 0.2 to 5 (sigma_i = 0.2 * 25 ** (i / 7), i = 0..7; the design
      says 'spread from 0.2 to 5' and names no spacing, so geometric, as EDM's own sigma schedules are spaced in log sigma).
  The draws. DRAWS = 4 unit Gaussian draws eps (3, 64, 64) per noise level per render, from a CPU torch.Generator seeded
      DRAW_SEED_BASE + j for the render at position j of the held-out list (no seed in 90,000 to 91,999 is used; these are not
      EDM2 starting-noise seeds). The same draws are used for every count k and for both colours.
  The error. CompLift's: the epsilon-prediction squared error, mean over the 3 x 64 x 64 values. With EDM2's denoiser D,
      eps_hat - eps = (x0 - D(x0 + sigma eps; sigma, k)) / sigma, so the error is mean((D - x0) ** 2) / sigma ** 2. A render's error
      told k is the plain mean of that over the 8 levels and 4 draws (32 calls per colour per k).
  The lift count of a colour. The k in (1, 2, 3) with the smallest error told k (equivalently the largest lift); exact ties go to
      the smaller k (numpy argmin), and the number of exact ties is reported.

The renders and their truth, exactly as P1-ai's check reads them (paper1_best_sampler.cmd_counter_check; D20 reused it in
paper1_d20_counter.cmd_check): paper1-p1ai-counter/data.pt, its test split (meta split 'test': render index mod 10 = 0), 3,273
renders; truth is the visible-object count per colour, paper1_best_sampler.true_counts of the stored centres (the learned counter's
0.9988 is against this truth). Every true count is 1, 2 or 3 (checked).

The lines, fixed here before any number (the design's stage 1):
  go       agreement with the true count at least GO_BAR = 0.95 for red and for blue.
  stop     agreement below STOP_BAR = 0.85 for either colour; D32 ends.
  between  otherwise; the noise levels are not re-tuned, D32 reports the agreement and ends.
Agreement is paper1_best_sampler.agreement's per-colour share of renders whose count equals the truth.

Reported beside it, deciding nothing: per render set and per colour; per true count with each colour's 3 x 3 table (true by lift);
by red-blue contact in the render (paper1_d20_counter.contact_of: some red mask pixel within one pixel, 8-neighbour, of some blue
mask pixel); P1-ai's learned counter read by the same code on the same renders, and the lift count's agreement with it; the
argmin of the unweighted denoiser error mean((D - x0) ** 2) over the same calls; each noise level's argmin alone; ties.

  python paper1_d32_lift.py lift --run paper1-d32-lift      errors.npz, check.json, lift-errors.png (GPU, about 2 hours on a 3060)
Outputs go to /datasets/mmolefe/poe_repair_min/paper1/<run>/; no existing file is overwritten.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paper1_sample as ps  # noqa: E402
import paper1_best_sampler as bs  # noqa: E402
import paper1_d20_counter as d20  # noqa: E402

DEV = ps.DEV
ROOT = ps.PAPER1_ROOT
RECIPE = HERE / "paper1-sealed-recipe.json"
P1AI = ROOT / "paper1-p1ai-counter"
# ---- fixed before any number ----------------------------------------------------------------------------------------------------
NOISE_LEVELS = [0.2 * 25.0 ** (i / 7) for i in range(8)]   # 0.200, 0.317, 0.502, 0.795, 1.258, 1.993, 3.157, 5.000
DRAWS = 4
DRAW_SEED_BASE = 32_000_000        # render at position j of the held-out list draws from DRAW_SEED_BASE + j
COUNTS = (1, 2, 3)                  # paper1_sample.COUNTS; one_hot(k) has its one at k - 1
GO_BAR = 0.95                       # go: agreement >= GO_BAR for red and for blue
STOP_BAR = 0.85                     # stop: agreement < STOP_BAR for either colour
HELDOUT_N = 3273
COLOURS = ("red", "blue")
# -----------------------------------------------------------------------------------------------------------------------------------
assert ps.COUNTS == COUNTS and len(NOISE_LEVELS) == 8 and abs(NOISE_LEVELS[0] - 0.2) < 1e-9 and abs(NOISE_LEVELS[-1] - 5.0) < 1e-9


def line_of(red, blue):
    """The design's stage-1 line from the two per-colour agreements."""
    if red >= GO_BAR and blue >= GO_BAR:
        return "go"
    if red < STOP_BAR or blue < STOP_BAR:
        return "stop"
    return "between"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def sealed_experts():
    ck = json.loads(RECIPE.read_text())["checkpoints"]
    out = {}
    for colour in COLOURS:
        entry = ck[f"expert_{colour}"]
        got = sha256(entry["path"])
        if got != entry["sha256"]:
            raise SystemExit(f"{colour} expert {entry['path']} sha256 {got} != sealed {entry['sha256']}")
        out[colour] = entry
    return out


def draws_for(j):
    """(8, DRAWS, 3, 64, 64) unit Gaussian draws for the render at position j, the same for every k and both colours."""
    g = torch.Generator(device="cpu").manual_seed(DRAW_SEED_BASE + j)
    return torch.randn((len(NOISE_LEVELS), DRAWS, 3, 64, 64), generator=g, dtype=torch.float32)


@torch.no_grad()
def denoiser_errors(net, x0, eps, k):
    """x0 (B, 3, 64, 64), eps (B, 8, DRAWS, 3, 64, 64): mean((D - x0) ** 2) per render, level and draw, (B, 8, DRAWS), told k."""
    b = len(x0)
    sig = torch.tensor(NOISE_LEVELS, device=DEV, dtype=torch.float32)
    x = x0[:, None, None] + sig[None, :, None, None, None, None] * eps
    sv = sig[None, :, None].expand(b, len(NOISE_LEVELS), DRAWS).reshape(-1)
    d = net(x.reshape(-1, 3, 64, 64), sv, ps.one_hot(k, len(sv)))
    err = ((d.float() - x0[:, None, None].expand_as(x).reshape(-1, 3, 64, 64)) ** 2).mean((1, 2, 3))
    return err.reshape(b, len(NOISE_LEVELS), DRAWS)


def by_true_count(pred, truth):
    out = {}
    for c, name in enumerate(COLOURS):
        table = [[int(sum(1 for p, t in zip(pred, truth) if t[c] == tk and p[c] == pk)) for pk in COUNTS] for tk in COUNTS]
        out[name] = {"rows_true_columns_lift": table,
                     "agreement_by_true_count": {str(tk): (round(table[i][i] / sum(table[i]), 4) if sum(table[i]) else None)
                                                 for i, tk in enumerate(COUNTS)},
                     "n_by_true_count": {str(tk): int(sum(table[i])) for i, tk in enumerate(COUNTS)}}
    return out


def cmd_lift(args):
    begin = time.time()
    out = ROOT / args.run
    out.mkdir(parents=True, exist_ok=True)
    for f in ("errors.npz", "check.json", "lift-errors.png"):
        if (out / f).exists():
            raise SystemExit(f"{out / f} exists; refusing to overwrite")
    experts = sealed_experts()
    data = torch.load(P1AI / "data.pt", weights_only=False)
    te = [i for i, m in enumerate(data["meta"]) if m["split"] == "test"]
    if len(te) != HELDOUT_N:
        raise SystemExit(f"{len(te)} held-out renders, expected {HELDOUT_N}")
    truth = bs.true_counts([data["centres"][i] for i in te])
    if any(t not in COUNTS for tc in truth for t in tc):
        raise SystemExit("a held-out true count lies outside 1 to 3")
    imgs = data["images"][te]                                     # (n, 64, 64, 3) uint8
    ps.use_edm2(args.edm2)
    nets, enc = {}, None
    for colour in COLOURS:
        nets[colour], enc = ps.load_net(experts[colour]["path"])
    x_all = enc.encode_latents(imgs.permute(0, 3, 1, 2))          # pixel / 127.5 - 1, (n, 3, 64, 64) float32
    if not torch.equal(enc.decode(x_all), imgs.permute(0, 3, 1, 2)):
        raise SystemExit("encoder round trip does not give back the held-out pictures")
    n = len(te)
    d_err = np.zeros((n, len(COLOURS), len(COUNTS), len(NOISE_LEVELS), DRAWS), np.float32)
    draw_check = []
    for a in range(0, n, args.batch):
        idx = list(range(a, min(n, a + args.batch)))
        eps = torch.stack([draws_for(j) for j in idx]).to(DEV)
        x0 = x_all[idx].to(DEV)
        for c, colour in enumerate(COLOURS):
            for q, k in enumerate(COUNTS):
                d_err[idx, c, q] = denoiser_errors(nets[colour], x0, eps, k).cpu().numpy()
        if a == 0:
            draw_check = [float(eps[0].sum()), float(draws_for(0).sum())]
        if (a // args.batch) % 20 == 0:
            print(f"[{time.strftime('%H:%M:%S')}] {idx[-1] + 1}/{n} renders, {time.time() - begin:.0f} s", flush=True)
    sig2 = np.array(NOISE_LEVELS, np.float64) ** 2
    eps_err = (d_err.astype(np.float64) / sig2[None, None, None, :, None]).mean((3, 4))      # (n, 2, 3): the score
    plain_err = d_err.astype(np.float64).mean((3, 4))                                         # deciding nothing
    lift = np.array(COUNTS)[eps_err.argmin(2)]                                                # (n, 2)
    plain = np.array(COUNTS)[plain_err.argmin(2)]
    per_level = np.array(COUNTS)[d_err.astype(np.float64).mean(4).argmin(2)]                 # (n, 2, 8)
    srt = np.sort(eps_err, 2)
    ties = int((srt[:, :, 0] == srt[:, :, 1]).sum())
    lc = [tuple(int(v) for v in r) for r in lift]
    np.savez_compressed(out / "errors.npz", denoiser_sq_error=d_err, noise_levels=np.array(NOISE_LEVELS), counts=np.array(COUNTS),
                        colours=np.array(COLOURS), heldout_positions_in_data_pt=np.array(te), truth=np.array(truth),
                        lift_count=lift, eps_error=eps_err.astype(np.float32))

    a = bs.agreement(lc, truth)
    line = line_of(a["red"], a["blue"])
    p1ai = bs.LearnedCounter(P1AI / "counter.pt")
    p01 = imgs.float() / 255.0
    pc = list(zip(*p1ai.counts(p01)))
    res = {"design": "review-experiment-designs.md, 'D32: the pick with no trained counter (CompLift's per-expert lift)', "
                     "commit 95e9124e; stage 1",
           "experts": {c: experts[c] for c in COLOURS},
           "heldout": str(P1AI / "data.pt"), "renders": n, "truth": "visible objects per colour (paper1_best_sampler.true_counts)",
           "noise_levels": [round(s, 4) for s in NOISE_LEVELS], "draws_per_level": DRAWS,
           "draws": f"CPU torch.Generator seeded {DRAW_SEED_BASE} + render position; the same draws for every k and both colours",
           "draw_check_first_render_sum_gpu_vs_regenerated": draw_check,
           "score": "epsilon-prediction squared error mean((D - x0)^2) / sigma^2, mean over 8 levels and 4 draws; lift count = argmin "
                    "over k = 1, 2, 3",
           "lines": {"go": f"red >= {GO_BAR} and blue >= {GO_BAR}", "stop": f"red < {STOP_BAR} or blue < {STOP_BAR}",
                     "between": "otherwise; noise levels not re-tuned, D32 ends"},
           "lift_vs_visible": a, "line": line,
           "exact_ties_best_two_counts": ties,
           "p1ai_vs_visible": bs.agreement(pc, truth), "lift_vs_p1ai": bs.agreement(lc, pc),
           "by_true_count": by_true_count(lc, truth),
           "deciding_nothing": {
               "unweighted_denoiser_error_argmin_vs_visible": bs.agreement([tuple(int(v) for v in r) for r in plain], truth),
               "each_level_alone_vs_visible": {f"{s:.3f}": {COLOURS[c]: round(float((per_level[:, c, i] ==
                                                                                       np.array(truth)[:, c]).mean()), 4)
                                                            for c in range(2)} for i, s in enumerate(NOISE_LEVELS)}}}
    per_set = {}
    for name in sorted({data["meta"][i]["set"] for i in te}):
        sel = [j for j, i in enumerate(te) if data["meta"][i]["set"] == name]
        la = bs.agreement([lc[j] for j in sel], [truth[j] for j in sel])
        pa = bs.agreement([pc[j] for j in sel], [truth[j] for j in sel])
        per_set[name] = {"n": len(sel), "lift_red": la["red"], "lift_blue": la["blue"], "lift_both": la["both"],
                         "p1ai_red": pa["red"], "p1ai_blue": pa["blue"]}
    res["per_set"] = per_set
    folders = d20.render_folders()
    con = [d20.contact_of(data["meta"][i], folders) for i in te]
    flags = [c[0] for c in con]
    res["by_red_blue_contact"] = {"renders_with_contact": int(sum(flags)), "renders": n,
                                  "lift": d20.split_by(flags, lc, truth), "p1ai": d20.split_by(flags, pc, truth)}
    errs = [j for j in range(n) if lc[j] != truth[j]]
    res["lift_errors"] = {"renders_with_a_colour_wrong": len(errs),
                          "over": {COLOURS[c]: sum(lc[j][c] > truth[j][c] for j in range(n)) for c in range(2)},
                          "under": {COLOURS[c]: sum(lc[j][c] < truth[j][c] for j in range(n)) for c in range(2)},
                          "wrong_in_renders_with_contact": sum(flags[j] for j in errs)}
    res["seconds"] = round(time.time() - begin, 1)
    res["device"] = ps.device_name()
    (out / "check.json").write_text(json.dumps(res, indent=1) + "\n")
    shown = errs[:48]
    d20.sheet(imgs[shown].numpy(), [(f"true {truth[j][0]},{truth[j][1]} lift {lc[j][0]},{lc[j][1]} P1ai {pc[j][0]},{pc[j][1]}",
                                     [[], []]) for j in shown], out / "lift-errors.png")
    print(json.dumps({k: v for k, v in res.items() if k not in ("experts",)}, indent=1), flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)
    p = sub.add_parser("lift")
    p.add_argument("--run", required=True)
    p.add_argument("--batch", type=int, default=8, help="renders per call group; 8 renders x 32 calls = 256 pictures per call")
    p.add_argument("--edm2", default=str(ps.EDM2_DIR))
    args = ap.parse_args(argv)
    cmd_lift(args)


if __name__ == "__main__":
    main()
