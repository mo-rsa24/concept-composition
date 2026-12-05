#!/usr/bin/env python3
"""Paper 1, P1-di (supervisor page, 2026-12-05 03:55 UTC, entry 'P1-di registered (owner's choice): autoguidance for our experts
under P1-cz'; bar and prediction there): P1-cz's sampler with EDM2's autoguidance on each expert.

P1-cz is paper1_halved_look_undo.py --late-weight 0.5 wrapping paper1_look_undo.py mode b442-look-undo-both (commit 6db97342).
This file changes nothing in it. Each expert's guess d (red, blue, the empty-scene model) becomes

    g + w (d - g) = torch.lerp(g, d, w)

with g that expert's guide (the same expert retrained with its own recipe and data, stopped at 250 kimg, 0.100 EMA:
paper1-p1di-guide-<red|blue|empty>/network-snapshot-0000250-0.100.pkl, trained by p1di_guide.sbatch) evaluated at the same input,
noise level and count label. torch.lerp is the form the joint model's tuned setting used (EXP-F-05, exp_f05_rival_tuning.py).
The guide is evaluated everywhere its expert is: P1-cz evaluates the experts only through the `nets` list paper1_sample.load_three
returns (paper1_best_sampler.cmd_sample loads it once and every denoiser the run makes reads it), so both Heun evaluations of every
step, the step-14 repair's look-ahead preview and its re-evaluation, P1-ct's step-18 preview, each tried removal's re-evaluation and
look-ahead, and the commit re-evaluation all use the same rule.

Two placements (--placement):
  a   guided guesses everywhere: load_three returns each expert wrapped as lerp(guide, expert, w), so the plain sum and both
      applications of the centre-head correction read the guided guesses.
  b   guided in the plain sum only: paper1_late_band.late_masked_denoiser (the halved mode P1-cz runs) is replaced by the same lines
      with one change, the plain sum that the correction is added to is the guided one; the correction reads the unguided guesses
      in both applications exactly as P1-cz does:
          delta1 = delta(x, sigma, k, D_red, D_blue, D_empty)                      unguided, as P1-cz
          c2     = delta(x, sigma, k, D_red + h, D_blue + h, D_empty)              h = (plain + delta1 - plain) / 2, unguided
          D      = (G_red + G_blue - G_empty) + delta1 + c2 * m                    G = lerp(guide, expert, w); m 0.5 on steps 16-31
      At w = 1 the guided sum equals the unguided one bit for bit (torch.lerp at weight 1 returns its end point), so D is P1-cz's.

Identity: --guide-weight 1 runs the guided code path (guides loaded and evaluated) and must give P1-cz's 384 screen rows
(paper1-p1cz-screen/rows) byte for byte, at both placements; launch_p1di.sh checks it with paper1_look_undo.py same-bytes.

Compute: network calls per picture = evaluations per picture x 8 (3 experts, 3 guides, 2 applications of the correction), against
P1-cz's x 5; written into the run's summary.json beside P1-cz's own figure.

Subcommands:
  --placement {a,b} --guide-weight W --late-weight 0.5 sample <paper1_look_undo.py sample flags>
  choose --run <run> --learned-read <count-read.json> --grid-root <folder> --p1cz <P1-cz on the same 33 cases>
      the registered rule on the 33 check cases (see cmd_choose); writes <run>/choice.json

Usage (co3 python):
  python paper1_autoguide_look_undo.py --placement a --guide-weight 1.5 --late-weight 0.5 sample --run paper1-p1di-screen/rows \
      --mode b442-look-undo-both --split <split.json> --set tuning --side touching --counts 1,2,3 --limit 128
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paper1_sample as ps  # noqa: E402
import paper1_interaction as pi  # noqa: E402
import paper1_late_band as plb  # noqa: E402
import paper1_halved_look_undo as phl  # noqa: E402

GUIDE_DIR = ps.PAPER1_ROOT
GUIDES = {w: GUIDE_DIR / f"paper1-p1di-guide-{w}" / "network-snapshot-0000250-0.100.pkl" for w in ("red", "blue", "empty")}
WEIGHTS = (1.0, 1.5, 2.0)                 # 1 is the identity; 1.5 and 2 the registered grid
PLACEMENTS = ("a", "b")
CALLS_PER_EVALUATION = 8                  # 3 experts + 3 guides + 2 applications of the correction
P1CZ_CALLS_PER_EVALUATION = 5
CHECK_CASES = 33
CONTACT_SLACK = 10                        # F-05's eligibility: contact at most this many below the unguided default's
RULE = ("F-05's rule (exp_f05_rival_tuning.py cmd_read) on the 33 check cases: among settings whose contact (pixel rule) is at most "
        f"{CONTACT_SLACK} below the unguided default's (P1-cz on the same 33 cases), the most counts right by the learned counter; ties "
        "by more contact, then by fewer network calls, which are equal for every guided setting, so the last tie goes to the smaller w. "
        "If no setting of a placement is eligible, the rule is applied to both and the file says so. Step 1: w from {1.5, 2} per "
        "placement. Step 2: the placement, by the same rule between the two placements at their chosen w; a tie on everything goes to "
        "placement a (EDM2's own form, every guess guided).")
USAGE = ("usage: paper1_autoguide_look_undo.py --placement {a,b} --guide-weight {1,1.5,2} --late-weight 0.5 sample "
         "--mode b442-look-undo-both <paper1_look_undo.py sample flags>\n"
         "       paper1_autoguide_look_undo.py choose --run <run> --learned-read <json> --grid-root <folder> --p1cz <folder>")


class Guided:
    """An expert whose guess is lerp(guide's guess, expert's guess, w) at the same input, noise level and label."""

    def __init__(self, main, guide, w):
        self.main, self.guide, self.w = main, guide, w

    def __call__(self, x, sigma, labels):
        d = self.main(x, sigma, labels)
        g = self.guide(x, sigma, labels)
        return torch.lerp(g.to(d.dtype), d, self.w)


def guided_sum_denoiser(guides, w):
    """Placement b: paper1_late_band.late_masked_denoiser's lines for the halved mode, with the guided plain sum."""
    def make(nets_, model, k, n, mode, empty, log):
        if mode != "halved":
            raise SystemExit("placement b is written for P1-cz's halved mode only")
        if getattr(model, "two_count", False) or getattr(model, "inputs", "experts") != "experts":
            raise SystemExit("P1-di runs the one-count centre-head correction with expert inputs only")
        labels = ps.one_hot(k, n)
        count = torch.full((n,), k, device=pi.DEV)
        scale = 1.0
        log.append({"first": {}, "second": {}, "all": {}})

        def denoise(x, s, step, second=False):
            sv = s.expand(len(x))
            d_r, d_b, d_e = pi.expert_guesses(nets_, x, sv, labels, None)
            g_r, g_b, g_e = pi.expert_guesses(guides, x, sv, labels, None)
            q_r, q_b, q_e = (torch.lerp(g.to(d.dtype), d, w) for g, d in ((g_r, d_r), (g_b, d_b), (g_e, d_e)))
            delta1 = model(x, sv, count, d_r, d_b, d_e)
            d_u = pi.combined(d_r, d_b, d_e, delta1, scale)
            plain = pi.combined(d_r, d_b, d_e)
            half = (d_u - plain) / 2
            c2 = scale * model(x, sv, count, d_r + half, d_b + half, d_e)
            d = pi.combined(q_r, q_b, q_e, delta1, scale)
            if int(step) in plb.LATE:
                c2 = c2 * plb.HALF
            return d + c2
        return denoise
    return make


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def cmd_sample(placement, w, rest):
    """rest: --late-weight 0.5 sample ... (paper1_halved_look_undo.py's own arguments)."""
    for p in GUIDES.values():
        if not p.is_file():
            raise SystemExit(f"no guide at {p}; train it with p1di_guide.sbatch first")
    original_load = ps.load_three
    state = {}

    def load_three(args):
        nets, encoder = original_load(args)
        guides = [ps.load_net(GUIDES[c])[0] for c in ("red", "blue", "empty")]
        state["guides"] = guides
        if placement == "a":
            return [Guided(m, g, w) for m, g in zip(nets, guides)], encoder
        plb.late_masked_denoiser = guided_sum_denoiser(guides, w)
        return nets, encoder

    ps.load_three = load_three
    phl.main(rest)

    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--run", required=True)
    ap.add_argument("--root", default=str(ps.PAPER1_ROOT))
    known, _ = ap.parse_known_args(rest[3:])
    folder = Path(known.root) / known.run
    s = json.loads((folder / "summary.json").read_text())
    ev = s.get("evaluations_per_picture")
    s.update({"autoguidance": {
        "rule": "each expert's guess d becomes torch.lerp(g, d, w) = g + w (d - g), g its guide's guess at the same input, noise "
                "level and label, everywhere the expert is evaluated",
        "placement": placement,
        "placement_rule": {"a": "guided guesses everywhere: the plain sum and both applications of the correction",
                           "b": "guided in the plain sum only; both applications of the correction read the unguided guesses"}[placement],
        "guide_weight": w, "guides": {c: str(p) for c, p in GUIDES.items()}, "guides_sha256": {c: sha(p) for c, p in GUIDES.items()},
        "wrapper": "paper1_autoguide_look_undo.py (P1-di) around paper1_halved_look_undo.py --late-weight 0.5 (P1-cz)"},
        "network_calls_per_evaluation": CALLS_PER_EVALUATION,
        "network_calls_per_picture": None if ev is None else round(ev * CALLS_PER_EVALUATION, 2),
        "p1cz_network_calls_per_picture_at_these_evaluations": None if ev is None else round(ev * P1CZ_CALLS_PER_EVALUATION, 2)})
    (folder / "summary.json").write_text(json.dumps(s, indent=1) + "\n")
    print(json.dumps({k: s[k] for k in ("network_calls_per_evaluation", "network_calls_per_picture")}), flush=True)


def cmd_choose(argv):
    """The rule registered for P1-di ('w in {1.5, 2} by placement, chosen on the 33 check cases by the rule F-05 used (most counts
    right, ties by contact)'), written here before any guided picture exists. F-05's rule in full (exp_f05_rival_tuning.py
    cmd_read): among settings whose contact is at most 10 below the unguided default's, the most counts right by the learned
    counter; ties by more contact (pixel rule), then by fewer network calls. Here the unguided default is P1-cz on the same 33
    cases; network calls are equal for every guided setting, so the last tie goes to the smaller w (the smaller departure from
    P1-cz). If no setting of a placement is eligible, the rule is applied to both of its settings and the file says so.
      1. per placement: w_a from {1.5, 2} at placement a, w_b at placement b
      2. the placement: the same rule between (a, w_a) and (b, w_b); a tie on everything goes to placement a (EDM2's own form,
         every guess guided)."""
    import paper1_improved_sampler as pis
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--root", default=str(ps.PAPER1_ROOT))
    ap.add_argument("--learned-read", required=True)
    ap.add_argument("--grid-root", required=True)
    ap.add_argument("--p1cz", required=True)
    a = ap.parse_args(argv)
    target = Path(a.root) / a.run / "choice.json"
    if target.exists():
        raise SystemExit(f"{target} exists; refusing to overwrite")
    read = json.loads(Path(a.learned_read).read_text())

    def tally(key):
        if key not in read:
            raise SystemExit(f"{key} is not in {a.learned_read}")
        cases = pis.rows_by_case(read[key])
        fails = {"too few": 0, "too many": 0, "wrong split": 0}
        for (k, _), r in cases.items():
            f = pis.failure(r, k)
            if f != "right":
                fails[f] += 1
        pooled = read[key]["pooled"]
        if len(cases) != CHECK_CASES:
            raise SystemExit(f"{key}: {len(cases)} cases read, the rule is stated on {CHECK_CASES}")
        return {"folder": key, "cases": len(cases), "counts_right": pooled["counts_right"], "contact": pooled["contact"],
                "too_few": fails["too few"], "too_many": fails["too many"], "wrong_split": fails["wrong split"]}
    base = tally(a.p1cz)
    floor = base["contact"] - CONTACT_SLACK
    key = lambda g: (-g["counts_right"], -g["contact"], g["w"])  # noqa: E731
    grid, per_placement = [], {}
    for p in PLACEMENTS:
        cands = []
        for w in (1.5, 2.0):
            g = {"placement": p, "w": w, **tally(f"{a.grid_root}/{p}-w{w:g}")}
            g["eligible"] = g["contact"] >= floor
            cands.append(g)
            grid.append(g)
        pool = [g for g in cands if g["eligible"]]
        per_placement[p] = {"chosen_w": sorted(pool or cands, key=key)[0]["w"], "none_eligible": not pool}
    finals = [next(g for g in grid if g["placement"] == p and g["w"] == per_placement[p]["chosen_w"]) for p in PLACEMENTS]
    pool = [g for g in finals if g["eligible"]] or finals
    chosen = sorted(pool, key=lambda g: (-g["counts_right"], -g["contact"], PLACEMENTS.index(g["placement"])))[0]
    other = next(g for g in finals if g is not chosen)
    out = {"experiment": "P1-di, autoguidance for the experts under P1-cz",
           "cases": "check set, touching, first 11 per asked count (33), the cases P1-cl, P1-co and P1-cp used",
           "rule": RULE,
           "p1cz_on_these_cases": base, "contact_floor": floor, "grid": grid, "per_placement": per_placement,
           "chosen": {"placement": chosen["placement"], "w": chosen["w"]},
           "extra": {"placement": other["placement"], "w": other["w"],
                     "note": "the other placement at its own chosen w, screened beside the chosen setting and labelled extra"}}
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: out[k] for k in ("per_placement", "chosen", "extra")}), flush=True)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["choose"]:
        return cmd_choose(argv[1:])
    if len(argv) < 6 or argv[0] != "--placement" or argv[2] != "--guide-weight" or argv[4] != "--late-weight":
        raise SystemExit(USAGE)
    placement, w, rest = argv[1], float(argv[3]), argv[4:]
    if placement not in PLACEMENTS:
        raise SystemExit(f"--placement is a or b; got {placement}")
    if w not in WEIGHTS:
        raise SystemExit(f"--guide-weight is 1 (identity), 1.5 or 2; got {argv[3]}")
    if rest[1] != "0.5" or rest[2] != "sample":
        raise SystemExit("P1-di runs under P1-cz only: --late-weight 0.5 sample ...")
    cmd_sample(placement, w, rest)


if __name__ == "__main__":
    main()
