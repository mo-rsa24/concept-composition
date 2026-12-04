#!/usr/bin/env python3
"""Paper 1, P1-co (CT5c) and P1-cp (CT1b) (supervisor page, entry 'three new angles on the closed count ideas', 2026-12-04 06:52
UTC; bars, w grid and selection rule there, unchanged here). B442's sampler (the centre-head correction applied twice per
evaluation, layout repair at step 14 held 8 steps, the blob counter's plan, single try) with each colour expert's own count term
amplified inside a mask:

  D_c  ->  D_c(k_c) + w * m_c * (D_c(k_c) - D_c(k_c + 1))        c = red, blue; k_c the asked count (both colours told k)

a push away from one object more. D_c(k_c + 1) is the same frozen expert called at the same x and sigma with the next count label.

Where the replacement enters. B442's denoiser (paper1_interaction.interaction_denoiser, applications 2, delta_scale 1, no count
guidance) computes, per evaluation,

  d1 = (D_red + D_blue - D_empty) + delta(x, sigma, k, D_red, D_blue, D_empty)               pass 1, the pass-1 guess
  D  = d1 + delta(x, sigma, k, D_red + (d1 - plain) / 2, D_blue + (d1 - plain) / 2, D_empty)  pass 2

The replacement is made in the two expert terms of the composition's plain sum D_red + D_blue - D_empty and nowhere else: the
correction delta is still given the experts' own outputs at k (its inputs in both passes are B442's), so the sampler's D becomes

  D' = D + sum over colours c whose term is not skipped of  w * m_c * (D_c(k) - D_c(k + 1))

added after pass 2, red's term first, then blue's. Replacing D_c in delta's inputs as well is not done: P1-co's mask is taken from
the pass-1 guess, which delta computes from the D_c it is given, so the mask would depend on itself.

Which evaluations: every call of the denoiser whose sampler step is in the window: both Heun evaluations of step i (the second is
called with i, as in paper1_best_sampler.best_heun, so it acts at sigma_(i+1)), the repair's re-evaluation at step 14 after the
edit, and the repair's look-ahead preview evaluations at their own steps (from step 14 with 4 preview steps: steps 18, 23 and 28;
step 14's own D is reused there). So P1-co (steps 0 to 21) pushes the step-18 preview evaluation and not the 23 and 28 ones;
P1-cp (steps 6 to 14) pushes none of the preview evaluations, while the step-14 D the preview starts from carries the push.

Masks (one value per pixel, shared by the 3 channels, recomputed at every evaluation):
  co  m_c = colour c's region in that evaluation's pass-1 guess d1 (B442's, before any push): d1 decoded to 0 to 1 as
      paper1_late_band decodes it ((d1 * 127.5 + 128) / 255, clamped, channels last, on the CPU), red and blue pixels by
      paper1_sample.colour_masks against the mean empty scene, grown by 3 pixels in every direction (7 by 7 max pool). Steps 0 to 21.
  cp  m_c = pixels where the channel-summed |D_c(k) - D_c(k + 1)| is above its 90th percentile over that picture's 4,096 pixels
      (torch.quantile, linear interpolation; strictly above), grown by 3 pixels the same way. Steps 6 to 14.

Skips: a colour's term is skipped when its expert has no count label k_c + 1 (the experts' label_dim is read from the loaded
networks; with label_dim 3 the labels are counts 1 to 3, so every count-3 case skips both colours and its pictures are B442's).
A skipped term costs no expert call. push.json counts the skips.

At w = 0 the path is the same (both next-count expert calls are made, the masks built) and the push is multiplied by 0, so the
pictures must equal B442's screen rows (paper1-p1ah-screen-b442/rows) byte for byte (subcommand identical).

Outputs in <root>/<run>/ besides paper1_best_sampler's: push.json (experiment, w, rule, label range, skipped terms, extra expert
calls per picture, mean mask area per sampler step and colour: main path's first evaluation, its second, preview evaluations, all).
The main path's first evaluation at step 14 includes the repair's re-evaluation where a repair was made.

Usage:
  python paper1_expert_count_push.py --experiment co --w 1 sample --run paper1-p1co-screen/tune/w-1 --split <split.json> \
      --set check --side touching --counts 1,2,3 --limit 11
  python paper1_expert_count_push.py --experiment co --w-from <choice.json> sample --run paper1-p1co-screen/rows ...
  python paper1_expert_count_push.py identical --a <folder> --b <folder> --run paper1-p1co-screen/identity-same --expect 384
  python paper1_expert_count_push.py choose --experiment co --run paper1-p1co-screen/tune --learned-read <count-read.json> \
      --grid 0.5,1,2,4 --grid-root <folder holding w-<v>/>
"""
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paper1_sample as ps  # noqa: E402
import paper1_interaction as pi  # noqa: E402
import paper1_layout_repair as lr  # noqa: E402
import paper1_best_sampler as pbs  # noqa: E402

EXPERIMENTS = {
    "co": {"name": "P1-co (CT5c)", "steps": range(0, 22),
           "mask": "colour c's region in the evaluation's pass-1 guess (paper1_sample.colour_masks against the mean empty scene), "
                   "grown by 3 pixels"},
    "cp": {"name": "P1-cp (CT1b)", "steps": range(6, 15),
           "mask": "pixels where the channel-summed |D_c(k) - D_c(k + 1)| is above its 90th percentile in that picture, grown by "
                   "3 pixels"},
}
GROW_PIXELS = 3
PERCENTILE = 0.9
GRID = (0.5, 1.0, 2.0, 4.0)
# The registered selection rule (supervisor page, P1-co): w allowed if too few at most 5 and contact at least 29 on the 33 check
# cases (learned read); the allowed w with most counts right, ties to the smaller w; none allowed stops the screen.
MAX_TOO_FEW = 5
MIN_CONTACT = 29
CHECK_CASES = 33
USAGE = ("usage: paper1_expert_count_push.py --experiment {co,cp} (--w W | --w-from choice.json) sample <paper1_best_sampler.py "
         "sample flags>\n"
         "       paper1_expert_count_push.py identical --a <folder> --b <folder> --run <run> --expect <pictures>\n"
         "       paper1_expert_count_push.py choose --experiment {co,cp} --run <run> --learned-read <json> --grid 0.5,1,2,4 "
         "--grid-root <folder>")


def rule_text(exp, w):
    e = EXPERIMENTS[exp]
    return (f"{e['name']}: on sampler steps {e['steps'].start} to {e['steps'].stop - 1}, D' = D + sum_c w m_c (D_c(k) - D_c(k+1)), "
            f"w = {w}, D B442's twice-applied denoiser output, the push entering only the plain sum's expert terms (delta's inputs "
            f"unchanged); m_c = {e['mask']}; a colour whose expert has no label k+1 is skipped")


def grow(m):
    """(n, 64, 64) bool -> (n, 1, 64, 64) float, grown by GROW_PIXELS in every direction (square)."""
    return (F.max_pool2d(m.float()[:, None], 2 * GROW_PIXELS + 1, 1, GROW_PIXELS) > 0).float()


def colour_region_masks(d1, empty):
    """P1-co: the red and blue regions of the pass-1 guess d1 (n, 3, 64, 64; -1 to 1), grown, on d1's device."""
    img = ((d1.detach().float() * 127.5 + 128) / 255).clamp(0, 1).permute(0, 2, 3, 1).cpu()
    red, blue = ps.colour_masks(img, empty)
    return grow(red).to(d1.device), grow(blue).to(d1.device)


def peak_mask(diff):
    """P1-cp: pixels whose channel-summed |diff| is above its per-picture 90th percentile, grown."""
    a = diff.abs().sum(1)
    q = torch.quantile(a.flatten(1), PERCENTILE, dim=1)
    return grow(a > q[:, None, None])


def pushed_denoiser(nets, model, k, n, exp, w, empty, state):
    """B442's twice-per-evaluation denoiser plus the masked count push on the experiment's steps (see the docstring)."""
    if getattr(model, "two_count", False) or getattr(model, "inputs", "experts") != "experts":
        raise SystemExit("P1-co and P1-cp run the one-count centre-head correction with expert inputs only")
    red, blue, _ = nets
    labels = ps.one_hot(k, n)
    count = torch.full((n,), k, device=pi.DEV)
    scale = 1.0
    window = EXPERIMENTS[exp]["steps"]
    has = {"red": k + 1 <= int(red.label_dim), "blue": k + 1 <= int(blue.label_dim)}
    nxt = {c: F.one_hot(torch.full((n,), k, device=pi.DEV), int(net.label_dim)).float()
           for c, net in (("red", red), ("blue", blue)) if has[c]}
    for c in ("red", "blue"):
        if not has[c]:
            state["skipped_cases"][c] += n
    state["cases"] += n

    def denoise(x, s, step, second=False):
        sv = s.expand(len(x))
        d_r, d_b, d_e = pi.expert_guesses(nets, x, sv, labels, None)
        d1 = pi.combined(d_r, d_b, d_e, model(x, sv, count, d_r, d_b, d_e), scale)
        plain = pi.combined(d_r, d_b, d_e)
        half = (d1 - plain) / 2
        d = d1 + scale * model(x, sv, count, d_r + half, d_b + half, d_e)
        i = int(step)
        if i not in window:
            return d
        kind = "preview" if state["in_preview"] else ("second" if second else "first")
        regions = colour_region_masks(d1, empty) if exp == "co" and any(has.values()) else None
        for ci, (c, net, dc) in enumerate((("red", red, d_r), ("blue", blue, d_b))):
            if not has[c]:
                state["skipped_terms"][c] += len(x)
                continue
            dn = net(x, sv, nxt[c])
            state["extra_expert_calls"] += len(x)
            diff = dc.float() - dn.float()
            m = regions[ci] if exp == "co" else peak_mask(diff).to(d.device)
            area = float(m.flatten(1).mean(1).sum())
            for kk in (kind, "all"):
                a, cnt = state["area"][c][kk].get(i, (0.0, 0))
                state["area"][c][kk][i] = (a + area, cnt + len(x))
            d = d + w * m * diff
        return d
    return denoise


def write_push(folder, exp, w, state, label_dims):
    window = EXPERIMENTS[exp]["steps"]
    cases = state["cases"]
    out = {"experiment": EXPERIMENTS[exp]["name"], "w": w, "rule": rule_text(exp, w), "steps": [window.start, window.stop - 1],
           "label_dim": label_dims, "label_range": {c: [1, d] for c, d in label_dims.items()},
           "cases": cases,
           "skipped_cases_per_colour": state["skipped_cases"],
           "skipped_terms_per_colour": state["skipped_terms"],
           "skipped_terms_note": "skipped_cases: cases whose colour has no label k+1 (every evaluation in the window skips that "
                                 "colour's term); skipped_terms: picture-evaluations in the window with that colour's term skipped",
           "extra_expert_calls": state["extra_expert_calls"],
           "extra_expert_calls_per_picture": round(state["extra_expert_calls"] / max(1, cases), 3),
           "mean_mask_area": {}}
    for c in ("red", "blue"):
        rows = {}
        for i in window:
            row = {}
            for kind in ("first", "second", "preview", "all"):
                a, cnt = state["area"][c][kind].get(i, (0.0, 0))
                row[f"mean_area_{kind}"] = round(a / cnt, 5) if cnt else None
                row[f"picture_evaluations_{kind}"] = cnt
            rows[str(i)] = row
        out["mean_mask_area"][c] = rows
    out["mean_mask_area_note"] = ("share of the 64 by 64 picture inside m_c, averaged over picture-evaluations with that colour's "
                                  "term not skipped; first: the main path's first Heun evaluation (at step 14 also the repair's "
                                  "re-evaluation), second: its second, preview: the repair's look-ahead evaluations, all: every one")
    (folder / "push.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({c: {s: r["mean_area_first"] for s, r in out["mean_mask_area"][c].items()} for c in ("red", "blue")}),
          flush=True)
    print(json.dumps({"skipped_cases": state["skipped_cases"], "extra_expert_calls_per_picture":
                      out["extra_expert_calls_per_picture"]}), flush=True)


def cmd_identical(argv):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--expect", type=int, required=True)
    ap.add_argument("--root", default=str(pbs.ROOT))
    a = ap.parse_args(argv)
    pbs.main(["same", "--a", a.a, "--b", a.b, "--counts", "1,2,3", "--run", a.run, "--root", a.root])
    tot = json.loads((Path(a.root) / a.run / "same.json").read_text())["total"]
    if not (tot["pictures"] == a.expect and tot["identical"] == a.expect):
        raise SystemExit(f"IDENTITY FAILED: {tot['identical']} of {tot['pictures']} identical, expected {a.expect}")
    print(f"identity holds: {tot['identical']} of {a.expect} pictures identical", flush=True)


def cmd_choose(argv):
    """The registered rule on the learned read of the 33 check cases; writes <run>/choice.json. chosen_w null when no w is allowed
    (the screen then refuses to run)."""
    import argparse
    import paper1_improved_sampler as pis
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment", choices=sorted(EXPERIMENTS), required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--root", default=str(pbs.ROOT))
    ap.add_argument("--learned-read", required=True)
    ap.add_argument("--grid", default=",".join(f"{v:g}" for v in GRID))
    ap.add_argument("--grid-root", required=True)
    ap.add_argument("--b442", help="B442 on the same check cases, read beside the grid (not used by the rule)")
    a = ap.parse_args(argv)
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
        return {"folder": key, "cases": len(cases), "counts_right": pooled["counts_right"], "contact": pooled["contact"],
                "too_few": fails["too few"], "too_many": fails["too many"], "wrong_split": fails["wrong split"]}
    grid = []
    for v in a.grid.split(","):
        g = {"w": float(v), **tally(f"{a.grid_root}/w-{v}")}
        if g["cases"] != CHECK_CASES:
            raise SystemExit(f"w = {v}: {g['cases']} cases read, the rule is stated on {CHECK_CASES}")
        g["allowed"] = g["too_few"] <= MAX_TOO_FEW and g["contact"] >= MIN_CONTACT
        push = Path(g["folder"]) / "push.json"
        if push.exists():
            p = json.loads(push.read_text())
            g["skipped_cases_per_colour"] = p["skipped_cases_per_colour"]
        grid.append(g)
    allowed = [g for g in grid if g["allowed"]]
    chosen = sorted(allowed, key=lambda g: (-g["counts_right"], g["w"]))[0]["w"] if allowed else None
    out = {"experiment": EXPERIMENTS[a.experiment]["name"],
           "rule": f"w allowed if too few (learned read) at most {MAX_TOO_FEW} and contact (learned read, pixel) at least "
                   f"{MIN_CONTACT} on the {CHECK_CASES} check cases; the allowed w with most counts right, ties to the smaller w; "
                   "none allowed stops the screen",
           "cases": "check set, touching, first 11 per asked count (33), the cases P1-cl used",
           "b442": tally(a.b442) if a.b442 else None, "grid": grid, "condition_met": bool(allowed), "chosen_w": chosen}
    folder = Path(a.root) / a.run
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "choice.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1), flush=True)
    if chosen is None:
        print("no w allowed on the check cases; chosen_w is null and the screen does not run", flush=True)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["identical"]:
        return cmd_identical(argv[1:])
    if argv[:1] == ["choose"]:
        return cmd_choose(argv[1:])
    if len(argv) < 5 or argv[0] != "--experiment" or argv[1] not in EXPERIMENTS or argv[2] not in ("--w", "--w-from") \
            or argv[4] != "sample":
        raise SystemExit(USAGE)
    exp, rest = argv[1], argv[4:]
    if argv[2] == "--w":
        w = float(argv[3])
    else:
        choice = json.loads(Path(argv[3]).read_text())
        if choice.get("chosen_w") is None:
            raise SystemExit(f"{argv[3]} chose no w; the screen does not run")
        if EXPERIMENTS[exp]["name"] != choice.get("experiment"):
            raise SystemExit(f"{argv[3]} is {choice.get('experiment')}'s choice, not {EXPERIMENTS[exp]['name']}'s")
        w = float(choice["chosen_w"])
    if w < 0:
        raise SystemExit("w is 0 or more")
    state = {"cases": 0, "in_preview": False, "extra_expert_calls": 0, "skipped_cases": {"red": 0, "blue": 0},
             "skipped_terms": {"red": 0, "blue": 0},
             "area": {c: {kk: {} for kk in ("first", "second", "preview", "all")} for c in ("red", "blue")}}
    seen = {}

    def load_correction(args, nets):
        if args.correction != "centre":
            raise SystemExit("P1-co and P1-cp push inside B442's centre-head composition only (--correction centre)")
        if lr.APPLICATIONS != 2:
            raise SystemExit(f"written for B442's two applications; paper1_layout_repair.APPLICATIONS is {lr.APPLICATIONS}")
        model, rec = pi.load_interaction(args.checkpoint)
        empty = ps.load_mean_empty(args.mean_empty)
        seen["folder"] = Path(args.root) / args.run
        seen["label_dim"] = {"red": int(nets[0].label_dim), "blue": int(nets[1].label_dim)}
        print(f"experts' count labels: red 1 to {seen['label_dim']['red']}, blue 1 to {seen['label_dim']['blue']}", flush=True)
        return (lambda k, n: pushed_denoiser(nets, model, k, n, exp, w, empty, state)), \
            {"correction": "centre", "checkpoint": str(args.checkpoint), "checkpoint_update": rec.get("update"),
             "count_push": EXPERIMENTS[exp]["name"], "count_push_w": w, "count_push_rule": rule_text(exp, w)}

    original_look_ahead = lr.look_ahead

    def look_ahead(*a, **kw):
        state["in_preview"] = True
        try:
            return original_look_ahead(*a, **kw)
        finally:
            state["in_preview"] = False

    pbs.load_correction = load_correction
    lr.look_ahead = look_ahead
    try:
        pbs.main(rest)
    finally:
        lr.look_ahead = original_look_ahead
    write_push(seen["folder"], exp, w, state, seen["label_dim"])


if __name__ == "__main__":
    main()
