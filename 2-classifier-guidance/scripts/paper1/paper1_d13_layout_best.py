#!/usr/bin/env python3
"""Paper 1, D13: the layout input inside the best version (artifacts/notes/paper-1-investigation/review-experiment-designs.md,
section 'D13: the layout input inside the best version', design commit c0790918). Nothing here changes the design; this file is how
D13's tries are drawn, committed before any of them is drawn.

The sampler is D12's, unchanged in every setting (paper1_d12_autoguide.py, commit 2d924c69): D2's late-weight-0 sampler
(paper1_halved_look_undo.py --late-weight 0 around paper1_look_undo.py mode b442-look-undo-both: P1-ct's repair at step 14 and its
removal with look-ahead at step 18) with P1-dk's autoguidance (paper1_autoguide_look_undo.cmd_sample, placement a, weight 1.5, steps 23
to 31). Only the correction changes, by arm:

  d13       D11's trained network (paper1-d11-layout/interaction-final.pt) as a paper1_d11_layout.LayoutNet with a layout given on
            every call. A try's layout is paper1_d11_layout.layouts_for(k, seeds) with that try's seeds, which are the seeds this
            run draws from (try j is drawn from case seed + 1,000,000 j, as D12's tries): the rule is D11's, unchanged.
  p1cb      P1-cb's network (paper1-p1cb-control/interaction-final.pt, the start D11 was fine-tuned beside) loaded as D12 loads its
            correction (paper1_interaction.load_interaction), no layout: P1-cb in the same pipeline.
  identity  D12's own correction (the default checkpoint, paper1-methodA-joint4-w192-u48k-centre/interaction.pt) loaded as a
            LayoutNet (layout input at zero) with each case's layout given exactly as in d13. Must equal D12's try 0 byte for byte
            (paper1_d13_tries.py identity checks it).

How the layout reaches the network. paper1_halved_look_undo's load_correction builds every denoiser through
paper1_late_band.late_masked_denoiser(nets, model, k, n, 'halved', empty, log). For d13 and identity, paper1_interaction.load_interaction
is replaced, for this checkpoint only, by paper1_d11_layout.load_layout, and late_masked_denoiser is wrapped (before P1-dk's step
wrapper wraps it again) so that each denoiser it makes holds the layouts of the pictures it is called on (paper1_d11_layout.conditioned
around every call). A denoiser is made in two places:
  batch    paper1_best_sampler.cmd_sample, once per batch of 128 (fewer for the last): the batch's seeds (its local seeds_j), so
           the layout rows are layouts_for(k, seeds_j), row r for the batch's picture r.
  subset   paper1_look_undo.look_undo (and late_add, not run in this mode), for each round of tried removals at step 18: the
           pictures called are x[sub] (its local sub, read from its frame when the denoiser is made), so the layout rows are the
           batch's rows at sub. P1-ct's repair at step 14 and the look-ahead call the batch's denoiser on all of its pictures.
The row check, per call, recorded in layout-calls.jsonl and summed in summary.json (d13.layout_rows), required to be 0 mismatches:
  - a batch denoiser's first call is at step 0 on the starting noise: each row of x is matched bit for bit against
    paper1_sample.starting_noise(seeds_j); the matched seed must be the seed whose layout that row holds.
  - a subset denoiser's first call is the removed state x[sub] + (edit - D[sub]), equal bit for bit to the batch's x at that step
    wherever the edit leaves D unchanged: each row is matched to the batch row with the largest share of bit-equal values (the
    batch's x at step i is the batch denoiser's last first-evaluation call at step i, kept on the CPU); the matched row must be the row
    whose layout it holds. The best and second-best shares are recorded.
  - every later call of a denoiser is on the same pictures in the same order (the denoiser holds its rows); its length must equal
    the layout's (LayoutNet itself refuses a call of the wrong length).
A row that matches no seed or another case's row is a mismatch; the run writes its summary and then exits 1 if any call had one.

Usage (co3 python), the flags after 'sample' as paper1_look_undo.py sample takes them, without --checkpoint (set by the arm):
  python paper1_d13_layout_best.py --arm {d13,p1cb,identity} sample --run paper1-d13-tries-626/d13-try0-c1 \
      --mode b442-look-undo-both --split <split.json> --set evaluation --side touching --counts 1
"""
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
import paper1_autoguide_look_undo as pal  # noqa: E402
import paper1_d11_layout as pdl  # noqa: E402

ROOT = ps.PAPER1_ROOT
D2_WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0)   # paper1_d2_late_weight.WEIGHTS, set on phl exactly as D12 does
LATE_WEIGHT = "0"                          # D12: late weight 0
PLACEMENT, GUIDE_WEIGHT, GUIDE_STEPS = "a", 1.5, "23-31"   # D12: P1-dk's autoguidance
CHECKPOINTS = {"d13": ROOT / "paper1-d11-layout" / "interaction-final.pt",
               "p1cb": ROOT / "paper1-p1cb-control" / "interaction-final.pt",
               "identity": ROOT / "paper1-methodA-joint4-w192-u48k-centre" / "interaction.pt"}
LAYOUT_GIVEN = {"d13": True, "p1cb": False, "identity": True}
USAGE = ("usage: paper1_d13_layout_best.py --arm {d13,p1cb,identity} sample --mode b442-look-undo-both "
         "<paper1_look_undo.py sample flags, no --checkpoint>")

STATE = {"batch": None, "made": 0, "calls": [], "mismatches": 0, "scenes": {}, "loads": 0, "log": None,
         "subset_best_share_min": None, "subset_second_share_max": None}


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def caller():
    """The sampler frame that is making a denoiser: ('batch', locals of paper1_best_sampler.cmd_sample) or ('subset', locals of
    paper1_look_undo.look_undo or late_add). Anything else stops the run."""
    f = sys._getframe(2)
    while f is not None:
        name, file = f.f_code.co_name, Path(f.f_code.co_filename).name
        if file == "paper1_best_sampler.py" and name == "cmd_sample":
            return "batch", f.f_locals
        if file == "paper1_look_undo.py" and name in ("look_undo", "late_add"):
            return "subset", f.f_locals
        f = f.f_back
    raise SystemExit("D13: a denoiser was made outside paper1_best_sampler.cmd_sample and paper1_look_undo.look_undo")


def log_call(rec):
    STATE["calls"].append(rec)
    STATE["mismatches"] += rec["mismatches"]
    with open(STATE["log"], "a") as f:
        f.write(json.dumps(rec) + "\n")


def layout_maker(original):
    """paper1_late_band.late_masked_denoiser with each denoiser holding the layouts of the pictures it is called on (see the
    docstring)."""
    def make(nets_, model, k, n, mode, empty, log):
        inner = original(nets_, model, k, n, mode, empty, log)
        kind, loc = caller()
        if kind == "batch":
            seeds = [int(s) for s in loc["seeds_j"]]
            if len(seeds) != n:
                raise SystemExit(f"D13: {len(seeds)} batch seeds for a denoiser of {n} pictures")
            maps, names = pdl.layouts_for(k, seeds)
            STATE["batch"] = {"k": k, "seeds": seeds, "maps": maps.to(pi.DEV), "x_at_step": {}}
            STATE["scenes"].update({f"count-{k}/{s:06d}": nm for s, nm in zip(seeds, names)})
            rows = list(range(n))
        else:
            batch = STATE["batch"]
            if batch is None or batch["k"] != k or [int(s) for s in loc["seeds"]] != batch["seeds"]:
                raise SystemExit("D13: a subset denoiser was made for pictures outside the current batch")
            rows = [int(j) for j in loc["sub"]]
            if len(rows) != n:
                raise SystemExit(f"D13: subset of {len(rows)} rows for a denoiser of {n} pictures")
        batch = STATE["batch"]
        layout = batch["maps"][rows]
        ident = STATE["made"]
        STATE["made"] += 1
        state = {"first": True}

        def denoise(x, s, step, second=False):
            i = int(step)
            rec = {"denoiser": ident, "kind": kind, "count": k, "step": i, "second": bool(second), "pictures": len(x),
                   "layout_rows": len(layout)}
            if len(x) != len(layout):
                rec.update({"checked_by": "length", "mismatches": len(x)})
            elif state["first"]:
                state["first"] = False
                if kind == "batch":
                    x0, _ = ps.starting_noise(batch["seeds"])
                    x0 = x0.to(x.device, x.dtype)
                    found = []
                    for r in range(len(x)):
                        eq = (x[r][None] == x0).flatten(1).all(1).nonzero().flatten().tolist()
                        found.append(eq[0] if len(eq) == 1 else -1)
                    rec.update({"checked_by": "starting noise, bit-equal rows", "matched": sum(f >= 0 for f in found),
                                "mismatches": sum(f != r for r, f in enumerate(found))})
                else:
                    ref = batch["x_at_step"].get(i)
                    if ref is None:
                        rec.update({"checked_by": "batch state", "mismatches": len(x), "note": f"no batch x at step {i}"})
                    else:
                        best, second_share, bad = [], [], 0
                        xc = x.detach().cpu()
                        for r in range(len(x)):
                            share = (xc[r][None] == ref).flatten(1).float().mean(1)
                            top = torch.topk(share, min(2, len(share)))
                            j = int(top.indices[0])
                            best.append(float(top.values[0]))
                            second_share.append(float(top.values[1]) if len(top.values) > 1 else 0.0)
                            bad += int(j != rows[r])
                        rec.update({"checked_by": f"batch x at step {i}, largest share of bit-equal values",
                                    "best_share_min": round(min(best), 5), "second_share_max": round(max(second_share), 5),
                                    "mismatches": bad})
                        lo, hi = STATE["subset_best_share_min"], STATE["subset_second_share_max"]
                        STATE["subset_best_share_min"] = min(best) if lo is None else min(lo, min(best))
                        STATE["subset_second_share_max"] = max(second_share) if hi is None else max(hi, max(second_share))
            else:
                rec.update({"checked_by": "held rows, same length", "mismatches": 0})
            if kind == "batch" and not second:
                batch["x_at_step"][i] = x.detach().cpu().clone()     # on the CPU: 32 steps of the batch kept
            log_call(rec)
            with pdl.conditioned(model, layout):
                return inner(x, s, step, second)
        return denoise
    return make


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) < 4 or argv[0] != "--arm" or argv[1] not in CHECKPOINTS or argv[2] != "sample":
        raise SystemExit(USAGE)
    arm, rest = argv[1], argv[3:]
    if "--checkpoint" in rest or "--correction" in rest or "--correction-checkpoint" in rest:
        raise SystemExit("D13: the arm sets the correction; give no --checkpoint or --correction")
    if "--mode" not in rest or rest[rest.index("--mode") + 1] != "b442-look-undo-both":
        raise SystemExit("D13 runs D12's mode only: --mode b442-look-undo-both")
    checkpoint = CHECKPOINTS[arm]
    if not checkpoint.is_file():
        raise SystemExit(f"no checkpoint at {checkpoint}")
    run = rest[rest.index("--run") + 1]
    root = Path(rest[rest.index("--root") + 1]) if "--root" in rest else ROOT
    folder = root / run
    folder.mkdir(parents=True, exist_ok=True)
    STATE["log"] = folder / "layout-calls.jsonl"
    if STATE["log"].exists():
        raise SystemExit(f"{STATE['log']} exists; never overwrite")
    given = LAYOUT_GIVEN[arm]
    record = {}
    if given:
        original_load = pi.load_interaction

        def load_interaction(path):
            if Path(path).resolve() != checkpoint.resolve():
                return original_load(path)
            STATE["loads"] += 1
            net, rec = pdl.load_layout(path)
            record["layout_in_trained"] = rec["layout_in_trained"]
            return net, {k: v for k, v in rec.items() if k != "layout_in_trained"}
        pi.load_interaction = load_interaction
        plb.late_masked_denoiser = layout_maker(plb.late_masked_denoiser)
    phl.WEIGHTS = D2_WEIGHTS
    pal.cmd_sample(PLACEMENT, GUIDE_WEIGHT, ["--late-weight", LATE_WEIGHT, "sample", *rest, "--checkpoint", str(checkpoint)],
                   GUIDE_STEPS)
    path = folder / "summary.json"
    s = json.loads(path.read_text())
    if s.get("late_weight") != 0.0 or s.get("checkpoint") != str(checkpoint):
        raise SystemExit(f"{path}: late_weight {s.get('late_weight')}, checkpoint {s.get('checkpoint')}")
    s["autoguidance"]["wrapper"] = ("paper1_d13_layout_best.py (D13) around paper1_autoguide_look_undo.cmd_sample --guide-steps (P1-dk) "
                                    "around paper1_halved_look_undo.py --late-weight 0 (D2), D12's pipeline")
    calls = STATE["calls"]
    rows = None
    if given:
        if STATE["loads"] != 1 or record.get("layout_in_trained") is None:
            raise SystemExit(f"D13: the layout network was loaded {STATE['loads']} times")
        by = {}
        for c in calls:
            b = by.setdefault(c["checked_by"].split(",")[0], {"calls": 0, "pictures": 0, "mismatches": 0})
            b["calls"] += 1
            b["pictures"] += c["pictures"]
            b["mismatches"] += c["mismatches"]
        rows = {"rule": "per network call, the layout row of each picture must be that picture's case's (see paper1_d13_layout_best.py)",
                "calls": len(calls), "denoisers_made": STATE["made"],
                "batch_denoisers": len({c["denoiser"] for c in calls if c["kind"] == "batch"}),
                "subset_denoisers": len({c["denoiser"] for c in calls if c["kind"] == "subset"}),
                "subset_calls": sum(c["kind"] == "subset" for c in calls),
                "by_check": by, "mismatches": STATE["mismatches"],
                "subset_first_call_best_share_min": STATE["subset_best_share_min"],
                "subset_first_call_second_share_max": STATE["subset_second_share_max"],
                "log": str(STATE["log"])}
    s["d13"] = {"design": "review-experiment-designs.md, D13 (commit c0790918)", "arm": arm, "checkpoint": str(checkpoint),
                "checkpoint_sha256": sha(checkpoint), "layout": "given" if given else "none",
                "layout_in_trained": record.get("layout_in_trained"),
                "layout_rule": ("paper1_d11_layout.layouts_for(k, this run's seeds): a training scene of count k by a fixed shuffle; try j "
                                "is drawn from case seed + 1,000,000 j") if given else "no layout",
                "layout_scenes": STATE["scenes"] if given else None, "layout_rows": rows,
                "late_weight": 0.0, "placement": PLACEMENT, "guide_weight": GUIDE_WEIGHT, "guide_steps": GUIDE_STEPS,
                "halved_weights_widened_to": list(D2_WEIGHTS), "argv": argv}
    path.write_text(json.dumps(s, indent=1) + "\n")
    print(json.dumps({"arm": arm, "layout_rows": None if rows is None else {k: v for k, v in rows.items() if k != "by_check"}}),
          flush=True)
    if given and STATE["mismatches"]:
        raise SystemExit(f"D13: {STATE['mismatches']} layout row mismatches; see {STATE['log']}")


if __name__ == "__main__":
    main()
