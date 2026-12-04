#!/usr/bin/env python3
"""Paper 1, P1-cz (QI15; supervisor page, 2026-12-04 14:05 UTC, entry 'the owner asked whether we can beat P1-ct'; bar there):
P1-ct's sampler (paper1_look_undo.py --mode b442-look-undo-both, commit c2a4ffff) with P1-cm's halved late pass (paper1_late_band.py
--mode halved, commit 4aeab4eb): the second application of the centre-head correction at weight 0.5 on sampler steps 16 to 31.

How: this file changes nothing in either. It does what paper1_late_band.py main does for the halved mode (swap
paper1_best_sampler.load_correction for one returning paper1_late_band.late_masked_denoiser in mode 'halved'), then hands the
remaining arguments to paper1_look_undo.main. paper1_look_undo.cmd_sample reads pbs.load_correction when it runs, so the denoiser
factory it wraps and stores as CN["make"] is the halved one. The halved correction is therefore used everywhere the sampler
evaluates the denoiser, each at its own sampler step, as the halved mode applies it in B442:
  - both Heun evaluations of every main-path step (the second is called with the step's own index i);
  - the step-14 repair's 4-step look-ahead preview (its evaluations at steps 15 to 17 fall in 16 to 31 where they reach it) and
    the re-evaluation after the step-14 edit;
  - P1-ct's step-18 preview, each tried removal's re-evaluation at the removed state, and each removal's 4-step look-ahead;
  - the commit re-evaluation after the kept removals.
Because the step-14 preview reaches steps 16 and 17, P1-cz's step-14 plans may differ from B442's; they must equal P1-cm's halved
arm's (same B442 planner, same halved correction), which `step14-check` verifies.

--late-weight sets paper1_late_band.HALF, the one number the halved mode multiplies the second application's contribution by on
steps 16 to 31 (D = d1 + c2 * w). 0.5 is P1-cz. 1 is the identity: the same code path with the multiplication by 1 must give
P1-ct's 384 screen rows (paper1-p1ct-screen/rows) byte for byte.

Usage (co3 python):
  python paper1_halved_look_undo.py --late-weight 0.5 sample --run paper1-p1cz-screen/rows --mode b442-look-undo-both \
      --split <split.json> --set tuning --side touching --counts 1,2,3 --limit 128
  python paper1_halved_look_undo.py step14-check --a <P1-cz rows> --b <P1-cm halved rows> --run paper1-p1cz-screen/step14-check
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paper1_sample as ps  # noqa: E402
import paper1_interaction as pi  # noqa: E402
import paper1_layout_repair as lr  # noqa: E402
import paper1_best_sampler as pbs  # noqa: E402
import paper1_late_band as plb  # noqa: E402
import paper1_look_undo as plu  # noqa: E402

WEIGHTS = (0.5, 1.0)
USAGE = ("usage: paper1_halved_look_undo.py --late-weight {0.5,1} sample --mode b442-look-undo-both <paper1_look_undo.py sample flags>\n"
         "       paper1_halved_look_undo.py step14-check --a <rows> --b <rows> --run <run>")


def cmd_step14_check(argv):
    """Every case's first repair record (step 14) in --a's repairs.jsonl against --b's; writes step14-check.json and exits
    non-zero on any difference."""
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--root", default=str(ps.PAPER1_ROOT))
    a = ap.parse_args(argv)
    load = lambda f: {(r["count"], r["seed"]): r for r in map(json.loads, (Path(f) / "repairs.jsonl").read_text().splitlines())}  # noqa: E731
    ra, rb = load(a.a), load(a.b)
    differ = [list(key) for key, r in ra.items() if key not in rb or r["repairs"][0] != rb[key]["repairs"][0]]
    steps = sorted({r["repairs"][0]["step"] for r in ra.values()})
    res = {"a": a.a, "b": a.b, "cases": len(ra), "equal": len(ra) - len(differ), "differing": differ, "first_record_steps": steps}
    out = Path(a.root) / a.run
    out.mkdir(parents=True, exist_ok=True)
    target = out / "step14-check.json"
    if target.exists():
        raise SystemExit(f"{target} exists; refusing to overwrite")
    target.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: res[k] for k in ("cases", "equal", "first_record_steps")}), flush=True)
    if differ or steps != [14]:
        raise SystemExit(f"STEP-14 CHECK FAILED: {len(differ)} of {len(ra)} step-14 records differ (steps {steps})")


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["step14-check"]:
        return cmd_step14_check(argv[1:])
    if len(argv) < 3 or argv[0] != "--late-weight" or argv[2] != "sample":
        raise SystemExit(USAGE)
    weight, rest = float(argv[1]), argv[2:]
    if weight not in WEIGHTS:
        raise SystemExit(f"--late-weight is 0.5 (P1-cz) or 1 (identity against P1-ct); got {argv[1]}")
    if "--mode" not in rest or rest[rest.index("--mode") + 1] != "b442-look-undo-both":
        raise SystemExit("P1-cz runs P1-ct's mode only: --mode b442-look-undo-both")
    plb.HALF = weight
    rule = (f"steps {plb.LATE.start} to {plb.LATE.stop - 1}: D = d1 + c2 * {weight}, d1 the pass-1 guess, c2 pass 2's contribution "
            "(paper1_late_band.py mode halved with HALF set to this weight); steps 0 to 15 B442's two applications")
    log = []

    def load_correction(args, nets):
        if args.correction != "centre":
            raise SystemExit("P1-cz halves the centre-head correction only (--correction centre)")
        if lr.APPLICATIONS != 2:
            raise SystemExit(f"P1-cz is written for B442's two applications; paper1_layout_repair.APPLICATIONS is {lr.APPLICATIONS}")
        model, rec = pi.load_interaction(args.checkpoint)
        empty = ps.load_mean_empty(args.mean_empty)
        return (lambda k, n: plb.late_masked_denoiser(nets, model, k, n, "halved", empty, log)), \
            {"correction": "centre", "checkpoint": str(args.checkpoint), "checkpoint_update": rec.get("update"),
             "late_pass2": "halved", "late_weight": weight, "late_steps": f"{plb.LATE.start}-{plb.LATE.stop - 1}",
             "late_rule": rule, "wrapper_outer": "paper1_halved_look_undo.py (P1-cz)"}

    pbs.load_correction = load_correction
    plu.main(rest)


if __name__ == "__main__":
    main()
