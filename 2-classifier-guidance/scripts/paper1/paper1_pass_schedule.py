#!/usr/bin/env python3
"""Paper 1, P1-ck (supervisor page, 2026-12-04 04:28 UTC; bar there): the best version's sampler (B442: the centre-head correction,
layout repair at step 14 held 8 steps, the blob counter's plan, single try) with the number of correction passes set per sampler step
by a schedule, in place of B442's two passes at every step.

Why: QI8 (investigation/qi_measure.py qi8) found that the colour shift, the loss of metal and the floating ghosts all appear when the
correction is applied twice per step; applying it once keeps the real renders' colour. Twice per step was kept because it raised
contact. P1-ck keeps two passes only while the layout forms and one afterwards.

How: this file wraps paper1_best_sampler.py sample and changes nothing in it. It swaps paper1_best_sampler.load_correction for the
run, so the centre-head correction's denoiser is paper1_interaction.interaction_denoiser with schedule= (P1-u's --delta-schedule:
sampler step 0 to 31 -> number of passes; each further pass reads the experts' guesses shifted by half the correction so far, as
B442's second pass does). Every other line of B442's sampler, the repair's look-ahead preview included, runs unchanged; the preview
calls the denoiser at its own steps, so it follows the same schedule. The schedule must name every step 0 to 31. The run's
summary.json records it as delta_schedule.

Identity: --schedule 0-31:2 is B442 (two passes at every step); its pictures must equal B442's screen rows
(paper1-p1ah-screen-b442/rows) byte for byte, checked with paper1_best_sampler.py same.

Usage (paper1_best_sampler.py sample's own flags after the schedule):
  python paper1_pass_schedule.py --schedule 0-15:2,16-31:1 sample --run paper1-p1ck-screen/rows-0-15 \
      --split <split.json> --set tuning --side touching --counts 1,2,3 --limit 128
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paper1_sample as ps  # noqa: E402
import paper1_interaction as pi  # noqa: E402
import paper1_layout_repair as lr  # noqa: E402
import paper1_best_sampler as pbs  # noqa: E402

USAGE = "usage: paper1_pass_schedule.py --schedule <from-to:passes,...> sample <paper1_best_sampler.py sample flags>"


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) < 3 or argv[0] != "--schedule" or argv[2] != "sample":
        raise SystemExit(USAGE)
    text, rest = argv[1], argv[2:]
    schedule = pi.parse_schedule(text)
    if schedule is None or sorted(schedule) != list(range(ps.STEPS)):
        raise SystemExit(f"--schedule must name every sampler step 0 to {ps.STEPS - 1} once; got {text!r}")

    def load_correction(args, nets):
        if args.correction != "centre":
            raise SystemExit("P1-ck schedules the centre-head correction only (--correction centre)")
        model, rec = pi.load_interaction(args.checkpoint)
        return (lambda k, n: pi.interaction_denoiser(nets, model, k, n, applications=lr.APPLICATIONS, schedule=schedule)), \
            {"correction": "centre", "checkpoint": str(args.checkpoint), "checkpoint_update": rec.get("update"),
             "delta_schedule": text}

    pbs.load_correction = load_correction
    pbs.main(rest)


if __name__ == "__main__":
    main()
