#!/usr/bin/env python3
"""Paper 1, D2: the late weight under P1-ct, read blind. Design, bars and predictions: artifacts/notes/paper-1-investigation/
review-experiment-designs.md, section "D2: the late weight under P1-ct, read blind", kept by the owner in that file's 2026-12-05
05:19 UTC entry (commit 95dee0cd). Nothing here changes the design; this file writes down how it is run, before any number exists.

The arms. P1-cz (paper1_halved_look_undo.py: P1-ct's sampler, paper1_look_undo.py mode b442-look-undo-both, with the second
application of the centre-head correction multiplied by the late weight on sampler steps 16 to 31, everywhere the sampler evaluates
the denoiser) with the late weight at 0, 0.25, 0.5 and 0.75. Nothing else changes: the same wrapper, the same flags and batch of 128
as launch_p1cz.sh, the 384 tuning touching cases (split.json tuning, first 128 per count). paper1_halved_look_undo.py accepts only
0.5 and 1; `sample` here widens its accepted set to (0, 0.25, 0.5, 0.75, 1) and hands the arguments to its main unchanged, so every
arm runs P1-cz's own code path with paper1_late_band.HALF set to the arm's weight.

Identity. The 0.5 arm, re-run here, must equal P1-cz's 384 screen rows (paper1-p1cz-screen/rows) byte for byte
(paper1_look_undo.py same-bytes, in the same job).

The fifth arm is set by D1's outcome on the real noised scenes (paper1_d1_second_application.py decide, d1-decision.json): only if
it is "more of the same" does a fifth arm run, as the design states (one application everywhere, the correction's strength raised on
steps 0 to 15 to match the two-application size measured in D1). Its code is added to this file, and committed, only after D1's
outcome is read and before the arm runs.

Screen reads (`quality`): investigation/qi_measure.screen_reads, unchanged, on every arm's rows and on P1-cz's original rows (an
extra that must read exactly as the 0.5 arm on every deterministic read), in one run, so the reference (the 0.5 arm) is read in the
same run as the arms. Learned counts right, pixel contact, ghosts (QI2's faint-patch rate, the "ghost share"; 0.091 for B442 and
0.008 for P1-ck in p1ck-quality.json, the design's fact 2), isolated-object colour, KID times 1,000 with its 2,000-sample bootstrap
95 percent interval. The classifier is not part of the screen and is not run here (classifier=False).

Screen rule (`screen`; the design's, unchanged). An arm goes to the blind round if all three hold against the 0.5 arm read in the
same run:
  KID           arm KID <= 0.8 x reference KID, and the arm's 95 percent interval lies wholly below the reference's
                (arm upper bound < reference lower bound): "at least 20 percent below the reference's with 95 percent intervals apart";
  ghosts        faint-patch rate <= 0.02;
  counts        learned counts right >= reference's - 10.
Pixel contact is reported and not judged. The blind round takes the lowest-KID arm that passes. No arm passing is the design's null.

Outputs in /datasets/mmolefe/poe_repair_min/paper1/<--run>/; refuses to overwrite.

Usage (co3 python):
  python paper1_d2_late_weight.py sample --late-weight 0.25 sample --run paper1-d2-late-weight/rows-w0.25 --mode b442-look-undo-both \
      --split <split.json> --set tuning --side touching --counts 1,2,3 --limit 128
  python paper1_d2_late_weight.py quality --run paper1-d2-late-weight/quality --sets d2_w0=paper1-d2-late-weight/rows-w0,...
  python paper1_d2_late_weight.py screen --run paper1-d2-late-weight/screen --quality paper1-d2-late-weight/quality/d2-quality.json
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
ROOT = Path("/datasets/mmolefe/poe_repair_min/paper1")
WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0)
REFERENCE = "d2_w0.5"
KID_FACTOR = 0.8
GHOST_MAX = 0.02
COUNTS_SLACK = 10


def cmd_sample(argv):
    import paper1_halved_look_undo as phl
    phl.WEIGHTS = WEIGHTS
    phl.main(argv)


def cmd_quality(argv):
    sys.path.insert(0, str(HERE / "investigation"))
    import qi_measure as qm
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--sets", required=True, help="name=rows folder under the root, comma-separated")
    a = ap.parse_args(argv)
    qm.OUT = qm.ROOT / a.run
    target = qm.OUT / "d2-quality.json"
    if target.exists():
        raise SystemExit(f"{target} exists; refusing to overwrite")
    qm.OUT.mkdir(parents=True, exist_ok=True)
    pairs = [p.split("=", 1) for p in a.sets.split(",")]
    for name, folder in pairs:
        if not (ROOT / folder / "count-3").is_dir():
            raise SystemExit(f"{name}: no rows at {ROOT / folder}")
        qm.TUNING_SETS[name] = f"{folder}/count-{{k}}"
    path, _ = qm.screen_reads([n for n, _ in pairs], "d2-quality", classifier=False)
    print("wrote", path, flush=True)


def cmd_screen(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--quality", required=True)
    ap.add_argument("--reference", default=REFERENCE)
    a = ap.parse_args(argv)
    out = ROOT / a.run
    target = out / "d2-screen.json"
    if target.exists():
        raise SystemExit(f"{target} exists; refusing to overwrite")
    sets = json.loads((ROOT / a.quality).read_text())["sets"]
    ref = sets[a.reference]
    rk, (rlo, rhi) = ref["kid_vs_real"]["kid_x1000"], ref["kid_vs_real"]["ci95_x1000"]
    rc = ref["counts_contact"]["counts_right_learned"]
    arms = {}
    for name, v in sets.items():
        if name == a.reference or not name.startswith("d2_"):
            continue
        k, (lo, hi) = v["kid_vs_real"]["kid_x1000"], v["kid_vs_real"]["ci95_x1000"]
        ghost = v["ghosts"]["faint_patch_rate"]
        right = v["counts_contact"]["counts_right_learned"]
        kid_ok = k <= KID_FACTOR * rk and hi < rlo
        arms[name] = {"kid_x1000": k, "ci95_x1000": [lo, hi], "kid_vs_reference": round(k / rk, 4), "kid_pass": kid_ok,
                      "ghost_share": ghost, "ghost_pass": ghost <= GHOST_MAX, "counts_right_learned": right,
                      "counts_pass": right >= rc - COUNTS_SLACK, "contact_pixel_reported_not_judged": v["counts_contact"]["contact_pixel"],
                      "passes": kid_ok and ghost <= GHOST_MAX and right >= rc - COUNTS_SLACK}
    passing = sorted((v["kid_x1000"], n) for n, v in arms.items() if v["passes"])
    res = {"design": "review-experiment-designs.md, D2 (commit 95dee0cd)", "quality": a.quality,
           "reference": {"name": a.reference, "kid_x1000": rk, "ci95_x1000": [rlo, rhi], "counts_right_learned": rc,
                         "ghost_share": ref["ghosts"]["faint_patch_rate"], "contact_pixel": ref["counts_contact"]["contact_pixel"]},
           "rule": {"kid": f"<= {KID_FACTOR} x reference and arm upper 95% bound < reference lower bound",
                    "ghost_share": f"<= {GHOST_MAX}", "counts_right_learned": f">= reference - {COUNTS_SLACK}"},
           "arms": arms, "to_blind_round": passing[0][1] if passing else None,
           "outcome": "an arm passes the screen" if passing else "null: no arm passes the screen"}
    out.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({"to_blind_round": res["to_blind_round"], "arms": {n: v["passes"] for n, v in arms.items()}}), flush=True)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        raise SystemExit(__doc__)
    {"sample": cmd_sample, "quality": cmd_quality, "screen": cmd_screen}[argv[0]](argv[1:])


if __name__ == "__main__":
    main()
