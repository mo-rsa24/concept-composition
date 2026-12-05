#!/usr/bin/env python3
"""Paper 1, D8: fresh noise late, and a corrector in place of the second application. Design, bars and prediction:
artifacts/notes/paper-1-investigation/review-experiment-designs.md, section "D8: fresh noise late, and a corrector in place of the
second application", kept by the owner in that file's 2026-12-05 05:33 UTC entry (commit 80ba6539). Nothing here changes the design;
this file writes down how it is run and read, before any number exists.

Cases. The 384 tuning touching cases (split.json tuning, first 128 per count), with P1-cz's flags and batch of 128 (launch_p1cz.sh).

Arms. Each changes the sampler only, through paper1_sampler_options.py (its docstring has the arithmetic of each option):
  arm1   --churn 0.1                                  fresh noise at steps 16 to 31, the noise level raised by 10 percent first
  arm2   --churn 0.3                                  the same at 30 percent
  arm3   --restarts 1                                 one restart: from step 25 back up to step 21's noise level (0.4154), down again
  arm4   --restarts 3                                 three such restarts
  arm5   --second-weights 0-31:0 --corrector-steps 2 --corrector-size 0.05
                                                      one application at every step, 2 corrector steps per noise level on steps
                                                      0 to 15, step size 0.05 of the noise variance
  arm6   --second-weights 0-31:0 --corrector-steps 2 --corrector-size 0.01
Arms 1 to 4 keep P1-cz's table (the second application at 0.5 on steps 16 to 31).

Identity (the design's): noise 0, zero restarts and zero corrector steps each reproduce P1-cz's 384 rows
(paper1-p1cz-screen/rows) byte for byte (paper1_look_undo.py same-bytes); each is its own run:
  id-noise0       --churn 0 --churn-exercise    the churn branch runs on steps 16 to 31 with its noise multiplied by 0
  id-restarts0    --restarts 0
  id-corrector0   --corrector-steps 0
Each arm job (launch_d8.sh) starts with the identity of its own option and its byte check, and stops there on any difference, so
an arm is sampled only after its option's identity holds: id-noise0 before arms 1 and 2, id-restarts0 before arms 3 and 4,
id-corrector0 before arms 5 and 6.

Reference. P1-cz's 384 screen rows, read in the same run as the arms (the identities show the arms' code reproduces them).

Screen reads (`quality`): investigation/qi_measure.screen_reads, unchanged, on the reference and the six arms in one run (as D2's
quality): learned counts right, pixel contact, ghosts (QI2's faint-patch rate), isolated-object colour against real, KID times 1,000
with its 2,000-sample bootstrap 95 percent interval. The classifier is not run (classifier=False).

Rules (`screen`; the design's, unchanged), each arm against the reference read in the same run:
  passes              KID <= 0.8 x reference and the arm's upper 95 percent bound below the reference's lower bound; ghosts
                      (faint-patch rate) <= 0.02; counts right (learned) >= reference's - 10. Pixel contact reported.
  Question 3          "carried in the state" if arm 2 or arm 4 passes; "in the guess" if neither arm 2 nor arm 4 lowers KID by 10
                      percent (KID <= 0.9 x reference); otherwise neither statement holds and the numbers are reported.
  Question 2          "a corrector can replace it" if arm 5 or arm 6 has pixel contact >= 341 and body brightness within 0.02 of
                      real pictures; "it cannot" if pixel contact < 320 in both; otherwise neither statement holds. Body brightness
                      here is the screen read's isolated-object median HSV value (QI8's, the read the design's fact 2 cites as
                      "real's saturation and value"), for red and for blue, each within 0.02 of real's.
Arms 5 and 6 against one application without a corrector, D4's base A (paper1-d4-single-steps/base-a), on D4's 96 cases (the first
32 per count, a subset of the 384): totals and per-picture changes by paper1_d4_single_steps.compare.

Outputs in /datasets/mmolefe/poe_repair_min/paper1/<--run>/: d8-quality.json; d8-screen.json, d8-screen.md. Refuses to overwrite.

Usage (co3 python):
  python paper1_d8_samplers.py arms
  python paper1_d8_samplers.py quality --run paper1-d8-samplers/quality --rows paper1-d8-samplers
  python paper1_d8_samplers.py screen --run paper1-d8-samplers/screen --quality paper1-d8-samplers/quality/d8-quality.json \
      --rows paper1-d8-samplers --base-a paper1-d4-single-steps/base-a
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
ROOT = Path("/datasets/mmolefe/poe_repair_min/paper1")
REFERENCE_ROWS = "paper1-p1cz-screen/rows"
REFERENCE = "d8_reference"
KID_FACTOR = 0.8
GHOST_MAX = 0.02
COUNTS_SLACK = 10
Q3_KID_FACTOR = 0.9
Q2_CONTACT_YES, Q2_CONTACT_NO, Q2_BRIGHT_TOL = 341, 320, 0.02
ARMS = {"arm1": "--churn 0.1", "arm2": "--churn 0.3", "arm3": "--restarts 1", "arm4": "--restarts 3",
        "arm5": "--second-weights 0-31:0 --corrector-steps 2 --corrector-size 0.05",
        "arm6": "--second-weights 0-31:0 --corrector-steps 2 --corrector-size 0.01"}
IDENTITY = {"id-noise0": "--churn 0 --churn-exercise", "id-restarts0": "--restarts 0", "id-corrector0": "--corrector-steps 0"}


def cmd_quality(argv):
    sys.path.insert(0, str(HERE / "investigation"))
    import qi_measure as qm
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--rows", required=True)
    a = ap.parse_args(argv)
    qm.OUT = qm.ROOT / a.run
    if (qm.OUT / "d8-quality.json").exists():
        raise SystemExit(f"{qm.OUT / 'd8-quality.json'} exists; refusing to overwrite")
    qm.OUT.mkdir(parents=True, exist_ok=True)
    sets = {REFERENCE: REFERENCE_ROWS, **{f"d8_{n}": f"{a.rows}/{n}" for n in ARMS}}
    for name, folder in sets.items():
        if not (ROOT / folder / "count-3").is_dir():
            raise SystemExit(f"{name}: no rows at {ROOT / folder}")
        qm.TUNING_SETS[name] = f"{folder}/count-{{k}}"
    path, _ = qm.screen_reads(list(sets), "d8-quality", classifier=False)
    print("wrote", path, flush=True)


def cmd_screen(argv):
    import paper1_d4_single_steps as d4
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--quality", required=True)
    ap.add_argument("--rows", required=True)
    ap.add_argument("--base-a", required=True)
    a = ap.parse_args(argv)
    out = ROOT / a.run
    if (out / "d8-screen.json").exists():
        raise SystemExit(f"{out / 'd8-screen.json'} exists; refusing to overwrite")
    q = json.loads((ROOT / a.quality).read_text())
    sets, real = q["sets"], q["real"]
    ref = sets[REFERENCE]
    rk, (rlo, rhi) = ref["kid_vs_real"]["kid_x1000"], ref["kid_vs_real"]["ci95_x1000"]
    rc = ref["counts_contact"]["counts_right_learned"]
    arms = {}
    for n in ARMS:
        v = sets[f"d8_{n}"]
        k, (lo, hi) = v["kid_vs_real"]["kid_x1000"], v["kid_vs_real"]["ci95_x1000"]
        ghost, right = v["ghosts"]["faint_patch_rate"], v["counts_contact"]["counts_right_learned"]
        kid_ok = k <= KID_FACTOR * rk and hi < rlo
        bright = {c: {"arm": v[c]["median_value_isolated"], "real": real[c]["median_value_isolated"],
                      "within": v[c]["median_value_isolated"] is not None
                      and abs(v[c]["median_value_isolated"] - real[c]["median_value_isolated"]) <= Q2_BRIGHT_TOL}
                  for c in ("red", "blue")}
        arms[n] = {"change": ARMS[n], "kid_x1000": k, "ci95_x1000": [lo, hi], "kid_vs_reference": round(k / rk, 4),
                   "kid_pass": kid_ok, "kid_lowered_10_percent": k <= Q3_KID_FACTOR * rk, "ghost_share": ghost,
                   "ghost_pass": ghost <= GHOST_MAX, "counts_right_learned": right, "counts_pass": right >= rc - COUNTS_SLACK,
                   "contact_pixel": v["counts_contact"]["contact_pixel"], "isolated_brightness": bright,
                   "passes": kid_ok and ghost <= GHOST_MAX and right >= rc - COUNTS_SLACK}
    q3_state = arms["arm2"]["passes"] or arms["arm4"]["passes"]
    q3_guess = not (arms["arm2"]["kid_lowered_10_percent"] or arms["arm4"]["kid_lowered_10_percent"])
    q2_yes = any(arms[n]["contact_pixel"] >= Q2_CONTACT_YES and all(b["within"] for b in arms[n]["isolated_brightness"].values())
                 for n in ("arm5", "arm6"))
    q2_no = all(arms[n]["contact_pixel"] < Q2_CONTACT_NO for n in ("arm5", "arm6"))
    cs = d4.cases()
    base = d4.picture_reads(ROOT / a.base_a, cs)
    vs_base = {n: {**d4.compare(base, d4.picture_reads(ROOT / a.rows / n, cs)),
                   "totals": d4.totals(d4.picture_reads(ROOT / a.rows / n, cs))} for n in ("arm5", "arm6")}
    res = {"design": "review-experiment-designs.md, D8 (kept 2026-12-05 05:33 UTC, commit 80ba6539)", "quality": a.quality,
           "reference": {"rows": REFERENCE_ROWS, "kid_x1000": rk, "ci95_x1000": [rlo, rhi], "counts_right_learned": rc,
                         "ghost_share": ref["ghosts"]["faint_patch_rate"], "contact_pixel": ref["counts_contact"]["contact_pixel"]},
           "real_isolated_brightness": {c: real[c]["median_value_isolated"] for c in ("red", "blue")},
           "rule": {"kid": f"<= {KID_FACTOR} x reference and arm upper 95% bound < reference lower bound",
                    "ghost_share": f"<= {GHOST_MAX}", "counts_right_learned": f">= reference - {COUNTS_SLACK}"},
           "arms": arms,
           "question_3": {"carried_in_the_state": q3_state, "in_the_guess": q3_guess,
                          "outcome": "carried in the state" if q3_state else "in the guess" if q3_guess else "neither statement holds"},
           "question_2": {"a_corrector_can_replace_it": q2_yes, "it_cannot": q2_no,
                          "outcome": "a corrector can replace it" if q2_yes else "it cannot" if q2_no else "neither statement holds"},
           "arms_5_6_against_d4_base_a": {"base_a": a.base_a, "cases": len(cs), "base_totals": d4.totals(base), **vs_base}}
    out.mkdir(parents=True, exist_ok=True)
    (out / "d8-screen.json").write_text(json.dumps(res, indent=1) + "\n")
    lines = ["# D8 screen, 384 cases", "", f"Reference (P1-cz): {json.dumps(res['reference'])}", "",
             "| arm | change | KID x1000 [95%] | / reference | ghosts | counts right | contact (pixel) | isolated brightness red, blue "
             "(real " + f"{res['real_isolated_brightness']['red']}, {res['real_isolated_brightness']['blue']}) | passes |",
             "|---|---|---|---|---|---|---|---|---|"]
    for n, v in arms.items():
        ib = v["isolated_brightness"]
        lines.append(f"| {n} | {v['change']} | {v['kid_x1000']} [{v['ci95_x1000'][0]}, {v['ci95_x1000'][1]}] | {v['kid_vs_reference']} | "
                     f"{v['ghost_share']} | {v['counts_right_learned']} | {v['contact_pixel']} | {ib['red']['arm']}, {ib['blue']['arm']} | "
                     f"{v['passes']} |")
    lines += ["", f"Question 3: {res['question_3']['outcome']}. Question 2: {res['question_2']['outcome']}.", "",
              f"Arms 5 and 6 against D4's base A on its 96 cases: base A totals {json.dumps(res['arms_5_6_against_d4_base_a']['base_totals'])}"]
    for n in ("arm5", "arm6"):
        v = vs_base[n]
        lines.append(f"- {n}: totals {json.dumps(v['totals'])}; contact +{v['contact']['gained']} / -{v['contact']['lost']}; "
                     f"counts right +{v['counts_right']['gained']} / -{v['counts_right']['lost']}; body brightness mean change "
                     f"{v['body_colour']['pooled']['brightness']['mean_change']}")
    (out / "d8-screen.md").write_text("\n".join(lines) + "\n")
    print((out / "d8-screen.md").read_text(), flush=True)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        raise SystemExit(__doc__)
    if argv[0] == "arms":
        for n, spec in {**IDENTITY, **ARMS}.items():
            print(n, spec)
        return
    {"quality": cmd_quality, "screen": cmd_screen}[argv[0]](argv[1:])


if __name__ == "__main__":
    main()
