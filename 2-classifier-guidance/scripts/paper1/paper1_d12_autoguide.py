#!/usr/bin/env python3
"""Paper 1, D12: late autoguidance inside the four-try pick at late weight 0 (artifacts/notes/paper-1-investigation/
review-experiment-designs.md, section 'D12: late autoguidance inside the four-try pick at late weight 0', design commit a51c4eff).
Nothing here changes the design; this file is how D12's tries are drawn, committed before any of them is drawn.

The sampler is D10's first part's (D2's late-weight-0 sampler: paper1_d2_late_weight.py sample --late-weight 0 sample --mode
b442-look-undo-both, which is paper1_halved_look_undo.py with its accepted weights widened and HALF set to 0) with P1-dk's autoguidance
(paper1_autoguide_look_undo.py --placement a --guide-weight 1.5 --guide-steps 23-31, commit 249b5859; guides
paper1-p1di-guide-{red,blue,empty}/network-snapshot-0000250-0.100.pkl), settings unchanged. Neither file is edited:
  1. paper1_halved_look_undo.WEIGHTS is widened to D2's (0, 0.25, 0.5, 0.75, 1), the one line paper1_d2_late_weight.cmd_sample runs;
  2. paper1_autoguide_look_undo.cmd_sample is called with the arguments it would hand on itself (--late-weight 0 sample ...). Its main
     refuses any late weight but 0.5 (P1-di was registered under P1-cz only), so the call goes past main to cmd_sample, which wraps
     the experts (placement a, the step window) and calls paper1_halved_look_undo.main exactly as it does for P1-dk.
After the run, summary.json gets a 'd12' block naming this wrapper and the late weight; the autoguidance block's own 'wrapper' text,
written by cmd_sample, names P1-cz's late weight 0.5 and is replaced by the true one.

Usage (co3 python), the argument form of paper1_autoguide_look_undo.py with --guide-steps required and --late-weight 0:
  python paper1_d12_autoguide.py --placement a --guide-weight 1.5 --guide-steps 23-31 --late-weight 0 sample \
      --run paper1-d12-tries-626/try0-c1 --mode b442-look-undo-both --split <split.json> --set evaluation --side touching --counts 1
Identities (launch_d12.sh): --guide-weight 1 --guide-steps 23-31 (the design's: autoguidance weight 1, guides evaluated in the window,
torch.lerp at weight 1 returns the expert's guess) and --guide-weight 1.5 --guide-steps none (the empty window, as P1-dm), each on
the first 128 cases of each count, one batch of 128, against D10's try 0 (D2's paper1-d2-late-weight-626/rows-c<k>) byte for byte.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paper1_halved_look_undo as phl  # noqa: E402
import paper1_autoguide_look_undo as pal  # noqa: E402
import paper1_sample as ps  # noqa: E402

D2_WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0)   # paper1_d2_late_weight.WEIGHTS, set on phl exactly as its cmd_sample does
LATE_WEIGHT = "0"                          # D10's first part: late weight 0
PLACEMENT = "a"                            # P1-dk
WEIGHTS = ("1", "1.5")                     # 1: the design's identity; 1.5: P1-dk's weight
STEPS = ("23-31", "none")                  # P1-dk's window; the empty window (P1-dm's identity)
USAGE = ("usage: paper1_d12_autoguide.py --placement a --guide-weight {1,1.5} --guide-steps {23-31,none} --late-weight 0 sample "
         "--mode b442-look-undo-both <paper1_look_undo.py sample flags>")


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if (len(argv) < 10 or argv[0] != "--placement" or argv[2] != "--guide-weight" or argv[4] != "--guide-steps"
            or argv[6] != "--late-weight" or argv[8] != "sample"):
        raise SystemExit(USAGE)
    if argv[1] != PLACEMENT or argv[3] not in WEIGHTS or argv[5] not in STEPS or argv[7] != LATE_WEIGHT:
        raise SystemExit(USAGE)
    rest = argv[6:]
    if "--mode" not in rest or rest[rest.index("--mode") + 1] != "b442-look-undo-both":
        raise SystemExit("D12 runs D10's mode only: --mode b442-look-undo-both")
    phl.WEIGHTS = D2_WEIGHTS
    pal.cmd_sample(PLACEMENT, float(argv[3]), rest, argv[5])
    run = rest[rest.index("--run") + 1]
    root = Path(rest[rest.index("--root") + 1]) if "--root" in rest else ps.PAPER1_ROOT
    path = root / run / "summary.json"
    s = json.loads(path.read_text())
    if s.get("late_weight") != 0.0:
        raise SystemExit(f"{path}: late_weight {s.get('late_weight')}, expected 0")
    s["autoguidance"]["wrapper"] = ("paper1_d12_autoguide.py (D12) around paper1_autoguide_look_undo.cmd_sample --guide-steps (P1-dk) "
                                    "around paper1_halved_look_undo.py --late-weight 0 (D2, D10's first part)")
    s["d12"] = {"design": "review-experiment-designs.md, D12 (commit a51c4eff)", "late_weight": 0.0, "placement": PLACEMENT,
                "guide_weight": float(argv[3]), "guide_steps": argv[5],
                "halved_weights_widened_to": list(D2_WEIGHTS), "argv": argv}
    path.write_text(json.dumps(s, indent=1) + "\n")


if __name__ == "__main__":
    main()
