#!/usr/bin/env python3
"""Paper 1, queue item P1-be (supervisor page, 2026-12-03 08:41 UTC, item 1): the count adapters inside the best version's sampler.

paper1_best_sampler.py (B442 and its switches) loads the three networks through paper1_sample.load_three and cannot apply expert
adapters. This wrapper changes nothing in it: for this process only, load_three is replaced by paper1_adapted_compose.adapted_loader
(the loader P1-ab and P1-ac used), which attaches paper1_count_lora's LoRA to the red and the blue expert, copies each expert's
picked adapter in (adapter.pt beside pick.json in the adapter folder), freezes it, and applies it at --adapter-strength on every
expert call whose sigma is at or above the adapter's saved band low end, and at strength 0 below it. The empty-scene model, the
correction, the repair, best of N and the seeds are paper1_best_sampler's unchanged code.

  --adapters off       the same adapters attached at strength 0, where every adapted layer runs its own forward unchanged; its
                       pictures should equal B442's (paper1_best_sampler.py same against paper1-p1ah-screen-b442/rows)
  --adapters on        --adapter-strength (default 1)
  --adapter-red/-blue  adapter folders (default P1-r's paper1-count-adapter-red and -blue; P1-bf passes its own)

Every other argument goes to paper1_best_sampler.py sample. The run folder gets adapters.json (adapter files, picked checkpoints,
rank, band, strength).

  python paper1_adapted_best.py --adapters on --run paper1-p1be-single/rows \\
      --split /datasets/mmolefe/poe_repair_min/paper1/paper1-first-lone-red/split.json --set tuning --side touching --counts 1,2,3 \\
      --limit 128
  python paper1_adapted_best.py --adapters on --run paper1-p1be-best4/rows --tries 4 --pick-step 22 (same seed choice)
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paper1_sample as ps  # noqa: E402
import paper1_adapted_compose as pac  # noqa: E402
import paper1_best_sampler as pbs  # noqa: E402

ORIGINAL_LOAD_THREE = ps.load_three


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--adapters", choices=["on", "off"], required=True)
    ap.add_argument("--adapter-strength", type=float, default=1.0)
    ap.add_argument("--adapter-red", default=str(pac.ADAPTER_DIR["red"]))
    ap.add_argument("--adapter-blue", default=str(pac.ADAPTER_DIR["blue"]))
    a, rest = ap.parse_known_args(argv)
    strength = a.adapter_strength if a.adapters == "on" else 0.0
    pac.ADAPTER_DIR = {"red": Path(a.adapter_red), "blue": Path(a.adapter_blue)}
    args = pbs.build_parser().parse_args(["sample", *rest])
    folder = Path(args.root) / args.run
    record = {"item": "P1-be", "adapters": a.adapters, "strength": strength, "sampler": "paper1_best_sampler.py sample",
              "rule": "red and blue experts carry their picked count adapters at this strength on calls with sigma at or above the "
                      "adapter's band low end, 0 below; the empty-scene model and everything else unchanged",
              "args": rest}
    ps.load_three = ORIGINAL_LOAD_THREE
    ps.load_three = pac.adapted_loader(strength, record, folder)
    pbs.cmd_sample(args)
    print(json.dumps({k: v for k, v in record.items() if k != "rule"}), flush=True)


if __name__ == "__main__":
    main()
