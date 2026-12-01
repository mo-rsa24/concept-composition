#!/usr/bin/env python3
"""Paper 1, queue item P1-ab (supervisor page, 2026-12-01 15:06 UTC): the count-adapted experts inside the composition.

P1-r trained a rank-16 count adapter on each expert (paper1_count_adapter.py; picked checkpoint named in each folder's pick.json,
copied to adapter.pt). Alone, the adapted experts both draw their own count right on 527 of the 626 touching evaluation seeds,
against 411 unadapted. This file puts those adapted experts into the two composed samplers, changing nothing else:

  methodA   paper1_interaction.py sample with Method A's checkpoint and --delta-applications 2 (the correction twice per step)
  repair    paper1_layout_repair.py sample with --repair-step 14 --hold 8 (the screened layout repair setting)

How the adapters are applied. paper1_sample.load_three is replaced, for this process only, by a loader that loads the same three
networks, attaches paper1_count_lora's LoRA to the red and the blue network (not the empty-scene model), copies each expert's
picked adapter into it (paper1_count_adapter.load_adapter), and wraps both so every call sets the adapter strength exactly as the
adapter was trained and picked: --strength (1 by default) while sigma is at or above the adapter's band low end (0.189, saved in
adapter.pt), 0 below it (paper1_count_lora.gated's rule), and 0 again after the call. Everything else, the correction delta, the
sampler, the seeds, the starting noise, the repair, is the unchanged code of those two files. --adapters off loads and attaches the
same adapters at strength 0, where every adapted layer runs its own forward unchanged, so its pictures must equal the unadapted
runs' (checked against paper1-p1u-schedule-uniform/rows and paper1-p1x-screen-r14-h8/rows).

Every argument after the method is passed to that file's sample command; defaults filled in when absent: methodA gets
--checkpoint <Method A> --delta-applications 2, repair gets --repair-step 14 --hold 8. The run folder gets adapters.json (which
adapter files, their picked checkpoints, rank, band, strength).

  python paper1_adapted_compose.py methodA --adapters on --run paper1-p1ab-methodA/rows \\
      --split /datasets/mmolefe/poe_repair_min/paper1/paper1-first-lone-red/split.json --set tuning --side touching \\
      --counts 1,2,3 --limit 128
  python paper1_adapted_compose.py repair --adapters on --run paper1-p1ab-repair/rows --split ... (same seed choice)
"""
import argparse
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paper1_sample as ps  # noqa: E402
import paper1_count_lora as lora  # noqa: E402
import paper1_count_adapter as pca  # noqa: E402
import paper1_interaction as pi  # noqa: E402
import paper1_layout_repair as plr  # noqa: E402

ADAPTER_DIR = {"red": ps.PAPER1_ROOT / "paper1-count-adapter-red", "blue": ps.PAPER1_ROOT / "paper1-count-adapter-blue"}
DEFAULTS = {"methodA": ["--checkpoint", str(plr.CHECKPOINT), "--delta-applications", "2"],
            "repair": ["--repair-step", "14", "--hold", "8"]}


class Adapted:
    """An expert network whose LoRA acts at `strength` while sigma >= lo and not below, set per call (paper1_count_lora.gated)."""

    def __init__(self, net, strength, lo):
        self.net, self.strength, self.lo = net, strength, lo

    def __call__(self, x, sigma, labels, **kw):
        s = float(torch.as_tensor(sigma).reshape(-1)[0])
        lora.STATE["strength"] = self.strength if s >= self.lo else 0.0
        try:
            return self.net(x, sigma, labels, **kw)
        finally:
            lora.STATE["strength"] = 0.0


def adapted_loader(strength, record):
    original = ps.load_three

    def load_three(args):
        nets, encoder = original(args)
        out = []
        for colour, net in zip(("red", "blue"), nets[:2]):
            path = ADAPTER_DIR[colour] / "adapter.pt"
            saved = torch.load(path, map_location="cpu")
            layers = lora.attach_lora(net, saved["rank"], 0)
            pca.load_adapter(layers, path)
            lo = float(saved["band"][0])
            out.append(Adapted(net, strength, lo))
            pick = json.loads((ADAPTER_DIR[colour] / "pick.json").read_text())["picked"]
            record[colour] = {"adapter": str(path), "picked": pick, "update": saved["update"], "rank": saved["rank"],
                              "band": saved["band"], "layers": len(layers)}
        return out + [nets[2]], encoder
    return load_three


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("method", choices=["methodA", "repair"])
    ap.add_argument("--adapters", choices=["on", "off"], required=True, help="on: --strength; off: strength 0 (the unadapted path)")
    ap.add_argument("--strength", type=float, default=1.0)
    a, rest = ap.parse_known_args(argv)
    flags = set(rest)
    extra = []
    for i in range(0, len(DEFAULTS[a.method]), 2):
        if DEFAULTS[a.method][i] not in flags:
            extra += DEFAULTS[a.method][i:i + 2]
    module = pi if a.method == "methodA" else plr
    args = module.build_parser().parse_args(["sample", *rest, *extra])
    strength = a.strength if a.adapters == "on" else 0.0
    record = {"item": "P1-ab", "method": a.method, "adapters": a.adapters, "strength": strength,
              "rule": "red and blue experts carry their picked count adapters at this strength while sigma >= the adapter's band low "
                      "end, 0 below; the empty-scene model and everything else unchanged",
              "sample_args": rest + extra}
    ps.load_three = adapted_loader(strength, record)
    folder = ps.run_dir(args)
    module.cmd_sample(args)
    (folder / "adapters.json").write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps({k: v for k, v in record.items() if k != "rule"}), flush=True)


if __name__ == "__main__":
    main()
