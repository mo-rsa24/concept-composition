#!/usr/bin/env python3
"""Paper 1, queue items P1-ab and P1-ac (supervisor page, 2026-12-01): the count-adapted experts inside the composition.

P1-r trained a rank-16 count adapter on each expert (paper1_count_adapter.py; picked checkpoint named in each folder's pick.json,
copied to adapter.pt). Alone, the adapted experts both draw their own count right on 527 of the 626 touching evaluation seeds,
against 411 unadapted. This file puts those adapted experts into the composition, changing nothing else:

  methodA        (P1-ab) paper1_interaction.py sample with Method A's checkpoint and --delta-applications 2 (the correction twice
                 per step)
  repair         (P1-ab) paper1_layout_repair.py sample with --repair-step 14 --hold 8 (the screened layout repair setting)
  train          (P1-ac) paper1_interaction.py train: the correction retrained with the adapted experts' predictions as its inputs,
                 the best version's training line otherwise (the 7,274 joint scenes of paper1-pack-joint4-touching/s1, seed 0,
                 width 192, 48,000 updates, batch 64, rate 2e-4), with the in-training monitor every 1,000 updates on 48 tuning
                 touching seeds per count, whose sampling uses the same adapted experts (it is handed the trainer's networks)
  inputs-check   (P1-ac smoke) the expert predictions the trainer sees, adapted against unadapted, on one batch of training scenes
                 noised as the trainer noises them; inputs-check.json

How the adapters are applied. paper1_sample.load_three is replaced, for this process only, by a loader that loads the same three
networks, attaches paper1_count_lora's LoRA to the red and the blue network (not the empty-scene model), copies each expert's
picked adapter into it (paper1_count_adapter.load_adapter), freezes the adapter weights, and wraps both so every call applies the
adapter exactly as it was trained and picked: --strength (1 by default) for an example whose sigma is at or above the adapter's
band low end (0.189, saved in adapter.pt), 0 for an example below it (paper1_count_lora.gated's rule), and 0 again after the call.
Sampling gives one sigma per batch, so the batch is one call; the trainer gives each example its own sigma, so a batch spanning
the band's low end is split into the examples above and below it, each called at its own strength, and joined back in order.
Everything else, the correction delta, the sampler, the seeds, the starting noise, the repair, the trainer, is the unchanged code
of those files. --adapters off loads and attaches the same adapters at strength 0, where every adapted layer runs its own forward
unchanged, so its pictures equal the unadapted runs' (checked against paper1-p1u-schedule-uniform/rows and
paper1-p1x-screen-r14-h8/rows: at most 1 grey level on under 0.5 percent of pixel channels, the same repairs on 24 of 24 cases).

train only: the monitor caches its reference read (the old correction on the same seeds) by checkpoint and seeds, not by experts,
in paper1_monitor.REFERENCE_DIR; with adapters on that cache is moved to <run>/monitor-reference-adapted, so the reference line is
the old correction drawn with the adapted experts, the P1-ac bar's reference.

Every argument after the method is passed to that file's command; defaults filled in when absent: methodA gets --checkpoint
<Method A> --delta-applications 2, repair gets --repair-step 14 --hold 8, train gets the training line above. The run folder gets
adapters.json (which adapter files, their picked checkpoints, rank, band, strength).

  python paper1_adapted_compose.py methodA --adapters on --run paper1-p1ab-methodA/rows \\
      --split /datasets/mmolefe/poe_repair_min/paper1/paper1-first-lone-red/split.json --set tuning --side touching \\
      --counts 1,2,3 --limit 128
  python paper1_adapted_compose.py repair --adapters on --run paper1-p1ab-repair/rows --split ... (same seed choice)
  python paper1_adapted_compose.py train --adapters on --run paper1-p1ac-adapted-correction --gpu-hours-stop 14 \\
      --wandb-title ... --wandb-notes ... --wandb-tags ... --wandb-group "count fixes"
  python paper1_adapted_compose.py inputs-check --adapters on --run paper1-p1ac-smoke/inputs-check
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paper1_sample as ps  # noqa: E402
import paper1_count_lora as lora  # noqa: E402
import paper1_count_adapter as pca  # noqa: E402
import paper1_interaction as pi  # noqa: E402
import paper1_layout_repair as plr  # noqa: E402
import paper1_monitor  # noqa: E402

P = ps.PAPER1_ROOT
ADAPTER_DIR = {"red": P / "paper1-count-adapter-red", "blue": P / "paper1-count-adapter-blue"}
SPLIT = P / "paper1-first-lone-red" / "split.json"
DEFAULTS = {"methodA": ["--checkpoint", str(plr.CHECKPOINT), "--delta-applications", "2"],
            "repair": ["--repair-step", "14", "--hold", "8"],
            "train": ["--positives", str(P / "paper1-pack-joint4-touching" / "s1"), "--seed", "0", "--width", "192",
                      "--updates", "48000", "--batch", "64", "--lr", "2e-4", "--eval-every", "1000", "--eval-seeds", "48",
                      "--eval-reference", str(plr.CHECKPOINT), "--eval-split", str(SPLIT)]}


class Adapted:
    """An expert network whose LoRA acts at `strength` on examples with sigma >= lo and not below (paper1_count_lora.gated's rule,
    per example). A batch on both sides of lo is split into two calls and joined back in order."""

    def __init__(self, net, strength, lo):
        self.net, self.strength, self.lo = net, strength, lo

    def _call(self, strength, x, sigma, labels, **kw):
        lora.STATE["strength"] = strength
        try:
            return self.net(x, sigma, labels, **kw)
        finally:
            lora.STATE["strength"] = 0.0

    def __call__(self, x, sigma, labels, **kw):
        sv = torch.as_tensor(sigma, device=x.device).reshape(-1)
        on = sv >= self.lo
        if sv.numel() == 1 or bool(on.all()) or not bool(on.any()):
            return self._call(self.strength if bool(on[0]) else 0.0, x, sigma, labels, **kw)
        out = [None, None]
        for part, (mask, strength) in enumerate(((on, self.strength), (~on, 0.0))):
            out[part] = self._call(strength, x[mask], sv[mask], None if labels is None else labels[mask], **kw)
        joined = torch.empty((len(x),) + out[0].shape[1:], dtype=out[0].dtype, device=out[0].device)
        joined[on], joined[~on] = out[0], out[1]
        return joined


def adapted_loader(strength, record, folder):
    original = ps.load_three

    def load_three(args):
        nets, encoder = original(args)
        out = []
        for colour, net in zip(("red", "blue"), nets[:2]):
            path = ADAPTER_DIR[colour] / "adapter.pt"
            saved = torch.load(path, map_location="cpu")
            layers = lora.attach_lora(net, saved["rank"], 0)
            pca.load_adapter(layers, path)
            for _, m in layers:
                m.lora_A.requires_grad_(False)
                m.lora_B.requires_grad_(False)
            out.append(Adapted(net, strength, float(saved["band"][0])))
            pick = json.loads((ADAPTER_DIR[colour] / "pick.json").read_text())["picked"]
            record[colour] = {"adapter": str(path), "picked": pick, "update": saved["update"], "rank": saved["rank"],
                              "band": saved["band"], "layers": len(layers)}
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "adapters.json").write_text(json.dumps(record, indent=1) + "\n")
        return out + [nets[2]], encoder
    return load_three


@torch.no_grad()
def inputs_check(args, strength, folder):
    """One batch of training scenes noised as the trainer noises them (EDM2 log-normal sigma, mean -0.8, spread 1.6, seed 0):
    D_red and D_blue with adapters at `strength` against the same networks at strength 0, mean absolute difference on the -1 to 1
    scale per example; the split call against calling each example alone; and the time of the three expert calls at batch 64."""
    nets, _ = ps.load_three(args)
    off = [Adapted(n.net, 0.0, n.lo) for n in nets[:2]] + [nets[2]]
    import paper1_disc as pdisc
    pics, counts, _ = pdisc.load_folder(pdisc.resolve(args.root, args.positives))
    gen = torch.Generator().manual_seed(0)
    idx = torch.randperm(len(pics), generator=gen)[:args.batch]
    x0, k = pics[idx].to(ps.DEV), counts[idx].to(ps.DEV)
    sigma = torch.exp(torch.randn(args.batch, generator=gen) * 1.6 - 0.8).to(ps.DEV)
    xt = x0 + sigma.view(-1, 1, 1, 1) * torch.randn(x0.shape, generator=gen).to(ps.DEV)
    labels = pi.count_labels(k)
    on = pi.expert_guesses(nets, xt, sigma, *labels)
    base = pi.expert_guesses(off, xt, sigma, *labels)
    lo = nets[0].lo
    out = {"batch": args.batch, "band_low": lo, "examples_in_band": int((sigma >= lo).sum()), "strength": strength, "rows": []}
    for name, a, b in zip(("red", "blue", "empty"), on, base):
        diff = (a.float() - b.float()).abs().flatten(1).mean(1)
        out[f"{name}_mean_abs_change_in_band"] = round(float(diff[sigma >= lo].mean()), 6) if (sigma >= lo).any() else None
        out[f"{name}_mean_abs_change_below_band"] = round(float(diff[sigma < lo].mean()), 6) if (sigma < lo).any() else None
        out[f"{name}_per_example"] = [[round(float(s), 4), round(float(d), 6)] for s, d in zip(sigma, diff)]
    alone = [torch.cat([n(xt[i:i + 1], sigma[i:i + 1], labels[0][i:i + 1]) for i in range(args.batch)]) for n in nets[:2]]
    out["split_vs_one_at_a_time_max_abs"] = round(max(float((a.float() - b.float()).abs().max()) for a, b in zip(on[:2], alone)), 6)
    for name, ns in (("adapters", nets), ("no_adapters", off)):
        torch.cuda.synchronize()
        begin = time.time()
        for _ in range(10):
            pi.expert_guesses(ns, xt, sigma, *labels)
        torch.cuda.synchronize()
        out[f"seconds_per_expert_call_set_{name}"] = round((time.time() - begin) / 10, 4)
    out["device"] = ps.device_name()
    (folder / "inputs-check.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if not k.endswith("per_example")}), flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("method", choices=["methodA", "repair", "train", "inputs-check"])
    ap.add_argument("--adapters", choices=["on", "off"], required=True, help="on: --strength; off: strength 0 (the unadapted path)")
    ap.add_argument("--strength", type=float, default=1.0)
    a, rest = ap.parse_known_args(argv)
    flags = set(rest)
    defaults = DEFAULTS["train" if a.method == "inputs-check" else a.method]
    extra = []
    for i in range(0, len(defaults), 2):
        if defaults[i] not in flags:
            extra += defaults[i:i + 2]
    strength = a.strength if a.adapters == "on" else 0.0
    record = {"item": "P1-ab" if a.method in ("methodA", "repair") else "P1-ac", "method": a.method, "adapters": a.adapters,
              "strength": strength,
              "rule": "red and blue experts carry their picked count adapters at this strength on examples with sigma >= the "
                      "adapter's band low end, 0 below; the empty-scene model and everything else unchanged",
              "args": rest + extra}
    if a.method == "inputs-check":
        ip = argparse.ArgumentParser()
        for flag, default in (("--run", None), ("--root", str(P)), ("--positives", None), ("--batch", "64")):
            ip.add_argument(flag, default=default, required=default is None)
        for name in ("red", "blue", "empty"):
            ip.add_argument(f"--{name}-net", default=str(getattr(ps, f"{name.upper()}_NET")))
        ip.add_argument("--edm2", default=str(ps.EDM2_DIR))
        args, _ = ip.parse_known_args(rest + extra)
        args.batch = int(args.batch)
        folder = ps.run_dir(args)
        ps.load_three = adapted_loader(strength, record, folder)
        inputs_check(args, strength, folder)
        return
    module = pi if a.method in ("methodA", "train") else plr
    args = module.build_parser().parse_args(["train" if a.method == "train" else "sample", *rest, *extra])
    folder = Path(args.root) / args.run
    ps.load_three = adapted_loader(strength, record, folder)
    if a.method == "train" and strength != 0.0:
        paper1_monitor.REFERENCE_DIR = folder / "monitor-reference-adapted"
        record["monitor_reference_dir"] = str(paper1_monitor.REFERENCE_DIR)
    (pi.cmd_train if a.method == "train" else module.cmd_sample)(args)
    print(json.dumps({k: v for k, v in record.items() if k != "rule"}), flush=True)


if __name__ == "__main__":
    main()
