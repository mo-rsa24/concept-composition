#!/usr/bin/env python3
"""Paper 1's joint-model rival (queue item P1-p): one EDM2 network trained directly on the joint scenes Method A learns from.

The question it answers: does composing two colour experts with a learned correction (Method A) beat simply training one model on
the same joint scenes? The rival is trained with the experts' own training code and recipe, so the only differences from a colour
expert are the data (joint scenes holding k red and k blue objects) and the label (two counts in place of one).

What is the same as the colour experts (read from /datasets/mmolefe/poe_repair_min/loop-6/m10/full/models/r-full/train.log and
2-classifier-guidance/scripts/method_search/m10_pod/run_ladder.sh): EDM2's train_edm2.py through edm2_scaled_ramp.py, preset
edm2-img64-xs (model channels 128, about 124 million weights, P_mean -0.8, P_std 1.6, reference rate 0.012, decay after 35,000
batches), batch 256 with 128 per pass, count labels on (--cond=True), seed 20261124, the power-function EMA's 0.100 snapshot.
What differs: the label is six numbers, red's count as a one-hot of 3 followed by blue's count as a one-hot of 3 (EDM2's dataset reads a
two-dimensional float label as a label vector, training/dataset.py _load_raw_labels), so the label layer has 6 inputs in place of 3
(1,536 more weights); the data is the joint pack Method A's candidate trained on, minus the same held-out tenth (paper1_interaction
.split_scenes, so both see the same 6,546 training scenes and are validated on the same 728); and the run length is a GPU-hour
budget (the candidate's 5.95 GPU-hours) in place of 2,000,896 images, with a snapshot every 250,880 images.

Which snapshot is kept: the one with the lowest held-out loss, measured exactly as Method A's (paper1_interaction.validation_set and
the same weighted squared error lambda(sigma) (D - x0)^2, the same 4 fixed noise draws per held-out scene), so the two validation
losses are on one scale. This is Method A's own rule: it also trains its full length and keeps its best-validation checkpoint.

Subcommands (folders absolute or under /datasets/mmolefe/poe_repair_min/paper1/):
  pack      the joint pack's training scenes to an EDM2 dataset zip <run>/joint-train.zip with the six-number labels; pack.json
  train     EDM2's training loop on that zip, stopped at the first status tick after --gpu-hours-stop; snapshots in <run>/edm2/
  validate  the held-out loss of every 0.100 snapshot; validation.json names the kept one
  sample    EDM2's 32-step Heun sampler at each seed's own starting noise (paper1_sample.starting_noise, as every other row), the
            label (k, k), writing <run>/count-<k>/<seed:06d>.png for paper1_sample.py contact and paper1_count_read.py read

  python paper1_joint_model.py pack --run paper1-joint-rival --positives paper1-pack-joint4-touching/s1
  python paper1_joint_model.py train --run paper1-joint-rival --gpu-hours-stop 5.95
  python paper1_joint_model.py validate --run paper1-joint-rival
  python paper1_joint_model.py sample --run paper1-joint-rival/rows --model paper1-joint-rival \\
      --split paper1-first-lone-red/split.json --set evaluation --side touching --counts 1,2,3
"""
import argparse
import json
import math
import os
import re
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paper1_sample as ps  # noqa: E402
import paper1_disc as pdisc  # noqa: E402
import paper1_interaction as pi  # noqa: E402

DEV = ps.DEV
RAMP_SCRIPT = HERE.parent / "method_search" / "edm2_scaled_ramp.py"

# The colour experts' recipe (see the docstring)
PRESET = "edm2-img64-xs"
BATCH, BATCH_GPU = 256, 128
SEED = 20261124
EMA_SUFFIX = "0.100"
# The run length: a GPU-hour budget, with the image count set past what that budget reaches so time is what stops the run
CANDIDATE_GPU_HOURS = 5.95          # paper1-methodA-joint4-w192-u48k/train.json: 21,402.4 seconds of training
DURATION = 4014080                  # 15,680 batches of 256; a 3090 reaches about 2.7 million in 5.95 hours
SNAPSHOT = 250880                   # 980 batches, a multiple of 1,024 as EDM2 needs; also the status interval, so the stop lands here
HARD_EXTRA_HOURS = 1.5              # the process is ended outright if it runs this long past the budget (a stuck stop)


def labels6(red_k, blue_k):
    """The rival's label: red's count as a one-hot of 3, then blue's. red_k and blue_k are (n,) integer tensors in 1 to 3."""
    return torch.cat([F.one_hot(red_k.long() - 1, 3), F.one_hot(blue_k.long() - 1, 3)], 1).float()


def resolve(args, path):
    return pdisc.resolve(args.root, path)


# ---------------------------------------------------------------------------------------------------------------------------------------
# pack


def cmd_pack(args):
    folder = ps.run_dir(args)
    pos_dir = resolve(args, args.positives)
    pics, counts, names = pdisc.load_folder(pos_dir)
    train_idx, val_idx = pi.split_scenes(pics, names)
    if {names[i] for i in train_idx} & {names[i] for i in val_idx}:
        raise SystemExit("a scene sits on both sides of the split")
    zpath = folder / "joint-train.zip"
    if zpath.exists():
        raise SystemExit(f"{zpath} exists; packs are not overwritten")
    labels = []
    with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_STORED) as z:
        for i in train_idx:
            z.write(pos_dir / names[i], names[i])
            k = int(counts[i])
            labels.append([names[i], labels6(torch.tensor([k]), torch.tensor([k]))[0].tolist()])
        z.writestr("dataset.json", json.dumps({"labels": labels}))
    record = {"positives": str(pos_dir), "scenes": len(names), "train_scenes": len(train_idx), "validation_scenes": len(val_idx),
              "train_per_count": {f"count-{k}": int((counts[train_idx] == k).sum()) for k in ps.COUNTS},
              "split_rule": "paper1_interaction.split_scenes, the rule Method A's candidate was trained under",
              "validation_names": [names[i] for i in val_idx], "zip": str(zpath),
              "label": "six numbers: one-hot of red's count, then one-hot of blue's count (both k for a joint pack scene)"}
    (folder / "pack.json").write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps({k: v for k, v in record.items() if k != "validation_names"}), flush=True)


# ---------------------------------------------------------------------------------------------------------------------------------------
# train


def train_command(args, folder, data):
    return [sys.executable, str(RAMP_SCRIPT), f"--outdir={folder / 'edm2'}", f"--data={data}", "--cond=True", f"--preset={PRESET}",
            f"--duration={args.duration}", f"--batch={BATCH}", f"--batch-gpu={args.batch_gpu}", f"--status={args.snapshot}",
            f"--snapshot={args.snapshot}", f"--checkpoint={args.duration}", f"--seed={SEED}"]


def cmd_train(args):
    folder = ps.run_dir(args)
    data = resolve(args, args.data) if args.data else folder / "joint-train.zip"
    if not data.is_file():
        raise SystemExit(f"no dataset zip at {data}; run pack first")
    for n, name in ((args.duration, "duration"), (args.snapshot, "snapshot")):
        if n % BATCH:
            raise SystemExit(f"--{name} must be a multiple of {BATCH}")
    if args.snapshot % 1024:
        raise SystemExit("--snapshot must be a multiple of 1,024 (EDM2)")
    (folder / "edm2").mkdir(exist_ok=True)
    budget = args.gpu_hours_stop * 3600
    cmd = train_command(args, folder, data)
    env = dict(os.environ, M7_NIMG=str(args.duration), M10_STOP_AFTER_SECONDS=str(budget))
    print(json.dumps({"stage": "joint-train", "command": cmd, "gpu_hours_stop": args.gpu_hours_stop, "edm2": str(args.edm2)}), flush=True)
    begin = time.time()
    with open(folder / "edm2" / "train.log", "a") as log:
        proc = subprocess.Popen(cmd, cwd=str(args.edm2), env=env, stdout=log, stderr=subprocess.STDOUT)
        try:
            rc = proc.wait(timeout=budget + HARD_EXTRA_HOURS * 3600)
        except subprocess.TimeoutExpired:
            proc.terminate()                                     # this process's own child only
            try:
                rc = proc.wait(timeout=300)
            except subprocess.TimeoutExpired:
                proc.kill()
                rc = proc.wait()
            rc = rc if rc else -9
    seconds = time.time() - begin
    snaps = snapshots(folder)
    record = {"returncode": rc, "seconds": round(seconds, 1), "gpu_hours": round(seconds / 3600, 3),
              "gpu_hours_stop": args.gpu_hours_stop, "candidate_gpu_hours": CANDIDATE_GPU_HOURS,
              "images_seen_at_last_snapshot": snaps[-1][0] * 1000 if snaps else 0, "snapshots": [str(p) for _, p in snaps],
              "recipe": {"preset": PRESET, "batch": BATCH, "batch_gpu": args.batch_gpu, "seed": SEED, "duration": args.duration,
                         "snapshot_and_status_every": args.snapshot, "ema": EMA_SUFFIX}, "device": ps.device_name()}
    (folder / "train.json").write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps(record), flush=True)
    if rc != 0:
        raise SystemExit(f"EDM2 training exited {rc}; see {folder / 'edm2' / 'train.log'}")


def snapshots(folder):
    """[(kimg, path)] of the 0.100 EMA snapshots under <run>/edm2/, in training order."""
    out = []
    for p in (Path(folder) / "edm2").glob(f"network-snapshot-*-{EMA_SUFFIX}.pkl"):
        m = re.match(r"network-snapshot-(\d+)-", p.name)
        out.append((int(m.group(1)), p))
    return sorted(out)


# ---------------------------------------------------------------------------------------------------------------------------------------
# validate


@torch.no_grad()
def joint_validation_loss(net, val, batch=128):
    """Mean of lambda(sigma) (D - x0)^2 over pixels, channels, pictures and draws: paper1_interaction.validation_loss's arithmetic
    with the rival's D in place of Method A's D_new."""
    x0, counts, sigma, noise = val
    total, n = 0.0, 0
    for i in range(0, len(x0), batch):
        xb, cb, sb = x0[i:i + batch].to(DEV), counts[i:i + batch].to(DEV), sigma[i:i + batch].to(DEV)
        xt = xb + sb.view(-1, 1, 1, 1) * noise[i:i + batch].to(DEV)
        d = net(xt, sb, labels6(cb, cb)).float()
        total += float((pi.loss_weight(sb.view(-1, 1, 1, 1)) * (d - xb) ** 2).sum())
        n += xb.numel()
    return total / max(1, n)


def weights(net):
    return sum(p.numel() for p in net.parameters())


def cmd_validate(args):
    folder = ps.run_dir(args)
    pack = json.loads((folder / "pack.json").read_text())
    pics, counts, names = pdisc.load_folder(pack["positives"])
    index = {name: i for i, name in enumerate(names)}
    val_idx = [index[n] for n in pack["validation_names"]]
    val = pi.validation_set(pics[val_idx], counts[val_idx])
    ps.use_edm2(args.edm2)
    curve, best = [], None
    for kimg, path in snapshots(folder):
        try:
            net, _ = ps.load_net(path)
        except Exception as error:                              # a snapshot cut off mid-write is skipped and recorded
            curve.append({"kimg": kimg, "snapshot": str(path), "error": repr(error)})
            continue
        v = joint_validation_loss(net, val)
        curve.append({"kimg": kimg, "snapshot": str(path), "validation_loss": round(v, 6)})
        if best is None or v < best["validation_loss"]:
            best = {"kimg": kimg, "snapshot": str(path), "validation_loss": v, "weights": weights(net)}
        print(json.dumps(curve[-1]), flush=True)
    if best is None:
        raise SystemExit("no readable snapshot")
    red, _ = ps.load_net(args.red_net)
    readable = [c for c in curve if "validation_loss" in c]
    record = {"kept": best["snapshot"], "kept_kimg": best["kimg"], "kept_validation_loss": round(best["validation_loss"], 6),
              "still_falling_at_last_snapshot": readable[-1]["kimg"] == best["kimg"],
              "weights": best["weights"], "red_expert_weights": weights(red),
              "weights_ratio_to_red_expert": round(best["weights"] / weights(red), 5),
              "validation_rule": "paper1_interaction.validation_set (seed 12345, 4 draws per held-out scene) and lambda(sigma) (D - x0)^2, "
                                 "as Method A's validation loss",
              "validation_scenes": len(val_idx), "curve": curve}
    cand = resolve(args, args.candidate_train)
    if cand.is_file():
        c = json.loads(cand.read_text())
        record["method_a_candidate"] = {"train_json": str(cand), "best_validation_loss": c.get("best_validation_loss"),
                                        "validation_loss_plain_sum": c.get("validation_loss_plain_sum"),
                                        "same_validation_scenes": sorted(c["settings"]["validation_names"]) == sorted(pack["validation_names"])}
    (folder / "validation.json").write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps({k: v for k, v in record.items() if k != "curve"}), flush=True)


# ---------------------------------------------------------------------------------------------------------------------------------------
# sample


@torch.no_grad()
def cmd_sample(args):
    folder = ps.run_dir(args)
    ps.use_edm2(args.edm2)
    if args.net:
        net_path = resolve(args, args.net)
    else:
        net_path = Path(json.loads((resolve(args, args.model) / "validation.json").read_text())["kept"])
    net, encoder = ps.load_net(net_path)
    t = ps.sigmas()
    counts = ps.parse_counts(args.counts)
    pictures, begin = 0, time.time()
    for k in counts:
        for batch in ps.batches(ps.seeds_for(args, k), args.batch):
            x, _ = ps.starting_noise(batch)
            kk = torch.full((len(batch),), k, device=DEV)
            labels = labels6(kk, kk)
            x = ps.heun(lambda z, s, step, second: net(z, s.expand(len(z)), labels).float(), x, t)
            ps.save(ps.to_uint8(encoder, x), folder / f"count-{k}", batch)
            pictures += len(batch)
    seconds = time.time() - begin
    ps.log_json(folder, "timing", {"stage": "joint-model-sample", "net": str(net_path), "counts": counts, "label": "(k, k)",
                                   "seed_choice": {"seeds": args.seeds, "split": args.split, "set": args.set, "side": args.side,
                                                   "limit": args.limit},
                                   "pictures": pictures, "seconds": round(seconds, 1),
                                   "seconds_per_picture": round(seconds / max(1, pictures), 4), "device": ps.device_name()})


# ---------------------------------------------------------------------------------------------------------------------------------------


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)

    def common(p):
        p.add_argument("--run", required=True, help="the run name; outputs go to <root>/<run>/")
        p.add_argument("--root", default=str(ps.PAPER1_ROOT))
        p.add_argument("--edm2", default=str(ps.EDM2_DIR), help="EDM2 checkout")
        return p

    p = common(sub.add_parser("pack"))
    p.add_argument("--positives", required=True, help="a pack folder of joint scenes, count-<k>/<index:06d>.png")

    p = common(sub.add_parser("train"))
    p.add_argument("--data", help="the dataset zip (default <run>/joint-train.zip)")
    p.add_argument("--gpu-hours-stop", type=float, default=CANDIDATE_GPU_HOURS,
                   help="end training at the first status tick past this many hours (default %(default)s, the candidate's)")
    p.add_argument("--duration", type=int, default=DURATION, help="EDM2's image count (default %(default)s, past the budget)")
    p.add_argument("--snapshot", type=int, default=SNAPSHOT, help="snapshot and status interval in images (default %(default)s)")
    p.add_argument("--batch-gpu", type=int, default=BATCH_GPU, help="images per pass (default %(default)s, as the experts)")

    p = common(sub.add_parser("validate"))
    p.add_argument("--red-net", default=str(ps.RED_NET), help="the red expert, for the weight-count comparison")
    p.add_argument("--candidate-train", default="paper1-methodA-joint4-w192-u48k/train.json",
                   help="Method A's candidate train.json, whose best validation loss is recorded beside the rival's")

    p = common(sub.add_parser("sample"))
    p.add_argument("--model", help="the training run folder; its validation.json names the kept snapshot")
    p.add_argument("--net", help="a snapshot pkl, in place of --model")
    p.add_argument("--batch", type=int, default=ps.BATCH)
    p.add_argument("--counts", default="1,2,3")
    p.add_argument("--seeds")
    p.add_argument("--split")
    p.add_argument("--set", choices=ps.SEED_SETS)
    p.add_argument("--side", choices=["touching", "apart"], default="touching")
    p.add_argument("--limit", type=int)
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.stage == "sample" and not (args.model or args.net):
        raise SystemExit("give --model <training run> or --net <snapshot pkl>")
    {"pack": cmd_pack, "train": cmd_train, "validate": cmd_validate, "sample": cmd_sample}[args.stage](args)


if __name__ == "__main__":
    main()
