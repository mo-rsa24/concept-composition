#!/usr/bin/env python3
"""Paper 1, design D30c: each side's better recipe, at a second training seed (artifacts/notes/paper-1-investigation/
review-experiment-designs.md, section "D30c: each side's better recipe, at a second training seed"; the owner's yes in commit
e8f72106). The bars, the identity and the prediction are the design's. This file trains; paper1_d30c_tries.py samples, builds the
blind sheet and reads it. It imports paper1_d30.py (commit f05dd1b6) and paper1_d14.py (commit 24ca8281) and changes neither on disk.

The four new trainings, each a second seed of a set on D30's sheet, by that set's recipe unchanged:
  joint n500-aug   the joint model on d0-n500 with flips and shifts: D30's base from scratch (D5's recipe, EDM2 in D30's augmented
                   mode), then EXP-G-06's layout fine-tune with augmentation.  Seed-0 set: paper1-d30-base-n500-aug and
                   paper1-d30-layout-n500-aug.  New: paper1-d30c-joint-base-n500-aug-s1, paper1-d30c-joint-ft-n500-aug-s1.
  joint n1000      the joint model on d0-n1000 without: D30's plain base, then the fine-tune.  Seed-0 set: paper1-d30-base-n1000 and
                   paper1-d30-layout-n1000.  New: paper1-d30c-joint-base-n1000-s1, paper1-d30c-joint-ft-n1000-s1.
  corr n500        the correction on d0-n500 without augmentation: D14's corr-train (with augmentation off it is D5's trainer; D14's
                   checks paper1-d14-checks/first-update/first-update-d0-n500.json show update 1 equal to D5's), then D11's fine-tune
                   through D14's ft-train.  Seed-0 set: D5's paper1-d5-corr-n500 and paper1-d14-layout-n500.  New:
                   paper1-d30c-corr-n500-s1, paper1-d30c-corr-ft-n500-s1.
  corr n1000-aug   the correction on d0-n1000 with flips and shifts: D14's corr-train --augment, then the fine-tune.  Seed-0 set:
                   paper1-d14-corr-n1000-aug and paper1-d14-layout-n1000-aug.  New: paper1-d30c-corr-n1000-aug-s1,
                   paper1-d30c-corr-ft-n1000-aug-s1.

Where each recipe sets its seed, and the second seed (every training stage's seed moves from its seed-0 value to the next integer;
nothing else is passed differently):
  joint base       paper1_joint_model.SEED = 20261124, which paper1_d30.base_command passes to EDM2's train_edm2.py as --seed: the
                   network's start (EDM2 seeds torch with it), the data sampler's order, and each update's sigma and noise
                   (torch_utils.misc.set_random_seed(seed, rank, cur_nimg)). Second seed 20261125. The augmentation draws of D30's
                   augmented base (paper1_d30_edm2.aug_generator) are seeded from (a fixed salt, the update's image count, the round)
                   and not from the seed, so they are the same positions in the stream; with the data order changed they fall on
                   other pictures. That is D30's recipe, kept.
  joint fine-tune  paper1_d30.FT_DRAW_SEED = 0: the draw generator (scenes, sigma, noise, the 3-in-10 layout drop, and with
                   augmentation paper1_d14.draw_aug from the same stream) and FT_DRAW_SEED + 5,000 for the rollout generator (unused by
                   the control draws). Second seed 1. The layout input starts at zero and draws nothing.
  correction       paper1_d14.py corr-train --seed, default paper1_d5.SEED = 0: torch.manual_seed before the network and centre head
                   are made, and the draw generator (scenes, sigma, noise); the augmentation generator is seeded from that
                   generator's state. Second seed 1 (--seed 1).
  correction ft    paper1_rollout_train.py train --seed, default 0, reached through paper1_d14.py ft-train's pass-through: the draw
                   generator (and + 5,000 the rollout generator, unused by the control variant); D14's augmentation draws come from the
                   same generator. Second seed 1 (--seed 1).
D26 (the correction's seeds 1 and 2 on all 6,546 scenes) moved only the correction's seed and kept the fine-tune's draws at 0; D30c
moves both stages' seeds on both sides, the same way on each side.

The joint model's recipe has no seed flag, so `joint` sets paper1_joint_model.SEED and paper1_d30.FT_DRAW_SEED for this process only
(refusing unless they are D30's 20261124 and 0 first), then runs paper1_d30.py's own subcommand. Every train.json it writes also
carries a "d30c" block with the seeds, and the fine-tune record's draws line names the seed used.

Identity before training (identity, run first in the checks job and again at the head of every training part; exits 1 on a failure):
  scenes        SHA-256 of the sorted scene list the training will use (paper1_d5.subset_names for the joint model, paper1_d14.scenes
                for the correction) against the seed-0 set's recorded list (its pack.json train_names, or its train.json
                settings.train_names), and the augmentation flag against the seed-0 set's record; both must be equal.
  settings      the resolved settings at seed 0 and at seed 1, diffed: the joint base's EDM2 command and environment as
                paper1_d30.base_command builds them (and the seed-0 command recorded in parts.jsonl), the joint fine-tune's constants,
                the correction's and its fine-tune's parsed argument lists. Pass: the seed is the only difference. Also the seed-0
                records' own values against the resolved ones (D5's corr-n500 record has other labels, design and trainer names,
                which are listed and decide nothing).
  code          each imported training module's git blob equals the pinned commit's (f05dd1b6 for the joint model, 24ca8281 for the
                correction).
Checks of the wrapper itself (launch_d30c.sh checks; the joint model is the only path that runs through new code):
  base, seed 0  a deterministic augmented smoke base of 4,096 images through `joint --as-seed 0` against D30's own check run
                paper1-d30-checks/base-a (same flags): every round's draws and loss sums equal, final weights and EMA within 1e-3
                relative (D5's RESUME_TOL), EDM2's printed seed 20261124.
  base, seed 1  the same at the second seed: EDM2's printed seed 20261125 and final weights more than 1e-3 apart (reported).
  ft, seed 0    a 40-update augmented fine-tune on D30's base-a through `joint --as-seed 0` against D30's check run ft-aug: every
                update's draws equal (scenes, sigma, layouts left out, augmentation), final weights within 1e-3 relative.
  ft, seed 1    the same at the second seed: the draws differ from update 1 on (reported).

Subcommands (outputs under /datasets/mmolefe/poe_repair_min/paper1/<run>/; nothing is overwritten):
  joint [--as-seed 0|1] <paper1_d30.py subcommand and its arguments>
  corr-train --cell <n500|n1000-aug> --run <run> [extra flags]      paper1_d14.py corr-train with D14's launcher's flags and --seed 1
  corr-ft --cell <cell> --run <run> [--zero] [extra flags]          paper1_d14.py ft-train with D14's launcher's flags, --start-run, --seed 1
  corr-check-start --cell <cell> --run <run> --zero-run <run>       paper1_d14.py ft-check-start on the new stage 1
  identity --cell <joint-n500-aug|joint-n1000|corr-n500|corr-n1000-aug> --run <run>
  base-compare-ref --run <run> --a <run> --ref <run> --expect <same|differ> --seed <n>
  ft-compare-ref --run <run> --a <run> --ref <run> --expect <same|differ>
Usage: launch_d30c.sh holds the real lines.
"""
import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "investigation"))
import paper1_sample as ps  # noqa: E402
import paper1_interaction as pi  # noqa: E402
import paper1_joint_model as pjm  # noqa: E402
import paper1_d5 as pd5  # noqa: E402
import paper1_d14 as pd14  # noqa: E402
import paper1_d30 as pd30  # noqa: E402
import paper1_rollout_train as prt  # noqa: E402

CODE = "D30c"
ROOT = ps.PAPER1_ROOT
REPO = HERE.parent.parent.parent
PREFIX = "paper1-d30c-"

# the seeds (see the docstring): seed index -> value
JOINT_BASE_SEED = {0: 20261124, 1: 20261125}     # paper1_joint_model.SEED -> EDM2 --seed
JOINT_FT_SEED = {0: 0, 1: 1}                     # paper1_d30.FT_DRAW_SEED
CORR_SEED = {0: 0, 1: 1}                         # paper1_d14.py corr-train --seed
CORR_FT_SEED = {0: 0, 1: 1}                      # paper1_rollout_train.py train --seed (through paper1_d14.py ft-train)
NEW = 1                                          # the second seed's index

JOINT_CELLS = ("n500-aug", "n1000")
CORR_CELLS = ("n500", "n1000-aug")
PART = 22                                        # one-day parts, as D30's and D14's launchers
MICRO = 2                                        # D14's launcher
PLAN = "paper1-p1bz-ca-cb-prep/plan/plan.json"   # D14's launcher: D11's 13,000 updates
RESUME_TOL = pd30.RESUME_TOL

PINNED = {"f05dd1b6": ["paper1_d30.py", "paper1_d30_edm2.py", "paper1_d30_edm2_train.py", "paper1_d5.py", "paper1_d14.py",
                       "paper1_joint_model.py", "paper1_g06_joint_layout.py", "paper1_d11_layout.py", "paper1_rollout_train.py",
                       "paper1_interaction.py", "paper1_sample.py", "../method_search/edm2_scaled_ramp.py"],
          "24ca8281": ["paper1_d14.py", "paper1_d5.py", "paper1_d11_layout.py", "paper1_rollout_train.py", "paper1_interaction.py",
                       "paper1_sample.py", "paper1_disc.py"]}


def joint_base_run(cell):
    return f"paper1-d30c-joint-base-{cell}-s1"


def joint_ft_run(cell):
    return f"paper1-d30c-joint-ft-{cell}-s1"


def corr_run(cell):
    return f"paper1-d30c-corr-{cell}-s1"


def corr_ft_run(cell):
    return f"paper1-d30c-corr-ft-{cell}-s1"


def seed0_folders(kind, cell):
    if kind == "joint":
        return ROOT / f"paper1-d30-base-{cell}", ROOT / f"paper1-d30-layout-{cell}"
    return pd14.stage1_folder(cell), ROOT / f"paper1-d14-layout-{cell}"


def sha_names(names):
    return hashlib.sha256("\n".join(sorted(names)).encode()).hexdigest()


def write_json(path, rec):
    Path(path).write_text(json.dumps(rec, indent=1) + "\n")


def refuse_outside(run):
    if not run.startswith(PREFIX):
        raise SystemExit(f"D30c writes only to {PREFIX}* folders, not {run}")


def diff(a, b, skip=()):
    keys = sorted(set(a) | set(b))
    return {k: [a.get(k, "<absent>"), b.get(k, "<absent>")] for k in keys if k not in skip and a.get(k, "<absent>") != b.get(k, "<absent>")}


# ---------------------------------------------------------------------------------------------------------------------------------------
# the joint model: paper1_d30.py's subcommands with the seed set for this process


def set_joint_seed(index):
    if pjm.SEED != JOINT_BASE_SEED[0] or pd30.FT_DRAW_SEED != JOINT_FT_SEED[0]:
        raise SystemExit(f"D30's seeds are {pjm.SEED} and {pd30.FT_DRAW_SEED}, not the {JOINT_BASE_SEED[0]} and {JOINT_FT_SEED[0]} "
                         "recorded here")
    pjm.SEED = JOINT_BASE_SEED[index]
    pd30.FT_DRAW_SEED = JOINT_FT_SEED[index]
    block = {"design": CODE, "seed_index": index, "base_seed_edm2": pjm.SEED, "fine_tune_draw_seed": pd30.FT_DRAW_SEED,
             "fine_tune_rollout_seed": pd30.FT_DRAW_SEED + prt.ROLLOUT_SEED_OFFSET,
             "how": "paper1_joint_model.SEED and paper1_d30.FT_DRAW_SEED set for this process by paper1_d30c.py"}
    original = pd30.write_json

    def recording(path, rec):
        if Path(path).name == "train.json":
            rec = dict(rec, d30c=block)
            if isinstance(rec.get("recipe"), dict) and isinstance(rec["recipe"].get("draws"), str):
                rec["recipe"] = dict(rec["recipe"], draws=rec["recipe"]["draws"].replace("seed 0)", f"seed {pd30.FT_DRAW_SEED})"))
        original(path, rec)

    pd30.write_json = recording
    return block


def cmd_joint(argv):
    ap = argparse.ArgumentParser(prog="paper1_d30c.py joint")
    ap.add_argument("--as-seed", type=int, choices=(0, 1), default=NEW)
    known, rest = ap.parse_known_args(argv)
    if "--run" not in rest:
        raise SystemExit("give --run")
    refuse_outside(rest[rest.index("--run") + 1])
    if rest and rest[0] in ("ft-train", "ft-check-start") and "--base-run" not in rest:
        raise SystemExit("give --base-run: paper1_d30's default base is the seed-0 set's")
    if "--base-run" in rest and not rest[rest.index("--base-run") + 1].startswith((PREFIX, "paper1-d30-checks/")):
        raise SystemExit("--base-run must name a D30c folder or D30's check base")
    print(json.dumps({"d30c": set_joint_seed(known.as_seed)}), flush=True)
    pd30.main(rest)


# ---------------------------------------------------------------------------------------------------------------------------------------
# the correction: paper1_d14.py's subcommands with D14's launcher's flags and the second seed


def corr_train_args(cell, run, seed_index, extra=()):
    subset, augment = pd14.CELLS[cell]
    args = ["corr-train", "--run", run, "--subset", subset, *(["--augment"] if augment else []), "--micro-batches", str(MICRO),
            "--resume", "--part-hours", str(PART)]
    if seed_index != 0:
        args += ["--seed", str(CORR_SEED[seed_index])]
    return args + list(extra)


def corr_ft_args(cell, run, seed_index, start_run=None, zero=False, extra=()):
    if zero:
        args = ["ft-train", "--cell", cell, "--run", run, "--updates", "0", "--no-wandb", "--eval-every", "0"]
    else:
        args = ["ft-train", "--cell", cell, "--run", run, "--updates-from", PLAN, "--resume", "--part-hours", str(PART), "--eval-every", "0"]
    if start_run:
        args += ["--start-run", start_run]
    if seed_index != 0:
        args += ["--seed", str(CORR_FT_SEED[seed_index])]
    return args + list(extra)


def cmd_corr_train(argv):
    ap = argparse.ArgumentParser(prog="paper1_d30c.py corr-train")
    ap.add_argument("--cell", choices=CORR_CELLS, required=True)
    ap.add_argument("--run", required=True)
    known, extra = ap.parse_known_args(argv)
    refuse_outside(known.run)
    if known.run != corr_run(known.cell):
        raise SystemExit(f"cell {known.cell}'s correction goes to {corr_run(known.cell)}")
    args = corr_train_args(known.cell, known.run, NEW, extra)
    print(json.dumps({"d30c": {"paper1_d14.py": args}}), flush=True)
    pd14.main(args)


def cmd_corr_ft(argv):
    ap = argparse.ArgumentParser(prog="paper1_d30c.py corr-ft")
    ap.add_argument("--cell", choices=CORR_CELLS, required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--zero", action="store_true")
    known, extra = ap.parse_known_args(argv)
    refuse_outside(known.run)
    args = corr_ft_args(known.cell, known.run, NEW, start_run=corr_run(known.cell), zero=known.zero, extra=extra)
    print(json.dumps({"d30c": {"paper1_d14.py": args}}), flush=True)
    pd14.main(args)


def cmd_corr_check_start(argv):
    ap = argparse.ArgumentParser(prog="paper1_d30c.py corr-check-start")
    ap.add_argument("--cell", choices=CORR_CELLS, required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--zero-run", required=True)
    known = ap.parse_args(argv)
    refuse_outside(known.run)
    args = ["ft-check-start", "--cell", known.cell, "--run", known.run, "--zero-run", known.zero_run, "--start-run", corr_run(known.cell)]
    print(json.dumps({"d30c": {"paper1_d14.py": args}}), flush=True)
    pd14.main(args)


# ---------------------------------------------------------------------------------------------------------------------------------------
# identity


def code_unchanged():
    out = {}
    for commit, files in PINNED.items():
        for f in files:
            path = (HERE / f).resolve()
            rel = path.relative_to(REPO)
            here = subprocess.run(["git", "-C", str(REPO), "hash-object", str(path)], capture_output=True, text=True).stdout.strip()
            then = subprocess.run(["git", "-C", str(REPO), "rev-parse", f"{commit}:{rel}"], capture_output=True, text=True).stdout.strip()
            out[f"{commit}:{rel}"] = {"equal": bool(here) and here == then, "blob": here}
    return out


def sha_file(p):
    return pd5.sha256_file(p) if Path(p).exists() else None


def joint_identity(cell, folder):
    subset, augment = pd30.CELLS[cell]
    base0, ft0 = seed0_folders("joint", cell)
    proto = pd30.protocol_and_counts()
    names = pd5.subset_names(subset, proto)
    pack0 = json.loads((base0 / "pack.json").read_text())
    t_base0, t_ft0 = json.loads((base0 / "train.json").read_text()), json.loads((ft0 / "train.json").read_text())
    scenes = {"new_sha256": sha_names(names), "seed0_sha256": sha_names(pack0["train_names"]), "new_scenes": len(names),
              "seed0_scenes": len(pack0["train_names"]), "seed0_record": str(base0 / "pack.json"),
              "note": "the fine-tune reads the same list (paper1_d5.load_scenes calls subset_names)"}
    scenes["equal"] = scenes["new_sha256"] == scenes["seed0_sha256"]
    aug = {"new": augment, "seed0_base": t_base0["augment"], "seed0_fine_tune": t_ft0["augment"]}
    aug["equal"] = augment == t_base0["augment"] == t_ft0["augment"]
    # the base: EDM2's command and environment as paper1_d30.base_command builds them, at seed 0 and seed 1
    ns = argparse.Namespace(images=pd5.JOINT_IMAGES, snapshot_at=None, status=None, checkpoint_images=pd5.JOINT_CHECKPOINT_IMAGES,
                            batch_gpu=pd30.BATCH_GPU, part_hours=float(PART), slice_nimg=None, deterministic=False)
    mode = "aug" if augment else "plain"
    resolved = {}
    where = folder / "resolved"
    where.mkdir(exist_ok=True)
    for index in (0, 1):
        pjm.SEED = JOINT_BASE_SEED[index]
        cmd, env, at, _ = pd30.base_command(where, where / "joint-train.zip", ns, mode)
        flags = dict(c.split("=", 1) for c in cmd[2:] if not c.startswith(("--outdir", "--data")))
        resolved[index] = {**flags, "python": cmd[0], "script_sha256": sha_file(cmd[1]), "D30_MODE": env["D30_MODE"],
                           "M7_NIMG": env["M7_NIMG"], "M10_SNAPSHOT_AT": env["M10_SNAPSHOT_AT"],
                           "M10_STOP_AFTER_SECONDS": env["M10_STOP_AFTER_SECONDS"]}
    pjm.SEED = JOINT_BASE_SEED[0]
    part0 = json.loads((base0 / "parts.jsonl").read_text().splitlines()[0])
    c0 = part0["command"]
    recorded0 = {**dict(c.split("=", 1) for c in c0[2:] if not c.startswith(("--outdir", "--data"))), "python": c0[0],
                 "script_sha256": sha_file(c0[1]), "D30_MODE": part0["D30_MODE"], "M7_NIMG": str(part0["M7_NIMG"]),
                 "M10_SNAPSHOT_AT": ",".join(str(v) for v in part0["snapshots_at"]),
                 "M10_STOP_AFTER_SECONDS": str(part0["part_hours"] * 3600)}
    base = {"seed0_vs_seed1": diff(resolved[0], resolved[1]), "seed0_recorded_vs_seed1": diff(recorded0, resolved[1]),
            "seed0_recorded_vs_seed0_resolved": diff(recorded0, resolved[0]), "seed0_record": str(base0 / "parts.jsonl"),
            "seed0_script": c0[1], "resolved_seed1": resolved[1]}
    want = {"--seed": [str(JOINT_BASE_SEED[0]), str(JOINT_BASE_SEED[1])]}
    base["pass"] = base["seed0_vs_seed1"] == want and base["seed0_recorded_vs_seed1"] == want and not base["seed0_recorded_vs_seed0_resolved"]
    # the fine-tune: paper1_d30's constants at seed 0 and seed 1, and the seed-0 record against them
    def ft_resolved(index):
        return {"cell": cell, "subset": subset, "augment": augment, "updates": pd30.FT_UPDATES, "batch": pd30.FT_BATCH,
                "micro_batches": pd30.FT_MICRO, "lr": pd30.FT_LR, "betas": list(pd30.FT_BETAS), "ema_std": pd30.FT_EMA_STD,
                "snap_every": pd30.FT_SNAP_EVERY, "part_hours": PART, "draw_seed": JOINT_FT_SEED[index],
                "rollout_seed": JOINT_FT_SEED[index] + prt.ROLLOUT_SEED_OFFSET, "base": "the cell's own base run's kept snapshot"}
    r = t_ft0["recipe"]
    rec0 = {"cell": t_ft0["cell"], "subset": t_ft0["subset"], "augment": t_ft0["augment"], "updates": t_ft0["updates"], "batch": r["batch"],
            "micro_batches": r["micro_batches"], "lr": r["lr"], "betas": r["betas"], "ema_std": r["ema_std"],
            "snap_every": sorted({c["update"] for c in t_ft0["validation_curve"]})[1],
            "draw_seed": 0 if "seed 0)" in r["draws"] else r["draws"]}
    ft = {"seed0_vs_seed1": diff(ft_resolved(0), ft_resolved(1)),
          "seed0_recorded_vs_seed0_resolved": diff(rec0, ft_resolved(0), skip=("part_hours", "rollout_seed", "base")),
          "seed0_record": str(ft0 / "train.json")}
    ft["pass"] = (ft["seed0_vs_seed1"] == {"draw_seed": [0, 1], "rollout_seed": [5000, 5001]} and not ft["seed0_recorded_vs_seed0_resolved"])
    return scenes, aug, {"base": base, "fine_tune": ft}


def corr_identity(cell, folder):
    subset, augment = pd14.CELLS[cell]
    s1_0, ft0 = seed0_folders("corr", cell)
    t0, tf0 = json.loads((s1_0 / "train.json").read_text()), json.loads((ft0 / "train.json").read_text())
    st0 = t0["settings"]
    _, _, names, _, vnames, _ = pd14.scenes(subset)
    scenes = {"new_sha256": sha_names(names), "seed0_sha256": sha_names(st0["train_names"]), "new_scenes": len(names),
              "seed0_scenes": len(st0["train_names"]), "seed0_record": str(s1_0 / "train.json")}
    scenes["equal"] = scenes["new_sha256"] == scenes["seed0_sha256"]
    aug = {"new": augment, "seed0_stage1": bool(st0.get("augment", False)), "seed0_fine_tune": bool(tf0["settings"]["augment"])}
    aug["equal"] = augment == aug["seed0_stage1"] == aug["seed0_fine_tune"]
    # stage 1: the parsed corr-train arguments at seed 0 and seed 1, and the seed-0 record against the seed-1 values
    parser = pd14.build_parser()
    parsed = {i: vars(parser.parse_args(corr_train_args(cell, corr_run(cell), i))) for i in (0, 1)}
    a1 = argparse.Namespace(**parsed[1])
    new_settings = {"subset": a1.subset, "augment": bool(a1.augment), "train_scenes": len(names), "train_per_count": pd14.SUBSET_PER_COUNT[subset],
                    "validation_file": str(pd5.VALIDATION), "validation_scenes": len(vnames), "updates": a1.updates, "val_every": a1.val_every,
                    "patience": a1.patience, "batch": pi.BATCH, "lr": pi.LR, "betas": list(pi.BETAS), "seed": a1.seed, "width": pd5.WIDTH,
                    "centre_weight": pd5.CENTRE_WEIGHT, "centre_maps": str(pi.CENTRE_MAPS), "P_mean": pi.P_MEAN, "P_std": pi.P_STD,
                    "sigma_data": pi.SIGMA_DATA, "red_net": a1.red_net, "blue_net": a1.blue_net, "empty_net": a1.empty_net,
                    "recipe_from": str(pd5.CENTRE_RUN / "train.json"), "micro_batches": int(a1.micro_batches)}
    rec0 = {k: st0.get(k, "<absent>") for k in new_settings if k not in ("augment", "micro_batches")}
    rec0.update(augment=bool(st0.get("augment", False)), micro_batches=t0["micro_batches"])
    labels = {k: v for k, v in st0.items() if k not in new_settings and k != "train_names" and not isinstance(v, (dict, list))}
    stage1 = {"parsed_seed0_vs_seed1": diff(parsed[0], parsed[1]), "seed0_recorded_vs_seed1": diff(rec0, new_settings),
              "seed0_labels_not_compared": labels, "seed0_record": str(s1_0 / "train.json")}
    if augment:
        stage1["augmentation_seed0_vs_new"] = diff({k: st0["augmentation"][k] for k in ("p", "shift", "salt")},
                                                   {"p": pd14.AUG_P, "shift": [-pd14.AUG_SHIFT, pd14.AUG_SHIFT], "salt": pd14.AUG_SALT.decode()})
    if cell == "n500":
        fu = json.loads((ROOT / "paper1-d14-checks" / "first-update" / "first-update-d0-n500.json").read_text())
        stage1["d5_trainer_identity"] = {"file": str(ROOT / "paper1-d14-checks/first-update/first-update-d0-n500.json"),
                                         "passed": fu["passed"], "rule": fu["rule"]}
    stage1["pass"] = (stage1["parsed_seed0_vs_seed1"] == {"seed": [0, 1]} and stage1["seed0_recorded_vs_seed1"] == {"seed": [0, 1]}
                      and not stage1.get("augmentation_seed0_vs_new") and stage1.get("d5_trainer_identity", {}).get("passed", True))
    # stage 2: the arguments paper1_rollout_train.py train receives through paper1_d14.py ft-train, at seed 0 and seed 1
    tp = prt.build_parser()

    def prt_args(index):
        a = corr_ft_args(cell, corr_ft_run(cell), index, start_run=corr_run(cell))[1:]
        a = [x for i, x in enumerate(a) if not (x in ("--cell", "--start-run") or (i > 0 and a[i - 1] in ("--cell", "--start-run")))]
        return vars(tp.parse_args(["train", "--variant", "control", "--start", str(ROOT / corr_run(cell)), *a]))

    p0, p1 = prt_args(0), prt_args(1)
    plan = json.loads((ROOT / PLAN).read_text())
    sf0 = tf0["settings"]
    new_ft = {"variant": p1["variant"], "updates": int(plan["updates"]), "batch": p1["batch"], "lr": p1["lr"], "seed": p1["seed"],
              "val_every": p1["val_every"], "red_net": p1["red_net"], "blue_net": p1["blue_net"], "empty_net": p1["empty_net"],
              "subset": subset, "augment": augment, "train_scenes": len(names), "micro_batches": plan.get("per_variant", {}).get("control", {}).get("micro_batches")}
    rec_ft0 = {k: sf0.get(k) for k in new_ft if k != "micro_batches"}
    rec_ft0["micro_batches"] = tf0["micro_batches"]
    stage2 = {"parsed_seed0_vs_seed1": diff(p0, p1), "seed0_recorded_vs_seed1": diff(rec_ft0, new_ft), "seed0_record": str(ft0 / "train.json"),
              "seed0_start": sf0["start"], "new_start": str(ROOT / corr_run(cell)),
              "note": "the start differs by construction: each seed's fine-tune starts from its own stage 1"}
    stage2["pass"] = stage2["parsed_seed0_vs_seed1"] == {"seed": [0, 1]} and stage2["seed0_recorded_vs_seed1"] == {"seed": [0, 1]}
    return scenes, aug, {"stage1": stage1, "fine_tune": stage2}


def cmd_identity(args):
    folder = ps.run_dir(args)
    kind, cell = args.cell.split("-", 1)
    scenes, aug, settings = (joint_identity if kind == "joint" else corr_identity)(cell, folder)
    code = code_unchanged()
    out = {"design": CODE, "cell": args.cell, "scene_list": scenes, "augmentation_flag": aug, "settings": settings,
           "code_unchanged": {"all_equal": all(v["equal"] for v in code.values()), "files": code},
           "rule": "pass: the sorted scene list's SHA-256 and the augmentation flag equal the seed-0 set's; the resolved settings differ "
                   "from seed 0's only in the seed; the training modules equal the pinned commits'"}
    out["passed"] = bool(scenes["equal"] and aug["equal"] and all(v["pass"] for v in settings.values()) and out["code_unchanged"]["all_equal"])
    target = folder / f"identity-{args.cell}.json"
    if target.exists():
        old = json.loads(target.read_text())
        target = folder / f"identity-{args.cell}-{len(list(folder.glob(f'identity-{args.cell}*.json')))}.json"
        out["earlier"] = old.get("passed")
    write_json(target, out)
    print(f"D30c identity {args.cell}: scene list SHA-256 {scenes['new_sha256']} (seed 0: {scenes['seed0_sha256']}), "
          f"{scenes['new_scenes']} scenes; augmentation {aug['new']} (seed 0: {aug}); settings differences seed 0 to seed 1: "
          + json.dumps({k: v.get("seed0_vs_seed1", v.get("parsed_seed0_vs_seed1")) for k, v in settings.items()})
          + f"; code unchanged {out['code_unchanged']['all_equal']}; passed {out['passed']}", flush=True)
    print(json.dumps({k: v for k, v in out.items() if k != "code_unchanged"}, indent=1), flush=True)
    if not out["passed"]:
        raise SystemExit(1)


# ---------------------------------------------------------------------------------------------------------------------------------------
# checks of the wrapper against D30's own check runs


def edm2_seed(edm2_dir):
    m = re.findall(r'"seed":\s*(\d+)', (Path(edm2_dir) / "train.log").read_text())
    return int(m[0]) if m else None


def cmd_base_compare_ref(args):
    folder = ps.run_dir(args)
    a, ref = Path(args.root) / args.a, Path(args.root) / args.ref
    ta, tr = (json.loads((x / "train.json").read_text()) for x in (a, ref))
    last = f"training-state-{ta['images'] // 1000:07d}.pt"
    sa, sr = pd30.load_state_file(a / "edm2" / last), pd30.load_state_file(ref / "edm2" / last)
    ra, rr = pd30.round_log(a / "edm2"), pd30.round_log(ref / "edm2")
    key = lambda r: [r["nimg"], r["round"], r.get("applied"), r.get("dx_sum"), r.get("dy_sum")]
    fa = torch.cat([v.flatten().double() for v in sa["net"].values()])
    fr = torch.cat([v.flatten().double() for v in sr["net"].values()])
    ea = torch.cat([v.flatten().double() for e in sa["ema"]["emas"] for v in e.values()])
    er = torch.cat([v.flatten().double() for e in sr["ema"]["emas"] for v in e.values()])
    out = {"a": str(a), "ref": str(ref), "expect": args.expect, "images": [ta["images"], tr["images"]],
           "edm2_seed": [edm2_seed(a / "edm2"), edm2_seed(ref / "edm2")], "seed_wanted": args.seed,
           "rounds": [len(ra), len(rr)], "draws_equal": [key(r) for r in ra] == [key(r) for r in rr],
           "loss_sums_max_abs": max(abs(x["loss_sum"] - y["loss_sum"]) for x, y in zip(ra, rr)) if len(ra) == len(rr) else None,
           "relative_weight_difference": pd30.rel(fa, fr), "relative_ema_difference": pd30.rel(ea, er),
           "d30c_block": ta.get("d30c")}
    if args.expect == "same":
        out["rule"] = f"same: EDM2's seed is {args.seed}, every round's draws equal, final weights and EMA within {RESUME_TOL} relative"
        out["passed"] = bool(out["edm2_seed"][0] == args.seed == out["edm2_seed"][1] and out["draws_equal"]
                             and out["relative_weight_difference"] < RESUME_TOL and out["relative_ema_difference"] < RESUME_TOL)
    else:
        out["rule"] = f"differ: EDM2's seed is {args.seed} and the final weights are more than {RESUME_TOL} apart"
        out["passed"] = bool(out["edm2_seed"][0] == args.seed and out["relative_weight_difference"] > RESUME_TOL)
    write_json(folder / f"base-compare-{args.expect}.json", out)
    print(json.dumps(out, indent=1), flush=True)
    if not out["passed"]:
        raise SystemExit(1)


def cmd_ft_compare_ref(args):
    folder = ps.run_dir(args)
    a, ref = Path(args.root) / args.a, Path(args.root) / args.ref
    la = [json.loads(ln) for ln in (a / "updates.jsonl").read_text().splitlines() if ln]
    lr = [json.loads(ln) for ln in (ref / "updates.jsonl").read_text().splitlines() if ln]
    key = lambda r: [r["update"], r["draw"], r["layouts_left_out"], r.get("aug")]
    sa, sr = (torch.load(x / "resume.pt", map_location="cpu", weights_only=False) for x in (a, ref))
    fa = torch.cat([v.flatten().double() for v in sa["net"].values() if v.is_floating_point()])
    fr = torch.cat([v.flatten().double() for v in sr["net"].values() if v.is_floating_point()])
    first_diff = next((x["update"] for x, y in zip(la, lr) if key(x) != key(y)), None)
    out = {"a": str(a), "ref": str(ref), "expect": args.expect, "updates": [sa["state"]["update"], sr["state"]["update"]],
           "draws_equal": [key(r) for r in la] == [key(r) for r in lr], "first_update_with_other_draws": first_diff,
           "relative_weight_difference": pd30.rel(fa, fr),
           "d30c_block": json.loads((a / "train.json").read_text()).get("d30c") if (a / "train.json").exists() else None}
    if args.expect == "same":
        out["rule"] = f"same: every update's draws equal, final weights within {RESUME_TOL} relative"
        out["passed"] = bool(out["draws_equal"] and out["updates"][0] == out["updates"][1] and out["relative_weight_difference"] < RESUME_TOL)
    else:
        out["rule"] = "differ: the draws differ from update 1"
        out["passed"] = first_diff == 1
    write_json(folder / f"ft-compare-{args.expect}.json", out)
    print(json.dumps(out, indent=1), flush=True)
    if not out["passed"]:
        raise SystemExit(1)


# ---------------------------------------------------------------------------------------------------------------------------------------


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    passthrough = {"joint": cmd_joint, "corr-train": cmd_corr_train, "corr-ft": cmd_corr_ft, "corr-check-start": cmd_corr_check_start}
    if argv and argv[0] in passthrough:
        return passthrough[argv[0]](argv[1:])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--run", required=True)
        p.add_argument("--root", default=str(ROOT))
        return p

    p = common(sub.add_parser("identity"))
    p.add_argument("--cell", choices=[f"joint-{c}" for c in JOINT_CELLS] + [f"corr-{c}" for c in CORR_CELLS], required=True)
    p = common(sub.add_parser("base-compare-ref"))
    p.add_argument("--a", required=True)
    p.add_argument("--ref", required=True)
    p.add_argument("--expect", choices=("same", "differ"), required=True)
    p.add_argument("--seed", type=int, required=True)
    p = common(sub.add_parser("ft-compare-ref"))
    p.add_argument("--a", required=True)
    p.add_argument("--ref", required=True)
    p.add_argument("--expect", choices=("same", "differ"), required=True)
    args = ap.parse_args(argv)
    refuse_outside(args.run)
    {"identity": cmd_identity, "base-compare-ref": cmd_base_compare_ref, "ft-compare-ref": cmd_ft_compare_ref}[args.cmd](args)


if __name__ == "__main__":
    main()
