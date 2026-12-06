#!/usr/bin/env python3
"""Paper 1, design D30: EDM2's train_edm2.py for the joint model trained from scratch on a subset (paper1_d30.py base-train).

Run from the EDM2 folder, as D5 runs method_search/edm2_scaled_ramp.py, with the same arguments and environment (M7_NIMG,
M10_SNAPSHOT_AT, M10_STOP_AFTER_SECONDS). It imports edm2_scaled_ramp, so D5's learning-rate ramp, snapshot schedule and stop rule
are that file's code applied unchanged, and then sets, for this process only:
  D30_MODE=d5        nothing more (D5's command; used by the checks as the reference)
  D30_MODE=plain     the loss is paper1_d30_edm2.AugEDM2Loss with augment off (D30's trainer without augmentation)
  D30_MODE=aug       the network is paper1_d30_edm2.AugPrecond and the loss AugEDM2Loss with augment on (D14's augmentation)
  D30_MODE=aug-none  as aug, with every picture's draw forced to "left as it is" (the checks only)
  D30_LOG=<path>     every accumulation round's draws and loss sum appended to this jsonl (modes plain, aug, aug-none)
  D30_DETERMINISTIC=1  cuDNN benchmarking off and deterministic algorithms (the checks only)
  D30_SLICE_NIMG=<n>   EDM2's slice_nimg: this invocation stops at the next checkpoint boundary n images on (the resume check only)
Every per-update seeding call EDM2 makes (torch_utils.misc.set_random_seed(seed, rank, cur_nimg)) is also recorded in
paper1_d30_edm2.STEP, which is how the loss knows the update's image count. EDM2's files are not changed.
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "method_search"))
sys.path.insert(0, os.getcwd())

import edm2_scaled_ramp  # noqa: E402,F401  (D5's patches, applied at import)
import torch  # noqa: E402
import torch_utils.misc as edm2_misc  # noqa: E402
import training.training_loop as loop  # noqa: E402
import train_edm2  # noqa: E402

sys.path.insert(0, str(HERE))
import paper1_d30_edm2 as d30  # noqa: E402

MODE = os.environ.get("D30_MODE", "")
if MODE not in ("d5", "plain", "aug", "aug-none"):
    raise SystemExit(f"D30_MODE must be d5, plain, aug or aug-none, not {MODE!r}")
DETERMINISTIC = os.environ.get("D30_DETERMINISTIC") == "1"
SLICE = int(os.environ.get("D30_SLICE_NIMG", "0") or 0)
d30._LOG["path"] = os.environ.get("D30_LOG") or None

_seed = edm2_misc.set_random_seed


def recording_seed(*args):
    d30.STEP["args"] = args
    return _seed(*args)


edm2_misc.set_random_seed = recording_seed
_inner = loop.training_loop


def d30_training_loop(**kw):
    if MODE in ("aug", "aug-none"):
        kw["network_kwargs"] = dict(kw["network_kwargs"], class_name="paper1_d30_edm2.AugPrecond")
    if MODE in ("plain", "aug", "aug-none"):
        kw["loss_kwargs"] = dict(kw["loss_kwargs"], class_name="paper1_d30_edm2.AugEDM2Loss", augment=MODE != "plain",
                                 force_none=MODE == "aug-none")
    if DETERMINISTIC:
        kw["cudnn_benchmark"] = False
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True, warn_only=True)
    if SLICE:
        kw["slice_nimg"] = SLICE
    print(f"D30: mode {MODE}; network {kw['network_kwargs']['class_name']}; loss {kw['loss_kwargs']['class_name']}"
          f"{'; deterministic' if DETERMINISTIC else ''}{f'; slice {SLICE} images' if SLICE else ''}", flush=True)
    return _inner(**kw)


loop.training_loop = d30_training_loop

if __name__ == "__main__":
    train_edm2.cmdline()
