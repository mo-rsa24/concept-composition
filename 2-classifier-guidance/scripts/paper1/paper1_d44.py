#!/usr/bin/env python3
"""Paper 1, design D44: Colored MNIST, the correction against a joint model on the same seen half, DCFM's number beside
(artifacts/notes/paper-1-investigation/review-experiment-designs.md, section "D44: Colored MNIST, the correction against a joint
model on the same seen half, DCFM's number beside", under the heading "2026-12-07 08:20 UTC: two comparisons against DCFM", commit
dbeffc68; the owner's yes, joint-model baseline included, at 497c21d7). The question, the bars, the identity and the prediction are
the design's and are copied into the constants below before any picture is drawn; this file writes numbers and the comparisons
against those bars, not a verdict. It imports paper1_sample.py, paper1_interaction.py and paper1_joint_model.py and changes none
of them.

Choices the design leaves open, fixed here before anything trains:
  Colours     DCFM names only red and yellow (Figure 5's caption, p. 6) and prints no RGB values, so the ten colours are fixed in
              PALETTE below: red, green, blue, yellow, magenta, cyan, orange, rose, violet, grey, every pair at least 127 apart in
              RGB (0 to 255). A digit is coloured as the design says: the MNIST pixels above 0.5 take the colour's RGB, every other
              pixel is black.
  Seen half   seen-combinations.json (committed beside this file as paper1-d44-seen-combinations.json): digit d is seen in the
              colours (perm[d] + j) mod 10, j = 0 to 4, perm a permutation of 0 to 9 from numpy's default_rng(TABLE_SEED); each
              digit in 5 colours, each colour on 5 digits. DCFM's minimum coverage (Eq. 2, p. 3) is (1 + 9 + 9) / 100 = 0.19; the
              coverage here is 0.50 and every digit and colour is seen (marginal coverage 1).
  Images      training: each of MNIST's 60,000 training digits coloured with one of its digit's 5 seen colours, uniformly
              (default_rng(TRAIN_COLOUR_SEED)); real unseen reference: each of the 10,000 test digits coloured with one of its
              digit's 5 unseen colours (UNSEEN_TEST_SEED); real seen reference: the same test digits with one of the 5 seen colours
              (SEEN_TEST_SEED), for the seen-half FID. Padded with 2 black pixels on every side to 32 by 32 for training and
              sampling; every read crops the 28 by 28 centre back out.
  Held out    every tenth training picture, by paper1_interaction.split_scenes (identical pictures kept on one side), is held out
              of every training here, the experts' included, so all five networks see the same pictures; the held-out tenth is
              the validation set of the correction and of the joint model (paper1_interaction.validation_set: seed 12345, 4 fixed
              noise draws per picture), and its first 300 pictures are the real held-out set of D5b's copying measure.
  Experts     the colour experts' EDM2 recipe (method_search/m10_pod/run_ladder.sh, "full"): train_edm2.py through
              edm2_scaled_ramp.py, preset edm2-img64-xs, batch 256, seed 20261124, 2,000,896 images with the ramp scaled to that
              length (M7_NIMG), 0.100 power-function EMA snapshots at the four quarters (M10_SNAPSHOT_AT), the final snapshot kept.
              Here at 32 by 32; 64 pictures per pass (EDM2 accumulates them into the same 256); a training-state file every 250,880
              images so a part stopped at its time budget resumes (EDM2's own resume, M10_STOP_AFTER_SECONDS). Labels: the digit
              expert an integer digit (EDM2's one-hot of 10), the colour expert an integer colour, the unconditioned model none
              (--cond=False). The plain sum is D_digit + D_colour - D_uncond.
  Joint       the same recipe, data and length; the label is twenty numbers, the digit's one-hot of 10 then the colour's one-hot of
              10. EDM2's label layer is one linear map of the label (networks_edm2.py line 253), so the two halves enter through
              two separate embeddings added together, as P1-p's six-number label does. Read at its final snapshot (the experts'
              rule); every quarter's validation loss is written, and if the lowest is not the final, that snapshot is sampled too
              and reported beside, deciding nothing.
  Correction  D5's correction recipe (paper1_d5.py: Method A's delta at width 192, batch 64, Adam 2e-4 with betas (0.9, 0.99),
              seed 0, up to 16,000 updates, validation every 250 updates and at update 0, interaction.pt keeps the lowest
              validation loss, patience 8,000) without the centre head (no layout: a digit has no second object to place). delta
              is paper1_interaction.InteractionNet built under torch.manual_seed(seed) exactly as Method A's, with the first layer
              of its conditioning replaced afterwards by one reading the 32 noise features and the twenty label numbers; its
              twelve input channels are c_in x, D_digit, D_colour and D_uncond. The loss is paper1_interaction.training_loss's
              arithmetic with the digit expert told the digit and the colour expert the colour (checks: equal to the original at
              updates 1 to 3). Every update draws picture indices, sigma and noise from one CPU generator seeded with the seed, in
              that order, as cmd_train. resume.pt every 250 updates and at a part's end.
  Sampling    EDM2's 32-step Heun (paper1_sample.heun) from each seed's own starting noise (EDM2's StackedRandomGenerator at
              32 by 32, times sigma_max 80). The correction is applied twice per step (paper1_interaction.interaction_denoiser's
              applications 2, the sealed recipe's correction_applications and D5's sampling); single try, no repair.
  Seeds       picture i (0 to 99) of combination (d, c) is seed 440,000 + 100 (10 d + c) + i, for the 50 unseen and the 50 seen
              combinations; written to paper1-d44-splits.json before sampling. None falls in the sealed range 90,000 to 91,999.
  Scorer      a digit classifier (a small CNN, SCORER_*) trained on MNIST's 60,000 grayscale training digits, colour removed (each
              digit's pixels above 0.5 as 1, the rest 0), so it never sees a colour, let alone an unseen pair. A picture's stroke
              is its pixels whose largest channel exceeds STROKE_THRESHOLD of 255; the classifier reads the stroke as 1 and 0; the
              colour is the mean RGB of the stroke pixels mapped to the nearest PALETTE colour (no stroke: no colour, so not right).
  FID         Inception-v3 2048 features of the TF-ported 2015-12-05 FID network in pytorch-fid's packaging
              (FID_WEIGHTS, already on /datasets), through D46's loader (paper1_d46.fid_inception, a strict load of every weight,
              and paper1_d46.fid_features, pictures upscaled to 299 by bilinear resampling); 5,000 generated against 5,000 real
              (half A of the reference, FID_HALF_SEED), the floor FID(half A, half B); the same on the seen half. Before any
              generated picture is scored, fid-check reads the real-against-real FID of the two held-out halves (unseen and seen
              references) and passes only if both are finite and at most FID_FLOOR_MAX; read refuses to start until it has passed.
  Copying     D5b's measure: a picture is a near-copy when its root-mean-square pixel distance (0 to 1 scale, over the 28 by 28 by 3
              crop) to its nearest training picture is below the smallest such distance among the 300 real held-out pictures;
              copying share is near-copies over the pictures read (5,000).

The split option (--split, before the subcommand). d44 (the default) is everything above, D44's own run and files. d44c is design
D44c (review-experiment-designs.md, "2026-12-07 10:25 UTC: D44b ... and D44c ...", commit 0f73b4ab): only the seen table changes,
digit d seen in colours d and d + 1 and digit 9 in grey only (19 seen, 81 unseen); a training digit takes one of its digit's seen
colours uniformly and a test digit one of its unseen colours uniformly (numpy's default_rng with the same seeds, drawn as
floor(u * number of choices)); every other setting is D44's. Folders paper1-d44c-*, committed files paper1-d44c-*.json, the
scorer is D44's own scorer.pt (only its check is run on D44c's references), the bootstrap is over the 81 (or 19) combinations,
and CoInD's printed rows stand beside the read.

Subcommands (outputs under /datasets/mmolefe/poe_repair_min/paper1/<run>/; nothing is overwritten):
  splits      (CPU, no output folder) the seen table, colour assignments, split and seeds; --write writes the two committed json
              files beside this script, otherwise compares them with the committed ones and exits 1 on a difference
  data        the pictures (data.npz) and EDM2's four dataset zips, after splits' comparison passes
  scorer      trains the digit classifier and runs the scorer check (exits 1 below SCORER_MIN)
  checks      the data pipeline through EDM2's own dataset class, the correction's loss and validation against
              paper1_interaction's at updates 1 to 3, the joint validation loss against paper1_joint_model's, the zero-correction
              identity with stand-in networks, the correction's resume (straight against stopped and resumed), EDM2's resume
              (straight against sliced and resumed) and a timing run
  edm2-train  one EDM2 training part (--model digit | colour | uncond | joint); exits 75 when the part ended before the run did
  wait        waits for other trainings' final snapshots (a correction part started beside the experts)
  corr-train  one correction training part; exits 75 when the part ended before the run did
  joint-validate  every quarter snapshot's validation loss; validation.json
  identity    the design's identity: the correction's output set to zero reproduces the plain sum's pictures exactly at 8 seeds
  sample      one system on one set of seeds (--system plain | corr | joint, --set unseen | seen)
  fid-check   the FID network loads strictly, gives 2,048 features, and the two real halves' FID is finite and small (unseen and
              seen references); fid-check.json
  read        every number the design names, the bars' comparisons, DCFM's and CoInD's printed rows beside
Usage: launch_d44.sh holds the real lines.
"""
import argparse
import copy
import hashlib
import json
import math
import os
import subprocess
import sys
import time
import zipfile
from io import BytesIO
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paper1_sample as ps  # noqa: E402
import paper1_interaction as pi  # noqa: E402
import paper1_joint_model as pjm  # noqa: E402
import paper1_d46 as d46  # noqa: E402  (its FID loader only)

DEV = ps.DEV
ROOT = ps.PAPER1_ROOT
EDM2_DIR = ps.EDM2_DIR
RAMP_SCRIPT = HERE.parent / "method_search" / "edm2_scaled_ramp.py"
D30_TRAIN_SCRIPT = HERE / "paper1_d30_edm2_train.py"
MNIST_RAW = Path(os.environ.get("MNIST_RAW", "/datasets/mmolefe/raw/mnist"))
SEEN_JSON = HERE / "paper1-d44-seen-combinations.json"
SPLITS_JSON = HERE / "paper1-d44-splits.json"
DATA_RUN, TRAIN_RUN, SAMPLE_RUN, READ_RUN = "paper1-d44-data", "paper1-d44-train", "paper1-d44-samples", "paper1-d44-read"
D44_SCORER = Path("/datasets/mmolefe/poe_repair_min/paper1/paper1-d44-data/scorer/scorer.pt")
SPLIT = "d44"
SPLITS = {"d44": {"prefix": "paper1-d44", "seen": 50, "design": "review-experiment-designs.md, D44 (commit dbeffc68)"},
          "d44c": {"prefix": "paper1-d44c", "seen": 19,
                   "design": "review-experiment-designs.md, D44c (commit 0f73b4ab), on D44's code (D44 at commit dbeffc68)"}}


def use_split(name):
    """Point every folder and committed file at one split; d44 leaves D44's names as they are."""
    global SPLIT, DATA_RUN, TRAIN_RUN, SAMPLE_RUN, READ_RUN, SEEN_JSON, SPLITS_JSON
    SPLIT = name
    pre = SPLITS[name]["prefix"]
    DATA_RUN, TRAIN_RUN, SAMPLE_RUN, READ_RUN = f"{pre}-data", f"{pre}-train", f"{pre}-samples", f"{pre}-read"
    SEEN_JSON, SPLITS_JSON = HERE / f"{pre}-seen-combinations.json", HERE / f"{pre}-splits.json"

# ---------------------------------------------------------------------------------------------------------------------------------------
# The data, fixed before anything trains

PALETTE = (("red", (255, 0, 0)), ("green", (0, 255, 0)), ("blue", (0, 0, 255)), ("yellow", (255, 255, 0)),
           ("magenta", (255, 0, 255)), ("cyan", (0, 255, 255)), ("orange", (255, 128, 0)), ("rose", (255, 0, 128)),
           ("violet", (128, 0, 255)), ("grey", (128, 128, 128)))
RGB = np.array([c for _, c in PALETTE], np.uint8)
TABLE_SEED, TRAIN_COLOUR_SEED, UNSEEN_TEST_SEED, SEEN_TEST_SEED, FID_HALF_SEED = 4401, 4402, 4403, 4404, 4405
STROKE_GREY = 0.5            # the design: MNIST pixels above 0.5 take the colour
PAD, SIDE, RES = 2, 28, 32
SEED_BASE, PER_COMBO = 440000, 100
IDENTITY_COMBOS = 8          # the identity's 8 seeds: the first seed of the first 8 unseen combinations
COPY_HELD_OUT = 300          # D5b's real held-out set size
DCFM_C_MIN = (1 + 9 + 9) / 100

# EDM2 recipe (the colour experts', run_ladder.sh "full")
PRESET, BATCH, SEED = "edm2-img64-xs", 256, 20261124
NIMG = 2000896
QUARTERS = (500224, 1000448, 1500672, 2000896)
STATUS = 250112              # run_ladder.sh: nimg / 8 / 256 * 256
CHECKPOINT = 250880          # a training-state file every 980 updates (a multiple of 1,024 and of 256), for resumable parts
BATCH_GPU = 64
EMA_SUFFIX = "0.100"
MODELS = ("digit", "colour", "uncond", "joint")

# The correction (D5's recipe without the centre head)
CORR_WIDTH, CORR_BATCH, CORR_LR, CORR_SEED = 192, 64, 2e-4, 0
CORR_UPDATES, CORR_VAL_EVERY, CORR_PATIENCE = 16000, 250, 8000
APPLICATIONS = 2
LABEL_DIM = 20

# The scorer
STROKE_THRESHOLD = 0.25      # a generated pixel is stroke when its largest channel exceeds 0.25 of 255
SCORER_SEED, SCORER_EPOCHS, SCORER_BATCH, SCORER_LR = 0, 3, 128, 1e-3

# Checks, fixed before any check is run
RESUME_TOL = 1e-3            # D5's, relative L2 of the final weights
CHECK_SEED = 7

# The bars and the scorer check, copied from the design before any picture is drawn:
#   "Scorer check, before any generated picture is read: on the 10,000 real coloured test digits of unseen pairs, both right on at
#    least 0.97. A scorer below that is fixed before the read."
#   "The correction against the joint model, on the share of the 5,000 with both attributes right, with a bootstrap over the 50
#    combinations. Supports the correction: ahead by at least 0.05 with the 95 percent interval above 0, and its unseen FID no more
#    than 10 percent above the joint model's. Against: the joint model ahead by at least 0.05. Null: otherwise. Beside it, deciding
#    nothing: the plain sum on the same reads (what the correction adds), and the copying share of each system, with the D14 and D30
#    rule (above 0.10, a system's result cannot carry the claim)."
SCORER_MIN = 0.97
BAR_LEAD = 0.05
BAR_FID_RATIO = 1.10
COPY_LIMIT = 0.10
BOOTSTRAP, BOOTSTRAP_SEED = 10000, 4406
BAR_TEXT = ("Supports the correction: ahead by at least 0.05 with the 95 percent interval above 0, and its unseen FID no more than 10 "
            "percent above the joint model's. Against: the joint model ahead by at least 0.05. Null: otherwise.")
PREDICTION = ("plain sum both right on about 0.7 of the unseen pictures, the correction about 0.85, the joint model about 0.8; unseen "
              "FID about 10 to 20 for all three; a surprise would be the plain sum at 0.95 or above")

# FID: the file D46 uses, checked by size before loading
FID_WEIGHTS = Path("/datasets/mmolefe/poe_repair_min/loop-12/weights/pt_inception-2015-12-05-6726825d.pth")
FID_WEIGHTS_BYTES = 95628359
FID_FLOOR_MAX = 5.0           # fid-check: real half A against real half B must be finite and at most this, fixed before it is read

# Printed numbers beside ours (deciding nothing)
DCFM_ROWS = {"source": "Morshed and Boddeti, ICML 2026, arXiv 2606.10153, Table 1, p. 7: FID on seen (FIDo) and unseen (FID*) "
                       "combinations, 10 holders, coverage 1/2; their split draw, FID network and image count are not printed",
             "columns": ["IID FIDo", "IID FID*", "Non-IID FIDo", "Non-IID FID*"],
             "rows": {"FedFlow": [9.41, 20.83, 15.02, 20.02], "FedFlow+L": [12.37, 18.65, 15.81, 17.12],
                      "DDM": [8.19, 25.19, 7.46, 17.98], "DDM+L": [9.03, 16.38, 7.99, 18.84], "DFD": [8.81, 29.71, 7.02, 38.27],
                      "DFD+L": [9.58, 19.13, 8.17, 31.36], "DCFM-A": [8.53, 11.41, 7.33, 9.29], "DCFM-B": [9.32, 12.24, 8.49, 9.15]},
             "table_4_p9": {"plain baselines, mean FID*": 25.33, "DCFM-A, mean FID*": 10.35}}
COIND_ROWS_D44C = {"source": "Gaudi et al., ICLR 2025, arXiv 2503.01145: percent of unseen pairs with digit and colour both right, "
                             "Colored MNIST, diagonal partial support (D44c's split rule); their palette, scorer and networks",
                   "rows": {"LACE (Figure 4a, p. 8; Table 3, p. 19)": 10.85, "Composed GLIDE (same)": 7.40,
                            "CoInD lambda 1.0 (same)": 52.38, "CoInD's upper bound minimised directly (Table 3, p. 19)": 23.44,
                            "plain conditional model (Table 7a, p. 32)": 33.14, "CoInD as a conditional model, lambda 0.5 (Table 7a, p. 32)": 68.82}}
COIND_ROWS = {"source": "Gaudi et al., ICLR 2025, arXiv 2503.01145, Figure 4a, p. 8: conformity score CS (percent of samples with "
                        "every attribute right) of the AND composition on unseen pairs, Colored MNIST under diagonal partial support "
                        "(each digit seen with 2 colours, 9 with 1: 19 of 100 pairs seen, appendix D.5, p. 23); their classifier "
                        "(digit 98.93 percent, colour 100, Table 10, p. 24) and their own palette",
              "rows": {"LACE": 10.85, "Composed GLIDE": 7.40, "CoInD (lambda 1.0)": 52.38}}


# ---------------------------------------------------------------------------------------------------------------------------------------
# helpers


def folder_of(run):
    return ROOT / run


def new_folder(run):
    """The run folder, which must hold no file yet except what a launcher put there (nothing is overwritten)."""
    f = folder_of(run)
    f.mkdir(parents=True, exist_ok=True)
    return f


def sha(arr):
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=1) + "\n")


def load_mnist(kind):
    raw = (MNIST_RAW / f"{kind}-images-idx3-ubyte").read_bytes()
    lab = (MNIST_RAW / f"{kind}-labels-idx1-ubyte").read_bytes()
    n = int.from_bytes(raw[4:8], "big")
    if int.from_bytes(raw[:4], "big") != 2051 or int.from_bytes(lab[:4], "big") != 2049 or int.from_bytes(lab[4:8], "big") != n:
        raise SystemExit(f"MNIST {kind} headers are not idx images and labels of one length")
    images = np.frombuffer(raw, np.uint8, offset=16).reshape(n, 28, 28)
    labels = np.frombuffer(lab, np.uint8, offset=8).astype(np.int64)
    return images, labels


def seen_table():
    if SPLIT == "d44c":                                      # CoInD's diagonal: digit d in colours d and d + 1, digit 9 in grey only
        seen = np.zeros((10, 10), bool)
        for d in range(10):
            seen[d, d] = True
            if d < 9:
                seen[d, d + 1] = True
        return seen, None
    perm = np.random.default_rng(TABLE_SEED).permutation(10)
    seen = np.zeros((10, 10), bool)
    for d in range(10):
        for j in range(5):
            seen[d, (perm[d] + j) % 10] = True
    return seen, perm


def colour_lists(seen):
    """(10, 5) arrays: each digit's seen colours and its unseen colours, ascending (d44c: lists of arrays of different lengths)."""
    if SPLIT != "d44":
        return [np.flatnonzero(seen[d]) for d in range(10)], [np.flatnonzero(~seen[d]) for d in range(10)]
    return (np.array([np.flatnonzero(seen[d]) for d in range(10)]), np.array([np.flatnonzero(~seen[d]) for d in range(10)]))


def assign(labels, allowed, seed):
    if SPLIT != "d44":                                       # a different number of choices per digit
        lens = np.array([len(a) for a in allowed])
        j = np.floor(np.random.default_rng(seed).random(len(labels)) * lens[labels]).astype(np.int64)
        return np.array([allowed[d][k] for d, k in zip(labels, j)], dtype=np.int64)
    j = np.random.default_rng(seed).integers(0, 5, size=len(labels))
    return allowed[labels, j]


def colourise(grey, colours):
    """(n, 28, 28) uint8 digits and (n,) colour indices to (n, 28, 28, 3) uint8: pixels above 0.5 take the colour, the rest black."""
    mask = (grey.astype(np.float32) / 255.0) > STROKE_GREY
    return (mask[..., None] * RGB[colours][:, None, None, :]).astype(np.uint8)


def pad32(x):
    return np.pad(x, ((0, 0), (PAD, PAD), (PAD, PAD), (0, 0)))


def crop28(x):
    """(n, 32, 32, 3) to the 28 by 28 centre."""
    return x[:, PAD:PAD + SIDE, PAD:PAD + SIDE]


def to_model(x_uint8_nhwc):
    """uint8 (n, h, w, 3) to EDM2's pixel scale, (n, 3, h, w) float on -1 to 1 (StandardRGBEncoder.encode_latents)."""
    return torch.from_numpy(np.ascontiguousarray(x_uint8_nhwc)).permute(0, 3, 1, 2).float() / 127.5 - 1


def seeds_for(combos):
    return [(int(d), int(c), SEED_BASE + PER_COMBO * (10 * int(d) + int(c)) + i) for d, c in combos for i in range(PER_COMBO)]


# ---------------------------------------------------------------------------------------------------------------------------------------
# splits


def build_splits(with_pictures=False):
    """Everything that fixes the data, from MNIST and the seeds above. Returns (record for the committed json, arrays)."""
    seen, perm = seen_table()
    if SPLIT == "d44" and not ((seen.sum(1) == 5).all() and (seen.sum(0) == 5).all()):
        raise SystemExit("the seen table is not 5 per digit and 5 per colour")
    if SPLIT == "d44c" and not (seen.sum() == 19 and (seen.sum(1) > 0).all() and (seen.sum(0) > 0).all()
                                and np.flatnonzero(seen[:, 0]).tolist() == [0]):
        raise SystemExit("the D44c table is not 19 seen, every digit and colour seen, red on digit 0 only")
    seen_l, unseen_l = colour_lists(seen)
    seen_combos = [(d, int(c)) for d in range(10) for c in seen_l[d]]
    unseen_combos = [(d, int(c)) for d in range(10) for c in unseen_l[d]]
    tr_x, tr_d = load_mnist("train")
    te_x, te_d = load_mnist("t10k")
    tr_c = assign(tr_d, seen_l, TRAIN_COLOUR_SEED)
    te_cu = assign(te_d, unseen_l, UNSEEN_TEST_SEED)
    te_cs = assign(te_d, seen_l, SEEN_TEST_SEED)
    train_col = colourise(tr_x, tr_c)
    pics = torch.from_numpy(pad32(train_col))
    names = [f"{i:06d}.png" for i in range(len(tr_d))]
    train_idx, val_idx = pi.split_scenes(pics, names)
    train_idx, val_idx = np.array(train_idx), np.array(val_idx)
    half = np.random.default_rng(FID_HALF_SEED).permutation(len(te_d))
    half_a, half_b = np.sort(half[:5000]), np.sort(half[5000:])
    sets = {"unseen": seeds_for(unseen_combos), "seen": seeds_for(seen_combos)}
    identity = [sets["unseen"][PER_COMBO * j] for j in range(IDENTITY_COMBOS)]
    sseen = {tuple(x) for x in seen_combos}

    def per_combo(digits, colours):
        counts = np.zeros((10, 10), int)
        np.add.at(counts, (digits, colours), 1)
        return counts

    ctr = per_combo(tr_d[train_idx], tr_c[train_idx])
    cu, cs = per_combo(te_d, te_cu), per_combo(te_d, te_cs)
    all_seeds = [s for v in sets.values() for _, _, s in v]
    record = {
        "design": SPLITS[SPLIT]["design"],
        "palette": {n: list(c) for n, c in PALETTE},
        "palette_min_pair_distance": round(float(min(np.linalg.norm(RGB[i].astype(float) - RGB[j].astype(float))
                                                    for i in range(10) for j in range(i + 1, 10))), 3),
        "table_seed": TABLE_SEED, "row_shifts": perm.tolist() if perm is not None else None,
        "seen_colours_per_digit": {str(d): seen_l[d].tolist() for d in range(10)},
        "counts": {
            "seen_combinations": len(seen_combos), "unseen_combinations": len(unseen_combos),
            "seen_and_unseen_overlap": len(sseen & {tuple(x) for x in unseen_combos}),
            "coverage": len(seen_combos) / 100, "dcfm_minimum_coverage_eq2_p3": DCFM_C_MIN,
            "digits_seen": int((seen.sum(1) > 0).sum()), "colours_seen": int((seen.sum(0) > 0).sum()),
            "training_pictures": int(len(train_idx)), "held_out_pictures": int(len(val_idx)),
            "training_and_held_out_overlap": int(len(set(train_idx.tolist()) & set(val_idx.tolist()))),
            "training_pictures_of_unseen_combinations": int(sum(ctr[d, c] for d, c in unseen_combos)),
            "held_out_pictures_of_unseen_combinations": int(sum(per_combo(tr_d[val_idx], tr_c[val_idx])[d, c] for d, c in unseen_combos)),
            "training_pictures_per_seen_combination_min_max": [int(min(ctr[d, c] for d, c in seen_combos)),
                                                                int(max(ctr[d, c] for d, c in seen_combos))],
            "unseen_reference_pictures": int(len(te_d)),
            "unseen_reference_pictures_of_seen_combinations": int(sum(cu[d, c] for d, c in seen_combos)),
            "unseen_reference_per_combination_min_max": [int(min(cu[d, c] for d, c in unseen_combos)),
                                                         int(max(cu[d, c] for d, c in unseen_combos))],
            "seen_reference_pictures_of_unseen_combinations": int(sum(cs[d, c] for d, c in unseen_combos)),
            "fid_half_a": int(len(half_a)), "fid_half_b": int(len(half_b)),
            "fid_halves_overlap": int(len(set(half_a.tolist()) & set(half_b.tolist()))),
            "seeds_unseen": len(sets["unseen"]), "seeds_seen": len(sets["seen"]),
            "seeds_shared_between_sets": len({s for *_, s in sets["unseen"]} & {s for *_, s in sets["seen"]}),
            "seeds_in_sealed_range_90000_91999": sum(90000 <= s <= 91999 for s in all_seeds)},
        "split_rule": "paper1_interaction.split_scenes over the coloured, padded training pictures named <index:06d>.png",
        "seeds_rule": "seed = 440000 + 100 (10 digit + colour) + i, i = 0 to 99",
        "identity_seeds": identity,
        "copy_held_out": "the first 300 held-out pictures in index order",
        "sha256": {"train_colours": sha(tr_c), "held_out_indices": sha(val_idx), "unseen_test_colours": sha(te_cu),
                   "seen_test_colours": sha(te_cs), "fid_half_a": sha(half_a), "mnist_train_images": sha(tr_x),
                   "mnist_test_images": sha(te_x), "coloured_training_pictures": sha(train_col)},
        "seeds": sets,
    }
    seen_record = {"design": record["design"], "colour_names": [n for n, _ in PALETTE], "rgb": RGB.tolist(),
                   "seen": seen_combos, "unseen": unseen_combos,
                   "rule": ("digit d seen in colours (row_shifts[d] + j) mod 10, j 0..4" if perm is not None else
                            "digit d seen in colours d and d + 1, digit 9 in colour 9 (grey) only"),
                   "row_shifts": perm.tolist() if perm is not None else None}
    arrays = None
    if with_pictures:
        arrays = {"train_x": train_col, "train_digit": tr_d, "train_colour": tr_c, "train_idx": train_idx, "val_idx": val_idx,
                  "test_digit": te_d, "test_unseen_x": colourise(te_x, te_cu), "test_unseen_colour": te_cu,
                  "test_seen_x": colourise(te_x, te_cs), "test_seen_colour": te_cs, "fid_half_a": half_a, "fid_half_b": half_b,
                  "mnist_train_grey": tr_x, "mnist_test_grey": te_x}
    return record, seen_record, arrays


def check_counts(record):
    c = record["counts"]
    bad = [k for k in ("seen_and_unseen_overlap", "training_and_held_out_overlap", "training_pictures_of_unseen_combinations",
                       "held_out_pictures_of_unseen_combinations", "unseen_reference_pictures_of_seen_combinations",
                       "seen_reference_pictures_of_unseen_combinations", "fid_halves_overlap", "seeds_shared_between_sets",
                       "seeds_in_sealed_range_90000_91999") if c[k] != 0]
    n = SPLITS[SPLIT]["seen"]
    if bad or c["seen_combinations"] != n or c["unseen_combinations"] != 100 - n:
        raise SystemExit(f"split counts that must be 0 are not: {bad}")


def cmd_splits(args):
    record, seen_record, _ = build_splits()
    check_counts(record)
    if args.write:
        for path, obj in ((SEEN_JSON, seen_record), (SPLITS_JSON, record)):
            if path.exists():
                raise SystemExit(f"{path} exists; compare without --write")
            write_json(path, obj)
        print(json.dumps(record["counts"]), flush=True)
        return
    for path, obj in ((SEEN_JSON, seen_record), (SPLITS_JSON, record)):
        if json.loads(path.read_text()) != json.loads(json.dumps(obj)):
            raise SystemExit(f"{path} differs from what the generator builds now")
    print(json.dumps({"committed_files_equal": True, **record["counts"]}), flush=True)


# ---------------------------------------------------------------------------------------------------------------------------------------
# data


def write_zip(path, pictures, names, labels=None):
    if path.exists():
        raise SystemExit(f"{path} exists; nothing is overwritten")
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as z:
        for name, pic in zip(names, pictures):
            buf = BytesIO()
            Image.fromarray(pic, "RGB").save(buf, format="PNG")
            z.writestr(name, buf.getvalue())
        if labels is not None:
            z.writestr("dataset.json", json.dumps({"labels": [[n, lab] for n, lab in zip(names, labels)]}))


def zip_labels(model, digit, colour):
    if model == "digit":
        return [int(d) for d in digit]
    if model == "colour":
        return [int(c) for c in colour]
    if model == "joint":
        return [np.concatenate([np.eye(10)[d], np.eye(10)[c]]).astype(float).tolist() for d, c in zip(digit, colour)]
    return None


def cmd_data(args):
    folder = new_folder(args.run)
    record, seen_record, arr = build_splits(with_pictures=True)
    check_counts(record)
    for path, obj in ((SEEN_JSON, seen_record), (SPLITS_JSON, record)):
        if json.loads(path.read_text()) != json.loads(json.dumps(obj)):
            raise SystemExit(f"{path} differs from what the generator builds now; the data is not written")
    npz = folder / "data.npz"
    if npz.exists():
        raise SystemExit(f"{npz} exists")
    np.savez(npz, **arr)
    tr = arr["train_idx"]
    padded = pad32(arr["train_x"][tr])
    names = [f"{i:06d}.png" for i in tr]
    for model in MODELS:
        write_zip(folder / f"{model}.zip", padded, names, zip_labels(model, arr["train_digit"][tr], arr["train_colour"][tr]))
    write_json(folder / "seen-combinations.json", seen_record)
    write_json(folder / "data.json", {"counts": record["counts"], "sha256": record["sha256"],
                                      "zips": {m: str(folder / f"{m}.zip") for m in MODELS}, "npz": str(npz),
                                      "committed_files": [str(SEEN_JSON), str(SPLITS_JSON)],
                                      "npz_sha256": hashlib.sha256(npz.read_bytes()).hexdigest()})
    print(json.dumps(record["counts"]), flush=True)


def load_data():
    return dict(np.load(ROOT / DATA_RUN / "data.npz"))


# ---------------------------------------------------------------------------------------------------------------------------------------
# scorer


class DigitNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.f = nn.Sequential(nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                               nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                               nn.Flatten(), nn.Linear(64 * 7 * 7, 128), nn.ReLU(), nn.Linear(128, 10))

    def forward(self, x):
        return self.f(x)


def stroke_of(x):
    """(n, 28, 28, 3) uint8 pictures to their stroke masks (n, 28, 28) bool: largest channel above STROKE_THRESHOLD of 255."""
    return x.max(-1).astype(np.float32) / 255.0 > STROKE_THRESHOLD


@torch.no_grad()
def score(net, x):
    """(n, 28, 28, 3) uint8 to (digit, colour) predictions; colour -1 where a picture has no stroke pixel."""
    stroke = stroke_of(x)
    digits = []
    for i in range(0, len(x), 1000):
        digits.append(net(torch.from_numpy(stroke[i:i + 1000]).float()[:, None].to(DEV)).argmax(1).cpu())
    digit = torch.cat(digits).numpy()
    n = stroke.sum((1, 2))
    mean_rgb = (x.astype(np.float64) * stroke[..., None]).sum((1, 2)) / np.maximum(n, 1)[:, None]
    colour = np.linalg.norm(mean_rgb[:, None, :] - RGB[None].astype(np.float64), axis=2).argmin(1)
    colour[n == 0] = -1
    return digit, colour


def load_scorer():
    net = DigitNet().to(DEV)
    net.load_state_dict(torch.load(D44_SCORER, map_location=DEV))   # D44's scorer, for every split
    return net.eval()


def cmd_scorer(args):
    folder = new_folder(args.run)
    if SPLIT != "d44":                                       # D44's scorer, checked on this split's real references
        if (folder / "scorer-check.json").exists():
            raise SystemExit("scorer-check.json exists")
        out = scorer_check(load_scorer(), load_data(), grey_acc=None)
        out["scorer"] = str(D44_SCORER)
        write_json(folder / "scorer-check.json", out)
        print(json.dumps(out), flush=True)
        if not out["scorer_check_passes"]:
            raise SystemExit(f"scorer check failed: {out['unseen']['both_right']} below {SCORER_MIN}")
        return
    if (folder / "scorer.pt").exists():
        raise SystemExit("scorer.pt exists")
    d = load_data()
    torch.manual_seed(SCORER_SEED)
    net = DigitNet().to(DEV)
    opt = torch.optim.Adam(net.parameters(), lr=SCORER_LR)
    x = torch.from_numpy(d["mnist_train_grey"].astype(np.float32) / 255.0 > STROKE_GREY).float()[:, None]
    y = torch.from_numpy(d["train_digit"])
    gen = torch.Generator().manual_seed(SCORER_SEED)
    for epoch in range(SCORER_EPOCHS):
        order = torch.randperm(len(x), generator=gen)
        for i in range(0, len(x), SCORER_BATCH):
            b = order[i:i + SCORER_BATCH]
            loss = F.cross_entropy(net(x[b].to(DEV)), y[b].to(DEV))
            opt.zero_grad()
            loss.backward()
            opt.step()
        print(json.dumps({"epoch": epoch + 1, "last_loss": round(float(loss), 5)}), flush=True)
    net.eval()
    torch.save(net.state_dict(), folder / "scorer.pt")
    with torch.no_grad():
        xt = torch.from_numpy(d["mnist_test_grey"].astype(np.float32) / 255.0 > STROKE_GREY).float()[:, None].to(DEV)
        grey_acc = float((net(xt).argmax(1).cpu().numpy() == d["test_digit"]).mean())
    out = scorer_check(net, d, grey_acc)
    write_json(folder / "scorer-check.json", out)
    print(json.dumps(out), flush=True)
    if not out["scorer_check_passes"]:
        raise SystemExit(f"scorer check failed: both right {out['unseen']['both_right']} on the real unseen pictures, below {SCORER_MIN}")


def scorer_check(net, d, grey_acc):
    out = {"scorer_min": SCORER_MIN, "stroke_threshold": STROKE_THRESHOLD,
           "mnist_test_digit_accuracy_colour_removed": None if grey_acc is None else round(grey_acc, 5)}
    for name, xs, cs in (("unseen", d["test_unseen_x"], d["test_unseen_colour"]), ("seen", d["test_seen_x"], d["test_seen_colour"])):
        dg, co = score(net, xs)
        out[name] = {"pictures": int(len(xs)), "digit_right": round(float((dg == d["test_digit"]).mean()), 5),
                     "colour_right": round(float((co == cs).mean()), 5),
                     "both_right": round(float(((dg == d["test_digit"]) & (co == cs)).mean()), 5)}
    out["scorer_check_passes"] = out["unseen"]["both_right"] >= SCORER_MIN
    return out


# ---------------------------------------------------------------------------------------------------------------------------------------
# the correction: network, loss, validation, denoisers


def build_delta(width, cond_dim=LABEL_DIM):
    """paper1_interaction.InteractionNet built as Method A's under the caller's seed; for cond_dim other than 3 the conditioning's
    first layer is replaced afterwards by one reading the 32 noise features and cond_dim label numbers."""
    model = pi.InteractionNet(width)
    if cond_dim != 3:
        model.cond[0] = nn.Linear(pi.FOURIER + cond_dim, pi.EMB)
    model.cond_dim = cond_dim
    return model


def label20(digit, colour):
    return torch.cat([F.one_hot(digit.long(), 10), F.one_hot(colour.long(), 10)], 1).float()


def d44_loss(nets, model, x0, lab_a, lab_b, cond, sigma, noise):
    """paper1_interaction.training_loss's arithmetic (no presence term, no count dropout) with expert a told lab_a, expert b told
    lab_b and delta told cond."""
    s4 = sigma.view(-1, 1, 1, 1)
    xt = x0 + s4 * noise
    with torch.no_grad():
        d_r, d_b, d_e = nets[0](xt, sigma, lab_a), nets[1](xt, sigma, lab_b), nets[2](xt, sigma, None)
    d_new = pi.combined(d_r, d_b, d_e, model(xt, sigma, cond, d_r, d_b, d_e))
    logvar = model.logvar(sigma)
    return ((pi.loss_weight(s4) / logvar.exp()) * (d_new - x0) ** 2 + logvar).mean()


@torch.no_grad()
def d44_validation_loss(nets, model, val, labels_fn, batch=128):
    """paper1_interaction.validation_loss's arithmetic; labels_fn(cond rows) gives (lab_a, lab_b, cond)."""
    x0, conds, sigma, noise = val
    total, n = 0.0, 0
    for i in range(0, len(x0), batch):
        xb, cb, sb = x0[i:i + batch].to(DEV), conds[i:i + batch].to(DEV), sigma[i:i + batch].to(DEV)
        xt = xb + sb.view(-1, 1, 1, 1) * noise[i:i + batch].to(DEV)
        la, lb, cd = labels_fn(cb)
        d_r, d_b, d_e = nets[0](xt, sb, la), nets[1](xt, sb, lb), nets[2](xt, sb, None)
        d_new = pi.combined(d_r, d_b, d_e, model(xt, sb, cd, d_r, d_b, d_e))
        total += float((pi.loss_weight(sb.view(-1, 1, 1, 1)) * (d_new - xb) ** 2).sum())
        n += xb.numel()
    return total / max(1, n)


def d44_labels(cb):
    """Validation rows (digit, colour) to the experts' labels and delta's twenty numbers."""
    return F.one_hot(cb[:, 0].long(), 10).float(), F.one_hot(cb[:, 1].long(), 10).float(), label20(cb[:, 0], cb[:, 1])


@torch.no_grad()
def joint_validation_loss(net, val, label_fn, batch=128):
    """paper1_joint_model.joint_validation_loss's arithmetic with label_fn(rows) as the label."""
    x0, conds, sigma, noise = val
    total, n = 0.0, 0
    for i in range(0, len(x0), batch):
        xb, cb, sb = x0[i:i + batch].to(DEV), conds[i:i + batch].to(DEV), sigma[i:i + batch].to(DEV)
        xt = xb + sb.view(-1, 1, 1, 1) * noise[i:i + batch].to(DEV)
        d = net(xt, sb, label_fn(cb)).float()
        total += float((pi.loss_weight(sb.view(-1, 1, 1, 1)) * (d - xb) ** 2).sum())
        n += xb.numel()
    return total / max(1, n)


def plain_denoiser(nets, digit, colour, n):
    la, lb = F.one_hot(torch.full((n,), digit, device=DEV), 10).float(), F.one_hot(torch.full((n,), colour, device=DEV), 10).float()

    def denoise(x, s, step, second=False):
        sv = s.expand(len(x))
        return pi.combined(nets[0](x, sv, la), nets[1](x, sv, lb), nets[2](x, sv, None))
    return denoise


def corr_denoiser(nets, model, digit, colour, n, zero_delta=False, applications=APPLICATIONS):
    """paper1_interaction.interaction_denoiser's arithmetic (applications as there) with the digit and colour labels."""
    la, lb = F.one_hot(torch.full((n,), digit, device=DEV), 10).float(), F.one_hot(torch.full((n,), colour, device=DEV), 10).float()
    cond = torch.cat([la, lb], 1)
    scale = 0.0 if zero_delta else 1.0

    def denoise(x, s, step, second=False):
        sv = s.expand(len(x))
        d_r, d_b, d_e = nets[0](x, sv, la), nets[1](x, sv, lb), nets[2](x, sv, None)
        d = pi.combined(d_r, d_b, d_e, model(x, sv, cond, d_r, d_b, d_e), scale)
        if applications > 1:
            plain = pi.combined(d_r, d_b, d_e)
            for _ in range(applications - 1):
                half = (d - plain) / 2
                d = d + scale * model(x, sv, cond, d_r + half, d_b + half, d_e)
        return d
    return denoise


def joint_denoiser(net, digit, colour, n):
    lab = label20(torch.full((n,), digit, device=DEV), torch.full((n,), colour, device=DEV))

    def denoise(x, s, step, second=False):
        return net(x, s.expand(len(x)), lab).float()
    return denoise


def starting_noise(seeds):
    from generate_images import StackedRandomGenerator
    rnd = StackedRandomGenerator(DEV, seeds)
    return rnd.randn([len(seeds), 3, RES, RES], device=DEV) * ps.sigmas()[0]


def draw(denoise, seeds):
    """The final x (float, -1 to 1 scale) for these seeds."""
    return ps.heun(denoise, starting_noise(seeds), ps.sigmas())


def decode(x):
    return (x.float() * 127.5 + 128).clip(0, 255).to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()


def save_delta(path, model, settings, update, val):
    torch.save({"delta": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, "width": model.width,
                "cond_dim": model.cond_dim, "update": update, "validation_loss": val, "settings": settings}, path)


def load_delta(path):
    ckpt = torch.load(path, map_location="cpu")
    torch.manual_seed(0)
    model = build_delta(ckpt["width"], ckpt["cond_dim"])
    model.load_state_dict(ckpt["delta"])
    return model.to(DEV).eval().requires_grad_(False), {k: v for k, v in ckpt.items() if k != "delta"}


def final_snapshot(model):
    return ROOT / TRAIN_RUN / model / "edm2" / f"network-snapshot-{NIMG // 1000:07d}-{EMA_SUFFIX}.pkl"


def load_experts(paths=None):
    ps.use_edm2(EDM2_DIR)
    paths = paths or [final_snapshot(m) for m in ("digit", "colour", "uncond")]
    nets = []
    for p in paths:
        net, _ = ps.load_net(p)
        nets.append(net)
    return nets, [str(p) for p in paths]


# ---------------------------------------------------------------------------------------------------------------------------------------
# EDM2 trainings


def edm2_command(outdir, data, model, duration=NIMG, batch_gpu=BATCH_GPU, status=STATUS, snapshot=NIMG, checkpoint=CHECKPOINT,
                 script=RAMP_SCRIPT):
    return [sys.executable, str(script), f"--outdir={outdir}", f"--data={data}", f"--cond={model != 'uncond'}", f"--preset={PRESET}",
            f"--duration={duration}", f"--batch={BATCH}", f"--batch-gpu={batch_gpu}", f"--status={status}", f"--snapshot={snapshot}",
            f"--checkpoint={checkpoint}", f"--seed={SEED}"]


def cmd_edm2_train(args):
    folder = new_folder(args.run)
    final = folder / "edm2" / f"network-snapshot-{NIMG // 1000:07d}-{EMA_SUFFIX}.pkl"
    if final.exists():
        print(json.dumps({"already_finished": str(final)}), flush=True)
        return
    data = ROOT / DATA_RUN / f"{args.model}.zip"
    cmd = edm2_command(folder / "edm2", data, args.model, batch_gpu=args.batch_gpu)
    env = dict(os.environ, M7_NIMG=str(NIMG), M10_SNAPSHOT_AT=",".join(map(str, QUARTERS)),
               M10_STOP_AFTER_SECONDS=str(int(args.part_hours * 3600)))
    print(json.dumps({"stage": "d44-edm2-train", "model": args.model, "command": cmd, "part_hours": args.part_hours}), flush=True)
    begin = time.time()
    with open(folder / "train.log", "a") as log:
        rc = subprocess.run(cmd, cwd=str(EDM2_DIR), env=env, stdout=log, stderr=subprocess.STDOUT).returncode
    seconds = round(time.time() - begin, 1)
    parts = folder / "parts.jsonl"
    with open(parts, "a") as f:
        f.write(json.dumps({"returncode": rc, "seconds": seconds, "finished": final.exists(), "node": os.uname().nodename,
                            "job": os.environ.get("SLURM_JOB_ID")}) + "\n")
    if rc != 0:
        raise SystemExit(f"EDM2 exited {rc}; see {folder / 'train.log'}")
    if not final.exists():
        print(json.dumps({"part_ended": True, "resume_with_the_same_command": True}), flush=True)
        sys.exit(75)
    rows = [json.loads(line) for line in parts.read_text().splitlines()]
    write_json(folder / "train.json", {"model": args.model, "final_snapshot": str(final), "parts": rows,
                                       "gpu_hours": round(sum(r["seconds"] for r in rows) / 3600, 3),
                                       "recipe": {"preset": PRESET, "batch": BATCH, "batch_gpu": args.batch_gpu, "seed": SEED,
                                                  "images": NIMG, "ramp_M7_NIMG": NIMG, "snapshots_at": QUARTERS,
                                                  "checkpoint_every": CHECKPOINT, "status_every": STATUS,
                                                  "label": {"digit": "integer digit (one-hot of 10)",
                                                            "colour": "integer colour (one-hot of 10)", "uncond": "none",
                                                            "joint": "digit one-hot of 10 then colour one-hot of 10"}[args.model]},
                                       "data": str(data), "device": ps.device_name()})


def cmd_wait(args):
    new_folder(args.run)
    need = [final_snapshot(m) for m in args.models.split(",")]
    begin = time.time()
    while not all(p.exists() for p in need):
        if time.time() - begin > args.hours * 3600:
            raise SystemExit(f"waited {args.hours} hours; missing {[str(p) for p in need if not p.exists()]}")
        time.sleep(60)
        for p in need:                                       # a directory listing refreshes the NFS view of another node's write
            os.listdir(p.parent) if p.parent.exists() else None
    print(json.dumps({"waited_seconds": round(time.time() - begin), "found": [str(p) for p in need]}), flush=True)


# ---------------------------------------------------------------------------------------------------------------------------------------
# correction training


def cmd_corr_train(args):
    folder = new_folder(args.run)
    if (folder / "train.json").exists():
        print(json.dumps({"already_finished": str(folder / "train.json")}), flush=True)
        return
    d = load_data()
    tr, va = d["train_idx"], d["val_idx"]
    if args.limit:
        tr, va = tr[:args.limit], va[:max(1, args.limit // 10)]
    tr_x = to_model(pad32(d["train_x"][tr]))
    tr_c = torch.from_numpy(np.stack([d["train_digit"][tr], d["train_colour"][tr]], 1))
    val = pi.validation_set(to_model(pad32(d["train_x"][va])), torch.from_numpy(np.stack([d["train_digit"][va], d["train_colour"][va]], 1)))
    nets, expert_paths = load_experts(args.experts.split(",") if args.experts else None)
    settings = {"recipe": "D5's correction without the centre head", "width": args.width, "batch": args.batch, "lr": args.lr,
                "betas": list(pi.BETAS), "seed": args.seed, "updates": args.updates, "val_every": args.val_every,
                "patience": args.patience, "experts": expert_paths, "training_pictures": int(len(tr)),
                "validation_pictures": int(len(va)), "validation_rule": "paper1_interaction.validation_set (seed 12345, 4 draws)",
                "label": "digit one-hot of 10 then colour one-hot of 10; digit expert told the digit, colour expert the colour"}
    torch.manual_seed(args.seed)
    model = build_delta(args.width).to(DEV).train()
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, betas=pi.BETAS)
    gen = torch.Generator().manual_seed(args.seed)
    state = {"update": 0, "val_curve": [], "best": {"update": None, "validation_loss": math.inf}, "losses": [], "digests": [],
             "seconds": 0.0, "parts": 0}
    resume = folder / "resume.pt"
    if args.resume and resume.exists():                     # --resume continues a part that ended; with no resume.pt it starts
        r = torch.load(resume, map_location="cpu", weights_only=False)
        model.load_state_dict(r["model"])
        opt.load_state_dict(r["opt"])
        gen.set_state(r["gen"])
        state = r["state"]
        print(json.dumps({"resumed_at": state["update"]}), flush=True)
    elif resume.exists():
        raise SystemExit(f"{resume} exists; continue with --resume")

    def save_resume():
        tmp = folder / "resume.pt.tmp"
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "gen": gen.get_state(), "state": state}, tmp)
        tmp.replace(resume)

    def validate(update):
        model.eval()
        v = d44_validation_loss(nets, model, val, d44_labels)
        model.train()
        state["val_curve"].append({"update": update, "validation_loss": round(v, 6)})
        if v < state["best"]["validation_loss"]:
            state["best"] = {"update": update, "validation_loss": v}
            save_delta(folder / "interaction.pt", model, settings, update, v)
        print(json.dumps({"update": update, "validation_loss": round(v, 6), "best_update": state["best"]["update"]}), flush=True)

    if state["update"] == 0:
        validate(0)                                          # delta is 0 here: the plain sum's own validation loss
    begin, stop_part, stopped_early = time.time(), False, None
    stop_at = args.stop_at or args.updates
    while state["update"] < min(args.updates, stop_at):
        update = state["update"] + 1
        idx = torch.randint(len(tr_x), (args.batch,), generator=gen)
        sigma = pi.draw_sigma(args.batch, gen)
        noise = torch.randn((args.batch, 3, RES, RES), generator=gen)
        state["digests"].append(hashlib.sha256(idx.numpy().tobytes() + sigma.numpy().tobytes() + noise.numpy().tobytes()).hexdigest()[:16])
        cb = tr_c[idx].to(DEV)
        loss = d44_loss(nets, model, tr_x[idx].to(DEV), F.one_hot(cb[:, 0], 10).float(), F.one_hot(cb[:, 1], 10).float(),
                        label20(cb[:, 0], cb[:, 1]), sigma.to(DEV), noise.to(DEV))
        opt.zero_grad()
        loss.backward()
        opt.step()
        state["losses"].append(float(loss.detach()))
        state["update"] = update
        if update % args.val_every == 0 or update == args.updates:
            validate(update)
        best_u = state["best"]["update"]
        if (args.patience > 0 and state["val_curve"][-1]["update"] == update and best_u is not None
                and update - best_u >= args.patience):
            stopped_early = update
            break
        if update % args.val_every == 0:
            state["seconds"] += time.time() - begin
            begin = time.time()
            save_resume()
            if state["seconds"] > 0 and time.time() - START > args.part_hours * 3600:
                stop_part = True
                break
    state["seconds"] += time.time() - begin
    state["parts"] += 1
    finished = stopped_early is not None or state["update"] >= args.updates
    if not finished:
        save_resume()
        print(json.dumps({"part_ended_at": state["update"], "resume_with": "--resume"}), flush=True)
        sys.exit(0 if args.stop_at else 75)
    save_delta(folder / "interaction-final.pt", model, settings, state["update"], state["val_curve"][-1]["validation_loss"])
    lc = 50
    write_json(folder / "train.json", {
        "updates": state["update"], "stopped_early_at": stopped_early, "seconds": round(state["seconds"], 1),
        "gpu_hours": round(state["seconds"] / 3600, 3), "parts": state["parts"],
        "loss_curve_every": lc, "loss_curve": [round(float(np.mean(state["losses"][i:i + lc])), 6) for i in range(0, len(state["losses"]), lc)],
        "validation_curve": state["val_curve"], "validation_loss_plain_sum": state["val_curve"][0]["validation_loss"],
        "best_update": state["best"]["update"], "best_validation_loss": round(state["best"]["validation_loss"], 6),
        "checkpoint": str(folder / "interaction.pt"), "final_checkpoint": str(folder / "interaction-final.pt"),
        "draw_digests": state["digests"], "settings": settings, "device": ps.device_name()})
    print(json.dumps({"updates": state["update"], "best_update": state["best"]["update"],
                      "best_validation_loss": round(state["best"]["validation_loss"], 6)}), flush=True)


# ---------------------------------------------------------------------------------------------------------------------------------------
# joint validation, identity, sampling


def quarter_snapshots(model):
    return [(q, ROOT / TRAIN_RUN / model / "edm2" / f"network-snapshot-{q // 1000:07d}-{EMA_SUFFIX}.pkl") for q in QUARTERS]


def cmd_joint_validate(args):
    folder = new_folder(args.run)
    if (folder / "validation.json").exists():
        print(json.dumps({"already_written": str(folder / "validation.json")}), flush=True)
        return
    d = load_data()
    va = d["val_idx"]
    val = pi.validation_set(to_model(pad32(d["train_x"][va])), torch.from_numpy(np.stack([d["train_digit"][va], d["train_colour"][va]], 1)))
    ps.use_edm2(EDM2_DIR)
    curve = []
    for q, path in quarter_snapshots("joint"):
        net, _ = ps.load_net(path)
        v = joint_validation_loss(net, val, lambda cb: label20(cb[:, 0], cb[:, 1]))
        curve.append({"images": q, "snapshot": str(path), "validation_loss": round(v, 6)})
        print(json.dumps(curve[-1]), flush=True)
    lowest = min(curve, key=lambda c: c["validation_loss"])
    write_json(folder / "validation.json", {"read_snapshot": curve[-1]["snapshot"], "read_rule": "the final snapshot (the experts' rule)",
                                            "lowest_validation_snapshot": lowest["snapshot"],
                                            "lowest_is_final": lowest["snapshot"] == curve[-1]["snapshot"], "curve": curve,
                                            "validation_pictures": int(len(va))})


@torch.no_grad()
def cmd_identity(args):
    folder = new_folder(args.run)
    out = folder / "identity.json"
    if out.exists():
        if json.loads(out.read_text())["identity_passes"]:
            print(json.dumps({"already_passed": str(out)}), flush=True)
            return
        raise SystemExit(f"{out} records a failed identity")
    nets, paths = load_experts()
    model, rec = load_delta(ROOT / TRAIN_RUN / "corr" / "interaction.pt")
    rows, all_equal = [], True
    for d, c, s in json.loads(SPLITS_JSON.read_text())["identity_seeds"]:
        xp = draw(plain_denoiser(nets, d, c, 1), [s])
        xz = draw(corr_denoiser(nets, model, d, c, 1, zero_delta=True), [s])
        xc = draw(corr_denoiser(nets, model, d, c, 1), [s])
        same = torch.equal(xp, xz) and np.array_equal(decode(xp), decode(xz))
        all_equal &= same
        rows.append({"digit": d, "colour": c, "seed": s, "zero_correction_equals_plain_sum": same,
                     "max_abs_difference_raw": float((xp - xz).abs().max()),
                     "correction_on_changes_pixels": int((decode(xc).astype(int) != decode(xp).astype(int)).sum())})
    write_json(out, {"identity_passes": all_equal, "rule": "picture for picture: the final x and its decoded pixels equal",
                     "experts": paths, "correction": str(ROOT / TRAIN_RUN / "corr" / "interaction.pt"), "rows": rows})
    print(json.dumps({"identity_passes": all_equal}), flush=True)
    if not all_equal:
        raise SystemExit("identity failed: the correction set to zero does not reproduce the plain sum")


@torch.no_grad()
def cmd_sample(args):
    folder = new_folder(args.run)
    setdir = folder / args.set
    if (folder / f"{args.set}.npz").exists() or (folder / f"{args.set}-skipped.json").exists():
        print(json.dumps({"already_sampled": str(folder / args.set)}), flush=True)
        return
    if setdir.exists() and any(setdir.iterdir()) and not args.resume:
        raise SystemExit(f"{setdir} already holds files; --resume continues it without overwriting")
    seeds = json.loads(SPLITS_JSON.read_text())["seeds"][args.set]
    resumed = {"combinations_reloaded": 0, "combinations_redrawn_with_files_present": 0, "files_present_checked": 0,
               "files_present_differing": 0, "unreadable_files_moved_aside": []}
    if args.system in ("plain", "corr"):
        nets, paths = load_experts()
    if args.system == "corr":
        if not json.loads((ROOT / SAMPLE_RUN / "identity" / "identity.json").read_text())["identity_passes"]:
            raise SystemExit("the identity has not passed")
        model, _ = load_delta(ROOT / TRAIN_RUN / "corr" / "interaction.pt")
        paths = paths + [str(ROOT / TRAIN_RUN / "corr" / "interaction.pt")]
    if args.system == "joint":
        ps.use_edm2(EDM2_DIR)
        vj = json.loads((ROOT / TRAIN_RUN / "joint" / "validation.json").read_text())
        net_path = Path(args.net) if args.net else Path(vj["read_snapshot"])
        if args.net == "lowest":
            if vj["lowest_is_final"]:
                write_json(folder / f"{args.set}-skipped.json", {"reason": "the lowest-validation snapshot is the final one"})
                return
            net_path = Path(vj["lowest_validation_snapshot"])
        net, _ = ps.load_net(net_path)
        paths = [str(net_path)]
    pics, rows, begin = [], [], time.time()
    combos = sorted({(d, c) for d, c, _ in seeds})
    for d, c in combos:
        ss = [s for dd, cc, s in seeds if (dd, cc) == (d, c)]
        n = len(ss)
        sub = setdir / f"d{d}c{c}"
        present = {}
        for s in ss:                                         # --resume: what an earlier, cut-off run already wrote
            f = sub / f"{s:06d}.png"
            if f.exists():
                try:
                    present[s] = np.asarray(Image.open(f).convert("RGB"))
                except Exception:
                    f.rename(f.with_suffix(".png.unreadable"))
                    resumed["unreadable_files_moved_aside"].append(str(f))
        if len(present) == n:
            pics.append(np.stack([present[s] for s in ss]))
            rows += [(d, c, s) for s in ss]
            resumed["combinations_reloaded"] += 1
            continue
        den = (plain_denoiser(nets, d, c, n) if args.system == "plain" else corr_denoiser(nets, model, d, c, n)
               if args.system == "corr" else joint_denoiser(net, d, c, n))
        imgs = crop28(decode(draw(den, ss)))                 # the whole batch, as drawn the first time
        sub.mkdir(parents=True, exist_ok=True)
        if present:
            resumed["combinations_redrawn_with_files_present"] += 1
        for s, im in zip(ss, imgs):
            if s in present:
                resumed["files_present_checked"] += 1
                resumed["files_present_differing"] += int(not np.array_equal(present[s], im))
            else:
                Image.fromarray(im, "RGB").save(sub / f"{s:06d}.png")
        if resumed["files_present_differing"]:
            raise SystemExit(f"a redrawn picture differs from the one written before in {sub}; nothing more is written")
        pics.append(imgs)
        rows += [(d, c, s) for s in ss]
    arr = np.concatenate(pics)
    r = np.array(rows)
    np.savez(folder / f"{args.set}.npz", pictures=arr, digit=r[:, 0], colour=r[:, 1], seed=r[:, 2])
    write_json(folder / f"{args.set}-timing.json", {"system": args.system, "set": args.set, "pictures": int(len(arr)), "networks": paths,
                                                    "resume": resumed if args.resume else None,
                                                    "seconds": round(time.time() - begin, 1), "applications": APPLICATIONS
                                                    if args.system == "corr" else None, "device": ps.device_name()})
    print(json.dumps({"system": args.system, "set": args.set, "pictures": int(len(arr)), "seconds": round(time.time() - begin, 1)}),
          flush=True)


# ---------------------------------------------------------------------------------------------------------------------------------------
# checks


def standin(label_dim, seed, res=RES):
    """A small EDM2 Precond (the experts' class, fewer channels) at random weights, for the checks."""
    ps.use_edm2(EDM2_DIR)
    from training import networks_edm2
    torch.manual_seed(seed)
    return networks_edm2.Precond(img_resolution=res, img_channels=3, label_dim=label_dim, use_fp16=False, model_channels=32,
                                 channel_mult=[1, 2], num_blocks=1, attn_resolutions=[16]).eval().requires_grad_(False)


def check_pipeline(d, out):
    """Each zip through EDM2's own dataset class: every picture equals the generator's padded picture, every label its value."""
    ps.use_edm2(EDM2_DIR)
    from training.dataset import ImageFolderDataset
    tr = d["train_idx"]
    padded = pad32(d["train_x"][tr]).transpose(0, 3, 1, 2)
    res = {}
    for model in MODELS:
        ds = ImageFolderDataset(path=str(ROOT / DATA_RUN / f"{model}.zip"), use_labels=model != "uncond")
        bad_img = bad_lab = 0
        for i in range(len(ds)):
            img, lab = ds[i]
            if not np.array_equal(img, padded[i]):
                bad_img += 1
            if model == "digit":
                bad_lab += int(not np.array_equal(lab, np.eye(10, dtype=np.float32)[d["train_digit"][tr[i]]]))
            elif model == "colour":
                bad_lab += int(not np.array_equal(lab, np.eye(10, dtype=np.float32)[d["train_colour"][tr[i]]]))
            elif model == "joint":
                bad_lab += int(not np.array_equal(lab, np.concatenate([np.eye(10)[d["train_digit"][tr[i]]],
                                                                        np.eye(10)[d["train_colour"][tr[i]]]]).astype(np.float32)))
        res[model] = {"pictures": len(ds), "label_dim": ds.label_dim if model != "uncond" else 0, "resolution": ds.resolution,
                      "pictures_differing": bad_img, "labels_differing": bad_lab}
        print(json.dumps({model: res[model]}), flush=True)
    out["pipeline"] = res
    return all(r["pictures"] == len(tr) and r["pictures_differing"] == 0 and r["labels_differing"] == 0 for r in res.values()) and \
        res["digit"]["label_dim"] == 10 and res["colour"]["label_dim"] == 10 and res["joint"]["label_dim"] == 20


def check_update_equality(out):
    """D44's loss and validation against paper1_interaction's, on the CPU with stand-in experts told the same count label: 3
    updates of Adam from one start, every loss, gradient and weight equal; the validation loss equal; and the joint validation loss
    against paper1_joint_model's."""
    dev_save = pi.DEV
    nets = [standin(3, 1, res=32), standin(3, 2, res=32), standin(0, 3, res=32)]
    torch.manual_seed(CHECK_SEED)
    a = build_delta(32, cond_dim=3)
    b = copy.deepcopy(a)
    oa, ob = torch.optim.Adam(a.parameters(), lr=2e-4, betas=pi.BETAS), torch.optim.Adam(b.parameters(), lr=2e-4, betas=pi.BETAS)
    gen = torch.Generator().manual_seed(CHECK_SEED)
    rows, ok = [], True
    for update in range(1, 4):
        x0 = torch.rand((8, 3, 32, 32), generator=gen) * 2 - 1
        count = torch.randint(1, 4, (8,), generator=gen)
        sigma = pi.draw_sigma(8, gen)
        noise = torch.randn((8, 3, 32, 32), generator=gen)
        la = pi.training_loss(nets, a, x0, count, sigma, noise)
        oh = F.one_hot(count - 1, 3).float()
        lb = d44_loss(nets, b, x0, oh, oh, oh, sigma, noise)
        oa.zero_grad()
        la.backward()
        ob.zero_grad()
        lb.backward()
        grads = all(torch.equal(p.grad, q.grad) for p, q in zip(a.parameters(), b.parameters()) if p.grad is not None) and \
            all((p.grad is None) == (q.grad is None) for p, q in zip(a.parameters(), b.parameters()))
        oa.step()
        ob.step()
        weights = all(torch.equal(p, q) for p, q in zip(a.parameters(), b.parameters()))
        nonzero = sum(int(p.grad is not None and p.grad.abs().sum() > 0) for p in a.parameters())
        rows.append({"update": update, "loss_original": float(la), "loss_d44": float(lb), "losses_equal": bool(torch.equal(la, lb)),
                     "gradients_equal": grads, "weights_equal_after_step": weights, "parameters_with_nonzero_gradient": nonzero})
        ok &= rows[-1]["losses_equal"] and grads and weights
    pics = torch.rand((6, 3, 32, 32), generator=gen) * 2 - 1
    counts = torch.randint(1, 4, (6,), generator=gen)
    va = pi.validation_set(pics, counts)
    vb = pi.validation_set(pics, torch.stack([counts, counts], 1))
    nets = [n.to(DEV) for n in nets]                         # both validation functions move their batches to DEV
    a = a.to(DEV)
    with torch.no_grad():
        v_orig = pi.validation_loss(nets, a, va)
        v_d44 = d44_validation_loss(nets, a, vb, lambda cb: (F.one_hot(cb[:, 0] - 1, 3).float(),) * 3)
        net6 = standin(6, 4, res=32).to(DEV)
        j_orig = pjm.joint_validation_loss(net6, va)
        j_d44 = joint_validation_loss(net6, vb, lambda cb: pjm.labels6(cb[:, 0], cb[:, 1]))
    out["update_equality"] = {"rows": rows, "validation_original": v_orig, "validation_d44": v_d44, "validation_equal": v_orig == v_d44,
                              "joint_validation_original": j_orig, "joint_validation_d44": j_d44, "joint_validation_equal": j_orig == j_d44,
                              "device": str(dev_save)}
    print(json.dumps(out["update_equality"]), flush=True)
    return ok and v_orig == v_d44 and j_orig == j_d44


@torch.no_grad()
def check_zero_identity(out):
    """The zero-correction identity with stand-in experts and a delta whose output layer is made non-zero, at the 8 identity seeds."""
    nets = [standin(10, 11).to(DEV), standin(10, 12).to(DEV), standin(0, 13).to(DEV)]
    torch.manual_seed(CHECK_SEED)
    model = build_delta(32).to(DEV).eval()
    nn.init.normal_(model.conv_out.weight, std=0.05)
    rows, ok = [], True
    for d, c, s in json.loads(SPLITS_JSON.read_text())["identity_seeds"]:
        xp = draw(plain_denoiser(nets, d, c, 1), [s])
        xz = draw(corr_denoiser(nets, model, d, c, 1, zero_delta=True), [s])
        xc = draw(corr_denoiser(nets, model, d, c, 1), [s])
        same = torch.equal(xp, xz)
        ok &= same
        rows.append({"seed": s, "equal": same, "correction_on_max_change": float((xc - xp).abs().max())})
    out["zero_identity_standin"] = rows
    print(json.dumps({"zero_identity_standin": rows}), flush=True)
    return ok and all(r["correction_on_max_change"] > 0 for r in rows)


def save_standin_experts(folder):
    paths = []
    ps.use_edm2(EDM2_DIR)
    from training.encoders import StandardRGBEncoder
    for name, dim, seed in (("digit", 10, 21), ("colour", 10, 22), ("uncond", 0, 23)):
        p = folder / f"standin-{name}.pkl"
        if not p.exists():
            import pickle
            with open(p, "wb") as f:
                pickle.dump({"ema": standin(dim, seed), "encoder": StandardRGBEncoder()}, f)
        paths.append(str(p))
    return ",".join(paths)


def relative(a, b):
    num = sum(float(((x.float() - y.float()) ** 2).sum()) for x, y in zip(a, b))
    den = sum(float((x.float() ** 2).sum()) for x in a)
    return math.sqrt(num / max(den, 1e-30))


def check_corr_resume(folder, out):
    """The real corr-train code with stand-in experts on the first 2,000 training pictures: 40 updates straight against 20, stopped,
    and 20 more resumed. Draws equal, final weights within RESUME_TOL."""
    experts = save_standin_experts(folder)
    me = Path(__file__).resolve()
    base = [sys.executable, str(me), "--split", SPLIT, "corr-train", "--experts", experts, "--limit", "2000", "--updates", "40", "--val-every", "20",
            "--patience", "0"]
    runs = [(base + ["--run", f"{DATA_RUN}/checks/corr-a"]), (base + ["--run", f"{DATA_RUN}/checks/corr-b", "--stop-at", "20"]),
            (base + ["--run", f"{DATA_RUN}/checks/corr-b", "--resume"])]
    for cmd in runs:
        rc = subprocess.run(cmd).returncode
        if rc != 0:
            raise SystemExit(f"corr-train check run exited {rc}: {cmd}")
    ta = json.loads((ROOT / DATA_RUN / "checks" / "corr-a" / "train.json").read_text())
    tb = json.loads((ROOT / DATA_RUN / "checks" / "corr-b" / "train.json").read_text())
    wa = torch.load(ROOT / DATA_RUN / "checks" / "corr-a" / "interaction-final.pt")["delta"]
    wb = torch.load(ROOT / DATA_RUN / "checks" / "corr-b" / "interaction-final.pt")["delta"]
    rel = relative(list(wa.values()), list(wb.values()))
    res = {"draws_equal": ta["draw_digests"] == tb["draw_digests"], "updates": [ta["updates"], tb["updates"]],
           "final_weights_relative_difference": rel, "tolerance": RESUME_TOL, "parts_b": tb["parts"],
           "validation_a": ta["validation_curve"], "validation_b": tb["validation_curve"]}
    out["corr_resume"] = res
    print(json.dumps(res), flush=True)
    return res["draws_equal"] and rel <= RESUME_TOL and tb["parts"] == 2


def check_edm2_resume_and_timing(folder, out):
    """EDM2's own resume on the digit zip, deterministic: 4,096 images straight against 2,048, stopped (EDM2's slice) and resumed,
    through paper1_d30_edm2_train.py with D30_MODE=d5 (D5's command, nothing changed); then a timing run of 25,600 images."""
    data = ROOT / DATA_RUN / "digit.zip"
    env = dict(os.environ, M7_NIMG=str(NIMG), D30_MODE="d5", D30_DETERMINISTIC="1")
    res = {}
    for name, slices in (("straight", [None]), ("sliced", ["2048", None])):
        outdir = folder / f"edm2-{name}"
        for sl in slices:
            e = dict(env, **({"D30_SLICE_NIMG": sl} if sl else {}))
            cmd = edm2_command(outdir, data, "digit", duration=4096, status=1024, snapshot=4096, checkpoint=2048, script=D30_TRAIN_SCRIPT)
            with open(folder / f"edm2-{name}.log", "a") as log:
                rc = subprocess.run(cmd, cwd=str(EDM2_DIR), env=e, stdout=log, stderr=subprocess.STDOUT).returncode
            if rc != 0:
                raise SystemExit(f"EDM2 resume check run {name} exited {rc}")
    sa = torch.load(folder / "edm2-straight" / "training-state-0000004.pt", map_location="cpu")
    sb = torch.load(folder / "edm2-sliced" / "training-state-0000004.pt", map_location="cpu")
    for key in ("net", "ema"):
        if key in sa:
            va = [v for v in sa[key].values() if torch.is_tensor(v)] if isinstance(sa[key], dict) else None
            vb = [v for v in sb[key].values() if torch.is_tensor(v)] if isinstance(sb[key], dict) else None
            if va:
                res[f"{key}_relative_difference"] = relative(va, vb)
                res[f"{key}_tensors_compared"] = len(va)
    res["sliced_has_2048_state"] = (folder / "edm2-sliced" / "training-state-0000002.pt").exists()
    tdir = folder / "edm2-timing"
    cmd = edm2_command(tdir, data, "digit", duration=25600, status=2560, snapshot=25600, checkpoint=25600)
    t0 = time.time()
    with open(folder / "edm2-timing.log", "a") as log:
        rc = subprocess.run(cmd, cwd=str(EDM2_DIR), env=dict(os.environ, M7_NIMG=str(NIMG)), stdout=log, stderr=subprocess.STDOUT).returncode
    res["timing_returncode"] = rc
    res["timing_seconds_for_25600_images"] = round(time.time() - t0, 1)
    status = [line for line in (tdir / "log.txt").read_text().splitlines() if line.startswith("Status:")] if (tdir / "log.txt").exists() else []
    res["timing_last_status"] = status[-1] if status else None
    if status:
        sec_per_kimg = float(status[-1].split("sec/kimg")[1].split()[0])
        res["sec_per_kimg"] = sec_per_kimg
        res["projected_hours_per_training"] = round(sec_per_kimg * NIMG / 1000 / 3600, 3)
    out["edm2_resume_and_timing"] = res
    print(json.dumps(res), flush=True)
    rels = [v for k, v in res.items() if k.endswith("_relative_difference")]
    return "net_relative_difference" in res and bool(rels) and all(v <= RESUME_TOL for v in rels) and res["sliced_has_2048_state"] and rc == 0


def cmd_checks(args):
    folder = new_folder(args.run)
    if (folder / "checks.json").exists():
        raise SystemExit("checks.json exists")
    d = load_data()
    out, passed = {}, {}
    passed["pipeline"] = check_pipeline(d, out)
    passed["update_equality"] = check_update_equality(out)
    passed["zero_identity_standin"] = check_zero_identity(out)
    passed["corr_resume"] = check_corr_resume(folder, out)
    passed["edm2_resume"] = check_edm2_resume_and_timing(folder, out)
    out["passed"] = passed
    out["all_passed"] = all(passed.values())
    write_json(folder / "checks.json", out)
    print(json.dumps({"passed": passed}), flush=True)
    if not out["all_passed"]:
        raise SystemExit(f"checks failed: {[k for k, v in passed.items() if not v]}")


# ---------------------------------------------------------------------------------------------------------------------------------------
# read


def inception():
    """D46's FID network (paper1_d46.fid_inception: pytorch-fid's Inception, strict load of FID_WEIGHTS)."""
    if d46.FID_WEIGHTS != FID_WEIGHTS or FID_WEIGHTS.stat().st_size != FID_WEIGHTS_BYTES:
        raise SystemExit(f"{FID_WEIGHTS} is not the {FID_WEIGHTS_BYTES}-byte file D46 loads")
    return d46.fid_inception()


def features(net, x):
    """(n, 28, 28, 3) uint8 to (n, 2048) float64 features (paper1_d46.fid_features: bilinear to 299, then the network)."""
    f = d46.fid_features(net, np.ascontiguousarray(x))
    if f.ndim != 2 or f.shape[1] != 2048:
        raise SystemExit(f"FID features have shape {f.shape}, not (n, 2048)")
    return f


def cmd_fid_check(args):
    folder = new_folder(args.run)
    if (folder / "fid-check.json").exists():
        print(json.dumps({"already_written": str(folder / "fid-check.json")}), flush=True)
        return
    d = load_data()
    net = inception()
    out = {"weights": str(FID_WEIGHTS), "weights_bytes": FID_WEIGHTS.stat().st_size, "loader": "paper1_d46.fid_inception (strict)",
           "floor_max": FID_FLOOR_MAX}
    for name, key in (("unseen", "test_unseen_x"), ("seen", "test_seen_x")):
        fa, fb = features(net, d[key][d["fid_half_a"]]), features(net, d[key][d["fid_half_b"]])
        v = fid(fa, fb)
        out[name] = {"pictures": [int(len(fa)), int(len(fb))], "feature_dim": int(fa.shape[1]), "fid_half_a_against_half_b": round(v, 4),
                     "finite": bool(np.isfinite(v)), "at_most_floor_max": bool(np.isfinite(v) and v <= FID_FLOOR_MAX)}
    out["passes"] = out["unseen"]["at_most_floor_max"] and out["seen"]["at_most_floor_max"]
    write_json(folder / "fid-check.json", out)
    print(json.dumps(out), flush=True)
    if not out["passes"]:
        raise SystemExit("fid-check failed: the real halves' FID is not finite and small")


def fid(fa, fb):
    from scipy import linalg
    mu1, mu2 = fa.mean(0), fb.mean(0)
    s1, s2 = np.cov(fa, rowvar=False), np.cov(fb, rowvar=False)
    covmean, _ = linalg.sqrtm(s1.dot(s2), disp=False)
    if not np.isfinite(covmean).all():
        off = np.eye(s1.shape[0]) * 1e-6
        covmean = linalg.sqrtm((s1 + off).dot(s2 + off))
    covmean = covmean.real
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1) + np.trace(s2) - 2 * np.trace(covmean))


def nearest_rms(x, train):
    """Each picture's root-mean-square pixel distance (0 to 1 scale) to its nearest training picture, on the GPU."""
    t = torch.from_numpy(train.reshape(len(train), -1)).to(DEV).half()
    tn = (t.float() ** 2).sum(1)
    out = []
    for i in range(0, len(x), 500):
        q = torch.from_numpy(x[i:i + 500].reshape(len(x[i:i + 500]), -1)).to(DEV).float()
        qn = (q ** 2).sum(1)
        best = None
        for j in range(0, len(t), 20000):
            tt = t[j:j + 20000].float()
            dd = qn[:, None] + tn[None, j:j + 20000] - 2 * q @ tt.T
            m = dd.min(1).values
            best = m if best is None else torch.minimum(best, m)
        out.append(best.clamp(min=0).cpu())
    dim = x[0].size
    return (torch.cat(out).numpy() / dim) ** 0.5 / 255.0


def system_folders():
    s = {"plain": ROOT / SAMPLE_RUN / "plain", "corr": ROOT / SAMPLE_RUN / "corr", "joint": ROOT / SAMPLE_RUN / "joint"}
    if (ROOT / SAMPLE_RUN / "joint-lowest-val" / "unseen.npz").exists():
        s["joint-lowest-val"] = ROOT / SAMPLE_RUN / "joint-lowest-val"
    return s


def per_combo_shares(right, digit, colour, combos):
    return np.array([right[(digit == d) & (colour == c)].mean() for d, c in combos])


def cmd_read(args):
    folder = new_folder(args.run)
    name = "d44-read-without-fid" if args.skip_fid else "d44-read"
    if (folder / f"{name}.json").exists():
        raise SystemExit(f"{name}.json exists")
    torch.backends.cuda.matmul.allow_tf32 = False           # the copying distances' matrix products in full float32
    sc = json.loads((ROOT / DATA_RUN / "scorer" / "scorer-check.json").read_text())
    if not sc["scorer_check_passes"]:
        raise SystemExit("the scorer check has not passed; the scorer is fixed before the read")
    ident = json.loads((ROOT / SAMPLE_RUN / "identity" / "identity.json").read_text())
    splits = json.loads(SPLITS_JSON.read_text())
    combos = {k: sorted({(dd, cc) for dd, cc, _ in v}) for k, v in splits["seeds"].items()}
    scorer = load_scorer()
    d = load_data()
    train28 = d["train_x"][d["train_idx"]]
    held = d["train_x"][d["val_idx"][:COPY_HELD_OUT]]
    threshold = float(nearest_rms(held, train28).min())
    systems = system_folders()
    res = {"design": SPLITS[SPLIT]["design"], "split": SPLIT, "bars": BAR_TEXT, "prediction": PREDICTION,
           "scorer_check": sc, "identity": {"passes": ident["identity_passes"], "seeds": len(ident["rows"])},
           "copy_threshold": {"rule": "smallest nearest-training RMS distance (0 to 1 scale, 28 x 28 x 3) among the first 300 held-out "
                                      "real pictures", "value": round(threshold, 5)},
           "systems": {}}
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    boots = {}
    for n in (len(combos["unseen"]), len(combos["seen"])):  # D44: one draw over 50, as before
        if n not in boots:
            boots[n] = rng.integers(0, n, size=(BOOTSTRAP, n))
    shares = {}
    for sysname, f in systems.items():
        res["systems"][sysname] = {}
        for setname in ("unseen", "seen"):
            z = np.load(f / f"{setname}.npz")
            x, dg, co = z["pictures"], z["digit"], z["colour"]
            pd_, pc_ = score(scorer, x)
            both = (pd_ == dg) & (pc_ == co)
            per = per_combo_shares(both, dg, co, combos[setname])
            shares[(sysname, setname)] = per
            near = nearest_rms(x, train28)
            res["systems"][sysname][setname] = {
                "pictures": int(len(x)), "both_right": round(float(both.mean()), 5),
                "digit_right": round(float((pd_ == dg).mean()), 5), "colour_right": round(float((pc_ == co).mean()), 5),
                "no_stroke": int((pc_ == -1).sum()),
                "both_right_per_combination_min_max": [round(float(per.min()), 3), round(float(per.max()), 3)],
                "both_right_95_interval_over_combinations": [round(float(np.percentile(per[boots[len(per)]].mean(1), q)), 5) for q in (2.5, 97.5)],
                "near_copies": int((near < threshold).sum()), "copying_share": round(float((near < threshold).mean()), 5),
                "nearest_training_rms_median": round(float(np.median(near)), 5)}
            print(json.dumps({sysname: {setname: res["systems"][sysname][setname]}}), flush=True)

    def paired(a, b):
        diff = shares[(a, "unseen")] - shares[(b, "unseen")]
        boot = diff[boots[len(diff)]].mean(1)
        return {"difference": round(float(diff.mean()), 5),
                "interval_95": [round(float(np.percentile(boot, 2.5)), 5), round(float(np.percentile(boot, 97.5)), 5)]}

    res["comparison"] = {"correction_minus_joint": paired("corr", "joint"), "correction_minus_plain_sum": paired("corr", "plain"),
                         "rule": f"bootstrap over the 50 unseen combinations, {BOOTSTRAP} resamples, seed {BOOTSTRAP_SEED}, percentile interval"}
    if "joint-lowest-val" in systems:
        res["comparison"]["correction_minus_joint_lowest_validation_snapshot"] = paired("corr", "joint-lowest-val")
    if not args.skip_fid:
        fc = json.loads((ROOT / DATA_RUN / "fid-check" / "fid-check.json").read_text())
        if not fc["passes"]:
            raise SystemExit("fid-check has not passed")
        res["fid_check"] = fc
        net = inception()
        fu_a, fu_b = features(net, d["test_unseen_x"][d["fid_half_a"]]), features(net, d["test_unseen_x"][d["fid_half_b"]])
        fs_a, fs_b = features(net, d["test_seen_x"][d["fid_half_a"]]), features(net, d["test_seen_x"][d["fid_half_b"]])
        res["fid_floor"] = {"unseen": round(fid(fu_a, fu_b), 3), "seen": round(fid(fs_a, fs_b), 3)}
        for sysname, f in systems.items():
            for setname, ref in (("unseen", fu_a), ("seen", fs_a)):
                x = np.load(f / f"{setname}.npz")["pictures"]
                res["systems"][sysname][setname]["fid"] = round(fid(features(net, x), ref), 3)
        res["fid_rule"] = ("pytorch-fid's Inception-v3 2048 features through paper1_d46's loader (bilinear to 299), 5,000 generated "
                           "against half A (5,000) of the real reference; floor: half A against half B")
    cj = res["comparison"]["correction_minus_joint"]
    ru = {s: res["systems"][s]["unseen"] for s in systems}
    res["against_the_bars"] = {
        "correction_ahead_by_at_least_0.05": cj["difference"] >= BAR_LEAD,
        "interval_above_0": cj["interval_95"][0] > 0,
        "joint_ahead_by_at_least_0.05": -cj["difference"] >= BAR_LEAD,
        "correction_unseen_fid_over_joint": (round(ru["corr"]["fid"] / ru["joint"]["fid"], 4) if not args.skip_fid else None),
        "correction_unseen_fid_within_10_percent": (ru["corr"]["fid"] <= BAR_FID_RATIO * ru["joint"]["fid"] if not args.skip_fid else None),
        "copying_share_above_0.10": {s: ru[s]["copying_share"] > COPY_LIMIT for s in systems},
        "plain_sum_at_0.95_or_above": ru["plain"]["both_right"] >= 0.95}
    if SPLIT == "d44c":
        res["printed_beside"] = {"coind": COIND_ROWS_D44C, "mixed": "CoInD: the same split rule, but its own palette, scorer (trained on "
                                 "all 100 pairs) and networks; a scale only"}
    else:
        res["printed_beside"] = {"dcfm": DCFM_ROWS, "coind": COIND_ROWS,
                                 "mixed": "DCFM: a different split draw, an unstated FID pipeline and decentralised data; CoInD: a "
                                          "different split (19 seen pairs), classifier and palette. Each differs from ours in more than one thing."}
    write_json(folder / f"{name}.json", res)
    lines = [f"# {SPLIT.upper()} read{' (without FID)' if args.skip_fid else ''}", "",
             f"Bars (from the design): {BAR_TEXT}", "",
             "| System | Unseen: both right [95% over combinations] | digit | colour | FID unseen | Seen: both right | FID seen | Copying share unseen / seen |",
             "|---|---|---|---|---|---|---|---|"]
    for s in systems:
        u, se = res["systems"][s]["unseen"], res["systems"][s]["seen"]
        lines.append(f"| {s} | {u['both_right']:.3f} [{u['both_right_95_interval_over_combinations'][0]:.3f}, "
                     f"{u['both_right_95_interval_over_combinations'][1]:.3f}] | {u['digit_right']:.3f} | {u['colour_right']:.3f} | "
                     f"{u.get('fid', 'not read')} | {se['both_right']:.3f} | {se.get('fid', 'not read')} | "
                     f"{u['copying_share']:.4f} / {se['copying_share']:.4f} |")
    lines += ["", f"Correction minus joint, both right on unseen: {cj['difference']:+.4f}, 95% interval {cj['interval_95']}",
              f"Correction minus plain sum: {res['comparison']['correction_minus_plain_sum']['difference']:+.4f}, "
              f"95% interval {res['comparison']['correction_minus_plain_sum']['interval_95']}",
              f"FID floor (real half A against half B): {res.get('fid_floor', 'not read')}", "",
              *(["CoInD (percent of unseen pairs with both right, diagonal split): LACE 10.85, Composed GLIDE 7.40, CoInD 52.38 "
                 "(Figure 4a, p. 8); CoInD's upper bound minimised directly 23.44 (Table 3, p. 19); a plain conditional model 33.14, "
                 "CoInD as a conditional model 68.82 (Table 7a, p. 32)."] if SPLIT == "d44c" else
                [f"DCFM, Table 1, p. 7 (FID*, unseen; IID / non-IID): DCFM-A 11.41 / 9.29, DCFM-B 12.24 / 9.15, plain baselines 16.38 to "
                 "38.27; Table 4, p. 9: plain baselines' mean FID* 25.33, DCFM-A 10.35.",
                 "CoInD, Figure 4a, p. 8 (CS of AND on unseen pairs, diagonal partial support): LACE 10.85, Composed GLIDE 7.40, CoInD "
                 "52.38 (percent)."]), "", res["printed_beside"]["mixed"]]
    (folder / f"{name}.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({"against_the_bars": res["against_the_bars"], "comparison": res["comparison"]}), flush=True)


# ---------------------------------------------------------------------------------------------------------------------------------------

START = time.time()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--split", choices=tuple(SPLITS), default="d44")
    sub = ap.add_subparsers(dest="stage", required=True)
    p = sub.add_parser("splits")
    p.add_argument("--write", action="store_true")
    for name in ("data", "scorer", "checks", "joint-validate", "identity", "fid-check"):
        sub.add_parser(name).add_argument("--run", required=True)
    p = sub.add_parser("edm2-train")
    p.add_argument("--run", required=True)
    p.add_argument("--model", choices=MODELS, required=True)
    p.add_argument("--part-hours", type=float, default=22.0)
    p.add_argument("--batch-gpu", type=int, default=BATCH_GPU)
    p = sub.add_parser("wait")
    p.add_argument("--run", required=True)
    p.add_argument("--models", required=True)
    p.add_argument("--hours", type=float, default=20.0)
    p = sub.add_parser("corr-train")
    p.add_argument("--run", required=True)
    p.add_argument("--experts", help="three EDM2 snapshot paths, comma-separated (default the D44 experts' final snapshots)")
    p.add_argument("--updates", type=int, default=CORR_UPDATES)
    p.add_argument("--batch", type=int, default=CORR_BATCH)
    p.add_argument("--lr", type=float, default=CORR_LR)
    p.add_argument("--width", type=int, default=CORR_WIDTH)
    p.add_argument("--seed", type=int, default=CORR_SEED)
    p.add_argument("--val-every", type=int, default=CORR_VAL_EVERY)
    p.add_argument("--patience", type=int, default=CORR_PATIENCE)
    p.add_argument("--part-hours", type=float, default=22.0)
    p.add_argument("--stop-at", type=int, default=0, help="checks only: end this part after this many updates")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--limit", type=int, default=0, help="checks only: the first N training pictures")
    p = sub.add_parser("sample")
    p.add_argument("--run", required=True)
    p.add_argument("--system", choices=("plain", "corr", "joint"), required=True)
    p.add_argument("--set", choices=("unseen", "seen"), required=True)
    p.add_argument("--net", help="joint only: a snapshot path, or 'lowest' for the lowest-validation snapshot")
    p.add_argument("--resume", action="store_true", help="continue a set a cut-off job left: reload finished combinations, redraw the "
                   "others whole, check pictures already written against the redrawn ones, write only the missing ones")
    p = sub.add_parser("read")
    p.add_argument("--run", required=True)
    p.add_argument("--skip-fid", action="store_true")
    args = ap.parse_args(argv)
    use_split(args.split)
    {"splits": cmd_splits, "data": cmd_data, "scorer": cmd_scorer, "checks": cmd_checks, "edm2-train": cmd_edm2_train,
     "wait": cmd_wait, "corr-train": cmd_corr_train, "joint-validate": cmd_joint_validate, "identity": cmd_identity,
     "sample": cmd_sample, "fid-check": cmd_fid_check, "read": cmd_read}[args.stage](args)


if __name__ == "__main__":
    main()
