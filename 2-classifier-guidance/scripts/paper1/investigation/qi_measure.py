#!/usr/bin/env python3
"""Paper 1, the quality and interaction measurement pass QI1 to QI6 (registered in artifacts/notes/progress/setup/supervisor.md,
entry 2026-12-04 03:41 UTC). No new sampling: every read uses pictures already on disk. Output folder:
/datasets/mmolefe/poe_repair_min/paper1/paper1-qi-measure/ (qi1.json ... qi6.json, summary.md, the QI2 and QI6 sheets).

The registered entry fixes each measure and its 'needs work' threshold; they are copied into THRESHOLDS below and not changed here.
Where the entry leaves a free choice, the choice is stated here, written before any result was read:

Sets (all 626 evaluation touching cases, split.json evaluation, count-1/2/3 touching: 134, 236, 256), in case order:
  ours_s0, ours_s1, ours_s2      ours single try at training seeds 0, 1, 2 (B442 rows, P1-am seed rows)
  ours_b4_s0, ours_b4_s1, ...    ours best of 4 with the learned pick (P1-bt, P1-bw)
  joint_1, joint_5               the joint model one try and best of 5 (EXP-F-04)
  joint_b4                       the joint model with the same learned pick, best of 4 (P1-bv)
  joint_tuned                    the joint model's tuned single try (EXP-F-05 final, ema0.100-0001003-g2.0-r10)
  plainsum                       the plain sum
  real                           the 728 held-out scenes of the training pack (train.json settings validation_names)
Real renders hold 76, 269, 383 scenes at counts 1, 2, 3 against the evaluation's 134, 236, 256. CHOICE: wherever a generated set is
compared with the real renders as a distribution (QI3, QI4, QI5), each real picture is weighted by (evaluation share of its count) /
(real share of its count), so the real distribution has the evaluation's count mix. QI6 balances counts by subsampling instead.

QI1  occlusion wrong = occlusion_correct == 'no' (an empty call, no red meeting blue, is not wrong); colour missing = exactly one of
     red_count, blue_count is 0. Paired exact one-sided McNemar per training seed (b442_s0, s1, s2) against joint_best_of_1 and
     joint_best_of_5 over the 626 cases (exp_f_common.mcnemar on 'not wrong'). Rate per touching picture = occlusion 'no' over
     pictures whose occlusion call is not empty.
QI2  CHOICE: a pixel's colour margin is measured against the mean empty scene: red margin = (R - B) - (R - B of the mean empty
     scene), blue the other way round, because the empty floor's own R - B already reaches 0.032, above the 0.03 floor. A faint
     pixel of a colour: margin in [0.03, 0.1) and not a solid pixel of that colour (paper1_sample.colour_masks: foreground by 0.1 and
     raw margin above 0.1). A faint patch: an 8-connected component of faint pixels of one colour with at least 6 pixels, no pixel of
     which is 8-adjacent to (or on) a solid pixel of the same colour. Rate = share of pictures with at least one patch.
QI3  objects: the learned counter's peaks (paper1_best_sampler.LearnedCounter, P1-ai) split each colour's solid pixels
     (paper1_sample.colour_masks) by paper1_best_sampler.peak_regions (nearest peak within 8 pixels). Area = the region's pixels;
     base row = its lowest row (largest row index); centre = the peak (row, column).
     (a) CHOICE: log(area) is fitted as a quadratic in base row by weighted least squares on the real renders' objects with area > 0;
     a set's residual spread = the root mean square of its objects' residuals about that real fit (offset and spread both count);
     the standard deviation of the residuals is reported beside it. Pasted objects: an object of the colour of an 'add' action in
     the picture's repair log (the picked try's for best of 4) whose peak is the nearest of that colour to the action's 'to' point,
     within 8 pixels; reported apart from the rest.
     (b) CHOICE: one-dimensional Wasserstein-1 distances against the real renders (scipy.stats.wasserstein_distance, real weighted)
     of the object centres' rows, of their columns, and of each red object's distance to its nearest blue peak (pictures with both
     colours). 'Ours more than 1.25 times the joint model's' is read against the joint model one try, per quantity.
QI4  hue, saturation, value (matplotlib rgb_to_hsv) of each colour's solid pixels, pooled over pictures (real pixels weighted by
     their picture's weight). CHOICE: hue is circular, so red hue is shifted by 0.5 (mod 1) before the distance, which puts red
     away from the wrap. Wasserstein-1 per channel per colour against the real renders; compared with the joint model one try per
     channel and colour. Mostly purple: the repo's pixel rule (paper1_overlap_stats.purple_share inside the overlap of the seed's two
     lone samples' dilated object masks, share above 0.5), counted over the 626 cases. It needs lone samples, so it has no real-render
     value; a supplementary lone-free count is reported beside it (pictures with at least 6 purple pixels: foreground,
     |R - B| <= 0.1, and both R and B above G by more than 0.1).
QI5  CHOICE: features = DINOv2 ViT-B/14 with registers (~/.cache/torch/hub/checkpoints/dinov2_vitb14_reg4_pretrain.pth, code from
     the cached hub repo facebookresearch_dinov2_main), class token, pictures resized 64 to 224 bicubic with ImageNet normalisation.
     KID = unbiased squared MMD with the cubic polynomial kernel (x.y / d + 1)^3, real weighted as above. Bootstrap 2,000 replicates:
     generated pictures resampled uniformly, real pictures with probability proportional to weight, pairs of the same original
     picture left out of the within-set sums; percentile 95 percent interval. An unweighted KID is reported beside it.
QI6  CHOICE: per count k, min(real at k, 626-case set at k) pictures of each class (76, 236, 256: 568 per class), the generated
     cases and real scenes drawn once with a fixed seed and shared by both comparisons; 5 folds stratified by class and count, every
     picture held out once; balanced accuracy over the pooled held-out predictions (and per fold). Network: 4 convolution blocks
     (32, 64, 128, 128 channels, group norm with 8 groups, ReLU, 2 by 2 max pool), global average pool, one linear output. Group
     norm replaces the batch norm of the first run (kept in paper1-qi-measure/first-run-batchnorm/): in evaluation mode that
     network scored 0.5 balanced accuracy on its own training pictures (0.97 in training mode), so its held-out numbers measured
     the batch norm's running statistics, not the pictures. Adam 1e-3, 40 epochs,
     batch 64, horizontal flips; no early stopping. Gradient maps: SmoothGrad (16 copies, noise 0.03 on 0 to 1) of the 'generated'
     logit, absolute value, maximum over channels, on 16 held-out generated pictures the classifier calls generated, drawn with a
     fixed seed. Region labels are given by eye afterwards (subcommand qi6-labels) from the saved sheets.
QI7  (registered on supervisor.md, 2026-12-04 04:02 UTC; the coordinator's message fixed the reads; no thresholds, numbers only).
     Where the colour and material gap comes from. Sets:
       lone_expert_red, lone_expert_blue   the lone experts' own pictures at the 626 evaluation cases (paper1-first-lone-red and
                                           paper1-first-lone-blue, count-<k>/<seed>.png)
       lone_train_red, lone_train_blue     the experts' training pictures: loop-6/m10/data/r-full.zip and b-full.zip, the exact 64-pixel
                                           pictures the experts were trained on (zip picture i is render r<i // 5000 + 1> index
                                           i mod 5000 of loop-6/m7/s2/renders, squashed by clevr_data.to_64; checked on 12 pictures).
                                           CHOICE: one fixed draw of 626 per colour with the evaluation's count mix (134, 236, 256 from
                                           sets 1, 2, 3), seed SEED + 7 (red), SEED + 8 (blue), so the expert pictures and their training pictures have the
                                           same count mix and size.
       real                                the 728 held-out joint renders, weighted to the evaluation's count mix as in QI3 to QI5.
     (a) QI4's colour read on each colour's own solid pixels (the lone sets hold one colour), Wasserstein-1 per channel of the
     expert pictures against their training pictures and against the real joint renders; references: training pictures against the
     real joint renders, and ours seed 0 single try against the training pictures. KID with QI5's features and bootstrap for the
     same pairs. QI6's classifier (group norm, same training, 5 folds, per-count balance by the smaller side) for: real joint
     against lone expert (each colour), lone training against lone expert (each colour); references: real joint against lone
     training (each colour).
     (b) Audit, from the scene files and the renderer's settings records: per set, objects, material shares, size shares, shape
     shares, scenes with at least one metal object; the colour values and settings from the generator's properties.json and the
     settings-joint.txt records; sheets of 16 pictures per set at 64 pixels (with the scene file's metal count under each) to be
     looked at by eye; one side-by-side sheet of 8 cases.
QI8  (registered on supervisor.md, 2026-12-04 04:21 UTC; reads fixed by the coordinator's message; no bar, numbers only).
     Which sampler stage brings the saturation, brightness, loss of metal and ghosts. Sets, all at the 626 evaluation cases, in
     the order of the sampler's stages:
       plainsum         the plain sum (paper1-first-row-plainsum)
       methodA_once     Method A width 192, applied once per step, no centre head (paper1-methodA-joint4-w192-u48k-rows, update 23,500)
       methodA_twice    the same checkpoint applied twice per step (paper1-methodA-joint4-w192-u48k-twice/rows)
       centre_twice     the centre-head correction applied twice, no repair (paper1-methodA-joint4-w192-u48k-centre-twice/rows,
                        update 21,750)
       ours_s0          the same with the layout repair at step 14 (B442)
       ours_b4_s0       best of 4 with the learned pick (P1-bt)
       joint_1, real    the joint model one try; the 728 real joint renders (weighted to the evaluation's count mix)
     CHOICES. Objects are QI3's (learned-counter peaks, solid colour pixels split to the nearest peak within 8 pixels). An object is
     kept ('isolated') when none of its pixels lies within Chebyshev distance 2 of a solid pixel of the other colour or of a purple
     pixel (QI4's lone-free purple pixel: foreground, |R - B| <= 0.1, R and B both above G by more than 0.1), so every kept pixel is
     at least 3 pixels from both; objects with fewer than 6 pixels are dropped.
       colour       QI4's Wasserstein-1 per channel (hue with red shifted by 0.5, saturation, value) of the kept objects' pixels against
                    the real renders' kept objects' pixels, and the median saturation and value, per colour.
       metal proxy  per kept object, the within-object value spread: the 95th percentile minus the median of its pixels' value. A
                    metal object carries a bright highlight and dark reflections on its own body, so its spread is large whatever its
                    overall brightness. Reported per colour: the median spread, and the share of kept objects whose spread exceeds
                    the real renders' median spread for that colour (real = 0.5 by construction). Second read: the share of kept
                    object pixels above the real renders' 95th percentile of value (real = 0.05 by construction; this one also moves
                    with overall brightness). The spread is checked before use on the one-object training renders (r1 and b1,
                    5,000 each, material known from the scene file): its area under the ROC curve for metal against rubber.
       ghosts       QI2's rule on whole pictures, split as in QI2's post-hoc read: a patch within 2 pixels of a solid pixel of
                    either colour is an edge strip, otherwise a floating blob; share of pictures with at least one of each.
     Sheet: four evaluation cases (fixed draw), one row each, the eight sets side by side at the same seed (real: a render of the
     same count, not the same scene).
QI8b and P1-ck (supervisor page, 2026-12-04 04:28 UTC; P1-ck's bar there). The same reads on the 384 tuning touching cases
     (split.json tuning, the first 128 per count, as every screen), with the real renders weighted to equal thirds:
       counts and contact  the learned counter's counts right (red, blue) = (k, k); pixel contact (paper1_sample.contact); failure
                           types of the count misses as paper1_improved_sampler.py table defines them (too few: red + blue under 2k;
                           too many: over 2k; wrong split: total 2k but not (k, k)), from the learned counter
       ghosts              QI2's faint-patch rate and its edge-strip / floating split (QI8's rule)
       colour              QI8's isolated-object read (Wasserstein-1 per channel to real, median saturation and value) and QI4's
                           all-solid-pixel read
       KID                 QI5's, against real (QI7's kid_pair: DINOv2 ViT-B/14 class token, 2,000-sample bootstrap)
       classifier          QI6's (group norm), real (0) against the set (1), per count the smaller side's number
                           (76, 128, 128: 332 per class), 5 folds, held-out balanced accuracy
     QI8b sets: P1-u's saved schedule rows (checkpoint paper1-methodA-joint4-w192-u48k, no centre head, no repair):
       uniform (two passes every step = Method A twice), early (3 passes on steps 0-15, 1 after), middle (1 on 0-7, 3 on 8-23, 1
       after), late (1 on 0-15, 3 after); B442's screen rows beside them. Method A once was never drawn on these cases; QI8's
       626-case once and twice reads stand beside them, labelled as other cases.
     P1-ck sets: B442's screen rows; paper1_pass_schedule.py arms 0-15 (two passes on steps 0-15, one after) and 0-21.

Usage (co3 python; a small GPU helps QI5 and QI6, CPU works):
  python qi_measure.py all            # QI1 to QI6 and the summary
  python qi_measure.py qi2            # one QI
  python qi_measure.py qi6-labels --labels <json>   # merge hand labels of the gradient maps into qi6.json, rewrite the summary
"""
import argparse
import csv
import glob
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw
from scipy import ndimage, stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import exp_f_common as fc  # noqa: E402
import paper1_best_sampler as pbs  # noqa: E402
import paper1_count_read as pcr  # noqa: E402
import paper1_overlap_stats as pos  # noqa: E402
import paper1_sample as ps  # noqa: E402

ROOT = fc.ROOT
OUT = ROOT / "paper1-qi-measure"
BLIND = ROOT / "paper1-exp-f02-blind-seeds"
REAL_PACK = ROOT / "paper1-pack-joint4-touching" / "s1"
REAL_TRAIN = ROOT / "paper1-methodA-joint4-w192-u48k-centre" / "train.json"
DINO_REPO = Path.home() / ".cache/torch/hub/facebookresearch_dinov2_main"
DINO_WEIGHTS = Path.home() / ".cache/torch/hub/checkpoints/dinov2_vitb14_reg4_pretrain.pth"
SEED = 20261204

# Repair logs: (repairs.jsonl template, picks.json or None). For best of 4, the record matching (base seed, picked try).
SETS = {
    "ours_s0": ("paper1-p1af-centre-repair-c{k}/rows/count-{k}", ("paper1-p1af-centre-repair-c{k}/rows/repairs.jsonl", None)),
    "ours_s1": ("paper1-p1am-centre-s1-repair-c{k}/rows/count-{k}", ("paper1-p1am-centre-s1-repair-c{k}/rows/repairs.jsonl", None)),
    "ours_s2": ("paper1-p1am-centre-s2-repair-c{k}/rows/count-{k}", ("paper1-p1am-centre-s2-repair-c{k}/rows/repairs.jsonl", None)),
    "ours_b4_s0": ("paper1-p1bt-learned-pick-626/rows/count-{k}",
                   ("paper1-p1aj-n4-626/c{k}/repairs.jsonl", "paper1-p1bt-learned-pick-626/rows/picks.json")),
    "ours_b4_s1": ("paper1-p1bw-seeds-best4/s1/rows/count-{k}",
                   ("paper1-p1bw-seeds-best4/s1/c{k}/repairs.jsonl", "paper1-p1bw-seeds-best4/s1/rows/picks.json")),
    "ours_b4_s2": ("paper1-p1bw-seeds-best4/s2/rows/count-{k}",
                   ("paper1-p1bw-seeds-best4/s2/c{k}/repairs.jsonl", "paper1-p1bw-seeds-best4/s2/rows/picks.json")),
    "joint_1": ("paper1-exp-f04-matched-compute/best-of-1/count-{k}", None),
    "joint_5": ("paper1-exp-f04-matched-compute/best-of-5/count-{k}", None),
    "joint_b4": ("paper1-p1bv-joint-learned-pick/best-of-4/count-{k}", None),
    "joint_tuned": ("paper1-exp-f05-rival-tuning/final/ema0.100-0001003-g2.0-r10/count-{k}",
                    ("paper1-exp-f05-rival-tuning/final/ema0.100-0001003-g2.0-r10/repairs.jsonl", None)),
    "plainsum": ("paper1-first-row-plainsum/count-{k}", None),
}
QI8_SETS = {"methodA_once": "paper1-methodA-joint4-w192-u48k-rows/count-{k}",
            "methodA_twice": "paper1-methodA-joint4-w192-u48k-twice/rows/count-{k}",
            "centre_twice": "paper1-methodA-joint4-w192-u48k-centre-twice/rows/count-{k}"}
TUNING_SETS = {"p1u_uniform": "paper1-p1u-schedule-uniform/rows/count-{k}",
               "p1u_early": "paper1-p1u-schedule-early/rows/count-{k}",
               "p1u_middle": "paper1-p1u-schedule-middle/rows/count-{k}",
               "p1u_late": "paper1-p1u-schedule-late/rows/count-{k}",
               "b442_screen": "paper1-p1ah-screen-b442/rows/count-{k}",
               "p1ck_identity": "paper1-p1ck-screen/identity/count-{k}",
               "p1ck_0_15": "paper1-p1ck-screen/rows-0-15/count-{k}",
               "p1ck_0_21": "paper1-p1ck-screen/rows-0-21/count-{k}"}
QI8_ORDER = ["plainsum","methodA_once", "methodA_twice", "centre_twice", "ours_s0", "ours_b4_s0", "joint_1", "real"]
OURS = ["ours_s0", "ours_s1", "ours_s2", "ours_b4_s0", "ours_b4_s1", "ours_b4_s2"]
JOINT = "joint_1"

# The registered 'needs work' thresholds (supervisor.md, 2026-12-04 03:41 UTC), copied, not tuned.
THRESHOLDS = {
    "qi1": "claim if p < 0.05 at all three seeds; needs work if the joint model is better at any seed with p < 0.05",
    "qi2": {"over_real": 0.05, "over_joint_1": 0.05},
    "qi3": {"size_spread_ratio_to_real": 1.5, "position_ratio_to_joint": 1.25},
    "qi4": {"hsv_ratio_to_joint": 1.25, "mostly_purple_over_joint_pictures": 5},
    "qi5": "ours single try worse than the joint model one try with non-overlapping 95 percent intervals",
    "qi6": {"balanced_accuracy": 0.75, "over_joint": 0.05},
}
FAINT_LO, SOLID = 0.03, ps.COLOUR_MARGIN
FAINT_MIN = 6
EIGHT = np.ones((3, 3), bool)

_cache = {}


# ---------------------------------------------------------------------------------------------------------------------------------------
# Loading


CASE_SET = {"set": "evaluation", "limit": None}   # QI8b and P1-ck switch this to the 384 tuning cases (tuning, first 128 per count)


def cases():
    split = json.loads(fc.SPLIT.read_text())[CASE_SET["set"]]
    lim = CASE_SET["limit"]
    return [(k, s) for k in (1, 2, 3) for s in sorted(split[f"count-{k}"]["touching"])[:lim]]


def empty():
    if "empty" not in _cache:
        _cache["empty"] = ps.load_mean_empty(fc.MEAN_EMPTY)
    return _cache["empty"]


def pictures(name):
    """(n, 64, 64, 3) float on 0 to 1, in case order (real: validation_names order)."""
    if name not in _cache:
        if name == "real":
            paths = [REAL_PACK / n for n in real_names()]
        else:
            tmpl = SETS[name][0] if name in SETS else QI8_SETS[name] if name in QI8_SETS else TUNING_SETS[name]
            paths = [ROOT / tmpl.format(k=k) / f"{s:06d}.png" for k, s in cases()]
        _cache[name] = pcr.load_paths(paths)
    return _cache[name]


def real_names():
    return json.loads(REAL_TRAIN.read_text())["settings"]["validation_names"]


def counts_of(name):
    return np.array([int(n.split("/")[0].split("-")[1]) for n in real_names()]) if name == "real" else \
        np.array([k for k, _ in cases()])


def real_weights():
    """Per real picture: (evaluation share of its count) / (real share of its count)."""
    rk, ek = counts_of("real"), counts_of("ours_s0")
    w = np.array([(ek == k).mean() / (rk == k).mean() for k in rk])
    return w


def weights_of(name):
    return real_weights() if name == "real" else np.ones(len(cases()))


def peaks_of(name):
    key = ("peaks", name)
    if key not in _cache:
        _cache[key] = fc.counter().read(pictures(name).numpy())
    return _cache[key]


def all_names():
    return list(SETS) + ["real"]


# ---------------------------------------------------------------------------------------------------------------------------------------
# QI1: occlusion and missing colours from the EXP-F-02 blind calls


def qi1():
    key = json.loads((BLIND / "key.json").read_text())["key"]
    calls = {}
    for f in sorted(glob.glob(str(BLIND / "calls" / "calls-list-[0-9]*.csv"))):
        for r in csv.DictReader(open(f)):
            calls[r["picture"]] = r
    by = {}
    for e in key:
        for s in e["sets"]:
            by.setdefault(s, {})[(e["count"], e["seed"])] = calls[e["picture"]]
    order = cases()

    def flags(s):
        rows = [by[s][c] for c in order]
        occ_wrong = [r["occlusion_correct"].strip() == "no" for r in rows]
        called = [r["occlusion_correct"].strip() != "" for r in rows]
        missing = [(int(r["red_count"]) == 0) != (int(r["blue_count"]) == 0) for r in rows]
        return occ_wrong, called, missing

    out = {"rule": "occlusion wrong = occlusion_correct 'no'; colour missing = exactly one of red_count, blue_count is 0; paired "
                   "exact one-sided McNemar over the 626 cases, on 'not wrong'", "threshold": THRESHOLDS["qi1"], "sets": {},
           "tests": {}}
    for s in ["b442_s0", "b442_s1", "b442_s2", "joint_best_of_1", "joint_best_of_5"]:
        ow, called, miss = flags(s)
        out["sets"][s] = {"cases": len(ow), "occlusion_called": int(sum(called)), "occlusion_wrong": int(sum(ow)),
                          "occlusion_wrong_per_touching_picture": round(sum(ow) / max(1, sum(called)), 4),
                          "occlusion_wrong_per_case": round(sum(ow) / len(ow), 4), "colour_missing": int(sum(miss)),
                          "colour_missing_rate": round(sum(miss) / len(miss), 4)}
    for prop, idx in (("occlusion_wrong", 0), ("colour_missing", 2)):
        res = {}
        for j in ("joint_best_of_1", "joint_best_of_5"):
            jj = flags(j)[idx]
            per = {}
            for s in ("b442_s0", "b442_s1", "b442_s2"):
                oo = flags(s)[idx]
                m = fc.mcnemar([not v for v in oo], [not v for v in jj])
                per[s] = {"ours_wrong": int(sum(oo)), "joint_wrong": int(sum(jj)), "only_ours_wrong": m["only_b"],
                          "only_joint_wrong": m["only_a"], "p_ours_better": round(m["p_a_better"], 6),
                          "p_joint_better": round(m["p_b_better"], 6)}
            res[j] = {"per_seed": per, "claim_all_three_p_below_0.05": all(v["p_ours_better"] < 0.05 for v in per.values()),
                      "joint_better_any_seed_p_below_0.05": any(v["p_joint_better"] < 0.05 for v in per.values())}
        out["tests"][prop] = res
    return fc.write_json(OUT / "qi1.json", out), out


# ---------------------------------------------------------------------------------------------------------------------------------------
# QI2: ghosting


def faint_patches(img, emp):
    """img (64, 64, 3) tensor. List of (colour, boolean mask) for each faint patch."""
    red_s, blue_s = (m[0].numpy() for m in ps.colour_masks(img[None], emp))
    rb = (img[..., 0] - img[..., 2]).numpy() - (emp[..., 0] - emp[..., 2]).numpy()
    out = []
    for colour, margin, solid in (("red", rb, red_s), ("blue", -rb, blue_s)):
        faint = (margin >= FAINT_LO) & (margin < SOLID) & ~solid
        near_solid = ndimage.binary_dilation(solid, EIGHT)
        lab, n = ndimage.label(faint, EIGHT)
        for i in range(1, n + 1):
            comp = lab == i
            if comp.sum() >= FAINT_MIN and not (comp & near_solid).any():
                out.append((colour, comp))
    return out


def qi2():
    emp = empty()
    out = {"rule": f"faint pixel: colour margin against the mean empty scene in [{FAINT_LO}, {SOLID}) and not solid of that colour; "
                   f"patch: 8-connected, at least {FAINT_MIN} pixels, not 8-adjacent to a solid pixel of its colour",
           "threshold": THRESHOLDS["qi2"], "sets": {}}
    per_pic = {}
    for name in all_names():
        imgs = pictures(name)
        pats = [faint_patches(im, emp) for im in imgs]
        per_pic[name] = pats
        has = np.array([len(p) > 0 for p in pats])
        kk = counts_of(name)
        out["sets"][name] = {"pictures": len(pats), "with_patch": int(has.sum()), "rate": round(float(has.mean()), 4),
                             "rate_ci": fc.binom_ci(int(has.sum()), len(pats)),
                             "rate_count_weighted": round(float(np.average(has, weights=weights_of(name))), 4),
                             "per_count": {k: round(float(has[kk == k].mean()), 4) for k in (1, 2, 3)},
                             "patches": int(sum(len(p) for p in pats)),
                             "red_patches": int(sum(c == "red" for p in pats for c, _ in p)),
                             "blue_patches": int(sum(c == "blue" for p in pats for c, _ in p))}
    real, joint = out["sets"]["real"]["rate"], out["sets"][JOINT]["rate"]
    for name, v in out["sets"].items():
        v["minus_real"] = round(v["rate"] - real, 4)
        v["minus_joint_1"] = round(v["rate"] - joint, 4)
        v["needs_work_rule_hit"] = name in OURS and (v["minus_real"] > 0.05 or v["minus_joint_1"] > 0.05)
    # Sheet: 16 pictures with a patch, ours single try at seed 0 first, then the joint model one try; each plain beside marked.
    # Post hoc, not registered (added after the first sheet was looked at): a patch within 2 pixels of a solid pixel of either colour
    # is an edge fringe; one farther away is a floating ghost on the floor.
    for name in all_names():
        emp_np = emp
        fr = fl = pics_floating = 0
        for im, pats in zip(pictures(name), per_pic[name]):
            if not pats:
                continue
            red_s, blue_s = (m[0].numpy() for m in ps.colour_masks(im[None], emp_np))
            near = ndimage.binary_dilation(red_s | blue_s, EIGHT, iterations=2)
            kinds = [bool((comp & near).any()) for _, comp in pats]
            fr += sum(kinds)
            fl += len(kinds) - sum(kinds)
            pics_floating += (len(kinds) - sum(kinds)) > 0
        out["sets"][name]["post_hoc_edge_fringe_patches"] = fr
        out["sets"][name]["post_hoc_floating_patches"] = fl
        out["sets"][name]["post_hoc_pictures_with_floating_patch"] = pics_floating
        out["sets"][name]["post_hoc_floating_rate"] = round(pics_floating / len(per_pic[name]), 4)
    out["post_hoc_note"] = ("not registered, added after the first sheet: a patch within 2 pixels of a solid pixel of either colour "
                            "counts as an edge fringe, a farther one as a floating ghost")
    joint_has = [(JOINT, i) for i, p in enumerate(per_pic[JOINT]) if p][:4]
    picks = [("ours_s0", i) for i, p in enumerate(per_pic["ours_s0"]) if p][:16 - len(joint_has)] + joint_has
    tiles, labels = [], []
    for name, i in picks:
        tiles.append(marked_tile(pictures(name)[i], per_pic[name][i]))
        k, s = cases()[i]
        labels.append(f"{name} c{k} {s}")
    sheet_path = OUT / "qi2-ghost-sheet.png"
    tile_sheet(tiles, labels, 4).save(sheet_path)
    out["sheet"] = str(sheet_path)
    out["sheet_note"] = ("each tile: the picture (left) and the same picture with each faint patch boxed (right; yellow box = faint "
                         "red patch, green box = faint blue patch, patch pixels tinted), 4x nearest-neighbour")
    out["sheet_pictures"] = labels
    return fc.write_json(OUT / "qi2.json", out), out


def marked_tile(img, pats, scale=4):
    base = Image.fromarray((img.numpy() * 255).round().astype(np.uint8)).resize((64 * scale, 64 * scale), Image.NEAREST)
    mark = np.asarray(base).copy()
    for colour, comp in pats:
        big = np.kron(comp, np.ones((scale, scale), bool))
        tint = np.array([255, 255, 0] if colour == "red" else [0, 255, 0])
        mark[big] = (0.5 * mark[big] + 0.5 * tint).astype(np.uint8)
    mark = Image.fromarray(mark)
    d = ImageDraw.Draw(mark)
    for colour, comp in pats:
        ys, xs = np.nonzero(comp)
        d.rectangle([xs.min() * scale - 2, ys.min() * scale - 2, (xs.max() + 1) * scale + 1, (ys.max() + 1) * scale + 1],
                    outline=(255, 255, 0) if colour == "red" else (0, 255, 0), width=2)
    out = Image.new("RGB", (base.width * 2 + 4, base.height), "white")
    out.paste(base, (0, 0))
    out.paste(mark, (base.width + 4, 0))
    return out


def tile_sheet(tiles, labels, columns, gap=8):
    w, h = tiles[0].size
    lh = 14
    rows = (len(tiles) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * (w + gap), rows * (h + gap + lh)), "white")
    d = ImageDraw.Draw(sheet)
    for i, t in enumerate(tiles):
        x, y = (i % columns) * (w + gap), (i // columns) * (h + gap + lh)
        sheet.paste(t, (x, y))
        d.text((x + 2, y + h + 1), labels[i], fill="black")
    return sheet


# ---------------------------------------------------------------------------------------------------------------------------------------
# QI3: layout realism


def pasted_points(name):
    """Per case index: list of (colour, (row, col)) of 'add' actions in the final picture's repair record."""
    src = SETS[name][1]
    pts = [[] for _ in cases()]
    if src is None:
        return pts
    tmpl, picks = src
    picked = {}
    if picks:
        for p in json.loads((ROOT / picks).read_text()):
            picked[(p["count"], p["seed"])] = p["try"]
    recs = {}
    for k in (1, 2, 3):
        for line in open(ROOT / tmpl.format(k=k)):
            r = json.loads(line)
            seed = r.get("base_seed", r["seed"])
            if picks and r.get("try") != picked.get((r["count"], seed)):
                continue
            recs[(r["count"], seed)] = r
    for i, c in enumerate(cases()):
        r = recs.get(c)
        if r is None:
            raise SystemExit(f"{name}: no repair record for {c}")
        pts[i] = [(a["colour"], tuple(a["to"])) for a in r.get("actions", []) if a.get("kind") == "add"]
    return pts


def objects_of(name):
    """Rows: picture index, colour, peak row, peak col, area, base row, pasted."""
    key = ("objects", name)
    if key in _cache:
        return _cache[key]
    imgs, emp = pictures(name), empty()
    red, blue = (m.numpy() for m in ps.colour_masks(imgs, emp))
    pk = peaks_of(name)
    pasted = pasted_points(name) if name != "real" else [[] for _ in imgs]
    rows = []
    for i in range(len(imgs)):
        for ci, (colour, mask) in enumerate((("red", red[i]), ("blue", blue[i]))):
            peaks = pk[i][ci]
            regs = pbs.peak_regions(mask, peaks)
            flagged = set()
            for c2, (ty, tx) in pasted[i]:
                if c2 != colour or not peaks:
                    continue
                d = [np.hypot(py - ty, px - tx) for py, px in peaks]
                j = int(np.argmin(d))
                if d[j] <= pbs.REGION_RADIUS:
                    flagged.add(j)
            for j, ((py, px), reg) in enumerate(zip(peaks, regs)):
                area = int(reg.sum())
                base = int(np.nonzero(reg.any(1))[0].max()) if area else -1
                rows.append((i, colour, py, px, area, base, j in flagged))
    _cache[key] = rows
    return rows


def red_blue_nearest(name):
    pk = peaks_of(name)
    d, idx = [], []
    for i, (rp, bp) in enumerate(pk):
        if rp and bp:
            B = np.array(bp, float)
            for p in rp:
                d.append(float(np.sqrt(((B - np.array(p, float)) ** 2).sum(1)).min()))
                idx.append(i)
    return np.array(d), np.array(idx, int)


def qi3():
    w_real = real_weights()
    ro = objects_of("real")
    ra = np.array([(r[4], r[5], w_real[r[0]]) for r in ro if r[4] > 0], float)
    X = np.stack([np.ones(len(ra)), ra[:, 1], ra[:, 1] ** 2], 1)
    sw = np.sqrt(ra[:, 2])
    coef = np.linalg.lstsq(X * sw[:, None], np.log(ra[:, 0]) * sw, rcond=None)[0]

    def resid(area, base):
        return np.log(area) - (coef[0] + coef[1] * base + coef[2] * base ** 2)

    def spread(res, w):
        if len(res) == 0:
            return None, None
        rms = float(np.sqrt(np.average(res ** 2, weights=w)))
        mu = np.average(res, weights=w)
        return rms, float(np.sqrt(np.average((res - mu) ** 2, weights=w)))

    out = {"rule": "objects = learned-counter peaks with each colour's solid pixels split to the nearest peak within 8 pixels; "
                   "(a) log(area) quadratic in base row, weighted fit on the real renders; spread = root mean square residual about "
                   "that fit; (b) 1-D Wasserstein-1 against the real renders (real weighted to the evaluation's count mix) of the "
                   "peak rows, peak columns and each red peak's distance to the nearest blue peak",
           "fit_log_area_on_base_row": [float(c) for c in coef], "threshold": THRESHOLDS["qi3"], "sets": {}}
    real_rows = np.array([r[2] for r in ro], float)
    real_cols = np.array([r[3] for r in ro], float)
    real_ow = np.array([w_real[r[0]] for r in ro])
    rd, ri = red_blue_nearest("real")
    for name in all_names():
        objs = objects_of(name)
        w = weights_of(name)
        ow = np.array([w[r[0]] for r in objs])
        a = [r for r in objs if r[4] > 0]
        res = resid(np.array([r[4] for r in a], float), np.array([r[5] for r in a], float))
        aw = np.array([w[r[0]] for r in a])
        pasted = np.array([r[6] for r in a], bool)
        rms, sd = spread(res, aw)
        rms_np, sd_np = spread(res[~pasted], aw[~pasted])
        rms_p, sd_p = spread(res[pasted], aw[pasted]) if pasted.any() else (None, None)
        d, di = red_blue_nearest(name)
        rows = np.array([r[2] for r in objs], float)
        cols = np.array([r[3] for r in objs], float)
        v = {"objects": len(objs), "objects_without_pixels": len(objs) - len(a), "pasted_objects": int(pasted.sum()),
             "size_rms_residual": rms, "size_residual_sd": sd, "size_rms_residual_not_pasted": rms_np,
             "size_residual_sd_not_pasted": sd_np, "size_rms_residual_pasted": rms_p, "size_residual_sd_pasted": sd_p,
             "mean_residual": float(np.average(res, weights=aw))}
        if name != "real":
            v["w1_rows"] = float(stats.wasserstein_distance(rows, real_rows, ow, real_ow))
            v["w1_cols"] = float(stats.wasserstein_distance(cols, real_cols, ow, real_ow))
            v["w1_red_to_blue_nearest"] = float(stats.wasserstein_distance(d, rd, w[di], w_real[ri]))
        v["median_red_to_blue_nearest"] = float(np.median(d)) if len(d) else None
        out["sets"][name] = v
    real_rms = out["sets"]["real"]["size_rms_residual"]
    j = out["sets"][JOINT]
    for name, v in out["sets"].items():
        v["size_spread_ratio_to_real"] = round(v["size_rms_residual"] / real_rms, 4)
        if name != "real":
            for q in ("w1_rows", "w1_cols", "w1_red_to_blue_nearest"):
                v[q + "_ratio_to_joint_1"] = round(v[q] / j[q], 4)
        if name in OURS:
            v["needs_work_rule_hit_size"] = v["size_spread_ratio_to_real"] > 1.5
            v["needs_work_rule_hit_positions"] = [q for q in ("w1_rows", "w1_cols", "w1_red_to_blue_nearest")
                                                  if v[q + "_ratio_to_joint_1"] > 1.25]
    return fc.write_json(OUT / "qi3.json", out), out


# ---------------------------------------------------------------------------------------------------------------------------------------
# QI4: colour fidelity


def hsv_pixels(name):
    from matplotlib.colors import rgb_to_hsv
    imgs = pictures(name)
    red, blue = (m.numpy() for m in ps.colour_masks(imgs, empty()))
    w = weights_of(name)
    out = {}
    for colour, mask in (("red", red), ("blue", blue)):
        idx = np.nonzero(mask)
        hsv = rgb_to_hsv(imgs.numpy()[idx])
        if colour == "red":
            hsv[:, 0] = (hsv[:, 0] + 0.5) % 1.0
        out[colour] = (hsv, w[idx[0]])
    return out


def purple_free(imgs, emp):
    fg = ps.foreground(imgs, emp)
    r, g, b = imgs[..., 0], imgs[..., 1], imgs[..., 2]
    purple = fg & ((r - b).abs() <= ps.COLOUR_MARGIN) & (r - g > 0.1) & (b - g > 0.1)
    return purple.flatten(1).sum(1).numpy()


def qi4():
    emp = empty()
    real = hsv_pixels("real")
    # lone overlap per case, once
    ov = []
    for k in (1, 2, 3):
        seeds = [s for kk, s in cases() if kk == k]
        overlap, _ = pos.lone_overlap(pcr.LONE_RED, pcr.LONE_BLUE, k, seeds, emp)
        ov.append(overlap)
    overlap = torch.cat(ov)
    out = {"rule": "Wasserstein-1 per channel (hue, saturation, value; red hue shifted by 0.5) of each colour's solid pixels "
                   "against the real renders (real weighted to the evaluation's count mix); mostly purple = paper1_overlap_stats "
                   "purple share inside the seed's lone-sample overlap above 0.5; supplementary lone-free purple pictures = at least "
                   "6 pixels foreground, |R - B| <= 0.1, R and B both above G by more than 0.1", "threshold": THRESHOLDS["qi4"],
           "sets": {}}
    for name in all_names():
        hp = hsv_pixels(name) if name != "real" else real
        v = {}
        for colour in ("red", "blue"):
            h, w = hp[colour]
            rh, rw = real[colour]
            v[f"{colour}_pixels"] = len(h)
            v[f"{colour}_median_hsv"] = [round(float(x), 4) for x in np.median(h, 0)] if len(h) else None
            if name != "real":
                for ci, ch in enumerate("hsv"):
                    v[f"w1_{colour}_{ch}"] = float(stats.wasserstein_distance(h[:, ci], rh[:, ci], w, rw)) if len(h) else None
        imgs = pictures(name)
        pf = purple_free(imgs, emp)
        v["purple_free_pictures"] = int((pf >= 6).sum())
        if name != "real":
            sh = pos.purple_share(imgs, emp, overlap)
            v["mostly_purple"] = int(sum(s is not None and s > pos.MOSTLY_PURPLE for s in sh))
            v["overlap_with_foreground"] = int(sum(s is not None for s in sh))
        out["sets"][name] = v
    j = out["sets"][JOINT]
    for name, v in out["sets"].items():
        if name == "real":
            continue
        for colour in ("red", "blue"):
            for ch in "hsv":
                q = f"w1_{colour}_{ch}"
                v[q + "_ratio_to_joint_1"] = round(v[q] / j[q], 4) if v[q] is not None and j[q] else None
        v["mostly_purple_minus_joint_1"] = v["mostly_purple"] - j["mostly_purple"]
        if name in OURS:
            v["needs_work_rule_hit_hsv"] = [q for q in v if q.endswith("_ratio_to_joint_1") and v[q] is not None and v[q] > 1.25]
            v["needs_work_rule_hit_purple"] = v["mostly_purple_minus_joint_1"] >= 5
    return fc.write_json(OUT / "qi4.json", out), out


# ---------------------------------------------------------------------------------------------------------------------------------------
# QI5: KID with DINOv2 features


def dino():
    if "dino" not in _cache:
        m = torch.hub.load(str(DINO_REPO), "dinov2_vitb14_reg", source="local", pretrained=False)
        m.load_state_dict(torch.load(DINO_WEIGHTS, map_location="cpu"))
        _cache["dino"] = m.to(ps.DEV).eval().requires_grad_(False)
    return _cache["dino"]


@torch.no_grad()
def features(name):
    key = ("feat", name)
    if key not in _cache:
        m = dino()
        mean = torch.tensor([0.485, 0.456, 0.406], device=ps.DEV).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=ps.DEV).view(1, 3, 1, 1)
        x = pictures(name).permute(0, 3, 1, 2)
        fs = []
        for i in range(0, len(x), 128):
            b = F.interpolate(x[i:i + 128].to(ps.DEV), size=224, mode="bicubic", align_corners=False).clamp(0, 1)
            fs.append(m((b - mean) / std).float().cpu())
        _cache[key] = torch.cat(fs).double()
    return _cache[key]


def kid_from(Kxx, Kyy, Kxy, ix, iy, wy=None):
    """Unbiased squared MMD; pairs of the same original picture (equal index) left out of the within-set sums."""
    mx = (ix[:, None] != ix[None, :]).double()
    my = (iy[:, None] != iy[None, :]).double()
    kxx = (Kxx[ix][:, ix] * mx).sum() / mx.sum()
    if wy is None:
        kyy = (Kyy[iy][:, iy] * my).sum() / my.sum()
        kxy = Kxy[ix][:, iy].mean()
    else:
        ww = wy[iy][:, None] * wy[iy][None, :] * my
        kyy = (Kyy[iy][:, iy] * ww).sum() / ww.sum()
        kxy = (Kxy[ix][:, iy] * wy[iy][None, :]).sum() / (len(ix) * wy[iy].sum())
    return float(kxx + kyy - 2 * kxy)


def qi5(boot=2000):
    fr = features("real").to(ps.DEV)
    d = fr.shape[1]
    kern = lambda a, b: (a @ b.T / d + 1) ** 3
    Kyy = kern(fr, fr)
    w = torch.tensor(real_weights(), dtype=torch.float64, device=ps.DEV)
    out = {"rule": "KID = unbiased squared MMD, cubic polynomial kernel, DINOv2 ViT-B/14 with registers class-token features "
                   "(cached dinov2_vitb14_reg4_pretrain.pth), 64 to 224 bicubic, ImageNet normalisation; real weighted to the "
                   "evaluation's count mix; 2,000 bootstrap replicates, percentile 95 percent interval",
           "features": str(DINO_WEIGHTS), "threshold": THRESHOLDS["qi5"], "sets": {}}
    ny = len(fr)
    for name in SETS:
        fx = features(name).to(ps.DEV)
        Kxx, Kxy = kern(fx, fx), kern(fx, fr)
        nx = len(fx)
        ax, ay = torch.arange(nx, device=ps.DEV), torch.arange(ny, device=ps.DEV)
        kid_w = kid_from(Kxx, Kyy, Kxy, ax, ay, w)
        kid_u = kid_from(Kxx, Kyy, Kxy, ax, ay)
        g = torch.Generator(device=ps.DEV).manual_seed(SEED)
        p = w / w.sum()
        bw, bu = [], []
        for _ in range(boot):
            ix = torch.randint(0, nx, (nx,), generator=g, device=ps.DEV)
            iyw = torch.multinomial(p, ny, replacement=True, generator=g)
            iyu = torch.randint(0, ny, (ny,), generator=g, device=ps.DEV)
            bw.append(kid_from(Kxx, Kyy, Kxy, ix, iyw))
            bu.append(kid_from(Kxx, Kyy, Kxy, ix, iyu))
        out["sets"][name] = {"kid_x1000": round(kid_w * 1000, 4),
                             "ci95_x1000": [round(float(np.percentile(bw, q)) * 1000, 4) for q in (2.5, 97.5)],
                             "kid_unweighted_x1000": round(kid_u * 1000, 4),
                             "ci95_unweighted_x1000": [round(float(np.percentile(bu, q)) * 1000, 4) for q in (2.5, 97.5)]}
    j = out["sets"][JOINT]
    for name, v in out["sets"].items():
        if name in OURS:
            v["needs_work_rule_hit"] = v["ci95_x1000"][0] > j["ci95_x1000"][1]
            v["intervals_overlap_joint_1"] = not (v["ci95_x1000"][0] > j["ci95_x1000"][1] or v["ci95_x1000"][1] < j["ci95_x1000"][0])
    return fc.write_json(OUT / "qi5.json", out), out


# ---------------------------------------------------------------------------------------------------------------------------------------
# QI6: where pictures look fake


class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        layers, c = [], 3
        for o in (32, 64, 128, 128):
            layers += [nn.Conv2d(c, o, 3, padding=1), nn.GroupNorm(8, o), nn.ReLU(), nn.MaxPool2d(2)]
            c = o
        self.f = nn.Sequential(*layers)
        self.out = nn.Linear(c, 1)

    def forward(self, x):
        return self.out(self.f(x).mean((2, 3)))[:, 0]


def qi6_design():
    rng = np.random.default_rng(SEED)
    rk, gk = counts_of("real"), counts_of("ours_s0")
    real_idx, gen_idx = [], []
    for k in (1, 2, 3):
        n = min((rk == k).sum(), (gk == k).sum())
        real_idx += sorted(rng.choice(np.nonzero(rk == k)[0], n, replace=False).tolist())
        gen_idx += sorted(rng.choice(np.nonzero(gk == k)[0], n, replace=False).tolist())
    real_idx, gen_idx = np.array(real_idx), np.array(gen_idx)
    fold_r, fold_g = np.zeros(len(real_idx), int), np.zeros(len(gen_idx), int)
    for k in (1, 2, 3):
        for idx, fold, kk in ((real_idx, fold_r, rk), (gen_idx, fold_g, gk)):
            sel = np.nonzero(kk[idx] == k)[0]
            fold[rng.permutation(sel)] = np.arange(len(sel)) % 5
    return real_idx, gen_idx, fold_r, fold_g


def train_cnn(x, y, seed, epochs=40):
    torch.manual_seed(seed)
    net = SmallCNN().to(ps.DEV)
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    n = len(x)
    g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        net.train()
        perm = torch.randperm(n, generator=g)
        for i in range(0, n, 64):
            b = perm[i:i + 64]
            xb, yb = x[b].to(ps.DEV), y[b].to(ps.DEV)
            flip = torch.rand(len(b), generator=g) < 0.5
            xb[flip.to(ps.DEV)] = xb[flip.to(ps.DEV)].flip(-1)
            loss = F.binary_cross_entropy_with_logits(net(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


def smoothgrad(net, x, copies=16, noise=0.03, seed=SEED):
    g = torch.Generator(device=ps.DEV).manual_seed(seed)
    acc = torch.zeros_like(x)
    for _ in range(copies):
        xn = (x + noise * torch.randn(x.shape, generator=g, device=ps.DEV)).requires_grad_(True)
        net(xn).sum().backward()
        acc += xn.grad.abs()
    return (acc / copies).amax(1)


def qi6():
    real_idx, gen_idx, fold_r, fold_g = qi6_design()
    real_x = pictures("real").permute(0, 3, 1, 2)[real_idx]
    out = {"rule": "small CNN real (0) against generated (1); per count min of both (76, 236, 256: 568 per class), shared draws; "
                   "5 folds stratified by class and count; balanced accuracy over pooled held-out predictions; SmoothGrad maps of "
                   "the generated logit on 16 held-out generated pictures called generated", "threshold": THRESHOLDS["qi6"],
           "per_class": int(len(real_idx)), "sets": {}}
    for name in ("ours_s0", JOINT):
        gen_x = pictures(name).permute(0, 3, 1, 2)[gen_idx]
        x = torch.cat([real_x, gen_x])
        y = torch.cat([torch.zeros(len(real_x)), torch.ones(len(gen_x))])
        fold = np.concatenate([fold_r, fold_g])
        prob = np.zeros(len(x))
        nets = {}
        for f in range(5):
            tr, te = np.nonzero(fold != f)[0], np.nonzero(fold == f)[0]
            net = train_cnn(x[tr].clone(), y[tr], SEED + f)
            with torch.no_grad():
                prob[te] = torch.sigmoid(torch.cat([net(x[te][i:i + 256].to(ps.DEV)) for i in range(0, len(te), 256)])).cpu().numpy()
            nets[f] = net
        pred = prob > 0.5
        yy = y.numpy().astype(bool)
        tpr, tnr = pred[yy].mean(), (~pred[~yy]).mean()
        per_fold = []
        for f in range(5):
            m = fold == f
            per_fold.append(round(float(0.5 * (pred[m & yy].mean() + (~pred[m & ~yy]).mean())), 4))
        # gradient maps
        rng = np.random.default_rng(SEED + 1)
        called = np.nonzero(yy & pred)[0]
        chosen = sorted(rng.choice(called, 16, replace=False).tolist())
        maps, tiles, labels = [], [], []
        for i in chosen:
            net = nets[int(fold[i])]
            sm = smoothgrad(net, x[i:i + 1].to(ps.DEV))[0].cpu().numpy()
            maps.append(sm)
            gi = int(gen_idx[i - len(real_x)])
            k, s = cases()[gi]
            labels.append(f"{name} c{k} {s} p={prob[i]:.2f}")
            tiles.append(map_tile(x[i].permute(1, 2, 0).numpy(), sm))
        np.save(OUT / f"qi6-maps-{name}.npy", np.stack(maps))
        sheet_path = OUT / f"qi6-gradient-sheet-{name}.png"
        tile_sheet(tiles, labels, 4).save(sheet_path)
        out["sets"][name] = {"balanced_accuracy": round(float(0.5 * (tpr + tnr)), 4), "per_fold": per_fold,
                             "true_generated_rate": round(float(tpr), 4), "true_real_rate": round(float(tnr), 4),
                             "map_pictures": [f"c{cases()[int(gen_idx[i - len(real_x)])][0]} {cases()[int(gen_idx[i - len(real_x)])][1]}"
                                              for i in chosen],
                             "maps": str(OUT / f"qi6-maps-{name}.npy"), "sheet": str(sheet_path), "labels": None}
    o, j = out["sets"]["ours_s0"], out["sets"][JOINT]
    o["needs_work_rule_hit"] = o["balanced_accuracy"] > 0.75 and o["balanced_accuracy"] - j["balanced_accuracy"] > 0.05
    out["sheet_note"] = ("each tile: the picture, the SmoothGrad map (white = largest gradient, scaled to the map's 99th percentile) "
                         "and the map over the picture, 4x nearest-neighbour")
    return fc.write_json(OUT / "qi6.json", out), out


def map_tile(img, sm, scale=4):
    import matplotlib.cm as cm
    a = np.clip(sm / (np.percentile(sm, 99) + 1e-12), 0, 1)
    pic = (img * 255).round().astype(np.uint8)
    heat = (cm.inferno(a)[..., :3] * 255).astype(np.uint8)
    over = (0.45 * pic + 0.55 * heat).astype(np.uint8)
    parts = [Image.fromarray(p).resize((64 * scale, 64 * scale), Image.NEAREST) for p in (pic, heat, over)]
    out = Image.new("RGB", (3 * 64 * scale + 8, 64 * scale), "white")
    for n, p in enumerate(parts):
        out.paste(p, (n * (64 * scale + 4), 0))
    return out


def qi6_labels(path):
    """labels JSON: {set name: [label per map picture, in qi6.json map_pictures order]} from shadow, edge or join, ghost, object
    body, floor."""
    allowed = {"shadow", "edge or join", "ghost", "object body", "floor"}
    labels = json.loads(Path(path).read_text())
    q = json.loads((OUT / "qi6.json").read_text())
    for name, ls in labels.items():
        bad = [l for l in ls if l not in allowed]
        if bad or len(ls) != 16:
            raise SystemExit(f"{name}: 16 labels from {sorted(allowed)} needed; got {len(ls)}, bad {bad}")
        q["sets"][name]["labels"] = ls
        q["sets"][name]["label_counts"] = {a: ls.count(a) for a in sorted(allowed)}
    fc.write_json(OUT / "qi6.json", q)
    summary()


# ---------------------------------------------------------------------------------------------------------------------------------------
# QI7: where the colour and material gap comes from


LOOP6 = Path("/datasets/mmolefe/poe_repair_min/loop-6")
LONE_ZIP = {"red": LOOP6 / "m10/data/r-full.zip", "blue": LOOP6 / "m10/data/b-full.zip"}
LONE_RENDERS = LOOP6 / "m7/s2/renders"
LONE_EXPERT = {"red": ROOT / "paper1-first-lone-red", "blue": ROOT / "paper1-first-lone-blue"}
GEN_DIR = Path("/datasets/mmolefe/poe_repair_min/loop-5/third_party/clevr-dataset-gen/image_generation")
JOINT_SOURCES = [(0, 99999, "paper1-render-joint2", 0), (100000, 199999, "paper1-first-render-joint", 100000),
                 (200000, 299999, "paper1-render-joint3", 200000), (400000, 499999, "paper1-render-joint4", 400000)]


def lone_train_draw(colour):
    """Zip indices of the fixed 626-picture draw with the evaluation's count mix, and their counts."""
    rng = np.random.default_rng(SEED + 7 + (0 if colour == "red" else 1))
    ek = counts_of("ours_s0")
    idx, ks = [], []
    for k in (1, 2, 3):
        n = int((ek == k).sum())
        pick = sorted(rng.choice(5000, n, replace=False).tolist())
        idx += [(k - 1) * 5000 + i for i in pick]
        ks += [k] * n
    return np.array(idx), np.array(ks)


def qi7_pictures(name):
    if name in _cache:
        return _cache[name]
    import io
    import zipfile
    kind, colour = name.rsplit("_", 1)
    if kind == "lone_expert":
        paths = [LONE_EXPERT[colour] / f"count-{k}" / f"{s:06d}.png" for k, s in cases()]
        _cache[name] = pcr.load_paths(paths)
    else:
        idx, _ = lone_train_draw(colour)
        z = zipfile.ZipFile(LONE_ZIP[colour])
        arr = [np.asarray(Image.open(io.BytesIO(z.read(f"{i // 1000:05d}/img{i:08d}.png"))).convert("RGB")) for i in idx]
        _cache[name] = torch.from_numpy(np.stack(arr)).float() / 255.0
    return _cache[name]


def qi7_counts(name):
    if name.startswith("lone_train"):
        return lone_train_draw(name.rsplit("_", 1)[1])[1]
    return counts_of("real" if name == "real" else "ours_s0")


def check_zip_mapping(n=12):
    """Zip picture i equals to_64 of render <c><i // 5000 + 1>_<i mod 5000>, on n pictures per colour."""
    import io
    import zipfile
    sys.path.insert(0, str(HERE.parent.parent / "method_search"))
    from clevr_data import to_64
    rng = np.random.default_rng(SEED)
    out = {}
    for colour, c in (("red", "r"), ("blue", "b")):
        z = zipfile.ZipFile(LONE_ZIP[colour])
        same = 0
        for i in rng.choice(15000, n, replace=False):
            a = np.asarray(Image.open(io.BytesIO(z.read(f"{i // 1000:05d}/img{i:08d}.png"))).convert("RGB"))
            p = LONE_RENDERS / f"{c}{i // 5000 + 1}" / "images" / f"{c}{i // 5000 + 1}_{i % 5000:06d}.png"
            same += int(np.array_equal(a, np.uint8(np.rint(to_64(p) * 255))))
        out[colour] = f"{same} of {n} identical"
    return out


def pics_any(name):
    return qi7_pictures(name) if name.startswith("lone_") else pictures(name)


def weights_any(name):
    return real_weights() if name == "real" else np.ones(len(pics_any(name)))


def hsv_of(name, colour):
    from matplotlib.colors import rgb_to_hsv
    imgs = pics_any(name)
    red, blue = (m.numpy() for m in ps.colour_masks(imgs, empty()))
    mask = red if colour == "red" else blue
    idx = np.nonzero(mask)
    hsv = rgb_to_hsv(imgs.numpy()[idx])
    if colour == "red":
        hsv[:, 0] = (hsv[:, 0] + 0.5) % 1.0
    return hsv, weights_any(name)[idx[0]]


def features_any(name):
    key = ("feat", name)
    if key not in _cache and name.startswith("lone_"):
        x = qi7_pictures(name)
        m = dino()
        mean = torch.tensor([0.485, 0.456, 0.406], device=ps.DEV).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=ps.DEV).view(1, 3, 1, 1)
        xx = x.permute(0, 3, 1, 2)
        fs = []
        with torch.no_grad():
            for i in range(0, len(xx), 128):
                b = F.interpolate(xx[i:i + 128].to(ps.DEV), size=224, mode="bicubic", align_corners=False).clamp(0, 1)
                fs.append(m((b - mean) / std).float().cpu())
        _cache[key] = torch.cat(fs).double()
    return _cache[key] if name.startswith("lone_") else features(name)


def kid_pair(a, b, boot=2000):
    """KID x1000 of set a against set b (b may be 'real', weighted) with QI5's bootstrap."""
    fx, fy = features_any(a).to(ps.DEV), features_any(b).to(ps.DEV)
    d = fx.shape[1]
    kern = lambda u, v: (u @ v.T / d + 1) ** 3
    Kxx, Kyy, Kxy = kern(fx, fx), kern(fy, fy), kern(fx, fy)
    nx, ny = len(fx), len(fy)
    w = torch.tensor(weights_any(b), dtype=torch.float64, device=ps.DEV)
    ax, ay = torch.arange(nx, device=ps.DEV), torch.arange(ny, device=ps.DEV)
    kid = kid_from(Kxx, Kyy, Kxy, ax, ay, w)
    g = torch.Generator(device=ps.DEV).manual_seed(SEED)
    p = w / w.sum()
    bs = []
    for _ in range(boot):
        ix = torch.randint(0, nx, (nx,), generator=g, device=ps.DEV)
        iy = torch.multinomial(p, ny, replacement=True, generator=g)
        bs.append(kid_from(Kxx, Kyy, Kxy, ix, iy))
    return {"kid_x1000": round(kid * 1000, 4), "ci95_x1000": [round(float(np.percentile(bs, q)) * 1000, 4) for q in (2.5, 97.5)]}


def classify(a, b):
    """QI6's classifier: set a is class 0, set b class 1; per count the smaller side's number from each, 5 folds."""
    rng = np.random.default_rng(SEED)
    ka, kb = qi7_counts(a), qi7_counts(b)
    ia, ib = [], []
    for k in (1, 2, 3):
        n = min((ka == k).sum(), (kb == k).sum())
        ia += sorted(rng.choice(np.nonzero(ka == k)[0], n, replace=False).tolist())
        ib += sorted(rng.choice(np.nonzero(kb == k)[0], n, replace=False).tolist())
    ia, ib = np.array(ia), np.array(ib)
    fa, fb = np.zeros(len(ia), int), np.zeros(len(ib), int)
    for k in (1, 2, 3):
        for idx, fold, kk in ((ia, fa, ka), (ib, fb, kb)):
            sel = np.nonzero(kk[idx] == k)[0]
            fold[rng.permutation(sel)] = np.arange(len(sel)) % 5
    x = torch.cat([pics_any(a).permute(0, 3, 1, 2)[ia], pics_any(b).permute(0, 3, 1, 2)[ib]])
    y = torch.cat([torch.zeros(len(ia)), torch.ones(len(ib))])
    fold = np.concatenate([fa, fb])
    prob = np.zeros(len(x))
    for f in range(5):
        tr, te = np.nonzero(fold != f)[0], np.nonzero(fold == f)[0]
        net = train_cnn(x[tr].clone(), y[tr], SEED + f)
        with torch.no_grad():
            prob[te] = torch.sigmoid(torch.cat([net(x[te][i:i + 256].to(ps.DEV)) for i in range(0, len(te), 256)])).cpu().numpy()
    pred, yy = prob > 0.5, y.numpy().astype(bool)
    per_fold = [round(float(0.5 * (pred[(fold == f) & yy].mean() + (~pred[(fold == f) & ~yy]).mean())), 4) for f in range(5)]
    return {"per_class": int(len(ia)), "balanced_accuracy": round(float(0.5 * (pred[yy].mean() + (~pred[~yy]).mean())), 4),
            "per_fold": per_fold}


def scene_stats(scenes):
    objs = [o for s in scenes for o in s["objects"]]
    n = len(objs)
    share = lambda key, val: round(sum(o[key] == val for o in objs) / n, 4)
    return {"scenes": len(scenes), "objects": n, "metal_share": share("material", "metal"),
            "rubber_share": share("material", "rubber"), "large_share": share("size", "large"),
            "shapes": {sh: share("shape", sh) for sh in ("cube", "sphere", "cylinder")},
            "colours": {c: share("color", c) for c in sorted({o["color"] for o in objs})},
            "scenes_with_metal": round(sum(any(o["material"] == "metal" for o in s["objects"]) for s in scenes) / len(scenes), 4),
            "metal_share_by_colour": {c: round(sum(o["material"] == "metal" for o in objs if o["color"] == c) /
                                             max(1, sum(o["color"] == c for o in objs)), 4) for c in ("red", "blue")}}


def joint_scene(number):
    for lo, hi, folder, off in JOINT_SOURCES:
        if lo <= number <= hi:
            return json.loads((ROOT / folder / "renders/joint/scenes" / f"joint_{number - off:06d}.json").read_text())
    raise KeyError(number)


def lone_scene(colour, i):
    c = colour[0]
    return json.loads((LONE_RENDERS / f"{c}{i // 5000 + 1}" / "scenes" / f"{c}{i // 5000 + 1}_{i % 5000:06d}.json").read_text())


def audit_sheet(imgs, labels, path):
    tiles = [Image.fromarray((im.numpy() * 255).round().astype(np.uint8)).resize((256, 256), Image.NEAREST) for im in imgs]
    tile_sheet(tiles, labels, 4).save(path)


def qi7():
    out = {"rule": "see the module docstring, QI7", "zip_mapping_check": check_zip_mapping(), "colour": {}, "kid": {},
           "classifier": {}, "audit": {}}
    # (a) colour
    pairs = []
    for c in ("red", "blue"):
        pairs += [(f"lone_expert_{c}", f"lone_train_{c}", c), (f"lone_expert_{c}", "real", c),
                  (f"lone_train_{c}", "real", c), ("ours_s0", f"lone_train_{c}", c)]
    medians = {}
    for a, b, c in pairs:
        ha, wa = hsv_of(a, c)
        hb, wb = hsv_of(b, c)
        out["colour"][f"{a} vs {b} ({c} pixels)"] = {ch: round(float(stats.wasserstein_distance(ha[:, i], hb[:, i], wa, wb)), 5)
                                                      for i, ch in enumerate(("hue", "saturation", "value"))}
        for nm, h in ((a, ha), (b, hb)):
            medians[f"{nm} {c}"] = [round(float(x), 4) for x in np.median(h, 0)]
    out["colour_median_hsv"] = medians
    # KID
    for c in ("red", "blue"):
        for a, b in ((f"lone_expert_{c}", f"lone_train_{c}"), (f"lone_expert_{c}", "real"), (f"lone_train_{c}", "real")):
            out["kid"][f"{a} vs {b}"] = kid_pair(a, b)
            print("kid", a, b, out["kid"][f"{a} vs {b}"], flush=True)
    # classifier
    for c in ("red", "blue"):
        for a, b in (("real", f"lone_expert_{c}"), (f"lone_train_{c}", f"lone_expert_{c}"), ("real", f"lone_train_{c}")):
            out["classifier"][f"{a} (0) vs {b} (1)"] = classify(a, b)
            print("clf", a, b, out["classifier"][f"{a} (0) vs {b} (1)"], flush=True)
    # (b) audit
    props = json.loads((GEN_DIR / "data/properties.json").read_text())
    out["audit"]["generator_properties"] = {"colours_rgb_0_255": {c: props["colors"][c] for c in ("red", "blue")},
                                            "materials": props["materials"], "sizes": props["sizes"], "shapes": props["shapes"]}
    settings = {}
    for f in sorted(ROOT.glob("paper1-*render-joint*/settings-joint.txt")):
        rows = [l.split(" | ") for l in f.read_text().splitlines()[1:]]
        settings[f.parent.name] = {"rows": len(rows), "differ_from_expert_job": [r[0] for r in rows if r[-1].strip() != "yes"]}
    out["audit"]["settings_records"] = settings
    out["audit"]["settings_values"] = {l.split(" | ")[0]: l.split(" | ")[1] for l in
                                       (ROOT / "paper1-first-render-joint/settings-joint.txt").read_text().splitlines()[1:]
                                       if l.split(" | ")[0] in ("camera_jitter", "key_light_jitter", "fill_light_jitter",
                                                                "back_light_jitter", "render_num_samples", "render_min_bounces",
                                                                "render_max_bounces", "width", "height", "use_gpu", "blender",
                                                                "base_scene_blendfile", "min_pixels_per_object")}
    sets = {}
    for c in ("red", "blue"):
        sets[f"lone_train_{c} (all 15,000 training renders)"] = scene_stats([lone_scene(c, i) for i in range(15000)])
        sets[f"lone_train_{c} (the 626 drawn)"] = scene_stats([lone_scene(c, i) for i in lone_train_draw(c)[0]])
    pack = sorted(p for p in (REAL_PACK).glob("count-*/*.png"))
    pack_scenes = [joint_scene(int(p.stem)) for p in pack]
    sets["joint pack s1 (all 7,274)"] = scene_stats(pack_scenes)
    sets["joint pack s1 held out (the 728 real renders)"] = scene_stats([joint_scene(int(n.split("/")[1][:-4])) for n in real_names()])
    out["audit"]["sets"] = sets
    # sheets: 16 of each, metal count from the scene file under each
    rng = np.random.default_rng(SEED + 70)
    for c in ("red", "blue"):
        pick = sorted(rng.choice(626, 16, replace=False).tolist())
        idx = lone_train_draw(c)[0]
        lab = [f"{c[0]}{idx[i] // 5000 + 1}_{idx[i] % 5000} metal {sum(o['material'] == 'metal' for o in lone_scene(c, idx[i])['objects'])}"
               for i in pick]
        audit_sheet(qi7_pictures(f"lone_train_{c}")[pick], lab, OUT / f"qi7-sheet-lone-train-{c}.png")
        audit_sheet(qi7_pictures(f"lone_expert_{c}")[pick], [f"c{cases()[i][0]} {cases()[i][1]}" for i in pick],
                    OUT / f"qi7-sheet-lone-expert-{c}.png")
    pick = sorted(rng.choice(728, 16, replace=False).tolist())
    names = real_names()
    lab = [f"{names[i]} metal {sum(o['material'] == 'metal' for o in joint_scene(int(names[i].split('/')[1][:-4]))['objects'])}"
           for i in pick]
    audit_sheet(pictures("real")[pick], lab, OUT / "qi7-sheet-joint-real.png")
    # side by side: 8 cases; per case the lone training render of the same count (red, blue), the lone experts' pictures at the
    # case's seed, a real joint render of the same count, ours seed 0 single try at the case's seed
    rk = counts_of("real")
    cols = []
    labels = []
    cpick = sorted(rng.choice(626, 8, replace=False).tolist())
    for i in cpick:
        k, s = cases()[i]
        row = []
        for c in ("red", "blue"):
            ti = int(np.nonzero(lone_train_draw(c)[1] == k)[0][i % 50])
            row += [qi7_pictures(f"lone_train_{c}")[ti], qi7_pictures(f"lone_expert_{c}")[i]]
        ri = int(np.nonzero(rk == k)[0][i % int((rk == k).sum())])
        row += [pictures("real")[ri], pictures("ours_s0")[i]]
        cols.append(row)
        labels.append(f"count {k}, seed {s}")
    head = ["red training render", "red expert picture", "blue training render", "blue expert picture", "joint render", "ours"]
    W = 6 * (256 + 6)
    sheet = Image.new("RGB", (W, 18 + len(cols) * (256 + 20)), "white")
    d = ImageDraw.Draw(sheet)
    for j, h in enumerate(head):
        d.text((j * 262 + 4, 3), h, fill="black")
    for r, row in enumerate(cols):
        y = 18 + r * 276
        for j, im in enumerate(row):
            sheet.paste(Image.fromarray((im.numpy() * 255).round().astype(np.uint8)).resize((256, 256), Image.NEAREST), (j * 262, y))
        d.text((4, y + 258), labels[r] + " (training and joint renders: same count, not the same scene)", fill="black")
    sheet.save(OUT / "qi7-side-by-side.png")
    out["sheets"] = [str(OUT / f) for f in ("qi7-sheet-lone-train-red.png", "qi7-sheet-lone-expert-red.png",
                                            "qi7-sheet-lone-train-blue.png", "qi7-sheet-lone-expert-blue.png",
                                            "qi7-sheet-joint-real.png", "qi7-side-by-side.png")]
    return fc.write_json(OUT / "qi7.json", out), out


# ---------------------------------------------------------------------------------------------------------------------------------------
# QI8: which sampler stage


def isolated_objects(name):
    """Kept objects per QI8's rule: list of (picture index, colour, boolean region)."""
    imgs, emp = pictures(name), empty()
    red, blue = (m.numpy() for m in ps.colour_masks(imgs, emp))
    fg = ps.foreground(imgs, emp).numpy()
    r, g, b = (imgs[..., i].numpy() for i in range(3))
    purple = fg & (np.abs(r - b) <= ps.COLOUR_MARGIN) & (r - g > 0.1) & (b - g > 0.1)
    pk = peaks_of(name)
    out = []
    for i in range(len(imgs)):
        for ci, (colour, mask, other) in enumerate((("red", red[i], blue[i]), ("blue", blue[i], red[i]))):
            near = ndimage.binary_dilation(other | purple[i], EIGHT, iterations=2)
            for reg in pbs.peak_regions(mask, pk[i][ci]):
                if reg.sum() >= 6 and not (reg & near).any():
                    out.append((i, colour, reg))
    return out


def value_spread(v):
    return float(np.percentile(v, 95) - np.median(v))


def check_metal_proxy():
    """AUC of the within-object value spread, metal against rubber, on the one-object training renders (r1, b1)."""
    import io
    import zipfile
    from matplotlib.colors import rgb_to_hsv
    emp = empty()
    res = {}
    for colour, off in (("red", 0), ("blue", 0)):
        z = zipfile.ZipFile(LONE_ZIP[colour])
        imgs = torch.from_numpy(np.stack([np.asarray(Image.open(io.BytesIO(z.read(f"{i // 1000:05d}/img{i:08d}.png"))).convert("RGB"))
                                          for i in range(off, off + 5000)])).float() / 255.0
        red, blue = (m.numpy() for m in ps.colour_masks(imgs, emp))
        mask = red if colour == "red" else blue
        sp, metal = [], []
        for i in range(5000):
            if mask[i].sum() < 6:
                continue
            v = rgb_to_hsv(imgs[i].numpy()[mask[i]])[:, 2]
            sp.append(value_spread(v))
            metal.append(lone_scene(colour, i)["objects"][0]["material"] == "metal")
        sp, metal = np.array(sp), np.array(metal)
        auc = stats.mannwhitneyu(sp[metal], sp[~metal], alternative="two-sided").statistic / (metal.sum() * (~metal).sum())
        res[colour] = {"objects": int(len(sp)), "metal": int(metal.sum()), "auc_spread_metal_vs_rubber": round(float(auc), 4),
                       "median_spread_metal": round(float(np.median(sp[metal])), 4),
                       "median_spread_rubber": round(float(np.median(sp[~metal])), 4)}
    return res


def qi8():
    from matplotlib.colors import rgb_to_hsv
    emp = empty()
    out = {"rule": "see the module docstring, QI8", "metal_proxy_check": check_metal_proxy(), "sets": {}}
    data = {}
    for name in QI8_ORDER:
        imgs = pictures(name).numpy()
        w = weights_of(name)
        per = {}
        for colour in ("red", "blue"):
            objs = [(i, reg) for i, c, reg in isolated_objects(name) if c == colour]
            hsv, pw, spreads, ow = [], [], [], []
            for i, reg in objs:
                h = rgb_to_hsv(imgs[i][reg])
                if colour == "red":
                    h[:, 0] = (h[:, 0] + 0.5) % 1.0
                hsv.append(h)
                pw.append(np.full(len(h), w[i]))
                spreads.append(value_spread(h[:, 2]))
                ow.append(w[i])
            per[colour] = (np.concatenate(hsv) if hsv else np.zeros((0, 3)), np.concatenate(pw) if pw else np.zeros(0),
                           np.array(spreads), np.array(ow), len(objs))
        data[name] = per
    for name in QI8_ORDER:
        v = {}
        for colour in ("red", "blue"):
            hsv, pw, sp, ow, n = data[name][colour]
            rh, rw, rsp, row, _ = data["real"][colour]
            wmed = lambda x, ww: float(x[np.argsort(x)][np.searchsorted(np.cumsum(ww[np.argsort(x)]), ww.sum() / 2)]) if len(x) else None
            real_sp_med = wmed(rsp, row)
            real_v95 = float(np.percentile(np.repeat(rh[:, 2], 1), 95))
            d = {"kept_objects": n, "median_saturation": round(wmed(hsv[:, 1], pw), 4) if n else None,
                 "median_value": round(wmed(hsv[:, 2], pw), 4) if n else None,
                 "median_value_spread": round(wmed(sp, ow), 4) if n else None,
                 "share_objects_spread_above_real_median": round(float(np.average(sp > real_sp_med, weights=ow)), 4) if n else None,
                 "share_pixels_above_real_v95": round(float(np.average(hsv[:, 2] > real_v95, weights=pw)), 4) if n else None}
            if name != "real" and n:
                d.update({f"w1_{ch}": round(float(stats.wasserstein_distance(hsv[:, j], rh[:, j], pw, rw)), 5)
                          for j, ch in enumerate(("hue", "saturation", "value"))})
            v[colour] = d
        # ghosts split
        edge = floating = 0
        for im in pictures(name):
            pats = faint_patches(im, emp)
            if not pats:
                continue
            red_s, blue_s = (m[0].numpy() for m in ps.colour_masks(im[None], emp))
            near = ndimage.binary_dilation(red_s | blue_s, EIGHT, iterations=2)
            kinds = [bool((comp & near).any()) for _, comp in pats]
            edge += any(kinds)
            floating += not all(kinds)
        n_pic = len(pictures(name))
        v["ghost_edge_strip_rate"] = round(edge / n_pic, 4)
        v["ghost_floating_rate"] = round(floating / n_pic, 4)
        out["sets"][name] = v
        print(name, json.dumps(v), flush=True)
    # sheet: four cases, the eight sets side by side
    rng = np.random.default_rng(SEED + 80)
    rk = counts_of("real")
    rows = sorted(rng.choice(626, 4, replace=False).tolist())
    W = len(QI8_ORDER) * 262
    sheet = Image.new("RGB", (W, 18 + len(rows) * 276), "white")
    dr = ImageDraw.Draw(sheet)
    for j, n in enumerate(QI8_ORDER):
        dr.text((j * 262 + 4, 3), n, fill="black")
    for r, i in enumerate(rows):
        k, s = cases()[i]
        y = 18 + r * 276
        for j, n in enumerate(QI8_ORDER):
            im = pictures(n)[int(np.nonzero(rk == k)[0][i % int((rk == k).sum())])] if n == "real" else pictures(n)[i]
            sheet.paste(Image.fromarray((im.numpy() * 255).round().astype(np.uint8)).resize((256, 256), Image.NEAREST), (j * 262, y))
        dr.text((4, y + 258), f"count {k}, seed {s} (real: a render of the same count, not the same scene)", fill="black")
    sheet.save(OUT / "qi8-stages-side-by-side.png")
    out["sheet"] = str(OUT / "qi8-stages-side-by-side.png")
    out["sheet_cases"] = [list(cases()[i]) for i in rows]
    return fc.write_json(OUT / "qi8.json", out), out


# ---------------------------------------------------------------------------------------------------------------------------------------
# QI8b and P1-ck: the same reads on the 384 tuning cases


def colour_iso(name):
    """QI8's colour read: per colour, the kept (isolated) objects' HSV pixels (red hue shifted), pixel weights, and object count."""
    from matplotlib.colors import rgb_to_hsv
    imgs, w = pictures(name).numpy(), weights_of(name)
    out = {}
    objs = isolated_objects(name)
    for colour in ("red", "blue"):
        hsv, pw = [], []
        for i, c, reg in objs:
            if c != colour:
                continue
            h = rgb_to_hsv(imgs[i][reg])
            if colour == "red":
                h[:, 0] = (h[:, 0] + 0.5) % 1.0
            hsv.append(h)
            pw.append(np.full(len(h), w[i]))
        out[colour] = (np.concatenate(hsv) if hsv else np.zeros((0, 3)), np.concatenate(pw) if pw else np.zeros(0), len(hsv))
    return out


def ghost_split(name):
    emp = empty()
    anyp = edge = floating = 0
    for im in pictures(name):
        pats = faint_patches(im, emp)
        if not pats:
            continue
        anyp += 1
        red_s, blue_s = (m[0].numpy() for m in ps.colour_masks(im[None], emp))
        near = ndimage.binary_dilation(red_s | blue_s, EIGHT, iterations=2)
        kinds = [bool((comp & near).any()) for _, comp in pats]
        edge += any(kinds)
        floating += not all(kinds)
    n = len(pictures(name))
    return {"faint_patch_rate": round(anyp / n, 4), "edge_strip_rate": round(edge / n, 4), "floating_rate": round(floating / n, 4)}


def counts_contact(name):
    """Learned counter's counts right, pixel contact, and failure types of the count misses (too few: red + blue under 2k; too
    many: over 2k; wrong split: total 2k, not (k, k)), as paper1_improved_sampler.py table defines them."""
    pk = peaks_of(name)
    con = ps.contact(pictures(name), empty()).numpy()
    ks = [k for k, _ in cases()]
    right = few = many = split = 0
    for (rp, bp), k in zip(pk, ks):
        r, b = len(rp), len(bp)
        if (r, b) == (k, k):
            right += 1
        elif r + b < 2 * k:
            few += 1
        elif r + b > 2 * k:
            many += 1
        else:
            split += 1
    return {"cases": len(ks), "counts_right_learned": right, "contact_pixel": int(con.sum()), "too_few": few, "too_many": many,
            "wrong_split": split}


def screen_reads(names, out_name, classifier=True):
    """Counts and contact, QI2's ghost split, QI8's isolated-object colour and QI4's all-pixel colour against real, QI5's KID and
    QI6's classifier against real, on the 384 tuning cases."""
    CASE_SET.update({"set": "tuning", "limit": 128})
    _cache.clear()
    real_iso = colour_iso("real")
    real_all = {c: hsv_pixels("real")[c] for c in ("red", "blue")}
    out = {"cases": "384 tuning touching cases (split.json tuning, first 128 per count); real = the 728 held-out joint renders "
                    "weighted to the tuning count mix (equal thirds)", "sets": {}}
    for name in names:
        v = {"counts_contact": counts_contact(name), "ghosts": ghost_split(name)}
        iso, allp = colour_iso(name), hsv_pixels(name)
        for colour in ("red", "blue"):
            h, w, n = iso[colour]
            rh, rw, _ = real_iso[colour]
            ah, aw = allp[colour]
            arh, arw = real_all[colour]
            v[colour] = {"isolated_objects": n,
                         "median_saturation_isolated": round(float(np.median(h[:, 1])), 4) if n else None,
                         "median_value_isolated": round(float(np.median(h[:, 2])), 4) if n else None,
                         "w1_isolated": {ch: round(float(stats.wasserstein_distance(h[:, j], rh[:, j], w, rw)), 5)
                                         for j, ch in enumerate(("hue", "saturation", "value"))} if n else None,
                         "w1_all_pixels": {ch: round(float(stats.wasserstein_distance(ah[:, j], arh[:, j], aw, arw)), 5)
                                           for j, ch in enumerate(("hue", "saturation", "value"))}}
        v["kid_vs_real"] = kid_pair(name, "real")
        if classifier:
            v["classifier_vs_real"] = classify("real", name)
        out["sets"][name] = v
        print(name, json.dumps(v), flush=True)
    out["real"] = {c: {"median_saturation_isolated": round(float(np.median(real_iso[c][0][:, 1])), 4),
                       "median_value_isolated": round(float(np.median(real_iso[c][0][:, 2])), 4)} for c in ("red", "blue")}
    CASE_SET.update({"set": "evaluation", "limit": None})
    _cache.clear()
    return fc.write_json(OUT / f"{out_name}.json", out), out


def qi8b():
    return screen_reads(["p1u_uniform", "p1u_early", "p1u_middle", "p1u_late", "b442_screen"], "qi8b")


def p1ck():
    names = ["b442_screen", "p1ck_0_15", "p1ck_0_21"]
    return screen_reads(names, "p1ck-quality")


def classify_guarded(a, b, repeat):
    """QI6's classifier with a collapse guard, written after p1ck-quality.json showed a B442 fold at exactly 0.5 that two reruns
    did not reproduce (GPU training is not deterministic): a fold whose held-out predictions all fall in one class is retrained
    with the next seed (SEED + 1000 * attempt + f), at most 3 attempts; repeat r shifts every training seed by 100 * r. Folds
    and case draws are classify()'s."""
    rng = np.random.default_rng(SEED)
    ka, kb = qi7_counts(a), qi7_counts(b)
    ia, ib = [], []
    for k in (1, 2, 3):
        n = min((ka == k).sum(), (kb == k).sum())
        ia += sorted(rng.choice(np.nonzero(ka == k)[0], n, replace=False).tolist())
        ib += sorted(rng.choice(np.nonzero(kb == k)[0], n, replace=False).tolist())
    ia, ib = np.array(ia), np.array(ib)
    fa, fb = np.zeros(len(ia), int), np.zeros(len(ib), int)
    for k in (1, 2, 3):
        for idx, fold, kk in ((ia, fa, ka), (ib, fb, kb)):
            sel = np.nonzero(kk[idx] == k)[0]
            fold[rng.permutation(sel)] = np.arange(len(sel)) % 5
    x = torch.cat([pics_any(a).permute(0, 3, 1, 2)[ia], pics_any(b).permute(0, 3, 1, 2)[ib]])
    y = torch.cat([torch.zeros(len(ia)), torch.ones(len(ib))])
    fold = np.concatenate([fa, fb])
    prob, attempts = np.zeros(len(x)), []
    for f in range(5):
        tr, te = np.nonzero(fold != f)[0], np.nonzero(fold == f)[0]
        for att in range(3):
            net = train_cnn(x[tr].clone(), y[tr], SEED + 100 * repeat + 1000 * att + f)
            with torch.no_grad():
                p = torch.sigmoid(torch.cat([net(x[te][i:i + 256].to(ps.DEV)) for i in range(0, len(te), 256)])).cpu().numpy()
            if 0 < (p > 0.5).mean() < 1:
                break
        attempts.append(att + 1)
        prob[te] = p
    pred, yy = prob > 0.5, y.numpy().astype(bool)
    per_fold = [round(float(0.5 * (pred[(fold == f) & yy].mean() + (~pred[(fold == f) & ~yy]).mean())), 4) for f in range(5)]
    return {"balanced_accuracy": round(float(0.5 * (pred[yy].mean() + (~pred[~yy]).mean())), 4), "per_fold": per_fold,
            "attempts_per_fold": attempts}


def p1ck_classifier():
    CASE_SET.update({"set": "tuning", "limit": 128})
    _cache.clear()
    out = {"rule": "classify_guarded: QI6's classifier, a fold predicting one class for every held-out picture retrained (at most 3 "
                   "attempts); the whole 5-fold read repeated 3 times with shifted seeds", "sets": {}}
    for name in ["b442_screen", "p1ck_0_15", "p1ck_0_21"]:
        reps = [classify_guarded("real", name, r) for r in range(3)]
        out["sets"][name] = {"repeats": reps, "mean_balanced_accuracy": round(float(np.mean([r["balanced_accuracy"] for r in reps])), 4)}
        print(name, json.dumps(out["sets"][name]), flush=True)
    CASE_SET.update({"set": "evaluation", "limit": None})
    _cache.clear()
    return fc.write_json(OUT / "p1ck-classifier-guarded.json", out), out


# ---------------------------------------------------------------------------------------------------------------------------------------
# Summary


def summary():
    q = {i: json.loads((OUT / f"qi{i}.json").read_text()) for i in range(1, 7) if (OUT / f"qi{i}.json").exists()}
    names = all_names()
    L = ["# QI1 to QI6: quality and interaction measurement pass", "",
         "Registered: artifacts/notes/progress/setup/supervisor.md, 2026-12-04 03:41 UTC. Code: "
         "2-classifier-guidance/scripts/paper1/investigation/qi_measure.py. One JSON per QI beside this file.", ""]
    f = lambda v, d=4: "" if v is None else (f"{v:.{d}f}" if isinstance(v, float) else str(v))
    if 2 in q and 3 in q and 4 in q:
        L += ["| set | QI2 faint-patch rate | QI3a size RMS residual (ratio to real) | QI3b W1 rows / cols / red-to-blue | "
              "QI4 W1 red h,s,v | QI4 W1 blue h,s,v | QI4 mostly purple | QI5 KID x1000 [95% CI] |", "|" + "---|" * 8]
        for n in names:
            a, b, c = q[2]["sets"][n], q[3]["sets"][n], q[4]["sets"][n]
            kid = q.get(5, {}).get("sets", {}).get(n)
            pos_ = "" if n == "real" else f"{b['w1_rows']:.3f} / {b['w1_cols']:.3f} / {b['w1_red_to_blue_nearest']:.3f}"
            hs = lambda col: "" if n == "real" else ", ".join(f"{c[f'w1_{col}_{ch}']:.4f}" for ch in "hsv")
            L.append(f"| {n} | {a['rate']:.4f} | {b['size_rms_residual']:.3f} ({b['size_spread_ratio_to_real']:.2f}) | {pos_} | "
                     f"{hs('red')} | {hs('blue')} | {c.get('mostly_purple', '')} | "
                     f"{'' if kid is None else str(kid['kid_x1000']) + ' ' + str(kid['ci95_x1000'])} |")
        L.append("")
    if 1 in q:
        L += ["QI1 (blind calls, 626 cases each): occlusion wrong per touching picture and colour missing per case", "",
              "| set | occlusion wrong | per touching picture | colour missing |", "|---|---|---|---|"]
        for s, v in q[1]["sets"].items():
            L.append(f"| {s} | {v['occlusion_wrong']} | {v['occlusion_wrong_per_touching_picture']} | {v['colour_missing']} |")
        L += ["", "| property | against | seed | ours wrong | joint wrong | p ours better | p joint better |",
              "|---|---|---|---|---|---|---|"]
        for prop, r in q[1]["tests"].items():
            for jn, rr in r.items():
                for s, v in rr["per_seed"].items():
                    L.append(f"| {prop} | {jn} | {s} | {v['ours_wrong']} | {v['joint_wrong']} | {v['p_ours_better']:.4g} | "
                             f"{v['p_joint_better']:.4g} |")
        L.append("")
    if 6 in q:
        L += ["QI6 (small classifier, real against generated, 568 per class, 5-fold held out)", "",
              "| set | balanced accuracy | per fold | map labels |", "|---|---|---|---|"]
        for s, v in q[6]["sets"].items():
            L.append(f"| {s} | {v['balanced_accuracy']} | {v['per_fold']} | {v.get('label_counts') or 'not yet labelled'} |")
        L.append("")
    q7 = OUT / "qi7.json"
    if q7.exists():
        r = json.loads(q7.read_text())
        L += ["QI7: where the colour and material gap comes from (numbers only, no thresholds registered)", "",
              "| colour read: Wasserstein-1 | hue | saturation | value |", "|---|---|---|---|"]
        L += [f"| {k} | {v['hue']} | {v['saturation']} | {v['value']} |" for k, v in r["colour"].items()]
        L += ["", "| KID x1000 | value | 95% CI |", "|---|---|---|"]
        L += [f"| {k} | {v['kid_x1000']} | {v['ci95_x1000']} |" for k, v in r["kid"].items()]
        L += ["", "| classifier | per class | balanced accuracy | per fold |", "|---|---|---|---|"]
        L += [f"| {k} | {v['per_class']} | {v['balanced_accuracy']} | {v['per_fold']} |" for k, v in r["classifier"].items()]
        L += ["", "| audit set | scenes | objects | metal share | scenes with metal | large share | cube / sphere / cylinder |",
              "|---|---|---|---|---|---|---|"]
        for k, v in r["audit"]["sets"].items():
            sh = v["shapes"]
            L.append(f"| {k} | {v['scenes']} | {v['objects']} | {v['metal_share']} | {v['scenes_with_metal']} | "
                     f"{v['large_share']} | {sh['cube']} / {sh['sphere']} / {sh['cylinder']} |")
        L.append("")
    q8 = OUT / "qi8.json"
    if q8.exists():
        r = json.loads(q8.read_text())
        L += ["QI8: by sampler stage, objects at least 3 pixels from the other colour and from purple (numbers only)", "",
              "| set | colour | kept objects | W1 h / s / v to real | median s / v | median value spread | share spread > real "
              "median | share pixels > real v95 | ghosts: edge strip / floating |", "|" + "---|" * 9]
        for n, v in r["sets"].items():
            for c in ("red", "blue"):
                d = v[c]
                w1 = "" if "w1_hue" not in d else f"{d['w1_hue']} / {d['w1_saturation']} / {d['w1_value']}"
                L.append(f"| {n} | {c} | {d['kept_objects']} | {w1} | {d['median_saturation']} / {d['median_value']} | "
                         f"{d['median_value_spread']} | {d['share_objects_spread_above_real_median']} | "
                         f"{d['share_pixels_above_real_v95']} | "
                         f"{v['ghost_edge_strip_rate']} / {v['ghost_floating_rate']} |")
        L += ["", "Metal proxy check on one-object training renders: " + json.dumps(r["metal_proxy_check"]), ""]
    L += ["Notes", ""]
    if 2 in q:
        L.append("- QI2, post hoc and not registered: pictures with a floating faint patch (more than 2 pixels from any solid "
                 "object; the rest are faint strips along a solid object's edge): " +
                 ", ".join(f"{n} {v['post_hoc_pictures_with_floating_patch']}" for n, v in q[2]["sets"].items()) + ".")
    L += ["- QI5: DINOv2 class-token features have a far larger norm than Inception features, so these KID values are not on "
          "the usual Inception scale; read the ordering and the intervals only.",
          "- QI6: the first run's batch-norm network (first-run-batchnorm/) scored 0.5 in evaluation mode on its own training "
          "pictures, so group norm replaced it. On the joint model the group-norm network barely fits its training pictures "
          "(training balanced accuracy 0.52 and 0.60 on folds 0 and 3 at 40 epochs; 0.59 and 0.85 at 120 epochs, held out 0.57 "
          "and 0.62), so the joint model's number is a weak classifier's reading. Its maps sit at confidence about 0.5 and are "
          "diffuse; ours' sit at 1.00 and land on red object bodies in most of the 14.", ""]
    L += ["Thresholds (registered): " + json.dumps(THRESHOLDS)]
    (OUT / "summary.md").write_text("\n".join(L) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["all", "qi1", "qi2", "qi3", "qi4", "qi5", "qi6", "qi6-labels", "qi7", "qi8", "qi8b", "p1ck", "p1ck_classifier", "summary"])
    ap.add_argument("--labels")
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    if a.what == "qi6-labels":
        return qi6_labels(a.labels)
    todo = ["qi1", "qi2", "qi3", "qi4", "qi5", "qi6"] if a.what == "all" else ([] if a.what == "summary" else [a.what])
    for t in todo:
        if t == "qi6" and (OUT / "qi6.json").exists() and json.loads((OUT / "qi6.json").read_text())["sets"]["ours_s0"].get("labels"):
            raise SystemExit("qi6.json already carries hand labels; refusing to overwrite")
        path, _ = globals()[t]()
        print("wrote", path, flush=True)
    summary()
    print("wrote", OUT / "summary.md")


if __name__ == "__main__":
    main()
