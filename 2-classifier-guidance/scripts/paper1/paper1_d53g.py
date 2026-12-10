#!/usr/bin/env python3
"""Paper 1, design D53, studies 1 to 3: separating marginal bias from interaction by forward passes only
(artifacts/notes/paper-1-investigation/review-experiment-designs.md, section "2026-12-10 03:08 UTC: D53, separating marginal bias
from interaction", commit 75ec9423, and section "2026-12-10 03:25 UTC: D53 studies 4 and 2 amended for the seen half's label
correlation", commit b64244e5; background in separating-bias-from-interaction.md; the owner's "You can commit and run" and "the other
... studies?", 10 December). The bars and the predictions are the design's, copied into the constants below before any number is
read. Study 4 (the VAE) is not here.

Words. A push is an expert's guess of the noise minus the unconditioned guess, eps(x | label) - eps(x). The missing term at one
label pair is delta(x; a, b) = eps(x | a, b) - eps(x | a) - eps(x | b) + eps(x), one vector over all pixels and channels.

Study 1, the grid analysis. At each noisy picture x and noise level sigma, delta over the label grid is split by least squares into
three parts by a two-way analysis of variance (least squares on the cells read): the constant (the grand mean over cells), the
additive part (row effect plus column effect) and the non-additive rest. The sums of squares are over cells, pixels and channels, so
constant + additive + non-additive = |delta|^2 summed over cells, the quantity CoInD's penalty shrinks. As in a textbook two-way
analysis of variance and the design's words ("additive (row plus column) and non-additive sums of squares"), the constant is set
aside: share = non-additive over (additive + non-additive), a ratio of sums over pictures, and the bars' additive sum of squares is
row plus column. The constant's own sum of squares and ratio, and the share with the constant counted as additive (the note's bias
term B_a + B_b - B_empty holds a constant), are written beside it, deciding nothing. Fixed before any real read; the CPU path test
on 3 CLEVR scenes per side showed the constant holds 75 to 98 percent of the sum of squares, which is why the choice is named here. On an incomplete grid (Coloured
MNIST's 50 seen cells, CLEVR's 8 cells without (3, 3)) the same least-squares projection is used, so the split stays exact.

  CLEVR (clevr subcommand). The networks: D31's joint model, the 0.100 EMA snapshot paper1-d31-joint/validation.json keeps (trained on
  the eight count pairs other than (3, 3), label paper1_joint_model.labels6(red, blue)), and the experts D31's correction froze
  (paper1_sample's RED_NET, BLUE_NET told the count as EDM2's one-hot, EMPTY_NET told nothing). The joint base model is used, not the
  layout fine-tune, because the experts take no layout either. eps = (x - D(x; sigma)) / sigma from each network's denoised guess.
  The grid: red count a by blue count b, 1 to 3 each, all 9 cells (the bar's grid); the 8 cells without (3, 3) beside it, deciding
  nothing. The pictures: real joint renders at 64 pixels, paper1-first-pack (k64-s1 and heldout, 512 equal-count scenes), each
  flagged touching by paper1_pack.py's rule (some red mask pixel within 1 pixel of some blue mask pixel). 100 touching and 100 where
  no red touches blue, with the scene size matched between the two: per size the pool holds touching / apart 18 / 153 (1 each),
  102 / 69 (2 each), 143 / 27 (3 each); 100 is shared out in proportion to min(touching, apart) by largest remainder, 16, 60 and 24
  per side, drawn without replacement from default_rng(PICK_SEED). Matching keeps the comparison to one difference (contact); the
  unmatched pool would also move the scene size. How many chosen pictures are byte-identical to a picture in D31's training pack
  is reported, deciding nothing.

  Coloured MNIST (cmnist subcommand). D50 stage C's two CoInD networks, C0 (lambda 0) and C1 (lambda 1),
  paper1-d50-c/train-<arm>/final.pt, through paper1_d50c.py's VP wrapper arithmetic: eps(x / sqrt(1 + sigma^2), j(sigma), labels),
  j the DDPM step whose noise level is nearest sigma, labels (digit, colour) with 10 the hidden label. One network gives all four
  terms. Pictures: 200 of D44's seen-half training pictures (paper1_d50c.training_data, the 54,000 C0 and C1 trained on), drawn
  without replacement from default_rng(PICK_SEED). Grids: the 50 seen cells (D44's seen table) and all 100 cells, reported
  separately. The bar is applied to each; the seen-50 verdict is the headline, because the penalty acts on seen cells and the joint
  guess has data there, and the all-100 verdict is printed beside it.

Common: 6 noise levels sigma 0.2, 0.5, 1, 2, 5, 10; x = x0 + sigma n with n from one CPU generator seeded NOISE_SEED, drawn once per
dataset as (levels, pictures, channels, height, width), so every network sees the same noisy pictures. Bootstrap: BOOT resamples of
the pictures (seed BOOT_SEED), percentile 95 percent intervals; C1 against C0 uses the same resamples for both (paired); CLEVR
resamples touching and apart pictures independently.

Study 2, the linear probe (as amended at 03:25, b64244e5). At every picture x and level, the push for all 10 digit labels
(eps(x | d, hidden) - eps(x | hidden, hidden)) and all 10 colour labels. The probe predicts the label used for the push, which is
set by the design and independent of x's own labels, so chance is exactly 0.10.
  digit push   features: the push's colour content, its pixel-weighted mean over the 32 by 32 picture (each pixel weighted by the
               length of its 3-channel push vector) projected on the ten palette colours' unit RGB vectors: 10 numbers.
  colour push  features: the push's grey magnitude, the length of each pixel's 3-channel push vector on the 28 by 28 centre (784
               numbers), reduced to 50 principal components fitted on the training folds.
  probe        standardised features, sklearn LogisticRegression (multinomial, lbfgs, C 1, max_iter PROBE_MAX_ITER), five folds over
               pictures (picture i in fold perm[i] mod 5, perm from default_rng(FOLD_SEED)), so no picture is in its own training
               fold. Accuracy over all 2,000 held-out predictions; its interval bootstraps pictures over the fixed predictions.
  check first  the same probe with the push labels shuffled within each picture (default_rng(PERM_SEED)) must read within
               PERM_TOL (0.02) of 0.10 at every level, push and network; if any fails, the real-label probe is not run and study 2
               is reported as "probe check failed, to be fixed before it is read" (the amendment's rule).
Study 3, subspace angles. Per level and network, the 2,000 digit pushes, centred over the 10 labels within each picture (ten labels
give nine contrasts), and their top 9 principal directions; the same for the colour pushes; the principal angles between the two
9-dimensional subspaces, mean in degrees. Intervals bootstrap pictures (each resampled picture's rows repeated by its multiplicity).

Study 1c, the contact read (design section "2026-12-10 03:49 UTC: D53 rulings after study 4 and study 1's CLEVR read", commit
627de900). The label grid cannot see contact: every (red count, blue count) cell of a picture holds the same contact, so a contact
interaction lands in the constant (the mean of delta over the 9 cells). This read asks where in the picture that constant sits.
Per picture and level, the constant's per-pixel energy is the squared length over the 3 channels of the 9-cell mean of delta, from
the same scenes and the same noise as study 1. Regions, on paper1-first-pack's 64-pixel red and blue object masks:
  touching   pixels within CONTACT_RADIUS (3, Euclidean) of a contact point, a red pixel with a blue pixel in its 3 by 3 neighbourhood
             (paper1_pack.py's touching rule)
  apart      pixels within CONTACT_RADIUS of the straight segment joining the nearest red pixel and blue pixel (Euclidean)
A picture's ratio is the mean energy in its region over its mean energy across the picture; a side's ratio is the mean of its
pictures' ratios; the ratio of ratios is touching's over apart's. Bootstrap: pictures resampled per side, BOOT, seeds as study 1's.
Bar: contact holds the interaction if the ratio of ratios is at least CONTACT_FACTOR (2) at 0.5, 1, 2 and 5 with the interval above
1. Null: the interval includes 1 at CONTACT_NULL_LEVELS (3) or more of those levels. Inconclusive: otherwise. Beside it: touching
pictures in and out of D31's training pack. A picture whose region is empty (no mask pixel of a colour) is left out and counted.
  Amended before the read (design section "2026-12-10 03:53 UTC: study 1c amended before its read", commit 351946b5), and the
  amended read is the headline; the registered one above is printed beside it, deciding nothing. Bands are object pixels only (red
  or blue mask), at the edges facing the other colour: touching, object pixels within CONTACT_RADIUS of a contact point; apart,
  object pixels within CONTACT_RADIUS of either of the two closest points (the red pixel nearest any blue pixel and the blue pixel
  nearest any red pixel). Each band's mean energy is over the mean energy of that picture's object pixels. Bar: touching's ratio at
  least AMENDED_FACTOR (1.5) times apart's at 0.5, 1, 2 and 5, the interval above 1 at each. Null unchanged. Prediction: holds
  at about 0.55.
  clevr-contact       --run paper1-d53g/clevr-contact   GPU: contact.npz (the constant's energy maps)
  clevr-contact-read  --run paper1-d53g                 CPU: clevr-contact-read.json, .md, clevr-contact.png

Not run here: the exact split against balanced reference experts (the design's optional study, about 8 GPU-hours) and D44's own
networks beside C0 and C1 (optional, deciding nothing).

Subcommands (outputs under /datasets/mmolefe/poe_repair_min/paper1/<run>/; nothing is overwritten):
  clevr       --run paper1-d53g/clevr                 GPU: clevr.npz, scenes.json
  clevr-read  --run paper1-d53g                       CPU: clevr-read.json, clevr-read.md, clevr-shares.png
  cmnist      --arm C0 | C1 --run paper1-d53g/cmnist-<arm> [--checkpoint path]   GPU: cmnist.npz (sums of squares, pushes)
  read        --run paper1-d53g                       GPU or CPU: d53g-read.json, d53g-read.md, d53g-shares.png, d53g-probe-angles.png
  launch_d53g.sh holds the real lines. --pictures, --levels and --boot are for the CPU path test only and are recorded.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paper1_sample as ps  # noqa: E402

ROOT = ps.PAPER1_ROOT
DESIGN = ("review-experiment-designs.md, D53 studies 1 to 3 (section 2026-12-10 03:08 UTC, commit 75ec9423; study 2 amended at "
          "03:25 UTC, commit b64244e5); the owner's 'You can commit and run' and 'the other ... studies?', 10 December")
SEALED = (90000, 91999)

# ---------------------------------------------------------------------------------------------------------------------------------------
# The design's numbers, copied before any number is read.
SIGMAS = (0.2, 0.5, 1.0, 2.0, 5.0, 10.0)        # "noised at 6 levels sigma = 0.2, 0.5, 1, 2, 5, 10, the same noise for every network"
N_PICTURES = 200                                # "200 real D44 training images of seen pairs"
N_CLEVR_SIDE = 100                              # "x drawn from touching scenes and from scenes where no red touches blue, 100 each"
INTERVAL = 95.0                                 # "Bootstrap over the 200 pictures, 95 percent"
# Study 1, Coloured MNIST: "C1 removes bias more than interaction if C1's additive sum of squares is at most 0.5 of C0's and its
# non-additive ratio (C1 over C0) exceeds the additive ratio by at least 0.2, at 4 or more of the 6 levels. Null: the two ratios
# within 0.1 at 4 or more levels. Inconclusive: otherwise."
ADD_RATIO_MAX = 0.5
RATIO_GAP_MIN = 0.2
NULL_WITHIN = 0.1
LEVELS_NEEDED = 4
# Study 1, CLEVR: "interaction sits at contact if the non-additive share for touching x exceeds that for apart x by at least 0.10 at
# the levels from 0.5 to 5, interval above 0." Read as: at every one of 0.5, 1, 2 and 5. No null is registered for CLEVR.
CLEVR_LEVELS = (0.5, 1.0, 2.0, 5.0)
CLEVR_GAP = 0.10
# Study 2: "debiased if C1's accuracy is at least 0.15 lower than C0's at 4 or more levels"; chance 0.10; the 03:25 permutation check.
PROBE_DROP = 0.15
CHANCE = 0.10
PERM_TOL = 0.02
# Study 3: "widens if C1's mean angle exceeds C0's by at least 10 degrees at 4 or more levels."
ANGLE_WIDEN = 10.0
N_DIRECTIONS = 9
PREDICTIONS = {
    "study1_cmnist": "C1 removes bias more than interaction, at about 0.55 (additive ratio about 0.3, non-additive about 0.7).",
    "study1_clevr": "Interaction sits at contact, at about 0.7.",
    "study2": "C0 0.4 to 0.8 at middle levels; C1 at least 0.15 lower, at about 0.6.",
    "study3": "Widens, at about 0.5.",
}
LIMIT = ("The additive part of a true interaction counts as bias, so the non-additive share is a lower bound on interaction.")
NOT_RUN = ("Not run: the exact split against balanced reference experts on Coloured MNIST (optional in the design, about 8 "
           "GPU-hours), and D44's networks beside C0 and C1 (optional, deciding nothing).")
# Study 1c (627de900): "contact holds the interaction if touching's ratio is at least twice apart's at noise levels 0.5, 1, 2 and 5,
# with the bootstrap interval over pictures of the ratio of ratios above 1. Null: the interval includes 1 at 3 or more of those
# levels." Region: "within 3 pixels of the contact points (red within 1 pixel of blue)"; apart: "within 3 pixels of the segment
# joining the nearest red and blue pixels". Prediction: "holds at about 0.7".
CONTACT_RADIUS = 3.0
CONTACT_FACTOR = 2.0
CONTACT_NULL_LEVELS = 3
CONTACT_PREDICTION = ("Holds at about 0.7, as D35 found the correction's energy 8 to 14 times its even share near contact.")
# The 03:53 amendment (351946b5), the headline: "Bands are object pixels only, at the edges that face the other colour ... Each ratio
# is normalised by the mean energy over that picture's object pixels ... contact holds the interaction if touching's ratio is at
# least 1.5 times apart's at noise levels 0.5, 1, 2 and 5, with the bootstrap interval ... above 1 at each. Null: the interval
# includes 1 at 3 or more of those levels." Prediction: "holds at about 0.55".
AMENDED_FACTOR = 1.5
AMENDED_PREDICTION = "Holds at about 0.55."
# Choices the design leaves open, fixed here before anything is read.
PICK_SEED, NOISE_SEED, BOOT_SEED, FOLD_SEED, PERM_SEED = 5301, 5302, 5303, 5304, 5305
BOOT = 1000
N_FOLDS = 5
N_PCA = 50
PROBE_MAX_ITER = 2000
CLEVR_PACK = ROOT / "paper1-first-pack"
CLEVR_PARTS = ("k64-s1", "heldout")
D31_JOINT = ROOT / "paper1-d31-joint"
D31_PACK = ROOT / "paper1-d31-pack"
C_RUN = ROOT / "paper1-d50-c"
NULL = 10

for s in (PICK_SEED, NOISE_SEED, BOOT_SEED, FOLD_SEED, PERM_SEED):
    assert not SEALED[0] <= s <= SEALED[1]


# ---------------------------------------------------------------------------------------------------------------------------------------
# helpers


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=1) + "\n")


def new_file(path):
    path = Path(path)
    if path.exists():
        raise SystemExit(f"{path} exists; nothing is overwritten")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def parse_levels(text):
    return tuple(float(v) for v in text.split(",")) if text else SIGMAS


def git_head():
    import subprocess
    return subprocess.run(["git", "-C", str(HERE), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


def projector(cells, n_rows, n_cols):
    """Least-squares projection (len(cells) square) onto a constant plus row plus column effects on the given cells."""
    x = np.zeros((len(cells), 1 + n_rows + n_cols))
    x[:, 0] = 1
    for i, (r, c) in enumerate(cells):
        x[i, 1 + r] = 1
        x[i, 1 + n_rows + c] = 1
    return x @ np.linalg.pinv(x)


def split_squares(delta, h):
    """delta (pictures, cells, dims) float64, h the cells' projector: per-picture sums of squares (additive with the constant,
    the constant alone, row plus column, non-additive)."""
    h = torch.as_tensor(h, dtype=delta.dtype, device=delta.device)
    fit = torch.einsum("ij,pjd->pid", h, delta)
    res = delta - fit
    mean = delta.mean(1, keepdim=True)
    ss_add = (fit ** 2).sum((1, 2))
    ss_const = delta.shape[1] * (mean ** 2).sum((1, 2))
    ss_non = (res ** 2).sum((1, 2))
    return {"additive": ss_add, "constant": ss_const, "rowcol": ss_add - ss_const, "nonadditive": ss_non}


def shares(ss, idx=None):
    """Ratio-of-sums shares from per-picture sums of squares; idx (B, P) resamples give (B,) arrays."""
    def tot(k):
        v = np.asarray(ss[k], np.float64)
        return v.sum(-1) if idx is None else v[idx].sum(-1)
    add, non, rc = tot("additive"), tot("nonadditive"), tot("rowcol")
    return {"nonadditive_share": non / (rc + non), "additive_share": rc / (rc + non),
            "nonadditive_share_with_constant": non / (add + non), "additive_ss": rc, "nonadditive_ss": non,
            "constant_ss": add - rc, "constant_fraction_of_total": (add - rc) / (add + non)}


def interval(v):
    lo, hi = np.percentile(v, [(100 - INTERVAL) / 2, 100 - (100 - INTERVAL) / 2])
    return [round(float(lo), 4), round(float(hi), 4)]


def resamples(n, boot, seed):
    return np.random.default_rng(seed).integers(0, n, size=(boot, n))


def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ---------------------------------------------------------------------------------------------------------------------------------------
# CLEVR


def clevr_pool():
    pool = {}
    for part in CLEVR_PARTS:
        files = json.loads((CLEVR_PACK / part / "touching.json").read_text())["files"]
        for rel, touching in sorted(files.items()):
            size = int(rel.split("/")[0].split("-")[1])
            pool.setdefault((size, bool(touching)), []).append(f"{part}/{rel}")
    return pool


def clevr_choice():
    pool = clevr_pool()
    sizes = sorted({s for s, _ in pool})
    m = {s: min(len(pool.get((s, True), [])), len(pool.get((s, False), []))) for s in sizes}
    exact = {s: N_CLEVR_SIDE * m[s] / sum(m.values()) for s in sizes}
    alloc = {s: int(np.floor(exact[s])) for s in sizes}
    for s in sorted(sizes, key=lambda s: -(exact[s] - alloc[s]))[:N_CLEVR_SIDE - sum(alloc.values())]:
        alloc[s] += 1
    rng = np.random.default_rng(PICK_SEED)
    chosen = {"touching": [], "apart": []}
    for s in sizes:
        for flag, side in ((True, "touching"), (False, "apart")):
            names = pool[(s, flag)]
            chosen[side] += [names[i] for i in sorted(rng.choice(len(names), alloc[s], replace=False))]
    counts = {f"{s}-each": {"touching_pool": len(pool[(s, True)]), "apart_pool": len(pool[(s, False)]), "chosen_per_side": alloc[s]}
              for s in sizes}
    return chosen, counts


def load_png(path):
    from PIL import Image
    return np.asarray(Image.open(path).convert("RGB"))


def d31_pack_hashes():
    if not D31_PACK.exists():
        return set()
    return {sha_file(p) for p in D31_PACK.rglob("*.png")}


@torch.no_grad()
def cmd_clevr(args):
    folder = ROOT / args.run
    out = new_file(folder / "clevr.npz")
    levels = parse_levels(args.levels)
    chosen, counts = clevr_choice()
    if args.pictures:
        chosen = {k: v[:args.pictures] for k, v in chosen.items()}
    ps.use_edm2(ps.EDM2_DIR)
    joint_path = Path(json.loads((D31_JOINT / "validation.json").read_text())["kept"])
    paths = {"red": ps.RED_NET, "blue": ps.BLUE_NET, "empty": ps.EMPTY_NET, "joint": joint_path}
    nets = {k: ps.load_net(p)[0] for k, p in paths.items()}
    from paper1_joint_model import labels6
    cells9 = [(a, b) for a in range(3) for b in range(3)]
    cells8 = [c for c in cells9 if c != (2, 2)]
    h9, h8 = projector(cells9, 3, 3), projector(cells8, 3, 3)
    keep8 = [cells9.index(c) for c in cells8]
    pack_hashes = d31_pack_hashes()
    record = {"design": DESIGN, "commit": git_head(), "networks": {k: str(v) for k, v in paths.items()}, "levels": list(levels),
              "scene_sizes": counts, "device": ps.device_name(), "noise_seed": NOISE_SEED, "pick_seed": PICK_SEED}
    arrays = {}
    t0 = time.time()
    for side, names in chosen.items():
        x0 = torch.from_numpy(np.stack([load_png(CLEVR_PACK / n) for n in names])).permute(0, 3, 1, 2).float() / 127.5 - 1
        in_pack = np.array([sha_file(CLEVR_PACK / n) in pack_hashes for n in names])
        record[f"{side}_in_d31_pack"] = int(in_pack.sum())
        arrays[f"{side}_in_pack"] = in_pack
        gen = torch.Generator().manual_seed(NOISE_SEED + (0 if side == "touching" else 1))
        noise = torch.randn((len(levels),) + tuple(x0.shape), generator=gen)
        out_ss = {f"{g}_{k}": np.zeros((len(levels), len(names))) for g in ("g9", "g8")
                  for k in ("additive", "constant", "rowcol", "nonadditive")}
        for li, sigma in enumerate(levels):
            for i in range(0, len(names), args.chunk):
                x = (x0[i:i + args.chunk] + sigma * noise[li, i:i + args.chunk]).to(ps.DEV)
                n = len(x)

                def eps(net, xs, labels):
                    s = torch.full((len(xs),), sigma, device=ps.DEV)
                    return ((xs - net(xs, s, labels).float()) / sigma).double()
                e_empty = eps(nets["empty"], x, None)
                e_red = [eps(nets["red"], x, ps.one_hot(k, n)) for k in (1, 2, 3)]
                e_blue = [eps(nets["blue"], x, ps.one_hot(k, n)) for k in (1, 2, 3)]
                xs = x.repeat(9, 1, 1, 1)
                ra = torch.tensor([a + 1 for a, _ in cells9], device=ps.DEV).repeat_interleave(n)
                rb = torch.tensor([b + 1 for _, b in cells9], device=ps.DEV).repeat_interleave(n)
                e_joint = eps(nets["joint"], xs, labels6(ra, rb)).view(9, n, -1)
                delta = torch.stack([e_joint[ci] - e_red[a].flatten(1) - e_blue[b].flatten(1) + e_empty.flatten(1)
                                     for ci, (a, b) in enumerate(cells9)], 1)                     # (n, 9, dims)
                for g, h, d in (("g9", h9, delta), ("g8", h8, delta[:, keep8])):
                    for k, v in split_squares(d, h).items():
                        out_ss[f"{g}_{k}"][li, i:i + n] = v.cpu().numpy()
            print(json.dumps({"side": side, "sigma": sigma, "seconds": round(time.time() - t0, 1)}), flush=True)
        for k, v in out_ss.items():
            arrays[f"{side}_{k}"] = v
    np.savez(out, levels=np.array(levels), **arrays)
    write_json(folder / "scenes.json", {**record, "scenes": chosen, "seconds": round(time.time() - t0, 1)})


def cmd_clevr_read(args):
    folder = ROOT / args.run
    out = new_file(folder / "clevr-read.json")
    z = np.load(folder / "clevr" / "clevr.npz")
    scenes = json.loads((folder / "clevr" / "scenes.json").read_text())
    read = clevr_read(z, args.boot)
    read.update({"design": DESIGN, "commit_read": git_head(), "commit_forward": scenes["commit"], "networks": scenes["networks"],
                 "scene_sizes": scenes["scene_sizes"], "touching_in_d31_pack": scenes["touching_in_d31_pack"],
                 "apart_in_d31_pack": scenes["apart_in_d31_pack"], "pictures": {k: len(v) for k, v in scenes["scenes"].items()},
                 "boot": args.boot})
    write_json(out, read)
    clevr_figure(read, folder / "clevr-shares.png")
    (folder / "clevr-read.md").write_text(clevr_md(read))
    print(json.dumps({"verdict": read["verdict"], "per_level": {k: v["difference"] for k, v in read["grid9"].items()}}))


def clevr_read(z, boot):
    levels = [float(v) for v in z["levels"]]
    res = {"bar": ("interaction sits at contact if the non-additive share for touching x exceeds that for apart x by at least "
                   f"{CLEVR_GAP} at every level {list(CLEVR_LEVELS)}, the 95 percent interval of the difference above 0"),
           "prediction": PREDICTIONS["study1_clevr"], "limit": LIMIT, "levels": levels}
    for g in ("g9", "g8"):
        ss = {side: {k: z[f"{side}_{g}_{k}"] for k in ("additive", "constant", "rowcol", "nonadditive")} for side in ("touching", "apart")}
        n_t, n_a = ss["touching"]["additive"].shape[1], ss["apart"]["additive"].shape[1]
        it, ia = resamples(n_t, boot, BOOT_SEED), resamples(n_a, boot, BOOT_SEED + 1)
        per = {}
        for li, sigma in enumerate(levels):
            lt = {k: v[li] for k, v in ss["touching"].items()}
            la = {k: v[li] for k, v in ss["apart"].items()}
            st, sa = shares(lt), shares(la)
            bt, ba = shares(lt, it), shares(la, ia)
            diff = bt["nonadditive_share"] - ba["nonadditive_share"]
            diffc = bt["nonadditive_share_with_constant"] - ba["nonadditive_share_with_constant"]
            per[str(sigma)] = {
                "touching_share": round(float(st["nonadditive_share"]), 4), "apart_share": round(float(sa["nonadditive_share"]), 4),
                "touching_interval": interval(bt["nonadditive_share"]), "apart_interval": interval(ba["nonadditive_share"]),
                "difference": round(float(st["nonadditive_share"] - sa["nonadditive_share"]), 4), "difference_interval": interval(diff),
                "with_constant_touching_share": round(float(st["nonadditive_share_with_constant"]), 4),
                "with_constant_apart_share": round(float(sa["nonadditive_share_with_constant"]), 4),
                "with_constant_difference": round(float(st["nonadditive_share_with_constant"] - sa["nonadditive_share_with_constant"]), 4),
                "with_constant_difference_interval": interval(diffc),
                "touching_constant_fraction": round(float(st["constant_fraction_of_total"]), 4),
                "apart_constant_fraction": round(float(sa["constant_fraction_of_total"]), 4),
                "touching_mean_total_ss": round(float((lt["additive"] + lt["nonadditive"]).mean()), 2),
                "apart_mean_total_ss": round(float((la["additive"] + la["nonadditive"]).mean()), 2)}
        res["grid9" if g == "g9" else "grid8_deciding_nothing"] = per
    if "touching_in_pack" in z.files:
        inp = z["touching_in_pack"].astype(bool)
        split = {}
        for li, sigma in enumerate(levels):
            t = {k: z[f"touching_g9_{k}"][li] for k in ("additive", "rowcol", "nonadditive")}
            a = {k: z[f"apart_g9_{k}"][li] for k in ("additive", "rowcol", "nonadditive")}
            row = {"apart": round(float(shares(a)["nonadditive_share"]), 4)}
            for name, m in (("touching_in_joint_training_pack", inp), ("touching_not_in_pack", ~inp)):
                row[name] = round(float(shares({k: v[m] for k, v in t.items()})["nonadditive_share"]), 4) if m.any() else None
            split[str(sigma)] = row
        res["touching_split_by_training_pack_deciding_nothing"] = {
            "pictures": {"in_pack": int(inp.sum()), "not_in_pack": int((~inp).sum())},
            "why": ("D31's joint model trained on touching scenes only, so some chosen touching pictures are its training pictures and "
                    "no apart picture is; this shows whether that membership moves the share"), "per_level": split}
    lv = res["grid9"]
    passes = {str(s): bool(lv[str(s)]["difference"] >= CLEVR_GAP and lv[str(s)]["difference_interval"][0] > 0) for s in CLEVR_LEVELS
              if str(s) in lv}
    res["levels_passing"] = passes
    full = len(passes) == len(CLEVR_LEVELS)
    res["verdict"] = ("interaction sits at contact" if full and all(passes.values())
                      else "not shown (no null is registered for CLEVR)" if full else "incomplete: not every bar level was run")
    return res


def clevr_figure(read, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 4))
    clevr_panel(ax, read)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def clevr_panel(ax, read):
    lv = read["grid9"]
    xs = [float(s) for s in lv]
    for side, colour in (("touching", "#c0392b"), ("apart", "#2c3e8f")):
        y = [lv[s][f"{side}_share"] for s in lv]
        lo = [lv[s][f"{side}_interval"][0] for s in lv]
        hi = [lv[s][f"{side}_interval"][1] for s in lv]
        ax.plot(xs, y, "o-", color=colour, label=f"red and blue {'touching' if side == 'touching' else 'apart'} (100 scenes)")
        ax.fill_between(xs, lo, hi, color=colour, alpha=0.2)
    ax.axvspan(min(CLEVR_LEVELS), max(CLEVR_LEVELS), color="0.9", zorder=0, label="noise levels the bar reads")
    ax.set_xscale("log")
    ax.set_xlabel("noise level sigma")
    ax.set_ylabel("non-additive share of the missing term")
    ax.set_title("CLEVR, 3 x 3 count grid: share that is not row plus column")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=7)


def clevr_md(read):
    lines = [f"# D53 study 1, CLEVR: does the interaction sit at contact?", "",
             f"**Verdict: {read['verdict']}.** Bar: {read['bar']}. Prediction: {read['prediction']}", "",
             "Each number is the share of the missing term's sum of squares (joint model's noise guess minus red expert minus blue "
             "expert plus empty-scene model, over the 3 x 3 grid of red count by blue count) that is not a red-count effect plus a "
             "blue-count effect, with the part that is the same in every cell set aside (two-way analysis of variance). 0 means "
             "the varying part of the missing term is all bias, 1 all interaction. Intervals are 95 "
             "percent bootstrap over pictures.", "",
             "| noise level | touching | apart | touching minus apart | interval | passes |", "|---|---|---|---|---|---|"]
    for s, v in read["grid9"].items():
        p = read["levels_passing"].get(s)
        lines.append(f"| {s} | {v['touching_share']} | {v['apart_share']} | {v['difference']} | {v['difference_interval']} | "
                     f"{'' if p is None else ('yes' if p else 'no')} |")
    lines += ["", "Deciding nothing: the part of the missing term that is the same in every cell (the constant) as a fraction of the "
              "whole; the difference with the constant counted as additive; and the difference on the 8 cells without (3, 3), the "
              "pair the joint model never saw.", "",
              "| noise level | constant fraction, touching | constant fraction, apart | difference with constant | interval | "
              "8-cell difference | interval |", "|---|---|---|---|---|---|---|"]
    for s, v in read["grid9"].items():
        w = read["grid8_deciding_nothing"][s]
        lines.append(f"| {s} | {v['touching_constant_fraction']} | {v['apart_constant_fraction']} | {v['with_constant_difference']} | "
                     f"{v['with_constant_difference_interval']} | {w['difference']} | {w['difference_interval']} |")
    sp = read.get("touching_split_by_training_pack_deciding_nothing")
    if sp:
        lines += ["", f"Deciding nothing: {sp['why']}. Touching pictures in the pack {sp['pictures']['in_pack']}, not in it "
                  f"{sp['pictures']['not_in_pack']}.", "", "| noise level | touching, in training pack | touching, not in pack | apart |",
                  "|---|---|---|---|"]
        for s, v in sp["per_level"].items():
            lines.append(f"| {s} | {v['touching_in_joint_training_pack']} | {v['touching_not_in_pack']} | {v['apart']} |")
    lines += ["", f"Scenes: {read['pictures']}, scene sizes matched per side: {json.dumps(read['scene_sizes'])}. Chosen scenes "
              f"byte-identical to a D31 training-pack picture: touching {read['touching_in_d31_pack']}, apart "
              f"{read['apart_in_d31_pack']}.", "", f"Networks: {json.dumps(read['networks'])}.", "", f"Limit: {read['limit']}", "",
              f"Forward commit {read['commit_forward']}, read commit {read['commit_read']}, {read['boot']} bootstrap resamples.",
              "", "![non-additive share against noise level, touching against apart](clevr-shares.png)", ""]
    return "\n".join(lines)


# --- study 1c, the contact read


@torch.no_grad()
def cmd_clevr_contact(args):
    """The constant's per-pixel energy maps: cmd_clevr's scenes, noise and networks, delta averaged over the 9 cells."""
    folder = ROOT / args.run
    out = new_file(folder / "contact.npz")
    levels = parse_levels(args.levels)
    chosen, counts = clevr_choice()
    if args.pictures:
        chosen = {k: v[:args.pictures] for k, v in chosen.items()}
    ps.use_edm2(ps.EDM2_DIR)
    joint_path = Path(json.loads((D31_JOINT / "validation.json").read_text())["kept"])
    paths = {"red": ps.RED_NET, "blue": ps.BLUE_NET, "empty": ps.EMPTY_NET, "joint": joint_path}
    nets = {k: ps.load_net(p)[0] for k, p in paths.items()}
    from paper1_joint_model import labels6
    cells9 = [(a, b) for a in range(3) for b in range(3)]
    pack_hashes = d31_pack_hashes()
    arrays, t0 = {}, time.time()
    for side, names in chosen.items():
        x0 = torch.from_numpy(np.stack([load_png(CLEVR_PACK / n) for n in names])).permute(0, 3, 1, 2).float() / 127.5 - 1
        arrays[f"{side}_in_pack"] = np.array([sha_file(CLEVR_PACK / n) in pack_hashes for n in names])
        gen = torch.Generator().manual_seed(NOISE_SEED + (0 if side == "touching" else 1))     # study 1's draw, so the same x
        noise = torch.randn((len(levels),) + tuple(x0.shape), generator=gen)
        energy = np.zeros((len(levels), len(names), 64, 64), np.float32)
        for li, sigma in enumerate(levels):
            for i in range(0, len(names), args.chunk):
                x = (x0[i:i + args.chunk] + sigma * noise[li, i:i + args.chunk]).to(ps.DEV)
                n = len(x)

                def eps(net, xs, labels):
                    s = torch.full((len(xs),), sigma, device=ps.DEV)
                    return ((xs - net(xs, s, labels).float()) / sigma).double()
                e_empty = eps(nets["empty"], x, None)
                e_red = [eps(nets["red"], x, ps.one_hot(k, n)) for k in (1, 2, 3)]
                e_blue = [eps(nets["blue"], x, ps.one_hot(k, n)) for k in (1, 2, 3)]
                ra = torch.tensor([a + 1 for a, _ in cells9], device=ps.DEV).repeat_interleave(n)
                rb = torch.tensor([b + 1 for _, b in cells9], device=ps.DEV).repeat_interleave(n)
                e_joint = eps(nets["joint"], x.repeat(9, 1, 1, 1), labels6(ra, rb)).view(9, n, 3, 64, 64)
                const = torch.stack([e_joint[ci] - e_red[a] - e_blue[b] + e_empty for ci, (a, b) in enumerate(cells9)]).mean(0)
                energy[li, i:i + n] = (const ** 2).sum(1).float().cpu().numpy()
            print(json.dumps({"side": side, "sigma": sigma, "seconds": round(time.time() - t0, 1)}), flush=True)
        arrays[f"{side}_energy"] = energy
    np.savez(out, levels=np.array(levels), **arrays)
    write_json(folder / "contact.json", {"design": DESIGN + "; study 1c, commit 627de900", "commit": git_head(),
                                         "networks": {k: str(v) for k, v in paths.items()}, "levels": list(levels),
                                         "scenes": chosen, "scene_sizes": counts, "device": ps.device_name(),
                                         "seconds": round(time.time() - t0, 1)})


def load_mask(name, colour):
    part, sub, fname = name.split("/")
    return load_png(CLEVR_PACK / part / "masks" / sub / fname.replace(".png", f"-{colour}.png"))[..., 0] > 127


def contact_region(red, blue):
    """Pixels within CONTACT_RADIUS of a red pixel that has a blue pixel in its 3 by 3 neighbourhood."""
    from scipy.ndimage import binary_dilation, distance_transform_edt
    points = red & binary_dilation(blue, np.ones((3, 3), bool))
    if not points.any():
        return None
    return distance_transform_edt(~points) <= CONTACT_RADIUS


def gap_region(red, blue):
    """Pixels within CONTACT_RADIUS of the segment joining the nearest red pixel and blue pixel."""
    r, b = np.argwhere(red).astype(float), np.argwhere(blue).astype(float)
    if not len(r) or not len(b):
        return None
    d = ((r[:, None] - b[None]) ** 2).sum(-1)
    i, j = np.unravel_index(d.argmin(), d.shape)
    p, q = r[i], b[j]
    yy, xx = np.mgrid[:64, :64]
    pts = np.stack([yy, xx], -1).astype(float)
    v = q - p
    t = np.clip(((pts - p) @ v) / max(float(v @ v), 1e-12), 0, 1)
    return np.linalg.norm(pts - (p + t[..., None] * v), axis=-1) <= CONTACT_RADIUS


def contact_band(red, blue):
    """Amended: object pixels within CONTACT_RADIUS of a contact point."""
    reg = contact_region(red, blue)
    return None if reg is None else reg & (red | blue)


def facing_band(red, blue):
    """Amended: object pixels within CONTACT_RADIUS of either of the two closest points (nearest red pixel to blue, and back)."""
    from scipy.ndimage import distance_transform_edt
    r, b = np.argwhere(red), np.argwhere(blue)
    if not len(r) or not len(b):
        return None
    d = ((r[:, None].astype(float) - b[None]) ** 2).sum(-1)
    i, j = np.unravel_index(d.argmin(), d.shape)
    points = np.zeros_like(red)
    points[tuple(r[i])] = points[tuple(b[j])] = True
    return (distance_transform_edt(~points) <= CONTACT_RADIUS) & (red | blue)


VERSIONS = {"amended": (contact_band, facing_band, "objects", AMENDED_FACTOR, AMENDED_PREDICTION),
            "registered": (contact_region, gap_region, "picture", CONTACT_FACTOR, CONTACT_PREDICTION)}


def contact_read(z, scenes, boot, version="amended"):
    touch_fn, apart_fn, norm, factor, prediction = VERSIONS[version]
    levels = [float(v) for v in z["levels"]]
    sides = {}
    for side, fn in (("touching", touch_fn), ("apart", apart_fn)):
        regions, objects, kept = [], [], []
        for k, name in enumerate(scenes[side]):
            red, blue = load_mask(name, "red"), load_mask(name, "blue")
            reg = fn(red, blue)
            if reg is not None and reg.any():
                regions.append(reg)
                objects.append(red | blue)
                kept.append(k)
        e = z[f"{side}_energy"][:, kept].astype(np.float64)                                   # (levels, pictures, 64, 64)
        reg, obj = np.stack(regions), np.stack(objects)
        base = (e * obj).sum((2, 3)) / obj.sum((1, 2)) if norm == "objects" else e.mean((2, 3))
        ratio = (e * reg).sum((2, 3)) / reg.sum((1, 2)) / base                                 # (levels, pictures)
        sides[side] = {"ratio": ratio, "kept": kept, "left_out": len(scenes[side]) - len(kept), "regions": reg,
                       "region_pixels_median": float(np.median(reg.sum((1, 2))))}
    it = resamples(sides["touching"]["ratio"].shape[1], boot, BOOT_SEED)
    ia = resamples(sides["apart"]["ratio"].shape[1], boot, BOOT_SEED + 1)
    in_pack = z["touching_in_pack"][sides["touching"]["kept"]].astype(bool)
    per, n_hold, n_null = {}, 0, 0
    for li, sigma in enumerate(levels):
        rt, ra = sides["touching"]["ratio"][li], sides["apart"]["ratio"][li]
        rr = rt.mean() / ra.mean()
        brr = rt[it].mean(1) / ra[ia].mean(1)
        ci = interval(brr)
        row = {"touching_ratio": round(float(rt.mean()), 4), "touching_interval": interval(rt[it].mean(1)),
               "apart_ratio": round(float(ra.mean()), 4), "apart_interval": interval(ra[ia].mean(1)),
               "ratio_of_ratios": round(float(rr), 4), "ratio_of_ratios_interval": ci,
               "touching_in_pack_ratio": round(float(rt[in_pack].mean()), 4) if in_pack.any() else None,
               "touching_not_in_pack_ratio": round(float(rt[~in_pack].mean()), 4) if (~in_pack).any() else None}
        if sigma in CLEVR_LEVELS:
            row["level_holds"] = bool(rr >= factor and ci[0] > 1)
            row["level_interval_includes_1"] = bool(ci[0] <= 1 <= ci[1])
            n_hold += row["level_holds"]
            n_null += row["level_interval_includes_1"]
        per[str(sigma)] = row
    full = all(s in levels for s in CLEVR_LEVELS)
    verdict = ("incomplete: not every bar level was run" if not full else "contact holds the interaction"
               if n_hold == len(CLEVR_LEVELS) else "null" if n_null >= CONTACT_NULL_LEVELS else "inconclusive")
    bands = ({"touching": "object pixels within 3 pixels of a contact point", "apart": "object pixels within 3 pixels of the two "
              "closest points", "normalised_by": "the mean over the picture's object pixels"} if version == "amended" else
             {"touching": "all pixels within 3 pixels of a contact point", "apart": "all pixels within 3 pixels of the segment "
              "joining the nearest red and blue pixels", "normalised_by": "the mean over the whole picture"})
    res = {"version": version, "bands": bands,
           "bar": (f"contact holds the interaction if touching's ratio is at least {factor} times apart's at noise levels "
                   f"{list(CLEVR_LEVELS)}, with the bootstrap interval of the ratio of ratios above 1 at each. Null: the interval "
                   f"includes 1 at {CONTACT_NULL_LEVELS} or more of those levels. Inconclusive: otherwise."),
           "prediction": prediction, "verdict": verdict, "levels_holding": int(n_hold), "levels_interval_includes_1": int(n_null),
           "per_level": per, "pictures": {s: len(v["kept"]) for s, v in sides.items()},
           "left_out_empty_region": {s: v["left_out"] for s, v in sides.items()},
           "touching_in_pack": int(in_pack.sum()), "touching_not_in_pack": int((~in_pack).sum()),
           "region_pixels_median": {s: v["region_pixels_median"] for s, v in sides.items()},
           "radius_pixels": CONTACT_RADIUS, "boot": boot}
    return res, sides


def cmd_clevr_contact_read(args):
    folder = ROOT / args.run
    out = new_file(folder / "clevr-contact-read.json")
    z = np.load(folder / "clevr-contact" / "contact.npz")
    meta = json.loads((folder / "clevr-contact" / "contact.json").read_text())
    read, sides = contact_read(z, meta["scenes"], args.boot, "amended")
    registered, _ = contact_read(z, meta["scenes"], args.boot, "registered")
    read["registered_whole_picture_deciding_nothing"] = registered
    read.update({"design": ("review-experiment-designs.md, D53 study 1c (section 2026-12-10 03:49 UTC, commit 627de900), amended "
                            "before its read (section 2026-12-10 03:53 UTC, commit 351946b5); the amended read is the headline"),
                 "commit_forward": meta["commit"], "commit_read": git_head(), "networks": meta["networks"]})
    write_json(out, read)
    contact_figure(read, sides, z, meta["scenes"], folder / "clevr-contact.png")
    (folder / "clevr-contact-read.md").write_text(contact_md(read))
    print(json.dumps({"verdict": read["verdict"], "ratio_of_ratios": {k: v["ratio_of_ratios"] for k, v in read["per_level"].items()}}))


def contact_figure(read, sides, z, scenes, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    levels = [float(v) for v in z["levels"]]
    li = levels.index(1.0) if 1.0 in levels else 0
    fig, axes = plt.subplots(1, 5, figsize=(21, 4.3), gridspec_kw={"width_ratios": [1, 1, 1, 1, 1.6]})
    for col, side in ((0, "touching"), (2, "apart")):
        s = sides[side]
        k = int(np.argsort(s["ratio"][li])[len(s["kept"]) // 2])                   # the picture with the median ratio
        name = scenes[side][s["kept"][k]]
        axes[col].imshow(load_png(CLEVR_PACK / name))
        axes[col].contour(s["regions"][k], levels=[0.5], colors="yellow", linewidths=1)
        axes[col].set_title(f"{side} scene (median ratio), facing-edge band outlined", fontsize=9)
        axes[col + 1].imshow(z[f"{side}_energy"][li, s["kept"][k]], cmap="magma")
        axes[col + 1].contour(s["regions"][k], levels=[0.5], colors="cyan", linewidths=1)
        axes[col + 1].set_title(f"where the common part sits, sigma {levels[li]}\n(ratio {s['ratio'][li][k]:.2f})", fontsize=9)
        for a in axes[col:col + 2]:
            a.set_xticks([])
            a.set_yticks([])
    ax = axes[4]
    per = read["per_level"]
    xs = [float(s) for s in per]
    for side, colour, label in (("touching", "#c0392b", "touching: object pixels near the contact points"),
                                ("apart", "#2c3e8f", "apart: object pixels near the two closest points")):
        ax.plot(xs, [per[s][f"{side}_ratio"] for s in per], "o-", color=colour, label=label)
        ax.fill_between(xs, [per[s][f"{side}_interval"][0] for s in per], [per[s][f"{side}_interval"][1] for s in per],
                        color=colour, alpha=0.2)
    reg = read["registered_whole_picture_deciding_nothing"]["per_level"]
    ax.plot(xs, [reg[s]["ratio_of_ratios"] for s in reg], "k--", lw=1, label="registered whole-picture read: touching over apart")
    ax.plot(xs, [per[s]["ratio_of_ratios"] for s in per], "k-", lw=1.5, label="touching over apart")
    ax.axhline(AMENDED_FACTOR, color="0.3", ls="-.", lw=0.8, label=f"bar: touching over apart at least {AMENDED_FACTOR}")
    ax.axhline(1, color="0.5", ls=":", label="1 = the objects' average energy")
    ax.axvspan(min(CLEVR_LEVELS), max(CLEVR_LEVELS), color="0.92", zorder=0, label="noise levels the bar reads")
    ax.set_xscale("log")
    ax.set_xlabel("noise level sigma")
    ax.set_ylabel("energy at the facing edges over the objects' average")
    ax.set_title("Is the part common to every count cell concentrated at contact?", fontsize=10)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def contact_md(read):
    rg = read["registered_whole_picture_deciding_nothing"]
    L = ["# D53 study 1c, CLEVR: does the common part of the missing term sit at contact?", "",
         f"**Verdict: {read['verdict']}** ({read['levels_holding']} of 4 bar levels hold; the interval includes 1 at "
         f"{read['levels_interval_includes_1']}). Bar: {read['bar']} Prediction: {read['prediction']}", "",
         "The missing term is the joint model's noise guess minus the red expert minus the blue expert plus the empty-scene model. Its "
         "common part is its mean over the 9 (red count, blue count) cells, which is where a contact interaction lands, since every "
         "cell of a picture has the same contact. The ratio is that part's mean energy on the object pixels at the edges facing "
         "the other colour (touching: within 3 pixels of a contact point; apart: within 3 pixels of the two closest points), over "
         "its mean on all of the picture's object pixels: 1 means the facing edges hold their even share. The only difference "
         "between the two bands is whether the facing edges touch. Intervals are 95 percent bootstrap over pictures.", "",
         "| noise level | touching ratio | apart ratio | touching over apart | interval | level holds |", "|---|---|---|---|---|---|"]
    for s, v in read["per_level"].items():
        h = v.get("level_holds")
        L.append(f"| {s} | {v['touching_ratio']} {v['touching_interval']} | {v['apart_ratio']} {v['apart_interval']} | "
                 f"{v['ratio_of_ratios']} | {v['ratio_of_ratios_interval']} | {'' if h is None else ('yes' if h else 'no')} |")
    L += ["", f"Deciding nothing, the registered whole-picture read (all pixels near the contact or the gap segment, over the "
          f"whole picture's average; bar {CONTACT_FACTOR}): **{rg['verdict']}**.", "",
          "| noise level | touching ratio | apart ratio | touching over apart | interval |", "|---|---|---|---|---|"]
    for s, v in rg["per_level"].items():
        L.append(f"| {s} | {v['touching_ratio']} | {v['apart_ratio']} | {v['ratio_of_ratios']} | {v['ratio_of_ratios_interval']} |")
    L += ["", f"Deciding nothing: touching pictures in D31's training pack ({read['touching_in_pack']}) and not in it "
          f"({read['touching_not_in_pack']}).", "", "| noise level | touching ratio, in pack | touching ratio, not in pack |", "|---|---|---|"]
    for s, v in read["per_level"].items():
        L.append(f"| {s} | {v['touching_in_pack_ratio']} | {v['touching_not_in_pack_ratio']} |")
    L += ["", f"Pictures read: {read['pictures']}; left out for an empty region: {read['left_out_empty_region']}. Median region size "
          f"in pixels: {read['region_pixels_median']}. Same scenes and noise as [the study 1 CLEVR read](clevr-read.md).", "",
          f"Forward commit {read['commit_forward']}, read commit {read['commit_read']}, {read['boot']} bootstrap resamples.", "",
          "![two example scenes with their region and where the common part sits, and the ratio against noise level](clevr-contact.png)", ""]
    return "\n".join(L)


# ---------------------------------------------------------------------------------------------------------------------------------------
# Coloured MNIST


def load_coind(arm, checkpoint=None):
    import paper1_d50c as c
    dm = c.config()[0]
    if not torch.cuda.is_available():     # CPU path test only: CoInD's network turns on xformers attention, which needs a GPU
        from diffusers.models.modeling_utils import ModelMixin
        ModelMixin.enable_xformers_memory_efficient_attention = lambda self, *a, **k: None
    path = Path(checkpoint) if checkpoint else C_RUN / f"train-{arm}" / "final.pt"
    ck = torch.load(path, map_location="cpu")
    net = c.build_network(dm)
    net.load_state_dict(ck["model"])
    return net.to(ps.DEV).eval().requires_grad_(False), c.VP(c.build_scheduler(dm)), path, ck


def cmnist_pictures(n=N_PICTURES):
    import paper1_d50c as c
    xs, lab, info = c.training_data()
    idx = np.sort(np.random.default_rng(PICK_SEED).choice(len(xs), n, replace=False))
    return xs[idx].float() / 127.5 - 1, lab[idx].numpy(), idx, info


def seen_cells():
    import paper1_d44 as d44
    seen, _ = d44.seen_table()
    return seen


@torch.no_grad()
def cmd_cmnist(args):
    folder = ROOT / args.run
    out = new_file(folder / "cmnist.npz")
    levels = parse_levels(args.levels)
    net, vp, path, ck = load_coind(args.arm, args.checkpoint)
    x0, lab, idx, info = cmnist_pictures()
    if args.pictures:
        x0, lab, idx = x0[:args.pictures], lab[:args.pictures], idx[:args.pictures]
    n_pic = len(x0)
    gen = torch.Generator().manual_seed(NOISE_SEED)
    noise = torch.randn((len(SIGMAS), N_PICTURES) + tuple(x0.shape[1:]), generator=gen)[:, :n_pic]
    seen = seen_cells()
    cells100 = [(d, c) for d in range(10) for c in range(10)]
    cells50 = [cl for cl in cells100 if seen[cl]]
    keep50 = [cells100.index(cl) for cl in cells50]
    h100, h50 = projector(cells100, 10, 10), projector(cells50, 10, 10)
    labels = torch.tensor(cells100 + [(d, NULL) for d in range(10)] + [(NULL, c) for c in range(10)] + [(NULL, NULL)])  # 121
    nl = len(labels)
    ss = {f"{g}_{k}": np.zeros((len(levels), n_pic)) for g in ("g100", "g50") for k in ("additive", "constant", "rowcol", "nonadditive")}
    dpush = np.zeros((len(levels), n_pic, 10, x0[0].numel()), np.float32)
    cpush = np.zeros_like(dpush)
    t0 = time.time()
    for li, sigma in enumerate(levels):
        si = SIGMAS.index(sigma)
        j = vp.step(sigma)
        for i in range(0, n_pic, args.chunk):
            x = x0[i:i + args.chunk] + sigma * noise[si, i:i + args.chunk]
            n = len(x)
            xin = (x / (1 + sigma ** 2) ** 0.5).to(ps.DEV).repeat(nl, 1, 1, 1)
            y = labels.to(ps.DEV).repeat_interleave(n, 0)
            e = net(xin, torch.full((nl * n,), j, device=ps.DEV, dtype=torch.long), y).double().view(nl, n, -1).transpose(0, 1)
            e_joint, e_d, e_c, e_u = e[:, :100], e[:, 100:110], e[:, 110:120], e[:, 120:121]
            delta = e_joint - e_d.repeat_interleave(10, 1) - e_c.repeat(1, 10, 1) + e_u           # cell (d, c) at 10 d + c
            for g, h, dl in (("g100", h100, delta), ("g50", h50, delta[:, keep50])):
                for k, v in split_squares(dl, h).items():
                    ss[f"{g}_{k}"][li, i:i + n] = v.cpu().numpy()
            dpush[li, i:i + n] = (e_d - e_u).float().cpu().numpy()
            cpush[li, i:i + n] = (e_c - e_u).float().cpu().numpy()
        print(json.dumps({"arm": args.arm, "sigma": sigma, "step": j, "seconds": round(time.time() - t0, 1)}), flush=True)
    np.savez(out, levels=np.array(levels), picture_index=idx, labels=lab, digit_push=dpush, colour_push=cpush, **ss)
    write_json(folder / "cmnist.json", {"design": DESIGN, "commit": git_head(), "arm": args.arm, "checkpoint": str(path),
                                        "checkpoint_sha256": sha_file(path), "checkpoint_step": ck.get("step"),
                                        "lambda_coind": ck.get("lambda_coind"), "levels": list(levels),
                                        "ddpm_steps": [vp.step(s) for s in levels], "pictures": int(n_pic),
                                        "data": info, "seen_cells": len(cells50), "device": ps.device_name(),
                                        "seconds": round(time.time() - t0, 1), "forward_passes": int(n_pic * nl * len(levels))})


# --- study 1, Coloured MNIST


def cmnist_grid_read(z0, z1, boot):
    levels = [float(v) for v in z0["levels"]]
    idx = resamples(z0["g100_additive"].shape[1], boot, BOOT_SEED)
    out = {}
    for g, name in (("g50", "seen_50"), ("g100", "all_100")):
        per, n_removes, n_null = {}, 0, 0
        for li, sigma in enumerate(levels):
            s0 = {k: z0[f"{g}_{k}"][li] for k in ("additive", "constant", "rowcol", "nonadditive")}
            s1 = {k: z1[f"{g}_{k}"][li] for k in ("additive", "constant", "rowcol", "nonadditive")}
            a0, a1, b0, b1 = shares(s0), shares(s1), shares(s0, idx), shares(s1, idx)
            add_r, non_r = a1["additive_ss"] / a0["additive_ss"], a1["nonadditive_ss"] / a0["nonadditive_ss"]
            bad, bnon = b1["additive_ss"] / b0["additive_ss"], b1["nonadditive_ss"] / b0["nonadditive_ss"]
            removes = bool(add_r <= ADD_RATIO_MAX and non_r - add_r >= RATIO_GAP_MIN)
            null = bool(abs(non_r - add_r) <= NULL_WITHIN)
            n_removes += removes
            n_null += null
            per[str(sigma)] = {
                "C0_nonadditive_share": round(float(a0["nonadditive_share"]), 4), "C0_share_interval": interval(b0["nonadditive_share"]),
                "C1_nonadditive_share": round(float(a1["nonadditive_share"]), 4), "C1_share_interval": interval(b1["nonadditive_share"]),
                "C0_additive_ss_per_picture": round(float(a0["additive_ss"]) / len(s0["additive"]), 3),
                "C1_additive_ss_per_picture": round(float(a1["additive_ss"]) / len(s1["additive"]), 3),
                "C0_nonadditive_ss_per_picture": round(float(a0["nonadditive_ss"]) / len(s0["additive"]), 3),
                "C1_nonadditive_ss_per_picture": round(float(a1["nonadditive_ss"]) / len(s1["additive"]), 3),
                "additive_ratio_C1_over_C0": round(float(add_r), 4), "additive_ratio_interval": interval(bad),
                "nonadditive_ratio_C1_over_C0": round(float(non_r), 4), "nonadditive_ratio_interval": interval(bnon),
                "ratio_gap": round(float(non_r - add_r), 4), "ratio_gap_interval": interval(bnon - bad),
                "C0_nonadditive_share_with_constant": round(float(a0["nonadditive_share_with_constant"]), 4),
                "C1_nonadditive_share_with_constant": round(float(a1["nonadditive_share_with_constant"]), 4),
                "constant_ratio_C1_over_C0": round(float(a1["constant_ss"] / a0["constant_ss"]), 4),
                "C0_constant_fraction": round(float(a0["constant_fraction_of_total"]), 4),
                "C1_constant_fraction": round(float(a1["constant_fraction_of_total"]), 4),
                "level_removes_bias_more": removes, "level_null": null}
        verdict = ("C1 removes bias more than interaction" if n_removes >= LEVELS_NEEDED else "null" if n_null >= LEVELS_NEEDED
                   else "inconclusive")
        out[name] = {"per_level": per, "levels_removing_bias_more": n_removes, "levels_null": n_null, "verdict": verdict}
    out["headline"] = out["seen_50"]["verdict"]
    out["bar"] = (f"C1 removes bias more than interaction if C1's additive (row plus column) sum of squares is at most {ADD_RATIO_MAX} of C0's and its "
                  f"non-additive ratio exceeds the additive ratio by at least {RATIO_GAP_MIN}, at {LEVELS_NEEDED} or more of the 6 "
                  f"levels. Null: the two ratios within {NULL_WITHIN} at {LEVELS_NEEDED} or more levels. Inconclusive: otherwise. "
                  "Headline on the 50 seen cells; all 100 beside it.")
    out["prediction"] = PREDICTIONS["study1_cmnist"]
    return out


# --- study 2


def palette_units():
    import paper1_d44 as d44
    rgb = d44.RGB.astype(np.float64)
    return rgb / np.linalg.norm(rgb, axis=1, keepdims=True)


def digit_features(push):
    """push (..., 3 * 32 * 32) to (..., 10): the magnitude-weighted mean RGB projected on the palette's unit vectors."""
    p = push.reshape(push.shape[:-1] + (3, 32 * 32)).astype(np.float64)
    w = np.linalg.norm(p, axis=-2)                                                   # (..., 1024)
    m = (p * w[..., None, :]).sum(-1) / np.maximum(w.sum(-1, keepdims=True), 1e-12)  # (..., 3)
    return m @ palette_units().T


def colour_features(push):
    """push (..., 3 * 32 * 32) to (..., 784): per-pixel length of the 3-channel push on the 28 by 28 centre."""
    p = push.reshape(push.shape[:-1] + (3, 32, 32))[..., 2:30, 2:30]
    return np.linalg.norm(p, axis=-3).reshape(push.shape[:-1] + (784,))


def probe(features, targets, pca):
    """features (P, 10, F), targets (P, 10): per-sample correctness (P, 10) from five folds over pictures."""
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    n = len(features)
    fold = np.random.default_rng(FOLD_SEED).permutation(n) % N_FOLDS
    correct = np.zeros(targets.shape, bool)
    for f in range(N_FOLDS):
        tr, te = fold != f, fold == f
        steps = ([PCA(N_PCA, random_state=0)] if pca else []) + [StandardScaler(), LogisticRegression(max_iter=PROBE_MAX_ITER)]
        model = make_pipeline(*steps)
        model.fit(features[tr].reshape(-1, features.shape[-1]), targets[tr].reshape(-1))
        correct[te] = (model.predict(features[te].reshape(-1, features.shape[-1])) == targets[te].reshape(-1)).reshape(-1, 10)
    return correct


def probe_read(arms, boot):
    """arms: {arm: npz}. The permutation check first; the real-label probe only if every check passes."""
    levels = [float(v) for v in arms["C0"]["levels"]]
    n = arms["C0"]["digit_push"].shape[1]
    real = np.tile(np.arange(10), (n, 1))
    rng = np.random.default_rng(PERM_SEED)
    shuffled = np.stack([rng.permutation(10) for _ in range(n)])
    idx = resamples(n, boot, BOOT_SEED)
    feats = {arm: {"digit": [digit_features(z["digit_push"][li]) for li in range(len(levels))],
                   "colour": [colour_features(z["colour_push"][li]) for li in range(len(levels))]} for arm, z in arms.items()}
    check, passes = {}, True
    for arm in arms:
        for kind in ("digit", "colour"):
            for li, sigma in enumerate(levels):
                acc = float(probe(feats[arm][kind][li], shuffled, kind == "colour").mean())
                ok = abs(acc - CHANCE) <= PERM_TOL
                passes &= ok
                check[f"{arm}_{kind}_{sigma}"] = {"accuracy": round(acc, 4), "within_tolerance": bool(ok)}
    res = {"permutation_check": check, "permutation_check_passes": bool(passes),
           "bar": (f"Per push kind: debiased if C1's accuracy is at least {PROBE_DROP} lower than C0's at {LEVELS_NEEDED} or more "
                   f"levels. Chance {CHANCE}. First, the probe with labels shuffled within each picture must read within {PERM_TOL} "
                   f"of {CHANCE} at every level, push kind and network, or the probe is fixed before it is read."),
           "prediction": PREDICTIONS["study2"]}
    if not passes:
        res["verdict"] = {"digit": "probe check failed, to be fixed before it is read",
                          "colour": "probe check failed, to be fixed before it is read"}
        return res
    for kind in ("digit", "colour"):
        per, n_drop = {}, 0
        for li, sigma in enumerate(levels):
            c = {arm: probe(feats[arm][kind][li], real, kind == "colour") for arm in arms}
            acc = {arm: float(v.mean()) for arm, v in c.items()}
            bs = {arm: v.mean(1)[idx].mean(1) for arm, v in c.items()}
            drop = acc["C0"] - acc["C1"]
            n_drop += drop >= PROBE_DROP
            per[str(sigma)] = {"C0_accuracy": round(acc["C0"], 4), "C0_interval": interval(bs["C0"]),
                               "C1_accuracy": round(acc["C1"], 4), "C1_interval": interval(bs["C1"]),
                               "C0_minus_C1": round(drop, 4), "difference_interval": interval(bs["C0"] - bs["C1"]),
                               "level_debiased": bool(drop >= PROBE_DROP)}
        res[f"{kind}_push"] = {"per_level": per, "levels_debiased": int(n_drop)}
    res["verdict"] = {k: ("debiased" if res[f"{k}_push"]["levels_debiased"] >= LEVELS_NEEDED else "not debiased")
                      for k in ("digit", "colour")}
    return res


# --- study 3


def grams(dp, cp):
    """dp, cp (P, 10, D) pushes centred over the labels within each picture: the three Gram matrices of their rows, float64 on the
    CPU, then float32 on the device (digit-digit, colour-colour, digit-colour), (10 P, 10 P) each."""
    a, c = dp.reshape(-1, dp.shape[-1]), cp.reshape(-1, cp.shape[-1])
    return [g.float().to(ps.DEV) for g in (a @ a.T, c @ c.T, a @ c.T)]


def mean_angle(gdd, gcc, gdc, rows, w, k=N_DIRECTIONS):
    """Mean principal angle in degrees between the top-k right singular subspaces of diag(sqrt(w)) A_d[rows] and of the colour
    rows, from Gram matrices only: U_d U_c^T = e_d^T (sw sw^T * G_dc[rows, rows]) e_c / sqrt(v_d v_c)."""
    sw = w.sqrt()
    outer = sw[:, None] * sw[None]
    vd, ed = torch.linalg.eigh(gdd[rows][:, rows] * outer)
    vc, ec = torch.linalg.eigh(gcc[rows][:, rows] * outer)
    vd, ed, vc, ec = vd[-k:], ed[:, -k:], vc[-k:], ec[:, -k:]
    cross = (ed.T @ (gdc[rows][:, rows] * outer) @ ec) / (vd.clamp_min(1e-30).sqrt()[:, None] * vc.clamp_min(1e-30).sqrt()[None])
    s = torch.linalg.svdvals(cross.double()).clamp(-1, 1)
    return float(torch.rad2deg(torch.arccos(s)).mean())


def rows_of(pictures, mult):
    """Row indices (picture-major, 10 labels each) and weights for unique pictures and their multiplicities."""
    rows = (pictures[:, None] * 10 + torch.arange(10, device=pictures.device)[None]).reshape(-1)
    return rows, mult.repeat_interleave(10).float()


def angles_read(arms, boot):
    dev = ps.DEV
    levels = [float(v) for v in arms["C0"]["levels"]]
    n = arms["C0"]["digit_push"].shape[1]
    idx = resamples(n, boot, BOOT_SEED)
    per, n_widen = {}, 0
    for li, sigma in enumerate(levels):
        point, boots = {}, {}
        for arm, z in arms.items():
            dp = torch.from_numpy(z["digit_push"][li]).double()
            cp = torch.from_numpy(z["colour_push"][li]).double()
            g = grams(dp - dp.mean(1, keepdim=True), cp - cp.mean(1, keepdim=True))
            point[arm] = mean_angle(*g, *rows_of(torch.arange(n, device=dev), torch.ones(n, device=dev)))
            vals = []
            for b in idx:
                u, c = np.unique(b, return_counts=True)
                vals.append(mean_angle(*g, *rows_of(torch.from_numpy(u).to(dev), torch.from_numpy(c).to(dev))))
            boots[arm] = np.array(vals)
        widen = point["C1"] - point["C0"]
        n_widen += widen >= ANGLE_WIDEN
        per[str(sigma)] = {"C0_mean_angle_degrees": round(point["C0"], 3), "C0_interval": interval(boots["C0"]),
                           "C1_mean_angle_degrees": round(point["C1"], 3), "C1_interval": interval(boots["C1"]),
                           "C1_minus_C0": round(widen, 3), "difference_interval": interval(boots["C1"] - boots["C0"]),
                           "level_widens": bool(widen >= ANGLE_WIDEN)}
        print(json.dumps({"angles_sigma": sigma, **per[str(sigma)]}), flush=True)
    return {"per_level": per, "levels_widening": int(n_widen),
            "verdict": "widens" if n_widen >= LEVELS_NEEDED else "does not widen",
            "bar": f"widens if C1's mean angle exceeds C0's by at least {ANGLE_WIDEN} degrees at {LEVELS_NEEDED} or more levels; only "
                   "C1 against C0 is read (pushes share stroke pixels even when clean, so 90 degrees is not the clean value)",
            "prediction": PREDICTIONS["study3"]}


# --- the read


def cmd_read(args):
    folder = ROOT / args.run
    out = new_file(folder / "d53g-read.json")
    arms = {arm: dict(np.load(folder / f"cmnist-{arm}" / "cmnist.npz")) for arm in ("C0", "C1")}
    meta = {arm: json.loads((folder / f"cmnist-{arm}" / "cmnist.json").read_text()) for arm in ("C0", "C1")}
    if list(arms["C0"]["levels"]) != list(arms["C1"]["levels"]) or not np.array_equal(arms["C0"]["picture_index"],
                                                                                         arms["C1"]["picture_index"]):
        raise SystemExit("C0 and C1 were read on different levels or pictures")
    t0 = time.time()
    read = {"design": DESIGN, "commit_read": git_head(), "networks": {a: {k: meta[a][k] for k in ("checkpoint", "checkpoint_sha256",
                                                                                                 "lambda_coind", "commit")}
                                                                     for a in meta},
            "pictures": meta["C0"]["pictures"], "levels": meta["C0"]["levels"], "boot": args.boot, "limit": LIMIT, "not_run": NOT_RUN}
    read["study1_cmnist"] = cmnist_grid_read(arms["C0"], arms["C1"], args.boot)
    print(json.dumps({"study1": read["study1_cmnist"]["headline"], "seconds": round(time.time() - t0, 1)}), flush=True)
    read["study2_probe"] = probe_read(arms, args.boot)
    print(json.dumps({"study2": read["study2_probe"]["verdict"], "seconds": round(time.time() - t0, 1)}), flush=True)
    read["study3_angles"] = angles_read(arms, args.boot)
    clevr = folder / "clevr-read.json"
    read["study1_clevr"] = json.loads(clevr.read_text()) if clevr.exists() else None
    read["seconds"] = round(time.time() - t0, 1)
    write_json(out, read)
    shares_figure(read, folder / "d53g-shares.png")
    probe_angle_figure(read, folder / "d53g-probe-angles.png")
    (folder / "d53g-read.md").write_text(read_md(read))
    print(json.dumps({"study1_cmnist": read["study1_cmnist"]["headline"], "study2": read["study2_probe"]["verdict"],
                      "study3": read["study3_angles"]["verdict"]}))


def shares_figure(read, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    s1 = read["study1_cmnist"]
    fig, axes = plt.subplots(1, 4, figsize=(19, 4.3))
    colours = {"C0": "#7f8c8d", "C1": "#16a085"}
    names = {"C0": "CoInD trained without the penalty (C0)", "C1": "CoInD trained with the penalty (C1)"}
    for ax, grid, title in ((axes[0], "seen_50", "Coloured MNIST, the 50 seen cells"), (axes[1], "all_100", "Coloured MNIST, all 100 cells")):
        per = s1[grid]["per_level"]
        xs = [float(s) for s in per]
        for arm in ("C0", "C1"):
            y = [per[s][f"{arm}_nonadditive_share"] for s in per]
            ax.plot(xs, y, "o-", color=colours[arm], label=f"{names[arm]}: non-additive")
            ax.fill_between(xs, [per[s][f"{arm}_share_interval"][0] for s in per], [per[s][f"{arm}_share_interval"][1] for s in per],
                            color=colours[arm], alpha=0.2)
            ax.plot(xs, [1 - v for v in y], "s--", color=colours[arm], alpha=0.7, label=f"{names[arm]}: additive")
        ax.set_xscale("log")
        ax.set_ylim(0, 1)
        ax.set_xlabel("noise level sigma")
        ax.set_ylabel("share of the varying part of the missing term")
        ax.set_title(title, fontsize=10)
        ax.legend(fontsize=6)
    ax = axes[2]
    per = s1["seen_50"]["per_level"]
    xs = [float(s) for s in per]
    for key, colour, label in (("additive_ratio_C1_over_C0", "#2c3e8f", "additive part, C1 over C0"),
                               ("nonadditive_ratio_C1_over_C0", "#c0392b", "non-additive part, C1 over C0")):
        ax.plot(xs, [per[s][key] for s in per], "o-", color=colour, label=label)
        ik = key.split("_C1")[0] + "_interval"
        ax.fill_between(xs, [per[s][ik][0] for s in per], [per[s][ik][1] for s in per], color=colour, alpha=0.2)
    ax.axhline(ADD_RATIO_MAX, color="0.4", ls=":", label=f"bar: additive ratio at most {ADD_RATIO_MAX}")
    ax.axhline(1, color="0.7", lw=0.8)
    ax.set_xscale("log")
    ax.set_xlabel("noise level sigma")
    ax.set_ylabel("sum of squares with the penalty over without")
    ax.set_title("What the penalty shrinks, 50 seen cells", fontsize=10)
    ax.legend(fontsize=6)
    if read.get("study1_clevr"):
        clevr_panel(axes[3], read["study1_clevr"])
        axes[3].title.set_fontsize(10)
    else:
        axes[3].text(0.5, 0.5, "CLEVR read not present", ha="center")
        axes[3].axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def probe_angle_figure(read, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    colours = {"C0": "#7f8c8d", "C1": "#16a085"}
    s2 = read["study2_probe"]
    for ax, kind, title in ((axes[0], "digit", "Digit label read from the digit push's colour"),
                            (axes[1], "colour", "Colour label read from the colour push's shape")):
        if f"{kind}_push" not in s2:
            ax.text(0.5, 0.5, "probe check failed: not read", ha="center")
            ax.axis("off")
            continue
        per = s2[f"{kind}_push"]["per_level"]
        xs = [float(s) for s in per]
        for arm in ("C0", "C1"):
            ax.plot(xs, [per[s][f"{arm}_accuracy"] for s in per], "o-", color=colours[arm], label=f"{arm}")
            ax.fill_between(xs, [per[s][f"{arm}_interval"][0] for s in per], [per[s][f"{arm}_interval"][1] for s in per],
                            color=colours[arm], alpha=0.2)
        ax.axhline(CHANCE, color="0.4", ls=":", label="chance, 0.10")
        ax.set_xscale("log")
        ax.set_ylim(0, 1)
        ax.set_xlabel("noise level sigma")
        ax.set_ylabel("held-out accuracy of a linear probe")
        ax.set_title(title, fontsize=10)
        ax.legend(fontsize=7)
    ax = axes[2]
    per = read["study3_angles"]["per_level"]
    xs = [float(s) for s in per]
    for arm in ("C0", "C1"):
        ax.plot(xs, [per[s][f"{arm}_mean_angle_degrees"] for s in per], "o-", color=colours[arm], label=arm)
        ax.fill_between(xs, [per[s][f"{arm}_interval"][0] for s in per], [per[s][f"{arm}_interval"][1] for s in per],
                        color=colours[arm], alpha=0.2)
    ax.set_xscale("log")
    ax.set_ylim(0, 90)
    ax.set_xlabel("noise level sigma")
    ax.set_ylabel("mean principal angle, degrees")
    ax.set_title("Angle between the digit pushes' and colour pushes' top 9 directions", fontsize=10)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def read_md(read):
    s1, s2, s3 = read["study1_cmnist"], read["study2_probe"], read["study3_angles"]
    L = ["# D53 studies 1 to 3: does CoInD's penalty remove bias more than interaction?", "",
         "C0 and C1 are D50 stage C's CoInD networks on D44's seen half, identical except the penalty (C0 without, C1 with). "
         f"{read['pictures']} training pictures, noised at levels {read['levels']}, the same noise for both. Intervals: 95 percent "
         f"bootstrap over pictures, {read['boot']} resamples, paired between C0 and C1.", "",
         "## Study 1: grid analysis", "",
         f"**Coloured MNIST verdict (50 seen cells): {s1['seen_50']['verdict']}** ({s1['seen_50']['levels_removing_bias_more']} levels "
         f"pass, {s1['seen_50']['levels_null']} null). All 100 cells: {s1['all_100']['verdict']} "
         f"({s1['all_100']['levels_removing_bias_more']} pass, {s1['all_100']['levels_null']} null).", "",
         f"Bar: {s1['bar']} Prediction: {s1['prediction']}", "",
         "Ratio = C1's sum of squares over C0's, summed over the pictures. Additive is row plus column; the share is the "
         "non-additive part over additive plus non-additive; the constant (the part the same in every cell) is set aside and its "
         "own ratio printed, deciding nothing.", "",
         "| grid | noise level | additive ratio | non-additive ratio | gap | C0 share | C1 share | constant ratio | level passes |",
         "|---|---|---|---|---|---|---|---|---|"]
    for grid in ("seen_50", "all_100"):
        for s, v in s1[grid]["per_level"].items():
            L.append(f"| {grid.replace('_', ' ')} | {s} | {v['additive_ratio_C1_over_C0']} {v['additive_ratio_interval']} | "
                     f"{v['nonadditive_ratio_C1_over_C0']} {v['nonadditive_ratio_interval']} | {v['ratio_gap']} | "
                     f"{v['C0_nonadditive_share']} | {v['C1_nonadditive_share']} | {v['constant_ratio_C1_over_C0']} | "
                     f"{'yes' if v['level_removes_bias_more'] else ('null' if v['level_null'] else 'no')} |")
    c = read.get("study1_clevr")
    if c:
        L += ["", f"**CLEVR verdict: {c['verdict']}.** Touching minus apart non-additive share per level: "
              + ", ".join(f"{s}: {v['difference']} {v['difference_interval']}" for s, v in c["grid9"].items())
              + ". Detail in [the CLEVR read](clevr-read.md)."]
    L += ["", "![shares per noise level for C0, C1 and CLEVR touching against apart](d53g-shares.png)", "",
          "## Study 2: linear probe", "", f"Bar: {s2['bar']} Prediction: {s2['prediction']}", "",
          f"Permutation check (labels shuffled within each picture): {'passes' if s2['permutation_check_passes'] else 'FAILS'}; "
          f"readings {min(v['accuracy'] for v in s2['permutation_check'].values())} to "
          f"{max(v['accuracy'] for v in s2['permutation_check'].values())}.", "",
          f"**Verdict: digit push {s2['verdict']['digit']}; colour push {s2['verdict']['colour']}.**", ""]
    for kind in ("digit", "colour"):
        if f"{kind}_push" in s2:
            L += [f"| {kind} push, noise level | C0 accuracy | C1 accuracy | C0 minus C1 | interval |", "|---|---|---|---|---|"]
            for s, v in s2[f"{kind}_push"]["per_level"].items():
                L.append(f"| {s} | {v['C0_accuracy']} | {v['C1_accuracy']} | {v['C0_minus_C1']} | {v['difference_interval']} |")
            L.append("")
    L += ["## Study 3: subspace angles", "", f"Bar: {s3['bar']}. Prediction: {s3['prediction']}", "",
          f"**Verdict: {s3['verdict']}** ({s3['levels_widening']} levels widen by 10 degrees or more).", "",
          "| noise level | C0 mean angle | C1 mean angle | C1 minus C0 | interval |", "|---|---|---|---|---|"]
    for s, v in s3["per_level"].items():
        L.append(f"| {s} | {v['C0_mean_angle_degrees']} | {v['C1_mean_angle_degrees']} | {v['C1_minus_C0']} | {v['difference_interval']} |")
    L += ["", "![probe accuracy and subspace angle per noise level, C0 against C1](d53g-probe-angles.png)", "",
          f"Limit: {read['limit']}", "", read["not_run"], "",
          f"Networks: {json.dumps(read['networks'])}. Read commit {read['commit_read']}.", ""]
    return "\n".join(L)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("clevr", "clevr-read", "cmnist", "read", "clevr-contact", "clevr-contact-read"):
        q = sub.add_parser(name)
        q.add_argument("--run", required=True)
        q.add_argument("--boot", type=int, default=BOOT)
        q.add_argument("--pictures", type=int, default=0, help="CPU path test only: the first N pictures")
        q.add_argument("--levels", default="", help="CPU path test only: a subset of the six levels")
        q.add_argument("--chunk", type=int, default=25)
        if name == "cmnist":
            q.add_argument("--arm", choices=("C0", "C1"), required=True)
            q.add_argument("--checkpoint", default="", help="CPU path test only: another checkpoint of the same shape")
    args = p.parse_args(argv)
    if args.levels and any(float(v) not in SIGMAS for v in args.levels.split(",")):
        raise SystemExit("levels must be among the design's six")
    {"clevr": cmd_clevr, "clevr-read": cmd_clevr_read, "cmnist": cmd_cmnist, "read": cmd_read, "clevr-contact": cmd_clevr_contact,
     "clevr-contact-read": cmd_clevr_contact_read}[args.cmd](args)


if __name__ == "__main__":
    main()
