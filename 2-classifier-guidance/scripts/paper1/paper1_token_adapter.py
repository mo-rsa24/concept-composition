#!/usr/bin/env python3
"""Paper 1, P1-ce stage 1: per-object token adapters beside each frozen lone expert (supervisor page, 2026-12-04 03:02 UTC, "the
count programme"; the bars are there and nothing here changes them).

What is built. One adapter per colour expert (red, blue: the edm2-img64-xs networks paper1-methodA-joint4-w192-u48k-centre's train.json
names as red_net and blue_net, the same files as paper1_sample.RED_NET and BLUE_NET). Every original weight of the expert is frozen
and the expert stays in eval mode (EDM2's MPConv rewrites its own weights in training mode). New cross-attention layers sit after
every block of the expert's U-Net that carries self-attention at the 16 by 16 and 8 by 8 resolutions, 15 layers:
  encoder 16x16_block0-2 (384 channels), encoder 8x8_block0-2 (512), decoder 8x8_in0 (512), decoder 8x8_block0-3 (512),
  decoder 16x16_block0-3 (384)
(found by reading the loaded network: the blocks with num_heads > 0 at those two resolutions; ADAPTED_LAYERS below).

Each layer reads TOKENS = 3 learned object tokens and one learned background token, all of dimension TOKEN_DIM = 256, shared by the
15 layers. Object token i (1 to 3) is on when i <= k, the asked count; tokens above k are masked out of the attention (their logits
are minus infinity). The background token is always on, so a pixel that belongs to no object has somewhere to put its attention
(with k = 1 and no background token, the softmax over one token would be 1 everywhere and the map would carry nothing). Per layer:
the block's output feature at each pixel, pixel-normalised and in float32, is the query (a linear map from the channels to 256);
keys and values are linear maps of the tokens (256 to 256); HEADS = 4 heads of 64; softmax over the tokens at each pixel; the
attended values go through an output linear map (256 to the block's channels) whose weight and bias start at zero, and the result is
added to the block's output in the block's own precision. Before any update the added term is exactly zero, so the adapted expert
equals the frozen one bit for bit (the `check` subcommand tests this on the denoiser's output and on whole samples).

Token maps. Token i's attention map at a layer is its softmax weight per pixel averaged over the 4 heads; each layer's map is
upsampled to 64 by 64 bilinearly (a fixed interpolation matrix equal to torch's bilinear with align_corners False, used so the
backward pass is deterministic), then the 15 layers are averaged. token_maps(adapted, x, sigma, k) returns these maps.

Training data: that expert's own training set and nothing else, the 15,000 pictures the expert was trained on
(/datasets/mmolefe/poe_repair_min/loop-6/m10/data/<r|b>-full.zip, written by method_search/clevr_data.py pack-labelled from the
renders loop-6/m7/s2/renders/<set>/images/<set>_<i:06d>.png, i < 5,000, sets r1 to r3 or b1 to b3: zip picture j is set
<c>{j // 5000 + 1}, render j % 5000, squashed from 320 by 240 to 64 by 64 with Lanczos). Each picture's object masks are the A-04
rebuild, loop-6/m7/s2/lone-masks/<set>/masks/<set>_<i:06d>.npz (investigation/a04_lone_masks.py replayed every scene, 5,000 of 5,000
per set matched the saved scene file; each mask is the object's visible share of each 64 by 64 cell of the same full frame, so it
lines up with the squashed picture). The `data` subcommand reads both into one cache and checks the pairing.
Held out from the adapter for stage 1: every 30th picture of the 15,000 (zip index j with j % 30 == 0), 500 per colour (167, 167
and 166 from the three counts). The expert itself was trained on all 15,000.

Loss. EDM2's own denoising loss with the expert's preset, as paper1_interaction.py reads it: sigma = exp(-0.8 + 1.6 n), weight
lambda(sigma) = (sigma^2 + 0.25) / (0.5 sigma)^2, loss lambda / exp(u(sigma)) (D - x0)^2 + u(sigma), averaged over every element,
with u the expert's own learned uncertainty (its logvar head, frozen with the rest of the expert; no new uncertainty weights). Plus
ATT_WEIGHT times the attention-mask loss: for each picture, the k on-token maps and the k object masks (mask values are covered
shares on 0 to 1) are paired by Hungarian matching (scipy linear_sum_assignment on the cost 1 - soft Dice, recomputed every batch),
and the loss is the mean of 1 - soft Dice over the matched pairs of the batch; soft Dice(m, g) = 2 sum(m g) / (sum m + sum g).
The attention loss is applied at every sampled noise level. Adam on the adapter only, learning rate 5e-5, betas (0.9, 0.99),
constant, gradient-norm clipping at 1.0 over the adapter, an update skipped (no weight moves, counted in skipped.jsonl) when its loss
or gradient norm is not finite, batch 64, seed 0. (CT7 revision 1: the first trainings at 2e-4 without clipping degraded after
update 5,000 and red's loss went non-finite at update 29,512; their folders paper1-p1ce-adapter-<colour> are kept.) The attention weight is chosen on a small check run (`pick`): runs of
CHECK_UPDATES updates at each of CHECK_WEIGHTS; the rule, fixed before the runs: the weight with the highest held-out IoU (mean
over sampler steps 10, 15 and 20) among those whose held-out denoising loss is at most 1 percent above the bare expert's; if none
qualifies, the smallest weight.

Held-out reads (validation in training, and stage 1's IoU). Denoising: lambda (D - x0)^2 (no uncertainty term) on the 500 held-out
pictures at VAL_DRAWS fixed noise draws each. IoU: at a sampler step's sigma (paper1_sample.sigmas, the 32-step Heun schedule), each
held-out picture noised once (its own fixed draw), token maps taken, a map pixel is on when its value is above 0.5 and a mask pixel
when the covered share is at least 0.5 (128 of 255), the k on-token maps matched to the k masks by Hungarian matching on IoU, and
the IoU averaged over the matched pairs of all pictures. Stage 1's headline is the mean of that over sampler steps 10 to 20 (sigma
10.5 to 0.68, the steps P1-cc's swap acts on); every step 0 to 31 is reported.

Stage 1 counts: the adapted expert alone at count k on the 626 touching evaluation seeds of paper1-first-lone-red/split.json (134,
236 and 256 at counts 1, 2, 3), drawn exactly as the lone pictures paper1-first-lone-<colour> were (EDM2's per-seed starting noise
at sigma 80, the 32-step Heun sampler, the one-hot count label, batch 128) with the adapter told k; counts right when the learned
counter (paper1-p1ai-counter/counter.pt, paper1_best_sampler.LearnedCounter) reads the expert's own colour at k. The bare expert's
stored pictures are read by the same code beside it (red 597, blue 596 of 626 recorded in paper1-p1bb-read/learned-read-extra.json).

Subcommands (outputs under /datasets/mmolefe/poe_repair_min/paper1/<run>):
  data     --colour c: the zip and masks into <run>/data.pt, with the pairing checks in data.json
  check    --colour c --data <data.pt>: identity at zero initialisation (denoiser outputs and whole samples, bit for bit) and one
           update moving only adapter weights; checks.json
  train    --colour c --data <data.pt> --updates N | --budget-hours H: the training, resumable (--resume continues from state.pt);
           with --budget-hours the update count is set after MEASURE_UPDATES updates from the measured seconds per update (plan.json)
  compare  --a <run> --b <run>: a straight run against a stopped-and-resumed one (draws, losses, weights); compare.json
  pick     --checks w=<run>,...: the attention weight by the rule above; weight.json
  stage1   --colour c --data <data.pt> --adapter <adapter-final.pt>: the samples, the learned counter's read beside the bare expert's,
           the held-out IoU per step; stage1.json, iou.json, a token-map sheet
"""
import argparse
import json
import math
import os
import sys
import time
import zipfile
import io
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")   # deterministic cuBLAS, so a resumed run repeats the straight one

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paper1_sample as ps  # noqa: E402

DEV = ps.DEV
P = ps.PAPER1_ROOT
TRAIN_JSON = P / "paper1-methodA-joint4-w192-u48k-centre" / "train.json"
ZIPS = {"red": Path("/datasets/mmolefe/poe_repair_min/loop-6/m10/data/r-full.zip"),
        "blue": Path("/datasets/mmolefe/poe_repair_min/loop-6/m10/data/b-full.zip")}
RENDERS = Path("/datasets/mmolefe/poe_repair_min/loop-6/m7/s2/renders")
MASKS = Path("/datasets/mmolefe/poe_repair_min/loop-6/m7/s2/lone-masks")
PER_SET = 5000
SPLIT = P / "paper1-first-lone-red" / "split.json"
MEAN_EMPTY = P / "paper1-first-lone-red" / "mean-empty.pt"
COUNTER = P / "paper1-p1ai-counter" / "counter.pt"
BARE = {"red": P / "paper1-first-lone-red", "blue": P / "paper1-first-lone-blue"}
BARE_RECORDED = {"red": 597, "blue": 596}   # paper1-p1bb-read/learned-read-extra.json, "current xs"

TOKENS = 3                  # object tokens; token i is on for i <= k
TOKEN_DIM = 256
HEADS = 4
RESOLUTIONS = (16, 8)
HELD_EVERY = 30             # zip index j % 30 == 0 is held out: 500 of 15,000
P_MEAN, P_STD, SIGMA_DATA = -0.8, 1.6, 0.5   # edm2-img64-xs preset (paper1_interaction.py's LOSS_SOURCE)
LR, BETAS, BATCH, SEED = 5e-5, (0.9, 0.99), 64, 0   # CT7 revision 1 (supervisor, 2026-12-04): 2e-4 diverged (red NaN at 29,512)
CLIP = 1.0                  # gradient-norm clipping over the adapter's parameters
MAX_SKIP_RUN = 50           # stop when this many updates in a row are skipped as non-finite
VAL_DRAWS, VAL_SEED = 2, 12345
IOU_SEED = 777
VAL_STEPS = (10, 15, 20)    # sampler steps the training-time IoU is read at
HEADLINE_STEPS = tuple(range(10, 21))
MAP_ON, MASK_ON = 0.5, 128
CHECK_WEIGHTS = (0.1, 1.0, 10.0)
CHECK_UPDATES = 1500
CHECK_LOSS_MARGIN = 0.01    # the pick rule: held-out denoising loss at most 1 percent above the bare expert's
MEASURE_UPDATES = 200       # --budget-hours: seconds per update measured over updates 21 to 200
WANDB_ENTITY, WANDB_PROJECT = "prime_lab", "poe-repair-animals-compose"


def deterministic():
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def expert_path(colour):
    """The expert pickle, checked against the train.json the brief names (settings red_net, blue_net)."""
    named = json.loads(TRAIN_JSON.read_text())["settings"][f"{colour}_net"]
    ours = str({"red": ps.RED_NET, "blue": ps.BLUE_NET}[colour])
    if named != ours:
        raise SystemExit(f"{TRAIN_JSON} names {named} for {colour}, paper1_sample has {ours}")
    return named


def load_expert(colour, edm2=ps.EDM2_DIR):
    ps.use_edm2(edm2)
    net, encoder = ps.load_net(expert_path(colour))
    return net, encoder


def write_json(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1) + "\n")
    os.replace(tmp, path)


def append_jsonl(path, rec):
    with open(path, "a") as f:
        f.write(json.dumps(rec) + "\n")


# ---------------------------------------------------------------------------------------------------------------------------------------
# Data


def cmd_data(a):
    folder = ps.run_dir(a)
    c = a.colour[0]
    zpath = ZIPS[a.colour]
    with zipfile.ZipFile(zpath) as z:
        labels = json.loads(z.read("dataset.json"))["labels"]
        n = len(labels)
        if n != 3 * PER_SET:
            raise SystemExit(f"{zpath}: {n} pictures, expected {3 * PER_SET}")
        images = np.zeros((n, 64, 64, 3), np.uint8)
        for j, (name, label) in enumerate(labels):
            if name != f"{j // 1000:05d}/img{j:08d}.png" or label != j // PER_SET:
                raise SystemExit(f"{zpath}: entry {j} is {name} label {label}")
            images[j] = np.asarray(Image.open(io.BytesIO(z.read(name))).convert("RGB"))
    masks = np.zeros((n, TOKENS, 64, 64), np.uint8)
    counts = np.zeros(n, np.int64)
    stems = []
    empty_masks = 0
    for j in range(n):
        k, i = j // PER_SET + 1, j % PER_SET
        stem = f"{c}{k}_{i:06d}"
        m = np.load(MASKS / f"{c}{k}" / "masks" / f"{stem}.npz")["masks"]
        if m.shape != (k, 64, 64):
            raise SystemExit(f"{stem}: mask shape {m.shape}, expected ({k}, 64, 64)")
        masks[j, :k] = m
        counts[j] = k
        stems.append(stem)
        empty_masks += int(((m >= MASK_ON).reshape(k, -1).sum(1) == 0).sum())
    # pairing check 1: zip picture j is the Lanczos squash of render <c>{k}_{i}, on 60 spread indices
    import importlib.util
    spec = importlib.util.spec_from_file_location("clevr_data", HERE.parent / "method_search" / "clevr_data.py")
    cd = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cd)
    probe = list(range(0, n, n // 60))[:60]
    same = 0
    for j in probe:
        k, i = j // PER_SET + 1, j % PER_SET
        sq = np.uint8(np.rint(cd.to_64(RENDERS / f"{c}{k}" / "images" / f"{c}{k}_{i:06d}.png") * 255))
        same += int(np.array_equal(sq, images[j]))
    # pairing check 2: mask pixels (share >= 0.5) that differ from the mean empty scene by more than 0.1 on some channel
    empty = ps.load_mean_empty(MEAN_EMPTY).float()
    pics = torch.from_numpy(images).float() / 255
    fg = (pics - empty).abs().amax(-1) > 0.1
    on = torch.from_numpy(masks >= MASK_ON).any(1)
    inside = float((fg & on).sum() / on.sum())
    outside = float((fg & ~on).sum() / (~on).sum())
    held = np.arange(n) % HELD_EVERY == 0
    torch.save({"images": torch.from_numpy(images), "masks": torch.from_numpy(masks), "counts": torch.from_numpy(counts),
                "stems": stems, "held": torch.from_numpy(held), "colour": a.colour, "zip": str(zpath)}, folder / "data.pt")
    out = {"colour": a.colour, "zip": str(zpath), "pictures": n, "per_count": {k: int((counts == k).sum()) for k in (1, 2, 3)},
           "held_out": int(held.sum()), "held_out_per_count": {k: int((held & (counts == k)).sum()) for k in (1, 2, 3)},
           "train": int((~held).sum()), "zip_equals_squashed_render": f"{same} of {len(probe)}",
           "objects_with_no_mask_pixel_at_half_share": empty_masks,
           "mask_pixels_that_are_foreground": round(inside, 4), "non_mask_pixels_that_are_foreground": round(outside, 4),
           "foreground_rule": "differs from paper1-first-lone-red/mean-empty.pt by more than 0.1 on some channel (0 to 1 scale)"}
    write_json(folder / "data.json", out)
    print(json.dumps(out, indent=1), flush=True)
    if same != len(probe):
        raise SystemExit("zip pictures do not match their renders")


def load_data(path):
    d = torch.load(path, map_location="cpu")
    return d


# ---------------------------------------------------------------------------------------------------------------------------------------
# The adapter


def interp_matrix(r, size=64):
    """(size, r) matrix U with U @ m @ U.T equal to torch's bilinear upsampling of an r by r map to size (align_corners False)."""
    eye = torch.eye(r, dtype=torch.float64)[:, None, :, None]                      # r one-hot columns as (r, 1, r, 1)
    up = F.interpolate(eye.expand(r, 1, r, 1).contiguous(), size=(size, 1), mode="bilinear", align_corners=False)
    return up[:, 0, :, 0].T.float()                                                  # (size, r)


class CrossAttn(nn.Module):
    def __init__(self, channels, dim=TOKEN_DIM, heads=HEADS):
        super().__init__()
        self.heads, self.dh = heads, dim // heads
        self.q = nn.Linear(channels, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.out = nn.Linear(dim, channels)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x, tokens, keep):
        """x (n, C, h, w) in the block's dtype; tokens (T + 1, dim); keep (n, T + 1) bool. Returns x + added term, and the attention
        (n, heads, h w, T + 1)."""
        n, C, h, w = x.shape
        f = x.float().flatten(2).transpose(1, 2)                                     # (n, hw, C)
        f = f / (f.pow(2).mean(-1, keepdim=True) + 1e-4).sqrt()
        q = self.q(f).view(n, h * w, self.heads, self.dh).transpose(1, 2)           # (n, H, hw, dh)
        k = self.k(tokens).view(-1, self.heads, self.dh).permute(1, 0, 2)           # (H, T+1, dh)
        v = self.v(tokens).view(-1, self.heads, self.dh).permute(1, 0, 2)
        logits = torch.einsum("nhqd,htd->nhqt", q, k) / math.sqrt(self.dh)
        logits = logits.masked_fill(~keep[:, None, None, :], float("-inf"))
        att = logits.softmax(-1)
        y = torch.einsum("nhqt,htd->nhqd", att, v).transpose(1, 2).reshape(n, h * w, -1)
        y = self.out(y).transpose(1, 2).reshape(n, C, h, w)
        return x + y.to(x.dtype), att


def adapted_layers(net):
    """The blocks after which a layer sits: every block with self-attention at 16 by 16 or 8 by 8, encoder then decoder order."""
    out = []
    for part in ("enc", "dec"):
        for name, block in getattr(net.unet, part).items():
            res = int(name.split("x")[0])
            if res in RESOLUTIONS and getattr(block, "num_heads", 0) > 0:
                out.append((f"{part}.{name}", block.out_channels, res))
    return out


class TokenAdapter(nn.Module):
    def __init__(self, layers):
        super().__init__()
        self.spec = [list(x) for x in layers]
        self.tokens = nn.Parameter(torch.randn(TOKENS + 1, TOKEN_DIM))             # rows 0..T-1 object tokens, row T background
        self.layers = nn.ModuleDict({name.replace(".", "_"): CrossAttn(c) for name, c, _ in layers})
        for r in set(r for _, _, r in layers):
            self.register_buffer(f"up{r}", interp_matrix(r), persistent=False)


class Adapted:
    """The frozen expert with the adapter hooked after its blocks. Call it as the expert is called, with the count k (an int or an
    (n,) tensor of 1 to 3) in place of the one-hot label: D, or (D, logvar) with return_logvar. After a call with record True,
    self.maps() gives the token maps of that call. enabled False runs the bare expert (hooks pass the output through untouched)."""

    def __init__(self, net, adapter):
        self.net, self.adapter = net, adapter
        self.enabled, self.record, self.measure = True, False, False
        self.keep, self.atts, self.sizes = None, [], {}
        self.handles = []
        blocks = {"enc": net.unet.enc, "dec": net.unet.dec}
        for name, _, res in adapter.spec:
            part, block = name.split(".")
            self.handles.append(blocks[part][block].register_forward_hook(self._hook(name.replace(".", "_"), res)))

    def _hook(self, key, res):
        def hook(module, inputs, output):
            if not self.enabled:
                return None
            y, att = self.adapter.layers[key](output, self.adapter.tokens, self.keep)
            if self.record:
                self.atts.append((res, att))
            if self.measure:   # root mean square of the added term and of the block's own output, for the log
                with torch.no_grad():
                    self.sizes[key] = ((y.float() - output.float()).pow(2).mean().sqrt(), output.float().pow(2).mean().sqrt())
            return y
        return hook

    def keep_mask(self, k, n):
        k = torch.as_tensor(k, device=DEV).long().reshape(-1).expand(n)
        idx = torch.arange(TOKENS + 1, device=DEV)
        return (idx[None, :] < k[:, None]) | (idx[None, :] == TOKENS)

    def __call__(self, x, sigma, k, return_logvar=False, record=False):
        n = x.shape[0]
        k = torch.as_tensor(k, device=DEV).long().reshape(-1).expand(n)
        self.keep = self.keep_mask(k, n)
        self.record, self.atts = record, []
        labels = F.one_hot(k - 1, 3).float()
        return self.net(x, sigma.expand(n) if sigma.dim() == 0 else sigma, labels, return_logvar=return_logvar)

    def maps(self):
        """(n, T + 1, 64, 64): per token, the attention averaged over heads, each layer upsampled to 64 by 64, averaged over layers.
        Rows 0..T-1 are the object tokens, row T the background token."""
        total = 0
        for res, att in self.atts:
            m = att.mean(1).transpose(1, 2).reshape(att.shape[0], -1, res, res)     # (n, T+1, r, r)
            U = getattr(self.adapter, f"up{res}")
            total = total + torch.einsum("ir,ntrs,js->ntij", U, m, U)
        return total / len(self.atts)


def new_adapted(net, seed=SEED):
    torch.manual_seed(seed)
    adapter = TokenAdapter(adapted_layers(net)).to(DEV)
    return Adapted(net, adapter)


def load_adapted(colour, checkpoint, edm2=ps.EDM2_DIR):
    """The frozen expert of `colour` with the adapter from `checkpoint` (adapter-final.pt or state.pt); returns (adapted, encoder).
    For stage 2: token_maps(adapted, x, sigma, k) gives the maps."""
    net, encoder = load_expert(colour, edm2)
    ck = torch.load(checkpoint, map_location="cpu")
    adapter = TokenAdapter([tuple(x) for x in ck["spec"]]).to(DEV)
    adapter.load_state_dict(ck["adapter"])
    adapter.eval().requires_grad_(False)
    return Adapted(net, adapter), encoder


@torch.no_grad()
def token_maps(adapted, x, sigma, k):
    """Per-token attention maps at (x, sigma, k): returns (D, maps) with D the adapted expert's denoised picture (n, 3, 64, 64) and
    maps (n, TOKENS, 64, 64), token i's map in row i - 1 (rows for tokens above k are zero). x on the EDM2 scale at noise sigma (a
    scalar tensor or (n,)); k an int or (n,) tensor of 1 to 3."""
    d = adapted(x, torch.as_tensor(sigma, device=DEV, dtype=torch.float32), k, record=True)
    m = adapted.maps()[:, :TOKENS]
    adapted.record, adapted.atts = False, []
    return d, m


# ---------------------------------------------------------------------------------------------------------------------------------------
# Losses and reads


def lam(sigma):
    return (sigma ** 2 + SIGMA_DATA ** 2) / (sigma * SIGMA_DATA) ** 2


def soft_dice(maps, masks):
    """(n, T, T) soft Dice of every token map (rows) against every mask (columns)."""
    inter = torch.einsum("nihw,njhw->nij", maps, masks)
    return 2 * inter / (maps.sum((2, 3))[:, :, None] + masks.sum((2, 3))[:, None, :] + 1e-6)


def hungarian(score, counts, maximise=True):
    """Per picture, the matching of its k on-tokens to its k objects that maximises (or minimises) the summed score; returns (n, T)
    long tensor: the object matched to each token (-1 for tokens above k)."""
    from scipy.optimize import linear_sum_assignment
    s = score.detach().float().cpu().numpy()
    out = np.full((s.shape[0], TOKENS), -1, np.int64)
    for i, k in enumerate(counts.tolist()):
        r, c = linear_sum_assignment(s[i, :k, :k], maximize=maximise)
        out[i, r] = c
    return torch.from_numpy(out)


def attention_loss(maps, masks, counts):
    dice = soft_dice(maps, masks)
    match = hungarian(1 - dice, counts, maximise=False).to(maps.device)
    valid = match >= 0
    picked = dice.gather(2, match.clamp(min=0)[:, :, None])[:, :, 0]
    return (1 - picked)[valid].mean(), float(picked[valid].mean())


def iou_matrix(maps, masks):
    a = (maps > MAP_ON).float()
    b = masks
    inter = torch.einsum("nihw,njhw->nij", a, b)
    union = a.sum((2, 3))[:, :, None] + b.sum((2, 3))[:, None, :] - inter
    return inter / union.clamp(min=1)


def batch_tensors(data, idx, encoder):
    imgs = data["images"][idx].to(DEV).permute(0, 3, 1, 2)
    x0 = encoder.encode_latents(imgs)
    masks = data["masks"][idx].to(DEV).float() / 255
    counts = data["counts"][idx].to(DEV)
    return x0, masks, counts


@torch.no_grad()
def held_out_read(adapted, encoder, data, steps, val_draws=VAL_DRAWS, batch=125, per_count=False):
    """Held-out denoising loss (lambda (D - x0)^2, VAL_DRAWS fixed draws per picture) and IoU / soft Dice per sampler step."""
    held = torch.nonzero(data["held"]).flatten()
    t = ps.sigmas()
    g = torch.Generator().manual_seed(VAL_SEED)
    sig = (torch.randn(len(held), val_draws, generator=g) * P_STD + P_MEAN).exp()
    noise = torch.randn(len(held), val_draws, 3, 64, 64, generator=g)
    total, count = 0.0, 0
    for s in range(0, len(held), batch):
        idx = held[s:s + batch]
        x0, _, counts = batch_tensors(data, idx, encoder)
        for d in range(val_draws):
            sg = sig[s:s + batch, d].to(DEV)
            xt = x0 + sg.view(-1, 1, 1, 1) * noise[s:s + batch, d].to(DEV)
            D = adapted(xt, sg, counts)
            total += float((lam(sg.view(-1, 1, 1, 1)) * (D - x0) ** 2).mean((1, 2, 3)).sum())
            count += len(idx)
    out = {"denoising_loss": total / count, "iou": {}, "soft_dice": {}}
    if per_count:
        out["iou_per_count"] = {}
    for step in steps:
        gs = torch.Generator().manual_seed(IOU_SEED + step)
        eps = torch.randn(len(held), 3, 64, 64, generator=gs)
        ious, dices, ks = [], [], []
        for s in range(0, len(held), batch):
            idx = held[s:s + batch]
            x0, masks, counts = batch_tensors(data, idx, encoder)
            xt = x0 + t[step] * eps[s:s + batch].to(DEV)
            _, maps = token_maps(adapted, xt, t[step], counts)
            iou = iou_matrix(maps, (masks >= MASK_ON / 255 - 1e-6).float())
            match = hungarian(iou, counts, maximise=True).to(DEV)
            valid = match >= 0
            ious.append(iou.gather(2, match.clamp(min=0)[:, :, None])[:, :, 0][valid].cpu())
            dice = soft_dice(maps, masks)
            m2 = hungarian(dice, counts, maximise=True).to(DEV)
            dices.append(dice.gather(2, m2.clamp(min=0)[:, :, None])[:, :, 0][m2 >= 0].cpu())
            ks.append(counts[:, None].expand(-1, TOKENS)[valid].cpu())
        iou_all, k_all = torch.cat(ious), torch.cat(ks)
        out["iou"][step] = round(float(iou_all.mean()), 4)
        out["soft_dice"][step] = round(float(torch.cat(dices).mean()), 4)
        if per_count:
            out["iou_per_count"][step] = {k: round(float(iou_all[k_all == k].mean()), 4) for k in (1, 2, 3)}
    out["iou_mean"] = round(float(np.mean([out["iou"][s] for s in steps])), 4)
    return out


# ---------------------------------------------------------------------------------------------------------------------------------------
# Training


def train_step(adapted, opt, data, train_idx, encoder, gen, att_weight, measure=False):
    """One update: the loss, gradients clipped to norm CLIP over the adapter, and the step skipped (no weight moves) when the loss or
    the gradient norm is not finite. measure True adds each adapter's added-term size to the record."""
    j = train_idx[torch.randint(len(train_idx), (BATCH,), generator=gen)]
    sig = (torch.randn(BATCH, generator=gen) * P_STD + P_MEAN).exp()
    noise = torch.randn(BATCH, 3, 64, 64, generator=gen)
    x0, masks, counts = batch_tensors(data, j, encoder)
    sg = sig.to(DEV)
    s4 = sg.view(-1, 1, 1, 1)
    xt = x0 + s4 * noise.to(DEV)
    adapted.measure, adapted.sizes = measure, {}
    D, logvar = adapted(xt, sg, counts, return_logvar=True, record=True)
    adapted.measure = False
    maps = adapted.maps()[:, :TOKENS]
    adapted.record, adapted.atts = False, []
    denoise = ((lam(s4) / logvar.exp()) * (D - x0) ** 2 + logvar).mean()
    att, dice = attention_loss(maps, masks, counts)
    loss = denoise + att_weight * att
    opt.zero_grad(set_to_none=True)
    skipped = not math.isfinite(float(loss))
    norm = float("nan")
    if not skipped:
        loss.backward()
        norm = float(torch.nn.utils.clip_grad_norm_(adapted.adapter.parameters(), CLIP))
        skipped = not math.isfinite(norm)
        if skipped:
            opt.zero_grad(set_to_none=True)
        else:
            opt.step()
    rec = {"loss": float(loss), "denoise": float(denoise), "attention": float(att), "dice": dice,
           "grad_norm": norm, "skipped": skipped, "draw": int(j[:4].sum())}
    if measure:
        rec["added_rms"] = {k: round(float(a), 5) for k, (a, _) in adapted.sizes.items()}
        rec["block_rms"] = {k: round(float(b), 4) for k, (_, b) in adapted.sizes.items()}
        rec["added_rms_max"] = max(rec["added_rms"].values())
    return rec


def save_state(path, adapted, opt, gen, state):
    tmp = Path(str(path) + ".tmp")
    torch.save({"adapter": adapted.adapter.state_dict(), "spec": adapted.adapter.spec, "opt": opt.state_dict(),
                "gen": gen.get_state(), "state": state}, tmp)
    os.replace(tmp, path)


def wandb_start(a, settings, state):
    if not a.wandb:
        return None
    try:
        import wandb
        labels = {"name": a.wandb_title or a.run, "group": a.wandb_group, "notes": a.wandb_notes,
                  "tags": [t for t in (a.wandb_tags or "").split(",") if t] + [f"code:{a.run}"]}
        if state.get("wandb_id"):
            labels.update(id=state["wandb_id"], resume="allow")
        wb = wandb.init(entity=WANDB_ENTITY, project=WANDB_PROJECT, job_type="paper1-token-adapter", config=settings, **labels)
        state["wandb_id"] = wb.id
        return wb
    except Exception as error:  # noqa: BLE001
        print(json.dumps({"wandb": f"not logging: {error}"}), flush=True)
        return None


def cmd_train(a):
    deterministic()
    folder = ps.run_dir(a)
    net, encoder = load_expert(a.colour, a.edm2)
    data = load_data(a.data)
    if data["colour"] != a.colour:
        raise SystemExit(f"{a.data} holds the {data['colour']} expert's data, not {a.colour}'s")
    train_idx = torch.nonzero(~data["held"]).flatten()
    adapted = new_adapted(net)
    params = list(adapted.adapter.parameters())
    opt = torch.optim.Adam(params, lr=LR, betas=BETAS)
    gen = torch.Generator().manual_seed(SEED)
    att_weight = a.att_weight
    if a.att_weight_from:
        att_weight = json.loads(Path(a.att_weight_from).read_text())["weight"]
    settings = {"colour": a.colour, "expert": expert_path(a.colour), "data": str(a.data), "train_pictures": len(train_idx),
                "held_out_pictures": int(data["held"].sum()), "tokens": TOKENS, "token_dim": TOKEN_DIM, "heads": HEADS,
                "layers": adapted.adapter.spec, "adapter_weights": sum(p.numel() for p in params),
                "batch": BATCH, "lr": LR, "clip": CLIP, "revision": "CT7 revision 1: stable optimiser", "betas": BETAS, "seed": SEED, "att_weight": att_weight, "P_mean": P_MEAN,
                "P_std": P_STD, "sigma_data": SIGMA_DATA, "uncertainty": "the expert's own logvar head, frozen",
                "updates_asked": a.updates, "budget_hours": a.budget_hours, "commit": os.popen(
                    f"git -C {HERE} rev-parse --short HEAD").read().strip()}
    state = {"update": 0, "seconds": 0.0, "updates": a.updates, "plan": None, "validation": [], "wandb_id": None,
             "step_seconds": []}
    ckpt = folder / "state.pt"
    if a.resume and ckpt.exists():
        ck = torch.load(ckpt, map_location="cpu")
        adapted.adapter.load_state_dict(ck["adapter"])
        opt.load_state_dict(ck["opt"])
        gen.set_state(ck["gen"])
        state = ck["state"]
        print(json.dumps({"resumed_at": state["update"], "updates": state["updates"]}), flush=True)
    wb = wandb_start(a, settings, state)
    total = state["updates"]
    stop_at = a.stop_at or None
    if state["update"] == 0 and a.val_every:
        t0 = time.time()
        v = held_out_read(adapted, encoder, data, VAL_STEPS)
        v.update(update=0, seconds=round(time.time() - t0, 1))
        state["validation"].append(v)
        append_jsonl(folder / "validation.jsonl", v)
        print(json.dumps(v), flush=True)
    begin = time.time()
    seconds_at_start = state["seconds"]
    while total is None or state["update"] < total:
        if stop_at and state["update"] >= stop_at:
            break
        t0 = time.time()
        u_next = state["update"] + 1
        rec = train_step(adapted, opt, data, train_idx, encoder, gen, att_weight,
                         measure=(u_next % a.log_every == 0 or u_next <= 1))
        dt = time.time() - t0
        state["update"] += 1
        u = state["update"]
        rec.update(update=u, seconds=round(dt, 4))
        if rec["skipped"]:
            state["skipped"] = state.get("skipped", 0) + 1
            state["skip_run"] = state.get("skip_run", 0) + 1
            state.setdefault("skipped_at", []).append(u)
            append_jsonl(folder / "skipped.jsonl", rec)
            if state["skip_run"] >= MAX_SKIP_RUN:
                save_state(ckpt, adapted, opt, gen, state)
                raise SystemExit(f"{MAX_SKIP_RUN} non-finite updates in a row, ending at update {u}: {rec}")
        else:
            state["skip_run"] = 0
        rec["skipped_so_far"] = state.get("skipped", 0)
        if u <= MEASURE_UPDATES:
            state["step_seconds"].append(dt)
        if u % a.log_every == 0 or u <= 1:
            append_jsonl(folder / "updates.jsonl", rec)
            if wb is not None:
                extra = {"train/added_rms_max": rec["added_rms_max"]} if "added_rms_max" in rec else {}
                wb.log({**{f"train/{x}": rec[x] for x in ("loss", "denoise", "attention", "dice", "grad_norm", "skipped_so_far")},
                        **extra}, step=u)
        if total is None and u == MEASURE_UPDATES:
            per = float(np.mean(state["step_seconds"][20:]))
            val = state["validation"][0]["seconds"] if state["validation"] else 0.0
            per_all = per + (val / a.val_every if a.val_every else 0) + 3.0 / a.ckpt_every
            usable = a.budget_hours * 3600 - 600
            total = int(usable / per_all // 1000 * 1000)
            state["updates"] = total
            state["plan"] = {"updates": total, "seconds_per_update": round(per, 4), "seconds_per_update_all_in": round(per_all, 4),
                             "rule": f"the largest multiple of 1,000 updates that fits {a.budget_hours} GPU-hours less 600 s, at the "
                                     f"seconds per update measured over updates 21 to {MEASURE_UPDATES} on this card plus "
                                     "validation and checkpoints per update", "device": ps.device_name(),
                             "projected_gpu_hours": round((600 + total * per_all) / 3600, 2)}
            write_json(folder / "plan.json", state["plan"])
            print(json.dumps(state["plan"]), flush=True)
        if a.val_every and u % a.val_every == 0:
            t1 = time.time()
            v = held_out_read(adapted, encoder, data, VAL_STEPS)
            v.update(update=u, seconds=round(time.time() - t1, 1))
            state["validation"].append(v)
            append_jsonl(folder / "validation.jsonl", v)
            print(json.dumps(v), flush=True)
            if wb is not None:
                wb.log({"val/denoising_loss": v["denoising_loss"], "val/iou_mean": v["iou_mean"],
                        **{f"val/iou_step{s}": v["iou"][s] for s in VAL_STEPS}}, step=u)
        state["seconds"] = seconds_at_start + time.time() - begin
        if u % a.ckpt_every == 0:
            save_state(ckpt, adapted, opt, gen, state)
            print(json.dumps({"update": u, "loss": rec["loss"], "attention": rec["attention"], "hours": round(state["seconds"] / 3600, 3)}),
                  flush=True)
        if a.gpu_hours_stop and state["seconds"] > a.gpu_hours_stop * 3600:
            print(json.dumps({"stopped": "gpu-hours stop", "update": u}), flush=True)
            break
    save_state(ckpt, adapted, opt, gen, state)
    finished = total is not None and state["update"] >= total
    if finished or a.stop_at is None:
        torch.save({"adapter": adapted.adapter.state_dict(), "spec": adapted.adapter.spec, "settings": settings,
                    "update": state["update"]}, folder / "adapter-final.pt")
        final = state["validation"][-1] if state["validation"] and state["validation"][-1]["update"] == state["update"] else None
        if final is None and a.val_every:
            final = held_out_read(adapted, encoder, data, VAL_STEPS)
            final.update(update=state["update"])
            state["validation"].append(final)
            append_jsonl(folder / "validation.jsonl", final)
        write_json(folder / "train.json", {"updates": state["update"], "updates_planned": total, "finished": finished,
                                           "skipped_updates": state.get("skipped", 0),
                                           "gpu_hours": round(state["seconds"] / 3600, 3), "plan": state["plan"],
                                           "validation_at_0": state["validation"][0] if state["validation"] else None,
                                           "final_validation": final, "settings": settings, "device": ps.device_name(),
                                           "wandb_run": wb.url if wb is not None else None})
    if wb is not None:
        wb.finish()


# ---------------------------------------------------------------------------------------------------------------------------------------
# Checks


@torch.no_grad()
def identity_check(adapted, encoder):
    """Zero-initialised adapter against the bare expert: denoiser output and logvar at every sampler sigma, counts 1 to 3, 16 random
    pictures each; then whole 32-step samples from 8 seeds per count. Bit for bit."""
    t = ps.sigmas()
    g = torch.Generator().manual_seed(4242)
    worst, calls, unequal = 0.0, 0, 0
    for step in range(32):
        for k in (1, 2, 3):
            x = (torch.randn(16, 3, 64, 64, generator=g) * float(t[step])).to(DEV)
            adapted.enabled = False
            d0, l0 = adapted(x, t[step], k, return_logvar=True)
            adapted.enabled = True
            d1, l1 = adapted(x, t[step], k, return_logvar=True)
            calls += 1
            unequal += int(not (torch.equal(d0, d1) and torch.equal(l0, l1)))
            worst = max(worst, float((d0 - d1).abs().max()))
    samples_equal = 0
    seeds = list(range(20000, 20008))
    for k in (1, 2, 3):
        outs = []
        for enabled in (False, True):
            adapted.enabled = enabled
            x, _ = ps.starting_noise(seeds)
            x = ps.heun(lambda z, s, step, second: adapted(z, s, k), x, t)
            outs.append(ps.to_uint8(encoder, x))
        samples_equal += int(np.array_equal(outs[0], outs[1]))
    adapted.enabled = True
    return {"denoiser_calls": calls, "calls_not_bit_equal": unequal, "max_abs_difference": worst,
            "sample_sets_bit_equal": f"{samples_equal} of 3 (8 seeds each, counts 1 to 3)",
            "pass": unequal == 0 and samples_equal == 3}


def cmd_check(a):
    deterministic()
    folder = ps.run_dir(a)
    net, encoder = load_expert(a.colour, a.edm2)
    data = load_data(a.data)
    adapted = new_adapted(net)
    out = {"colour": a.colour, "expert": expert_path(a.colour), "layers": adapted.adapter.spec,
           "adapter_weights": sum(p.numel() for p in adapted.adapter.parameters()),
           "expert_weights": sum(p.numel() for p in net.parameters()),
           "expert_trainable_weights": sum(p.numel() for p in net.parameters() if p.requires_grad),
           "expert_in_eval_mode": not any(m.training for m in net.modules())}
    out["identity"] = identity_check(adapted, encoder)
    print(json.dumps(out["identity"]), flush=True)
    before_net = {k: v.detach().clone() for k, v in net.state_dict().items()}
    before_ad = {k: v.detach().clone() for k, v in adapted.adapter.state_dict().items()}
    opt = torch.optim.Adam(adapted.adapter.parameters(), lr=LR, betas=BETAS)
    gen = torch.Generator().manual_seed(SEED)
    train_idx = torch.nonzero(~data["held"]).flatten()
    torch.cuda.reset_peak_memory_stats() if torch.cuda.is_available() else None
    rec = train_step(adapted, opt, data, train_idx, encoder, gen, a.att_weight)
    after_net, after_ad = net.state_dict(), adapted.adapter.state_dict()
    net_changed = [k for k in before_net if not torch.equal(before_net[k], after_net[k])]
    ad_changed = [k for k in before_ad if not torch.equal(before_ad[k], after_ad[k])]
    ad_same = [k for k in before_ad if k not in ad_changed]
    out["one_update"] = {"loss": rec, "expert_tensors": len(before_net), "expert_tensors_changed": net_changed,
                         "adapter_tensors": len(before_ad), "adapter_tensors_changed": len(ad_changed),
                         "adapter_tensors_unchanged": ad_same,
                         "note": "the value maps get no gradient on the first update because every output map starts at zero",
                         "peak_memory_gib": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2) if torch.cuda.is_available() else None,
                         "pass": not net_changed and len(ad_changed) > 0 and all(".v." in k for k in ad_same)}
    out["pass"] = out["identity"]["pass"] and out["one_update"]["pass"] and out["expert_trainable_weights"] == 0 \
        and out["expert_in_eval_mode"]
    out["device"] = ps.device_name()
    write_json(folder / "checks.json", out)
    print(json.dumps(out, indent=1), flush=True)
    if not out["pass"]:
        raise SystemExit("checks failed")


def cmd_compare(a):
    folder = ps.run_dir(a)
    A, B = P / a.a, P / a.b
    la = [json.loads(x) for x in (A / "updates.jsonl").read_text().splitlines() if x]
    lb = [json.loads(x) for x in (B / "updates.jsonl").read_text().splitlines() if x]
    wa = torch.load(A / "adapter-final.pt", map_location="cpu")
    wb = torch.load(B / "adapter-final.pt", map_location="cpu")
    wdiff = max(float((wa["adapter"][k].float() - wb["adapter"][k].float()).abs().max()) for k in wa["adapter"])
    same_draws = [r["draw"] for r in la] == [r["draw"] for r in lb]
    ldiff = max(abs(x["loss"] - y["loss"]) for x, y in zip(la, lb))
    out = {"straight": str(A), "resumed": str(B), "updates": [wa["update"], wb["update"]], "logged_updates": [len(la), len(lb)],
           "same_draws": same_draws, "max_abs_loss_difference": ldiff, "max_abs_weight_difference": wdiff,
           "pass": bool(same_draws and len(la) == len(lb) and wa["update"] == wb["update"] and wdiff <= 1e-4)}
    write_json(folder / "compare.json", out)
    print(json.dumps(out, indent=1), flush=True)
    if not out["pass"]:
        raise SystemExit("resume check failed")


def cmd_pick(a):
    folder = ps.run_dir(a)
    rows = {}
    for item in a.checks.split(","):
        w, run = item.split("=")
        tj = json.loads((P / run / "train.json").read_text())
        rows[float(w)] = {"run": run, "iou_mean": tj["final_validation"]["iou_mean"],
                          "iou": tj["final_validation"]["iou"],
                          "denoising_loss": tj["final_validation"]["denoising_loss"],
                          "bare_denoising_loss": tj["validation_at_0"]["denoising_loss"], "updates": tj["updates"]}
    ok = {w: r for w, r in rows.items() if r["denoising_loss"] <= r["bare_denoising_loss"] * (1 + CHECK_LOSS_MARGIN)}
    weight = max(ok, key=lambda w: ok[w]["iou_mean"]) if ok else min(rows)
    out = {"weight": weight, "rule": "the weight with the highest held-out IoU (mean over sampler steps 10, 15, 20) among those whose "
                                     "held-out denoising loss is at most 1 percent above the bare expert's; if none, the smallest",
           "qualifying": sorted(ok), "rows": rows}
    write_json(folder / "weight.json", out)
    print(json.dumps(out, indent=1), flush=True)


# ---------------------------------------------------------------------------------------------------------------------------------------
# Stage 1


def seeds_of(k):
    return sorted(json.loads(SPLIT.read_text())["evaluation"][f"count-{k}"]["touching"])


def own_counts(colour, pics, counter):
    rc, bc = counter.counts(pics)
    return (rc, bc) if colour == "red" else (bc, rc)


def map_sheet(adapted, encoder, data, path, step=15, n=8):
    """Eight held-out pictures (the first per count in held-out order, then the next), and under each its three token maps at
    sampler step `step` (grey 0 to 1) with the matched masks' outlines; 3x scale."""
    held = torch.nonzero(data["held"]).flatten()
    pick = []
    for k in (1, 2, 3, 3, 2, 1, 3, 2):
        cand = [int(j) for j in held if int(data["counts"][j]) == k and int(j) not in pick]
        pick.append(cand[0])
    idx = torch.tensor(pick)
    x0, masks, counts = batch_tensors(data, idx, encoder)
    t = ps.sigmas()
    gs = torch.Generator().manual_seed(IOU_SEED + step)
    xt = x0 + t[step] * torch.randn(len(idx), 3, 64, 64, generator=gs).to(DEV)
    _, maps = token_maps(adapted, xt, t[step], counts)
    tiles = []
    for i in range(len(idx)):
        col = [data["images"][idx[i]].numpy()]
        for tok in range(TOKENS):
            g = (maps[i, tok].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
            rgb = np.stack([g, g, g], -1)
            if tok < int(counts[i]):
                edge = (masks[i] >= 0.5).cpu().numpy()
                any_edge = np.zeros((64, 64), bool)
                for m in edge[:int(counts[i])]:
                    inner = m.copy()
                    inner[1:-1, 1:-1] = m[1:-1, 1:-1] & m[:-2, 1:-1] & m[2:, 1:-1] & m[1:-1, :-2] & m[1:-1, 2:]
                    any_edge |= m & ~inner
                rgb[any_edge] = (255, 200, 0)
            col.append(rgb)
        tiles.append(np.concatenate([np.pad(c, ((2, 2), (2, 2), (0, 0)), constant_values=255) for c in col], 0))
    sheet = np.concatenate(tiles, 1)
    Image.fromarray(sheet).resize((sheet.shape[1] * 3, sheet.shape[0] * 3), Image.NEAREST).save(path)


def cmd_stage1(a):
    deterministic()
    folder = ps.run_dir(a)
    adapted, encoder = load_adapted(a.colour, a.adapter, a.edm2)
    data = load_data(a.data)
    import paper1_best_sampler as pbs
    counter = pbs.LearnedCounter(a.counter)
    t = ps.sigmas()
    begin = time.time()
    rows, per_k, bare_per_k = [], {}, {}
    with torch.no_grad():
        for k in ps.COUNTS:
            seeds = seeds_of(k)[:a.limit] if a.limit else seeds_of(k)
            out = folder / "lone" / f"count-{k}"
            for b in ps.batches(seeds, 128):
                if not all((out / f"{s:06d}.png").exists() for s in b):
                    x, _ = ps.starting_noise(b)
                    x = ps.heun(lambda z, s, step, second: adapted(z, s, k), x, t)
                    ps.save(ps.to_uint8(encoder, x), out, b)
            pics = ps.load_pictures(out, seeds)
            bare = ps.load_pictures(BARE[a.colour] / f"count-{k}", seeds)
            own, other = own_counts(a.colour, pics, counter)
            bown, bother = own_counts(a.colour, bare, counter)
            per_k[k] = sum(o == k for o in own)
            bare_per_k[k] = sum(o == k for o in bown)
            for s, o, x, bo, bx in zip(seeds, own, other, bown, bother):
                rows.append({"seed": s, "k": k, "own": o, "other": x, "right": o == k, "bare_own": bo, "bare_other": bx,
                             "bare_right": bo == k})
    draw_seconds = time.time() - begin
    right, bare_right = sum(per_k.values()), sum(bare_per_k.values())
    only_adapted = sum(r["right"] and not r["bare_right"] for r in rows)
    only_bare = sum(r["bare_right"] and not r["right"] for r in rows)
    from scipy.stats import binomtest
    disc = only_adapted + only_bare
    p_lower = binomtest(only_adapted, disc, 0.5, alternative="less").pvalue if disc else 1.0
    t1 = time.time()
    iou = held_out_read(adapted, encoder, data, list(range(32)), per_count=True)
    headline = round(float(np.mean([iou["iou"][s] for s in HEADLINE_STEPS])), 4)
    map_sheet(adapted, encoder, data, folder / "token-maps-step15.png")
    out = {"colour": a.colour, "adapter": str(a.adapter), "cases": len(rows),
           "counts_right": right, "counts_right_per_count": per_k,
           "bare_counts_right_same_code": bare_right, "bare_counts_right_per_count": bare_per_k,
           "bare_recorded": BARE_RECORDED[a.colour], "bar_counts": f"not below {BARE_RECORDED[a.colour] - 5} (bare {BARE_RECORDED[a.colour]} minus 5)",
           "paired": {"adapted_only_right": only_adapted, "bare_only_right": only_bare,
                      "p_one_sided_adapted_worse": p_lower},
           "other_colour_nonzero": sum(r["other"] > 0 for r in rows),
           "iou_headline_steps_10_to_20": headline, "bar_iou": "at least 0.5",
           "iou_rule": f"map on above {MAP_ON}, mask on at covered share >= 0.5; Hungarian matching on IoU per picture; mean over "
                       "matched pairs of the 500 held-out renders, one fixed noise draw per picture and step",
           "held_out_denoising_loss": iou["denoising_loss"], "draw_seconds": round(draw_seconds, 1),
           "iou_seconds": round(time.time() - t1, 1), "device": ps.device_name(),
           "counter": str(a.counter), "split": str(SPLIT)}
    write_json(folder / "stage1.json", out)
    write_json(folder / "iou.json", {"iou_per_step": iou["iou"], "soft_dice_per_step": iou["soft_dice"],
                                     "iou_per_count_per_step": iou["iou_per_count"],
                                     "sigma_per_step": {s: round(float(t[s]), 4) for s in range(32)}})
    with open(folder / "rows.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(json.dumps(out, indent=1), flush=True)


# ---------------------------------------------------------------------------------------------------------------------------------------


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)

    def common(p):
        p.add_argument("--run", required=True)
        p.add_argument("--root", default=str(P))
        p.add_argument("--edm2", default=str(ps.EDM2_DIR))
        return p

    p = common(sub.add_parser("data"))
    p.add_argument("--colour", choices=["red", "blue"], required=True)
    p = common(sub.add_parser("check"))
    p.add_argument("--colour", choices=["red", "blue"], required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--att-weight", type=float, default=1.0)
    p = common(sub.add_parser("train"))
    p.add_argument("--colour", choices=["red", "blue"], required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--updates", type=int, default=None)
    p.add_argument("--budget-hours", type=float, default=None)
    p.add_argument("--gpu-hours-stop", type=float, default=None)
    p.add_argument("--stop-at", type=int, default=None, help="stop (state saved, no final files) at this update; for the resume check")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--att-weight", type=float, default=1.0)
    p.add_argument("--att-weight-from", default=None)
    p.add_argument("--val-every", type=int, default=5000)
    p.add_argument("--ckpt-every", type=int, default=2000)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--no-wandb", dest="wandb", action="store_false")
    p.add_argument("--wandb-title", default=None)
    p.add_argument("--wandb-notes", default=None)
    p.add_argument("--wandb-tags", default=None)
    p.add_argument("--wandb-group", default=None)
    p = common(sub.add_parser("compare"))
    p.add_argument("--a", required=True)
    p.add_argument("--b", required=True)
    p = common(sub.add_parser("pick"))
    p.add_argument("--checks", required=True)
    p = common(sub.add_parser("stage1"))
    p.add_argument("--colour", choices=["red", "blue"], required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--adapter", required=True)
    p.add_argument("--counter", default=str(COUNTER))
    p.add_argument("--limit", type=int, default=0)
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    if a.stage == "train" and (a.updates is None) == (a.budget_hours is None):
        raise SystemExit("give exactly one of --updates and --budget-hours")
    {"data": cmd_data, "check": cmd_check, "train": cmd_train, "compare": cmd_compare, "pick": cmd_pick,
     "stage1": cmd_stage1}[a.stage](a)


if __name__ == "__main__":
    main()
