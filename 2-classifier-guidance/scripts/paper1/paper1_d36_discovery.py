#!/usr/bin/env python3
"""Paper 1, D36: open discovery in the correction's hidden layer, then perturbation (artifacts/notes/paper-1-investigation/
review-experiment-designs.md, section 'D36: open discovery in the correction's hidden layer, then perturbation', design commit
6c3bf4f6). Nothing here changes the design; this file is how D36 is built, drawn and read, committed before any dictionary is trained
and before any perturbed picture exists.

Input. D35's recordings (paper1-d35-where/c<k>/recordings/count-<k>/<seed>.npz, code 9c8b827f): for each of 96 cases (the first 32
touching evaluation seeds of counts 1, 2, 3) and each of the 32 steps, the correction network's last hidden layer (the input of
InteractionNet.conv_out, 192 channels at 64 x 64, at the network's first application in the step's own first evaluation), float16.
One row per pixel: 96 x 32 x 4,096 = 12,582,912 rows of 192 values.

Stage A, discovery (discover, one GPU job; truths, held back).
  Principal components: the covariance of all rows about their mean (float64), its 16 leading components, the share of variance they
  carry, and for each dictionary feature the share of its direction inside their span (the plain check that the dictionary is not
  inventing structure).
  Dictionary: a sparse autoencoder with a top-k code (Gao et al. 2024, the k largest rectified pre-activations kept, the rest zero),
  unit-norm decoder directions, trained on all rows (one scalar scale so the mean centred squared row is 192). The design fixes the
  feature count (64, doubled once to 128) and the keep line (at least 90 percent of the rows' variance reconstructed, over all rows);
  it leaves how many features may be on at once open. Fixed here, before any dictionary exists: K_LADDER (4, 8, 16, 32, 48, 64),
  only k at most half the feature count (so a code is sparse), sparsest first; at 64 features the first k that reaches 0.90 is
  kept; if none does, the same search at 128 features; if none does there, no dictionary is kept and stage A stops. Seen before this
  rule was fixed (disclosed): the principal-component spectrum on a sample of 98,304 rows from 12 cases, 16 components 0.748, 64
  components 0.904 of the variance. Each training: 4 passes in random order, batches of 8,192 rows, Adam at 1e-3 with cosine decay,
  decoder directions renormalised after every step, seed 3600 + features + k.
  Per feature of the kept dictionary, its activation a_j = scale x code_j (the length its decoder direction adds to the hidden vector):
    gallery     the 12 cases where its largest activation (over steps and pixels) is highest, one patch per case, at that step and
                pixel: a 9 x 9 patch of the finished picture and of the step's guess (D35's corrected guess, decoded as EDM2 does),
                the activated pixel at the centre; and 4 whole pictures (the first 4 of those cases), the finished picture beside the
                map of its activation at that step (own scale). Written as one standalone PNG with a brief, under galleries/, with
                no renderer truth anywhere in them (no count, no step number, no contact or mask outline, no seed); the leak check
                below refuses to write a brief holding a truth word. The key (which case, seed, count, step and pixel each patch is)
                is gallery-key.json at the run's top level, outside galleries/.
    step profile mean activation per pixel and share of pixels on, per step, under profiles/ (the step is a truth, so it is
                never in a gallery).
    output share through the output layer: each feature's contribution to the network's output is c_out(sigma) x conv_out's
                weights applied to a_j d_j (conv_out is linear; its bias is shared by all features and left out). Its energy (sum of
                squares over channels, pixels, steps and cases) over the energy of the whole output without bias is its share; the
                signed share (its contribution's dot product with the whole output, over that energy) is recorded beside it. The 8
                live features with the largest energy share are stage B's.
  Naming is blind (galleries/NAMING-BRIEF.md): reviewer agents launched by the supervisor, one per batch of 8 galleries, each
  writing names/batch-<b>.json. truths refuses to run until every live feature has a name there.
  truths (after the names): each feature's activation against the truths available for these pictures, at every pixel of every step
  of every case. The cases are generated pictures (D13's samples), not renders, so D21's rebuilt renderer masks do not exist for
  them. TRUTHS_AVAILABLE below states what each truth is here and which are unavailable (shadow and front object). Per feature and
  truth the Pearson correlation over all rows; the truth with the largest absolute correlation is listed beside the blind name. The
  expectation's read: the share of a feature's activation at steps 15 to 31 lying within 2 pixels of a contact pixel, over the cases
  with a contact pixel; "fires mostly there" is a share above EXPECT_MOSTLY (0.5).

Stage B, perturbation (perturb, identity, read).
  Cases: the first 64 of D35's 96 in D35's case order (count 1's 32 seeds, then count 2's 32; D35's order is count 1, 2, 3). Each run
  draws D13's try 0's first batch per count (paper1_d13_layout_best.py --arm d13, --limit 128, one batch of 128), as D35 did, so every
  GPU kernel's batch size is D13's; the first 32 pictures of each count are read, the other 96 are drawn and not read. One try.
  Perturbation: a forward pre-hook on the correction network's conv_out changes its input h at every application of the network at
  every step (the batch's evaluations, the repair's look-ahead, the removal's tried subsets: every call), per pixel:
    f<r>-zero     h - a_j(h) d_j       feature j (rank r of the 8 by output share) set to zero
    f<r>-double   h + a_j(h) d_j       feature j doubled
    random-zero   h - m(h) u           u a random unit direction (numpy default_rng(RANDOM_SEED) normal, 192 values, normalised);
    random-double h + m(h) u           m(h) the mean over the 8 features of a_j(h): at every pixel the change has the mean size of
                                       the 8 features' changes there, at the same pixels and steps, in a direction of no feature
    none          h                    the hook is installed and changes nothing (the identity run, and the 'before' pictures)
  a_j(h) is the kept dictionary's encoding of h, top-k included, computed in float32 on every call.
  identity: none's pictures equal D35's (paper1-d35-where/c<k>/count-<k>) at seeds 0 to 7 of counts 1 and 2 byte for byte
  (registered); the first 32 and all 128 are compared and reported. Exits 1 on a failure; read refuses to run without it.
  read: counts right and contact by the automatic read (contact: paper1_sample.contact, some red pixel within 1 pixel of some blue
  pixel; counts: the learned counter P1-ai as paper1_d33_regions.pixel_and_counts reads them; counts right = (red, blue) == (k, k)),
  for none and every perturbation, over the 64 cases. Change = perturbed minus none, in cases. THE BAR (the design's only one):
    a feature counts as doing something when, for zeroing or for doubling, its change in counts right or in contact is at least
    BAR_MIN_CASES (5) cases in size and at least BAR_TIMES_RANDOM (3) times the size of the random direction's change under the same
    operation on the same measure; otherwise it is recorded as having no measurable effect.
  Beside it, deciding nothing: cases that flip each way, per count. Every perturbation's pictures are kept, whatever its effect; per
  perturbation a sheet of the 64 cases: before (none), after, and the changed-pixel map (largest channel difference, 0 to 255).

  python paper1_d36_discovery.py discover --run paper1-d36-discovery                 (GPU)
  python paper1_d36_discovery.py truths --run paper1-d36-discovery                   (after the names; GPU or CPU)
  python paper1_d36_discovery.py perturb --perturb <arm> --arm d13 sample --run paper1-d36-perturb/<arm>/c<k> --mode
         b442-look-undo-both --split <split> --set evaluation --side touching --counts <k> --limit 128          (GPU, k in 1, 2)
  python paper1_d36_discovery.py identity --run paper1-d36-perturb
  python paper1_d36_discovery.py read --run paper1-d36-perturb                       (the counter; GPU job)
  python paper1_d36_discovery.py selftest                                            (CPU, synthetic; checks the hook and the bar)
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = Path("/datasets/mmolefe/poe_repair_min/paper1")
D35 = ROOT / "paper1-d35-where"
SPLIT = ROOT / "paper1-first-lone-red" / "split.json"
MEAN_EMPTY = ROOT / "paper1-first-lone-red" / "mean-empty.pt"
COUNTER = ROOT / "paper1-p1ai-counter" / "counter.pt"
D13_CHECKPOINT = ROOT / "paper1-d11-layout" / "interaction-final.pt"
DISC = "paper1-d36-discovery"
PERT = "paper1-d36-perturb"
DESIGN = "review-experiment-designs.md, D36: open discovery in the correction's hidden layer, then perturbation (commit 6c3bf4f6)"

COUNTS_A = (1, 2, 3)
RECORD_ROWS, STEPS, PIX, CH = 32, 32, 4096, 192
ROWS_PER_CASE = STEPS * PIX
# stage A, fixed before any dictionary is trained
SIZES = (64, 128)                    # registered: 64 features, doubled once
KEEP_VE = 0.90                       # registered keep line: variance reconstructed over all rows
K_LADDER = (4, 8, 16, 32, 48, 64)    # sparsest first; only k <= features / 2
N_PCS = 16
EPOCHS, BATCH, LR, SAE_SEED = 4, 8192, 1e-3, 3600
GALLERY_PATCHES, GALLERY_MAPS, PATCH = 12, 4, 9
PATCH_ZOOM, MAP_ZOOM = 8, 3
NAMING_BATCH = 8
TRUTH_WORDS = ("contact", "touch", "edge", "inside", "floor", "shadow", "front", "behind", "count", "step", "seam", "number of",
               "noise level", "sigma", "seed")
TRUTHS_AVAILABLE = {
    "contact": "available: within 2 px (Euclidean) of a contact pixel of the finished picture, the pixel contact rule (a red pixel "
               "with a blue pixel in its 3 x 3 neighbourhood, or the reverse; paper1_sample.colour_masks against the mean empty "
               "scene), as D35's read",
    "edge": "available: a red (or blue) pixel of the finished picture with a pixel outside its own colour mask in its 3 x 3 "
            "neighbourhood (colour masks)",
    "inside": "available: a red or blue pixel that is not an edge pixel (colour masks)",
    "floor": "available: a pixel outside the foreground of the finished picture (paper1_sample.foreground against the mean empty "
             "scene)",
    "shadow": "unavailable: generated pictures have no renderer mask; foreground pixels of neither colour mix shadows with purple "
              "blends, so no shadow truth is formed",
    "front_object": "unavailable: no depth or object identity exists for a generated picture",
    "count": "available: the case's count k (the sampler's label), 1 to 3, the same at every pixel",
    "step": "available: the sampler step 0 to 31 of the recording",
}
CONTACT_NEAR_PX = 2
EXPECT_STEPS = tuple(range(15, 32))  # "after step 14"
EXPECT_MOSTLY = 0.5
EXPECTATION = ("at least one feature fires mostly within 2 pixels of contacts after step 14; a surprise would be no feature tied to "
               "contact at all")
# stage B, fixed before any perturbed picture exists
COUNTS_B = (1, 2)                    # the first 64 of D35's 96, in D35's order
CASES_PER_COUNT_B = 32
BATCH_LIMIT = 128                    # D13's try 0's first batch, as D35 drew it
IDENTITY_REGISTERED = 8              # seeds 0 to 7 of each count's case order, byte for byte against D35
TOP_FEATURES = 8
RANDOM_SEED = 3601
OPS = {"zero": -1.0, "double": 1.0}
BAR_MIN_CASES = 5
BAR_TIMES_RANDOM = 3
FORBIDDEN_SEEDS = (90_000, 91_999)


def arms():
    out = ["none"]
    for r in range(1, TOP_FEATURES + 1):
        out += [f"f{r}-zero", f"f{r}-double"]
    return out + ["random-zero", "random-double"]


def resolve(run):
    return ROOT / run


def first_seeds(k, n):
    return sorted(json.loads(SPLIT.read_text())["evaluation"][f"count-{k}"]["touching"])[:n]


def cases_a():
    return [(k, s) for k in COUNTS_A for s in first_seeds(k, RECORD_ROWS)]


def cases_b():
    return [(k, s) for k in COUNTS_B for s in first_seeds(k, CASES_PER_COUNT_B)]


def rec_path(k, s):
    return D35 / f"c{k}" / "recordings" / f"count-{k}" / f"{s:06d}.npz"


def pic_path_d35(k, s):
    return D35 / f"c{k}" / f"count-{k}" / f"{s:06d}.png"


def write_new(path, obj):
    if path.exists():
        raise SystemExit(f"{path} exists; never overwrite")
    path.write_text(json.dumps(obj, indent=1) + "\n")


def to_pic(x):
    """A guess (3, 64, 64) on the model's scale to (64, 64, 3) uint8, as EDM2's StandardRGBEncoder.decode (D35's to_pic)."""
    return np.clip(x.astype(np.float32) * 127.5 + 128, 0, 255).astype(np.uint8).transpose(1, 2, 0)


# ---------------------------------------------------------------------------------------------------------------------------------------
# the dictionary


def make_sae_class():
    import torch
    import torch.nn as nn

    class SAE(nn.Module):
        """Top-k sparse autoencoder on rows of CH values in the hidden layer's own units. code z = top-k of relu(W_enc (x / scale -
        b_dec) + b_enc); reconstruction scale (W_dec z + b_dec); W_dec's columns unit length, so a_j = scale z_j is the length feature
        j adds to the row along d_j = W_dec[:, j]."""

        def __init__(self, features, k, ch=CH):
            super().__init__()
            self.features, self.k = int(features), int(k)
            self.W_dec = nn.Parameter(torch.zeros(ch, features))
            self.W_enc = nn.Parameter(torch.zeros(features, ch))
            self.b_enc = nn.Parameter(torch.zeros(features))
            self.b_dec = nn.Parameter(torch.zeros(ch))
            self.register_buffer("scale", torch.ones(()))

        def init(self, mean, scale, seed):
            g = torch.Generator().manual_seed(seed)
            w = torch.randn(self.W_dec.shape, generator=g)
            w = w / w.norm(dim=0, keepdim=True)
            with torch.no_grad():
                self.W_dec.copy_(w)
                self.W_enc.copy_(w.T)
                self.b_dec.copy_(mean / scale)
                self.scale.fill_(float(scale))

        def code(self, x):
            pre = torch.relu((x.float() / self.scale - self.b_dec) @ self.W_enc.T + self.b_enc)
            vals, idx = pre.topk(self.k, dim=1)
            return torch.zeros_like(pre).scatter_(1, idx, vals)

        def activations(self, x):
            """a (n, features): the length each feature adds along its unit direction, in the hidden layer's units."""
            return self.code(x) * self.scale

        def decode_code(self, z):
            return (z @ self.W_dec.T + self.b_dec) * self.scale

        def forward(self, x):
            return self.decode_code(self.code(x))

        @torch.no_grad()
        def renorm(self):
            self.W_dec.div_(self.W_dec.norm(dim=0, keepdim=True).clamp_min(1e-8))

    return SAE


def load_rows(device):
    """All of D35's hidden-layer rows on the device, float16, in case order (count 1, 2, 3; seeds ascending), then step, then pixel
    (y * 64 + x). Also each case's sigma per step."""
    import torch
    cs = cases_a()
    X = torch.empty((len(cs) * ROWS_PER_CASE, CH), dtype=torch.float16, device=device)
    sig = []
    for ci, (k, s) in enumerate(cs):
        z = np.load(rec_path(k, s))
        h = z["hidden"]                                                  # (32, 192, 64, 64) float16
        if h.shape != (STEPS, CH, 64, 64) or list(z["step"]) != list(range(STEPS)):
            raise SystemExit(f"{rec_path(k, s)}: hidden {h.shape}, steps {list(z['step'])[:3]}...")
        if not np.isfinite(h).all():                                     # per case on the CPU (a check over all rows at once
            raise SystemExit(f"{rec_path(k, s)}: non-finite hidden values")   # does not fit beside them on a 12 GB card)
        t = torch.from_numpy(h).to(device)
        X[ci * ROWS_PER_CASE:(ci + 1) * ROWS_PER_CASE] = t.permute(0, 2, 3, 1).reshape(-1, CH)
        sig.append(z["sigma"].astype(np.float64))
    return cs, X, np.stack(sig)


def moments(X, chunk=1 << 18):
    import torch
    n = X.shape[0]
    s1 = torch.zeros(CH, dtype=torch.float64, device=X.device)
    s2 = torch.zeros(CH, CH, dtype=torch.float64, device=X.device)
    for i in range(0, n, chunk):
        x = X[i:i + chunk].double()
        s1 += x.sum(0)
        s2 += x.T @ x
    mean = s1 / n
    cov = s2 / n - torch.outer(mean, mean)
    return mean, cov


def variance_explained(sae, X, mean, chunk=1 << 19):
    import torch
    sse = sst = 0.0
    with torch.no_grad():
        for i in range(0, X.shape[0], chunk):
            x = X[i:i + chunk].float()
            sse += float(((x - sae(x)) ** 2).double().sum())
            sst += float(((x - mean.float()) ** 2).double().sum())
    return 1.0 - sse / sst


def train_sae(X, mean, scale, features, k, log):
    import torch
    SAE = make_sae_class()
    sae = SAE(features, k).to(X.device)
    sae.init(mean.float().cpu(), scale, SAE_SEED + features + k)
    opt = torch.optim.Adam(sae.parameters(), lr=LR)
    n = X.shape[0]
    steps_per_epoch = n // BATCH
    total = EPOCHS * steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: 0.5 * (1 + math.cos(math.pi * t / total)))
    g = torch.Generator(device=X.device).manual_seed(SAE_SEED + features + k)
    t0, step = time.time(), 0
    for ep in range(EPOCHS):
        perm = torch.randperm(n, device=X.device, generator=g)
        for b in range(steps_per_epoch):
            x = X[perm[b * BATCH:(b + 1) * BATCH]].float()
            xn = x / sae.scale
            rec = sae.decode_code(sae.code(x)) / sae.scale
            loss = ((rec - xn) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            sae.renorm()
            step += 1
        log(f"  features {features} k {k}: epoch {ep + 1}/{EPOCHS}, last batch loss {float(loss):.5f}, {time.time() - t0:.0f} s")
    sae.eval().requires_grad_(False)
    return sae, {"steps": step, "seconds": round(time.time() - t0, 1), "last_batch_loss": float(loss)}


def load_sae(path, device):
    import torch
    ck = torch.load(path, map_location="cpu")
    SAE = make_sae_class()
    sae = SAE(ck["features"], ck["k"])
    sae.load_state_dict(ck["state"])
    return sae.to(device).eval().requires_grad_(False), ck


# ---------------------------------------------------------------------------------------------------------------------------------------
# discover


def cmd_discover(argv):
    import torch
    import torch.nn.functional as F
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    a = ap.parse_args(argv)
    if a.run != DISC:
        raise SystemExit(f"D36's discovery runs into {DISC}")
    top = resolve(a.run)
    top.mkdir(parents=True, exist_ok=True)
    if (top / "features.json").exists() or (top / "galleries").exists():
        raise SystemExit(f"{top} already holds a discovery; never overwrite")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t_start = time.time()
    logf = top / "discover-log.txt"

    def log(msg):
        line = f"[{time.time() - t_start:7.1f} s] {msg}"
        print(line, flush=True)
        with open(logf, "a") as f:
            f.write(line + "\n")

    cs, X, sig = load_rows(dev)
    log(f"rows {X.shape[0]} x {X.shape[1]} from {len(cs)} cases on {dev}")
    if not np.allclose(sig, sig[0][None]):
        raise SystemExit("sigma differs between cases")
    sigma = sig[0]
    mean, cov = moments(X)
    evals, evecs = torch.linalg.eigh(cov)
    order = torch.argsort(evals, descending=True)
    evals, evecs = evals[order].clamp_min(0), evecs[:, order]
    total_var = float(evals.sum())
    cum = (torch.cumsum(evals, 0) / total_var).cpu().numpy()
    scale = math.sqrt(total_var / CH)
    log(f"principal components: 16 carry {cum[15]:.4f}, 64 carry {cum[63]:.4f}; scale {scale:.4f}")

    # the dictionary search, by the fixed rule
    tried, kept = [], None
    for features in SIZES:
        for k in K_LADDER:
            if k > features // 2:
                continue
            sae, tr = train_sae(X, mean, scale, features, k, log)
            ve = variance_explained(sae, X, mean)
            tried.append({"features": features, "k": k, "variance_explained": round(ve, 5), **tr})
            log(f"features {features} k {k}: variance explained {ve:.5f}")
            if ve >= KEEP_VE:
                kept = sae
                break
        if kept is not None:
            break
    rule = (f"feature count {SIZES[0]}, doubled once to {SIZES[1]}; at each, k from {K_LADDER} with k <= features / 2, sparsest "
            f"first; kept: the first reaching variance explained >= {KEEP_VE} over all rows")
    if kept is None:
        out = {"design": DESIGN, "kept": False, "rule": rule, "tried": tried,
               "pca_cumulative_variance": [round(float(v), 5) for v in cum]}
        write_new(top / "features.json", out)
        log("NO DICTIONARY KEPT: none of the tried reached the keep line; stage A stops here")
        raise SystemExit(2)
    sae = kept
    Fn = sae.features
    torch.save({"features": Fn, "k": sae.k, "state": sae.state_dict(), "rule": rule}, top / "sae.pt")

    # statistics over all rows
    net, _ = load_d13_net(dev)
    W_out = net.conv_out.weight.detach().float()                        # (3, 192, 3, 3)
    Wd = sae.W_dec.detach().float()                                     # (192, F)
    Kg = torch.einsum("ocyx,cf->foyx", W_out, Wd).reshape(Fn * 3, 1, 3, 3)
    import paper1_interaction as pi
    cout = pi.c_out(torch.as_tensor([float(v) for v in sigma], device=dev, dtype=torch.float32))
    case_max = torch.zeros(len(cs), Fn, device=dev)
    case_arg = torch.zeros(len(cs), Fn, dtype=torch.long, device=dev)
    step_sum = torch.zeros(Fn, STEPS, dtype=torch.float64, device=dev)
    step_on = torch.zeros(Fn, STEPS, dtype=torch.float64, device=dev)
    e_feat = torch.zeros(Fn, dtype=torch.float64, device=dev)
    dot_feat = torch.zeros(Fn, dtype=torch.float64, device=dev)
    e_out = 0.0
    sse_count = {k: [0.0, 0.0] for k in COUNTS_A}
    with torch.no_grad():
        for ci, (k, s) in enumerate(cs):
            x = X[ci * ROWS_PER_CASE:(ci + 1) * ROWS_PER_CASE].float()
            A = sae.activations(x)                                      # (131072, F)
            m, idx = A.max(0)
            case_max[ci], case_arg[ci] = m, idx
            As = A.view(STEPS, PIX, Fn)
            step_sum += As.sum(1).T.double()
            step_on += (As > 0).sum(1).T.double()
            Amap = As.permute(0, 2, 1).reshape(STEPS, Fn, 64, 64)
            contrib = F.conv2d(Amap, Kg, padding=1, groups=Fn).view(STEPS, Fn, 3, 64, 64) * cout.view(STEPS, 1, 1, 1, 1)
            h = x.view(STEPS, 64, 64, CH).permute(0, 3, 1, 2)
            y = F.conv2d(h, W_out, padding=1) * cout.view(STEPS, 1, 1, 1)
            e_feat += (contrib ** 2).sum((0, 2, 3, 4)).double()
            dot_feat += (contrib * y[:, None]).sum((0, 2, 3, 4)).double()
            e_out += float((y.double() ** 2).sum())
            mu = mean.float()
            sse_count[k][0] += float(((x - sae(x)) ** 2).double().sum())
            sse_count[k][1] += float(((x - mu) ** 2).double().sum())
    rows_per_step = len(cs) * PIX
    mean_act = (step_sum / rows_per_step).cpu().numpy()                 # (F, 32)
    on_share = (step_on / rows_per_step).cpu().numpy()
    share = (e_feat / e_out).cpu().numpy()
    signed = (dot_feat / e_out).cpu().numpy()
    live = [int(j) for j in range(Fn) if float(case_max[:, j].max()) > 0]
    dead = [j for j in range(Fn) if j not in live]
    rank = sorted(live, key=lambda j: -share[j])
    top8 = rank[:TOP_FEATURES]
    rnd = np.random.default_rng(RANDOM_SEED).normal(size=CH)
    rnd = rnd / np.linalg.norm(rnd)
    P16 = evecs[:, :N_PCS].float()
    in_span = ((P16.T @ Wd) ** 2).sum(0).cpu().numpy()                 # each unit direction's squared length inside the 16-PC span
    pc_best = (P16.T @ Wd).abs().max(1).values.cpu().numpy()           # per PC, its largest |cosine| with a feature direction
    log(f"kept: features {Fn}, k {sae.k}; live {len(live)}, dead {len(dead)}; top {TOP_FEATURES} by output share {top8}")

    feats = {"design": DESIGN, "kept": True, "rule": rule, "tried": tried,
             "features": Fn, "k": sae.k, "scale": scale,
             "variance_explained": tried[-1]["variance_explained"],
             "variance_explained_by_count": {str(k): round(1 - v[0] / v[1], 5) for k, v in sse_count.items()},
             "rows": int(X.shape[0]), "cases": len(cs),
             "pca": {"components": N_PCS, "cumulative_variance_16": round(float(cum[N_PCS - 1]), 5),
                     "cumulative_variance_64": round(float(cum[63]), 5), "cumulative_variance_128": round(float(cum[127]), 5),
                     "feature_direction_share_in_16_pc_span": [round(float(v), 4) for v in in_span],
                     "per_pc_largest_abs_cosine_with_a_feature": [round(float(v), 4) for v in pc_best],
                     "seen_before_the_rule": "a sample of 98,304 rows from 12 cases (4 per count): 16 components 0.748, 64 0.904"},
             "live": live, "dead": dead,
             "output_share": {"rule": "energy of c_out(sigma) x conv_out weights applied to a_j d_j (no bias), over all recorded rows, "
                                      "divided by the energy of c_out(sigma) x conv_out weights applied to the whole hidden layer",
                              "energy_share": [round(float(v), 6) for v in share],
                              "signed_share": [round(float(v), 6) for v in signed],
                              "rank_by_energy_share": rank},
             "stage_b": {"top_features": top8, "arms": {f"f{r + 1}": int(j) for r, j in enumerate(top8)},
                         "random_direction_seed": RANDOM_SEED, "random_direction": [float(v) for v in rnd]},
             "step_profile": {"mean_activation": [[round(float(v), 6) for v in row] for row in mean_act],
                              "share_on": [[round(float(v), 6) for v in row] for row in on_share]},
             "hidden_layer": "InteractionNet.conv_out input (output of dec[1]), 192 x 64 x 64, first application, D35 code 9c8b827f"}
    np.savez(top / "pca.npz", eigenvalues=evals.cpu().numpy(), components=evecs[:, :N_PCS].cpu().numpy(), mean=mean.cpu().numpy())

    galleries(top, cs, X, sae, case_max.cpu().numpy(), case_arg.cpu().numpy(), live, dead, log)
    profiles(top, feats, cum, mean_act, on_share, share, live)
    write_new(top / "features.json", feats)
    log(f"done: {len(live)} galleries, features.json written")
    print(json.dumps({"features": Fn, "k": sae.k, "variance_explained": feats["variance_explained"], "live": len(live),
                      "dead": len(dead), "top8": top8, "top8_energy_share": [round(float(share[j]), 4) for j in top8],
                      "pca16": feats["pca"]["cumulative_variance_16"]}), flush=True)


def load_d13_net(dev):
    sys.path.insert(0, str(HERE))
    import paper1_d11_layout as pdl
    out = pdl.load_layout(D13_CHECKPOINT)
    net = out[0] if isinstance(out, tuple) else out
    return net.to(dev), out


def gallery_font(size):
    from PIL import ImageFont
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


def galleries(top, cs, X, sae, case_max, case_arg, live, dead, log):
    """One PNG and one brief per live feature under galleries/, the key outside it. See the docstring."""
    import torch
    from PIL import Image, ImageDraw
    gdir = top / "galleries"
    gdir.mkdir()
    pics, guesses = {}, {}

    def pic(ci):
        if ci not in pics:
            k, s = cs[ci]
            pics[ci] = np.asarray(Image.open(pic_path_d35(k, s)).convert("RGB"))
        return pics[ci]

    def guess(ci, i):
        if (ci, i) not in guesses:
            k, s = cs[ci]
            guesses[(ci, i)] = to_pic(np.load(rec_path(k, s))["corrected"][i])
        return guesses[(ci, i)]

    def patch(img, y, x):
        r = PATCH // 2
        out = np.full((PATCH, PATCH, 3), 128, np.uint8)
        y0, y1, x0, x1 = max(0, y - r), min(64, y + r + 1), max(0, x - r), min(64, x + r + 1)
        out[y0 - (y - r):y1 - (y - r), x0 - (x - r):x1 - (x - r)] = img[y0:y1, x0:x1]
        big = np.kron(out, np.ones((PATCH_ZOOM, PATCH_ZOOM, 1), np.uint8))
        im = Image.fromarray(big)
        d = ImageDraw.Draw(im)
        c0, c1 = r * PATCH_ZOOM, (r + 1) * PATCH_ZOOM - 1
        d.rectangle([c0 - 1, c0 - 1, c1 + 1, c1 + 1], outline=(0, 0, 0))
        d.rectangle([c0, c0, c1, c1], outline=(255, 255, 255))
        return im

    key, briefs, names = {}, {}, []
    font, small = gallery_font(15), gallery_font(12)
    P = PATCH * PATCH_ZOOM
    M = 64 * MAP_ZOOM
    gap = 8
    width = max(GALLERY_PATCHES * (P + gap) + gap, 2 * (2 * M + 3 * gap) + 3 * gap)
    for j in live:
        name = f"feature-{j:03d}"
        names.append(name)
        order = np.argsort(-case_max[:, j])[:GALLERY_PATCHES]
        order = [int(ci) for ci in order if case_max[ci, j] > 0]
        H = 40 + 40 + 2 * (P + gap) + 8 + 40 + 2 * (M + gap) + 20
        im = Image.new("RGB", (width, H), (255, 255, 255))
        d = ImageDraw.Draw(im)
        d.text((gap, 8), f"Feature {j:03d}", fill=(0, 0, 0), font=font)
        yb = 40
        yb = wrapped(d, gap, yb, GALLERY_TEXT[0], small)
        entries = []
        for n_, ci in enumerate(order):
            arg = int(case_arg[ci, j])
            i, p = divmod(arg, PIX)
            y, x = divmod(p, 64)
            im.paste(patch(pic(ci), y, x), (gap + n_ * (P + gap), yb))
            im.paste(patch(guess(ci, i), y, x), (gap + n_ * (P + gap), yb + P + gap))
            k, s = cs[ci]
            entries.append({"panel": n_, "count": k, "seed": s, "step": i, "y": y, "x": x,
                            "activation": round(float(case_max[ci, j]), 4)})
        yb += 2 * (P + gap) + 8
        yb = wrapped(d, gap, yb, GALLERY_TEXT[1], small)
        maps = []
        with torch.no_grad():
            for n_, ci in enumerate(order[:GALLERY_MAPS]):
                arg = int(case_arg[ci, j])
                i = arg // PIX
                rows = X[ci * ROWS_PER_CASE + i * PIX: ci * ROWS_PER_CASE + (i + 1) * PIX].float()
                amap = sae.activations(rows)[:, j].view(64, 64).cpu().numpy()
                g = (255 * amap / max(float(amap.max()), 1e-8)).clip(0, 255).astype(np.uint8)
                col, row = n_ % 2, n_ // 2
                x0 = gap + col * (2 * M + 3 * gap + gap)
                y0 = yb + row * (M + gap)
                im.paste(Image.fromarray(np.kron(pic(ci), np.ones((MAP_ZOOM, MAP_ZOOM, 1), np.uint8))), (x0, y0))
                im.paste(Image.fromarray(np.kron(g, np.ones((MAP_ZOOM, MAP_ZOOM), np.uint8))).convert("RGB"), (x0 + M + gap, y0))
                k, s = cs[ci]
                maps.append({"panel": n_, "count": k, "seed": s, "step": i})
        im.save(gdir / f"{name}.png")
        key[name] = {"feature": j, "patches": entries, "maps": maps}
        briefs[name] = brief_text(name)
    for name, text in list(briefs.items()) + [("gallery text", " ".join(GALLERY_TEXT))]:
        leak = [w for w in TRUTH_WORDS if w in text.lower()]
        if leak:
            raise SystemExit(f"{name}'s brief holds truth words {leak}")
        if name != "gallery text":
            (gdir / f"{name}.md").write_text(text)
    batches = [names[i:i + NAMING_BATCH] for i in range(0, len(names), NAMING_BATCH)]
    write_new(gdir / "batches.json", {f"batch-{b + 1:02d}": v for b, v in enumerate(batches)})
    nb = naming_brief(top, batches, dead)
    leak = [w for w in TRUTH_WORDS if w in nb.lower()]
    if leak:
        raise SystemExit(f"the naming brief holds truth words {leak}")
    (top / "NAMING-BRIEF.md").write_text(nb)
    write_new(top / "gallery-key.json", key)
    log(f"galleries: {len(live)} written, {len(batches)} naming batches; NAMING-BRIEF.md beside galleries/")


GALLERY_TEXT = ("Where this feature is strongest, one place per picture. Top row: the finished picture. Bottom row: the model's "
                "guess at that moment. The outlined centre pixel is the place.",
                "Four whole pictures: the finished picture, and beside it where the feature is on at that moment (white = "
                "strongest in that picture, black = off).")


def wrapped(d, x, y, text, font, chars=120):
    import textwrap
    lines = textwrap.wrap(text, chars)
    for n, line in enumerate(lines):
        d.text((x, y + 17 * n), line, fill=(0, 0, 0), font=font)
    return y + 40


def brief_text(name):
    return "\n".join([
        f"# {name}",
        "",
        f"Look at `{name}.png` in this folder and nothing else.",
        "",
        "The pictures were made by an image generator. A small network within it holds many internal features; this gallery shows "
        "one of them. The top part shows the 12 places where this feature is strongest, one place per picture: in the upper row a "
        "9 by 9 pixel patch of the finished picture, and in the lower row the same patch of the generator's guess at the moment "
        "the feature was strongest. The outlined centre pixel of each patch is the place. The bottom part shows four whole "
        "pictures, each beside a map of where the feature is on in it (white is strongest in that picture, black is off).",
        "",
        "Write down:",
        "1. what the centre pixels and their surroundings share across the 12 patches, in one or two plain sentences;",
        "2. a short name for the feature, 2 to 5 words;",
        "3. how sure you are: sure, unsure, or no common thread.",
        "",
        "Describe only what you see in the gallery. Do not open any other file to decide.",
        "",
    ])


def naming_brief(top, batches, dead):
    lines = [
        "# D36 stage A: blind naming of the dictionary's features",
        "",
        "For the supervisor. Launch one reviewer agent per batch below. Each agent is given only its batch's gallery PNGs and the "
        "brief beside each one (`galleries/feature-NNN.png` and `galleries/feature-NNN.md`), and writes one file, "
        f"`{top}/names/batch-BB.json`, holding for each feature in its batch:",
        "",
        "```json",
        '{"feature-007": {"shared": "<one or two sentences>", "name": "<2 to 5 words>", "sure": "sure | unsure | no common thread"}}',
        "```",
        "",
        "The agent must not open anything else: not `gallery-key.json`, `features.json`, `profiles/`, the recordings, the design "
        "file or any other batch. The galleries and briefs carry none of the renderer's or the sampler's labels; the key that says "
        "which picture and moment each panel is sits outside `galleries/` on purpose. Paste nothing from this file into a "
        "reviewer's prompt beyond its batch's file paths and the instruction to read each brief and write the batch file.",
        "",
        "Galleries: " + str(sum(len(b) for b in batches)) + f" (one per live feature); dead features (never on): {dead or 'none'}.",
        "",
        "| Batch | Galleries |",
        "|---|---|",
    ]
    lines += [f"| batch-{b + 1:02d} | " + ", ".join(f"`galleries/{n}.png`" for n in names) + " |" for b, names in enumerate(batches)]
    lines += ["", "When every batch file exists, tell the builder; truths (the attachment) refuses to run before then.", ""]
    return "\n".join(lines)


def profiles(top, feats, cum, mean_act, on_share, share, live):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pdir = top / "profiles"
    pdir.mkdir()
    steps = np.arange(STEPS)
    for j in live:
        fig, ax = plt.subplots(1, 2, figsize=(9, 3))
        ax[0].plot(steps, mean_act[j], "o-", ms=3)
        ax[0].set_xlabel("sampler step (0 = noise level 80, 31 = 0.002)")
        ax[0].set_ylabel("mean activation per pixel")
        ax[1].plot(steps, on_share[j], "s-", ms=3, color="#b55d00")
        ax[1].set_xlabel("sampler step")
        ax[1].set_ylabel("share of pixels where it is on")
        fig.suptitle(f"feature {j:03d}: output energy share {share[j]:.4f}; 96 cases, all pixels", fontsize=9)
        fig.tight_layout()
        fig.savefig(pdir / f"feature-{j:03d}-steps.png", dpi=110)
        plt.close(fig)
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    ax[0].plot(np.arange(1, CH + 1), cum, "-")
    for n in (N_PCS, 64):
        ax[0].axvline(n, color="grey", ls=":")
    ax[0].axhline(KEEP_VE, color="#b22222", ls="--", lw=1, label=f"keep line {KEEP_VE}")
    ax[0].set_xlabel("principal components kept")
    ax[0].set_ylabel("share of the hidden layer's variance")
    ax[0].legend(fontsize=8)
    ax[0].set_title("Principal components of the hidden layer (all 12.6 M rows)", fontsize=9)
    rk = feats["output_share"]["rank_by_energy_share"]
    ax[1].bar(range(len(rk)), [share[j] for j in rk], color=["#1f4e79" if r < TOP_FEATURES else "#9db4cc" for r in range(len(rk))])
    ax[1].set_xlabel("live features, by output energy share (dark: the 8 perturbed in stage B)")
    ax[1].set_ylabel("energy share of the network's output")
    ax[1].set_title("How much of the correction's output each feature writes", fontsize=9)
    im = ax[2].imshow(np.asarray([mean_act[j] / max(mean_act[j].max(), 1e-12) for j in rk]), aspect="auto", cmap="viridis")
    ax[2].set_xlabel("sampler step")
    ax[2].set_ylabel("live features, same order")
    ax[2].set_title("Mean activation per step, each row on its own scale", fontsize=9)
    fig.colorbar(im, ax=ax[2])
    fig.tight_layout()
    fig.savefig(pdir / "overview.png", dpi=120)
    plt.close(fig)


# ---------------------------------------------------------------------------------------------------------------------------------------
# truths (after the names)


def names_written(top, live):
    nd = top / "names"
    got = {}
    for f in sorted(nd.glob("batch-*.json")) if nd.is_dir() else []:
        got.update(json.loads(f.read_text()))
    missing = [f"feature-{j:03d}" for j in live if f"feature-{j:03d}" not in got]
    return got, missing


def truth_maps(k, s, empty):
    """Per-pixel truths of case (k, s) from its finished picture (D35's), (64, 64) bool each."""
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from scipy import ndimage
    sys.path.insert(0, str(HERE))
    import paper1_sample as ps
    img = torch.from_numpy(np.asarray(Image.open(pic_path_d35(k, s)).convert("RGB")).astype(np.float32) / 255.0)[None]
    red, blue = ps.colour_masks(img, empty)
    fg = ps.foreground(img, empty)[0].numpy()
    near_red = F.max_pool2d(red.float()[:, None], 3, 1, 1)[:, 0] > 0
    near_blue = F.max_pool2d(blue.float()[:, None], 3, 1, 1)[:, 0] > 0
    con = ((near_red & blue) | (near_blue & red))[0].numpy()
    red_, blue_ = red[0].numpy(), blue[0].numpy()

    def edge_of(m):
        return m & (ndimage.minimum_filter(m.astype(np.uint8), size=3, mode="constant", cval=0) == 0)

    edge = edge_of(red_) | edge_of(blue_)
    obj = red_ | blue_
    dist = ndimage.distance_transform_edt(~con) if con.any() else np.full((64, 64), np.inf)
    return {"contact": dist <= CONTACT_NEAR_PX, "edge": edge, "inside": obj & ~edge, "floor": ~fg}, bool(con.any())


def cmd_truths(argv):
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    a = ap.parse_args(argv)
    top = resolve(a.run)
    feats = json.loads((top / "features.json").read_text())
    if not feats.get("kept"):
        raise SystemExit("no dictionary was kept")
    live = feats["live"]
    names, missing = names_written(top, live)
    if missing:
        raise SystemExit(f"names not written for {len(missing)} features (first {missing[:4]}); truths waits for the blind names")
    target = top / "truths.json"
    if target.exists():
        raise SystemExit(f"{target} exists; never overwrite")
    sys.path.insert(0, str(HERE))
    import paper1_sample as ps
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sae, _ = load_sae(top / "sae.pt", dev)
    empty = ps.load_mean_empty(MEAN_EMPTY)
    cs = cases_a()
    Fn = sae.features
    tnames = ["contact", "edge", "inside", "floor", "count", "step"]
    sa = torch.zeros(Fn, dtype=torch.float64, device=dev)
    sa2 = torch.zeros(Fn, dtype=torch.float64, device=dev)
    st = {t: 0.0 for t in tnames}
    st2 = {t: 0.0 for t in tnames}
    sat = {t: torch.zeros(Fn, dtype=torch.float64, device=dev) for t in tnames}
    n = 0
    near_late = torch.zeros(Fn, dtype=torch.float64, device=dev)
    all_late = torch.zeros(Fn, dtype=torch.float64, device=dev)
    with_contact = 0
    steps_col = torch.arange(STEPS, device=dev, dtype=torch.float64).repeat_interleave(PIX)
    late = torch.zeros(STEPS, dtype=torch.bool, device=dev)
    late[list(EXPECT_STEPS)] = True
    late_rows = late.repeat_interleave(PIX)
    for k, s in cs:
        z = np.load(rec_path(k, s))
        x = torch.from_numpy(z["hidden"]).to(dev).permute(0, 2, 3, 1).reshape(-1, CH)
        A = sae.activations(x).double()                                 # (131072, F)
        tm, has_contact = truth_maps(k, s, empty)
        cols = {t: torch.from_numpy(np.tile(tm[t].reshape(-1), STEPS).astype(np.float64)).to(dev) for t in tm}
        cols["count"] = torch.full((ROWS_PER_CASE,), float(k), dtype=torch.float64, device=dev)
        cols["step"] = steps_col
        n += ROWS_PER_CASE
        sa += A.sum(0)
        sa2 += (A ** 2).sum(0)
        for t in tnames:
            c = cols[t]
            st[t] += float(c.sum())
            st2[t] += float((c ** 2).sum())
            sat[t] += c @ A
        if has_contact:
            with_contact += 1
            near_late += (cols["contact"][late_rows][:, None] * A[late_rows]).sum(0)
            all_late += A[late_rows].sum(0)
    corr = {}
    for t in tnames:
        cov = sat[t] / n - (sa / n) * (st[t] / n)
        va = sa2 / n - (sa / n) ** 2
        vt = st2[t] / n - (st[t] / n) ** 2
        corr[t] = (cov / torch.sqrt(va.clamp_min(1e-30) * max(vt, 1e-30))).cpu().numpy()
    near_share = (near_late / all_late.clamp_min(1e-30)).cpu().numpy()
    rows = []
    for j in live:
        nm = f"feature-{j:03d}"
        rs = {t: round(float(corr[t][j]), 4) for t in tnames}
        best = max(tnames, key=lambda t: abs(rs[t]))
        rows.append({"feature": j, "blind": names[nm], "correlation": rs, "largest_abs": best,
                     "late_activation_share_within_2px_of_contact": round(float(near_share[j]), 4),
                     "fires_mostly_near_contact_late": bool(near_share[j] > EXPECT_MOSTLY),
                     "in_stage_b": j in feats["stage_b"]["top_features"],
                     "match": "to be marked: does the blind description describe the truth in largest_abs?"})
    out = {"design": DESIGN, "truths_available": TRUTHS_AVAILABLE, "renderer_masks": "not used: the cases are generated pictures "
           "(D13's samples), not renders, so D21's rebuilt masks do not exist for them",
           "rows": n, "cases": len(cs), "cases_with_contact_for_the_expectation": with_contact,
           "expectation": EXPECTATION, "expectation_rule": f"share of a feature's activation at steps {EXPECT_STEPS[0]} to "
           f"{EXPECT_STEPS[-1]} within {CONTACT_NEAR_PX} px of a contact pixel, over the cases with a contact pixel, above "
           f"{EXPECT_MOSTLY}",
           "features_firing_mostly_near_contact_late": [r["feature"] for r in rows if r["fires_mostly_near_contact_late"]],
           "features": rows}
    write_new(target, out)
    md = ["# D36 stage A: blind names against the truths", "",
          f"Design: {DESIGN}. Pearson correlation of each feature's activation with each available truth over {n} rows "
          f"({len(cs)} cases x 32 steps x 4,096 pixels). Shadow and front object are unavailable for generated pictures.", "",
          "| Feature | Blind name | Sure | contact | edge | inside | floor | count | step | Largest | Late share near contact | "
          "Stage B |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        c = r["correlation"]
        md.append(f"| {r['feature']:03d} | {r['blind'].get('name', '')} | {r['blind'].get('sure', '')} | {c['contact']} | "
                  f"{c['edge']} | {c['inside']} | {c['floor']} | {c['count']} | {c['step']} | {r['largest_abs']} | "
                  f"{r['late_activation_share_within_2px_of_contact']} | {'yes' if r['in_stage_b'] else ''} |")
    md += ["", f"Expectation (registered): {EXPECTATION}. Features above {EXPECT_MOSTLY}: "
           f"{out['features_firing_mostly_near_contact_late'] or 'none'}.", ""]
    (top / "truths.md").write_text("\n".join(md))
    print(json.dumps({"features_firing_mostly_near_contact_late": out["features_firing_mostly_near_contact_late"]}), flush=True)


# ---------------------------------------------------------------------------------------------------------------------------------------
# stage B: the hook


class Perturber:
    """A forward pre-hook for conv_out: h' = h + sign * a_j(h) d_j for a feature, or h + sign * m(h) u for the random direction,
    or nothing for 'none'. Counts its calls."""

    def __init__(self, arm, sae, feats, device):
        import torch
        self.arm, self.sae = arm, sae
        self.calls, self.changed_pixels, self.pixels, self.delta_sq, self.h_sq = 0, 0, 0, 0.0, 0.0
        if arm == "none":
            self.kind, self.sign = "none", 0.0
            return
        name, op = arm.split("-")
        self.sign = OPS[op]
        top8 = feats["stage_b"]["top_features"]
        self.top8 = torch.as_tensor(top8, device=device)
        if name == "random":
            self.kind = "random"
            self.dir = torch.as_tensor(feats["stage_b"]["random_direction"], dtype=torch.float32, device=device)
        else:
            self.kind = "feature"
            self.j = int(feats["stage_b"]["arms"][name])
            self.dir = sae.W_dec[:, self.j].detach().float()

    def delta(self, x):
        """x (n, CH) float32 rows; the change to add, (n, CH)."""
        a = self.sae.activations(x)
        size = a[:, self.j] if self.kind == "feature" else a[:, self.top8].mean(1)
        return self.sign * size[:, None] * self.dir[None]

    def __call__(self, module, inputs):
        import torch
        self.calls += 1
        if self.kind == "none":
            return None
        h = inputs[0]
        n, c, H, W = h.shape
        with torch.no_grad():
            x = h.detach().float().permute(0, 2, 3, 1).reshape(-1, c)
            d = self.delta(x)
            self.changed_pixels += int((d.abs().sum(1) > 0).sum())
            self.pixels += x.shape[0]
            self.delta_sq += float((d.double() ** 2).sum())
            self.h_sq += float((x.double() ** 2).sum())
            h2 = (x + d).view(n, H, W, c).permute(0, 3, 1, 2).to(h.dtype).contiguous()
        return (h2,) + tuple(inputs[1:])

    def record(self):
        return {"arm": self.arm, "kind": self.kind, "sign": self.sign, "calls": self.calls,
                "feature": getattr(self, "j", None), "pixels_seen_when_changing": self.pixels,
                "share_of_pixels_changed": round(self.changed_pixels / self.pixels, 5) if self.pixels else None,
                "change_energy_over_hidden_energy": (self.delta_sq / self.h_sq) if self.h_sq else None}


def cmd_perturb(argv):
    import torch
    if len(argv) < 2 or argv[0] != "--perturb":
        raise SystemExit("usage: perturb --perturb <arm> --arm d13 sample <paper1_d13_layout_best.py sample flags>")
    arm, d13_argv = argv[1], argv[2:]
    if arm not in arms():
        raise SystemExit(f"unknown arm {arm}; arms are {arms()}")
    if d13_argv[:2] != ["--arm", "d13"] or d13_argv[2] != "sample":
        raise SystemExit("D36 perturbs D13's arm only (--arm d13 sample ...)")
    rest = d13_argv[3:]
    run = rest[rest.index("--run") + 1]
    k = int(rest[rest.index("--counts") + 1])
    limit = int(rest[rest.index("--limit") + 1]) if "--limit" in rest else None
    if k not in COUNTS_B or run != f"{PERT}/{arm}/c{k}" or limit != BATCH_LIMIT or "--seeds" in rest or "--root" in rest:
        raise SystemExit(f"D36 draws D13's try 0's first batch of count 1 or 2 into {PERT}/<arm>/c<k>: --counts k --limit "
                         f"{BATCH_LIMIT}, no --seeds, no --root")
    if rest[rest.index("--mode") + 1] != "b442-look-undo-both" or rest[rest.index("--side") + 1] != "touching" \
            or rest[rest.index("--set") + 1] != "evaluation":
        raise SystemExit("D13's recipe: --mode b442-look-undo-both --set evaluation --side touching")
    seeds = first_seeds(k, BATCH_LIMIT)
    if any(FORBIDDEN_SEEDS[0] <= s <= FORBIDDEN_SEEDS[1] for s in seeds):
        raise SystemExit("a seed in 90,000 to 91,999")
    folder = resolve(run)
    if (folder / f"count-{k}").exists() and any((folder / f"count-{k}").glob("*.png")):
        raise SystemExit(f"{folder} holds pictures; never overwrite")
    disc = resolve(DISC)
    feats = json.loads((disc / "features.json").read_text())
    if not feats.get("kept"):
        raise SystemExit("no dictionary was kept; stage B has no features")
    sys.path.insert(0, str(HERE))
    import paper1_late_band as plb
    import paper1_autoguide_look_undo as pal
    import paper1_d13_layout_best as d13
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sae, _ = load_sae(disc / "sae.pt", dev)
    pert = Perturber(arm, sae, feats, dev)
    hooked = set()

    def hooker(original):
        def make(nets_, model, k_, n, mode, empty, log):
            inner = original(nets_, model, k_, n, mode, empty, log)
            if id(model) not in hooked:
                hooked.add(id(model))
                model.conv_out.register_forward_pre_hook(pert)
            return inner
        return make

    real_cmd_sample = pal.cmd_sample

    def cmd_sample_perturbed(placement, w, rest_, steps=None):
        plb.late_masked_denoiser = hooker(plb.late_masked_denoiser)     # D35's position: around D13's layout_maker
        return real_cmd_sample(placement, w, rest_, steps)
    pal.cmd_sample = cmd_sample_perturbed
    t0 = time.time()
    d13.main(d13_argv)
    if len(hooked) != 1 or pert.calls == 0:
        raise SystemExit(f"D36: the hook sat on {len(hooked)} networks and saw {pert.calls} calls")
    rec = {"design": DESIGN, **pert.record(), "networks_hooked": len(hooked), "count": k, "batch": BATCH_LIMIT,
           "seconds": round(time.time() - t0, 1), "rule": "forward pre-hook on conv_out at every application of the correction "
           "network at every step; see the docstring", "argv": argv}
    write_new(folder / "perturb.json", rec)
    print(json.dumps({kk: rec[kk] for kk in ("arm", "calls", "share_of_pixels_changed", "change_energy_over_hidden_energy",
                                             "seconds")}), flush=True)


def cmd_identity(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    a = ap.parse_args(argv)
    if a.run != PERT:
        raise SystemExit(f"identity runs on {PERT}")
    top = resolve(a.run)
    target = top / "identity.json"
    if target.exists():
        raise SystemExit(f"{target} exists; refusing to overwrite")
    out, ok = {"rule": f"{PERT}/none's pictures against D35's ({D35}/c<k>/count-<k>) by file bytes; registered: seeds 0 to 7 of "
                       f"counts {COUNTS_B} identical", "per_count": {}}, True
    for k in COUNTS_B:
        seeds = first_seeds(k, BATCH_LIMIT)
        same = []
        for s in seeds:
            pa, pb = top / "none" / f"c{k}" / f"count-{k}" / f"{s:06d}.png", pic_path_d35(k, s)
            same.append(pa.is_file() and pb.is_file() and pa.read_bytes() == pb.read_bytes())
        summ = json.loads((top / "none" / f"c{k}" / "summary.json").read_text())
        d = summ.get("d13") or {}
        pj = json.loads((top / "none" / f"c{k}" / "perturb.json").read_text())
        checks = {"first_8_identical_to_d35": all(same[:IDENTITY_REGISTERED]), "summary_arm_d13": d.get("arm") == "d13",
                  "summary_layout_given": d.get("layout") == "given",
                  "layout_row_mismatches_zero": (d.get("layout_rows") or {}).get("mismatches") == 0,
                  "hook_installed_and_called": pj.get("calls", 0) > 0 and pj.get("kind") == "none"}
        out["per_count"][str(k)] = {"identical_first_8": sum(same[:IDENTITY_REGISTERED]), "identical_first_32": sum(same[:32]),
                                    "identical_all_128": sum(same), "differing": [s for s, v in zip(seeds, same) if not v],
                                    "hook_calls": pj.get("calls"), "checks": checks}
        ok = ok and all(checks.values())
    out["pass"] = ok
    write_new(target, out)
    print(json.dumps({k: {kk: v[kk] for kk in ("identical_first_8", "identical_first_32", "identical_all_128")}
                      for k, v in out["per_count"].items()} | {"pass": ok}), flush=True)
    if not ok:
        raise SystemExit("IDENTITY FAILED")


# ---------------------------------------------------------------------------------------------------------------------------------------
# read (the bar)


def bar(changes):
    """changes: {arm: {"counts_right": int, "contact": int}} (perturbed minus none, in cases). The design's only bar, per feature."""
    out = {}
    for r in range(1, TOP_FEATURES + 1):
        tests = {}
        for op in OPS:
            fa, ra = changes[f"f{r}-{op}"], changes[f"random-{op}"]
            for m in ("counts_right", "contact"):
                size, rsize = abs(fa[m]), abs(ra[m])
                tests[f"{op}/{m}"] = {"change": fa[m], "random_change": ra[m],
                                      "meets": size >= BAR_MIN_CASES and size >= BAR_TIMES_RANDOM * rsize}
        out[f"f{r}"] = {"tests": tests, "does_something": any(t["meets"] for t in tests.values())}
    return out


def cmd_read(argv):
    import torch
    from PIL import Image, ImageDraw
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    a = ap.parse_args(argv)
    if a.run != PERT:
        raise SystemExit(f"read runs on {PERT}")
    top = resolve(a.run)
    target = top / "d36-perturb-read.json"
    if target.exists():
        raise SystemExit(f"{target} exists; refusing to overwrite")
    idf = top / "identity.json"
    if not idf.is_file() or not json.loads(idf.read_text())["pass"]:
        raise SystemExit(f"{idf}: missing or failed; no reading before the identity holds")
    feats = json.loads((resolve(DISC) / "features.json").read_text())
    sys.path.insert(0, str(HERE))
    import paper1_sample as ps
    import paper1_count_read as pcr
    import paper1_best_sampler as pbs
    empty = ps.load_mean_empty(pcr.MEAN_EMPTY)
    counter = pbs.LearnedCounter(COUNTER)
    cs = cases_b()
    ks = [k for k, _ in cs]
    reads, pjs = {}, {}
    for arm in arms():
        paths = [top / arm / f"c{k}" / f"count-{k}" / f"{s:06d}.png" for k, s in cs]
        missing = [str(p) for p in paths if not p.is_file()]
        if missing:
            raise SystemExit(f"{arm}: {len(missing)} pictures missing, first {missing[:2]}")
        pjs[arm] = {str(k): json.loads((top / arm / f"c{k}" / "perturb.json").read_text()) for k in COUNTS_B}
        pics = pcr.load_paths(paths)
        touch = [bool(v) for v in ps.contact(pics, empty).tolist()]
        rc, bc = counter.counts(pics.numpy())
        right = [(int(r), int(b)) == (k, k) for r, b, k in zip(rc, bc, ks)]
        reads[arm] = {"touch": touch, "right": right, "counts": [(int(r), int(b)) for r, b in zip(rc, bc)],
                      "u8": (pics.numpy() * 255).round().astype(np.uint8)}
    base = reads["none"]
    table, changes = {}, {}
    for arm, r in reads.items():
        flips = {m: {"gained": sum(x and not y for x, y in zip(r[key], base[key])),
                     "lost": sum(y and not x for x, y in zip(r[key], base[key]))} for m, key in (("counts_right", "right"),
                                                                                                ("contact", "touch"))}
        table[arm] = {"counts_right": sum(r["right"]), "contact": sum(r["touch"]),
                      "per_count": {str(k): {"counts_right": sum(x for x, kk in zip(r["right"], ks) if kk == k),
                                             "contact": sum(x for x, kk in zip(r["touch"], ks) if kk == k)} for k in COUNTS_B},
                      "flips_deciding_nothing": flips,
                      "pictures_changed": int(sum(bool((r["u8"][i] != base["u8"][i]).any()) for i in range(len(cs)))),
                      "share_of_pixels_changed": [pjs[arm][str(k)]["share_of_pixels_changed"] for k in COUNTS_B],
                      "change_energy_over_hidden_energy": [pjs[arm][str(k)]["change_energy_over_hidden_energy"] for k in COUNTS_B]}
        changes[arm] = {"counts_right": table[arm]["counts_right"] - table["none"]["counts_right"],
                        "contact": table[arm]["contact"] - table["none"]["contact"]}
    verdicts = bar(changes)
    sheets = {}
    Z = 2
    T = 64 * Z
    for arm in arms():
        if arm == "none":
            continue
        cols, gap = 8, 6
        wcell = 3 * T + 2 * 2 + gap
        im = Image.new("RGB", (cols * wcell + gap, 24 + (len(cs) // cols) * (T + 16 + gap)), (255, 255, 255))
        d = ImageDraw.Draw(im)
        d.text((gap, 4), f"{arm}: before (none) | after | changed pixels (largest channel difference, 0 black to 255 white); 64 "
                         f"cases, counts 1 then 2, seeds ascending", fill=(0, 0, 0))
        for i, (k, s) in enumerate(cs):
            b, aft = base["u8"][i], reads[arm]["u8"][i]
            diff = np.abs(b.astype(np.int16) - aft.astype(np.int16)).max(2).astype(np.uint8)
            x0 = gap + (i % cols) * wcell
            y0 = 24 + (i // cols) * (T + 16 + gap)
            for q, tile in enumerate((b, aft, np.repeat(diff[..., None], 3, 2))):
                im.paste(Image.fromarray(np.kron(tile, np.ones((Z, Z, 1), np.uint8))), (x0 + q * (T + 2), y0))
            d.text((x0, y0 + T + 1), f"c{k} {s}  {'R' if base['right'][i] else '-'}{'T' if base['touch'][i] else '-'} -> "
                                     f"{'R' if reads[arm]['right'][i] else '-'}{'T' if reads[arm]['touch'][i] else '-'}",
                   fill=(0, 0, 0))
        sheets[arm] = top / f"sheet-{arm}.png"
        im.save(sheets[arm])
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
    names = [x for x in arms() if x != "none"]
    for axx, m in zip(ax, ("counts_right", "contact")):
        vals = [changes[x][m] for x in names]
        axx.bar(range(len(names)), vals, color=["#7f7f7f" if x.startswith("random") else
                                                 ("#1f4e79" if x.endswith("zero") else "#b55d00") for x in names])
        for yv in (BAR_MIN_CASES, -BAR_MIN_CASES):
            axx.axhline(yv, color="#b22222", ls="--", lw=1)
        axx.axhline(0, color="k", lw=0.5)
        axx.set_xticks(range(len(names)))
        axx.set_xticklabels(names, rotation=60, fontsize=7)
        axx.set_ylabel(f"change in {m.replace('_', ' ')} (cases of 64), perturbed minus none")
        axx.set_title(f"{m.replace('_', ' ')}: none has {table['none'][m]} of 64; dashed: +-{BAR_MIN_CASES} cases", fontsize=9)
    fig.tight_layout()
    fig.savefig(top / "d36-changes.png", dpi=130)
    plt.close(fig)
    out = {"design": DESIGN, "cases": [f"count-{k}/{s:06d}" for k, s in cs],
           "reads": "contact: paper1_sample.contact (some red pixel within 1 pixel of some blue pixel); counts: the learned counter "
                    "(P1-ai) as paper1_d33_regions.pixel_and_counts; counts right = (red, blue) == (k, k)",
           "bar": f"a feature does something when, for zeroing or doubling, |change| in counts right or contact >= {BAR_MIN_CASES} "
                  f"cases and >= {BAR_TIMES_RANDOM} x |the random direction's change| under the same operation on the same measure",
           "features": {f"f{r + 1}": j for r, j in enumerate(feats["stage_b"]["top_features"])},
           "table": table, "changes": changes, "bar_per_feature": verdicts,
           "figures": {"changes": str(top / "d36-changes.png"), "sheets": {k: str(v) for k, v in sheets.items()}}}
    write_new(target, out)
    md = ["# D36 stage B: each feature set to zero and doubled", "",
          f"Design: {DESIGN}. 64 cases (the first 32 seeds of counts 1 and 2), D13's recipe, one try; the hook changes the hidden "
          f"layer at every application of the correction network. none: counts right {table['none']['counts_right']}, contact "
          f"{table['none']['contact']} of 64.", "",
          "| Perturbation | Feature | Counts right | Change | Contact | Change | Pictures changed | Pixels changed (c1, c2) |",
          "|---|---|---|---|---|---|---|---|"]
    for arm in arms():
        t = table[arm]
        fid = feats["stage_b"]["arms"].get(arm.split("-")[0], "") if arm.startswith("f") else ""
        md.append(f"| {arm} | {fid} | {t['counts_right']} | {changes[arm]['counts_right']:+d} | {t['contact']} | "
                  f"{changes[arm]['contact']:+d} | {t['pictures_changed']} | {t['share_of_pixels_changed']} |")
    md += ["", f"Bar: {out['bar']}.", "", "| Feature | zero, counts | zero, contact | double, counts | double, contact | Does something |",
           "|---|---|---|---|---|---|"]
    for f_, v in verdicts.items():
        t = v["tests"]
        md.append(f"| {f_} ({out['features'][f_]}) | " + " | ".join(
            f"{t[x]['change']:+d} vs {t[x]['random_change']:+d}{' meets' if t[x]['meets'] else ''}"
            for x in ("zero/counts_right", "zero/contact", "double/counts_right", "double/contact")) +
            f" | {'yes' if v['does_something'] else 'no measurable effect'} |")
    md += ["", f"Figures: `{top / 'd36-changes.png'}`; one sheet per perturbation, `{top}/sheet-<perturbation>.png`.", ""]
    (top / "d36-perturb-read.md").write_text("\n".join(md))
    print(json.dumps({"none": {m: table["none"][m] for m in ("counts_right", "contact")}, "changes": changes,
                      "does_something": {f_: v["does_something"] for f_, v in verdicts.items()}}), flush=True)


# ---------------------------------------------------------------------------------------------------------------------------------------
# selftest (CPU, synthetic)


def cmd_selftest(argv):
    import torch
    torch.manual_seed(0)
    SAE = make_sae_class()
    sae = SAE(64, 8)
    sae.init(torch.zeros(CH), 2.0, 1)
    sae.eval().requires_grad_(False)
    feats = {"stage_b": {"top_features": list(range(8)), "arms": {f"f{r + 1}": r for r in range(8)},
                         "random_direction": list(np.random.default_rng(RANDOM_SEED).normal(size=CH) /
                                                  np.linalg.norm(np.random.default_rng(RANDOM_SEED).normal(size=CH)))}}
    h = torch.randn(2, CH, 64, 64)
    conv = torch.nn.Conv2d(CH, 3, 3, padding=1)
    y0 = conv(h)
    for arm in arms():
        p = Perturber(arm, sae, feats, torch.device("cpu"))
        handle = conv.register_forward_pre_hook(p)
        y = conv(h)
        handle.remove()
        if arm == "none":
            assert torch.equal(y, y0), "none changed the output"
            continue
        x = h.permute(0, 2, 3, 1).reshape(-1, CH)
        a = sae.activations(x)
        if arm.startswith("f"):
            j = feats["stage_b"]["arms"][arm.split("-")[0]]
            want = x + OPS[arm.split("-")[1]] * a[:, j:j + 1] * sae.W_dec[:, j][None]
            if arm.endswith("zero"):
                # zeroing removes the feature's own length along d_j (other features may move under top-k)
                assert float((x - want).norm(dim=1).max() - a[:, j].max()) < 1e-4
        else:
            m = a[:, :8].mean(1)
            u = torch.as_tensor(feats["stage_b"]["random_direction"], dtype=torch.float32)
            want = x + OPS[arm.split("-")[1]] * m[:, None] * u[None]
            assert abs(float(u.norm()) - 1) < 1e-5
        y_want = conv(want.view(2, 64, 64, CH).permute(0, 3, 1, 2))
        assert torch.allclose(y, y_want, atol=1e-4), arm
    ch = {a: {"counts_right": 0, "contact": 0} for a in arms()}
    ch["f1-zero"] = {"counts_right": -5, "contact": 0}
    ch["random-zero"] = {"counts_right": 1, "contact": 0}
    ch["f2-double"] = {"counts_right": 6, "contact": 0}
    ch["random-double"] = {"counts_right": 3, "contact": 0}
    ch["f3-zero"] = {"counts_right": 0, "contact": 4}
    v = bar(ch)
    assert v["f1"]["does_something"] and not v["f2"]["does_something"] and not v["f3"]["does_something"], v
    ch["random-double"] = {"counts_right": -2, "contact": 0}
    ch["f2-double"] = {"counts_right": 6, "contact": 0}
    assert bar(ch)["f2"]["does_something"]
    print("selftest: hook, random direction and bar behave as written", flush=True)


def main():
    argv = sys.argv[1:]
    if not argv:
        raise SystemExit("usage: paper1_d36_discovery.py discover|truths|perturb|identity|read|selftest ...")
    cmd = {"discover": cmd_discover, "truths": cmd_truths, "perturb": cmd_perturb, "identity": cmd_identity, "read": cmd_read,
           "selftest": cmd_selftest}.get(argv[0])
    if cmd is None:
        raise SystemExit(f"unknown command {argv[0]}")
    cmd(argv[1:])


if __name__ == "__main__":
    main()
