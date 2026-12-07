#!/usr/bin/env python3
"""Paper 1, design D44b: D44 with late weight 0, autoguidance and four tries with a pick, on both sides
(artifacts/notes/paper-1-investigation/review-experiment-designs.md, section "D44b: D44 with late weight 0, autoguidance and four
tries with a pick, on both sides", under "2026-12-07 10:25 UTC: D44b ... and D44c ...", commit 0f73b4ab; the owner's yes, joint side
included, at 0d07c7f0). The question, the bar, the identities and the prediction are the design's and are copied into the constants
below before any picture is drawn; this file writes numbers and the comparisons against the bar, not a verdict. It imports
paper1_d44.py, paper1_sample.py and paper1_interaction.py and changes none of them. With --split d44c the same parts run on D44c's
networks (the design's second comparison, read separately), folders paper1-d44cb-* in place of paper1-d44b-*.

What is reused, unchanged: D44's five networks (the digit, colour and unconditioned experts, the correction's interaction.pt, the joint
model's read snapshot), seeds, scorer, FID network and references, copying measure.

The three parts (the design's "What is added"):
  Late weight 0     the correction's second application is multiplied by LATE_WEIGHT on sampler steps 16 to 31 (both Heun
                    evaluations of step i carry i, paper1_late_band's rule); the first application stays on every step. At weight 0
                    the second application is not evaluated on those steps (its product with 0 adds nothing), which the call
                    counts show. The joint model has no second application.
  Autoguidance      each network's guess d becomes torch.lerp(g, d, w) = g + w (d - g) with g its guide's guess at the same input,
                    noise level and label, w = 1.5, on evaluations whose sampler step is 23 to 31 (P1-dk's weight and window,
                    paper1_autoguide_look_undo.py's Guided). Placement a on the correction's side: the three experts are guided, so
                    the plain sum and both applications of the correction read the guided guesses. The joint model is guided by its
                    own guide; the plain sum (beside) by the experts' guides. The guides: each network's D44 training rerun with the
                    same command, data, seed and length setting (2,000,896 images, the learning-rate ramp identical), stopped at
                    250,880 images by EDM2's own slice (paper1_d30_edm2_train.py with D30_MODE=d5, which changes nothing), keeping
                    the 0.100 EMA snapshot at 250,880 (network-snapshot-0000250-0.100.pkl), an eighth of the run as P1-di's guides.
  Four tries, pick  try j of picture i uses D44's seed + 1,000,000 j (try 0 is D44's seed); the pick takes the first try the pick
                    classifier calls right on both digit and colour, else try 0 (D9's rule shape). Every try is drawn.
The pick classifier: a two-head CNN (digit, colour) on the colour picture (28 x 28 x 3 on 0 to 1), trained only on the split's
training pictures (the nine tenths not held out, seen combinations only), seed PICK_SEED, PICK_EPOCHS epochs of Adam. Its pick
check, deciding nothing, is its both-right rate on the 10,000 real unseen-pair test pictures, written before sampling.

Identities (the design's):
  (a) late weight 1, autoguidance weight 1 (guides loaded and evaluated in the window) and try 0 only reproduce D44's correction
      pictures byte for byte; the same for the joint model at weight 1. Checked on the 8 identity combinations, each drawn as D44 drew
      it (its whole batch of 100 seeds), against D44's saved pictures: 800 per side.
  (b) each guide's network weights at 250,880 images against D44's own training-state file at 250,880 images (D44 kept a
      training-state every 250,880 images; training-state-0000250.pt), relative L2 difference at most GUIDE_TOL (1e-6). If D44's file
      is missing, the check is reported as not possible.

Subcommands (outputs under /datasets/mmolefe/poe_repair_min/paper1/<run>/; nothing is overwritten):
  guide-train   --model digit | colour | uncond | joint: the rerun to 250,880 images, then identity (b); exits 1 if (b) fails
  pick-train    the pick classifier and its check
  identity      identity (a), both sides; exits 1 if any picture differs
  sample        --system corr | joint | plain, --set unseen | seen: four tries, the pick, the call counts
  read          the decision read on the picked sets, try 0 alone, the plain sum, each side's D44 number, the bar's comparisons
Usage: launch_d44bc.sh holds the real lines.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paper1_d44 as d44  # noqa: E402
import paper1_sample as ps  # noqa: E402
import paper1_interaction as pi  # noqa: E402

DEV = d44.DEV
ROOT = d44.ROOT

# The three parts, fixed before anything is drawn
LATE_WEIGHT, LATE_STEPS = 0.0, range(16, 32)
GUIDE_WEIGHT, GUIDE_STEPS = 1.5, range(23, 32)
GUIDE_NIMG = 250880
TRIES, TRY_OFFSET = 4, 1000000
GUIDE_TOL = 1e-6
PICK_SEED, PICK_EPOCHS, PICK_BATCH, PICK_LR = 0, 3, 128, 1e-3

# The bar, copied from the design before any picture is drawn:
#   "The correction's picked set against the joint model's picked set, on the share of the 5,000 unseen pictures with both right,
#    bootstrap over the 50 combinations. Supports the correction: ahead by at least 0.05 with the 95 percent interval above 0, and its
#    unseen FID no more than 10 percent above the joint model's. Against: the joint model ahead by at least 0.05. Null: otherwise. The
#    copying rule as in D14 and D30: a side above 0.10 cannot carry the claim."
BAR_LEAD, BAR_FID_RATIO, COPY_LIMIT = 0.05, 1.10, 0.10
BAR_TEXT = d44.BAR_TEXT
PREDICTION = ("the pick lifts both sides and the weaker more: correction about 0.93, joint model about 0.90, plain sum about 0.85, a "
              "null; a surprise would be the correction ahead by 0.10 or more")
DESIGN = "review-experiment-designs.md, D44b (commit 0f73b4ab); the owner's yes at 0d07c7f0"


def prefix():
    return d44.SPLITS[d44.SPLIT]["prefix"] + "b"


def guide_folder(model):
    """The guides sampled with: built from the EMA stored in D44's (or D44c's) own training-state at 250,880 images."""
    return ROOT / f"{prefix()}-guides-d44state" / model


def guide_path(model):
    return guide_folder(model) / f"network-snapshot-{GUIDE_NIMG // 1000:07d}-{d44.EMA_SUFFIX}.pkl"


def guides_pass():
    """Identity (b) for the guides sampled with; stops the run unless all four passed."""
    for m in ("digit", "colour", "uncond", "joint"):
        f = guide_folder(m) / "guide-identity.json"
        if not f.exists() or json.loads(f.read_text())["passes"] is not True:
            raise SystemExit(f"identity (b) has not passed for the {m} guide ({f})")


def write_json(path, obj):
    d44.write_json(path, obj)


# ---------------------------------------------------------------------------------------------------------------------------------------
# guides


def relative_and_max(a, b):
    num = den = 0.0
    worst = 0.0
    for x, y in zip(a, b):
        x, y = x.double(), y.double()
        num += float(((x - y) ** 2).sum())
        den += float((x ** 2).sum())
        worst = max(worst, float((x - y).abs().max()))
    return (num / max(den, 1e-300)) ** 0.5, worst


def cmd_guide_train(args):
    folder = d44.new_folder(args.run)
    snap = folder / "edm2" / f"network-snapshot-{GUIDE_NIMG // 1000:07d}-{d44.EMA_SUFFIX}.pkl"
    if not snap.exists():
        data = ROOT / d44.DATA_RUN / f"{args.model}.zip"
        cmd = d44.edm2_command(folder / "edm2", data, args.model, script=d44.D30_TRAIN_SCRIPT)
        env = dict(os.environ, M7_NIMG=str(d44.NIMG), M10_SNAPSHOT_AT=str(GUIDE_NIMG), D30_MODE="d5", D30_SLICE_NIMG=str(GUIDE_NIMG))
        print(json.dumps({"stage": "d44b-guide", "model": args.model, "command": cmd, "slice": GUIDE_NIMG}), flush=True)
        begin = time.time()
        with open(folder / "train.log", "a") as log:
            rc = subprocess.run(cmd, cwd=str(d44.EDM2_DIR), env=env, stdout=log, stderr=subprocess.STDOUT).returncode
        if rc != 0 or not snap.exists():
            raise SystemExit(f"guide training exited {rc} or wrote no {snap}; see {folder / 'train.log'}")
        write_json(folder / "train.json", {"model": args.model, "snapshot": str(snap), "seconds": round(time.time() - begin, 1),
                                           "command": cmd, "env": {k: env[k] for k in ("M7_NIMG", "M10_SNAPSHOT_AT", "D30_MODE", "D30_SLICE_NIMG")},
                                           "device": ps.device_name()})
    mine = folder / "edm2" / f"training-state-{GUIDE_NIMG // 1000:07d}.pt"
    theirs = ROOT / d44.TRAIN_RUN / args.model / "edm2" / f"training-state-{GUIDE_NIMG // 1000:07d}.pt"
    rec = {"rule": f"network weights ('net') of the rerun's training-state at {GUIDE_NIMG} images against D44's own, relative L2 at most "
                   f"{GUIDE_TOL}", "rerun": str(mine), "d44": str(theirs), "tolerance": GUIDE_TOL}
    if not theirs.exists():
        rec.update(possible=False, passes=None, note="D44's training-state at 250,880 images does not exist; the check is not possible")
    else:
        ps.use_edm2(d44.EDM2_DIR)                            # EDM2's training-state pickles name its dnnlib and torch_utils
        a = torch.load(mine, map_location="cpu", weights_only=False)["net"]
        b = torch.load(theirs, map_location="cpu", weights_only=False)["net"]
        keys = [k for k in a if torch.is_tensor(a[k])]
        rel, worst = relative_and_max([a[k] for k in keys], [b[k] for k in keys])
        rec.update(possible=True, tensors=len(keys), relative_l2=rel, max_abs_difference=worst, passes=rel <= GUIDE_TOL)
    write_json(folder / "guide-identity.json", rec)
    print(json.dumps(rec), flush=True)                       # recorded, not stopping: identity and sample refuse unless all pass


def cmd_guide_diagnostic(args):
    """Why identity (b) fails, deciding nothing. (1) The two commands, D44's (snapshots at the quarters, a stop budget) and the
    guide's (a snapshot at 250,880, EDM2's slice at 250,880), both deterministic, 4,096 images on the digit zip: network weights
    equal or not. (2) D44's own command twice with EDM2's default non-deterministic kernels, 4,096 images: how far two runs of
    one command drift apart in 16 updates."""
    folder = d44.new_folder(args.run)
    if (folder / "guide-diagnostic.json").exists():
        raise SystemExit("guide-diagnostic.json exists")
    ps.use_edm2(d44.EDM2_DIR)
    data = ROOT / d44.DATA_RUN / "digit.zip"
    base = dict(os.environ, M7_NIMG=str(d44.NIMG))
    runs = {"d44-command-deterministic": (d44.D30_TRAIN_SCRIPT, dict(base, D30_MODE="d5", D30_DETERMINISTIC="1",
                                                                     M10_SNAPSHOT_AT=",".join(map(str, d44.QUARTERS)),
                                                                     M10_STOP_AFTER_SECONDS=str(22 * 3600))),
            "guide-command-deterministic": (d44.D30_TRAIN_SCRIPT, dict(base, D30_MODE="d5", D30_DETERMINISTIC="1",
                                                                       M10_SNAPSHOT_AT=str(GUIDE_NIMG), D30_SLICE_NIMG=str(GUIDE_NIMG))),
            "d44-command-default-1": (d44.RAMP_SCRIPT, dict(base, M10_SNAPSHOT_AT=",".join(map(str, d44.QUARTERS)),
                                                            M10_STOP_AFTER_SECONDS=str(22 * 3600))),
            "d44-command-default-2": (d44.RAMP_SCRIPT, dict(base, M10_SNAPSHOT_AT=",".join(map(str, d44.QUARTERS)),
                                                            M10_STOP_AFTER_SECONDS=str(22 * 3600)))}
    nets = {}
    for name, (script, env) in runs.items():
        cmd = d44.edm2_command(folder / name, data, "digit", duration=4096, status=1024, snapshot=4096, checkpoint=4096, script=script)
        with open(folder / f"{name}.log", "a") as log:
            rc = subprocess.run(cmd, cwd=str(d44.EDM2_DIR), env=env, stdout=log, stderr=subprocess.STDOUT).returncode
        if rc != 0:
            raise SystemExit(f"{name} exited {rc}")
        st = torch.load(folder / name / "training-state-0000004.pt", map_location="cpu", weights_only=False)["net"]
        nets[name] = [st[k] for k in st if torch.is_tensor(st[k])]
    rel1, max1 = relative_and_max(nets["d44-command-deterministic"], nets["guide-command-deterministic"])
    rel2, max2 = relative_and_max(nets["d44-command-default-1"], nets["d44-command-default-2"])
    out = {"deciding": "nothing", "images": 4096, "updates": 16,
           "two_commands_deterministic": {"relative_l2": rel1, "max_abs_difference": max1},
           "one_command_twice_default_kernels": {"relative_l2": rel2, "max_abs_difference": max2}}
    for m in ("digit", "colour", "uncond", "joint"):
        f = ROOT / f"{prefix()}-guides" / m / "guide-identity.json"
        if f.exists():
            out[f"identity_b_{m}"] = json.loads(f.read_text())
    write_json(folder / "guide-diagnostic.json", out)
    print(json.dumps(out), flush=True)


def ema_from_state(state, template_pkl):
    """The 0.100 EMA network exactly as EDM2's snapshot writer makes it at that training state (training_loop.py: ema.get() copies
    the training network's buffers into each EMA network, phema.py PowerFunctionEMA.get; then the network is deep-copied, moved to
    the CPU, put in eval mode and cast to float16). The network object comes from template_pkl (a snapshot of the same run, same
    architecture); every parameter comes from the state's stored EMA and every buffer from the state's training network."""
    import copy
    import pickle
    with open(template_pkl, "rb") as f:
        data = pickle.load(f)
    net = copy.deepcopy(data["ema"]).float()
    stds = list(state["ema"]["stds"])
    idx = [round(float(x), 3) for x in stds].index(float(d44.EMA_SUFFIX))
    net.load_state_dict(state["ema"]["emas"][idx])
    with torch.no_grad():
        for name, buf in net.named_buffers():
            buf.copy_(state["net"][name])
    data["ema"] = net.cpu().eval().requires_grad_(False).to(torch.float16)
    return data


def tensors_equal(a, b):
    sa, sb = a.state_dict(), b.state_dict()
    return sa.keys() == sb.keys() and all(torch.equal(sa[k], sb[k]) for k in sa)


def cmd_guide_build(args):
    """A guide from the EMA stored in the network's own training-state at 250,880 images (the supervisor's decision after the
    reruns failed identity (b)), and identity (b) against that stored state, which must be exact."""
    import pickle
    folder = d44.new_folder(args.run)
    out = folder / f"network-snapshot-{GUIDE_NIMG // 1000:07d}-{d44.EMA_SUFFIX}.pkl"
    ps.use_edm2(d44.EDM2_DIR)
    src = ROOT / d44.TRAIN_RUN / args.model / "edm2"
    state_path = src / f"training-state-{GUIDE_NIMG // 1000:07d}.pt"
    template = src / f"network-snapshot-{d44.NIMG // 1000:07d}-{d44.EMA_SUFFIX}.pkl"
    state = torch.load(state_path, map_location="cpu", weights_only=False)
    if not out.exists():
        data = ema_from_state(state, template)
        tmp = folder / "guide.pkl.tmp"
        with open(tmp, "wb") as f:
            pickle.dump(data, f)
        tmp.replace(out)
    with open(out, "rb") as f:
        guide = pickle.load(f)["ema"]
    # identity (b): every parameter equals the stored 0.100 EMA cast to float16, every buffer the stored training network's
    idx = [round(float(x), 3) for x in state["ema"]["stds"]].index(float(d44.EMA_SUFFIX))
    stored, gs = state["ema"]["emas"][idx], guide.state_dict()
    params = dict(guide.named_parameters())
    bad = [k for k in gs if not torch.equal(gs[k], (stored[k] if k in params else state["net"][k]).to(gs[k].dtype))]
    rec = {"rule": "every parameter of the guide equals the 0.100 EMA stored in the training-state at 250,880 images cast to float16, "
                   "every buffer the stored training network's (EDM2's snapshot writer's arithmetic)",
           "state": str(state_path), "template": str(template), "guide": str(out), "tensors": len(gs), "tensors_differing": len(bad),
           "passes": not bad}
    rerun_state = ROOT / f"{prefix()}-guides" / args.model / "edm2" / f"training-state-{GUIDE_NIMG // 1000:07d}.pt"
    rerun_snap = ROOT / f"{prefix()}-guides" / args.model / "edm2" / f"network-snapshot-{GUIDE_NIMG // 1000:07d}-{d44.EMA_SUFFIX}.pkl"
    if rerun_state.exists() and rerun_snap.exists():           # the builder against EDM2's own writer, on the reruns
        built = ema_from_state(torch.load(rerun_state, map_location="cpu", weights_only=False), template)["ema"]
        with open(rerun_snap, "rb") as f:
            written = pickle.load(f)["ema"]
        rec["builder_check"] = {"rule": "the builder applied to a rerun's training-state at 250,880 images equals the snapshot EDM2 "
                                        "wrote at that moment, tensor for tensor", "equal": tensors_equal(built, written)}
        rec["passes"] = rec["passes"] and rec["builder_check"]["equal"]
    else:
        rec["builder_check"] = {"note": "no rerun of this network exists, so the builder is not checked against EDM2's writer here"}
    old = ROOT / f"{prefix()}-guides" / args.model / "guide-identity.json"
    if old.exists():
        rec["reruns_identity_b"] = json.loads(old.read_text())
    write_json(folder / "guide-identity.json", rec)
    print(json.dumps({k: v for k, v in rec.items() if k != "reruns_identity_b"}), flush=True)
    if not rec["passes"]:
        raise SystemExit(f"identity (b) failed for the {args.model} guide built from the stored state")


# ---------------------------------------------------------------------------------------------------------------------------------------
# the pick


class PickNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.f = nn.Sequential(nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                               nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                               nn.Flatten(), nn.Linear(64 * 7 * 7, 128), nn.ReLU())
        self.digit, self.colour = nn.Linear(128, 10), nn.Linear(128, 10)

    def forward(self, x):
        h = self.f(x)
        return self.digit(h), self.colour(h)


def as_input(x):
    return torch.from_numpy(np.ascontiguousarray(x)).permute(0, 3, 1, 2).float() / 255.0


@torch.no_grad()
def pick_predict(net, x):
    dg, co = [], []
    for i in range(0, len(x), 1000):
        a, b = net(as_input(x[i:i + 1000]).to(DEV))
        dg.append(a.argmax(1).cpu())
        co.append(b.argmax(1).cpu())
    return torch.cat(dg).numpy(), torch.cat(co).numpy()


def load_pick():
    net = PickNet().to(DEV)
    net.load_state_dict(torch.load(ROOT / f"{prefix()}-pick" / "pick.pt", map_location=DEV))
    return net.eval()


def cmd_pick_train(args):
    folder = d44.new_folder(args.run)
    if (folder / "pick.pt").exists():
        print(json.dumps({"already_trained": str(folder / "pick.pt")}), flush=True)
        return
    d = d44.load_data()
    tr = d["train_idx"]
    x, yd, yc = as_input(d["train_x"][tr]), torch.from_numpy(d["train_digit"][tr]), torch.from_numpy(d["train_colour"][tr])
    torch.manual_seed(PICK_SEED)
    net = PickNet().to(DEV)
    opt = torch.optim.Adam(net.parameters(), lr=PICK_LR)
    gen = torch.Generator().manual_seed(PICK_SEED)
    for epoch in range(PICK_EPOCHS):
        order = torch.randperm(len(x), generator=gen)
        for i in range(0, len(x), PICK_BATCH):
            b = order[i:i + PICK_BATCH]
            a, c = net(x[b].to(DEV))
            loss = F.cross_entropy(a, yd[b].to(DEV)) + F.cross_entropy(c, yc[b].to(DEV))
            opt.zero_grad()
            loss.backward()
            opt.step()
        print(json.dumps({"epoch": epoch + 1, "last_loss": round(float(loss), 5)}), flush=True)
    net.eval()
    torch.save(net.state_dict(), folder / "pick.pt")
    out = {"trained_on": f"{d44.DATA_RUN} train_idx ({len(tr)} seen-half training pictures)", "deciding": "nothing"}
    for name, xs, cs in (("unseen", d["test_unseen_x"], d["test_unseen_colour"]), ("seen", d["test_seen_x"], d["test_seen_colour"])):
        dg, co = pick_predict(net, xs)
        out[name] = {"pictures": int(len(xs)), "digit_right": round(float((dg == d["test_digit"]).mean()), 5),
                     "colour_right": round(float((co == cs).mean()), 5),
                     "both_right": round(float(((dg == d["test_digit"]) & (co == cs)).mean()), 5)}
    write_json(folder / "pick-check.json", out)
    print(json.dumps(out), flush=True)


# ---------------------------------------------------------------------------------------------------------------------------------------
# denoisers (counting network calls: pictures times networks evaluated)


class Calls:
    def __init__(self):
        self.n = 0

    def add(self, pictures, networks=1):
        self.n += pictures * networks


def guided(net, guide, x, sv, lab, i, w, calls):
    d = net(x, sv, lab)
    calls.add(len(x))
    if guide is not None and i in GUIDE_STEPS:
        g = guide(x, sv, lab)
        calls.add(len(x))
        d = torch.lerp(g.to(d.dtype), d, w)
    return d


def corr_b(nets, guides, model, digit, colour, n, lw, w, calls):
    """D44's correction denoiser (applications 2) with the second application times lw on steps 16 to 31 and the experts guided."""
    la = F.one_hot(torch.full((n,), digit, device=DEV), 10).float()
    lb = F.one_hot(torch.full((n,), colour, device=DEV), 10).float()
    cond = torch.cat([la, lb], 1)
    gs = guides or (None, None, None)

    def denoise(x, s, step, second=False):
        i, sv = int(step), s.expand(len(x))
        d_r = guided(nets[0], gs[0], x, sv, la, i, w, calls)
        d_b = guided(nets[1], gs[1], x, sv, lb, i, w, calls)
        d_e = guided(nets[2], gs[2], x, sv, None, i, w, calls)
        d = pi.combined(d_r, d_b, d_e, model(x, sv, cond, d_r, d_b, d_e), 1.0)
        calls.add(len(x))
        if i in LATE_STEPS and lw == 0.0:
            return d
        plain = pi.combined(d_r, d_b, d_e)
        half = (d - plain) / 2
        c2 = model(x, sv, cond, d_r + half, d_b + half, d_e)
        calls.add(len(x))
        if i in LATE_STEPS:
            c2 = c2 * lw
        return d + c2
    return denoise


def plain_b(nets, guides, digit, colour, n, w, calls):
    la = F.one_hot(torch.full((n,), digit, device=DEV), 10).float()
    lb = F.one_hot(torch.full((n,), colour, device=DEV), 10).float()

    def denoise(x, s, step, second=False):
        i, sv = int(step), s.expand(len(x))
        return pi.combined(guided(nets[0], guides[0], x, sv, la, i, w, calls), guided(nets[1], guides[1], x, sv, lb, i, w, calls),
                           guided(nets[2], guides[2], x, sv, None, i, w, calls))
    return denoise


def joint_b(net, guide, digit, colour, n, w, calls):
    lab = d44.label20(torch.full((n,), digit, device=DEV), torch.full((n,), colour, device=DEV))

    def denoise(x, s, step, second=False):
        return guided(net, guide, x, s.expand(len(x)), lab, int(step), w, calls).float()
    return denoise


def load_side(system):
    """The networks a side samples with: D44's, and their guides."""
    ps.use_edm2(d44.EDM2_DIR)
    if system == "joint":
        vj = json.loads((ROOT / d44.TRAIN_RUN / "joint" / "validation.json").read_text())
        net, _ = ps.load_net(vj["read_snapshot"])
        guide, _ = ps.load_net(guide_path("joint"))
        return {"net": net, "guide": guide, "paths": [vj["read_snapshot"], str(guide_path("joint"))]}
    nets, paths = d44.load_experts()
    guides = [ps.load_net(guide_path(m))[0] for m in ("digit", "colour", "uncond")]
    side = {"nets": nets, "guides": guides, "paths": paths + [str(guide_path(m)) for m in ("digit", "colour", "uncond")]}
    if system == "corr":
        side["model"], _ = d44.load_delta(ROOT / d44.TRAIN_RUN / "corr" / "interaction.pt")
        side["paths"].append(str(ROOT / d44.TRAIN_RUN / "corr" / "interaction.pt"))
    return side


def make(system, side, digit, colour, n, calls, lw=LATE_WEIGHT, w=GUIDE_WEIGHT):
    if system == "corr":
        return corr_b(side["nets"], side["guides"], side["model"], digit, colour, n, lw, w, calls)
    if system == "plain":
        return plain_b(side["nets"], side["guides"], digit, colour, n, w, calls)
    return joint_b(side["net"], side["guide"], digit, colour, n, w, calls)


# ---------------------------------------------------------------------------------------------------------------------------------------
# identity (a), sampling


@torch.no_grad()
def cmd_identity(args):
    folder = d44.new_folder(args.run)
    out = folder / "identity.json"
    if out.exists() and json.loads(out.read_text())["identity_passes"]:
        print(json.dumps({"already_passed": str(out)}), flush=True)
        return
    guides_pass()
    seeds = json.loads(d44.SPLITS_JSON.read_text())["seeds"]["unseen"]
    combos = [(d, c) for d, c, _ in json.loads(d44.SPLITS_JSON.read_text())["identity_seeds"]]
    rows, ok = [], True
    for system in ("corr", "joint"):
        side = load_side(system)
        for d, c in combos:
            ss = [s for dd, cc, s in seeds if (dd, cc) == (d, c)]
            imgs = d44.crop28(d44.decode(d44.draw(make(system, side, d, c, len(ss), Calls(), lw=1.0, w=1.0), ss)))
            ref = np.stack([np.asarray(Image.open(ROOT / d44.SAMPLE_RUN / system / "unseen" / f"d{d}c{c}" / f"{s:06d}.png").convert("RGB"))
                            for s in ss])
            differ = int((imgs != ref).any(axis=(1, 2, 3)).sum())
            ok &= differ == 0
            rows.append({"system": system, "digit": d, "colour": c, "pictures": len(ss), "pictures_differing": differ,
                         "max_abs_pixel_difference": int(np.abs(imgs.astype(int) - ref.astype(int)).max())})
            print(json.dumps(rows[-1]), flush=True)
    write_json(out, {"identity_passes": ok, "rule": "late weight 1, autoguidance weight 1 (guides evaluated on steps 23 to 31), try 0: "
                                                    "each identity combination's 100 pictures equal D44's saved pictures byte for byte",
                     "rows": rows})
    if not ok:
        raise SystemExit("identity (a) failed")


@torch.no_grad()
def cmd_sample(args):
    folder = d44.new_folder(args.run)
    if (folder / f"{args.set}-picked.npz").exists():
        print(json.dumps({"already_sampled": str(folder)}), flush=True)
        return
    guides_pass()
    if not json.loads((ROOT / f"{prefix()}-samples" / "identity" / "identity.json").read_text())["identity_passes"]:
        raise SystemExit("identity (a) has not passed")
    seeds = json.loads(d44.SPLITS_JSON.read_text())["seeds"][args.set]
    side = load_side(args.system)
    pick = load_pick()
    combos = sorted({(d, c) for d, c, _ in seeds})
    tries_all, rows, picked, chosen, passes = [], [], [], [], []
    calls, begin, reloaded = Calls(), time.time(), 0
    shards = folder / f"{args.set}-shards"                       # one file per combination, written when it is drawn, so a job cut
    shards.mkdir(exist_ok=True)                                  # off by its time limit resumes without drawing or writing again
    for d, c in combos:
        ss = [s for dd, cc, s in seeds if (dd, cc) == (d, c)]
        shard = shards / f"d{d}c{c}.npz"
        if shard.exists():
            z = np.load(shard)
            tries, ok, n_calls = z["tries"], z["pick_passes"], int(z["calls"])
            calls.add(n_calls)
            reloaded += 1
        else:
            before = calls.n
            tries = []
            for j in range(TRIES):
                tries.append(d44.crop28(d44.decode(d44.draw(make(args.system, side, d, c, len(ss), calls),
                                                            [s + TRY_OFFSET * j for s in ss]))))
            tries = np.stack(tries)                               # (4, n, 28, 28, 3)
            ok = np.stack([(lambda p: (p[0] == d) & (p[1] == c))(pick_predict(pick, t)) for t in tries])   # (4, n)
            tmp = shards / f"d{d}c{c}.tmp.npz"
            np.savez(tmp, tries=tries, pick_passes=ok, seeds=np.array(ss), calls=np.array(calls.n - before))
            tmp.replace(shard)
        first = np.where(ok.any(0), ok.argmax(0), 0)
        picked.append(tries[first, np.arange(len(ss))])
        chosen.append(first)
        passes.append(ok)
        tries_all.append(tries)
        rows += [(d, c, s) for s in ss]
        sub = folder / args.set / f"d{d}c{c}"
        sub.mkdir(parents=True, exist_ok=True)
        for s, im in zip(ss, picked[-1]):
            if not (sub / f"{s:06d}.png").exists():
                Image.fromarray(im, "RGB").save(sub / f"{s:06d}.png")
    r = np.array(rows)
    tries_all = np.concatenate(tries_all, axis=1)
    np.savez(folder / f"{args.set}-tries.npz", tries=tries_all, digit=r[:, 0], colour=r[:, 1], seed=r[:, 2],
             pick_passes=np.concatenate(passes, axis=1))
    np.savez(folder / f"{args.set}-try0.npz", pictures=tries_all[0], digit=r[:, 0], colour=r[:, 1], seed=r[:, 2])
    np.savez(folder / f"{args.set}-picked.npz", pictures=np.concatenate(picked), digit=r[:, 0], colour=r[:, 1], seed=r[:, 2],
             picked_try=np.concatenate(chosen))
    ch = np.concatenate(chosen)
    pp = np.concatenate(passes, axis=1)
    write_json(folder / f"{args.set}-sample.json", {
        "system": args.system, "set": args.set, "pictures": int(len(r)), "tries": TRIES, "networks": side["paths"],
        "late_weight": LATE_WEIGHT if args.system == "corr" else None, "late_steps": [16, 31] if args.system == "corr" else None,
        "guide_weight": GUIDE_WEIGHT, "guide_steps": [23, 31], "network_calls_per_picture": round(calls.n / len(r), 2),
        "network_calls_per_picture_per_try": round(calls.n / len(r) / TRIES, 2),
        "picked_try_counts": [int((ch == j).sum()) for j in range(TRIES)], "no_try_passed_the_pick": int((~pp.any(0)).sum()),
        "pick_pass_rate_per_try": [round(float(pp[j].mean()), 5) for j in range(TRIES)],
        "seconds": round(time.time() - begin, 1), "combinations_reloaded_from_shards": reloaded, "device": ps.device_name()})
    print(json.dumps({"system": args.system, "set": args.set, "calls_per_picture": round(calls.n / len(r), 2),
                      "seconds": round(time.time() - begin, 1)}), flush=True)


# ---------------------------------------------------------------------------------------------------------------------------------------
# read


def cmd_read(args):
    folder = d44.new_folder(args.run)
    if (folder / "d44b-read.json").exists():
        raise SystemExit("d44b-read.json exists")
    torch.backends.cuda.matmul.allow_tf32 = False
    fc = json.loads((ROOT / d44.DATA_RUN / "fid-check" / "fid-check.json").read_text())
    if not fc["passes"]:
        raise SystemExit("this split's fid-check has not passed")
    splits = json.loads(d44.SPLITS_JSON.read_text())
    combos = {k: sorted({(dd, cc) for dd, cc, _ in v}) for k, v in splits["seeds"].items()}
    scorer, data = d44.load_scorer(), d44.load_data()
    train28 = data["train_x"][data["train_idx"]]
    threshold = float(d44.nearest_rms(data["train_x"][data["val_idx"][:d44.COPY_HELD_OUT]], train28).min())
    rng = np.random.default_rng(d44.BOOTSTRAP_SEED)
    boots = {}
    for n in (len(combos["unseen"]), len(combos["seen"])):
        if n not in boots:
            boots[n] = rng.integers(0, n, size=(d44.BOOTSTRAP, n))
    net = d44.inception()
    ref = {"unseen": d44.features(net, data["test_unseen_x"][data["fid_half_a"]]),
           "seen": d44.features(net, data["test_seen_x"][data["fid_half_a"]])}
    floor = {"unseen": round(d44.fid(ref["unseen"], d44.features(net, data["test_unseen_x"][data["fid_half_b"]])), 3),
             "seen": round(d44.fid(ref["seen"], d44.features(net, data["test_seen_x"][data["fid_half_b"]])), 3)}
    S = ROOT / f"{prefix()}-samples"
    res = {"design": DESIGN, "split": d44.SPLIT, "bar": BAR_TEXT, "prediction": PREDICTION, "fid_floor": floor,
           "copy_threshold": round(threshold, 5), "pick_check": json.loads((ROOT / f"{prefix()}-pick" / "pick-check.json").read_text()),
           "identity_a": json.loads((S / "identity" / "identity.json").read_text())["identity_passes"],
           "identity_b": {m: {k: v for k, v in json.loads((guide_folder(m) / "guide-identity.json").read_text()).items()
                              if k != "reruns_identity_b"} for m in ("digit", "colour", "uncond", "joint")},
           "guides": "built from the 0.100 EMA stored in the network's own training-state at 250,880 images (supervisor's decision)",
           "reason_for_the_guides": {m: json.loads(f.read_text()) for m in ("digit", "colour", "uncond", "joint")
                                     for f in [ROOT / f"{prefix()}-guides" / m / "guide-identity.json"] if f.exists()},
           "rows": {}}
    shares = {}
    for system in ("corr", "joint", "plain"):
        for kind in ("picked", "try0"):
            key = f"{system}-{kind}"
            res["rows"][key] = {}
            for setname in ("unseen", "seen"):
                z = np.load(S / system / f"{setname}-{kind}.npz")
                x, dg, co = z["pictures"], z["digit"], z["colour"]
                pd_, pc_ = d44.score(scorer, x)
                both = (pd_ == dg) & (pc_ == co)
                per = d44.per_combo_shares(both, dg, co, combos[setname])
                shares[(key, setname)] = per
                near = d44.nearest_rms(x, train28)
                row = {"pictures": int(len(x)), "both_right": round(float(both.mean()), 5), "digit_right": round(float((pd_ == dg).mean()), 5),
                       "colour_right": round(float((pc_ == co).mean()), 5),
                       "both_right_95_interval_over_combinations": [round(float(np.percentile(per[boots[len(per)]].mean(1), q)), 5)
                                                                    for q in (2.5, 97.5)],
                       "copying_share": round(float((near < threshold).mean()), 5)}
                if kind == "picked":
                    row["fid"] = round(d44.fid(d44.features(net, x), ref[setname]), 3)
                    sj = json.loads((S / system / f"{setname}-sample.json").read_text())
                    row.update(network_calls_per_picture=sj["network_calls_per_picture"], picked_try_counts=sj["picked_try_counts"])
                res["rows"][key][setname] = row
                print(json.dumps({key: {setname: row}}), flush=True)

    def paired(a, b):
        diff = shares[(a, "unseen")] - shares[(b, "unseen")]
        boot = diff[boots[len(diff)]].mean(1)
        return {"difference": round(float(diff.mean()), 5), "interval_95": [round(float(np.percentile(boot, q)), 5) for q in (2.5, 97.5)]}

    res["comparison"] = {"correction_minus_joint_picked": paired("corr-picked", "joint-picked"),
                         "correction_minus_plain_sum_picked": paired("corr-picked", "plain-picked"),
                         "correction_minus_joint_try0": paired("corr-try0", "joint-try0")}
    d44_read = ROOT / d44.READ_RUN / "d44-read.json"
    if d44_read.exists():
        r0 = json.loads(d44_read.read_text())
        res["d44_numbers"] = {s: {"both_right_unseen": r0["systems"][s]["unseen"]["both_right"], "fid_unseen": r0["systems"][s]["unseen"].get("fid")}
                              for s in ("corr", "joint", "plain")}
    cj = res["comparison"]["correction_minus_joint_picked"]
    cu, ju = res["rows"]["corr-picked"]["unseen"], res["rows"]["joint-picked"]["unseen"]
    res["against_the_bar"] = {"correction_ahead_by_at_least_0.05": cj["difference"] >= BAR_LEAD, "interval_above_0": cj["interval_95"][0] > 0,
                              "correction_unseen_fid_over_joint": round(cu["fid"] / ju["fid"], 4),
                              "correction_unseen_fid_within_10_percent": cu["fid"] <= BAR_FID_RATIO * ju["fid"],
                              "joint_ahead_by_at_least_0.05": -cj["difference"] >= BAR_LEAD,
                              "copying_share_above_0.10": {k: res["rows"][k]["unseen"]["copying_share"] > COPY_LIMIT
                                                           for k in ("corr-picked", "joint-picked")}}
    write_json(folder / "d44b-read.json", res)
    lines = [f"# D44b read ({d44.SPLIT} networks)", "", f"Bar (from the design): {BAR_TEXT}", "",
             "| Row | Unseen both right [95% over combinations] | FID unseen | Seen both right | FID seen | Copying unseen | Calls per picture |",
             "|---|---|---|---|---|---|---|"]
    for k, v in res["rows"].items():
        u, se = v["unseen"], v["seen"]
        lines.append(f"| {k} | {u['both_right']:.3f} [{u['both_right_95_interval_over_combinations'][0]:.3f}, "
                     f"{u['both_right_95_interval_over_combinations'][1]:.3f}] | {u.get('fid', '')} | {se['both_right']:.3f} | "
                     f"{se.get('fid', '')} | {u['copying_share']:.4f} | {u.get('network_calls_per_picture', '')} |")
    lines += ["", f"Correction minus joint (picked): {cj['difference']:+.4f}, 95% interval {cj['interval_95']}",
              f"FID floor: {floor}", f"Identity (a): {res['identity_a']}; identity (b): "
              f"{ {m: v['passes'] for m, v in res['identity_b'].items()} }", f"D44's numbers: {res.get('d44_numbers', 'not read')}"]
    (folder / "d44b-read.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({"against_the_bar": res["against_the_bar"], "comparison": res["comparison"]}), flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--split", choices=tuple(d44.SPLITS), default="d44")
    sub = ap.add_subparsers(dest="stage", required=True)
    p = sub.add_parser("guide-build")
    p.add_argument("--run", required=True)
    p.add_argument("--model", choices=d44.MODELS, required=True)
    p = sub.add_parser("guide-train")
    p.add_argument("--run", required=True)
    p.add_argument("--model", choices=d44.MODELS, required=True)
    for name in ("pick-train", "identity", "read", "guide-diagnostic"):
        sub.add_parser(name).add_argument("--run", required=True)
    p = sub.add_parser("sample")
    p.add_argument("--run", required=True)
    p.add_argument("--system", choices=("corr", "joint", "plain"), required=True)
    p.add_argument("--set", choices=("unseen", "seen"), required=True)
    args = ap.parse_args(argv)
    d44.use_split(args.split)
    {"guide-build": cmd_guide_build, "guide-train": cmd_guide_train, "guide-diagnostic": cmd_guide_diagnostic, "pick-train": cmd_pick_train, "identity": cmd_identity, "sample": cmd_sample,
     "read": cmd_read}[args.stage](args)


if __name__ == "__main__":
    main()
