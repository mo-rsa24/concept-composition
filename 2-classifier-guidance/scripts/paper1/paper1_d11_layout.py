#!/usr/bin/env python3
"""Paper 1, design D11: an object layout as an input to the correction (the design and its bar:
artifacts/notes/paper-1-investigation/review-experiment-designs.md, section 'D11: an object layout as an input to the correction',
written before this file).

The network. LayoutNet is paper1_interaction.InteractionNet with one more input: a (n, 2, 64, 64) layout, red's and blue's
object-centre maps (the maps the centre head is trained on: paper1-pack-joint4-touching/centre-maps.pt, Gaussian bumps of 1.5
pixels, peak 1, at each object's visible centre). The layout enters through a new 3 by 3 convolution, layout_in, whose output is
added to the first convolution's output. layout_in starts at zero, so a LayoutNet loaded from the method's correction returns that
correction's output exactly, with or without a layout, until it is trained. The layout is held on the network (net.layout) and not
passed through forward, so every caller of delta(x, sigma, count, D_red, D_blue, D_empty) keeps working: net.layout = None (the
default) is the correction without a layout.

The trainer. train runs paper1_rollout_train.py's control fine-tune (P1-cb: the method's correction continued on the same 6,546
joint scenes with the same draws, loss, centre term, validation, checkpoints and resuming) with two of that file's functions
replaced for this process only, and changes nothing on disk in it:
  load_start   returns a LayoutNet holding the start's weights (the only keys the start lacks are layout_in's);
  chunk_loss   sets net.layout to the chunk's own centre maps before the control's loss and clears it after. For the scenes whose
               first noise value is below DROP_Z (3 in 10, a rule fixed by the update's own noise draw, so a resumed run makes
               the same choices) the layout is all zeros: the network keeps working without one.
The validation loss is the control's (no layout), so at update 0 it must read the start's 0.025149 (the trainer's own check 1).
So D11 against P1-cb differs in the layout input only.

The layout at sampling. layouts_for(k, seeds) gives each case the centre map of a training scene of the same count (one of the
6,546 the fine-tune trains on: the 728 scenes the start's train.json holds out are never given), chosen by the case's seed through a
fixed shuffle, so a case's layout does not depend on how cases are batched. conditioned(net, layout) holds it on the network for a
block of calls.

Through B442's sampler: paper1_best_sampler.py sample --correction layout --checkpoint <D11 interaction-final.pt> --layout given
(or none, the second arm). layout_denoiser wraps paper1_interaction.interaction_denoiser so that every call holds the batch's own
layouts, row for row. In B442's sampler (paper1_best_sampler.best_heun with paper1_layout_repair.look_ahead) every denoiser call is
on all n pictures of the batch: the step-14 repair's look-ahead, its second call and its held steps change rows of the result, not
which pictures are called, and the denoiser's count labels are fixed at n rows. LayoutNet refuses a call whose length differs from
the layout's, so a sampler that did call on a subset would stop rather than give a picture another picture's layout. With
--checkpoint an ordinary correction checkpoint (no layout_in weights), load_layout builds the LayoutNet with layout_in at zero: the
sampler identity (P1-cb's interaction-final.pt through --correction layout --layout given equals P1-cb's screen byte for byte).

  selftest   CPU, no experts, no data: the three identities of LayoutNet on random inputs. Exits 1 on a failure.
  train      every other argument goes to paper1_rollout_train.py train --variant control (see its usage), for example
             python paper1_d11_layout.py train --run paper1-d11-layout --updates-from paper1-p1bz-ca-cb-prep/plan.json
  layouts    --count K --seeds a,b,c   prints which training scene each seed is given (a check of layouts_for)
  check-start   GPU, the registration's identity 1 on the real start and real scenes: the start's correction as a LayoutNet with no
             layout, and with each scene's own layout through layout_in at zero, against the start's InteractionNet, at five noise
             levels and the three counts; and identity 2 read from a zero-update run's train.json (--zero-run) against 0.025149.
  first-update  GPU, identity 3: update 1 of the fine-tune, on this device in this process, as P1-cb's trainer runs it (micro-batches
             from plan.json) and as D11's runs it with the layout left out of every scene; the loss, the gradient and the weights
             after the Adam step on every weight the two share, and layout_in's weight gradient (must be zero). Also reported against
             P1-cb's saved update 1 from another node (paper1-p1bz-ca-cb-prep/split-control/gpu/update.pt).
  distances  CPU, the registration's "also read": for each picture of a screen folder, the root-mean-square pixel distance (0 to 1
             scale) to the training scene whose layout its case is given, and to its nearest other training scene.
"""
import contextlib
import json
import math
import sys
from pathlib import Path

import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paper1_interaction as pi  # noqa: E402

CODE = "D11"
START = pi.ps.PAPER1_ROOT / "paper1-methodA-joint4-w192-u48k-centre"     # the fine-tune's start (paper1_rollout_train.START)
DROP_Z = -0.5244               # a scene's layout is left out when its first noise value is below this: P(z < -0.5244) = 0.300
LAYOUT_SHUFFLE_SEED = 11       # layouts_for's fixed shuffle of the training scenes of each count


class LayoutNet(pi.InteractionNet):
    """InteractionNet plus a layout input; see the docstring. net.layout: None, or (n, 2, 64, 64) aligned with x."""

    def __init__(self, width=pi.WIDTH, groups=pi.GROUPS):
        super().__init__(width, groups)
        self.layout_in = nn.Conv2d(2, width, 3, padding=1)
        nn.init.zeros_(self.layout_in.weight)
        nn.init.zeros_(self.layout_in.bias)
        self.layout = None
        self.conv_in.register_forward_hook(self._add_layout)

    def _add_layout(self, module, inputs, output):
        if self.layout is None:
            return None
        if len(self.layout) != len(output):
            raise RuntimeError(f"layout holds {len(self.layout)} rows for a call on {len(output)} pictures")
        return output + self.layout_in(self.layout.to(output.dtype))


def from_interaction(state, width, groups=pi.GROUPS):
    """A LayoutNet holding an InteractionNet's weights; layout_in stays at zero."""
    net = LayoutNet(width, groups)
    result = net.load_state_dict(state, strict=False)
    extra = sorted(k for k in result.missing_keys if not k.startswith("layout_in."))
    if extra or result.unexpected_keys:
        raise SystemExit(f"the start's weights do not fit: missing {extra}, unexpected {list(result.unexpected_keys)}")
    return net


def load_layout(path):
    """A D11 interaction.pt to a LayoutNet on the device in eval mode with no gradients, and the checkpoint's record. An ordinary
    correction checkpoint (no layout_in weights) gives a LayoutNet with layout_in at zero (record: layout_in_trained False)."""
    ckpt = torch.load(path, map_location="cpu")
    for key in ("attention16", "two_count", "delta_inputs"):
        if ckpt.get(key):
            raise SystemExit(f"{path} has {key}; LayoutNet is Method A's correction only")
    trained = "layout_in.weight" in ckpt["delta"]
    if trained:
        net = LayoutNet(ckpt["width"], ckpt.get("groups", pi.GROUPS))
        net.load_state_dict(ckpt["delta"])
    else:
        net = from_interaction(ckpt["delta"], ckpt["width"], ckpt.get("groups", pi.GROUPS))
    record = {k: v for k, v in ckpt.items() if k not in ("delta", "settings")}
    record["layout_in_trained"] = trained
    return net.to(pi.DEV).eval().requires_grad_(False), record


def layout_denoiser(nets, model, k, n, layout, applications):
    """paper1_interaction.interaction_denoiser at count k for n pictures with `layout` ((n, 2, 64, 64), or None for no layout) held
    on the network for each call, so every call, whatever the sampler does between calls, sees the n pictures' own layouts."""
    inner = pi.interaction_denoiser(nets, model, k, n, applications=applications)
    if layout is not None:
        layout = layout.to(pi.DEV)
        if len(layout) != n:
            raise SystemExit(f"{len(layout)} layouts for {n} pictures")

    def denoise(x, s, step, second=False):
        with conditioned(model, layout):
            return inner(x, s, step, second)
    return denoise


@contextlib.contextmanager
def conditioned(net, layout):
    """Hold `layout` on the network for the calls inside the block."""
    before, net.layout = net.layout, layout
    try:
        yield net
    finally:
        net.layout = before


def keep_mask(noise):
    """(n, 1, 1, 1) of 1.0 where the scene's layout is given and 0.0 where it is left out."""
    return (noise[:, 0, 0, 0] >= DROP_Z).to(noise.dtype).view(-1, 1, 1, 1)


def training_names(start=START):
    """The start's 728 held-out validation names (the fine-tune trains on every other scene of the centre-maps file)."""
    return set(json.loads((Path(start) / "train.json").read_text())["settings"]["validation_names"])


def layouts_for(k, seeds, maps_file=pi.CENTRE_MAPS, start=START):
    """Each seed's layout at count k: the centre map of a training scene of that count (the start's 728 held-out scenes excluded),
    scene number seed mod (training scenes of count k) after a fixed shuffle. Returns ((n, 2, 64, 64) maps, the scenes' names)."""
    saved = torch.load(maps_file)
    held_out = training_names(start)
    mine = [i for i, n in enumerate(saved["names"]) if n.startswith(f"count-{k}/") and n not in held_out]
    if not mine:
        raise SystemExit(f"no scenes of count {k} in {maps_file}")
    order = torch.randperm(len(mine), generator=torch.Generator().manual_seed(LAYOUT_SHUFFLE_SEED + k)).tolist()
    chosen = [mine[order[int(s) % len(mine)]] for s in seeds]
    return saved["maps"][chosen].float(), [saved["names"][i] for i in chosen]


def cmd_train(rest):
    import paper1_rollout_train as prt
    base_start, base_chunk = prt.load_start, prt.chunk_loss

    def load_start(folder=prt.START):
        model, head, record = base_start(folder)
        net = from_interaction(model.state_dict(), model.width).to(prt.DEV).train()
        return net, head, {**record, "layout_input": "paper1_d11_layout.LayoutNet, layout_in at zero", "layout_drop_z": DROP_Z}

    def chunk_loss(variant, nets, model, head, feats, x0, count, sigma, noise, maps, states=None):
        with conditioned(model, maps * keep_mask(noise).to(maps.dtype)):
            return base_chunk(variant, nets, model, head, feats, x0, count, sigma, noise, maps, states)

    prt.load_start, prt.chunk_loss = load_start, chunk_loss
    prt.CODES = {**prt.CODES, "control": CODE}
    prt.main(["train", "--variant", "control", *rest])


def cmd_selftest():
    torch.manual_seed(0)
    width = 32
    base = pi.InteractionNet(width)
    with torch.no_grad():                                   # a trained-looking output layer, so outputs are not all zero
        base.conv_out.weight.normal_(0, 0.05)
    net = from_interaction(base.state_dict(), width)
    n = 4
    x, d = torch.randn(n, 3, 64, 64), [torch.randn(n, 3, 64, 64) for _ in range(3)]
    sigma, count = torch.tensor([0.4, 1.2, 3.8, 10.5]), torch.tensor([1, 2, 3, 2])
    layout = torch.rand(n, 2, 64, 64)
    with torch.no_grad():
        ref = base(x, sigma, count, *d)
        none = net(x, sigma, count, *d)
        with conditioned(net, layout):
            zero_init = net(x, sigma, count, *d)
        net.layout_in.weight.normal_(0, 0.05)
        with conditioned(net, layout):
            trained = net(x, sigma, count, *d)
        with conditioned(net, torch.zeros_like(layout)):
            dropped = net(x, sigma, count, *d)
        after = net(x, sigma, count, *d)
    mask = keep_mask(torch.randn(20000, 1, 1, 1))
    checks = {"no layout equals the correction": float((none - ref).abs().max()) == 0.0,
              "a layout through layout_in at zero equals the correction": float((zero_init - ref).abs().max()) == 0.0,
              "a layout through a nonzero layout_in changes the output": float((trained - ref).abs().max()) > 1e-4,
              "an all-zero layout through a zero-bias layout_in equals the correction": float((dropped - ref).abs().max()) == 0.0,
              "the layout is cleared after the block": net.layout is None and float((after - ref).abs().max()) == 0.0,
              "the correction's own output is not all zero": float(ref.abs().max()) > 1e-4,
              "about 3 in 10 layouts are left out": abs(1 - float(mask.mean()) - 0.3) < 0.02}
    try:
        with conditioned(net, layout[:2]):
            net(x, sigma, count, *d)
        checks["a layout of the wrong length is refused"] = False
    except RuntimeError:
        checks["a layout of the wrong length is refused"] = True
    print(json.dumps(checks, indent=1), flush=True)
    if not all(checks.values()):
        raise SystemExit(1)


def cmd_layouts(argv):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, required=True)
    ap.add_argument("--seeds", required=True)
    ap.add_argument("--maps", default=str(pi.CENTRE_MAPS))
    args = ap.parse_args(argv)
    seeds = [int(s) for s in args.seeds.split(",")]
    maps, names = layouts_for(args.count, seeds, args.maps)
    peaks = (maps > 0.5).flatten(2).sum(2).tolist()
    print(json.dumps([{"seed": s, "scene": n, "red_pixels_above_half": int(p[0]), "blue_pixels_above_half": int(p[1])}
                      for s, n, p in zip(seeds, names, peaks)], indent=1), flush=True)


def run_folder(root, run):
    folder = Path(root) / run
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def cmd_check_start(argv):
    """Identity 1 on the real start and scenes; identity 2 from a zero-update run (see the docstring)."""
    import argparse
    import paper1_rollout_train as prt
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--root", default=str(pi.ps.PAPER1_ROOT))
    ap.add_argument("--zero-run", required=True, help="a D11 train run with --updates 0 (its validation loss at update 0)")
    ap.add_argument("--per-count", type=int, default=16)
    args = ap.parse_args(argv)
    folder = run_folder(args.root, args.run)
    ns = argparse.Namespace(red_net=str(pi.ps.RED_NET), blue_net=str(pi.ps.BLUE_NET), empty_net=str(pi.ps.EMPTY_NET),
                            edm2=str(pi.ps.EDM2_DIR))
    nets, _ = pi.ps.load_three(ns)
    tr_x, tr_c, maps, _, _ = prt.load_data(prt.POSITIVES, START)
    base, _ = pi.load_interaction(START / "interaction.pt")
    net, record = load_layout(START / "interaction.pt")
    gen = torch.Generator().manual_seed(0)
    rows, worst_none, worst_zero = [], 0.0, 0.0
    with torch.no_grad():
        for s in (80.0, 10.52, 2.9, 0.5, 0.05):
            for k in pi.ps.COUNTS:
                sel = (tr_c == k).nonzero().squeeze(1)[:args.per_count]
                x0 = tr_x[sel].to(pi.DEV)
                xt = x0 + s * torch.randn(x0.shape, generator=gen).to(pi.DEV)
                n = len(sel)
                sigma0 = torch.tensor(s, device=pi.DEV)
                ref = pi.interaction_denoiser(nets, base, k, n, applications=2)(xt, sigma0, 0)
                none = layout_denoiser(nets, net, k, n, None, 2)(xt, sigma0, 0)
                given = layout_denoiser(nets, net, k, n, maps[sel], 2)(xt, sigma0, 0)
                e0, e1 = float((none - ref).abs().max()), float((given - ref).abs().max())
                worst_none, worst_zero = max(worst_none, e0), max(worst_zero, e1)
                rows.append({"sigma": s, "count": k, "pictures": n, "max_abs_no_layout": e0, "max_abs_layout_through_zero": e1})
    zero = json.loads((Path(args.root) / args.zero_run / "train.json").read_text())
    v0 = zero["validation_curve"][0]["validation_loss"]
    rel = abs(v0 - prt.START_VALIDATION_LOSS) / prt.START_VALIDATION_LOSS
    out = {"identity_1": {"rule": "the start's correction as a LayoutNet (layout_in at zero), applied twice as B442, equals the start's "
                                  "InteractionNet exactly, with no layout and with each scene's own layout",
                          "rows": rows, "max_abs_no_layout": worst_none, "max_abs_layout_through_zero": worst_zero,
                          "pass": worst_none == 0.0 and worst_zero == 0.0},
           "identity_2": {"zero_run": args.zero_run, "validation_loss_at_update_0": v0, "recorded": prt.START_VALIDATION_LOSS,
                          "relative_difference": rel, "tolerance": prt.TOL_VALIDATION, "device": zero["device"],
                          "code": zero["code"], "pass": rel < prt.TOL_VALIDATION and zero["updates"] == 0 and zero["code"] == CODE},
           "device": pi.ps.device_name()}
    out["all_pass"] = out["identity_1"]["pass"] and out["identity_2"]["pass"]
    (folder / "check-start.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: (v if k != "identity_1" else {kk: vv for kk, vv in v.items() if kk != "rows"}) for k, v in out.items()},
                     indent=1), flush=True)
    if not out["all_pass"]:
        raise SystemExit(1)


def cmd_first_update(argv):
    """Identity 3: update 1 as P1-cb's trainer runs it against D11's with every layout left out, same device, same process."""
    import argparse
    import paper1_rollout_train as prt
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--root", default=str(pi.ps.PAPER1_ROOT))
    ap.add_argument("--plan", required=True, help="plan.json (its control micro-batches)")
    ap.add_argument("--saved", help="P1-cb's saved update 1 from its split check (update.pt), reported only")
    args = ap.parse_args(argv)
    folder = run_folder(args.root, args.run)
    micro = int(json.loads((Path(args.root) / args.plan).read_text())["per_variant"]["control"]["micro_batches"])
    ns = argparse.Namespace(red_net=str(pi.ps.RED_NET), blue_net=str(pi.ps.BLUE_NET), empty_net=str(pi.ps.EMPTY_NET),
                            edm2=str(pi.ps.EDM2_DIR))
    nets, _ = pi.ps.load_three(ns)
    tr_x, tr_c, maps, _, _ = prt.load_data(prt.POSITIVES, START)

    def one_update(model, head, layout_rule):
        feats = prt.hook(model)
        params = list(model.parameters()) + list(head.parameters())
        opt = torch.optim.Adam(params, lr=pi.LR, betas=pi.BETAS)
        gen = torch.Generator().manual_seed(0)
        rgen = torch.Generator().manual_seed(prt.ROLLOUT_SEED_OFFSET)
        idx, sigma, noise, _, _ = prt.draw_update(gen, rgen, len(tr_x), pi.BATCH, "control")
        x0, count = tr_x[idx].to(prt.DEV), tr_c[idx].to(prt.DEV)
        sigma, noise, m_idx = sigma.to(prt.DEV), noise.to(prt.DEV), maps[idx].to(prt.DEV)
        opt.zero_grad(set_to_none=True)
        total = 0.0
        for chunk in torch.arange(pi.BATCH, device=prt.DEV).chunk(micro):
            if layout_rule is None:
                loss, _ = prt.chunk_loss("control", nets, model, head, feats, x0[chunk], count[chunk], sigma[chunk], noise[chunk],
                                         m_idx[chunk])
            else:
                with conditioned(model, layout_rule(m_idx[chunk], noise[chunk])):
                    loss, _ = prt.chunk_loss("control", nets, model, head, feats, x0[chunk], count[chunk], sigma[chunk],
                                             noise[chunk], m_idx[chunk])
            (loss / micro).backward()
            total += float(loss.detach()) / micro
        named = [(n, p) for n, p in model.named_parameters()] + [("head." + n, p) for n, p in head.named_parameters()]
        grads = {n: p.grad.detach().float().cpu().clone() for n, p in named}
        opt.step()
        after = {n: p.detach().float().cpu().clone() for n, p in named}
        return total, grads, after

    model, head, _ = prt.load_start(START)
    loss_cb, g_cb, w_cb = one_update(model, head, None)
    model, head, _ = prt.load_start(START)
    net = from_interaction(model.state_dict(), model.width).to(prt.DEV).train()
    loss_d, g_d, w_d = one_update(net, head, lambda m, z: torch.zeros_like(m))
    shared = [n for n in g_cb]
    gc = torch.cat([g_cb[n].flatten() for n in shared])
    gd = torch.cat([g_d[n].flatten() for n in shared])
    wc = torch.cat([w_cb[n].flatten() for n in shared])
    wd = torch.cat([w_d[n].flatten() for n in shared])
    out = {"micro_batches": micro, "device": pi.ps.device_name(),
           "loss_p1cb": loss_cb, "loss_d11_layout_left_out": loss_d, "loss_abs_difference": abs(loss_cb - loss_d),
           "gradient_relative_difference_shared": float((gc - gd).norm() / gc.norm()),
           "gradient_max_abs_difference_shared": float((gc - gd).abs().max()),
           "weights_after_max_abs_difference_shared": float((wc - wd).abs().max()),
           "layout_in_weight_gradient_max_abs": float(g_d["layout_in.weight"].abs().max()),
           "layout_in_bias_gradient_max_abs": float(g_d["layout_in.bias"].abs().max()),
           "note": "layout_in's bias is added whether a layout is given or not, so it takes a gradient at update 1 even with every "
                   "layout left out; its weight takes none"}
    out["pass"] = bool(out["loss_abs_difference"] <= 1e-6 * max(1.0, abs(loss_cb))
                       and out["gradient_relative_difference_shared"] <= 1e-5
                       and out["layout_in_weight_gradient_max_abs"] == 0.0)
    out["pass_rule"] = ("loss within 1e-6 relative, shared gradient within 1e-5 relative, layout_in weight gradient zero; the weights "
                        "after the step are reported, not judged (Adam's first step moves a weight by about lr times the sign of its "
                        "gradient, so a near-zero gradient's sign decides it)")
    if args.saved:
        saved = torch.load(Path(args.root) / args.saved, weights_only=False)
        out["against_p1cb_saved_update_1"] = {"saved": args.saved, "saved_device": saved["device"], "saved_micro_batches":
                                              saved["micro_batches"], "saved_loss": saved["loss"],
                                              "relative_gradient_difference": float((gc - saved["grad"]).norm() / saved["grad"].norm()),
                                              "relative_loss_difference": abs(loss_d - saved["loss"]) / abs(saved["loss"]),
                                              "reported_only": True}
    (folder / "first-update.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1), flush=True)
    if not out["pass"]:
        raise SystemExit(1)


def cmd_distances(argv):
    """The registration's "also read" (see the docstring), for each --folders picture folder on the same cases."""
    import argparse
    import numpy as np
    from PIL import Image
    import paper1_disc as pdisc
    import paper1_rollout_train as prt
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--root", default=str(pi.ps.PAPER1_ROOT))
    ap.add_argument("--folders", required=True, help="name=folder;name=folder (folders holding count-<k>/<seed>.png)")
    ap.add_argument("--split")
    ap.add_argument("--set")
    ap.add_argument("--side", default="touching")
    ap.add_argument("--counts", default="1,2,3")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--seeds")
    args = ap.parse_args(argv)
    folder = run_folder(args.root, args.run)
    pics, counts, names = pdisc.load_folder(prt.POSITIVES)
    held_out = training_names(START)
    keep = [i for i, n in enumerate(names) if n not in held_out]
    train = (pics[keep].float().flatten(1) + 1) / 2                       # 0 to 1
    train_names = [names[i] for i in keep]
    where = {n: i for i, n in enumerate(train_names)}
    out = {"rule": "root-mean-square pixel distance on the 0 to 1 scale over 64 x 64 x 3; 'given' is the training scene whose layout "
                   "the case is given (for a folder sampled without a layout, the scene it would have been given); 'nearest other' "
                   "is the closest of the other training scenes",
           "training_scenes": len(train_names), "folders": {}}
    for item in args.folders.split(";"):
        label, path = item.split("=", 1)
        rows = []
        for k in pi.ps.parse_counts(args.counts):
            seeds = pi.ps.seeds_for(args, k)
            _, chosen = layouts_for(k, seeds)
            imgs = torch.stack([torch.from_numpy(np.asarray(Image.open(Path(path) / f"count-{k}" / f"{s:06d}.png").convert("RGB")))
                                .permute(2, 0, 1).float() / 255.0 for s in seeds]).flatten(1)
            d = torch.cdist(imgs, train) / math.sqrt(train.shape[1])
            for j, s in enumerate(seeds):
                g = where[chosen[j]]
                given = float(d[j, g])
                other = d[j].clone()
                other[g] = float("inf")
                o = int(other.argmin())
                rows.append({"count": k, "seed": int(s), "given_scene": chosen[j], "distance_given": round(given, 5),
                             "nearest_other_scene": train_names[o], "distance_nearest_other": round(float(other[o]), 5),
                             "given_is_nearest": given < float(other[o])})
        dg = np.array([r["distance_given"] for r in rows])
        do = np.array([r["distance_nearest_other"] for r in rows])
        out["folders"][label] = {"pictures": path, "cases": len(rows),
                                 "median_distance_given": round(float(np.median(dg)), 5),
                                 "median_distance_nearest_other": round(float(np.median(do)), 5),
                                 "given_is_nearest": int(sum(r["given_is_nearest"] for r in rows)),
                                 "median_ratio_given_over_nearest_other": round(float(np.median(dg / do)), 4),
                                 "rows": rows}
        print(json.dumps({label: {kk: vv for kk, vv in out["folders"][label].items() if kk != "rows"}}), flush=True)
    (folder / "distances.json").write_text(json.dumps(out, indent=1) + "\n")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    commands = {"selftest": lambda a: cmd_selftest(), "train": cmd_train, "layouts": cmd_layouts, "check-start": cmd_check_start,
                "first-update": cmd_first_update, "distances": cmd_distances}
    if not argv or argv[0] not in commands:
        raise SystemExit(__doc__)
    commands[argv[0]](argv[1:])


if __name__ == "__main__":
    main()
