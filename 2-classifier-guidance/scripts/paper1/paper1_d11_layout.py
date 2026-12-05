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

The layout at sampling. layouts_for(k, seeds) gives each case the centre map of a training scene of the same count, chosen by the
case's seed through a fixed shuffle, so a case's layout does not depend on how cases are batched. conditioned(net, layout) holds
it on the network for a block of calls.

NOT WRITTEN HERE: passing the layout through the method's sampler. B442's and P1-cz's samplers call the denoiser on changing
subsets of a batch (the step-14 repair's held steps, the step-18 look-ahead), so on every call net.layout must be the rows
belonging to the pictures in that call. That wiring belongs with the sampler code.

  selftest   CPU, no experts, no data: the three identities of LayoutNet on random inputs. Exits 1 on a failure.
  train      every other argument goes to paper1_rollout_train.py train --variant control (see its usage), for example
             python paper1_d11_layout.py train --run paper1-d11-layout --updates-from paper1-p1bz-ca-cb-prep/plan.json
  layouts    --count K --seeds a,b,c   prints which training scene each seed is given (a check of layouts_for)
"""
import contextlib
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paper1_interaction as pi  # noqa: E402

CODE = "D11"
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
    """A D11 interaction.pt to a LayoutNet on the device in eval mode with no gradients, and the checkpoint's record."""
    ckpt = torch.load(path, map_location="cpu")
    net = LayoutNet(ckpt["width"], ckpt.get("groups", pi.GROUPS))
    net.load_state_dict(ckpt["delta"])
    return net.to(pi.DEV).eval().requires_grad_(False), {k: v for k, v in ckpt.items() if k != "delta"}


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


def layouts_for(k, seeds, maps_file=pi.CENTRE_MAPS):
    """Each seed's layout at count k: the centre map of a training scene of that count, scene number seed mod (scenes of count k)
    after a fixed shuffle. Returns ((n, 2, 64, 64) maps, the scenes' names)."""
    saved = torch.load(maps_file)
    mine = [i for i, n in enumerate(saved["names"]) if n.startswith(f"count-{k}/")]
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


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] not in ("selftest", "train", "layouts"):
        raise SystemExit(__doc__)
    if argv[0] == "selftest":
        cmd_selftest()
    elif argv[0] == "train":
        cmd_train(argv[1:])
    else:
        cmd_layouts(argv[1:])


if __name__ == "__main__":
    main()
