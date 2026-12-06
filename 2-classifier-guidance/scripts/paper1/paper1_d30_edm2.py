"""Paper 1, design D30: D14's augmentation inside EDM2's own training loop, for the joint model trained from scratch on a subset.

EDM2 saves this file's source inside every snapshot it writes (torch_utils.persistence), so the file holds only what a snapshot
needs and imports only torch, numpy and EDM2. paper1_d30.py's docstring holds the design and every choice; this file is its two
classes and the augmentation arithmetic.

AugPrecond   EDM2's Precond (training/networks_edm2.py) plus D14's augmentation input: aug_in, a bias-free linear layer from the
             three numbers (flipped, dx / 3, dy / 3) to the first convolution's channels (unet.enc['64x64_conv'], 128 for
             edm2-img64-xs), starting at zero and made without drawing from the global random stream, so the network starts from
             the same weights as a plain Precond built from the same seed. Its output is added at every pixel to the first
             convolution's output (where D14 adds it on the correction and EXP-G-06 adds the layout on the joint model). The
             numbers reach the network as forward(..., aug=<(n, 3)>); with aug None (every sampler call, every validation call) the
             forward is Precond's own, line for line. The addition is made by a forward hook that exists only for the length of one
             call, so no hook is ever pickled. aug_in is the network's last parameter, so the plain network's parameters are a
             prefix of the augmented one's in the same order.
AugEDM2Loss  EDM2Loss (training/training_loop.py) with the same two draws in the same order (sigma's normal, then the noise), then,
             when augment is on, each picture flipped and shifted by D14's rule and the three numbers given to the network. The
             augmentation draws come from their own CPU generator, seeded from SHA-256 of (SALT, the update's image count, the
             accumulation round), so they never touch the stream that draws sigma and noise, a resumed run draws the same ones,
             and the round's pictures, sigmas and noise are the same with augmentation on and off. force_none (the checks only):
             every picture's draw is "left as it is", the three numbers are all 0, and the network still receives them.

The update's image count is read from STEP, which paper1_d30_edm2_train.py fills from EDM2's own per-update seeding call
(torch_utils.misc.set_random_seed(seed, rank, cur_nimg), training_loop.py), the call that also fixes that update's sigma and noise.
"""
import hashlib
import json

import torch
import torch.nn.functional as F
from torch_utils import persistence
from training import networks_edm2

FIRST_CONV = "64x64_conv"
AUG_P = 0.5
AUG_SHIFT = 3
AUG_DIM = 3                      # (flipped, dx / 3, dy / 3)
SALT = "paper1-d30-augmentation"

STEP = {"args": None}            # the last torch_utils.misc.set_random_seed arguments (filled by paper1_d30_edm2_train.py)
_ROUND = {"nimg": None, "round": 0}
_LOG = {"path": None}            # an append-only jsonl of every round's draws and loss (set by paper1_d30_edm2_train.py)


def aug_generator(nimg, round_idx):
    digest = hashlib.sha256(f"{SALT}:{int(nimg)}:{int(round_idx)}".encode()).digest()
    return torch.Generator().manual_seed(int.from_bytes(digest[:8], "little") & ((1 << 63) - 1))


def draw_aug(gen, n):
    """paper1_d14.draw_aug's draws from `gen`: applied (probability AUG_P), dx, dy (uniform on -3..3, 0 where not applied), and the
    network's three numbers (flipped, dx / 3, dy / 3), all 0 where not applied."""
    applied = torch.rand(n, generator=gen) < AUG_P
    dx = torch.randint(-AUG_SHIFT, AUG_SHIFT + 1, (n,), generator=gen)
    dy = torch.randint(-AUG_SHIFT, AUG_SHIFT + 1, (n,), generator=gen)
    dx, dy = dx * applied, dy * applied
    vec = torch.stack([applied.float(), dx.float() / AUG_SHIFT, dy.float() / AUG_SHIFT], 1)
    return {"applied": applied, "dx": dx, "dy": dy, "vec": vec}


def apply_aug(t, aug):
    """paper1_d14.apply_aug: each applied row flipped left to right, then moved dx right and dy down, edges repeated from the
    border (replicate padding, then a crop)."""
    out = t.clone()
    rows = aug["applied"].nonzero().flatten().tolist()
    a = AUG_SHIFT
    for i in rows:
        v = F.pad(t[i:i + 1].float().flip(-1), (a, a, a, a), mode="replicate")
        y0, x0 = a - int(aug["dy"][i]), a - int(aug["dx"][i])
        out[i] = v[0, :, y0:y0 + t.shape[-2], x0:x0 + t.shape[-1]].to(t.dtype)
    return out


@persistence.persistent_class
class AugPrecond(networks_edm2.Precond):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        width = self.unet.enc[FIRST_CONV].weight.shape[0]
        state = torch.get_rng_state()
        self.aug_in = torch.nn.Linear(AUG_DIM, width, bias=False)
        torch.set_rng_state(state)
        torch.nn.init.zeros_(self.aug_in.weight)

    def forward(self, x, sigma, class_labels=None, force_fp32=False, return_logvar=False, aug=None, **unet_kwargs):
        if aug is None:
            return super().forward(x, sigma, class_labels, force_fp32, return_logvar, **unet_kwargs)
        if len(aug) != len(x):
            raise RuntimeError(f"aug holds {len(aug)} rows for a call on {len(x)} pictures")
        # float32 whatever the stored precision (EDM2 saves snapshots in float16); in training the weight is float32 already
        add = F.linear(aug.to(x.device, torch.float32), self.aug_in.weight.to(torch.float32))[:, :, None, None]

        def hook(module, inputs, output):
            return output + add.to(output.dtype)
        handle = self.unet.enc[FIRST_CONV].register_forward_hook(hook)
        try:
            return super().forward(x, sigma, class_labels, force_fp32, return_logvar, **unet_kwargs)
        finally:
            handle.remove()


@persistence.persistent_class
class AugEDM2Loss:
    def __init__(self, P_mean=-0.4, P_std=1.0, sigma_data=0.5, augment=True, force_none=False):
        self.P_mean = P_mean
        self.P_std = P_std
        self.sigma_data = sigma_data
        self.augment = augment
        self.force_none = force_none

    def __call__(self, net, images, labels=None):
        rnd_normal = torch.randn([images.shape[0], 1, 1, 1], device=images.device)
        sigma = (rnd_normal * self.P_std + self.P_mean).exp()
        weight = (sigma ** 2 + self.sigma_data ** 2) / (sigma * self.sigma_data) ** 2
        noise = torch.randn_like(images) * sigma
        args = STEP["args"]
        if args is None or len(args) != 3:
            raise RuntimeError("D30: no per-update seeding call recorded (STEP); run through paper1_d30_edm2_train.py")
        nimg = int(args[2])
        if _ROUND["nimg"] != nimg:
            _ROUND.update(nimg=nimg, round=0)
        else:
            _ROUND["round"] += 1
        rec = {"nimg": nimg, "round": _ROUND["round"], "pictures": int(images.shape[0])}
        if self.augment:
            aug = draw_aug(aug_generator(nimg, _ROUND["round"]), images.shape[0])
            if self.force_none:
                n = images.shape[0]
                aug = {"applied": torch.zeros(n, dtype=torch.bool), "dx": torch.zeros(n, dtype=torch.long),
                       "dy": torch.zeros(n, dtype=torch.long), "vec": torch.zeros(n, AUG_DIM)}
            images = apply_aug(images, aug)
            denoised, logvar = net(images + noise, sigma, labels, return_logvar=True, aug=aug["vec"].to(images.device))
            rec.update(applied=int(aug["applied"].sum()), dx_sum=int(aug["dx"].sum()), dy_sum=int(aug["dy"].sum()),
                       dx_values=sorted(set(int(v) for v in aug["dx"][aug["applied"]])))
        else:
            denoised, logvar = net(images + noise, sigma, labels, return_logvar=True)
        loss = (weight / logvar.exp()) * ((denoised - images) ** 2) + logvar
        if _LOG["path"]:
            rec["loss_sum"] = float(loss.detach().sum())
            with open(_LOG["path"], "a") as f:
                f.write(json.dumps(rec) + "\n")
        return loss
