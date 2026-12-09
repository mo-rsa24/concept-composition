"""Real feature maps of the frozen red expert for one picture (2 red, seed 20000, noise level sigma=SIGMA), saved as an npz.

For each stage's last block the channels are reduced to 3 colours by principal components (all 128 to 512 channels at once),
so the figure can show what the block holds. Usage: python unet_feature_maps.py <out.npz>
"""
import sys, pickle, numpy as np, torch
from pathlib import Path
from PIL import Image
sys.path.insert(0, "/home-mscluster/mmolefe/Playground/PhD/projective-composition/reference/edm2")
torch.distributed.init_process_group("gloo", init_method=f"file:///tmp/ufm-{__import__('os').getpid()}", rank=0, world_size=1)
NET = "/datasets/mmolefe/poe_repair_min/loop-6/m10/full/models/r-full/network-snapshot-0002000-0.100.pkl"
PIC = "/datasets/mmolefe/poe_repair_min/paper1/paper1-first-lone-red/count-2/020000.png"
SIGMA, DEV = 1.0, "cuda"
with open(NET, "rb") as f: data = pickle.load(f)
net = data["ema"].to(DEV).eval().requires_grad_(False); enc = data["encoder"]; enc.init(DEV)
img = torch.from_numpy(np.asarray(Image.open(PIC).convert("RGB"))).permute(2, 0, 1)[None].to(DEV)
x0 = enc.encode(img).float()
g = torch.Generator(device=DEV).manual_seed(0)
x = x0 + torch.randn(x0.shape, generator=g, device=DEV) * SIGMA
acts = {}
def hook(name):
    def fn(m, i, o): acts[name] = o.detach()[0].float().cpu()
    return fn
for name, m in net.unet.enc.items() if hasattr(net.unet.enc, "items") else []:
    pass
last = {"enc64": "64x64_block2", "enc32": "32x32_block2", "enc16": "16x16_block2", "enc8": "8x8_block2",
        "dec8": "8x8_block3", "dec16": "16x16_block3", "dec32": "32x32_block3", "dec64": "64x64_block3"}
for k, v in last.items():
    kind, res = k[:3], k[3:]
    mod = (net.unet.enc if kind == "enc" else net.unet.dec)[v]
    mod.register_forward_hook(hook(k))
labels = torch.nn.functional.one_hot(torch.tensor([1], device=DEV), 3).float()
with torch.no_grad(): out = net(x, torch.tensor([SIGMA], device=DEV), labels)
out_img = enc.decode(out)[0].permute(1, 2, 0).clamp(0, 255).byte().cpu().numpy() if hasattr(enc, "decode") else None
def to_rgb(a):
    c, h, w = a.shape; m = a.reshape(c, -1).T; m = m - m.mean(0)
    u, s, vt = torch.linalg.svd(m, full_matrices=False); p = (m @ vt[:3].T).T.reshape(3, h, w).numpy()
    lo, hi = np.percentile(p, 1), np.percentile(p, 99); return np.clip((p - lo) / (hi - lo + 1e-9), 0, 1).transpose(1, 2, 0)
res = {k: to_rgb(v) for k, v in acts.items()}
res["noisy"] = enc.decode(x)[0].permute(1, 2, 0).clamp(0, 255).byte().cpu().numpy()
res["clean_guess"] = out_img
np.savez(sys.argv[1], **res); print({k: v.shape for k, v in res.items()}, {k: tuple(v.shape) for k, v in acts.items()})
