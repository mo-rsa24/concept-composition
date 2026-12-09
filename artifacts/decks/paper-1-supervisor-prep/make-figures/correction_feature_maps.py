"""Real inputs, feature maps and outputs of the final correction network for one request (2 red + 2 blue, seed 20000, noise level SIGMA), saved as an npz.

Network: paper1-d11-layout/interaction-final.pt (width 192, 9,939,620 weights, the final version's correction, with its layout_in convolution) and centre-head-final.pt.
Inputs: the noisy picture (the final picture of this request plus noise), the three frozen experts' guesses at it, the layout (the centre maps of a training scene of the same count, layouts_for).
Feature maps: the output of each block, all channels reduced to 3 colours by principal components. Usage: python correction_feature_maps.py <out.npz>
"""
import sys, numpy as np, torch
from PIL import Image
HERE = "/home-mscluster/mmolefe/Playground/PhD/concept-composition/2-classifier-guidance/scripts/paper1"
sys.path.insert(0, HERE)
import paper1_sample as ps
ps.use_edm2(ps.EDM2_DIR)
import paper1_interaction as pi, paper1_d11_layout as d11
SIGMA, DEV, K, SEED = 1.0, "cuda", 2, 20000
PIC = "/datasets/mmolefe/poe_repair_min/paper1/paper1-d13-pick/both/best-of-4/count-2/020000.png"
CK = "/datasets/mmolefe/poe_repair_min/paper1/paper1-d11-layout/"
red, enc = ps.load_net(ps.RED_NET); blue, _ = ps.load_net(ps.BLUE_NET); empty, _ = ps.load_net(ps.EMPTY_NET)
img = torch.from_numpy(np.array(Image.open(PIC).convert("RGB"))).permute(2, 0, 1)[None].to(DEV)
x0 = enc.encode(img).float(); g = torch.Generator(device=DEV).manual_seed(0)
x = x0 + torch.randn(x0.shape, generator=g, device=DEV) * SIGMA
sig = torch.tensor([SIGMA], device=DEV); lab = ps.one_hot(K, 1)
with torch.no_grad():
    d_r, d_b, d_e = red(x, sig, lab), blue(x, sig, lab), empty(x, sig, None)
net, rec = d11.load_layout(CK + "interaction-final.pt")
print("weights", pi.weight_count(net), "record", {k: v for k, v in rec.items() if k in ("width", "update", "layout_in_trained")})
lay, lay_names = d11.layouts_for(K, [SEED]); lay = lay.float().to(DEV); print("layout", tuple(lay.shape), lay_names)
acts = {}
def hook(name):
    def fn(m, i, o): acts[name] = o.detach()[0].float().cpu()
    return fn
net.conv_in.register_forward_hook(hook("conv_in"))
for i, b in enumerate(net.enc): b.register_forward_hook(hook(f"enc{i}"))
for i, b in enumerate(net.mid): b.register_forward_hook(hook(f"mid{i}"))
for i, b in enumerate(net.dec): b.register_forward_hook(hook(f"dec{i}"))
cnt = torch.tensor([K], device=DEV)
with torch.no_grad(), d11.conditioned(net, lay):
    delta = net(x, sig, cnt, d_r, d_b, d_e)
head = torch.nn.Conv2d(192, 2, 1); head.load_state_dict(torch.load(CK + "centre-head-final.pt", map_location="cpu")); head = head.to(DEV)
with torch.no_grad(): cen = head(acts["dec1"][None].to(DEV))[0].cpu()
plain = d_r + d_b - d_e
dec = lambda z: enc.decode(z)[0].permute(1, 2, 0).clamp(0, 255).byte().cpu().numpy()
def to_rgb(a):
    c, h, w = a.shape; m = a.reshape(c, -1).T; m = m - m.mean(0)
    u, s, vt = torch.linalg.svd(m, full_matrices=False); p = (m @ vt[:3].T).T.reshape(3, h, w).numpy()
    lo, hi = np.percentile(p, 1), np.percentile(p, 99); return np.clip((p - lo) / (hi - lo + 1e-9), 0, 1).transpose(1, 2, 0)
res = {k: to_rgb(v) for k, v in acts.items()}
res.update(noisy=dec(x), g_red=dec(d_r), g_blue=dec(d_b), g_empty=dec(d_e), plain=dec(plain), corrected=dec(plain + delta))
lm = lay[0].cpu().numpy(); res["layout"] = np.clip(np.stack([lm[0], np.zeros_like(lm[0]), lm[1]], -1) * 255, 0, 255).astype(np.uint8)
cm = cen.numpy(); res["centre"] = np.clip(np.stack([cm[0] / max(cm.max(), 1e-6), np.zeros_like(cm[0]), cm[1] / max(cm.max(), 1e-6)], -1) * 255, 0, 255).astype(np.uint8)
d = (dec(plain + delta).astype(float) - dec(plain).astype(float)); res["delta_img"] = np.clip(128 + d * 2, 0, 255).astype(np.uint8)
print("delta rms / plain rms (latent units):", float(delta.pow(2).mean().sqrt()), float(plain.pow(2).mean().sqrt()))
res["rms"] = np.array([float((plain - x).pow(2).mean().sqrt()), float(delta.pow(2).mean().sqrt()), float((plain + delta - x).pow(2).mean().sqrt()), SIGMA]); print("rms plain-x, delta, corrected-x, sigma", res["rms"])
pr, pb = (d_r - d_e).float(), (d_b - d_e).float()
cos = float((pr * pb).sum() / (pr.norm() * pb.norm()))
res["push_rms"] = np.array([float(pr.pow(2).mean().sqrt()), float(pb.pow(2).mean().sqrt()), float((pr + pb).pow(2).mean().sqrt()), cos, float(d_e.pow(2).mean().sqrt())]); print("push_rms red, blue, sum, cosine, empty", res["push_rms"])
bright = lambda z: np.clip(128 + (dec(d_e + z).astype(float) - dec(d_e).astype(float)) * 1.5, 0, 255).astype(np.uint8)
res["push_red_img"], res["push_blue_img"] = bright(pr), bright(pb)
np.savez(sys.argv[1], **res); print({k: v.shape for k, v in res.items()}, {k: tuple(v.shape) for k, v in acts.items()})
