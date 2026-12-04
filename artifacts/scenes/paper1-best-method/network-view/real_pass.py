"""One real pass of the best method's networks for seed 20025, count 2, at step 14's noise level, saved for the network views.
x is the picked finished picture (try 1) noised to sigma at step 14 with the seed's own unit noise; the three frozen experts,
the trained correction (two applications) and the accurate counter are the real networks of the run. CPU only."""
import json, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, "/home-mscluster/mmolefe/Playground/PhD/projective-composition/reference/edm2")
sys.path.insert(0, "/home-mscluster/mmolefe/Playground/PhD/concept-composition/2-classifier-guidance/scripts/paper1")
import paper1_sample as ps, paper1_interaction as pi, paper1_best_sampler as bs
from PIL import Image
HERE = Path(__file__).resolve().parent
B = Path("/datasets/mmolefe/poe_repair_min/paper1")
st = json.loads((B / "paper1-methodA-joint4-w192-u48k-centre/train.json").read_text())["settings"]
seed, k, step = 20025, 2, 14
nets = [ps.load_net(st[n])[0] for n in ("red_net", "blue_net", "empty_net")]
model, _ = pi.load_interaction(B / "paper1-methodA-joint4-w192-u48k-centre/interaction.pt")
sig = float(ps.sigmas()[step])
x0 = torch.from_numpy(np.asarray(Image.open(B / f"paper1-p1aj-n4-626/c2/tries/try-1/count-2/{seed + 1000000:06d}.png").convert("RGB"))).permute(2, 0, 1)[None].float() / 127.5 - 1
eps, _ = ps.unit_noise([seed]); eps = eps.float().to(ps.DEV); x0 = x0.to(ps.DEV)
x = x0 + sig * eps
s_t = torch.full((1,), sig, device=ps.DEV)
with torch.no_grad():
    kk = torch.tensor([k], device=ps.DEV); lab, _ = pi.count_labels(kk)
    dr, db, de = [t.float() for t in pi.expert_guesses(nets, x, s_t, lab)]
    d1 = model(x, s_t, kk, dr, db, de)
    c = d1
    d2 = model(x, s_t, kk, dr + c / 2, db + c / 2, de)
    plain = dr + db - de
    dnew = plain + d1 + d2
ctr = bs.LearnedCounter(B / "paper1-p1ai-counter/counter.pt")
tries = np.stack([np.asarray(Image.open(B / f"paper1-p1aj-n4-626/c2/tries/try-{j}/count-2/{seed + 1000000 * j:06d}.png").convert("RGB")) / 255.0 for j in range(4)])
heat = torch.sigmoid(ctr.net(torch.as_tensor(tries, dtype=torch.float32).permute(0, 3, 1, 2).to(ps.DEV))).detach().cpu().numpy()
peaks = ctr.read(tries)
def img(t): return np.clip((t[0].permute(1, 2, 0).cpu().numpy() + 1) / 2, 0, 1)
np.savez_compressed(HERE / "real_pass.npz", x=img(x), x0=img(x0), d_red=img(dr), d_blue=img(db), d_empty=img(de), plain=img(plain),
                    delta1=d1[0].permute(1, 2, 0).cpu().numpy(), delta2=d2[0].permute(1, 2, 0).cpu().numpy(), dnew=img(dnew), tries=tries, heat=heat,
                    sigma=sig, counter_width=ctr.net.e1[0].out_channels, counter_threshold=ctr.thr)
json.dump({"sigma_step14": sig, "peaks": peaks, "counter_width": ctr.net.e1[0].out_channels, "counter_threshold": ctr.thr,
           "counter_weights": sum(p.numel() for p in ctr.net.parameters()), "delta_abs_mean": [float(d1.abs().mean()), float(d2.abs().mean())],
           "plain_sum_range": [float(plain.min()), float(plain.max())]}, open(HERE / "real_pass.json", "w"), indent=1)
print(open(HERE / "real_pass.json").read())
