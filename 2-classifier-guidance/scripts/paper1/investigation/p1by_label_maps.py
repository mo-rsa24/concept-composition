"""P1-by: do the frozen lone experts know where their count lives? Measurement, no bar (supervisor.md, P1-by).

For each lone expert (red, blue), 32 check cases per count (split.json check set) of its own lone pictures, noised to sigma at
steps 8, 14, 20 with the seed's own unit noise. Maps: (1) count difference |D(x, s, k) - D(x, s, k')| summed over channels, for
each other count k'; (2) label gradient: per-pixel size of dD/d(label) at the true one-hot (summed over the 3 label entries and the
3 colour channels, squared then rooted). Read: share of the map inside the object pixels (that colour's foreground against the mean
empty scene, dilated 1 pixel) divided by the object pixels' share of the picture. Also the experts alone on the 626 evaluation
cases by the learned counter, per count. Writes label-maps.json and two example sheets."""
import json, sys
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, "/home-mscluster/mmolefe/Playground/PhD/projective-composition/reference/edm2")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent)); sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper1_sample as ps, paper1_count_read as pcr, exp_f_common as fc
from PIL import Image
B = Path("/datasets/mmolefe/poe_repair_min/paper1"); OUT = B / "paper1-p1by-label-maps"; OUT.mkdir(exist_ok=True)
st = json.loads((B / "paper1-methodA-joint4-w192-u48k-centre/train.json").read_text())["settings"]
split = json.loads((B / "paper1-first-lone-red/split.json").read_text())
empty = ps.load_mean_empty(fc.MEAN_EMPTY)
STEPS = (8, 14, 20); sig_all = ps.sigmas()
res = {"steps": STEPS, "sigmas": [float(sig_all[s]) for s in STEPS], "experts": {}}
examples = {}
for colour, key, ch in (("red", "red_net", 0), ("blue", "blue_net", 2)):
    net = ps.load_net(st[key])[0]
    folder = B / f"paper1-first-lone-{colour}"
    res["experts"][colour] = {}
    for k in (1, 2, 3):
        sp = split["check"][f"count-{k}"]; seeds = sorted(sp["touching"] + sp["apart"])[:32]
        pics = torch.stack([torch.from_numpy(np.asarray(Image.open(folder / f"count-{k}/{s:06d}.png").convert("RGB"))).permute(2, 0, 1).float() / 127.5 - 1 for s in seeds]).to(ps.DEV)
        p01 = (pics + 1) / 2
        fg = (p01 - empty.to(ps.DEV).view(1, 3, 64, 64).expand_as(p01) if empty.dim() == 3 else p01 - empty.to(ps.DEV)).abs().amax(1) > ps.MASK_THRESHOLD
        if colour == "red": col = (p01[:, 0] - p01[:, 2]) > 0.08
        else: col = (p01[:, 2] - p01[:, 0]) > 0.08
        mask = F.max_pool2d((fg & col).float()[:, None], 3, 1, 1)[:, 0] > 0
        area = mask.float().mean((1, 2)).clamp(min=1e-4)
        eps, _ = ps.unit_noise(seeds); eps = eps.float().to(ps.DEV)
        row = {}
        for st_i, step in enumerate(STEPS):
            s = float(sig_all[step]); x = pics + s * eps; sv = torch.full((len(seeds),), s, device=ps.DEV)
            with torch.no_grad():
                D = {kk: net(x, sv, F.one_hot(torch.full((len(seeds),), kk - 1, device=ps.DEV), 3).float()).float() for kk in (1, 2, 3)}
            diffs = {}
            for kk in (1, 2, 3):
                if kk == k: continue
                m = (D[k] - D[kk]).abs().sum(1)
                share = (m * mask).sum((1, 2)) / m.sum((1, 2)).clamp(min=1e-12)
                diffs[f"{k}_vs_{kk}"] = {"ratio_mean": float((share / area).mean()), "ratio_median": float((share / area).median()),
                                         "mean_abs": float(m.mean())}
            lab = F.one_hot(torch.full((len(seeds),), k - 1, device=ps.DEV), 3).float().requires_grad_(True)
            g2 = torch.zeros(len(seeds), 64, 64, device=ps.DEV)
            out = net(x, sv, lab).float()
            for c in range(3):
                for j in range(3):
                    gj = torch.autograd.grad(out[:, c].sum() if False else out[:, c], lab, grad_outputs=None, retain_graph=True, allow_unused=True) if False else None
            # per-pixel Jacobian norm: vector-Jacobian products are per-label; use 3 forward-mode-free passes via finite basis
            jac = []
            for j in range(3):
                e = torch.zeros(3, device=ps.DEV); e[j] = 1e-2
                with torch.no_grad():
                    jac.append((net(x, sv, lab.detach() + e).float() - out.detach()) / 1e-2)
            gmap = torch.sqrt(sum((J_ ** 2).sum(1) for J_ in jac))
            gshare = (gmap * mask).sum((1, 2)) / gmap.sum((1, 2)).clamp(min=1e-12)
            row[str(step)] = {"count_difference": diffs, "label_gradient": {"ratio_mean": float((gshare / area).mean()), "ratio_median": float((gshare / area).median())},
                              "object_area_share": float(area.mean())}
            if colour == "red" and k == 2 and step == 14:
                examples = {"pics": p01[:6].permute(0, 2, 3, 1).cpu().numpy(), "d2_vs_3": (D[2] - D[3]).abs().sum(1)[:6].cpu().numpy(),
                            "d2_vs_1": (D[2] - D[1]).abs().sum(1)[:6].cpu().numpy(), "grad": gmap[:6].cpu().numpy(), "D2": ((D[2][:6] + 1) / 2).clamp(0, 1).permute(0, 2, 3, 1).cpu().numpy(),
                            "D3": ((D[3][:6] + 1) / 2).clamp(0, 1).permute(0, 2, 3, 1).cpu().numpy(), "seeds": seeds[:6]}
        res["experts"][colour][f"count-{k}"] = {"seeds": len(seeds), "by_step": row}
        print(colour, k, json.dumps({s_: {"diff": {a: round(b["ratio_median"], 2) for a, b in r["count_difference"].items()}, "grad": round(r["label_gradient"]["ratio_median"], 2)} for s_, r in row.items()}), flush=True)
    del net; torch.cuda.empty_cache()
# the experts alone, per count, learned counter, on the 626 evaluation cases (the cases the P1-bb read used)
big = {(k, p.stem) for k in (1, 2, 3) for p in (B / f"paper1-p1bb-read/lone-red/count-{k}").glob("*.png")}
per = {}
for colour, idx in (("red", 0), ("blue", 1)):
    ks = sorted(big); r = fc.read_paths([str(B / f"paper1-first-lone-{colour}/count-{k}/{s}.png") for k, s in ks], empty)
    for k in (1, 2, 3):
        sel = [i for i, (kk, _) in enumerate(ks) if kk == k]
        got = [int(r["learned"][i][idx]) for i in sel]
        per.setdefault(colour, {})[f"count-{k}"] = {"cases": len(sel), "right": sum(g == k for g in got),
                                                     "histogram": {str(v): got.count(v) for v in sorted(set(got))}}
res["experts_alone_626"] = per; print(json.dumps(per))
np.savez_compressed(OUT / "examples-red-k2-step14.npz", **examples)
(OUT / "label-maps.json").write_text(json.dumps(res, indent=1) + "\n"); print("written", OUT)
