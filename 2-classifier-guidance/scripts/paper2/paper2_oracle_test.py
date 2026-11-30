"""Paper 2's oracle test (queue item P2-i, supervisor page 2026-11-30 05:00 UTC): can the identity dial learn to prefer
verified good pictures over matched bad ones at all?

A matched pair is two branches of one animal pair, seed and branch step, where one picture was called two clear and
the other a failure kind (hybrid, two of one kind, borrowed part, wrong species), so the two share style and layout
and differ in identity. The kept pairs are listed in pairs.json (written by hand after looking at every pair), each
with a split: "train" (16 pairs from 8 animal pairs) or "heldout" (16 pairs from animal pairs the training never saw).

    prepare   VAE-encode the pictures that have no saved latent (the identity-lock branches), check the encoding
              against two saved pilot latents, and write train.jsonl and heldout.jsonl in the shape
              paper2_identity_dial.py --objective dpo reads.
    measure   preference accuracy: for each pair, the implicit reward margin the DPO loss uses,
                  inside = -beta/2 * [(e_dial(w) - e_frozen(w)) - (e_dial(l) - e_frozen(l))],
              averaged over every step k of the window (6 to 15) and 4 fixed noises per step (the same noise for
              the winner and the loser, and for every checkpoint). A pair counts as preferred when its mean margin
              is above 0. The untrained dial (up-projection at zero) gives a margin of exactly 0 on every pair, so
              its accuracy is 0 strict wins (chance 0.5). The frozen model's own preference (does CO3's U-Net
              already denoise the winner better, e_frozen(w) < e_frozen(l)) is reported beside it.

Bar (fixed at 05:00 UTC, unchanged): accuracy at least 0.9 on the training pairs means the dial can learn them; at
least 0.7 on the held-out pairs means it generalises.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paper2_identity_dial as dial_mod  # noqa: E402

N_NOISES = 4
NOISE_SEED = 7_700_000


def load_pairs(path: Path) -> list[dict]:
    return json.loads(Path(path).read_text())


def prepare(a: argparse.Namespace) -> None:
    import numpy as np
    from PIL import Image
    out = Path(a.out)
    (out / "latents").mkdir(parents=True, exist_ok=True)
    pairs = load_pairs(a.pairs)
    sampler = dial_mod.co3_sampler(a.device, out)
    import copy
    vae = copy.deepcopy(sampler.model.vae).to(torch.float32)
    sf = vae.config.scaling_factor

    @torch.no_grad()
    def encode(png: str) -> torch.Tensor:
        im = np.asarray(Image.open(png).convert("RGB"), dtype=np.float32) / 127.5 - 1.0
        x = torch.from_numpy(im).permute(2, 0, 1)[None].to(a.device)
        return (vae.encode(x).latent_dist.mean * sf).to(torch.float16).cpu()

    # The check: two pilot pictures encoded against the latents CO3 actually finished with.
    check = []
    for r in [p for p in pairs if p["winner"]][:2]:
        saved = torch.load(r["winner"], map_location="cpu").float()
        enc = encode(r["winner_picture"]).float()
        rel = float((enc - saved).norm() / saved.norm())
        cos = float(torch.nn.functional.cosine_similarity(enc.flatten(), saved.flatten(), dim=0))
        check.append({"picture": r["winner_picture"], "relative_l2": rel, "cosine": cos})
        print(f"encode check: relative L2 {rel:.4f}, cosine {cos:.4f}", flush=True)
    files = {"train": open(out / "train.jsonl", "w"), "heldout": open(out / "heldout.jsonl", "w")}
    for r in pairs:
        if not r["winner"]:
            for side in ("winner", "loser"):
                path = out / "latents" / f"{r['id']}-{side}.pt"
                if not path.exists():
                    torch.save(encode(r[f"{side}_picture"]), path)
                r[side] = str(path)
        files[r["split"]].write(json.dumps({k: r[k] for k in ("id", "a", "b", "pair", "seed", "branch_step", "source",
                                                              "winner", "loser", "winner_picture", "loser_picture")})
                                + "\n")
    for f in files.values():
        f.close()
    (out / "encode-check.json").write_text(json.dumps(check, indent=1))
    print(f"wrote {out}/train.jsonl and heldout.jsonl", flush=True)


def measure(a: argparse.Namespace) -> None:
    out = Path(a.out)
    sampler = dial_mod.co3_sampler(a.device, out.parent)
    dial = dial_mod.attach_dial(sampler.unet, dial_mod.RANK)
    zero = {k: v.clone() for k, v in dial.state().items()}
    ckpts = {"untrained": None, **{Path(c).parent.name: c for c in a.ckpts}}
    states = {name: (zero if c is None else torch.load(c, map_location="cpu", weights_only=False)["dial_state"])
              for name, c in ckpts.items()}
    window = range(a.window[0], a.window[1])
    device = next(sampler.unet.parameters()).device
    rows = []
    for split, path in (("train", a.train), ("heldout", a.heldout)):
        for r in dial_mod.read_preferences(Path(path)):
            sampler.set_pair(r["a"], r["b"])
            w, l = r["winner_latent"].to(device), r["loser_latent"].to(device)
            errs = {name: [] for name in states}   # per (k, noise): (e_w, e_l)
            for k in window:
                at = sampler.alpha(k)
                for j in range(N_NOISES):
                    noise = torch.randn(w.shape, generator=torch.Generator().manual_seed(NOISE_SEED + 100 * k + j))
                    noise = noise.to(device, torch.float32)
                    xw = (at.sqrt() * w.float() + (1 - at).sqrt() * noise).to(w.dtype)
                    xl = (at.sqrt() * l.float() + (1 - at).sqrt() * noise).to(l.dtype)
                    for name, st in states.items():
                        dial.load_state(st)
                        dial.set_strength(0.0 if name == "untrained" else 1.0)   # untrained = frozen, as in training
                        with torch.no_grad():
                            ew = float(((sampler.cond_eps(xw, k).float() - noise) ** 2).mean())
                            el = float(((sampler.cond_eps(xl, k).float() - noise) ** 2).mean())
                        errs[name].append((ew, el))
            ref = errs["untrained"]
            row = {"split": split, "id": r.get("id"), "pair": r["pair"], "seed": r["seed"],
                   "frozen_margin": sum(el - ew for ew, el in ref) / len(ref)}
            for name in states:
                ins = [-0.5 * a.beta * ((dw - rw) - (dl - rl)) for (dw, dl), (rw, rl) in zip(errs[name], ref)]
                row[f"{name}_margin"] = sum(ins) / len(ins)
                row[f"{name}_cells_above_0"] = sum(x > 0 for x in ins) / len(ins)
            rows.append(row)
            print(json.dumps(row), flush=True)
    summary = {"beta": a.beta, "window": list(a.window), "noises_per_step": N_NOISES, "ckpts": ckpts,
               "bar": {"train": 0.9, "heldout": 0.7}}
    for split in ("train", "heldout"):
        sel = [x for x in rows if x["split"] == split]
        s = {"n": len(sel), "frozen_prefers_winner": sum(x["frozen_margin"] > 0 for x in sel) / len(sel)}
        for name in states:
            s[f"{name}_accuracy"] = sum(x[f"{name}_margin"] > 0 for x in sel) / len(sel)
            s[f"{name}_ties"] = sum(x[f"{name}_margin"] == 0 for x in sel) / len(sel)
            s[f"{name}_mean_cells_above_0"] = sum(x[f"{name}_cells_above_0"] for x in sel) / len(sel)
        summary[split] = s
    out.write_text(json.dumps({"summary": summary, "pairs": rows}, indent=1))
    print(json.dumps(summary, indent=1), flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("prepare")
    q.add_argument("--pairs", type=Path, required=True)
    q.add_argument("--out", type=Path, required=True)
    q.add_argument("--device", default="cuda")
    m = sub.add_parser("measure")
    m.add_argument("--train", type=Path, required=True)
    m.add_argument("--heldout", type=Path, required=True)
    m.add_argument("--ckpts", nargs="+", required=True, help="dial.pt files; each is named by its folder")
    m.add_argument("--beta", type=float, default=5000.0)
    m.add_argument("--window", type=int, nargs=2, default=(6, 16))
    m.add_argument("--out", type=Path, required=True)
    m.add_argument("--device", default="cuda")
    a = p.parse_args()
    {"prepare": prepare, "measure": measure}[a.cmd](a)


if __name__ == "__main__":
    main()
