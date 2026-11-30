#!/usr/bin/env python3
"""Paper 1, queue item P1-t (supervisor page, RunPod batch two, 2026-11-30 13:35 UTC): does the plain product's success depend on
what the experts were trained on?

On the 16 by 16 squares toy (squares_toy.py), two pairs of red and blue experts, each composed by the plain sum
D_red + D_blue - D_empty (the plain product of the two densities over the empty scene) and sampled on the toy's 256 evaluation seeds:
  varied    the toy's existing experts: one square anywhere (169 positions), squares_toy.py experts (6,000 updates, seeds 1 and 2)
  centred   new experts trained, with the same recipe (Expert, train_expert, 6,000 updates, seeds 1 and 2), on one picture only: the
            square in the centre (top-left corner at row 6, column 6, covering rows and columns 6 to 9)
The empty-scene expert is the toy's existing one for both. Each pair is also composed from its exact denoisers (squares_toy.Exact)
as a reference line. Nothing asks for a position: the composition is asked for one red and one blue square, which the touching
pairs of the joint set show as separate squares.

Each picture is read with the toy's masks (squares_toy.masks: a pixel is red with R > 0.5 and B <= 0.5, blue with B > 0.5 and
R <= 0.5, purple with both above 0.5), and called, in this order:
  hybrid or overlap   some pixel is purple: the two squares were painted on the same pixels
  separate            no purple pixel, exactly one red and one blue 4-connected component
  other               anything else (a colour missing, or a colour in pieces)
Evidence rule, written on the supervisor page before the run: the product's success depends on the experts' data if the
hybrid-or-overlap share is at least 0.30 higher for the centred experts than for the varied ones (neural experts, the comparison
that trains both pairs the same way; the exact pairs are reported beside it).

Logged to W&B (prime_lab/poe-repair-animals-compose, run paper1-toy-centred-experts): each centred expert's training loss, and every
EVAL_EVERY updates the composed centred pair's three shares on the first EVAL_SEEDS evaluation seeds with a picture grid; at the end
the full table and the four-row grid. Outputs under $SQUARES_TOY_OUT/centred/ (default /datasets/mmolefe/poe_repair_min/toys/paper1):
expert-centred-red.pt, expert-centred-blue.pt, samples-*.pt, centred.json, centred-grid.png.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import squares_toy as st  # noqa: E402

OUT = Path(os.environ.get("SQUARES_TOY_OUT", "/datasets/mmolefe/poe_repair_min/toys/paper1"))
CENTRE = (6, 6)
UPDATES = int(os.environ.get("CENTRED_UPDATES", 6000))   # the varied experts' 6,000; the variable only shortens a smoke test
EVAL_EVERY, EVAL_SEEDS = 250, 64
RULE_GAP = 0.30


def centred_set(colour):
    pic = st._blank(1)
    st._paint(pic[0], *CENTRE, colour)
    return pic


def calls(x):
    red, blue, purple = st.masks(x)
    nr, nb = st.components(red), st.components(blue)
    has_purple = purple.flatten(1).any(1).cpu().numpy()
    separate = (~has_purple) & (nr == 1) & (nb == 1)
    return {"hybrid_or_overlap": float(has_purple.mean()), "separate": float(separate.mean()),
            "other": float(((~has_purple) & ~separate).mean()), "n": len(x)}


def train_logged(pics, seed, name, wb, red_blue_empty):
    """squares_toy.train_expert's loop, with the loss and the composed pair's calls logged as it trains."""
    torch.manual_seed(seed)
    model = st.Expert().to(st.DEV)
    opt = torch.optim.Adam(model.parameters(), lr=5e-4, betas=(0.9, 0.99))
    X = pics.to(st.DEV)
    curve = []
    for u in range(UPDATES):
        x0 = X[torch.randint(len(X), (256,), device=st.DEV)]
        s = st.draw_sigma(256)
        D = model(x0 + s.view(-1, 1, 1, 1) * torch.randn_like(x0), s)
        loss = st.edm_loss(D, x0, s, model.net.logvar(s))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if u % 50 == 0 and wb is not None:
            wb.log({f"{name}/loss": float(loss.detach()), f"{name}/update": u})
        if u % 500 == 0 or u == UPDATES - 1:
            curve.append((u, float(loss.detach())))
    return model.eval().requires_grad_(False), curve


def main():
    t0 = time.time()
    folder = OUT / "centred"
    folder.mkdir(parents=True, exist_ok=True)
    wb = None
    try:
        import wandb
        wb = wandb.init(entity="prime_lab", project="poe-repair-animals-compose", name="paper1-toy-centred-experts",
                        job_type="paper1-toy", dir=str(folder),
                        config={"item": "P1-t", "centre_top_left": CENTRE, "updates": UPDATES, "seeds": {"red": 1, "blue": 2},
                                "eval_every": EVAL_EVERY, "eval_seeds": EVAL_SEEDS, "rule_gap": RULE_GAP})
    except Exception as error:
        print(json.dumps({"wandb": f"not logging: {error}"}), flush=True)
    st.OUT = OUT
    red_v, blue_v, empty = st.load_experts()
    (e, r, b, j, meta), (Ee, Er, Eb, Ej) = st.sets_and_exact()
    cr, cb = centred_set(st.RED), centred_set(st.BLUE)
    curves = {}
    red_c, curves["red"] = train_logged(cr, 1, "centred-red", wb, None)
    torch.save(red_c.state_dict(), folder / "expert-centred-red.pt")
    blue_c = None

    # blue trains with the composed pair evaluated as it learns (red is already trained)
    torch.manual_seed(2)
    model = st.Expert().to(st.DEV)
    opt = torch.optim.Adam(model.parameters(), lr=5e-4, betas=(0.9, 0.99))
    X = cb.to(st.DEV)
    curve, evals = [], []
    for u in range(UPDATES + 1):
        if u % EVAL_EVERY == 0:
            model.eval()
            with torch.no_grad():
                xs = st.sample(st.plainsum_denoiser(red_c, model, empty), seeds=st.EVAL_SEEDS[:EVAL_SEEDS])
            model.train()
            c = calls(xs)
            evals.append({"update": u, **c})
            print(json.dumps({"update": u, **c}), flush=True)
            if wb is not None:
                st.grid([xs[:32]], [f"centred u{u}"], folder / "eval-latest.png")
                wb.log({"eval/hybrid_or_overlap": c["hybrid_or_overlap"], "eval/separate": c["separate"], "eval/other": c["other"],
                        "eval/grid": wandb.Image(str(folder / "eval-latest.png"), caption=f"centred pair, blue at update {u}"),
                        "centred-blue/update": u})
        if u == UPDATES:
            break
        x0 = X[torch.randint(len(X), (256,), device=st.DEV)]
        s = st.draw_sigma(256)
        D = model(x0 + s.view(-1, 1, 1, 1) * torch.randn_like(x0), s)
        loss = st.edm_loss(D, x0, s, model.net.logvar(s))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if u % 50 == 0 and wb is not None:
            wb.log({"centred-blue/loss": float(loss.detach()), "centred-blue/update": u})
        if u % 500 == 0 or u == UPDATES - 1:
            curve.append((u, float(loss.detach())))
    blue_c = model.eval().requires_grad_(False)
    curves["blue"] = curve
    torch.save(blue_c.state_dict(), folder / "expert-centred-blue.pt")

    Ecr, Ecb = st.Exact(cr), st.Exact(cb)
    rows = {}
    with torch.no_grad():
        for key, den in (("varied neural", st.plainsum_denoiser(red_v, blue_v, empty)),
                         ("centred neural", st.plainsum_denoiser(red_c, blue_c, empty)),
                         ("varied exact", st.plainsum_denoiser(Er, Eb, Ee)),
                         ("centred exact", st.plainsum_denoiser(Ecr, Ecb, Ee))):
            xs = st.sample(den)
            torch.save(xs.cpu(), folder / f"samples-{key.replace(' ', '-')}.pt")
            rows[key] = {**calls(xs), "toy_metrics": st.metrics(xs, j)}
            print(key, json.dumps({k: rows[key][k] for k in ("hybrid_or_overlap", "separate", "other")}), flush=True)
    pics = [torch.load(folder / f"samples-{k.replace(' ', '-')}.pt") for k in rows]
    st.grid(pics, list(rows), folder / "centred-grid.png")
    gap = rows["centred neural"]["hybrid_or_overlap"] - rows["varied neural"]["hybrid_or_overlap"]
    gap_exact = rows["centred exact"]["hybrid_or_overlap"] - rows["varied exact"]["hybrid_or_overlap"]
    result = {"rule": f"evidence that the product's success depends on the experts' data if the centred experts' hybrid-or-overlap "
                      f"share is at least {RULE_GAP} above the varied experts' (neural)",
              "rows": rows, "gap_neural": round(gap, 4), "gap_exact": round(gap_exact, 4),
              "evidence": bool(gap >= RULE_GAP), "centred_training_curves": curves, "eval_during_blue_training": evals,
              "seeds": len(st.EVAL_SEEDS), "seconds": round(time.time() - t0, 1), "device": str(torch.cuda.get_device_name(0))
              if torch.cuda.is_available() else "cpu", "wandb_run": wb.url if wb is not None else None}
    (folder / "centred.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({"gap_neural": result["gap_neural"], "gap_exact": result["gap_exact"], "evidence": result["evidence"]}),
          flush=True)
    if wb is not None:
        import wandb as _w
        wb.log({"final/grid": _w.Image(str(folder / "centred-grid.png"),
                                       caption="rows: varied neural, centred neural, varied exact, centred exact"),
                **{f"final/{k}/{m}": rows[k][m] for k in rows for m in ("hybrid_or_overlap", "separate", "other")},
                "final/gap_neural": gap, "final/gap_exact": gap_exact})
        wb.finish()


if __name__ == "__main__":
    import wandb  # noqa: F401  (imported here so the in-loop wandb.Image resolves)
    main()
