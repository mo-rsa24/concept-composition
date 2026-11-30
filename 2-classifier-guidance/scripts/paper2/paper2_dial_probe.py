#!/usr/bin/env python3
"""Dial probe D5 (supervisor page, 2026-11-30 12:55 UTC): the oracle dial's strength on its own preference pairs.

The oracle test's dial (paper2-oracle-test/train/ckpt-1000/dial.pt) at strengths 0, 0.5, 1, 2 and 3, on the 16 training pairs and
16 held-out pairs of paper2-oracle-test/pairs.json, each drawn at that preference pair's own seed (31 distinct animal pair and seed
combinations; gorilla and chimpanzee at seed 15003 appears once). Evidence rule, written before any run: on training pairs the
picture moves from the failed toward the good identity as strength rises; on held-out pairs, any strength at which identity moves
without style breaking.

One process, drawn as paper2_identity_dial.py draw-co3 and draw draw them: the CO3 row (strength 0) first, by a U-Net with no adapter
attached (the dial is never set to strength 0; 04-full-ladder.md, rule 14), then the dial is attached once and each strength is
drawn through draw_rows, from the checkpoint's own first step. Outputs <out>/s-<strength>/<slug>/seed-<seed>.png, pictures.csv per
strength, and probe.json.

  python paper2_dial_probe.py --out /datasets/mmolefe/poe_repair_min/dial-probes/d5
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paper2_identity_dial as pid  # noqa: E402

ORACLE = pid.PAPER2_DATASETS / "paper2-oracle-test"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", type=Path, default=ORACLE / "pairs.json")
    ap.add_argument("--ckpt", type=Path, default=ORACLE / "train" / "ckpt-1000" / "dial.pt")
    ap.add_argument("--strengths", default="0.5,1,2,3")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    entries = json.loads(a.pairs.read_text())
    combos = sorted({(e["a"], e["b"], e["seed"]) for e in entries})
    sampler = pid.co3_sampler(a.device, a.out / "_co3")
    if any(isinstance(m, pid.DialLinear) for m in sampler.unet.modules()):
        raise SystemExit("the CO3 row is drawn by a U-Net with no adapter attached")
    begin, rows = time.time(), {}

    def draw(dial, strength, tag):
        drawn = []
        for pa, pb, seed in combos:
            drawn += pid.draw_rows(sampler, dial, dial_from, strength, [(pa, pb, 1.0)], [seed], a.out / tag)
        pid.write_pictures(a.out / tag / "pictures.csv", [{"picture": d["picture"], "a": d["pair"].split("|")[0],
                                                           "b": d["pair"].split("|")[1], "pair": d["pair"], "seed": d["seed"]}
                                                          for d in drawn])
        rows[tag] = {"strength": strength, "pictures": len(drawn), "minutes": round((time.time() - begin) / 60, 2)}
        print(json.dumps({tag: rows[tag]}), flush=True)

    saved = torch.load(str(a.ckpt), map_location="cpu", weights_only=False)
    dial_from = saved.get("dial_from_step")
    draw(None, 0.0, "s-0")
    strengths = [float(s) for s in a.strengths.split(",")]
    dial = pid.load_dial(sampler.unet, a.ckpt, strengths[0])
    for s in strengths:
        draw(dial, s, f"s-{s:g}")
    (a.out / "probe.json").write_text(json.dumps({
        "ckpt": str(a.ckpt), "pairs": str(a.pairs), "dial_from_step": dial_from, "attention": sampler.attention,
        "combinations": [{"a": pa, "b": pb, "seed": s} for pa, pb, s in combos], "rows": rows,
        "rule": "strength 0 is CO3 drawn before the dial was attached; each other strength through draw_rows"}, indent=1))


if __name__ == "__main__":
    main()
