#!/usr/bin/env python3
"""Paper 1 Method A's in-training evaluation (paper1_interaction.py train --eval-every N; off by default).

Every N updates, and at update 0 (the plain sum) and the last update, the judged weights (EMA where averaged) sample K fixed tuning
touching seeds (default 48: the first 16 per count in seed order from split.json --set tuning --side touching, never an evaluation
seed) with the correction applied twice per step (paper1_interaction.py sample --delta-applications 2, the candidate recipe's
sampling), and paper1_count_read.py's per-seed read is run in-process on the decoded pictures: counts right, contact, mostly purple.
The pictures are the same uint8 pixels sample would write to PNG, so the read equals a read of the saved files.

Logged to W&B (when the run logs there) at the training update:
  eval/contact, eval/counts_right, eval/both_right, eval/mostly_purple   shares of the K seeds (0 to 1)
  eval/grid                                                            the K pictures, one row per asked count
  eval/pictures                                                        a table, one row per picture: update, seed, asked count,
                                                                       red count, blue count, contact, mostly purple, right, note
  reference/contact, ...                                               the candidate's same numbers on the same seeds, computed
                                                                       once and cached beside it, logged at every evaluation so
                                                                       it draws a flat line on the same chart
Locally, under <run>/monitor/: u<update:06d>.png (the grid) and monitor.jsonl (one line per evaluation with every per-seed row).
The evaluation draws no number from the training generators and runs under torch.random.fork_rng, so the training run's weights
are the same with or without it.
"""
import hashlib
import json
import time
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

import paper1_sample as ps
import paper1_count_read as pcr

CANDIDATE = ps.PAPER1_ROOT / "paper1-methodA-joint4-w192-u48k" / "interaction.pt"   # width 192, 7,274 scenes, 48,000 updates
SPLIT = ps.PAPER1_ROOT / "paper1-first-lone-red" / "split.json"
REFERENCE_DIR = ps.PAPER1_ROOT / "monitor-reference"
EVAL_EVERY_LAUNCH = 1000      # the interval a launch script turns on (TRAIN_MONITOR=1); measured cost in the module's commit
EVAL_SEEDS = 48
APPLICATIONS = 2              # the correction applied twice per step
TILE = 2                      # grid upscale


def note_of(row, k):
    """A short plain note on one picture: what is wrong with it, or "right"."""
    parts = []
    for colour, n in (("red", row["red_count"]), ("blue", row["blue_count"])):
        if n < k:
            parts.append(f"{colour} {n} of {k} (merged or dropped)")
        elif n > k:
            parts.append(f"{colour} {n} of {k} (extra)")
    if not row["contact"]:
        parts.append("not touching")
    if row["mostly_purple"]:
        parts.append("purple")
    return "; ".join(parts) or "right"


def pooled(rows):
    n = max(1, len(rows))
    return {"contact": sum(r["contact"] for r in rows) / n, "counts_right": sum(r["counts_right"] for r in rows) / n,
            "both_right": sum(r["right"] for r in rows) / n, "mostly_purple": sum(r["mostly_purple"] for r in rows) / n,
            "seeds": len(rows)}


class MethodAMonitor:
    def __init__(self, nets, encoder, folder, wb=None, seeds=EVAL_SEEDS, split=SPLIT, mean_empty=None,
                 reference=CANDIDATE, applications=APPLICATIONS, batch=64):
        if seeds % len(ps.COUNTS):
            raise SystemExit(f"--eval-seeds must be a multiple of {len(ps.COUNTS)} (the same number per count)")
        self.nets, self.encoder, self.wb, self.applications, self.batch = nets, encoder, wb, applications, batch
        self.folder = Path(folder) / "monitor"
        self.folder.mkdir(parents=True, exist_ok=True)
        per = seeds // len(ps.COUNTS)
        choice = Namespace(seeds=None, split=str(split), set="tuning", side="touching", limit=per)
        self.seeds = {k: ps.seeds_for(choice, k) for k in ps.COUNTS}
        if any(len(v) < per for v in self.seeds.values()):
            raise SystemExit(f"{split} has fewer than {per} tuning touching seeds for some count")
        self.empty = ps.load_mean_empty(pcr.MEAN_EMPTY if mean_empty is None else mean_empty)
        self.overlaps = {k: pcr.lone_overlap(k, self.seeds[k], self.empty) for k in ps.COUNTS}
        self.seconds = 0.0
        self.evaluations = 0
        self.reference = self._reference(reference) if reference and str(reference) != "none" else None
        if self.wb is not None and self.reference is not None:
            self.wb.summary.update({f"reference/{k}": v for k, v in self.reference["pooled"].items()})

    # -- drawing and reading -------------------------------------------------------------------------------------------------------

    @torch.no_grad()
    def draw(self, model):
        import paper1_interaction as pi
        t = ps.sigmas()
        images = {}
        for k in ps.COUNTS:
            out = []
            for batch in ps.batches(self.seeds[k], self.batch):
                x, _ = ps.starting_noise(batch)
                denoise = pi.interaction_denoiser(self.nets, model, k, len(batch), applications=self.applications)
                out.append(ps.to_uint8(self.encoder, ps.heun(denoise, x, t)))
            images[k] = np.concatenate(out)
        return images

    def read(self, images):
        rows = []
        for k in ps.COUNTS:
            pics = torch.from_numpy(images[k]).float() / 255.0          # what load_pictures returns for the saved PNGs
            rc, bc = pcr.count_objects(pics, self.empty)
            for seed, r in zip(self.seeds[k], pcr.right_read(pics, self.empty, k, rc, bc, self.overlaps[k])):
                rows.append({"seed": seed, "asked_count": k, **r, "note": note_of(r, k)})
        return rows

    def grid(self, images, rows, path):
        """One row per asked count, one column per seed, each picture upscaled with its seed and read under it."""
        per = len(self.seeds[ps.COUNTS[0]])
        side, label, gap = 64 * TILE, 22, 2
        page = Image.new("RGB", (per * (side + gap), len(ps.COUNTS) * (side + label + gap)), "white")
        d = ImageDraw.Draw(page)
        it = iter(rows)
        for r, k in enumerate(ps.COUNTS):
            for c in range(per):
                row = next(it)
                x, y = c * (side + gap), r * (side + label + gap)
                page.paste(Image.fromarray(images[k][c], "RGB").resize((side, side), Image.NEAREST), (x, y))
                mark = "ok" if row["right"] else ("purple" if row["mostly_purple"] else "x")
                d.text((x + 1, y + side), f"{row['seed']} k{k}", fill="black")
                d.text((x + 1, y + side + 10), f"R{row['red_count']} B{row['blue_count']} {'c' if row['contact'] else '-'} {mark}",
                       fill="black" if row["right"] else "red")
        page.save(path)
        return path

    # -- the reference ---------------------------------------------------------------------------------------------------------------

    def _reference(self, path):
        """The candidate's read on the same seeds: from REFERENCE_DIR if cached, else drawn once now and cached."""
        import paper1_interaction as pi
        path = Path(path)
        key = hashlib.sha256(json.dumps({"ckpt": str(path), "mtime": path.stat().st_mtime, "seeds": self.seeds,
                                         "applications": self.applications}, sort_keys=True).encode()).hexdigest()[:12]
        cache = REFERENCE_DIR / f"{path.parent.name}-{key}.json"
        if cache.exists():
            return json.loads(cache.read_text())
        model, record = pi.load_interaction(path)
        with torch.random.fork_rng(devices=[torch.cuda.current_device()] if torch.cuda.is_available() else []):
            images = self.draw(model)
        rows = self.read(images)
        REFERENCE_DIR.mkdir(parents=True, exist_ok=True)
        grid = self.grid(images, rows, cache.with_suffix(".png"))
        out = {"checkpoint": str(path), "checkpoint_update": record.get("update"), "applications": self.applications,
               "seeds": self.seeds, "pooled": pooled(rows), "rows": rows, "grid": str(grid)}
        cache.write_text(json.dumps(out, indent=1) + "\n")
        del model
        return out

    # -- one evaluation --------------------------------------------------------------------------------------------------------------

    def evaluate(self, model, update):
        begin = time.time()
        was_training = model.training
        model.eval()
        with torch.random.fork_rng(devices=[torch.cuda.current_device()] if torch.cuda.is_available() else []):
            images = self.draw(model)
        if was_training:
            model.train()
        rows = self.read(images)
        numbers = pooled(rows)
        grid = self.grid(images, rows, self.folder / f"u{update:06d}.png")
        with open(self.folder / "monitor.jsonl", "a") as f:
            f.write(json.dumps({"update": update, **numbers, "rows": rows}) + "\n")
        if self.wb is not None:
            import wandb
            table = wandb.Table(columns=["update", "seed", "asked count", "red count", "blue count", "contact", "mostly purple",
                                         "right", "note", "picture", "owner note"])
            for k in ps.COUNTS:
                for i, seed in enumerate(self.seeds[k]):
                    r = next(x for x in rows if x["seed"] == seed and x["asked_count"] == k)
                    table.add_data(update, seed, k, r["red_count"], r["blue_count"], r["contact"], r["mostly_purple"], r["right"],
                                   r["note"], wandb.Image(Image.fromarray(images[k][i], "RGB").resize((128, 128), Image.NEAREST)),
                                   "")
            log = {f"eval/{k}": v for k, v in numbers.items() if k != "seeds"}
            log.update({"eval/grid": wandb.Image(str(grid), caption=f"update {update}: rows counts 1, 2, 3; R/B the read counts, "
                                                                     "c contact, ok right"),
                        "eval/pictures": table})
            if self.reference is not None:
                log.update({f"reference/{k}": v for k, v in self.reference["pooled"].items() if k != "seeds"})
            self.wb.log(log, step=update)
        seconds = time.time() - begin
        self.seconds += seconds
        self.evaluations += 1
        print(json.dumps({"update": update, "eval": {k: round(v, 4) if isinstance(v, float) else v for k, v in numbers.items()},
                          "eval_seconds": round(seconds, 1)}), flush=True)
        return numbers

    def summary(self, train_seconds):
        return {"eval_seeds": self.seeds, "eval_applications": self.applications, "evaluations": self.evaluations,
                "eval_seconds_total": round(self.seconds, 1),
                "eval_share_of_run": round(self.seconds / max(1e-9, train_seconds), 4),
                "reference": None if self.reference is None else {"checkpoint": self.reference["checkpoint"],
                                                                    "pooled": self.reference["pooled"]}}
