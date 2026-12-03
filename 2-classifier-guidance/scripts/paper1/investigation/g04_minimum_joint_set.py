#!/usr/bin/env python3
"""EXP-G-04 (Paper 1 investigation, master register draft, commit 85829943): the minimum joint set's subsets, its fixed validation
scenes and the contact census, drawn before any training. CPU only.

What it reads.
  The pack: paper1-pack-joint4-touching/s1, 7,274 joint scenes at 64 pixels (count-<k>/<number>.png). Every scene in it passed the
  pack's touching rule (paper1_pack.near on the red and blue mask unions). The file number says which render set it came from:
      000000 to 099999   paper1-render-joint2, render index = number            (paper1-pack-joint2/k2700-s1)
      100000 to 199999   paper1-first-render-joint, index = number - 100,000    (paper1-diag-pack-k384/k384-s1)
      200000 to 299999   paper1-render-joint3, index = number - 200,000         (paper1-pack-joint3/k5400-s1)
      400000 to 499999   paper1-render-joint4, index = number - 400,000         (paper1-pack-joint4/k5400-s1)
  (the launchers p1-methodA-joint2.sh, p1-methodA-joint3.sh and p1-methodA-joint4-u48k.sh under paper1/launch/ wrote these offsets).
  Each pack picture is checked byte for byte against its source pack's picture, so the mapping is proved, not assumed.

The training part. paper1_interaction.split_scenes, the rule every correction and the joint rival were trained under: identical
pictures grouped, groups in render-number order, every tenth group held out. 6,546 training scenes, 728 held out; the held-out names
must equal paper1-joint-rival/pack.json's validation_names, or the script stops.

Independent scenes only. A group of identical pictures counts as one scene (its lowest file number is kept); the census reports how
many groups hold more than one file. No augmented copy enters a subset.

Subsets (the register row's data_and_split). Sizes 50, 100, 200, 500 for draws 0, 1, 2 and 1,000 for draws 0 and 1. Draw d is one
fixed random order of each count's training scenes (numpy default_rng(d).permutation over the scenes sorted by name); a size-N subset
takes, per count, the first n_k scenes of that order, with n_k keeping the pack's count shares (paper1_subset_pack.shares over the
pack's 775, 2,590, 3,909). So within a draw 50 sits inside 100 inside 200 inside 500 (inside 1,000 for draws 0 and 1). Draws are
independent of each other; they may share scenes by chance, and the census reports how many.

Validation. A fixed 300 of the 728 held-out scenes, count shares as the pack, drawn with numpy default_rng(VALIDATION_SEED). Never in
any subset (checked).

The census (per subset and for the validation set and the whole training part), from the renders' per-object masks at 64 pixels
(object pixel = covered at least half, paper1_pack.MASK_COVER):
  scenes, per count
  scene contact rate     share of scenes with at least one red object within 1 pixel of a blue object (paper1_pack.near per pair)
  pairs                  red-blue object pairs, k x k per scene
  N_contact              red-blue pairs in contact (paper1_pack.near on the two objects' own masks)
  pair contact rate      N_contact / pairs
  contact pairs per scene, its distribution (0, 1, 2, ... per scene)
  N_contact counts pairs, but pairs in one scene are not independent (AUD-003): the scene is the unit, and the census gives both.

Outputs:
  /datasets/mmolefe/poe_repair_min/paper1/paper1-g04-subsets/
      subsets.json                  every subset's scene ids (pack name, render set, render index) with its draw seed and size
      d<draw>-n<size>.txt           one pack name per line, the list a training run is handed
      validation-300.txt
  /datasets/mmolefe/poe_repair_min/paper1/paper1-exp-g04-protocol/
      contact-census.json           the census
      protocol.json                 the machine-readable protocol (T, M, sizes, budget, checkpoint rule) with the subset file hashes

  python g04_minimum_joint_set.py
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
PAPER1 = HERE.parent
sys.path.insert(0, str(PAPER1))
import paper1_pack as pp  # noqa: E402
import paper1_subset_pack as psp  # noqa: E402

ROOT = Path("/datasets/mmolefe/poe_repair_min/paper1")
PACK = ROOT / "paper1-pack-joint4-touching" / "s1"
RIVAL_PACK = ROOT / "paper1-joint-rival" / "pack.json"
SUBSET_DIR = ROOT / "paper1-g04-subsets"
OUT_DIR = ROOT / "paper1-exp-g04-protocol"
SIZES = {0: (50, 100, 200, 500, 1000), 1: (50, 100, 200, 500, 1000), 2: (50, 100, 200, 500)}
VALIDATION_SIZE = 300
VALIDATION_SEED = 20261203
VAL_NTH = 10                                    # paper1_interaction.VAL_NTH
SOURCES = [  # (lowest number, highest number, render folder, offset, source pack part)
    (0, 99999, ROOT / "paper1-render-joint2" / "renders" / "joint", 0, ROOT / "paper1-pack-joint2" / "k2700-s1"),
    (100000, 199999, ROOT / "paper1-first-render-joint" / "renders" / "joint", 100000, ROOT / "paper1-diag-pack-k384" / "k384-s1"),
    (200000, 299999, ROOT / "paper1-render-joint3" / "renders" / "joint", 200000, ROOT / "paper1-pack-joint3" / "k5400-s1"),
    (400000, 499999, ROOT / "paper1-render-joint4" / "renders" / "joint", 400000, ROOT / "paper1-pack-joint4" / "k5400-s1"),
]


def source_of(number):
    for lo, hi, renders, offset, part in SOURCES:
        if lo <= number <= hi:
            return renders, number - offset, part
    raise SystemExit(f"pack number {number} has no known render set")


def split_scenes(pics, names, nth=VAL_NTH):
    """paper1_interaction.split_scenes, verbatim in rule (that module imports the GPU stack, so the rule is restated here and its
    output checked against the joint rival's recorded validation names)."""
    groups = {}
    for i in range(len(names)):
        groups.setdefault(hashlib.sha256(pics[i].tobytes()).hexdigest(), []).append(i)
    ordered = sorted(groups.values(), key=lambda g: min(int(Path(names[i]).stem) for i in g))
    val = sorted(i for rank, g in enumerate(ordered) if rank % nth == 0 for i in g)
    train = sorted(set(range(len(names))) - set(val))
    return train, val, ordered


def pair_contacts(number, k):
    """(scene contact, contact pairs, pairs, red objects visible, blue objects visible) from the render's per-object masks."""
    renders, index, _ = source_of(number)
    stem, scene, masks = pp.read_scene(renders, renders.name, index)
    colours = [o["color"] for o in scene["objects"]]
    reds = [m for m, c in zip(masks, colours) if c == "red"]
    blues = [m for m, c in zip(masks, colours) if c == "blue"]
    if len(reds) != k or len(blues) != k:
        raise SystemExit(f"{stem}: {len(reds)} red and {len(blues)} blue objects, pack says {k}")
    hits = sum(pp.near(r, b) for r in reds for b in blues if r.any() and b.any())
    union = pp.near(np.any(reds, 0), np.any(blues, 0))
    return {"scene_contact": bool(hits > 0), "union_touching": bool(union), "contact_pairs": int(hits), "pairs": k * k,
            "render_set": renders.parent.parent.name, "render_index": index,
            "visible_red": int(sum(r.any() for r in reds)), "visible_blue": int(sum(b.any() for b in blues))}


def census(names, info):
    out = {"scenes": len(names), "per_count": {}}
    rows = [info[n] for n in names]
    for k in (1, 2, 3):
        rk = [info[n] for n in names if n.startswith(f"count-{k}/")]
        if not rk:
            continue
        cp = [r["contact_pairs"] for r in rk]
        out["per_count"][f"count-{k}"] = {
            "scenes": len(rk), "scenes_with_contact": sum(r["scene_contact"] for r in rk),
            "scene_contact_rate": round(sum(r["scene_contact"] for r in rk) / len(rk), 4),
            "pairs": sum(r["pairs"] for r in rk), "N_contact": sum(cp),
            "pair_contact_rate": round(sum(cp) / sum(r["pairs"] for r in rk), 4),
            "contact_pairs_per_scene_mean": round(float(np.mean(cp)), 3),
            "contact_pairs_per_scene_histogram": {str(v): cp.count(v) for v in sorted(set(cp))}}
    cp = [r["contact_pairs"] for r in rows]
    out.update({"scenes_with_contact": sum(r["scene_contact"] for r in rows),
                "scene_contact_rate": round(sum(r["scene_contact"] for r in rows) / len(rows), 4),
                "pairs": sum(r["pairs"] for r in rows), "N_contact": sum(cp),
                "pair_contact_rate": round(sum(cp) / sum(r["pairs"] for r in rows), 4),
                "contact_pairs_per_scene_mean": round(float(np.mean(cp)), 3),
                "contact_pairs_per_scene_histogram": {str(v): cp.count(v) for v in sorted(set(cp))}})
    return out


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


REGISTER = PAPER1.parents[2] / "artifacts" / "notes" / "paper-1-investigation" / "05-master-experiment-register.DRAFT.jsonl"
ROW_FIELDS = ("research_question", "data_and_split", "training_and_sampling_settings", "seeds", "evaluation", "success_criterion",
              "statistics", "confounds_removed", "confounds_remaining")


def write_protocol():
    """protocol.json: the register row's fields copied verbatim, the subset and validation files with their hashes, and the census
    file's hash. Its own SHA-256 goes into the committed protocol markdown."""
    row = next(json.loads(l) for l in REGISTER.read_text().splitlines() if l.strip() and json.loads(l)["id"] == "EXP-G-04")
    subsets = json.loads((SUBSET_DIR / "subsets.json").read_text())
    proto = {"experiment": "EXP-G-04", "register": str(REGISTER), "register_commit": "85829943",
             "row_verbatim": {k: row[k] for k in ROW_FIELDS},
             "target": {"T_main": "0.9 x M(joint model from scratch at the full 6,546 training scenes) on the 626 evaluation cases, "
                                  "single try",
                        "T_low": "0.75 x the same M",
                        "value": "read once from the from-scratch joint model trained at 6,546 scenes under the budget rule below; "
                                 "not read from any earlier joint run, whose training rule differs"},
             "metric_M": {"definition": "share of cases with both counts right (learned counter) AND red meeting blue (pixel rule), "
                                        "single try, no repair, no best of N",
                          "learned_counter": str(ROOT / "paper1-p1ai-counter" / "counter.pt") +
                                             " through paper1_best_sampler.LearnedCounter.counts; both right = (k, k)",
                          "pixel_rule": "paper1_sample.contact: some red pixel within 1 pixel (3 by 3) of some blue pixel, red and "
                                        "blue by paper1_sample.colour_masks against paper1-first-lone-red/mean-empty.pt",
                          "secondary": "counts-only and contact-only curves reported separately",
                          "cases": "the 626 touching evaluation seeds of paper1-first-lone-red/split.json; development reads on the "
                                   "384 tuning and the 626; confirmation on the sealed set at T_main"},
             "N_star": "N*(T): from a monotone (isotonic) fit of M against log N per draw, interpolated",
             "eta": "eta(T) = N*_joint(T) / N*_correction(T) for the strongest of the three joint baselines (EXP-G-05: from scratch, "
                    "expert copy with the label widened, pooled-pretrained)",
             "budget": {"corrections": "up to 16,000 updates", "joint_models": "up to 2 million images",
                        "checkpoint_every_updates": 250, "kept": "lowest validation loss on validation-300", "same_for_every_method_and_size": True},
             "sizes": {f"draw {d}": list(s) for d, s in SIZES.items()},
             "subset_files": {k: {"file": v["file"], "sha256": v["sha256"], "per_count": v["per_count"]} for k, v in subsets["subsets"].items()},
             "validation_file": {"file": subsets["validation"]["file"], "sha256": subsets["validation"]["sha256"]},
             "subsets_json_sha256": sha256_file(SUBSET_DIR / "subsets.json"),
             "contact_census": {"file": str(OUT_DIR / "contact-census.json"), "sha256": sha256_file(OUT_DIR / "contact-census.json")}}
    (OUT_DIR / "protocol.json").write_text(json.dumps(proto, indent=1) + "\n")
    print(json.dumps({"protocol.json sha256": sha256_file(OUT_DIR / "protocol.json")}))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--protocol-only", action="store_true", help="only rewrite protocol.json from the files already written")
    a = ap.parse_args(argv)
    if a.protocol_only:
        write_protocol()
        return
    SUBSET_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    names, pics = [], []
    for k in (1, 2, 3):
        for p in sorted((PACK / f"count-{k}").glob("*.png")):
            names.append(f"count-{k}/{p.name}")
            pics.append(np.asarray(Image.open(p).convert("RGB")))
    pack_per_count = {k: sum(n.startswith(f"count-{k}/") for n in names) for k in (1, 2, 3)}

    # the mapping, byte for byte against each source pack's picture
    mismatched = []
    for n in names:
        number = int(Path(n).stem)
        _, index, part = source_of(number)
        src = part / n.split("/")[0] / f"{index:06d}.png"
        if not src.exists() or src.read_bytes() != (PACK / n).read_bytes():
            mismatched.append(n)
    if mismatched:
        raise SystemExit(f"{len(mismatched)} pack pictures do not match their source pack, first {mismatched[:3]}")

    train, val, groups = split_scenes(pics, names)
    rival = json.loads(RIVAL_PACK.read_text())
    if sorted(names[i] for i in val) != sorted(rival["validation_names"]) or len(train) != rival["train_scenes"]:
        raise SystemExit("the restated split does not reproduce paper1-joint-rival/pack.json")
    multi = [g for g in groups if len(g) > 1]
    keep = {min(g, key=lambda i: int(Path(names[i]).stem)) for g in groups}
    train_names = sorted(names[i] for i in train if i in keep)
    val_names = sorted(names[i] for i in val if i in keep)

    # the fixed validation 300
    vrng = np.random.default_rng(VALIDATION_SEED)
    vshare = psp.shares(pack_per_count, VALIDATION_SIZE)
    validation = []
    for k in (1, 2, 3):
        pool = [n for n in val_names if n.startswith(f"count-{k}/")]
        validation += sorted(pool[i] for i in vrng.permutation(len(pool))[: vshare[k]])
    validation = sorted(validation)

    # the subsets
    subsets = {}
    for d, sizes in SIZES.items():
        rng = np.random.default_rng(d)
        order = {}
        for k in (1, 2, 3):
            pool = [n for n in train_names if n.startswith(f"count-{k}/")]
            order[k] = [pool[i] for i in rng.permutation(len(pool))]
        for n in sizes:
            share = psp.shares(pack_per_count, n)
            subsets[f"d{d}-n{n}"] = {"draw_seed": d, "size": n, "per_count": {f"count-{k}": share[k] for k in (1, 2, 3)},
                                     "names": sorted(x for k in (1, 2, 3) for x in order[k][: share[k]])}
    for d, sizes in SIZES.items():
        for small, big in zip(sizes, sizes[1:]):
            assert set(subsets[f"d{d}-n{small}"]["names"]) <= set(subsets[f"d{d}-n{big}"]["names"])
    in_any = set().union(*(set(s["names"]) for s in subsets.values()))
    assert not (in_any & set(validation)) and not (in_any - set(train_names))

    # the census over every scene that appears anywhere
    info = {}
    for n in sorted(set(train_names) | set(validation)):
        info[n] = pair_contacts(int(Path(n).stem), int(n.split("/")[0].split("-")[1]))
    not_touching = [n for n, r in info.items() if not r["union_touching"]]

    overlap = {}
    for size in (50, 100, 200, 500, 1000):
        keys = [f"d{d}-n{size}" for d in SIZES if f"d{d}-n{size}" in subsets]
        overlap[str(size)] = {f"{a} & {b}": len(set(subsets[a]["names"]) & set(subsets[b]["names"]))
                              for i, a in enumerate(keys) for b in keys[i + 1:]}

    for key, s in subsets.items():
        (SUBSET_DIR / f"{key}.txt").write_text("\n".join(s["names"]) + "\n")
    (SUBSET_DIR / "validation-300.txt").write_text("\n".join(validation) + "\n")
    ids = lambda ns: [{"name": n, "render_set": info[n]["render_set"], "render_index": info[n]["render_index"]} for n in ns]  # noqa: E731
    record = {"experiment": "EXP-G-04", "pack": str(PACK), "pack_scenes": len(names),
              "pack_per_count": {f"count-{k}": v for k, v in pack_per_count.items()},
              "split": "paper1_interaction.split_scenes (identical pictures grouped, groups in file-number order, every 10th group held "
                       "out); reproduces paper1-joint-rival/pack.json (6,546 train, 728 held out)",
              "training_part_scenes": len(train), "training_part_independent_scenes": len(train_names),
              "identical_picture_groups_with_more_than_one_file": len(multi),
              "rule": "draw d: numpy default_rng(d).permutation of each count's training scenes sorted by name; size N takes per count the "
                      "first n_k (paper1_subset_pack.shares of the pack's per-count totals); nested within a draw",
              "validation": {"size": len(validation), "seed": VALIDATION_SEED, "drawn_from": "the 728 held-out scenes of the split",
                             "per_count": {f"count-{k}": vshare[k] for k in (1, 2, 3)}, "scenes": ids(validation),
                             "file": str(SUBSET_DIR / "validation-300.txt"),
                             "sha256": sha256_file(SUBSET_DIR / "validation-300.txt")},
              "subsets": {key: {**{k: v for k, v in s.items() if k != "names"}, "scenes": ids(s["names"]),
                                "file": str(SUBSET_DIR / f"{key}.txt"), "sha256": sha256_file(SUBSET_DIR / f"{key}.txt")}
                          for key, s in subsets.items()},
              "shared_scenes_between_draws": overlap}
    (SUBSET_DIR / "subsets.json").write_text(json.dumps(record, indent=1) + "\n")

    cen = {"experiment": "EXP-G-04", "unit_note": "N_contact counts red-blue object pairs within 1 pixel (paper1_pack.near on each "
                                                  "object's own 64-pixel mask, object pixel covered >= 0.5); pairs in one scene are not "
                                                  "independent (AUD-003), so scenes are the unit and both are reported",
           "pack_scenes_failing_the_union_touching_rule": len(not_touching),
           "training_part": census(train_names, info), "validation_300": census(validation, info),
           "subsets": {key: census(s["names"], info) for key, s in subsets.items()}}
    (OUT_DIR / "contact-census.json").write_text(json.dumps(cen, indent=1) + "\n")
    print(json.dumps({"training_part": {k: v for k, v in cen["training_part"].items() if k != "per_count"},
                      "not_touching": len(not_touching), "groups_multi": len(multi),
                      "subsets": {k: (v["scenes"], v["N_contact"], v["pair_contact_rate"], v["scene_contact_rate"])
                                  for k, v in cen["subsets"].items()},
                      "validation": (cen["validation_300"]["scenes"], cen["validation_300"]["N_contact"]),
                      "overlap": overlap}, indent=1))
    write_protocol()


if __name__ == "__main__":
    main()
