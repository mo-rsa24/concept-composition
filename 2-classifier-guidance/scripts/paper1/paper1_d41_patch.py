#!/usr/bin/env python3
"""Paper 1, D41: put a colour owner back in one place only (activation patching). The design is
artifacts/notes/paper-1-investigation/review-experiment-designs.md, section 'D41: put a colour owner back in one place only
(activation patching)', in the '2026-12-07 09:10 UTC' section. Nothing here changes the design; this file is how D41 is drawn,
checked and read, committed before any D41 picture exists.

Base. D36's stage B (paper1_d36_discovery.py, commits b225f199 and e6d5618b): its kept dictionary (paper1-d36-discovery/sae.pt,
128 features, top-k 32) and its hook on the correction network's conv_out input (192 channels at 64 x 64, one hidden pixel per
picture pixel). Feature 125 is D36's f2. D36's 'f2-zero' sets feature 125 to zero at every pixel: h' = h - a_125(h) d_125, at every
application of the network at every step. D41 uses D36's cases, sampler and batch unchanged: count 2's first 32 touching evaluation
seeds (20,000 to 20,034), drawn as D13's try 0's first batch of 128 (paper1_d13_layout_best.py --arm d13, --limit 128), one try,
D13's recipe; the first 32 pictures are read, the other 96 are drawn and not read, exactly as D36 drew them.

The patch. Per picture and per hidden pixel, a region R (a 0/1 map on the 64 x 64 grid):
    h' = h                       inside R   (feature 125 keeps its normal value)
    h' = h - a_125(h) d_125      outside R  (feature 125 zeroed, exactly D36's f2-zero)
computed as torch.where(R, h, h + delta) in float32 on every call, with delta D36's own Perturber('f2-zero').delta, then cast back to
h's dtype as D36 does. Three regions, each a run into paper1-d41-patch/<region>/c2:
    whole       R = every pixel        identity 1: must reproduce D36's unperturbed pictures (paper1-d36-perturb/none/c2) byte for byte
    empty       R = no pixel           identity 2: must reproduce D36's feature-125-off pictures (paper1-d36-perturb/f2-zero/c2) byte
                                       for byte. This run is the design's arm (a), feature 125 zeroed everywhere.
    first-red   R = the first red object's layout disk, dilated 3 pixels: the design's arm (b).
Only the region differs between empty and first-red.

Which object is "first", and where its layout disk comes from (the case's layout as D13's recipe used it). D13 gives each case the
centre map of one training scene of its count: paper1_d11_layout.layouts_for(2, seeds) picks the scene by the case's seed through a
fixed shuffle, and the network sees that scene's red and blue centre maps through layout_in on every call. Each map bump sits at an
object's visible centre by paper1_centre_maps.py's rule: the scene's renderer record (renders/joint/scenes/joint_<i>.json, its
'objects' list) and its per-object visible masks (renders/joint/masks/joint_<i>.npz, a pixel belongs to an object when at least half
covered), centre = mean row and mean column of the object's visible pixels. The FIRST red object is the first entry with colour 'red'
in that scene's 'objects' list; the SECOND red object is the next one (count 2: exactly two). Before any run the rebuilt red map from
these centres must equal the saved map the network is given (centre-maps.pt, float16) to within 1e-3 at every pixel, for all 128
cases of the batch (checked by `disks`, written to disks.json; checked on the host on 2026-12-07: 128 of 128 equal, largest difference
0.0). The layout disk is D15's (paper1_d15_rule.py, used by D33 and D38): a disk of radius R_RED = 4.296740 pixels (the median
sqrt(visible area / pi) over the 30,000 red training objects) around the layout centre. A pixel (row, column), at integer grid
coordinates as the maps use, lies in the disk when its distance to the centre is at most R_RED; the patch region dilates it by 3
pixels (distance at most R_RED + 3 = 7.296740). Hard edges: the hook keeps or zeroes, nothing between.

Which network calls get which region. D13's layout_maker holds each denoiser's layout rows on the network (paper1_d11_layout.conditioned)
for every call, and its row check proves each row is that picture's case's layout (0 mismatches required, in summary.json). The hook
reads the network's held layout at each call and gives each row the region of the scene whose layout that row holds: the batch's
layout rows are captured when layouts_for returns them, and a held row is matched bit for bit to a captured row (two cases given the
same scene share one region). A call whose layout matches no captured row, or holds no layout, stops the run.

The read (red pixel area, D36's colour rule). D36's rule is paper1_sample.colour_masks against the mean empty scene
(paper1-first-lone-red/mean-empty.pt): a pixel is foreground when it differs from the mean empty scene by more than 0.1 on any
channel (0 to 1 scale), and red when foreground and its red channel exceeds its blue by more than 0.1. For each case and each of its
two red objects, A(picture, object) = the number of red pixels inside that object's layout disk (radius R_RED, undilated: the
design's 'each red object's disk'). The kept share of an object in an arm = A(arm picture) / A(unperturbed picture), the unperturbed
picture being D36's none (equal to the whole run by identity 1). An object whose unperturbed A is 0 has no kept share; it meets no
line's condition (neither 'at least 0.5' nor 'at most 0.2'). The lines, over the 32 cases, on arm (b) (first-red):
    local owner     the first (patched) object keeps >= 0.5 in >= 22 cases, and the second (unpatched) object keeps <= 0.2 in >= 22
    scene-wide      both red objects keep >= 0.5 in the same case, in >= 22 cases
    no restore      the first (patched) object keeps <= 0.2 in >= 22 cases
    inconclusive    none of the above
(The three are exclusive: 22 + 22 > 32.) Beside it, deciding nothing: the same shares in arm (a) (empty); the same shares read inside
the dilated disks (radius R_RED + 3); per case the pixels the second object's read disk shares with the patch region, and the shares
with those pixels left out; red area over the whole picture per arm.

Outputs in /datasets/mmolefe/poe_repair_min/paper1/paper1-d41-patch/: disks.json; <region>/c2/ (pictures, summary.json, patch.json);
identity.json; d41-read.json and d41-read.md; d41-sheet.png (6 cases, the first 6 seeds: unperturbed, zeroed everywhere, patched, the
patch disk outlined in yellow on each, the second red object's read disk in cyan).

  python paper1_d41_patch.py disks --run paper1-d41-patch                                             (CPU; before the runs)
  python paper1_d41_patch.py patch --region <whole|empty|first-red> --arm d13 sample --run paper1-d41-patch/<region>/c2 \
         --mode b442-look-undo-both --split <split> --set evaluation --side touching --counts 2 --limit 128            (GPU)
  python paper1_d41_patch.py identity --run paper1-d41-patch                                          (exits 1 on a failure)
  python paper1_d41_patch.py read --run paper1-d41-patch                                              (refuses without identity)
  python paper1_d41_patch.py selftest                                                                 (CPU, synthetic)
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paper1_d36_discovery as d36  # noqa: E402

ROOT = d36.ROOT
RUN = "paper1-d41-patch"
D36_PERT = ROOT / d36.PERT
DESIGN = ("review-experiment-designs.md, section 'D41: put a colour owner back in one place only (activation patching)', "
          "2026-12-07 09:10 UTC")
COUNT = 2
CASES = 32
BATCH_LIMIT = d36.BATCH_LIMIT                 # 128, D13's try 0's first batch, as D36
FEATURE_ARM = "f2"                            # D36's rank-2 feature
FEATURE = 125
REGIONS = ("whole", "empty", "first-red")
R_RED = 4.296740                              # paper1_d15_rule.R_RED, checked against the module below
DILATE = 3.0
MAP_REBUILD_TOL = 1e-3
KEEP_HIGH = 0.5                               # 'keeps at least 50 percent'
KEEP_LOW = 0.2                                # 'keeps at most 20 percent'
LINE_CASES = 22                               # 'in at least 22 of 32'
SHEET_CASES = 6                               # the first 6 seeds
FORBIDDEN_SEEDS = d36.FORBIDDEN_SEEDS


def seeds_all():
    return d36.first_seeds(COUNT, BATCH_LIMIT)


def seeds_read():
    return seeds_all()[:CASES]


def pic(folder, s):
    return Path(folder) / f"count-{COUNT}" / f"{s:06d}.png"


# ---------------------------------------------------------------------------------------------------------------------------------------
# the layout disks


def red_centres(scene_name):
    """(first, second) red centres (row, column) of a training scene of count 2, by paper1_centre_maps.py's rule; the first red
    object is the first 'red' entry of the scene's renderer 'objects' list. Also the rebuilt red centre map (64, 64)."""
    import paper1_centre_maps as pcm
    num = int(Path(scene_name).stem)
    cols, masks, _, _ = pcm.objects(num)
    reds = [m for c, m in zip(cols, masks) if c == "red"]
    if len(reds) != COUNT or not all(m.any() for m in reds):
        raise SystemExit(f"{scene_name}: {len(reds)} red objects, visible pixels {[int(m.sum()) for m in reds]}")
    centres = [tuple(float(v) for v in np.argwhere(m).mean(0)) for m in reds]
    yy, xx = np.mgrid[0:64, 0:64]
    rmap = np.zeros((64, 64), np.float32)
    for cy, cx in centres:
        rmap = np.maximum(rmap, np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * pcm.BLOB ** 2)))
    return centres, rmap


def disk(centre, radius):
    yy, xx = np.mgrid[0:64, 0:64]
    return np.sqrt((yy - centre[0]) ** 2 + (xx - centre[1]) ** 2) <= radius


def case_disks(seeds, given=None):
    """Per seed: the scene, the two red centres, the read disks (radius R_RED) and the patch region (first red, radius R_RED + 3);
    and the largest difference between the rebuilt and the saved red map. given: (maps, names) as layouts_for returned them."""
    import paper1_d11_layout as pdl
    import paper1_d15_rule as rule
    if abs(rule.R_RED - R_RED) > 1e-9:
        raise SystemExit(f"R_RED {R_RED} differs from paper1_d15_rule.R_RED {rule.R_RED}")
    maps, names = given if given is not None else pdl.layouts_for(COUNT, seeds)
    out = []
    for i, (s, nm) in enumerate(zip(seeds, names)):
        centres, rmap = red_centres(nm)
        import torch
        saved = maps[i, 0].numpy()
        err = float(np.abs(torch.from_numpy(rmap).half().float().numpy() - saved).max())
        out.append({"seed": s, "scene": nm, "centres": centres, "map_rebuild_max_diff": err,
                    "read": [disk(c, R_RED) for c in centres], "read_dilated": [disk(c, R_RED + DILATE) for c in centres],
                    "patch": disk(centres[0], R_RED + DILATE)})
    return out, maps, names


def cmd_disks(argv):
    if argv != ["--run", RUN]:
        raise SystemExit(f"usage: disks --run {RUN}")
    top = ROOT / RUN
    top.mkdir(parents=True, exist_ok=True)
    seeds = seeds_all()
    cd, _, _ = case_disks(seeds)
    worst = max(c["map_rebuild_max_diff"] for c in cd)
    rec = {"design": DESIGN, "rule": "first red object = first 'red' entry of the given training scene's renderer objects list; centre "
           "= mean row and column of its visible mask pixels (paper1_centre_maps.py); read disk radius R_RED, patch region radius "
           "R_RED + 3, pixel distance from integer grid coordinates", "R_RED": R_RED, "dilate": DILATE,
           "map_rebuild_tolerance": MAP_REBUILD_TOL, "map_rebuild_max_diff": worst, "pass": worst <= MAP_REBUILD_TOL,
           "cases": [{"seed": c["seed"], "scene": c["scene"], "first_red_centre": [round(v, 4) for v in c["centres"][0]],
                      "second_red_centre": [round(v, 4) for v in c["centres"][1]],
                      "read_disk_pixels": [int(m.sum()) for m in c["read"]], "patch_pixels": int(c["patch"].sum()),
                      "second_read_disk_in_patch": int((c["read"][1] & c["patch"]).sum()),
                      "map_rebuild_max_diff": c["map_rebuild_max_diff"]} for c in cd]}
    d36.write_new(top / "disks.json", rec)
    print(json.dumps({"cases": len(cd), "map_rebuild_max_diff": worst, "pass": rec["pass"]}), flush=True)
    if not rec["pass"]:
        raise SystemExit("the rebuilt red maps differ from the layouts the network is given")


# ---------------------------------------------------------------------------------------------------------------------------------------
# the hook


class Patcher:
    """A forward pre-hook for conv_out: D36's f2-zero change applied outside each row's region R and not inside it."""

    def __init__(self, region, sae, feats, device):
        import torch
        self.region, self.device = region, device
        self.base = d36.Perturber(f"{FEATURE_ARM}-zero", sae, feats, device)
        if self.base.j != FEATURE:
            raise SystemExit(f"D36's {FEATURE_ARM} is feature {self.base.j}, not {FEATURE}")
        self.model = None
        self.captured = None            # (maps (m, 2, 64, 64) on device, regions (m, 64, 64) bool on device)
        self.cache = {}
        self.calls, self.pixels, self.changed, self.kept_by_region, self.delta_sq, self.h_sq = 0, 0, 0, 0, 0.0, 0.0
        self.not_contiguous = 0
        self.torch = torch

    def capture(self, maps, regions):
        t = self.torch
        self.captured = (maps.to(self.device), t.as_tensor(np.stack(regions), device=self.device))
        self.cache = {}

    def rows_region(self, layout):
        """(n, 64, 64) bool: each held layout row's region, matched bit for bit to a captured row."""
        t = self.torch
        key = id(layout)
        if key in self.cache and self.cache[key][0] is layout:
            return self.cache[key][1]
        if self.captured is None:
            raise SystemExit("D41: a call before any batch layout was captured")
        maps, regions = self.captured
        idx = []
        for r in range(len(layout)):
            eq = (layout[r].to(maps.dtype)[None] == maps).flatten(1).all(1).nonzero().flatten().tolist()
            if not eq:
                raise SystemExit("D41: a held layout row matches no captured batch row")
            first = regions[eq[0]]
            if any(not bool(t.equal(regions[e], first)) for e in eq[1:]):
                raise SystemExit("D41: equal layout rows with different regions")
            idx.append(eq[0])
        out = regions[t.as_tensor(idx, device=self.device)]
        self.cache[key] = (layout, out)
        return out

    def __call__(self, module, inputs):
        t = self.torch
        self.calls += 1
        h = inputs[0]
        n, c, H, W = h.shape
        layout = getattr(self.model, "layout", None)
        if layout is None:
            raise SystemExit("D41: the correction network was called with no layout held")
        if len(layout) != n:
            raise SystemExit(f"D41: layout of {len(layout)} rows for a call on {n}")
        if not h.is_contiguous():
            self.not_contiguous += 1
        reg = self.rows_region(layout)                                     # (n, 64, 64) bool
        with t.no_grad():
            x = h.detach().float().permute(0, 2, 3, 1).reshape(-1, c)
            d = self.base.delta(x)
            keep = reg.reshape(-1, 1)
            out = t.where(keep, x, x + d)
            self.pixels += x.shape[0]
            self.kept_by_region += int(keep.sum())
            self.changed += int(((d.abs().sum(1) > 0) & ~keep[:, 0]).sum())
            self.delta_sq += float(((out - x).double() ** 2).sum())
            self.h_sq += float((x.double() ** 2).sum())
            h2 = out.view(n, H, W, c).permute(0, 3, 1, 2).to(h.dtype).contiguous()
        return (h2,) + tuple(inputs[1:])

    def record(self):
        return {"region": self.region, "feature": FEATURE, "base_arm": f"{FEATURE_ARM}-zero", "calls": self.calls,
                "pixels_seen": self.pixels, "pixels_in_region": self.kept_by_region,
                "share_in_region": round(self.kept_by_region / self.pixels, 6) if self.pixels else None,
                "share_changed": round(self.changed / self.pixels, 6) if self.pixels else None,
                "change_energy_over_hidden_energy": (self.delta_sq / self.h_sq) if self.h_sq else None,
                "calls_on_non_contiguous_input": self.not_contiguous}


def region_maps(region, cd):
    if region == "whole":
        return [np.ones((64, 64), bool) for _ in cd]
    if region == "empty":
        return [np.zeros((64, 64), bool) for _ in cd]
    return [c["patch"] for c in cd]


def cmd_patch(argv):
    import torch
    if len(argv) < 2 or argv[0] != "--region" or argv[1] not in REGIONS:
        raise SystemExit(f"usage: patch --region {{{','.join(REGIONS)}}} --arm d13 sample <D13 sample flags>")
    region, d13_argv = argv[1], argv[2:]
    if d13_argv[:3] != ["--arm", "d13", "sample"]:
        raise SystemExit("D41 patches D13's arm only (--arm d13 sample ...)")
    rest = d13_argv[3:]
    run = rest[rest.index("--run") + 1]
    k = int(rest[rest.index("--counts") + 1])
    limit = int(rest[rest.index("--limit") + 1]) if "--limit" in rest else None
    if k != COUNT or run != f"{RUN}/{region}/c{COUNT}" or limit != BATCH_LIMIT or "--seeds" in rest or "--root" in rest:
        raise SystemExit(f"D41 draws D13's try 0's first batch of count {COUNT} into {RUN}/<region>/c{COUNT}: --counts {COUNT} "
                         f"--limit {BATCH_LIMIT}, no --seeds, no --root")
    if rest[rest.index("--mode") + 1] != "b442-look-undo-both" or rest[rest.index("--side") + 1] != "touching" \
            or rest[rest.index("--set") + 1] != "evaluation":
        raise SystemExit("D13's recipe: --mode b442-look-undo-both --set evaluation --side touching")
    seeds = seeds_all()
    if any(FORBIDDEN_SEEDS[0] <= s <= FORBIDDEN_SEEDS[1] for s in seeds):
        raise SystemExit("a seed in 90,000 to 91,999")
    folder = ROOT / run
    if (folder / f"count-{COUNT}").exists() and any((folder / f"count-{COUNT}").glob("*.png")):
        raise SystemExit(f"{folder} holds pictures; never overwrite")
    dj = ROOT / RUN / "disks.json"
    if not dj.is_file() or not json.loads(dj.read_text())["pass"]:
        raise SystemExit(f"{dj}: missing or failed; run disks first")
    disc = ROOT / d36.DISC
    feats = json.loads((disc / "features.json").read_text())
    import paper1_late_band as plb
    import paper1_autoguide_look_undo as pal
    import paper1_d13_layout_best as d13
    import paper1_d11_layout as pdl
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sae, _ = d36.load_sae(disc / "sae.pt", dev)
    patcher = Patcher(region, sae, feats, dev)
    captures = []
    real_layouts_for = pdl.layouts_for

    def layouts_for(k_, seeds_, *a, **kw):
        maps, names = real_layouts_for(k_, seeds_, *a, **kw)
        cd, _, _ = case_disks([int(s) for s in seeds_], (maps, names))
        if [c["scene"] for c in cd] != list(names):
            raise SystemExit("D41: the scenes of the region differ from the scenes of the layout")
        patcher.capture(maps, region_maps(region, cd))
        captures.append(len(seeds_))
        return maps, names
    pdl.layouts_for = layouts_for
    hooked = set()

    def hooker(original):
        def make(nets_, model, k_, n, mode, empty, log):
            inner = original(nets_, model, k_, n, mode, empty, log)
            if id(model) not in hooked:
                hooked.add(id(model))
                patcher.model = model
                model.conv_out.register_forward_pre_hook(patcher)
            return inner
        return make

    real_cmd_sample = pal.cmd_sample

    def cmd_sample_patched(placement, w, rest_, steps=None):
        plb.late_masked_denoiser = hooker(plb.late_masked_denoiser)     # D36's position: around D13's layout_maker
        return real_cmd_sample(placement, w, rest_, steps)
    pal.cmd_sample = cmd_sample_patched
    t0 = time.time()
    d13.main(d13_argv)
    if len(hooked) != 1 or patcher.calls == 0 or captures != [BATCH_LIMIT]:
        raise SystemExit(f"D41: the hook sat on {len(hooked)} networks, saw {patcher.calls} calls, layouts captured {captures}")
    rec = {"design": DESIGN, **patcher.record(), "networks_hooked": len(hooked), "count": COUNT, "batch": BATCH_LIMIT,
           "seconds": round(time.time() - t0, 1), "rule": "forward pre-hook on conv_out at every application of the correction "
           "network at every step: D36's f2-zero change outside each row's region, none inside; see the docstring", "argv": argv}
    d36.write_new(folder / "patch.json", rec)
    print(json.dumps({kk: rec[kk] for kk in ("region", "calls", "share_in_region", "share_changed", "seconds")}), flush=True)


# ---------------------------------------------------------------------------------------------------------------------------------------
# identity


def cmd_identity(argv):
    if argv != ["--run", RUN]:
        raise SystemExit(f"usage: identity --run {RUN}")
    top = ROOT / RUN
    target = top / "identity.json"
    if target.exists():
        raise SystemExit(f"{target} exists; never overwrite")
    against = {"whole": D36_PERT / "none" / f"c{COUNT}", "empty": D36_PERT / f"{FEATURE_ARM}-zero" / f"c{COUNT}"}
    out, ok = {"design": DESIGN, "rule": "by file bytes: whole against D36's unperturbed pictures, empty against D36's "
               "feature-125-off pictures; required: the 32 read cases identical, the layout rows 0 mismatches, the hook called",
               "per_region": {}}, True
    seeds = seeds_all()
    for region, ref in against.items():
        mine = top / region / f"c{COUNT}"
        same = []
        for s in seeds:
            a, b = pic(mine, s), pic(ref, s)
            same.append(a.is_file() and b.is_file() and a.read_bytes() == b.read_bytes())
        summ = json.loads((mine / "summary.json").read_text())
        d = summ.get("d13") or {}
        pj = json.loads((mine / "patch.json").read_text())
        checks = {"read_32_identical": all(same[:CASES]), "summary_arm_d13": d.get("arm") == "d13",
                  "summary_layout_given": d.get("layout") == "given",
                  "layout_row_mismatches_zero": (d.get("layout_rows") or {}).get("mismatches") == 0,
                  "hook_called": pj.get("calls", 0) > 0 and pj.get("region") == region}
        out["per_region"][region] = {"against": str(ref), "identical_first_32": sum(same[:CASES]), "identical_all_128": sum(same),
                                     "differing": [s for s, v in zip(seeds, same) if not v], "hook_calls": pj.get("calls"),
                                     "share_in_region": pj.get("share_in_region"), "checks": checks}
        ok = ok and all(checks.values())
    out["pass"] = ok
    d36.write_new(target, out)
    print(json.dumps({r: {kk: v[kk] for kk in ("identical_first_32", "identical_all_128")} for r, v in out["per_region"].items()}
                     | {"pass": ok}), flush=True)
    if not ok:
        raise SystemExit("IDENTITY FAILED")


# ---------------------------------------------------------------------------------------------------------------------------------------
# the read: lines first, then numbers


def kept_share(arm_area, base_area):
    return None if base_area == 0 else arm_area / base_area


def lines(first, second):
    """first, second: per case the kept share (or None) of the patched and the unpatched red object in arm (b). The design's lines."""
    def ge(v):
        return v is not None and v >= KEEP_HIGH

    def le(v):
        return v is not None and v <= KEEP_LOW
    n_first_high = sum(ge(v) for v in first)
    n_second_low = sum(le(v) for v in second)
    n_both_high = sum(ge(a) and ge(b) for a, b in zip(first, second))
    n_first_low = sum(le(v) for v in first)
    counts = {"first_keeps_at_least_0.5": n_first_high, "second_keeps_at_most_0.2": n_second_low,
              "both_keep_at_least_0.5": n_both_high, "first_keeps_at_most_0.2": n_first_low,
              "first_no_share": sum(v is None for v in first), "second_no_share": sum(v is None for v in second)}
    if n_first_high >= LINE_CASES and n_second_low >= LINE_CASES:
        line = "local owner"
    elif n_both_high >= LINE_CASES:
        line = "scene-wide"
    elif n_first_low >= LINE_CASES:
        line = "no restore"
    else:
        line = "inconclusive"
    return line, counts


LINES_TEXT = (f"over {CASES} cases, on arm (b): local owner = the patched (first) red object keeps >= {KEEP_HIGH} of its red area "
              f"in >= {LINE_CASES} cases and the unpatched (second) keeps <= {KEEP_LOW} in >= {LINE_CASES}; scene-wide = both keep >= "
              f"{KEEP_HIGH} in the same case in >= {LINE_CASES} cases; no restore = the patched keeps <= {KEEP_LOW} in >= "
              f"{LINE_CASES}; otherwise inconclusive. Kept = red pixels inside the object's layout disk (radius R_RED) in the arm's "
              f"picture over the same in D36's unperturbed picture; an unperturbed area of 0 gives no share and meets no condition")


def cmd_read(argv):
    import torch
    from PIL import Image, ImageDraw
    if argv != ["--run", RUN]:
        raise SystemExit(f"usage: read --run {RUN}")
    top = ROOT / RUN
    target = top / "d41-read.json"
    if target.exists():
        raise SystemExit(f"{target} exists; never overwrite")
    idf = top / "identity.json"
    if not idf.is_file() or not json.loads(idf.read_text())["pass"]:
        raise SystemExit(f"{idf}: missing or failed; no reading before the identities hold")
    import paper1_sample as ps
    empty = ps.load_mean_empty(d36.MEAN_EMPTY)
    seeds = seeds_read()
    cd, _, _ = case_disks(seeds)
    folders = {"unperturbed": D36_PERT / "none" / f"c{COUNT}", "a_zeroed_everywhere": top / "empty" / f"c{COUNT}",
               "b_patched": top / "first-red" / f"c{COUNT}"}
    pics, red = {}, {}
    for arm, f in folders.items():
        paths = [pic(f, s) for s in seeds]
        missing = [str(p) for p in paths if not p.is_file()]
        if missing:
            raise SystemExit(f"{arm}: {len(missing)} pictures missing, first {missing[:2]}")
        imgs = torch.from_numpy(np.stack([np.asarray(Image.open(p).convert("RGB")) for p in paths])).float() / 255.0
        r, _ = ps.colour_masks(imgs, empty)
        pics[arm] = (imgs.numpy() * 255).round().astype(np.uint8)
        red[arm] = r.numpy()

    def areas(arm, i, which):
        return [int((red[arm][i] & m).sum()) for m in cd[i][which]]

    rows = []
    for i, (s, c) in enumerate(zip(seeds, cd)):
        row = {"seed": s, "scene": c["scene"], "first_red_centre": [round(v, 3) for v in c["centres"][0]],
               "second_red_centre": [round(v, 3) for v in c["centres"][1]],
               "second_read_disk_pixels_in_patch": int((c["read"][1] & c["patch"]).sum()), "arms": {}}
        outside = [c["read"][0], c["read"][1] & ~c["patch"]]
        for arm in folders:
            row["arms"][arm] = {"red_in_read_disks": areas(arm, i, "read"), "red_in_dilated_disks": areas(arm, i, "read_dilated"),
                                "red_in_second_disk_outside_patch": int((red[arm][i] & outside[1]).sum()),
                                "red_whole_picture": int(red[arm][i].sum())}
        base = row["arms"]["unperturbed"]
        for arm in ("a_zeroed_everywhere", "b_patched"):
            a = row["arms"][arm]
            a["kept"] = [kept_share(x, y) for x, y in zip(a["red_in_read_disks"], base["red_in_read_disks"])]
            a["kept_dilated"] = [kept_share(x, y) for x, y in zip(a["red_in_dilated_disks"], base["red_in_dilated_disks"])]
            a["kept_second_outside_patch"] = kept_share(a["red_in_second_disk_outside_patch"],
                                                        base["red_in_second_disk_outside_patch"])
        rows.append(row)
    b = [r["arms"]["b_patched"] for r in rows]
    a = [r["arms"]["a_zeroed_everywhere"] for r in rows]
    line, counts = lines([x["kept"][0] for x in b], [x["kept"][1] for x in b])
    beside = {
        "arm_a_same_counts": lines([x["kept"][0] for x in a], [x["kept"][1] for x in a])[1],
        "arm_b_dilated_disks_counts": lines([x["kept_dilated"][0] for x in b], [x["kept_dilated"][1] for x in b])[1],
        "arm_b_second_outside_patch_counts": lines([x["kept"][0] for x in b], [x["kept_second_outside_patch"] for x in b])[1],
        "cases_whose_second_read_disk_meets_the_patch": sum(r["second_read_disk_pixels_in_patch"] > 0 for r in rows),
        "median_kept": {arm: [None if not v else round(float(np.median(v)), 4) for v in
                              ([x["kept"][j] for x in xs if x["kept"][j] is not None] for j in (0, 1))]
                        for arm, xs in (("a_zeroed_everywhere", a), ("b_patched", b))},
        "red_whole_picture_total": {arm: sum(r["arms"][arm]["red_whole_picture"] for r in rows) for arm in folders}}
    sheet = top / "d41-sheet.png"
    Z, T, gap = 4, 64 * 4, 8
    im = Image.new("RGB", (gap + 3 * (T + gap), 44 + SHEET_CASES * (T + 22 + gap)), (255, 255, 255))
    d = ImageDraw.Draw(im)
    d.text((gap, 4), "D41, count 2, first 6 seeds. Columns: unperturbed (D36 none) | feature 125 zeroed everywhere | zeroed "
                     "except the patch.", fill=(0, 0, 0))
    d.text((gap, 20), "Yellow: patch region (first red object's layout disk + 3 px). Cyan: second red object's layout disk.",
           fill=(0, 0, 0))

    def outline(m):
        return m & ~(np.pad(m, 1)[2:, 1:-1] & np.pad(m, 1)[:-2, 1:-1] & np.pad(m, 1)[1:-1, 2:] & np.pad(m, 1)[1:-1, :-2])
    for i in range(SHEET_CASES):
        y0 = 44 + i * (T + 22 + gap)
        for q, arm in enumerate(folders):
            t = pics[arm][i].copy()
            big = np.kron(t, np.ones((Z, Z, 1), np.uint8))
            for m, colour in ((cd[i]["read"][1], (0, 220, 255)), (cd[i]["patch"], (255, 230, 0))):
                ob = np.kron(outline(m).astype(np.uint8), np.ones((Z, Z), np.uint8)).astype(bool)
                big[ob] = colour
            im.paste(Image.fromarray(big), (gap + q * (T + gap), y0))
            x = rows[i]["arms"][arm]
            lab = f"red in disks {x['red_in_read_disks'][0]}, {x['red_in_read_disks'][1]}"
            if arm != "unperturbed":
                lab += "  kept " + ", ".join("-" if v is None else f"{v:.2f}" for v in x["kept"])
            d.text((gap + q * (T + gap), y0 + T + 3), (f"seed {seeds[i]}  " if q == 0 else "") + lab, fill=(0, 0, 0))
    im.save(sheet)
    out = {"design": DESIGN, "cases": [f"count-{COUNT}/{s:06d}" for s in seeds],
           "colour_rule": "paper1_sample.colour_masks against the mean empty scene: foreground when any channel differs by > 0.1, "
                          "red when foreground and R - B > 0.1 (0 to 1 scale), D36's rule",
           "disks": f"read disk radius R_RED = {R_RED} px around each red object's layout centre; patch region radius R_RED + "
                    f"{DILATE} around the first red object's; first = first 'red' entry of the given training scene's objects list",
           "lines": LINES_TEXT, "line": line, "counts": counts, "beside_deciding_nothing": beside,
           "pictures": {k: str(v) for k, v in folders.items()}, "sheet": str(sheet), "per_case": rows}
    d36.write_new(target, out)
    md = ["# D41: feature 125 restored inside the first red object's layout disk only", "",
          f"Design: {DESIGN}. Count 2, the first {CASES} touching evaluation seeds ({seeds[0]} to {seeds[-1]}), D13's recipe, one "
          f"try, D36's dictionary and hook. Arm (a): feature 125 zeroed at every hidden pixel. Arm (b): zeroed everywhere except "
          f"the first red object's layout disk dilated 3 px. Identities: {idf}.", "",
          f"Lines (in code before any number): {LINES_TEXT}.", "",
          f"**Line reached: {line}.**", "",
          "| Count over 32 cases, arm (b) | Cases |", "|---|---|"]
    md += [f"| {k} | {v} |" for k, v in counts.items()]
    md += ["", "Beside it, deciding nothing:", "",
           "| Count over 32 cases | arm (a), read disks | arm (b), dilated disks | arm (b), second object outside the patch |",
           "|---|---|---|---|"]
    for k in counts:
        md.append(f"| {k} | {beside['arm_a_same_counts'][k]} | {beside['arm_b_dilated_disks_counts'][k]} | "
                  f"{beside['arm_b_second_outside_patch_counts'][k]} |")
    md += ["", f"Cases whose second read disk meets the patch region: {beside['cases_whose_second_read_disk_meets_the_patch']}. "
           f"Median kept share (first, second): arm (a) {beside['median_kept']['a_zeroed_everywhere']}, arm (b) "
           f"{beside['median_kept']['b_patched']}. Red pixels over all 32 pictures: {beside['red_whole_picture_total']}.", "",
           "| Seed | Red in disks, unperturbed | Arm (a) red | Arm (a) kept | Arm (b) red | Arm (b) kept |", "|---|---|---|---|---|---|"]

    def fmt(v):
        return ", ".join("-" if x is None else f"{x:.2f}" for x in v)
    for r in rows:
        u, aa, bb = r["arms"]["unperturbed"], r["arms"]["a_zeroed_everywhere"], r["arms"]["b_patched"]
        md.append(f"| {r['seed']} | {u['red_in_read_disks']} | {aa['red_in_read_disks']} | {fmt(aa['kept'])} | "
                  f"{bb['red_in_read_disks']} | {fmt(bb['kept'])} |")
    md += ["", f"Sheet: `{sheet}`.", ""]
    (top / "d41-read.md").write_text("\n".join(md))
    print(json.dumps({"line": line, "counts": counts}), flush=True)


# ---------------------------------------------------------------------------------------------------------------------------------------
# selftest (CPU, synthetic)


def cmd_selftest(argv):
    import torch
    torch.manual_seed(0)
    SAE = d36.make_sae_class()
    sae = SAE(128, 8)
    sae.init(torch.zeros(d36.CH), 2.0, 1)
    sae.eval().requires_grad_(False)
    feats = {"stage_b": {"top_features": list(range(8)), "arms": {"f2": FEATURE}, "random_direction": [0.0] * d36.CH}}
    n = 3
    h = torch.randn(n, d36.CH, 64, 64)
    lay = torch.rand(n, 2, 64, 64)
    conv = torch.nn.Conv2d(d36.CH, 3, 3, padding=1)

    class M:
        layout = lay
    base = d36.Perturber("f2-zero", sae, feats, torch.device("cpu"))
    hb = conv.register_forward_pre_hook(base)
    y_zero = conv(h)
    hb.remove()
    y_none = conv(h)
    patch = np.zeros((64, 64), bool)
    patch[10:20, 30:44] = True
    for region in REGIONS:
        regions = [np.ones((64, 64), bool)] * n if region == "whole" else [np.zeros((64, 64), bool)] * n if region == "empty" \
            else [patch] * n
        p = Patcher(region, sae, feats, torch.device("cpu"))
        p.model = M
        p.capture(lay[[2, 0, 1]], [regions[2], regions[0], regions[1]])     # captured order differs from the held order
        hk = conv.register_forward_pre_hook(p)
        y = conv(h)
        hk.remove()
        if region == "whole":
            assert torch.equal(y, y_none), "whole region changed the output"
        elif region == "empty":
            assert torch.equal(y, y_zero), "empty region differs from D36's f2-zero"
        else:
            # inside the patch (away from its edge by the 3 x 3 kernel) the output is the unperturbed one, far outside the zeroed one
            assert torch.equal(y[:, :, 11:19, 31:43], y_none[:, :, 11:19, 31:43])
            assert torch.equal(y[:, :, 40:, :], y_zero[:, :, 40:, :])
            assert not torch.equal(y, y_none) and not torch.equal(y, y_zero)
    try:
        bad = Patcher("whole", sae, feats, torch.device("cpu"))
        bad.model = M
        bad.capture(torch.rand(n, 2, 64, 64), [np.ones((64, 64), bool)] * n)
        hk = conv.register_forward_pre_hook(bad)
        conv(h)
        raise AssertionError("an unmatched layout did not stop the run")
    except SystemExit:
        hk.remove()
    # the lines
    assert lines([0.9] * 22 + [0.1] * 10, [0.1] * 22 + [0.9] * 10)[0] == "local owner"
    assert lines([0.9] * 21 + [0.1] * 11, [0.1] * 32)[0] == "inconclusive"
    assert lines([0.6] * 22 + [None] * 10, [0.5] * 22 + [0.0] * 10)[0] == "scene-wide"
    assert lines([0.2] * 22 + [0.9] * 10, [0.0] * 32)[0] == "no restore"
    assert lines([None] * 32, [None] * 32)[0] == "inconclusive"
    assert kept_share(3, 0) is None and kept_share(0, 4) == 0.0
    # the disks
    m = disk((10.0, 10.0), R_RED)
    assert m[10, 14] and not m[10, 15] and disk((10.0, 10.0), R_RED + DILATE)[10, 17] and not disk((10.0, 10.0), R_RED + DILATE)[10, 18]
    print("selftest: whole and empty regions reproduce no hook and D36's f2-zero exactly, the patch acts inside and outside as "
          "written, an unmatched layout stops the run, the lines and disks behave as written", flush=True)


def main():
    argv = sys.argv[1:]
    cmds = {"disks": cmd_disks, "patch": cmd_patch, "identity": cmd_identity, "read": cmd_read, "selftest": cmd_selftest}
    if not argv or argv[0] not in cmds:
        raise SystemExit(f"usage: paper1_d41_patch.py {'|'.join(cmds)} ...")
    cmds[argv[0]](argv[1:])


if __name__ == "__main__":
    main()
