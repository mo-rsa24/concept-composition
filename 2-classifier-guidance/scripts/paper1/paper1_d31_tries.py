#!/usr/bin/env python3
"""Paper 1, D31: the pair no joint scene shows, 3 red with 3 blue held out: sampling, the reads, the blind sheet and its reader
(artifacts/notes/paper-1-investigation/review-experiment-designs.md, section "D31: the pair no joint scene shows (3 red with 3 blue held
out)", design commit 95e9124e; the owner's yes in commit 97dfef1e). Nothing here changes the design; this file is committed before any
D31 training ends, before any D31 try is drawn and before any reviewer exists. The networks and the counter are paper1_d31.py's.

The cases. The 256 cases of the 626 evaluation touching cases that ask for 3 red and 3 blue (split.json evaluation, count-3, touching).
Try j of case s is drawn from seed s + 1,000,000 j (P1-cv's try seeds), j = 0 to 3. No seed in 90,000 to 91,999 (the sealed ranges)
is drawn: every command checks its seeds and stops on one.

The two sides (each its sampler as registered, with three things set for this process only):
  correction   D13's pipeline (paper1_d13_layout_best.py --arm d13: P1-ct's repair at step 14 and removal with look-ahead at step 18,
               late weight 0, autoguidance placement a at weight 1.5 on steps 23 to 31 with the single-colour and empty guides, the
               per-call layout-row check), with
                 the network  paper1-d31-corr-layout/interaction-final.pt as paper1_d31.TwoCountLayoutNet (in place of D11's), loaded
                              through paper1_d11_layout.load_layout replaced for that one file; told (3, 3). The denoiser builder
                              paper1_late_band.late_masked_denoiser refuses a two-count network by one guard; the guard's two-count
                              clause is lifted for this process (its source replaced by text, as paper1_twocount_centre.py lifts
                              cmd_train's guard; this file stops if the guard's text has changed). With counts (n,) of 3 the two-count
                              network reads (3, 3) and both experts are told 3, so the builder's arithmetic is the one the network
                              was trained under (twocount-identity checks it against paper1_interaction.interaction_denoiser told
                              (3, 3) explicitly, maximum absolute difference 0).
                 the counter  paper1-d31-counter/counter.pt through --counter-checkpoint (the step-14 repair and step-18 removal)
                 the layouts  D15's rule (paper1_d15_rule.rule_layouts, which reads no joint scene), by the try's own seeds
               try 0 from the case seeds in the sampler's batches of 128 (as D13 and D15 drew), tries 1 to 3 from s + 1,000,000 j.
  joint        EXP-G-06's sampler (paper1_g06_joint_layout.py sample --arm given: EXP-F-05's tuned joint sampler, autoguidance weight
               2, repair at step 10 with hold 8 by the colour-blob rules, the per-call row check), with
                 the network  the kept snapshot of paper1-d31-joint-layout/train.json (--kept), label labels6(3, 3)
                 the guide    the same training run's 0.100 EMA snapshot at 256 kimg (paper1-d31-joint, the first snapshot at or
                              past EXP-G-06's 250 kimg; EXP-G-06's own guide is P1-p's, which saw 3-and-3 scenes)
                 the layouts  D15's rule, as the correction's
               every try from --seeds s + 1,000,000 j in batches of 128 (as EXP-G-06 drew).
The pick: paper1_d9_pick.py pick, unchanged (D9's counts-and-contact rule), over the four tries of each side, with the D31 counter, into
paper1-d31-pick-corr and paper1-d31-pick-joint. The counter is used by both sides at the pick; the joint sampler reads no learned
counter (its step-10 repair uses the colour-blob rules).

Identities before any D31 try (each exits 1 on a failure, so no try is drawn after one):
  identity-corr   this wrapper with D13's network and P1-ai's counter, layouts by D15's rule, on the first 128 cases of count 3 (one
                  batch), against D15's try 0 (paper1-d15-tries-626/rule-try0-c3): the first 32 byte for byte, all 128 reported.
  identity-joint  this wrapper with EXP-G-06's kept snapshot, P1-p's guide and layouts_for unchanged, on the first 128 case seeds of
                  count 3, against EXP-G-06's try 0 (paper1-g06-tries-626/given-try0-c3): the first 32 byte for byte.
  twocount-identity  (GPU) the lifted builder on the D31 network at count 3, layouts given, against interaction_denoiser told (3, 3)
                  with blue told 3, at steps 0 to 15 and five noise levels: maximum absolute difference 0.

quality --run paper1-d31-quality (GPU, deciding nothing): KID x 1000 against the held-out joint renders of count 3 (investigation/
qi_measure.py's kid_pair unchanged, its case list narrowed to the 256, so its real weights keep only count-3 renders), the automatic
reads (the D31 counter's counts right, pixel contact) and network calls per picture for best of 1 to 4, for the two sides and, as the
design's mixed reference, D13 (paper1-d13-pick) and EXP-G-06 (paper1-g06-pick) on the same 256 cases.

items, build, lists, recheck: D13's sheet with two sets: P1-da's brief word for word (counts and P1-cy's strict contact rule), 8x
nearest neighbour to 512 x 512, P1-dd's 60 renderer-known controls, fresh letter-only names (SHUFFLE_SEED 1530, assignment
random.Random(1531)) checked against every earlier sheet's key.json, N_LISTS = 5 lists of about 115 (572 pictures: 256 x 2 + 60,
fewer if shared) dealt from LIST_SEED 1534, overlap lists o1 and o2 (OVERLAP_SEED 1532): 7 reviewer lists. 1533 draws nothing. A case
whose two picked pictures are byte-identical shows once (row same_picture_two_or_more_sets), its call counting for both. The leak check
searches sheet/ and calls/ for row and set names, source paths and folder names, file names, case, try and scene numbers.

read --run paper1-d31-blind-256 (the bar, the design's, fixed here before any call; ours = the correction, joint = the joint model):
  call       each picture's call is its own list's reviewer's; overlap calls only for agreement and their lists' control accuracy;
             malformed or missing calls stop the read.  contact = touching yes (the strict rule).  counts right = (3, 3).
  outcome, in this order:
    composition generalises better   ours ahead of the joint by more than LEAD (10) on counts right or on contact, with that line's
                                     paired test p below P_MAX (0.05), and ours not more than FALL (5) behind on either
    against                          the joint ahead of ours by more than AGAINST (10) on either
    inconclusive                     otherwise
  The paired test: exact McNemar on the 256 cases, one-sided toward ours (investigation/exp_f_common.mcnemar's p_a_better, the test
  every earlier paired read used); the two-sided p is reported beside it.
  Deciding nothing: D13 and EXP-G-06 on the same 256 cases (each trained with 3 and 3 in its data; a mixed comparison that shows what
  holding the pair out cost each side): their blind numbers at count 3 on EXP-G-06's sheet (paper1-g06-blind-626/blind-read.json) and
  the automatic reads; network calls per picture; KID; too many, too few and wrong split; controls overall and per list (below 0.85
  flagged); overlap agreement; the pixel contact rule against the calls; the prediction.

  bash launch_d31_tries.sh ...   (written when sampling starts; the commands are in the hand-back of the training step)
  python paper1_d31_tries.py read --run paper1-d31-blind-256
"""
import argparse
import csv
import inspect
import json
import math
import random
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "investigation"))
import paper1_cx_blind as cx  # noqa: E402
import paper1_cy_blind as cy  # noqa: E402
import paper1_da_blind as da  # noqa: E402
import paper1_d13_tries as d13  # noqa: E402
import paper1_sheets as sh  # noqa: E402

ROOT = sh.PAPER1_ROOT
CODE = "D31"
K = 3
N_CASES = 256
N_TRIES = 4
TRY_OFFSET = 1_000_000
SEALED = (90000, 91999)                                        # no seed in this range is ever drawn here
CORR_CHECKPOINT = ROOT / "paper1-d31-corr-layout" / "interaction-final.pt"
JOINT_TRAIN = ROOT / "paper1-d31-joint-layout"
JOINT_BASE = ROOT / "paper1-d31-joint"
GUIDE_KIMG = 256
COUNTER = ROOT / "paper1-d31-counter" / "counter.pt"
FULL_COUNTER = ROOT / "paper1-p1ai-counter" / "counter.pt"
TRY_RUN = ROOT / "paper1-d31-tries-256"
CORR_SET, JOINT_SET = "correction_held_out_pair_four_tries", "joint_held_out_pair_four_tries"
SHARED_ROW, CTL = "same_picture_two_or_more_sets", cy.CTL
SETS = (CORR_SET, JOINT_SET)
ROWS = SETS + (SHARED_ROW,)
TRIES = {CORR_SET: TRY_RUN / "tries" / "corr" / "try-{j}", JOINT_SET: TRY_RUN / "tries" / "joint" / "try-{j}"}
TRY_FOLDER = {CORR_SET: "corr-try{j}-c3", JOINT_SET: "joint-try{j}-c3"}
PICK_RUN = {CORR_SET: ROOT / "paper1-d31-pick-corr", JOINT_SET: ROOT / "paper1-d31-pick-joint"}
SOURCE_DIR = {s: PICK_RUN[s] / "both" / "best-of-4" for s in SETS}
QUALITY_RUN = ROOT / "paper1-d31-quality"
QUALITY_FILE = QUALITY_RUN / "d31-quality.json"
D15_TRY0 = ROOT / "paper1-d15-tries-626" / "rule-try0-c3"
G06_TRY0 = ROOT / "paper1-g06-tries-626" / "given-try0-c3"
REFERENCE_PICKS = {"d13_full_data_mixed": ROOT / "paper1-d13-pick", "g06_full_data_mixed": ROOT / "paper1-g06-pick"}
G06_BLIND = ROOT / "paper1-g06-blind-626" / "blind-read.json"
IDENTITY_CASES = 128
IDENTITY_REGISTERED = 32
JOINT_SETTINGS = {"guidance": 2.0, "repair_step": 10, "hold": 8}
SCALE = da.SCALE
SHUFFLE_SEED, OVERLAP_SEED, LIST_SEED = 1530, 1532, 1534
N_LISTS = 5                     # about 572 pictures (256 x 2 + 60), 114 or 115 per list; with o1 and o2, 7 reviewer lists
OVERLAP_PERCENT = da.OVERLAP_PERCENT
NUMBERS = da.NUMBERS
YESNO = da.YESNO
FIELDS = NUMBERS + YESNO
CONTROL_FLAG = da.CONTROL_FLAG  # 0.85
# the bar (the design's), fixed before any call
LEAD = 10                       # composition generalises better: ours ahead by more than 10 on counts right or on contact ...
P_MAX = 0.05                    # ... that line's paired test p below 0.05 ...
FALL = 5                        # ... and ours not more than 5 behind on either
AGAINST = 10                    # against: the joint ahead by more than 10 on either
PREDICTION = ("the correction leads on counts right by 20 to 60 of 256, because the experts have drawn 3 objects of each colour alone, "
              "while the joint model must combine '3 red' from (3, 1) and (3, 2) scenes with '3 blue' from (1, 3) and (2, 3) scenes; "
              "the two are within 10 on contact, because P1-aa showed contact transfers to unseen pairs (0.946 of the all-pairs "
              "correction's). A surprise would be the joint model ahead on counts")
SOURCE_NAMES = tuple(dict.fromkeys(
    d13.SOURCE_NAMES
    + ("paper1-d31-corr", "paper1-d31-corr-layout", "paper1-d31-joint", "paper1-d31-joint-layout", "paper1-d31-counter",
       "paper1-d31-pack", "paper1-d31-tries-256", "paper1-d31-pick-corr", "paper1-d31-pick-joint", "paper1-d31-quality",
       "paper1-d31-checks", "corr", "joint", "rule", "given", "kept")
    + tuple(TRY_FOLDER[s].format(j=j) for s in SETS for j in range(N_TRIES))))
BRIEF = da.BRIEF
resolve = cy.resolve
LATE_GUARD = ('if getattr(model, "two_count", False) or getattr(model, "inputs", "experts") != "experts":\n'
              '        raise SystemExit("P1-cm runs the one-count centre-head correction with expert inputs only")')
LATE_LIFTED = ('if getattr(model, "inputs", "experts") != "experts":\n'
               '        raise SystemExit("P1-cm runs the centre-head correction with expert inputs only")')


def case_seeds():
    seeds = sorted(json.loads(cx.SPLIT.read_text())["evaluation"][f"count-{K}"]["touching"])
    if len(seeds) != N_CASES:
        raise SystemExit(f"the split holds {len(seeds)} evaluation touching cases of count 3, not {N_CASES}")
    return seeds


def check_seeds(seeds):
    bad = [int(s) for s in seeds if SEALED[0] <= int(s) <= SEALED[1]]
    if bad:
        raise SystemExit(f"D31: seeds in the sealed range {SEALED}: {bad[:5]}")


def argv_seeds(rest):
    """The seeds a sampler command will draw (--seeds, or the split with --limit)."""
    if "--seeds" in rest:
        import paper1_sample as ps
        return ps.parse_seeds(rest[rest.index("--seeds") + 1])
    lim = int(rest[rest.index("--limit") + 1]) if "--limit" in rest else None
    return case_seeds()[:lim]


def sha_file(path):
    return d13.sha(path) if hasattr(d13, "sha") else __import__("hashlib").sha256(Path(path).read_bytes()).hexdigest()


def try_path(tries, s, j):
    return Path(str(tries).format(j=j)) / f"count-{K}" / f"{s + TRY_OFFSET * j:06d}.png"


def lift_late_guard():
    """paper1_late_band.late_masked_denoiser with the two-count clause of its guard lifted (see the docstring)."""
    import paper1_late_band as plb
    src = inspect.getsource(plb.late_masked_denoiser)
    if src.count(LATE_GUARD) != 1:
        raise SystemExit("paper1_late_band.late_masked_denoiser's guard has changed; read it before lifting it")
    exec(compile(src.replace(LATE_GUARD, LATE_LIFTED), plb.__file__, "exec"), plb.__dict__)
    return plb


def guide_snapshot():
    import paper1_joint_model as pjm
    snaps = dict(pjm.snapshots(JOINT_BASE))
    if GUIDE_KIMG not in snaps:
        raise SystemExit(f"no {GUIDE_KIMG}-kimg snapshot in {JOINT_BASE}")
    return Path(snaps[GUIDE_KIMG])


def rule_hook(drawn):
    import paper1_d15_rule as rule

    def layouts(k, seeds):
        drawn.update(rule.rule_record(k, seeds))
        return rule.rule_layouts(k, seeds)
    return layouts


# ---------------------------------------------------------------------------------------------------------------------------------------
# sampling


def cmd_sample_corr(argv):
    usage = "usage: paper1_d31_tries.py sample-corr {--identity | --d31} <paper1_d13_layout_best.py sample flags, --counts 3>"
    if not argv or argv[0] not in ("--identity", "--d31"):
        raise SystemExit(usage)
    identity, rest = argv[0] == "--identity", argv[1:]
    if "--counter-checkpoint" in rest or rest[rest.index("--counts") + 1] != str(K):
        raise SystemExit("D31: count 3 only; the wrapper sets the counter")
    seeds = argv_seeds(rest)
    check_seeds(seeds)
    import paper1_d11_layout as pdl
    import paper1_d13_layout_best as pdlb
    import paper1_d31 as d31
    lift_late_guard()
    drawn = {}
    pdl.layouts_for = rule_hook(drawn)
    counter = FULL_COUNTER if identity else COUNTER
    if not identity:
        if not CORR_CHECKPOINT.is_file():
            raise SystemExit(f"no checkpoint at {CORR_CHECKPOINT}")
        pdlb.CHECKPOINTS["d13"] = CORR_CHECKPOINT
        original = pdl.load_layout

        def load_layout(path):
            if Path(path).resolve() != CORR_CHECKPOINT.resolve():
                return original(path)
            net, rec = d31.load_layout2(path)
            return net, {**rec, "layout_in_trained": True}
        pdl.load_layout = load_layout
    pdlb.main(["--arm", "d13", "sample", *rest, "--counter-checkpoint", str(counter)])
    run = rest[rest.index("--run") + 1]
    root = Path(rest[rest.index("--root") + 1]) if "--root" in rest else ROOT
    path = root / run / "summary.json"
    s = json.loads(path.read_text())
    if s.get("rule_counter_checkpoint") != str(counter):
        raise SystemExit(f"D31: the sampler read the counter {s.get('rule_counter_checkpoint')}, not {counter}")
    recorded = s["d13"]["layout_scenes"]
    if sorted(recorded) != sorted(drawn) or any(not v.startswith("rule-count-") for v in recorded.values()):
        raise SystemExit("D31: the layouts the sampler recorded are not the rule's")
    s["d31"] = {"design": "review-experiment-designs.md, D31 (commit 95e9124e)", "side": "correction", "identity": identity,
                "checkpoint": s.get("checkpoint"), "two_count": not identity, "counter": str(counter), "counter_sha256": sha_file(counter),
                "layout_source": "rule (paper1_d15_rule.rule_layouts)", "rule_centres": drawn, "seeds": [int(x) for x in seeds],
                "late_band_guard": "two-count clause lifted for this process", "argv": argv}
    path.write_text(json.dumps(s, indent=1) + "\n")
    print(json.dumps({"d31": {k: v for k, v in s["d31"].items() if k not in ("rule_centres", "seeds")}}), flush=True)


def cmd_sample_joint(argv):
    usage = "usage: paper1_d31_tries.py sample-joint {--identity | --d31} <paper1_g06_joint_layout.py sample flags without --arm/--kept>"
    if not argv or argv[0] not in ("--identity", "--d31"):
        raise SystemExit(usage)
    identity, rest = argv[0] == "--identity", argv[1:]
    if "--arm" in rest or "--kept" in rest or rest[rest.index("--counts") + 1] != str(K):
        raise SystemExit("D31: count 3 only; the wrapper sets the arm and the kept snapshot")
    seeds = argv_seeds(rest)
    check_seeds(seeds)
    import paper1_d11_layout as pdl
    import paper1_g06_joint_layout as pg
    drawn = {}
    if identity:
        kept, guide = "paper1-g06-layout", pg.GUIDE_NET
    else:
        t = json.loads((JOINT_TRAIN / "train.json").read_text())
        if t.get("code") != CODE:
            raise SystemExit(f"{JOINT_TRAIN}/train.json is not D31's")
        kept, guide = str(JOINT_TRAIN), guide_snapshot()
        pg.GUIDE_NET = guide
        pdl.layouts_for = rule_hook(drawn)
    pg.main(["sample", "--arm", "given", "--kept", kept, *rest])
    run = rest[rest.index("--run") + 1]
    root = Path(rest[rest.index("--root") + 1]) if "--root" in rest else ROOT
    path = root / run / "summary.json"
    s = json.loads(path.read_text())
    g = s["g06"]
    if g.get("guide") != str(guide) or (not identity and (sorted(g["layout_scenes"].values()) != sorted(
            f"rule-count-{K}/{int(x):07d}" for x in seeds))):
        raise SystemExit("D31: the joint sampler's guide or layouts are not the ones set")
    s["d31"] = {"design": "review-experiment-designs.md, D31 (commit 95e9124e)", "side": "joint", "identity": identity,
                "kept_run": kept, "network": g.get("network"), "guide": str(guide), "guide_sha256": sha_file(guide),
                "layout_source": "training (layouts_for, unchanged)" if identity else "rule (paper1_d15_rule.rule_layouts)",
                "rule_centres": drawn or None, "seeds": [int(x) for x in seeds], "argv": argv}
    path.write_text(json.dumps(s, indent=1) + "\n")
    print(json.dumps({"d31": {k: v for k, v in s["d31"].items() if k not in ("rule_centres", "seeds")}}), flush=True)


def same_bytes(a, b, seeds):
    out = []
    for x in seeds:
        pa, pb = Path(a) / f"count-{K}" / f"{x:06d}.png", Path(b) / f"count-{K}" / f"{x:06d}.png"
        out.append(pa.is_file() and pb.is_file() and pa.read_bytes() == pb.read_bytes())
    return out


def cmd_identity(args):
    folder = resolve(args.run)
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / "identity.json"
    if target.exists():
        raise SystemExit(f"{target} exists; refusing to overwrite")
    seeds = case_seeds()[:IDENTITY_CASES]
    a = resolve(args.a)
    b = D15_TRY0 if args.side == "corr" else G06_TRY0
    same = same_bytes(a, b, seeds)
    s = json.loads((a / "summary.json").read_text())
    rec = s.get("d31") or {}
    checks = {"pictures_are_the_first_128": sorted(p.name for p in (a / f"count-{K}").glob("*.png")) == [f"{x:06d}.png" for x in seeds],
              "summary_identity": rec.get("identity") is True and rec.get("side") == ("correction" if args.side == "corr" else "joint"),
              "first_32_identical": len(same) >= IDENTITY_REGISTERED and all(same[:IDENTITY_REGISTERED])}
    out = {"rule": f"{a} (D31's wrapper with the earlier run's own network, counter and layout rule) against {b} by file bytes; required: "
                   f"the first {IDENTITY_REGISTERED} identical", "side": args.side, "identical_first_32": sum(same[:IDENTITY_REGISTERED]),
           "identical_all_128": sum(same), "differing": [f"{x:06d}.png" for x, ok in zip(seeds, same) if not ok], "checks": checks,
           "pass": all(checks.values())}
    target.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: out[k] for k in ("side", "identical_first_32", "identical_all_128", "pass")}), flush=True)
    if not out["pass"]:
        raise SystemExit("IDENTITY FAILED: " + ", ".join(n for n, v in checks.items() if not v))


def cmd_twocount_identity(args):
    """The lifted builder on the D31 network against interaction_denoiser told (3, 3) explicitly (see the docstring)."""
    import torch
    import paper1_sample as ps
    import paper1_interaction as pi
    import paper1_d11_layout as pdl
    import paper1_d15_rule as rule
    import paper1_d31 as d31
    folder = resolve(args.run)
    folder.mkdir(parents=True, exist_ok=True)
    plb = lift_late_guard()
    ns = argparse.Namespace(red_net=str(ps.RED_NET), blue_net=str(ps.BLUE_NET), empty_net=str(ps.EMPTY_NET), edm2=str(ps.EDM2_DIR))
    nets, _ = ps.load_three(ns)
    net, _ = d31.load_layout2(CORR_CHECKPOINT)
    seeds = case_seeds()[:16]
    lay, _ = rule.rule_layouts(K, seeds)
    lay = lay.to(pi.DEV)
    x0, _ = ps.starting_noise(seeds)
    empty = None                                            # the halved mode never reads the empty scene
    rows, worst = [], 0.0
    with torch.no_grad():
        for s in (80.0, 10.52, 2.9, 0.5, 0.05):
            x = x0.to(pi.DEV) * s / float(ps.sigmas()[0])
            sig = torch.tensor(s, device=pi.DEV)
            for step in (0, 8, 15):
                a = plb.late_masked_denoiser(nets, net, K, len(seeds), "halved", empty, [])
                b = pi.interaction_denoiser(nets, net, K, len(seeds), applications=2, blue_k=K)
                with pdl.conditioned(net, lay):
                    da_, db_ = a(x, sig, step), b(x, sig, step)
                e = float((da_ - db_).abs().max())
                worst = max(worst, e)
                rows.append({"sigma": s, "step": step, "max_abs": e})
    out = {"rule": "paper1_late_band.late_masked_denoiser (two-count clause lifted) on the D31 network at count 3, layouts given, steps "
                   "below its late band, against paper1_interaction.interaction_denoiser(applications=2, blue_k=3): maximum absolute "
                   "difference 0", "checkpoint": str(CORR_CHECKPOINT), "rows": rows, "max_abs": worst, "pass": worst == 0.0,
           "device": ps.device_name()}
    (folder / "twocount-identity.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}), flush=True)
    if not out["pass"]:
        raise SystemExit(1)


def cmd_pick(args):
    """Links tries/<side>/try-<j>/count-3 to the side's try folders, then paper1_d9_pick.py pick, unchanged, with the D31 counter."""
    import paper1_d9_pick as p9
    s = CORR_SET if args.side == "corr" else JOINT_SET
    for j in range(N_TRIES):
        src = TRY_RUN / TRY_FOLDER[s].format(j=j)
        summ = json.loads((src / "summary.json").read_text())
        if (summ.get("d31") or {}).get("identity") is not False:
            raise SystemExit(f"{src} is not a D31 try")
        link = Path(str(TRIES[s]).format(j=j)) / f"count-{K}"
        link.parent.mkdir(parents=True, exist_ok=True)
        if not link.exists():
            link.symlink_to(src / f"count-{K}")
        if link.resolve() != (src / f"count-{K}").resolve():
            raise SystemExit(f"{link} does not resolve to {src}")
    p9.main(["pick", "--run", str(PICK_RUN[s].relative_to(ROOT)), "--tries-dir", str(TRIES[s]), "--max-tries", str(N_TRIES),
             "--split", str(cx.SPLIT), "--set", "evaluation", "--side", "touching", "--counts", str(K),
             "--counter-checkpoint", str(COUNTER)])


# ---------------------------------------------------------------------------------------------------------------------------------------
# quality (deciding nothing)


def compute():
    out = {"rule": "per try, from its summary.json: network_calls_per_picture (the correction: experts, corrections and guides; the "
                   "joint model: the network and its guide); best of N is the sum over tries 0 to N-1"}
    for s in SETS:
        per = [json.loads((TRY_RUN / TRY_FOLDER[s].format(j=j) / "summary.json").read_text())["network_calls_per_picture"]
               for j in range(N_TRIES)]
        out[s] = {"per_try": per, "best_of_n_network_calls_per_picture": {str(n): round(sum(per[:n]), 3) for n in range(1, N_TRIES + 1)}}
    return out


def automatic(folder, counter):
    """The counter's counts right (3, 3) and pixel contact on a folder's 256 count-3 pictures."""
    import paper1_best_sampler as pbs
    import paper1_count_read as pcr
    import paper1_sample as ps
    seeds = case_seeds()
    pics = pcr.load_paths([Path(folder) / f"count-{K}" / f"{x:06d}.png" for x in seeds])
    reds, blues = counter.counts(pics)
    right = [(r, b) == (K, K) for r, b in zip(reds, blues)]
    touch = ps.contact(pics, ps.load_mean_empty(pcr.MEAN_EMPTY)).numpy().astype(bool)
    return {"counts_right": int(sum(right)), "pixel_contact": int(touch.sum()), "both": int(sum(a and b for a, b in zip(right, touch)))}


def cmd_quality(args):
    import paper1_best_sampler as pbs
    import qi_measure as qm
    qm.OUT = resolve(args.run)
    target = qm.OUT / "d31-quality.json"
    if target.exists():
        raise SystemExit(f"{target} exists; refusing to overwrite")
    seeds = case_seeds()
    qm.cases = lambda: [(K, x) for x in seeds]
    qm._cache.clear()
    sources = {**{s: SOURCE_DIR[s] for s in SETS}, **{n: p / "both" / "best-of-4" for n, p in REFERENCE_PICKS.items()}}
    for name, folder in sources.items():
        if not (folder / f"count-{K}").is_dir():
            raise SystemExit(f"{name}: no pictures at {folder / f'count-{K}'}")
        qm.TUNING_SETS[name] = str(folder.relative_to(ROOT)) + "/count-{k}"
    counter = pbs.LearnedCounter(COUNTER)
    out = {"cases": f"the {N_CASES} evaluation touching cases of count 3; real = the held-out joint renders of count 3 (qi_measure's "
                    "real weights with the case list narrowed to count 3)", "sources": {n: str(f) for n, f in sources.items()},
           "counter": str(COUNTER), "sets": {}}
    for name in sources:
        out["sets"][name] = {"kid_vs_real": qm.kid_pair(name, "real"), "automatic_d31_counter": automatic(sources[name], counter)}
        print(name, json.dumps(out["sets"][name]), flush=True)
    out["automatic_reads_by_tries"] = {s: json.loads((PICK_RUN[s] / "summary.json").read_text())["by_tries"] for s in SETS}
    out["compute"] = compute()
    out["note"] = "deciding nothing; D13 and EXP-G-06 were trained with 3-and-3 scenes (a mixed comparison)"
    target.write_text(json.dumps(out, indent=1) + "\n")


# ---------------------------------------------------------------------------------------------------------------------------------------
# items, build, lists, recheck


def read_csv(path):
    with open(path, newline="") as f:
        return [{"picture": (r.get("picture") or "").strip(), **{k: sh.normalise(r.get(k)) for k in FIELDS}} for r in csv.DictReader(f)]


def well_formed(r):
    return all(r[k] in ("yes", "no") for k in YESNO) and all(re.fullmatch(r"\d+", r[k] or "") for k in NUMBERS)


def pick_checks(seeds):
    problems = []
    for s in SETS:
        summary = json.loads((PICK_RUN[s] / "summary.json").read_text())
        if summary.get("cases") != N_CASES or summary.get("max_tries") != N_TRIES or summary.get("tries_dir") != str(TRIES[s]):
            problems.append(f"{s} pick summary: cases {summary.get('cases')}, max_tries {summary.get('max_tries')}")
        for j in range(N_TRIES):
            summ = json.loads((TRY_RUN / TRY_FOLDER[s].format(j=j) / "summary.json").read_text())
            rec = summ.get("d31") or {}
            if rec.get("identity") is not False or rec.get("seeds") != [x + TRY_OFFSET * j for x in seeds]:
                if not (s == CORR_SET and j == 0 and sorted(rec.get("seeds") or []) == seeds):
                    problems.append(f"{TRY_FOLDER[s].format(j=j)}: not D31's try {j} over the 256 seeds")
            if s == JOINT_SET:
                g = summ.get("g06", {})
                got = {"mismatches": (g.get("layout_rows") or {}).get("mismatches"), **{kk: summ.get(kk) for kk in JOINT_SETTINGS}}
                if got != {"mismatches": 0, **JOINT_SETTINGS}:
                    problems.append(f"{TRY_FOLDER[s].format(j=j)} summary: {got}")
            else:
                b = summ.get("d13", {})
                if summ.get("checkpoint") != str(CORR_CHECKPOINT) or (b.get("layout_rows") or {}).get("mismatches") != 0:
                    problems.append(f"{TRY_FOLDER[s].format(j=j)} summary: checkpoint {summ.get('checkpoint')}")
            if summ.get("rule_counter_checkpoint", str(COUNTER)) != str(COUNTER):
                problems.append(f"{TRY_FOLDER[s].format(j=j)}: counter {summ.get('rule_counter_checkpoint')}")
    if problems:
        raise SystemExit("; ".join(problems))
    picks = {s: {(p["count"], p["seed"]): p for p in json.loads((PICK_RUN[s] / "picks.json").read_text())} for s in SETS}
    out, bad = {}, []
    for x in seeds:
        entry = {}
        for s in SETS:
            p = picks[s][(K, x)]
            j = p["try_by_n_both"][str(N_TRIES)]
            ok = [tuple(p["learned"][i]) == (K, K) for i in range(N_TRIES)]
            first_ok = next((i for i in range(N_TRIES) if ok[i]), 0)
            if next((i for i in range(N_TRIES) if ok[i] and p["pixel_contact"][i]), first_ok) != j:
                bad.append(f"{s} seed {x}: picked try {j} breaks the rule")
            path, tp = SOURCE_DIR[s] / f"count-{K}" / f"{x:06d}.png", try_path(TRIES[s], x, j)
            if path.read_bytes() != tp.read_bytes():
                bad.append(f"{s} seed {x}: the picked picture differs from try {j}")
            entry[s] = {"try": j, "path": str(path), "try_path": str(tp), "try_seed": x + TRY_OFFSET * j}
        groups = {}
        for s in SETS:
            groups.setdefault(Path(entry[s]["path"]).read_bytes(), []).append(s)
        entry["groups"] = list(groups.values())
        out[x] = entry
    if bad:
        raise SystemExit(f"{len(bad)} pick checks fail, first: " + "; ".join(bad[:3]))
    return out


def cmd_items(args):
    folder = resolve(args.run)
    if (folder / "items.json").exists():
        raise SystemExit(f"{folder / 'items.json'} exists; refusing to overwrite")
    seeds = case_seeds()
    want = [f"{x:06d}.png" for x in seeds]
    for s in SETS:
        if sorted(p.name for p in (SOURCE_DIR[s] / f"count-{K}").glob("*.png")) != want:
            raise SystemExit(f"{s}: the picked pictures are not the 256 cases")
    picks = pick_checks(seeds)
    folder.mkdir(parents=True, exist_ok=True)
    items = []
    for x in seeds:
        p = picks[x]
        for group in p["groups"]:
            first = group[0]
            item = {"row": first if len(group) == 1 else SHARED_ROW, "sets": list(group), "seed": x, "count": K, "side": "touching",
                    "path": p[first]["path"], "try": p[first]["try"], "try_seed": p[first]["try_seed"], "try_path": p[first]["try_path"]}
            if len(group) > 1:
                item["also"] = [{"set": s, "path": p[s]["path"], "try_path": p[s]["try_path"], "try_seed": p[s]["try_seed"]}
                                for s in group[1:]]
            items.append(item)
    ctl = cy.controls()
    dd_ctl = sorted(it["path"] for it in json.loads((d13.P1DD / "items.json").read_text())["items"] if it["row"] == CTL)
    if sorted(c["path"] for c in ctl) != dd_ctl:
        raise SystemExit("the 60 controls differ from P1-dd's")
    items += ctl
    missing = [it["path"] for it in items if not Path(it["path"]).is_file()]
    summary = {"items": len(items), **{r: sum(it["row"] == r for it in items) for r in ROWS}, CTL: len(ctl), "cases": len(seeds),
               "cases_with_a_shared_picture": sum(len(p["groups"]) < len(SETS) for p in picks.values()),
               "picked_try_histogram": {s: {str(j): sum(p[s]["try"] == j for p in picks.values()) for j in range(N_TRIES)} for s in SETS},
               "missing_files": len(missing), "sources": {s: str(SOURCE_DIR[s]) for s in SETS}}
    (folder / "items.json").write_text(json.dumps({"set": "evaluation count 3", "summary": summary, "items": items}, indent=1) + "\n")
    print(json.dumps(summary), flush=True)
    if missing:
        raise SystemExit(1)


def cmd_build(args):
    folder = resolve(args.run)
    sheet, key_path = folder / sh.SHEET_DIR, folder / "key.json"
    if key_path.exists() or (sheet.exists() and any(sheet.iterdir())):
        raise SystemExit(f"{folder} already holds a sheet; never overwrite")
    items = json.loads((folder / "items.json").read_text())["items"]
    names = [f"{n}.png" for n in sh.neutral_names(len(items), SHUFFLE_SEED)]
    clash = sorted(set(names) & cy.earlier_names(folder))
    if clash:
        raise SystemExit(f"{len(clash)} names repeat an earlier sheet's, first {clash[:3]}")
    order = list(range(len(items)))
    random.Random(SHUFFLE_SEED + 1).shuffle(order)
    sheet.mkdir(parents=True, exist_ok=True)
    key = []
    for name, i in zip(names, order):
        item = items[i]
        pixels = np.asarray(Image.open(item["path"]).convert("RGB"))
        if pixels.shape != (64, 64, 3):
            raise SystemExit(f"{item['path']}: shape {pixels.shape}, expected 64 x 64")
        Image.fromarray(pixels.repeat(SCALE, 0).repeat(SCALE, 1), "RGB").save(sheet / name)
        key.append({"picture": name, **item})
    key_path.write_text(json.dumps({"rule": "D31: P1-da's brief (P1-cy contact rule and P1-cx count rules); two sets; a shared picture's "
                                            "call counts for both", "scale": SCALE, "shuffle_seed": SHUFFLE_SEED, "key": key}, indent=1) + "\n")
    print(json.dumps({"pictures": len(key), "sheet": str(sheet), "key": str(key_path)}), flush=True)


def leak_patterns(key):
    pats = da.leak_patterns(key)
    for e in key:
        for a in e.get("also", []):
            pats[f"path {a['path']}"] = re.compile(re.escape(a["path"]))
            pats[f"path {a['try_path']}"] = re.compile(re.escape(a["try_path"]))
            pats[f"file {Path(a['try_path']).name}"] = re.compile(re.escape(Path(a["try_path"]).name))
            pats[f"seed {a['try_seed']}"] = re.compile(rf"(?<!\d){a['try_seed']}(?!\d)")
    for s in SOURCE_NAMES + SETS + ROWS:
        pats[f"source {s}"] = re.compile(rf"(?<![A-Za-z0-9]){re.escape(s)}(?![A-Za-z0-9])", re.I)
    return pats


def cmd_lists(args):
    folder = resolve(args.run)
    sheet, calls = folder / sh.SHEET_DIR, folder / "calls"
    if calls.exists() and any(calls.iterdir()):
        raise SystemExit(f"{calls} is not empty; never overwrite")
    calls.mkdir(exist_ok=True)
    key = json.loads((folder / "key.json").read_text())["key"]
    rng = random.Random(LIST_SEED)
    ctl = sorted(e["picture"] for e in key if e["row"] == CTL)
    main = sorted(e["picture"] for e in key if e["row"] != CTL)
    rng.shuffle(ctl)
    rng.shuffle(main)
    lists = [[] for _ in range(N_LISTS)]
    for j, name in enumerate(ctl + main):
        lists[j % N_LISTS].append(name)
    written = {}
    for n, names in enumerate(lists, 1):
        (calls / f"list-{n:02d}.txt").write_text("\n".join(sorted(names)) + "\n")
        written[f"list-{n:02d}"] = sorted(names)
    orng = random.Random(OVERLAP_SEED)
    om = sorted(orng.sample(main, math.ceil(len(main) * OVERLAP_PERCENT / 100)))
    oc = sorted(orng.sample(sorted(ctl), math.ceil(len(ctl) * OVERLAP_PERCENT / 100)))
    hm, hc = -(-len(om) // 2), -(-len(oc) // 2)
    for tag, part in (("o1", om[:hm] + oc[:hc]), ("o2", om[hm:] + oc[hc:])):
        (calls / f"list-{tag}.txt").write_text("\n".join(sorted(part)) + "\n")
        written[f"list-{tag}"] = sorted(part)
    (calls / "reviewer-brief.md").write_text(BRIEF.format(folder=folder, root=ROOT))
    sets = {}
    for e in key:
        sets.setdefault(e["row"], []).append({"picture": e["picture"], "seed": e["seed"], "count": e["count"], "sets": e["sets"],
                                              **({"truth_touching": e["truth_touching"]} if e["row"] == CTL else {})})
    (folder / "sets.json").write_text(json.dumps(sets, indent=1) + "\n")
    pats = leak_patterns(key)
    sheet_hits, calls_hits = cy.leak_hits(folder, sh.SHEET_DIR, pats), cy.leak_hits(folder, "calls", pats)
    on_sheet = sorted(p.name for p in sheet.iterdir())
    listed = sorted(x for n, v in written.items() if not n.startswith("list-o") for x in v)
    csv_in_calls = sorted(p.name for p in calls.rglob("*.csv"))
    out = {"lists": {n: len(v) for n, v in written.items()}, "assignment": written, "pictures_on_sheet": len(on_sheet),
           "every_picture_once": listed == on_sheet, "sheet_holds_only_png": all(n.endswith(".png") for n in on_sheet),
           "overlap": len(om) + len(oc), "seeds": {"shuffle": SHUFFLE_SEED, "name_assignment": SHUFFLE_SEED + 1, "overlap": OVERLAP_SEED,
                                                    "list": LIST_SEED}, "leak_patterns": len(pats),
           "sheet_leak_hits": sheet_hits[:20], "calls_leak_hits": calls_hits[:20], "csv_in_calls": csv_in_calls}
    (folder / "lists.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "assignment"}), flush=True)
    bad = sheet_hits or calls_hits or csv_in_calls or not out["every_picture_once"] or not out["sheet_holds_only_png"]
    raise SystemExit(1 if bad else 0)


def cmd_recheck(args):
    folder = resolve(args.run)
    out_path = folder / "check-recheck.json"
    if out_path.exists():
        raise SystemExit(f"{out_path} exists; refusing to overwrite")
    key = json.loads((folder / "key.json").read_text())["key"]
    assignment = json.loads((folder / "lists.json").read_text())["assignment"]
    pats = leak_patterns(key)
    sheet_hits, calls_hits = cy.leak_hits(folder, sh.SHEET_DIR, pats), cy.leak_hits(folder, "calls", pats)
    on_sheet = sorted(p.name for p in (folder / sh.SHEET_DIR).iterdir())
    listed = sorted(x for n, v in assignment.items() if not n.startswith("list-o") for x in v)
    on_disk = {n: sorted((folder / "calls" / f"{n}.txt").read_text().split()) for n in assignment}
    csv_in_calls = sorted(p.name for p in (folder / "calls").rglob("*.csv"))
    out = {"leak_patterns": len(pats), "sheet_leak_hits": sheet_hits[:20], "calls_leak_hits": calls_hits[:20], "csv_in_calls": csv_in_calls,
           "every_picture_once": listed == on_sheet, "list_files_match_lists_json": all(on_disk[n] == sorted(v) for n, v in assignment.items()),
           "brief_is_p1da_brief": (folder / "calls" / "reviewer-brief.md").read_text() == BRIEF.format(folder=folder, root=ROOT)}
    out_path.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out), flush=True)
    bad = (sheet_hits or calls_hits or csv_in_calls or not out["every_picture_once"] or not out["list_files_match_lists_json"]
           or not out["brief_is_p1da_brief"])
    raise SystemExit(1 if bad else 0)


# ---------------------------------------------------------------------------------------------------------------------------------------
# read


def outcome(ours, joint, p):
    """The design's outcome, in order. ours, joint: {'counts_right', 'contact'}; p: {'counts_right', 'contact'} one-sided exact McNemar
    p toward ours."""
    lc, lt = ours["counts_right"] - joint["counts_right"], ours["contact"] - joint["contact"]
    checks = {"counts_lead_ours_minus_joint": lc, "contact_lead_ours_minus_joint": lt, "p_counts_right": p["counts_right"],
              "p_contact": p["contact"],
              "counts_ahead_by_more_than_lead_with_p": lc > LEAD and p["counts_right"] < P_MAX,
              "contact_ahead_by_more_than_lead_with_p": lt > LEAD and p["contact"] < P_MAX,
              "neither_more_than_fall_behind": lc >= -FALL and lt >= -FALL,
              "against_counts": -lc > AGAINST, "against_contact": -lt > AGAINST}
    if (checks["counts_ahead_by_more_than_lead_with_p"] or checks["contact_ahead_by_more_than_lead_with_p"]) \
            and checks["neither_more_than_fall_behind"]:
        return "composition generalises better", checks
    if checks["against_counts"] or checks["against_contact"]:
        return "against", checks
    return "inconclusive", checks


def cmd_read(args):
    import exp_f_blind as eb
    import exp_f_common as fc
    import paper1_count_read as pcr
    import paper1_sample as ps
    folder = resolve(args.run)
    out_path = folder / "blind-read.json"
    if out_path.exists():
        raise SystemExit(f"{out_path} exists; refusing to overwrite")
    quality = json.loads(QUALITY_FILE.read_text())
    key = json.loads((folder / "key.json").read_text())["key"]
    assignment = json.loads((folder / "lists.json").read_text())["assignment"]
    by_list, problems = {}, []
    for name, pictures in assignment.items():
        path = folder / "calls" / f"calls-{name}.csv"
        if not path.is_file():
            problems.append(f"{path.name} missing")
            continue
        rows = read_csv(path)
        got = [r["picture"] for r in rows]
        if sorted(got) != sorted(pictures) or len(set(got)) != len(got):
            problems.append(f"{path.name}: pictures differ from {name}.txt")
        bad = [r["picture"] for r in rows if not well_formed(r)]
        if bad:
            problems.append(f"{path.name}: {len(bad)} malformed calls, first {bad[:3]}")
        by_list[name] = {r["picture"]: r for r in rows if r["picture"] in set(pictures)}
    if problems:
        raise SystemExit("cannot read: " + "; ".join(problems))
    calls = {p: c for n, v in by_list.items() if not n.startswith("list-o") for p, c in v.items()}
    second = {p: c for n, v in by_list.items() if n.startswith("list-o") for p, c in v.items()}
    missing = [e["picture"] for e in key if e["picture"] not in calls]
    if missing:
        raise SystemExit(f"{len(missing)} pictures without a call, first {missing[:3]}")
    seeds = case_seeds()
    ent = {s: {e["seed"]: e for e in key if s in e["sets"]} for s in SETS}
    if any(sorted(v) != seeds for v in ent.values()):
        raise SystemExit("a set does not cover the 256 cases")
    yes = lambda c, f: c[f] == "yes"  # noqa: E731
    out = {"sheet": str(folder), "cases": len(seeds), "call_rule": "list reviewer's call; contact = touching yes; counts right = (3, 3); a "
           "picture shared by both sets counts for each; overlap calls for agreement and their lists' control accuracy only", "sets": {}}
    vec = {}
    for s in SETS:
        c = [calls[ent[s][x]["picture"]] for x in seeds]
        kinds = [cx.kind(v, K, eb.to_int) for v in c]
        vec[s] = {"contact": [yes(v, "touching") for v in c], "counts": [v == "right" for v in kinds]}
        out["sets"][s] = {"contact": sum(vec[s]["contact"]), "counts_right": kinds.count("right"), "too_many": kinds.count("too many"),
                          "too_few": kinds.count("too few"), "wrong_split": kinds.count("wrong split"),
                          "blended": sum(yes(v, "blended") for v in c),
                          "counts_right_and_contact": sum(a and b for a, b in zip(vec[s]["counts"], vec[s]["contact"]))}
    mn = fc.mcnemar(vec[CORR_SET]["counts"], vec[JOINT_SET]["counts"])
    mc = fc.mcnemar(vec[CORR_SET]["contact"], vec[JOINT_SET]["contact"])
    p = {"counts_right": mn["p_a_better"], "contact": mc["p_a_better"]}
    o, j = out["sets"][CORR_SET], out["sets"][JOINT_SET]
    word, checks = outcome(o, j, p)
    out["outcome"] = {"word": word, "checks": checks,
                      "bar": {"composition_generalises_better": f"ours ahead by more than {LEAD} on counts right or on contact with that "
                                                                f"line's exact McNemar p (one-sided toward ours) below {P_MAX}, and ours "
                                                                f"not more than {FALL} behind on either",
                              "against": f"the joint ahead by more than {AGAINST} on either", "inconclusive": "otherwise",
                              "order": "composition generalises better, against, inconclusive",
                              "source": "review-experiment-designs.md, D31 (commit 95e9124e)"},
                      "paired": {"counts_right": {kk: mn[kk] for kk in ("only_a", "only_b", "p_a_better", "p_b_better")},
                                 "contact": {kk: mc[kk] for kk in ("only_a", "only_b", "p_a_better", "p_b_better")},
                                 "two_sided_reported": {"counts_right": min(1.0, 2 * min(mn["p_a_better"], mn["p_b_better"])),
                                                        "contact": min(1.0, 2 * min(mc["p_a_better"], mc["p_b_better"]))},
                                 "a": CORR_SET, "b": JOINT_SET},
                      "prediction_deciding_nothing": PREDICTION}
    ctl = [e for e in key if e["row"] == CTL]
    right = lambda e, c: yes(c, "touching") == e["truth_touching"]  # noqa: E731
    hits = sum(right(e, calls[e["picture"]]) for e in ctl)
    ctl_by_pic = {e["picture"]: e for e in ctl}
    per_list = {}
    for name, pictures in assignment.items():
        here = [ctl_by_pic[q] for q in pictures if q in ctl_by_pic]
        h = sum(right(e, by_list[name][e["picture"]]) for e in here)
        acc = h / len(here) if here else None
        per_list[name] = {"controls": len(here), "right": h, "accuracy": None if acc is None else round(acc, 4),
                          "flagged_below_0_85": acc is not None and acc < CONTROL_FLAG}
    out["control"] = {"pictures": len(ctl), "right": hits, "accuracy": round(hits / len(ctl), 4), "interval_exact": cy.interval(hits, len(ctl)),
                      "per_list": per_list, "flagged_lists": [n for n, v in per_list.items() if v["flagged_below_0_85"]]}
    both = sorted(q for q in second if q in calls)
    out["overlap_agreement"] = {"pictures": len(both), "same_touching": sum(calls[q]["touching"] == second[q]["touching"] for q in both),
                                "same_counts": sum(all(eb.to_int(calls[q][f]) == eb.to_int(second[q][f]) for f in NUMBERS) for q in both)}
    empty = ps.load_mean_empty(pcr.MEAN_EMPTY)
    pix = {}
    for s in SETS:
        px = ps.contact(pcr.load_paths([ent[s][x]["path"] for x in seeds]), empty).numpy().astype(bool)
        b = np.asarray(vec[s]["contact"], bool)
        pix[s] = {"pixel_contact": int(px.sum()), "pixel_yes_blind_no": int((px & ~b).sum()), "pixel_no_blind_yes": int((~px & b).sum())}
    out["pixel_rule_for_reference_deciding_nothing"] = pix
    out["quality_deciding_nothing"] = {"kid_x1000": {n: v["kid_vs_real"] for n, v in quality["sets"].items()},
                                       "automatic_d31_counter": {n: v["automatic_d31_counter"] for n, v in quality["sets"].items()},
                                       "network_calls": {s: quality["compute"][s]["best_of_n_network_calls_per_picture"] for s in SETS}}
    ref = {}
    if G06_BLIND.is_file():
        g = json.loads(G06_BLIND.read_text())["sets"]
        ref = {name: {"counts_right_count_3": v["counts_right_by_count"][K - 1], "contact_count_3": v["contact_by_count"][K - 1]}
               for name, v in g.items()}
    out["full_data_mixed_reference_deciding_nothing"] = {"source": str(G06_BLIND), "blind_on_exp_g06_sheet": ref,
                                                         "note": "D13 and EXP-G-06 were trained with 3-and-3 scenes; their sheet is "
                                                                 "another sheet (mixed)"}
    fc.write_json(out_path, out)
    print(json.dumps({k: out[k] for k in ("sets", "outcome")}, indent=1), flush=True)


def selftest():
    """The outcome on made-up numbers (no data read): each word reached, and the boundaries."""
    def o(cr, ct):
        return {"counts_right": cr, "contact": ct}
    lo, hi = {"counts_right": 0.01, "contact": 0.01}, {"counts_right": 0.2, "contact": 0.2}
    cases = [((211, 200), (200, 200), lo, "composition generalises better"), ((210, 200), (200, 200), lo, "inconclusive"),
             ((211, 200), (200, 200), hi, "inconclusive"), ((200, 211), (200, 200), lo, "composition generalises better"),
             ((211, 194), (200, 200), lo, "inconclusive"), ((211, 195), (200, 200), lo, "composition generalises better"),
             ((189, 200), (200, 200), lo, "against"), ((200, 189), (200, 200), lo, "against"), ((190, 190), (200, 200), lo, "inconclusive"),
             ((240, 185), (200, 200), lo, "against")]
    bad = [(a, b, w, outcome(o(*a), o(*b), p)[0]) for a, b, p, w in cases if outcome(o(*a), o(*b), p)[0] != w]
    seeds_ok = True
    try:
        check_seeds([90000])
        seeds_ok = False
    except SystemExit:
        pass
    print(json.dumps({"cases": len(cases), "wrong": bad, "sealed_seed_refused": seeds_ok}), flush=True)
    if bad or not seeds_ok:
        raise SystemExit(1)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "sample-corr":
        return cmd_sample_corr(argv[1:])
    if argv and argv[0] == "sample-joint":
        return cmd_sample_joint(argv[1:])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)
    for stage in ("quality", "items", "build", "lists", "recheck", "read", "twocount-identity"):
        sub.add_parser(stage).add_argument("--run", required=True)
    p = sub.add_parser("identity")
    p.add_argument("--run", required=True)
    p.add_argument("--a", required=True)
    p.add_argument("--side", choices=("corr", "joint"), required=True)
    p = sub.add_parser("pick")
    p.add_argument("--run", required=True)
    p.add_argument("--side", choices=("corr", "joint"), required=True)
    sub.add_parser("selftest")
    args = ap.parse_args(argv)
    if args.stage == "selftest":
        return selftest()
    {"quality": cmd_quality, "items": cmd_items, "build": cmd_build, "lists": cmd_lists, "recheck": cmd_recheck, "read": cmd_read,
     "twocount-identity": cmd_twocount_identity, "identity": cmd_identity, "pick": cmd_pick}[args.stage](args)


if __name__ == "__main__":
    main()
