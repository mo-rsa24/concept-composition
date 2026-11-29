#!/usr/bin/env python3
"""VQAScore and atomic yes-or-no questions as a judge of "two clear", read against the settled blind calls.

The model is CLIP-FlanT5-XL (Lin et al. 2024, arXiv 2404.01291; weights zhiqiulin/clip-flant5-xl), run through the
authors' own model code from the t2v_metrics wheel (version 3.0), unpacked at T2V_SRC. Only the CLIP-FlanT5 files are
imported: the package's __init__ pulls in every other judge it ships and their dependencies, so its three package
levels are stood in by empty modules pointing at the real folders. A score is the model's probability of the answer
"Yes" after the question, exactly as the package computes it (the exp of minus the answer's mean cross-entropy).

Five questions per picture, a and b being the two asked species with their article:

    vqa     'Does this figure show "a {a} and a {b}"? Please answer yes or no.'   (the package's own template)
    has_a   'Is there a {a}? Please answer yes or no.'
    has_b   'Is there a {b}? Please answer yes or no.'
    two     'Are there two separate animals? Please answer yes or no.'
    mix     'Is any animal a mix of a {a} and a {b}? Please answer yes or no.'

The combined two-clear score, fixed before any picture was scored:

    atoms = P(has_a) * P(has_b) * P(two) * (1 - P(mix))

a soft "and" of the four atoms (Soft-TIFA's idea: score each primitive softly, then combine). A threshold on it
gives two clear or not.

The bar, fixed before any score (VQA_AGREE_MIN): a judge can steer identity if, with its threshold chosen on the 192
choosing pictures (the 96 pick-sheet pictures and 96 labelled-set pictures from the labelled set's choosing pairs,
neither on any test pair), its two-clear-or-not call agrees with the settled blind call on at least 200 of the 240
test pictures. The threshold maximises agreement on the 192 (a tie goes to the lower threshold).

    python3 paper2_vqascore.py lists --out <paper2-vqascore>              # choosing.csv and test.csv, settled kinds
    python  paper2_vqascore.py score --list <paper2-vqascore>/test.csv --out <paper2-vqascore>/scores-test.jsonl
    python  paper2_vqascore.py grad --list <paper2-vqascore>/test.csv --out <paper2-vqascore>/grad.json
    python3 paper2_vqascore.py read --dir <paper2-vqascore>              # read.json and read.txt

`grad` asks whether a gradient reaches the picture's pixels: the package wraps the CLIP image tower in no_grad, so it
is unwrapped here, P("Yes") is computed with the input pixels requiring a gradient, and the gradient's size is
reported, with the seconds a backward pass costs.
"""
from __future__ import annotations

import argparse
import csv
import importlib
import json
import os
import random
import sys
import time
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

T2V_SRC = Path("/datasets/mmolefe/repos/t2v_metrics-dl/src")
MODEL_NAME = "clip-flant5-xl"
P2 = Path("/datasets/mmolefe/poe_repair_min/paper2")
TEST_KEY = P2 / "paper2-first-identity-test/blind/key/key.json"
PICK_KEY = P2 / "paper2-first-identity-pick/blind/key/key.json"
LABELLED = P2 / "paper2-label-set/labelled-set.csv"
CALLS = HERE.parent.parent / "data/paper2/first-result"
LABELLED_CHOOSING_N = 96         # labelled-set pictures added to the 96 pick-sheet pictures: 192 to choose on
LABELLED_RULES = "4"             # only pictures called under rubric version 4, the version the test sheet used
LABELLED_SEED = 0

# The bar (fixed 2026-11-29, before any score)
VQA_AGREE_MIN = 200
TEST_PICTURES = 240

QUESTIONS = {
    "vqa": 'Does this figure show "{ab}"? Please answer yes or no.',
    "has_a": "Is there {a}? Please answer yes or no.",
    "has_b": "Is there {b}? Please answer yes or no.",
    "two": "Are there two separate animals? Please answer yes or no.",
    "mix": "Is any animal a mix of {a} and {b}? Please answer yes or no.",
}


def atoms_score(s: dict) -> float:
    return s["has_a"] * s["has_b"] * s["two"] * (1.0 - s["mix"])


# ---------------------------------------------------------------- the lists

def lists(a: argparse.Namespace) -> None:
    """choosing.csv (192) and test.csv (240): picture, a, b, pair, set, kind (the settled blind kind)."""
    from paper2_first_read import load_settled
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    test, _ = load_settled(TEST_KEY, [CALLS / "calls-1.csv", CALLS / "calls-2.csv"], CALLS / "calls-3.csv", out)
    pick, _ = load_settled(PICK_KEY, [CALLS / "pick-calls-1.csv", CALLS / "pick-calls-2.csv"],
                           CALLS / "pick-calls-3.csv", out)
    test_rows = [{"picture": e["picture_path"], "a": e["a"], "b": e["b"], "pair": e["pair"], "set": "test",
                  "kind": e["kind"]} for e in test.values()]
    test_pairs = {r["pair"] for r in test_rows}
    choosing = [{"picture": e["picture_path"], "a": e["a"], "b": e["b"], "pair": e["pair"], "set": "pick",
                 "kind": e["kind"]} for e in pick.values()]
    with open(LABELLED, newline="") as f:
        lab = [r for r in csv.DictReader(f) if r["part"] == "choosing" and r["rules_version"] == LABELLED_RULES
               and r["kind"] and f"{r['a']}|{r['b']}" not in test_pairs]
    lab.sort(key=lambda r: r["picture"])
    random.Random(LABELLED_SEED).shuffle(lab)
    choosing += [{"picture": r["picture"], "a": r["a"], "b": r["b"], "pair": f"{r['a']}|{r['b']}", "set": "labelled",
                  "kind": r["kind"]} for r in lab[:LABELLED_CHOOSING_N]]
    if {r["pair"] for r in choosing} & test_pairs:
        raise SystemExit("a choosing picture sits on a test pair")
    if {r["picture"] for r in choosing} & {r["picture"] for r in test_rows}:
        raise SystemExit("a choosing picture is a test picture")
    for name, rows in (("choosing", choosing), ("test", test_rows)):
        with open(out / f"{name}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"{name}: {len(rows)} pictures, {sum(r['kind'] == 'two_clear' for r in rows)} two clear")


# ---------------------------------------------------------------- the model

def load_model(device: str):
    """CLIP-FlanT5-XL through the package's own CLIPT5Model, without running the package's __init__."""
    root = T2V_SRC / "t2v_metrics"
    for name, folder in (("t2v_metrics", root), ("t2v_metrics.models", root / "models"),
                         ("t2v_metrics.models.vqascore_models", root / "models/vqascore_models")):
        m = types.ModuleType(name)
        m.__path__ = [str(folder)]
        sys.modules[name] = m
    mod = importlib.import_module("t2v_metrics.models.vqascore_models.clip_t5_model")
    hub = os.path.join(os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")), "hub")
    return mod, mod.CLIPT5Model(model_name=MODEL_NAME, device=device, cache_dir=hub)


def with_article(s: str) -> str:
    from paper2_common import with_article as w
    return w(s)


def questions_for(a: str, b: str) -> dict[str, str]:
    aa, bb = with_article(a), with_article(b)
    return {k: q.format(ab=f"{aa} and {bb}", a=aa, b=bb) for k, q in QUESTIONS.items()}


def read_list(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def score(a: argparse.Namespace) -> None:
    """Every picture of the list against the five questions; one JSON line per picture, resumable."""
    import torch
    _, model = load_model(a.device)
    out = Path(a.out)
    done = set()
    if out.exists():
        done = {json.loads(ln)["picture"] for ln in out.read_text().splitlines() if ln.strip()}
    rows = [r for r in read_list(a.list) if r["picture"] not in done]
    print(f"{len(rows)} pictures to score ({len(done)} already in {out})", flush=True)
    with open(out, "a") as f:
        for r in rows:
            qs = questions_for(r["a"], r["b"])
            torch.cuda.synchronize()
            t0 = time.time()
            # the package formats question_template with the text; passing each whole question as the text keeps its
            # own wording exactly
            p = model.forward([r["picture"]] * len(qs), list(qs.values()), question_template="{}",
                              answer_template="Yes")
            torch.cuda.synchronize()
            s = {k: float(v) for k, v in zip(qs, p.tolist())}
            rec = {**r, "scores": s, "atoms": atoms_score(s), "seconds": round(time.time() - t0, 3)}
            f.write(json.dumps(rec) + "\n")
            f.flush()
            print(f"{Path(r['picture']).parent.name}/{Path(r['picture']).name}: vqa {s['vqa']:.3f} atoms "
                  f"{rec['atoms']:.3f} kind {r['kind']} ({rec['seconds']} s)", flush=True)


def grad(a: argparse.Namespace) -> None:
    """Does a gradient reach the pixels? P(Yes) for the joint prompt on the list's first picture, pixels requiring grad."""
    import torch
    mod, model = load_model(a.device)
    tower = model.model.get_vision_tower()
    fwd = type(tower).forward
    type(tower).forward = getattr(fwd, "__wrapped__", fwd)          # drop the package's no_grad on the image tower
    r = read_list(a.list)[0]
    q = questions_for(r["a"], r["b"])["vqa"]
    pixels = model.load_images([r["picture"]]).float().requires_grad_(True)
    tok = model.tokenizer
    from t2v_metrics.constants import IGNORE_INDEX
    qs = mod.format_question(q, conversation_style=model.conversational_style)
    ids = mod.t5_tokenizer_image_token(qs, tok, return_tensors="pt").unsqueeze(0).to(a.device)
    lab = mod.t5_tokenizer_image_token("Yes", tok, return_tensors="pt").unsqueeze(0).to(a.device)
    model.model.requires_grad_(False)
    torch.cuda.synchronize()
    t0 = time.time()
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        o = model.model(input_ids=ids, attention_mask=ids.ne(tok.pad_token_id), labels=lab,
                        decoder_attention_mask=lab.ne(IGNORE_INDEX), images=pixels.to(torch.bfloat16),
                        return_dict=True)
        logp = -torch.nn.functional.cross_entropy(o.logits[0].float(), lab[0])
    p = logp.exp()
    p.backward()
    torch.cuda.synchronize()
    secs = time.time() - t0
    g = pixels.grad
    res = {"picture": r["picture"], "question": q, "p_yes": float(p), "grad_is_none": g is None,
           "grad_norm": None if g is None else float(g.norm()), "grad_abs_max": None if g is None else float(g.abs().max()),
           "grad_nonzero_share": None if g is None else float((g != 0).float().mean()),
           "seconds_forward_and_backward": round(secs, 3), "peak_memory_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
           "note": "pixels are the CLIP-preprocessed 336 by 336 input (after the pad to square and the resize); a "
                   "reward through it needs that resize done in torch, which the package does in PIL"}
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


# ---------------------------------------------------------------- the read

def auc(pos: list[float], neg: list[float]) -> float:
    """Probability a random two-clear picture scores above a random other one (ties count a half)."""
    if not pos or not neg:
        return float("nan")
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def best_threshold(scores: list[float], truth: list[bool]) -> tuple[float, int]:
    cands = sorted(set(scores))
    cands = [cands[0] - 1e-9] + [(x + y) / 2 for x, y in zip(cands, cands[1:])] + [cands[-1] + 1e-9]
    best = (cands[0], -1)
    for t in cands:
        agree = sum((s > t) == y for s, y in zip(scores, truth))
        if agree > best[1]:
            best = (t, agree)
    return best


def read(a: argparse.Namespace) -> dict:
    d = Path(a.dir)
    sets = {}
    for name in ("choosing", "test"):
        sets[name] = [json.loads(ln) for ln in (d / f"scores-{name}.jsonl").read_text().splitlines() if ln.strip()]
    if len(sets["test"]) != TEST_PICTURES:
        raise SystemExit(f"{len(sets['test'])} test pictures scored, not {TEST_PICTURES}")
    res = {"bar": f"agreement with the settled blind two-clear-or-not call on at least {VQA_AGREE_MIN} of {TEST_PICTURES}",
           "combined": "atoms = P(has_a) * P(has_b) * P(two) * (1 - P(mix))", "judges": {}}
    get = {"vqa": lambda r: r["scores"]["vqa"], "atoms": lambda r: r["atoms"],
           **{k: (lambda r, k=k: r["scores"][k] if k != "mix" else 1 - r["scores"]["mix"])
              for k in ("has_a", "has_b", "two", "mix")}}
    for judge, f in get.items():
        cs, ct = [f(r) for r in sets["choosing"]], [r["kind"] == "two_clear" for r in sets["choosing"]]
        t, agree_c = best_threshold(cs, ct)
        ts = [f(r) for r in sets["test"]]
        tt = [r["kind"] == "two_clear" for r in sets["test"]]
        agree = sum((s > t) == y for s, y in zip(ts, tt))
        conf = {}
        for r, s in zip(sets["test"], ts):
            c = conf.setdefault(r["kind"], {"n": 0, "called_two_clear": 0})
            c["n"] += 1
            c["called_two_clear"] += int(s > t)
        res["judges"][judge] = {
            "threshold": round(t, 6), "choosing_agree": f"{agree_c} of {len(cs)}",
            "test_agree": agree, "test_of": len(ts), "meets_bar": agree >= VQA_AGREE_MIN,
            "test_auc": round(auc([s for s, y in zip(ts, tt) if y], [s for s, y in zip(ts, tt) if not y]), 4),
            "choosing_auc": round(auc([s for s, y in zip(cs, ct) if y], [s for s, y in zip(cs, ct) if not y]), 4),
            "per_kind": conf,
            "always_not_two_clear": sum(not y for y in tt)}
    secs = [r["seconds"] for s in sets.values() for r in s]
    res["seconds_per_picture_five_questions"] = round(sum(secs) / len(secs), 3)
    if (d / "grad.json").exists():
        res["grad"] = json.loads((d / "grad.json").read_text())
    (d / "read.json").write_text(json.dumps(res, indent=1))
    lines = [res["bar"], res["combined"], ""]
    for j, v in res["judges"].items():
        lines.append(f"{j:6s} threshold {v['threshold']:.4f} (choosing {v['choosing_agree']}); test {v['test_agree']} of "
                     f"{v['test_of']} -> {'MEETS' if v['meets_bar'] else 'below'} the bar; AUC test {v['test_auc']}, "
                     f"choosing {v['choosing_auc']}")
        lines.append("        called two clear, by settled kind: " + ", ".join(
            f"{k} {c['called_two_clear']}/{c['n']}" for k, c in sorted(v["per_kind"].items())))
    lines.append(f"\ncalling every test picture not two clear agrees on {res['judges']['vqa']['always_not_two_clear']}")
    lines.append(f"seconds per picture (five questions): {res['seconds_per_picture_five_questions']}")
    (d / "read.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    l_ = sub.add_parser("lists")
    l_.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("score")
    s.add_argument("--list", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--device", default="cuda")
    g = sub.add_parser("grad")
    g.add_argument("--list", type=Path, required=True)
    g.add_argument("--out", type=Path, required=True)
    g.add_argument("--device", default="cuda")
    r = sub.add_parser("read")
    r.add_argument("--dir", type=Path, required=True)
    a = ap.parse_args(argv)
    return {"lists": lists, "score": score, "grad": grad, "read": read}[a.cmd](a)


if __name__ == "__main__":
    main()
