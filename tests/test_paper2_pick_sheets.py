"""Paper 2's pick sheets for the preference route: two pictures a page, blind, and the settling of picks.

    python3 -m pytest tests/test_paper2_pick_sheets.py -q

Needs only Pillow; the latents are stand-in files, since build and settle never open them.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import pytest
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "2-classifier-guidance/scripts/paper2"))

import paper2_pick_sheets as picks  # noqa: E402

PAIRS = [("cheetah", "cougar"), ("duck", "goose"), ("bear", "heron")]


def make_draw(tmp_path, seeds=(15001, 15002, 15003, 15004)):
    """paper2_identity_lock.py draw's layout with --steps 6 --branches 2 --save-latents."""
    draw = tmp_path / "pilot" / "draw"
    for i, (a, b) in enumerate(PAIRS):
        for seed in seeds:
            folder = draw / f"a_{a}__x__a_{b}" / f"seed-{seed}"
            folder.mkdir(parents=True)
            pictures = []
            for br in (0, 1):
                png = folder / f"step-06-branch-{br}.png"
                Image.new("RGB", (1024, 1024), (40 * i, 100 * br, seed % 255)).save(png)
                pt = png.with_suffix(".pt")
                pt.write_bytes(b"latent")
                pictures.append({"picture": str(png), "latent": str(pt), "step": 6, "branch": br,
                                 "branch_seed": 100 * seed + 12 + br})
            (folder / "draw.json").write_text(json.dumps({"a": a, "b": b, "pair": f"{a}|{b}", "seed": seed,
                                                          "pictures": pictures}))
    return draw


def build(tmp_path, seed=2901):
    draw = make_draw(tmp_path)
    out = tmp_path / "pilot" / "picks-sheet"
    picks.main(["build", "--draw", str(draw), "--seed", str(seed), "--out", str(out)])
    return out


def test_build_writes_one_page_per_pair_and_seed_and_the_check_passes(tmp_path):
    out = build(tmp_path)
    key = json.loads((out / "key" / "key.json").read_text())
    assert len(key["pages"]) == 12
    assert len(list((out / "sheet" / "pages").glob("*.png"))) == 12
    assert len(list((out / "sheet" / "images").glob("*.png"))) == 24
    with Image.open(next((out / "sheet" / "pages").glob("*.png"))) as im:
        assert im.size == (picks.PAGE_W, picks.PAGE_H)
    overlap = (out / "overlap.txt").read_text().split()
    assert len(overlap) == round(0.2 * 12) and set(overlap) <= set(key["pages"])
    assert not (out / "sheet" / "overlap.txt").exists() and not (out / "sheet" / "key.json").exists()
    assert picks.main(["check", "--out", str(out)]) == 0


def test_sides_are_a_coin_and_each_side_keeps_its_own_latent(tmp_path):
    out = build(tmp_path)
    key = json.loads((out / "key" / "key.json").read_text())
    lefts = [e["left"]["branch"] for e in key["pages"].values()]
    assert 0 in lefts and 1 in lefts
    for e in key["pages"].values():
        for side in ("left", "right"):
            assert Path(e[side]["latent"]).with_suffix(".png") == Path(e[side]["picture_path"])


def test_check_finds_a_leaked_pair_or_seed(tmp_path):
    out = build(tmp_path)
    (out / "sheet" / "notes.txt").write_text("seed 15003")
    assert picks.main(["check", "--out", str(out)]) == 1
    (out / "sheet" / "notes.txt").write_text("cheetah|cougar")
    assert picks.main(["check", "--out", str(out)]) == 1
    (out / "sheet" / "notes.txt").unlink()
    (out / "sheet" / "rules.txt").write_text("other rules")
    assert picks.main(["check", "--out", str(out)]) == 1


def test_build_stops_without_latents(tmp_path):
    draw = make_draw(tmp_path)
    f = next(draw.glob("*/seed-*/draw.json"))
    r = json.loads(f.read_text())
    del r["pictures"][0]["latent"]
    f.write_text(json.dumps(r))
    with pytest.raises(SystemExit, match="save-latents"):
        picks.main(["build", "--draw", str(draw), "--seed", "1", "--out", str(tmp_path / "s")])


def write_picks(path, picks_by_name):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["name", "pick", "note"])
        w.writerows([(n, p, "") for n, p in picks_by_name.items()])


def test_settle_keeps_the_first_reviewer_turns_opposite_overlap_picks_into_ties_and_maps_latents(tmp_path):
    out = build(tmp_path)
    key = json.loads((out / "key" / "key.json").read_text())
    names = sorted(key["pages"])
    overlap = key["overlap"]
    first = {n: ("left" if i % 3 == 0 else "right" if i % 3 == 1 else "tie") for i, n in enumerate(names)}
    second = {n: ("right" if first[n] == "left" else "left" if first[n] == "right" else "tie") for n in overlap}
    write_picks(tmp_path / "first.csv", first)
    write_picks(tmp_path / "second.csv", second)
    rep = picks.settle(argparse.Namespace(
        out=out, picks=tmp_path / "first.csv", second=tmp_path / "second.csv", prefs_out=None))
    opposite = sum(first[n] != "tie" for n in overlap)
    assert rep["overlap"]["opposite"] == opposite and rep["overlap"]["pages"] == len(overlap)
    expected = sum(first[n] != "tie" for n in names) - opposite
    assert rep["non_tie"] == expected
    assert rep["informative"] == (expected / len(names) >= picks.PILOT_NON_TIE_MIN)
    lines = [json.loads(x) for x in (out / "picks" / "preferences.jsonl").read_text().splitlines()]
    assert len(lines) == expected
    for ln in lines:
        e = key["pages"][ln["page"]]
        side = first[ln["page"]]
        assert ln["winner"] == e[side]["latent"] and ln["loser"] != ln["winner"]


def test_settle_refuses_a_missing_page_and_an_unknown_pick(tmp_path):
    out = build(tmp_path)
    names = sorted(json.loads((out / "key" / "key.json").read_text())["pages"])
    write_picks(tmp_path / "short.csv", {n: "left" for n in names[:-1]})
    with pytest.raises(SystemExit, match="no pick"):
        picks.main(["settle", "--out", str(out), "--picks", str(tmp_path / "short.csv")])
    write_picks(tmp_path / "bad.csv", {**{n: "left" for n in names}, names[0]: "both"})
    with pytest.raises(SystemExit, match="picks are"):
        picks.main(["settle", "--out", str(out), "--picks", str(tmp_path / "bad.csv")])
