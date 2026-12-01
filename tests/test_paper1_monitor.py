"""Paper 1 Method A's in-training evaluation (2-classifier-guidance/scripts/paper1/paper1_monitor.py, train --eval-every), on stand-in
experts on the CPU: the training run's weights are the same with the evaluation on and off, and the evaluation's in-process read
equals paper1_count_read.py read on the pictures paper1_interaction.py sample writes.

  python -m pytest tests/test_paper1_monitor.py
"""
import json
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("scipy")
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "2-classifier-guidance" / "scripts" / "paper1"))
import paper1_sample as ps  # noqa: E402
import paper1_interaction as pi  # noqa: E402
import paper1_count_read as pcr  # noqa: E402
import paper1_monitor as pm  # noqa: E402
from test_paper1_interaction import SMALL, StubEncoder, _positives, _random_delta, _seed_noise, _stub_nets  # noqa: E402


@pytest.fixture
def world(tmp_path, monkeypatch):
    """Stand-in experts, a split with 4 tuning touching seeds per count, lone red and blue folders and a mean empty scene."""
    nets = _stub_nets()
    monkeypatch.setattr(ps, "load_three", lambda args: (nets, StubEncoder()))
    monkeypatch.setattr(ps, "unit_noise", _seed_noise)
    seeds = {k: [100 * k + i for i in range(4)] for k in ps.COUNTS}
    split = {s: {f"count-{k}": {"touching": seeds[k] if s == "tuning" else [9000 + k], "apart": []} for k in ps.COUNTS}
             for s in ("evaluation", "tuning", "check")}
    (tmp_path / "split.json").write_text(json.dumps(split))
    empty = np.full((64, 64, 3), 0.5, np.float32)
    torch.save(torch.from_numpy(empty), tmp_path / "mean-empty.pt")
    for colour, value in (("red", (200, 30, 30)), ("blue", (30, 30, 200))):
        for k in ps.COUNTS:
            d = tmp_path / f"lone-{colour}" / f"count-{k}"
            d.mkdir(parents=True)
            for s in seeds[k]:
                img = np.full((64, 64, 3), 128, np.uint8)
                img[20:30, 20 + (0 if colour == "red" else 9):30 + (0 if colour == "red" else 9)] = value
                Image.fromarray(img, "RGB").save(d / f"{s:06d}.png")
    monkeypatch.setattr(pcr, "LONE_RED", tmp_path / "lone-red")
    monkeypatch.setattr(pcr, "LONE_BLUE", tmp_path / "lone-blue")
    monkeypatch.setattr(pm, "REFERENCE_DIR", tmp_path / "reference")
    return {"root": tmp_path, "seeds": seeds, "split": tmp_path / "split.json", "empty": tmp_path / "mean-empty.pt"}


def _train(world, run, extra):
    pos = _positives(world["root"] / "pack" / "k20-s1")
    pi.main(["train", "--run", run, "--root", str(world["root"]), "--positives", str(pos), "--updates", "6", "--batch", "4",
             "--width", str(SMALL), "--val-every", "3", "--no-wandb"] + extra)
    return torch.load(world["root"] / run / "interaction.pt")["delta"], json.loads((world["root"] / run / "train.json").read_text())


def test_eval_is_off_by_default_and_on_changes_no_weight(world, monkeypatch):
    off, off_json = _train(world, "off", [])
    ckpt = world["root"] / "cand.pt"
    pi.save_checkpoint(ckpt, _random_delta(), {"note": "stand-in candidate"}, 5, 0.1)
    monkeypatch.setattr(pcr, "MEAN_EMPTY", world["empty"])
    on, on_json = _train(world, "on", ["--eval-every", "3", "--eval-seeds", "12", "--eval-split", str(world["split"]),
                                       "--eval-reference", str(ckpt)])
    assert "monitor" not in off_json and "monitor" in on_json
    assert off.keys() == on.keys() and all(torch.equal(off[k], on[k]) for k in off)
    assert off_json["loss_curve"] == on_json["loss_curve"] and off_json["validation_curve"] == on_json["validation_curve"]
    lines = [json.loads(x) for x in (world["root"] / "on" / "monitor" / "monitor.jsonl").read_text().splitlines()]
    assert [x["update"] for x in lines] == [0, 3, 6] and all(x["seeds"] == 12 for x in lines)
    assert sorted(p.name for p in (world["root"] / "on" / "monitor").glob("u*.png")) == ["u000000.png", "u000003.png", "u000006.png"]
    assert on_json["monitor"]["evaluations"] == 3 and on_json["monitor"]["reference"]["pooled"]["seeds"] == 12
    assert len(list((world["root"] / "reference").glob("*.json"))) == 1


def test_in_process_read_equals_the_read_of_saved_pictures(world, monkeypatch):
    ckpt = world["root"] / "cand.pt"
    pi.save_checkpoint(ckpt, _random_delta(), {"note": "stand-in"}, 5, 0.1)
    nets, encoder = ps.load_three(None)
    mon = pm.MethodAMonitor(nets, encoder, world["root"] / "m", seeds=12, split=world["split"], mean_empty=world["empty"],
                            reference="none")
    model, _ = pi.load_interaction(ckpt)
    rows = mon.read(mon.draw(model))
    pi.main(["sample", "--run", "rows", "--root", str(world["root"]), "--checkpoint", str(ckpt), "--delta-applications", "2",
             "--split", str(world["split"]), "--set", "tuning", "--side", "touching", "--limit", "4"])
    pcr.main(["read", "--run", "read", "--root", str(world["root"]), "--mean-empty", str(world["empty"]), "--folders", "rows",
              "--split", str(world["split"]), "--set", "tuning", "--side", "touching", "--limit", "4"])
    saved = json.loads((world["root"] / "read" / "count-read.json").read_text())["rows"]["per_count"]
    for k in ps.COUNTS:
        mine = [{x: r[x] for x in saved[f"count-{k}"]["per_seed"][0]} for r in rows if r["asked_count"] == k]
        assert mine == saved[f"count-{k}"]["per_seed"]


def test_notes_say_what_is_wrong():
    base = {"red_count": 2, "blue_count": 2, "contact": True, "mostly_purple": False}
    assert pm.note_of(base, 2) == "right"
    assert pm.note_of(dict(base, red_count=1), 2) == "red 1 of 2 (merged or dropped)"
    assert pm.note_of(dict(base, blue_count=3, contact=False, mostly_purple=True), 2) == "blue 3 of 2 (extra); not touching; purple"


def test_two_count_training_with_the_monitor_tells_delta_both_counts_and_changes_no_weight(world, monkeypatch):
    """P1-s and P1-w (train --two-count): the monitor samples a two-count delta told (k, k) for asked count k, and the trained weights
    are the same with the evaluation on and off."""
    pos = world["root"] / "pack2"
    rng = np.random.default_rng(1)
    for i, sub in enumerate(["count-1"] * 6 + ["count-2"] * 6 + ["count-1-2"] * 5 + ["count-3-1"] * 5):
        (pos / sub).mkdir(parents=True, exist_ok=True)
        Image.fromarray(rng.integers(0, 255, (64, 64, 3), dtype=np.uint8), "RGB").save(pos / sub / f"{100 + i:06d}.png")
    monkeypatch.setattr(pcr, "MEAN_EMPTY", world["empty"])
    told = []
    real = pi.InteractionNet.raw

    def spy(self, x, sigma, count, *rest):
        if not self.training:
            told.append(count.detach().cpu().clone())
        return real(self, x, sigma, count, *rest)
    monkeypatch.setattr(pi.InteractionNet, "raw", spy)

    def train(run, extra):
        pi.main(["train", "--run", run, "--root", str(world["root"]), "--positives", str(pos), "--updates", "4", "--batch", "4",
                 "--width", str(SMALL), "--val-every", "2", "--two-count", "--count-dropout", "0.12", "--no-wandb"] + extra)
        return torch.load(world["root"] / run / "interaction.pt")["delta"]
    off = train("two-off", [])
    told.clear()
    on = train("two-on", ["--eval-every", "2", "--eval-seeds", "12", "--eval-split", str(world["split"]), "--eval-reference", "none"])
    assert off.keys() == on.keys() and all(torch.equal(off[k], on[k]) for k in off)
    drawn = [c for c in told if c.dim() == 2 and c.shape[0] == 4]                   # the monitor's batches: 4 seeds per count
    assert drawn and all(bool((c[:, 0] == c[:, 1]).all()) and int(c[0, 0]) in ps.COUNTS for c in drawn)
    assert {int(c[0, 0]) for c in drawn} == set(ps.COUNTS)
    lines = (world["root"] / "two-on" / "monitor" / "monitor.jsonl").read_text().splitlines()
    assert [json.loads(x)["update"] for x in lines] == [0, 2, 4]
