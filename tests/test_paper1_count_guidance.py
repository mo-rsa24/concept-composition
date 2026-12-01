"""Paper 1 queue item P1-w: count dropout in training and count guidance in sampling (paper1_interaction.py --count-dropout,
--count-guidance, --count-guidance-steps), both off by default, on stand-in experts.

Runs on the CPU:

  CUDA_VISIBLE_DEVICES= python -m pytest tests/test_paper1_count_guidance.py
"""
import json
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
import numpy as np  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "2-classifier-guidance" / "scripts" / "paper1"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper1_sample as ps  # noqa: E402
import paper1_interaction as pi  # noqa: E402
from test_paper1_interaction import SMALL, _stub_nets, _random_delta, StubEncoder  # noqa: E402
from test_paper1_joint_and_mixed import _two_count_delta  # noqa: E402


def test_count_onehot_is_the_old_one_hot_for_counts_and_zeros_for_no_count():
    c = torch.tensor([1, 2, 3, 2, 1])
    assert torch.equal(pi.count_onehot(c), F.one_hot(c - 1, 3).float())
    assert torch.equal(pi.count_onehot(torch.tensor([0, 2])), torch.tensor([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0]]))
    model, n = _two_count_delta(), 2
    x = torch.randn(n, 3, 64, 64, generator=torch.Generator().manual_seed(3))
    s, d = torch.full((n,), 1.3), [torch.zeros(n, 3, 64, 64)] * 3
    hidden = model.raw(x, s, torch.zeros(n, 2, dtype=torch.long), *d)
    for pair in ([1, 1], [2, 3], [3, 3]):
        assert not torch.equal(hidden, model.raw(x, s, torch.tensor([pair] * n), *d))


@pytest.mark.parametrize("make,blue_k", [(_random_delta, None), (_two_count_delta, None), (_two_count_delta, 3)])
def test_guidance_one_is_the_denoiser_without_guidance_exactly(make, blue_k):
    nets, n, model = _stub_nets(), 3, make()
    x = torch.randn(n, 3, 64, 64, generator=torch.Generator().manual_seed(4)) * 3
    for step in (5, 12, 22):
        s = ps.sigmas("cpu")[step]
        base = pi.interaction_denoiser(nets, model, 2, n, applications=2, blue_k=blue_k)(x, s, step)
        off = pi.interaction_denoiser(nets, model, 2, n, applications=2, blue_k=blue_k, guidance=1.0,
                                      guidance_steps=pi.parse_steps("12-22"))(x, s, step)
        assert torch.equal(base, off)


def test_guidance_mixes_delta_with_and_without_counts_on_the_named_steps_only():
    nets, n, model = _stub_nets(), 2, _two_count_delta()
    x = torch.randn(n, 3, 64, 64, generator=torch.Generator().manual_seed(5)) * 3
    steps = pi.parse_steps("12-22")
    assert steps == set(range(12, 23))
    for step, w in ((12, 2.0), (22, 3.0), (11, 2.0), (23, 2.0)):
        s = ps.sigmas("cpu")[step]
        sv = s.expand(n)
        got = pi.interaction_denoiser(nets, model, 2, n, blue_k=1, guidance=w, guidance_steps=steps)(x, s, step)
        d_r, d_b, d_e = nets[0](x, sv, ps.one_hot(2, n)), nets[1](x, sv, ps.one_hot(1, n)), nets[2](x, sv, None)
        cond = model(x, sv, torch.tensor([[2, 1]] * n), d_r, d_b, d_e)
        free = model(x, sv, torch.zeros(n, 2, dtype=torch.long), d_r, d_b, d_e)
        delta = free + w * (cond - free) if step in steps else cond
        assert torch.equal(got, (d_r + d_b - d_e).float() + delta)
    s = ps.sigmas("cpu")[15]
    zero_w = pi.interaction_denoiser(nets, model, 2, n, guidance=0.0, guidance_steps=steps)(x, s, 15)
    sv = s.expand(n)
    d_r, d_b, d_e = nets[0](x, sv, ps.one_hot(2, n)), nets[1](x, sv, ps.one_hot(2, n)), nets[2](x, sv, None)
    assert torch.allclose(zero_w, (d_r + d_b - d_e).float() + model(x, sv, torch.zeros(n, 2, dtype=torch.long), d_r, d_b, d_e))


def _pack(pos):
    rng = np.random.default_rng(2)
    for i, sub in enumerate(["count-1"] * 6 + ["count-2"] * 6 + ["count-1-2"] * 5 + ["count-3-1"] * 5):
        (pos / sub).mkdir(parents=True, exist_ok=True)
        Image.fromarray(rng.integers(0, 255, (64, 64, 3), dtype=np.uint8), "RGB").save(pos / sub / f"{100 + i:06d}.png")


def test_dropout_hides_counts_from_delta_only_and_zero_changes_no_weight(tmp_path, monkeypatch):
    nets = _stub_nets()
    monkeypatch.setattr(ps, "load_three", lambda args: (nets, StubEncoder()))
    pos = tmp_path / "pack"
    _pack(pos)
    told, experts = [], []
    real_model_forward, real_guesses = pi.InteractionNet.forward, pi.expert_guesses
    monkeypatch.setattr(pi.InteractionNet, "forward",
                        lambda self, x, s, c, *d: (told.append(c.clone()), real_model_forward(self, x, s, c, *d))[1])
    monkeypatch.setattr(pi, "expert_guesses",
                        lambda n_, xt, s, lr, lb=None: (experts.append((lr.sum(1).tolist(), lb.sum(1).tolist())), real_guesses(n_, xt, s, lr, lb))[1])
    common = ["--positives", str(pos), "--updates", "6", "--batch", "8", "--width", str(SMALL), "--val-every", "3",
              "--two-count", "--no-wandb", "--eval-every", "0"]
    pi.main(["train", "--run", "plain", "--root", str(tmp_path), *common])
    pi.main(["train", "--run", "zero", "--root", str(tmp_path), *common, "--count-dropout", "0"])
    a = torch.load(tmp_path / "plain" / "interaction.pt")
    b = torch.load(tmp_path / "zero" / "interaction.pt")
    assert all(torch.equal(a["delta"][k], b["delta"][k]) for k in a["delta"]) and a["update"] == b["update"]
    told.clear()
    experts.clear()
    pi.main(["train", "--run", "drop", "--root", str(tmp_path), *common, "--count-dropout", "0.5"])
    out = json.loads((tmp_path / "drop" / "train.json").read_text())
    assert out["settings"]["count_dropout"] == 0.5 and out["count_drawn_examples"] == 48
    assert 0 < out["count_hidden_examples"] < 48
    rows = torch.cat([c for c in told if c.dim() == 2 and len(c) == 8])                 # the training batches
    hidden = (rows == 0).all(1)
    assert int(hidden.sum()) == out["count_hidden_examples"] and ((rows == 0).any(1) == hidden).all()   # both counts together
    assert experts and all(set(r) == {1.0} and set(b) == {1.0} for r, b in experts)      # experts always told a real count
    _, record = pi.load_interaction(tmp_path / "drop" / "interaction.pt")
    assert record["settings"]["count_dropout"] == 0.5
    seeds = ["--seeds", "20000-20001", "--counts", "2"]
    with pytest.raises(SystemExit):                                                      # guidance needs a dropout checkpoint
        pi.main(["sample", "--run", "g0", "--root", str(tmp_path), "--checkpoint", str(tmp_path / "plain" / "interaction.pt"),
                 "--count-guidance", "2", *seeds])
