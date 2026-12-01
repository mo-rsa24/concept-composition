"""Paper 1 queue item P1-z: paper1_interaction.py train --delta-inputs {experts,sum,none}, on stand-in experts.

"experts" (the default) is Method A; "sum" reads the plain sum as one picture in place of the three expert guesses; "none" reads no
expert and is the whole denoiser, c_skip x + c_out F. Needs torch, so it runs on the cluster or with a CPU build of torch.

  CUDA_VISIBLE_DEVICES= python -m pytest tests/test_paper1_delta_inputs.py
"""
import json
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "2-classifier-guidance" / "scripts" / "paper1"))
import paper1_sample as ps  # noqa: E402
import paper1_interaction as pi  # noqa: E402
from test_paper1_interaction import SMALL, StubEncoder, _positives, _seed_noise, _stub_nets  # noqa: E402


def _random(inputs, width=SMALL, seed=0):
    torch.manual_seed(seed)
    model = pi.InteractionNet(width, inputs=inputs)
    for p in model.parameters():
        torch.nn.init.normal_(p, std=0.05)
    return model.eval()


def _refusing_nets():
    """Experts that fail when called, to show the "none" control never calls them."""
    def net(x, s, labels):
        raise AssertionError("an expert was called")
    return [net, net, net]


@pytest.fixture
def stub_models(monkeypatch):
    nets = _stub_nets()
    monkeypatch.setattr(ps, "load_three", lambda args: (nets, StubEncoder()))
    monkeypatch.setattr(ps, "unit_noise", _seed_noise)
    return nets


def test_weight_counts_at_width_192_differ_only_in_the_first_convolution():
    counts = {i: pi.weight_count(pi.InteractionNet(192, inputs=i)) for i in pi.DELTA_INPUTS}
    print(json.dumps(counts))
    assert counts == {"experts": 9_935_939, "sum": 9_935_939 - 6 * 9 * 192, "none": 9_935_939 - 9 * 9 * 192}
    assert counts["sum"] == 9_925_571 and counts["none"] == 9_920_387


def test_the_default_is_method_a_with_the_same_starting_weights():
    torch.manual_seed(3)
    a = pi.InteractionNet(SMALL).state_dict()
    torch.manual_seed(3)
    b = pi.InteractionNet(SMALL, inputs="experts").state_dict()
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
    assert a["conv_in.weight"].shape[1] == 12
    with pytest.raises(ValueError):
        pi.InteractionNet(SMALL, inputs="both")


def test_sum_reads_only_the_plain_sum_and_starts_as_the_plain_sum():
    nets, n = _stub_nets(), 3
    g = torch.Generator().manual_seed(1)
    x = torch.randn(n, 3, 64, 64, generator=g) * 3
    s, c = torch.full((n,), 1.5), torch.tensor([1, 2, 3])
    d_r, d_b, d_e = (torch.randn(n, 3, 64, 64, generator=g) for _ in range(3))
    shift = torch.randn(n, 3, 64, 64, generator=g)
    model = _random("sum")
    with torch.no_grad():   # the same plain sum from different guesses gives the same correction
        assert torch.allclose(model(x, s, c, d_r, d_b, d_e), model(x, s, c, d_r + shift, d_b - shift, d_e), atol=1e-5)
        assert not torch.allclose(model(x, s, c, d_r, d_b, d_e), model(x, s, c, d_r + shift, d_b, d_e), atol=1e-3)
    plain = ps.plainsum_denoiser(nets, ps.one_hot(2, n), ps.one_hot(2, n))
    fresh = pi.interaction_denoiser(nets, pi.InteractionNet(SMALL, inputs="sum").eval(), 2, n)
    sig = ps.sigmas("cpu")[10]
    assert torch.equal(fresh(x, sig, 10), plain(x, sig, 10))


def test_none_is_the_whole_denoiser_with_edm2_preconditioning_and_never_calls_an_expert():
    n = 2
    g = torch.Generator().manual_seed(2)
    x = torch.randn(n, 3, 64, 64, generator=g) * 4
    sig = ps.sigmas("cpu")[5]
    fresh = pi.interaction_denoiser(_refusing_nets(), pi.InteractionNet(SMALL, inputs="none").eval(), 1, n)
    assert torch.equal(fresh(x, sig, 5), pi.c_skip(sig) * x)                 # untrained: c_skip x, as EDM2 at its start
    model = _random("none")
    sv = sig.expand(n)
    with torch.no_grad():
        want = pi.c_skip(sv.view(-1, 1, 1, 1)) * x + pi.c_out(sv.view(-1, 1, 1, 1)) * model.raw(x, sv, torch.full((n,), 1),
                                                                                             None, None, None)
        once = pi.interaction_denoiser(_refusing_nets(), model, 1, n)(x, sig, 5)
        twice = pi.interaction_denoiser(_refusing_nets(), model, 1, n, applications=2)(x, sig, 5)
    assert torch.allclose(once, want, atol=1e-6) and torch.equal(once, twice)
    assert abs(float(pi.c_skip(torch.tensor(0.5))) - 0.5) < 1e-7            # c_skip(sigma_data) = 1/2
    with pytest.raises(SystemExit):
        pi.interaction_denoiser(_refusing_nets(), model, 1, n, zero_delta=True)
    x0 = torch.rand(4, 3, 64, 64, generator=g) * 2 - 1
    loss = pi.training_loss(_refusing_nets(), model.train(), x0, torch.tensor([1, 2, 3, 1]), pi.draw_sigma(4, g),
                            torch.randn(x0.shape, generator=g))
    loss.backward()
    assert model.conv_in.weight.grad is not None and model.conv_in.weight.shape[1] == 3
    val = pi.validation_set(x0, torch.tensor([1, 2, 3, 1]))
    assert pi.validation_loss(_refusing_nets(), model.eval(), val) > 0


@pytest.mark.parametrize("inputs", ["sum", "none"])
def test_train_records_the_inputs_and_sample_honours_them(tmp_path, stub_models, inputs):
    pos = _positives(tmp_path / "pack" / "k20-s1")
    pi.main(["train", "--run", inputs, "--root", str(tmp_path), "--positives", str(pos), "--updates", "20", "--batch", "8",
             "--width", str(SMALL), "--lr", "2e-3", "--val-every", "10", "--no-wandb", "--delta-inputs", inputs])
    out = json.loads((tmp_path / inputs / "train.json").read_text())
    s = out["settings"]
    channels = {"sum": 6, "none": 3}[inputs]
    assert s["delta_inputs"] == inputs and s["delta_input_channels"] == channels
    assert s["weights_fewer_than_method_a"] == (12 - channels) * 9 * SMALL
    assert s["method_a_weights_same_width"] == pi.weight_count(pi.InteractionNet(SMALL))
    model, record = pi.load_interaction(tmp_path / inputs / "interaction.pt")
    assert record["delta_inputs"] == inputs and model.inputs == inputs
    common = ["--root", str(tmp_path), "--counts", "1,2", "--seeds", "5-6", "--batch", "2", "--checkpoint",
              str(tmp_path / inputs / "interaction.pt")]
    pi.main(["sample", "--run", f"{inputs}-rows", "--delta-applications", "2"] + common)
    timing = json.loads((tmp_path / f"{inputs}-rows" / "timing.jsonl").read_text())
    assert timing["delta_inputs"] == inputs and timing["pictures"] == 4
    if inputs == "none":
        with pytest.raises(SystemExit):
            pi.main(["sample", "--run", "z", "--zero-delta"] + common)
        pi.main(["sample", "--run", "none-once"] + common)
        for k in (1, 2):
            for seed in (5, 6):
                name = f"count-{k}/{seed:06d}.png"
                assert (tmp_path / "none-rows" / name).read_bytes() == (tmp_path / "none-once" / name).read_bytes()


def test_default_training_records_nothing_new(tmp_path, stub_models):
    pos = _positives(tmp_path / "pack" / "k20-s1")
    pi.main(["train", "--run", "a", "--root", str(tmp_path), "--positives", str(pos), "--updates", "10", "--batch", "8",
             "--width", str(SMALL), "--val-every", "5", "--no-wandb"])
    s = json.loads((tmp_path / "a" / "train.json").read_text())["settings"]
    assert "delta_inputs" not in s
    record = torch.load(tmp_path / "a" / "interaction.pt")
    assert "delta_inputs" not in record and record["delta"]["conv_in.weight"].shape[1] == 12


def test_controls_refuse_the_expert_reading_extras(tmp_path, stub_models):
    pos = _positives(tmp_path / "pack" / "k20-s1")
    for extra in (["--presence-weight", "1"], ["--adv-weight", "0.01"], ["--centre-weight", "1"]):
        with pytest.raises(SystemExit):
            pi.main(["train", "--run", "r", "--root", str(tmp_path), "--positives", str(pos), "--updates", "2", "--batch", "4",
                     "--width", str(SMALL), "--no-wandb", "--delta-inputs", "sum"] + extra)
