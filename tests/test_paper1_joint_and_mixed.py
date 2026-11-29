"""Paper 1 queue items P1-p (the joint-model rival, paper1_joint_model.py) and P1-q (mixed counts, paper1_mixed_counts.py), and the
default-off options they add (paper1_interaction.interaction_denoiser's blue_k, edm2_scaled_ramp.py's M10_STOP_AFTER_SECONDS).

Needs torch; the joint-model tests also need the EDM2 checkout at paper1_sample.EDM2_DIR (the cluster). Runs on the CPU:

  CUDA_VISIBLE_DEVICES= python -m pytest tests/test_paper1_joint_and_mixed.py
"""
import json
import os
import pickle
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "2-classifier-guidance" / "scripts" / "paper1"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper1_sample as ps  # noqa: E402
import paper1_interaction as pi  # noqa: E402
import paper1_mixed_counts as pm  # noqa: E402
import paper1_joint_model as pj  # noqa: E402
from test_paper1_interaction import SMALL, _stub_nets, _random_delta, StubEncoder, _seed_noise  # noqa: E402

needs_edm2 = pytest.mark.skipif(not (ps.EDM2_DIR / "training" / "networks_edm2.py").is_file(), reason="EDM2 checkout not here")


# ---------------------------------------------------------------------------------------------------------------------------------------
# Method A's blue_k: off by default, and equal counts through it give the same numbers


def test_blue_k_equal_to_k_gives_the_default_denoiser_exactly():
    nets, n = _stub_nets(), 3
    x = torch.randn(n, 3, 64, 64, generator=torch.Generator().manual_seed(4)) * 3
    for apps in (1, 2):
        base = pi.interaction_denoiser(nets, _random_delta(), 2, n, applications=apps)
        same = pi.interaction_denoiser(nets, _random_delta(), 2, n, applications=apps, blue_k=2)
        for step in (0, 16, 31):
            s = ps.sigmas("cpu")[step]
            assert torch.equal(base(x, s, step), same(x, s, step))


def test_blue_k_with_delta_zeroed_is_the_two_label_plain_sum_and_delta_reads_the_mean_one_hot():
    nets, n = _stub_nets(), 3
    x = torch.randn(n, 3, 64, 64, generator=torch.Generator().manual_seed(5)) * 3
    s = ps.sigmas("cpu")[10]
    zeroed = pi.interaction_denoiser(nets, _random_delta(), 1, n, zero_delta=True, blue_k=3)
    assert torch.equal(zeroed(x, s, 10), ps.plainsum_denoiser(nets, ps.one_hot(1, n), ps.one_hot(3, n))(x, s, 10))
    model = _random_delta()
    soft = torch.tensor([[0.5, 0.0, 0.5]] * n)
    d = [torch.zeros(n, 3, 64, 64)] * 3
    a = model.raw(x, s.expand(n), soft, *d)
    assert not torch.equal(a, model.raw(x, s.expand(n), torch.full((n,), 1), *d))
    assert not torch.equal(a, model.raw(x, s.expand(n), torch.full((n,), 3), *d))


# ---------------------------------------------------------------------------------------------------------------------------------------
# P1-q on stand-in experts


@pytest.fixture
def stub_models(monkeypatch):
    nets = _stub_nets()
    monkeypatch.setattr(ps, "load_three", lambda args: (nets, StubEncoder()))
    monkeypatch.setattr(ps, "unit_noise", _seed_noise)
    return nets


def _lone(folder, expert_seed, seeds):
    """Stand-in lone samples: one bright square per picture, red or blue, at a place set by the seed."""
    for k in ps.COUNTS:
        sub = folder / f"count-{k}"
        sub.mkdir(parents=True)
        for s in seeds:
            a = np.full((64, 64, 3), 128, np.uint8)
            r = (s * 7 + k * 5) % 40
            a[r:r + 10, 20:30] = (230, 30, 30) if expert_seed == "red" else (30, 30, 230)
            for j in range(k - 1):
                a[50:56, 2 + 12 * j:8 + 12 * j] = (230, 30, 30) if expert_seed == "red" else (30, 30, 230)
            Image.fromarray(a).save(sub / f"{s:06d}.png")


def test_mixed_counts_draws_pastes_and_reads(tmp_path, stub_models):
    seeds, root = [3, 4], str(tmp_path)
    empty = tmp_path / "empty.pt"
    torch.save(torch.full((64, 64, 3), 128 / 255), empty)
    _lone(tmp_path / "lone-red", "red", seeds)
    _lone(tmp_path / "lone-blue", "blue", seeds)
    ckpt = tmp_path / "c.pt"
    pi.save_checkpoint(ckpt, _random_delta(), {}, 3, 0.5)
    common = ["--root", root, "--seeds", "3-4", "--pairs", "1:2,3:1,2:2"]
    pm.main(["plainsum", "--run", "plain"] + common)
    pm.main(["methoda", "--run", "ma", "--checkpoint", str(ckpt)] + common)
    pm.main(["paste", "--run", "paste", "--red-dir", "lone-red", "--blue-dir", "lone-blue", "--mean-empty", str(empty)] + common)
    for run in ("plain", "ma", "paste"):
        assert sorted(p.name for p in (tmp_path / run).iterdir() if p.is_dir()) == ["red1-blue2", "red2-blue2", "red3-blue1"]
    # the plain sum at (k, m) is the two-label plain sum; Method A's pictures differ from it
    assert (tmp_path / "plain/red1-blue2/000003.png").read_bytes() != (tmp_path / "ma/red1-blue2/000003.png").read_bytes()
    pm.main(["read", "--run", "read", "--folders", "plain,ma,paste", "--red-dir", "lone-red", "--blue-dir", "lone-blue",
             "--mean-empty", str(empty)] + common)
    out = json.loads((tmp_path / "read/mixed-read.json").read_text())
    paste = out["rows"]["paste"]["per_pair"]
    # the stand-in paste has k red squares and m blue squares, so its counts are right at every seed
    assert paste["red1-blue2"]["counts_right"] == 2 and paste["red3-blue1"]["red_right"] == 2
    assert out["rows"]["paste"]["mixed_pooled"]["seeds"] == 4                      # the two mixed pairs only
    assert (tmp_path / "read/mixed-read.md").read_text().count("| paste |") == 4


# ---------------------------------------------------------------------------------------------------------------------------------------
# P1-p on a tiny EDM2 network


def _pack(folder, n=30):
    rng = np.random.default_rng(0)
    for i in range(n):
        k = 1 + i % 3
        sub = folder / f"count-{k}"
        sub.mkdir(parents=True, exist_ok=True)
        Image.fromarray(rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)).save(sub / f"{i:06d}.png")


@needs_edm2
def test_pack_writes_a_zip_edm2_reads_with_six_number_labels_and_holds_out_methods_a_tenth(tmp_path):
    _pack(tmp_path / "pack")
    pj.main(["pack", "--run", "r", "--root", str(tmp_path), "--positives", str(tmp_path / "pack")])
    rec = json.loads((tmp_path / "r/pack.json").read_text())
    pics, counts, names = __import__("paper1_disc").load_folder(tmp_path / "pack")
    _, val_idx = pi.split_scenes(pics, names)
    assert rec["validation_names"] == [names[i] for i in val_idx] and rec["train_scenes"] + rec["validation_scenes"] == 30
    with zipfile.ZipFile(tmp_path / "r/joint-train.zip") as z:
        assert not set(rec["validation_names"]) & set(z.namelist())
    sys.path.insert(0, str(ps.EDM2_DIR))
    from training.dataset import ImageFolderDataset
    ds = ImageFolderDataset(str(tmp_path / "r/joint-train.zip"), use_labels=True)
    assert ds.label_dim == 6 and len(ds) == rec["train_scenes"]
    img, lab = ds[0]
    k = int(ds._image_fnames[ds._raw_idx[0]].split("/")[0][-1])
    assert img.shape == (3, 64, 64) and lab.tolist() == [float(j == k - 1) for j in range(3)] * 2
    with pytest.raises(SystemExit):                                              # packs are not overwritten
        pj.main(["pack", "--run", "r", "--root", str(tmp_path), "--positives", str(tmp_path / "pack")])


@needs_edm2
def test_validate_keeps_the_lowest_loss_snapshot_and_sample_writes_count_folders(tmp_path, monkeypatch):
    _pack(tmp_path / "pack")
    pj.main(["pack", "--run", "r", "--root", str(tmp_path), "--positives", str(tmp_path / "pack")])
    ps.use_edm2(ps.EDM2_DIR)
    import dnnlib
    from training.networks_edm2 import Precond
    from training.encoders import StandardRGBEncoder
    (tmp_path / "r/edm2").mkdir()
    for kimg, seed in ((250, 0), (501, 1)):
        torch.manual_seed(seed)
        net = Precond(64, 3, 6, use_fp16=False, model_channels=16, channel_mult=[1, 1], num_blocks=1, attn_resolutions=[])
        data = dnnlib.EasyDict(encoder=StandardRGBEncoder(), ema=net.eval().requires_grad_(False).to(torch.float16))
        with open(tmp_path / f"r/edm2/network-snapshot-{kimg:07d}-0.100.pkl", "wb") as f:
            pickle.dump(data, f)
    (tmp_path / "r/edm2/network-snapshot-0000750-0.100.pkl").write_bytes(b"cut off")   # a snapshot cut off mid-write
    red = tmp_path / "r/edm2/network-snapshot-0000250-0.100.pkl"
    pj.main(["validate", "--run", "r", "--root", str(tmp_path), "--red-net", str(red), "--candidate-train", "none.json"])
    v = json.loads((tmp_path / "r/validation.json").read_text())
    losses = [c["validation_loss"] for c in v["curve"] if "validation_loss" in c]
    assert len(losses) == 2 and v["kept_validation_loss"] == min(losses) and "error" in v["curve"][-1]
    assert v["weights_ratio_to_red_expert"] == 1.0
    monkeypatch.setattr(ps, "unit_noise", _seed_noise)
    pj.main(["sample", "--run", "rows", "--root", str(tmp_path), "--model", "r", "--counts", "1,3", "--seeds", "7-8", "--batch", "2"])
    for k in (1, 3):
        assert sorted(p.name for p in (tmp_path / f"rows/count-{k}").iterdir()) == ["000007.png", "000008.png"]


@needs_edm2
def test_train_runs_the_experts_recipe_command():
    args = pj.build_parser().parse_args(["train", "--run", "r"])
    cmd = pj.train_command(args, Path("/x/r"), Path("/x/r/joint-train.zip"))
    for part in ("--cond=True", "--preset=edm2-img64-xs", "--batch=256", "--batch-gpu=128", "--seed=20261124",
                 "--snapshot=250880", "--status=250880", "--duration=4014080", "--checkpoint=4014080"):
        assert part in cmd
    assert args.gpu_hours_stop == 5.95


@needs_edm2
@pytest.mark.parametrize("stop, expected", [(None, "False"), ("0.001", "True")])
def test_the_launchers_time_stop_is_off_unless_asked(stop, expected):
    env = {k: v for k, v in os.environ.items() if k != "M10_STOP_AFTER_SECONDS"} | {"M7_NIMG": "1024"}
    if stop:
        env["M10_STOP_AFTER_SECONDS"] = stop
    code = ("import sys, time; sys.path.insert(0, %r); import edm2_scaled_ramp; import torch_utils.distributed as d; "
            "time.sleep(0.05); print(d.should_stop())" % str(REPO / "2-classifier-guidance/scripts/method_search"))
    out = subprocess.run([sys.executable, "-c", code], cwd=str(ps.EDM2_DIR), env=env, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip().splitlines()[-1] == expected
