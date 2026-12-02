"""Resume behaviour the Colab runner depends on: a disconnect at any point must cost at most one save interval."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from dfs.trainer import train
from dfs.unet import UNetConfig

CFG = UNetConfig(image_size=8, base_channels=16, channel_mult=(1, 2), attn_resolutions=(4,), num_classes=3)


def batch(bs):
    return {"x0": torch.randn(bs, 3, 8, 8), "y": torch.randint(0, 3, (bs,))}


def run(d, steps):
    return train(d, CFG, batch, schedule="cosine", steps=steps, batch_size=2, ckpt_every=2, warmup=1,
                 amp=False, device="cpu", log_every=1000)


def step_of(p):
    return torch.load(p, map_location="cpu", weights_only=False)["step"]


def test_resume_continues_and_keeps_previous(tmp_path):
    assert run(tmp_path, 4)
    assert step_of(tmp_path / "last.pt") == 4 and step_of(tmp_path / "last.prev.pt") == 2
    assert run(tmp_path, 6)  # continues 4 -> 6, does not restart
    assert step_of(tmp_path / "last.pt") == 6 and step_of(tmp_path / "last.prev.pt") == 4


def test_corrupt_newest_checkpoint_falls_back(tmp_path, capsys):
    run(tmp_path, 4)
    (tmp_path / "last.pt").write_bytes(b"half-synced")  # e.g. Drive never finished uploading it
    run(tmp_path, 6)
    out = capsys.readouterr().out
    assert "unreadable" in out and "resumed from last.prev.pt at step 2" in out
    assert step_of(tmp_path / "last.pt") == 6


def test_crash_between_renames_still_resumes(tmp_path, capsys):
    run(tmp_path, 4)
    (tmp_path / "last.pt").replace(tmp_path / "last.tmp")  # saved, but the final rename never happened
    (tmp_path / "last.prev.pt").unlink()
    run(tmp_path, 6)
    assert "resumed from last.tmp at step 4" in capsys.readouterr().out
