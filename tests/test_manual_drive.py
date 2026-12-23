"""Manual demo contracts; no licensed recordings or checkpoint files required."""
import io
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "demo"))
import core


class SpySim:
    """Pure test double: records the calls that must reach both real simulators."""
    def __init__(self):
        self.calls = []

    def reset(self, window, seed):
        self.calls.append((window, seed))
        self.state = np.array([0, 0, 0, 6.0])
        self.gen = torch.Generator().manual_seed(seed)
        return torch.zeros(3, 64, 64)

    def step(self, accel, curvature):
        assert not torch.is_grad_enabled()
        assert curvature is None
        self.calls.append(accel)
        self.state[3] = max(0, self.state[3] + accel * 0.2)
        frame = torch.rand((3, 64, 64), generator=self.gen)
        frame[1] *= self.state[3] / 10
        return frame


class SpyZoo:
    def __init__(self):
        self.sims = {"CNN anchor": SpySim(), "CNN v4": SpySim(), "ViT v4": SpySim()}
        self.names = list(self.sims)

    def sim(self, name):
        return self.sims[name]


def test_complete_pairs_and_missing_checkpoints():
    zoo = SpyZoo()
    assert core.manual_encoders(zoo) == (["CNN"], ["ViT anchor", "MAE-ViT anchor", "MAE-ViT v4"])
    with pytest.raises(ValueError, match="ViT anchor"):
        core.manual_replay(zoo, 2582, 0, "ViT", [])


def test_actions_horizon_and_undo():
    actions = []
    for _ in range(6):
        actions = core.manual_actions(actions, 1.5)
    assert len(actions) == 18
    last = core.manual_actions(actions, -3)
    assert len(last) == 20 and last[-2:] == [-3, -3]
    assert core.manual_actions(last, 0) == last
    assert core.manual_actions(last, undo=True) == actions
    assert core.manual_actions(actions, undo=True) == actions[:-3]
    assert core.manual_actions([], undo=True) == []
    with pytest.raises(ValueError):
        core.manual_actions([], float("nan"))
    with pytest.raises(ValueError):
        core.manual_actions([], 2)


def test_deterministic_replay_same_actions_and_undo():
    zoo = SpyZoo()
    plan = core.manual_actions([], 1.5)
    a = core.manual_replay(zoo, 2582, 7, "CNN", plan)
    b = core.manual_replay(zoo, 2582, 7, "CNN", plan)
    after = core.manual_replay(zoo, 2582, 7, "CNN", core.manual_actions(plan, -3))
    # Interleave another session, then replay the prior one from scratch.
    core.manual_replay(zoo, 7056, 11, "CNN", [0, 0, 0])
    undone = core.manual_replay(zoo, 2582, 7, "CNN", core.manual_actions(plan + [-3] * 3, undo=True))
    for model in ("anchor", "v4"):
        assert np.array_equal(a[model]["frames"][-1], b[model]["frames"][-1])
        assert np.array_equal(a[model]["frames"][-1], undone[model]["frames"][-1])
        assert a[model]["speeds"] == undone[model]["speeds"]
        assert len(after[model]["frames"]) == 7
        assert zoo.sims[f"CNN {model}"].calls[-4:] == [(2582, 7), *plan]
    brake = core.manual_replay(zoo, 2582, 7, "CNN", [-3] * 3)
    for model in ("anchor", "v4"):
        assert a[model]["speeds"][-1] > brake[model]["speeds"][-1]
        assert not np.array_equal(a[model]["frames"][-1], brake[model]["frames"][-1])
    im = Image.open(io.BytesIO(core.manual_gif(after)))
    assert im.n_frames == 7 and im.size == (2 * a["anchor"]["frames"][0].shape[1], a["anchor"]["frames"][0].shape[0])
    png = Image.open(io.BytesIO(core.manual_png(a["anchor"]["frames"][0])))
    assert png.size == (512, 512 + 18 + 18)
    assert np.array_equal(a["anchor"]["frames"][0][-18:], core._footer(512))


def test_gradio_tab_order_and_local_callbacks(tmp_path):
    gradio = pytest.importorskip("gradio")
    if not hasattr(gradio, "Blocks"):
        pytest.skip("Gradio Blocks is required")
    import app
    zoo = SpyZoo()
    zoo.missing = []
    demo = app.build(zoo, str(tmp_path))
    config = demo.get_config_file()
    tabs = [entry["props"]["label"] for entry in config["components"] if entry["type"] == "tabitem"]
    assert tabs == ["Drive it yourself", "The leash", "Closed-loop drive", "About"]
    # A single shared callback group guards all mutating model operations.
    active = [f for f in demo.fns.values() if f.fn is not None]
    assert active and all(f.concurrency_id == "zoo-sim" for f in active)
