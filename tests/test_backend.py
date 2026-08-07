import sys
from types import SimpleNamespace

import numpy as np
import pytest

from quark_app.quark_backend import UnsupportedModelError, runtime_config, seed_input


def _engine(*, model_type: str = "waypoint-1.5", latent: tuple[int, int] = (8, 16)):
    return SimpleNamespace(
        model_cfg=SimpleNamespace(
            model_type=model_type,
            temporal_compression=4,
            inference_fps=60,
            n_frames=512,
        ),
        cfg=SimpleNamespace(height=latent[0], width=latent[1], patch=(2, 2)),
    )


def test_runtime_config_derives_360p_from_latent_shape() -> None:
    config = runtime_config(_engine())
    assert config.seed_size == (640, 360)
    assert config.latent_fps == 15
    assert config.batch_interval == pytest.approx(1 / 15)


def test_runtime_config_rejects_unsupported_model() -> None:
    with pytest.raises(UnsupportedModelError):
        runtime_config(_engine(model_type="waypoint-1"))


def test_cuda_seed_input_converts_numpy_to_torch(monkeypatch) -> None:
    marker = object()
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(from_numpy=lambda _value: marker))

    result = seed_input(np.zeros((4, 4, 8, 3), dtype=np.uint8), "cuda")

    assert result is marker


def test_metal_seed_input_keeps_owned_numpy_buffer() -> None:
    frames = np.zeros((4, 4, 8, 3), dtype=np.uint8)
    assert seed_input(frames, "metal") is frames


def test_profile_round_trip_and_mode_selection(tmp_path) -> None:
    from quark_app.quark_backend import (
        PerformanceProfile,
        choose_mode,
        load_profile,
        save_profile,
    )

    profile = PerformanceProfile(
        device="metal-m5",
        model="model",
        quant="bf16",
        quark_commit="abc",
        recommended_mode="sync",
        sync_subframe_fps=42.0,
        split_subframe_fps=40.0,
    )
    path = save_profile(tmp_path, profile)
    assert path.is_file()
    loaded = load_profile(
        tmp_path,
        device="metal-m5",
        model="model",
        quant="bf16",
        quark_commit="abc",
    )
    assert loaded == profile
    assert choose_mode("auto", loaded) == "sync"
    assert choose_mode("split", loaded) == "split"
    assert choose_mode("auto", None) == "sync"
