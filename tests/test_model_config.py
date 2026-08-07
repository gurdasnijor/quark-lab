from types import SimpleNamespace

import pytest

from quark_lab.model_config import UnsupportedModelError, runtime_config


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
    config = runtime_config(_engine(), None)
    assert config.seed_size == (640, 360)
    assert config.latent_fps == 15
    assert config.batch_interval == pytest.approx(1 / 15)


def test_runtime_config_honors_explicit_size() -> None:
    assert runtime_config(_engine(), (800, 450)).seed_size == (800, 450)


def test_runtime_config_rejects_unsupported_model() -> None:
    with pytest.raises(UnsupportedModelError):
        runtime_config(_engine(model_type="waypoint-1"), None)
