from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from importlib.metadata import PackageNotFoundError, distribution, version
from pathlib import Path


@dataclass(frozen=True)
class ModelRuntimeConfig:
    model_type: str
    temporal_compression: int
    inference_fps: float
    context_frames: int
    seed_size: tuple[int, int]

    @property
    def latent_fps(self) -> float:
        return self.inference_fps / self.temporal_compression

    @property
    def batch_interval(self) -> float:
        return self.temporal_compression / self.inference_fps

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class QuarkBuild:
    version: str
    commit: str | None


class UnsupportedModelError(ValueError):
    def __init__(self, model_type: object) -> None:
        super().__init__(f"Quark Lab supports waypoint-1.5 models, got {model_type!r}")


def runtime_config(engine: object, size_override: tuple[int, int] | None) -> ModelRuntimeConfig:
    model_cfg = engine.model_cfg
    model_type = getattr(model_cfg, "model_type", None)
    if model_type != "waypoint-1.5":
        raise UnsupportedModelError(model_type)

    temporal_compression = int(getattr(model_cfg, "temporal_compression", 4))
    inference_fps = float(getattr(model_cfg, "inference_fps", 60))
    context_frames = int(getattr(model_cfg, "n_frames", 512))
    if temporal_compression <= 0 or inference_fps <= 0 or context_frames <= 0:
        raise ValueError("model timing and context values must be positive")

    return ModelRuntimeConfig(
        model_type=model_type,
        temporal_compression=temporal_compression,
        inference_fps=inference_fps,
        context_frames=context_frames,
        seed_size=size_override or _seed_size(engine, model_cfg),
    )


def quark_build() -> QuarkBuild:
    try:
        dist = distribution("quark")
    except PackageNotFoundError:
        return QuarkBuild(version="unknown", commit=None)
    commit = None
    direct_url = dist.read_text("direct_url.json")
    if direct_url:
        try:
            commit = json.loads(direct_url).get("vcs_info", {}).get("commit_id")
        except (AttributeError, json.JSONDecodeError):
            commit = None
    return QuarkBuild(version=version("quark"), commit=commit)


def cache_root() -> Path:
    import os
    import sys

    configured = os.environ.get("QUARK_LAB_CACHE")
    if configured:
        return Path(configured).expanduser()
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Caches" / "quark-lab"
    xdg = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return xdg / "quark-lab"


def _seed_size(engine: object, model_cfg: object) -> tuple[int, int]:
    declared = getattr(model_cfg, "seed_target_size", None)
    if isinstance(declared, (list, tuple)) and len(declared) == 2:
        height, width = (int(value) for value in declared)
        return width, height

    taehv = getattr(engine, "_taehv", None)
    pixel_width = getattr(taehv, "_pix_w", None)
    pixel_height = getattr(taehv, "_pix_h", None)
    if isinstance(pixel_width, int) and isinstance(pixel_height, int):
        return pixel_width, pixel_height

    cfg = engine.cfg
    patch_h, patch_w = cfg.patch
    latent = (int(cfg.height * patch_h), int(cfg.width * patch_w))
    known_sizes = {(16, 32): (640, 360), (32, 64): (1280, 720)}
    if latent in known_sizes:
        return known_sizes[latent]
    return latent[1] * 16, latent[0] * 16
