"""Every Quark-specific integration detail: model config, caches, tuning
profiles, seed conversion, and the engine calls themselves.

Nothing outside this module imports quark or touches engine tensors. All
engine-mutating methods must be called from the thread that owns the engine
(the WorldSession model thread, or a benchmark's own thread).
"""

from __future__ import annotations

import hashlib
import json
import time
import urllib.request
from collections.abc import Callable
from dataclasses import asdict, dataclass
from importlib.metadata import PackageNotFoundError, distribution, version
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

DEFAULT_MODEL = "Overworld/Waypoint-1.5-1B-360P"
DEFAULT_SEED_URL = (
    "https://raw.githubusercontent.com/Overworldai/Biome/14343a6/seeds/sunken_city_depths.jpg"
)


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


@dataclass(frozen=True)
class PerformanceProfile:
    device: str
    model: str
    quant: str
    quark_commit: str | None
    recommended_mode: str
    sync_subframe_fps: float
    split_subframe_fps: float


class UnsupportedModelError(ValueError):
    def __init__(self, model_type: object) -> None:
        super().__init__(f"Quark App supports waypoint-1.5 models, got {model_type!r}")


def runtime_config(engine: object) -> ModelRuntimeConfig:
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
        seed_size=_seed_size(engine, model_cfg),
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

    configured = os.environ.get("QUARK_APP_CACHE") or os.environ.get("QUARK_LAB_CACHE")
    if configured:
        return Path(configured).expanduser()
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Caches" / "quark-app"
    xdg = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return xdg / "quark-app"


def resolve_quant(requested: str) -> str:
    if requested != "auto":
        return requested
    from quark.device import current_device

    return "fp8" if current_device().caps.supports_fp8_e4m3 else "bf16"


def resolve_seed(seed: Path | None) -> Path:
    if seed is not None:
        path = seed.expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"seed image does not exist: {path}")
        return path

    target = cache_root() / "seeds" / "sunken_city_depths.jpg"
    if target.is_file():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".download")
    urllib.request.urlretrieve(DEFAULT_SEED_URL, temporary)
    temporary.replace(target)
    return target


def load_seed_stack(path: Path, size: tuple[int, int], temporal_compression: int = 4) -> np.ndarray:
    with Image.open(path) as image:
        rgb = ImageOps.fit(
            image.convert("RGB"),
            size,
            method=Image.Resampling.LANCZOS,
            centering=(0.5, 0.5),
        )
        frame = np.asarray(rgb, dtype=np.uint8)
    return np.ascontiguousarray(np.repeat(frame[None, ...], temporal_compression, axis=0))


def seed_input(frames: np.ndarray, device_family: str) -> object:
    """Adapt an owned uint8 seed stack to the selected Quark engine contract."""
    if device_family == "cuda":
        import torch

        return torch.from_numpy(frames)
    return frames


def as_pixels(value: object) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()  # type: ignore[union-attr]
    pixels = np.asarray(value)
    if pixels.dtype != np.uint8:
        pixels = pixels.astype(np.uint8)
    if pixels.ndim != 4 or pixels.shape[-1] != 3:
        raise ValueError(f"expected [frames, height, width, 3] RGB output, got {pixels.shape}")
    return np.ascontiguousarray(pixels)


def load_profile(
    root: Path,
    *,
    device: str,
    model: str,
    quant: str,
    quark_commit: str | None,
) -> PerformanceProfile | None:
    path = _profile_path(root, device, model, quant, quark_commit)
    if not path.is_file():
        return None
    try:
        return PerformanceProfile(**json.loads(path.read_text()))
    except (OSError, TypeError, json.JSONDecodeError):
        return None


def save_profile(root: Path, profile: PerformanceProfile) -> Path:
    path = _profile_path(
        root,
        profile.device,
        profile.model,
        profile.quant,
        profile.quark_commit,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(asdict(profile), indent=2) + "\n")
    temporary.replace(path)
    return path


def choose_mode(requested: str, profile: PerformanceProfile | None) -> str:
    if requested != "auto":
        return requested
    return profile.recommended_mode if profile is not None else "sync"


class QuarkBackend:
    """Owns the engine and translates between the app and Quark.

    Construct it anywhere; call load() and every generate/seed method only on
    the thread that will own the engine for the process lifetime.
    """

    def __init__(
        self,
        *,
        model: str,
        quant: str,
        engine_factory: Callable[..., object] | None = None,
        ctrl_factory: Callable[..., object] | None = None,
        device_fingerprint: str | None = None,
        device_family: str | None = None,
    ) -> None:
        self.model = model
        self.quant = quant
        self._engine_factory = engine_factory
        self._ctrl_factory = ctrl_factory
        self._device_fingerprint = device_fingerprint
        self._device_family = device_family
        self._engine: object | None = None
        self.cfg: ModelRuntimeConfig | None = None
        self.build = quark_build()
        self.root = cache_root()

    @property
    def device_fingerprint(self) -> str:
        self._load_device_identity()
        assert self._device_fingerprint is not None
        return self._device_fingerprint

    @property
    def device_family(self) -> str:
        self._load_device_identity()
        assert self._device_family is not None
        return self._device_family

    def load(self) -> float:
        """Create the engine (downloads weights on first run). Returns seconds."""
        if self._engine_factory is None or self._ctrl_factory is None:
            from quark import CtrlInput, Engine

            self._engine_factory = Engine
            self._ctrl_factory = CtrlInput
        started = time.perf_counter()
        self._engine = self._engine_factory(
            self.model,
            quant=self.quant,
            taehv_cache_dir=self.root / "taehv",
        )
        self.cfg = runtime_config(self._engine)
        return time.perf_counter() - started

    def profile(self) -> PerformanceProfile | None:
        return load_profile(
            self.root,
            device=self.device_fingerprint,
            model=self.model,
            quant=self.quant,
            quark_commit=self.build.commit,
        )

    def seed_world(self, path: Path, *, reset: bool) -> tuple[np.ndarray, float]:
        """(Re)start the world from an image without reloading weights."""
        assert self._engine is not None and self.cfg is not None
        stack = load_seed_stack(path, self.cfg.seed_size, self.cfg.temporal_compression)
        started = time.perf_counter()
        if reset:
            self._engine.reset()  # type: ignore[attr-defined]
        payload = seed_input(stack, self.device_family)
        pixels = as_pixels(self._engine.append_frame(payload))  # type: ignore[attr-defined]
        return pixels, time.perf_counter() - started

    def generate(self, snapshot: object) -> np.ndarray:
        assert self._engine is not None
        return as_pixels(self._engine.gen_frame(ctrl=self._ctrl(snapshot)))  # type: ignore[attr-defined]

    def submit(self, snapshot: object) -> None:
        assert self._engine is not None
        self._engine.submit_frame(ctrl=self._ctrl(snapshot))  # type: ignore[attr-defined]

    def next_pixels(self) -> np.ndarray | None:
        assert self._engine is not None
        value = self._engine.next_pixels()  # type: ignore[attr-defined]
        return None if value is None else as_pixels(value)

    def _ctrl(self, snapshot: object) -> object:
        assert self._ctrl_factory is not None
        return self._ctrl_factory(
            button=set(snapshot.buttons),  # type: ignore[attr-defined]
            mouse=snapshot.mouse,  # type: ignore[attr-defined]
            scroll_wheel=snapshot.scroll_wheel,  # type: ignore[attr-defined]
        )

    def _load_device_identity(self) -> None:
        if self._device_fingerprint is not None and self._device_family is not None:
            return
        from quark.device import current_device

        device = current_device()
        self._device_fingerprint = self._device_fingerprint or device.fingerprint()
        self._device_family = self._device_family or device.caps.family.value


def _profile_path(
    root: Path,
    device: str,
    model: str,
    quant: str,
    quark_commit: str | None,
) -> Path:
    identity = json.dumps(
        {
            "device": device,
            "model": model,
            "quant": quant,
            "quark_commit": quark_commit,
        },
        sort_keys=True,
    )
    digest = hashlib.sha256(identity.encode()).hexdigest()[:20]
    return root / "performance" / f"{digest}.json"


def _seed_size(engine: object, model_cfg: object) -> tuple[int, int]:
    declared = getattr(model_cfg, "seed_target_size", None)
    if isinstance(declared, (list, tuple)) and len(declared) == 2:
        height, width = (int(value) for value in declared)
        return width, height

    cfg = engine.cfg
    patch_h, patch_w = cfg.patch
    latent = (int(cfg.height * patch_h), int(cfg.width * patch_w))
    known_sizes = {(16, 32): (640, 360), (32, 64): (1280, 720)}
    if latent in known_sizes:
        return known_sizes[latent]
    return latent[1] * 16, latent[0] * 16
