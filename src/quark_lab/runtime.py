from __future__ import annotations

import os
import queue
import sys
import threading
import time
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from quark_lab.controls import ControllerState

DEFAULT_MODEL = "Overworld/Waypoint-1.5-1B-360P"
DEFAULT_SEED_URL = (
    "https://raw.githubusercontent.com/Overworldai/Biome/14343a6/seeds/sunken_city_depths.jpg"
)


@dataclass(frozen=True)
class FrameBatch:
    pixels: np.ndarray
    generation_seconds: float
    sequence: int
    seed: bool = False

    @property
    def subframes(self) -> int:
        return int(self.pixels.shape[0])


@dataclass(frozen=True)
class RuntimeNotice:
    kind: str
    message: str


def default_size(model: str) -> tuple[int, int]:
    return (640, 360) if "360p" in model.casefold() else (1280, 720)


def resolve_seed(seed: Path | None) -> Path:
    if seed is not None:
        path = seed.expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"seed image does not exist: {path}")
        return path

    if sys.platform == "darwin":
        default_cache = Path.home() / "Library" / "Caches" / "quark-lab"
    else:
        default_cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "quark-lab"
    cache_root = Path(os.environ.get("QUARK_LAB_CACHE", default_cache))
    target = cache_root / "seeds" / "sunken_city_depths.jpg"
    if target.is_file():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".download")
    urllib.request.urlretrieve(DEFAULT_SEED_URL, temporary)
    temporary.replace(target)
    return target


def load_seed_stack(path: Path, size: tuple[int, int]) -> np.ndarray:
    with Image.open(path) as image:
        rgb = image.convert("RGB").resize(size, Image.Resampling.LANCZOS)
        frame = np.asarray(rgb, dtype=np.uint8)
    return np.repeat(frame[None, ...], 4, axis=0)


def as_pixels(value: object) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()  # type: ignore[union-attr]
    pixels = np.asarray(value)
    if pixels.dtype != np.uint8:
        pixels = pixels.astype(np.uint8)
    if pixels.ndim != 4 or pixels.shape[-1] != 3:
        raise ValueError(f"expected [frames, height, width, 3] RGB output, got {pixels.shape}")
    return np.ascontiguousarray(pixels)


class GenerationWorker(threading.Thread):
    """Own Quark on one thread while SDL remains on the UI thread."""

    def __init__(
        self,
        *,
        model: str,
        quant: str,
        seed: Path,
        size: tuple[int, int],
        controls: ControllerState,
        stop: threading.Event,
        batches: queue.Queue[FrameBatch],
        notices: queue.SimpleQueue[RuntimeNotice],
        engine_factory: Callable[..., object] | None = None,
        ctrl_factory: Callable[..., object] | None = None,
    ) -> None:
        super().__init__(name="quark-generation", daemon=True)
        self.model = model
        self.quant = quant
        self.seed = seed
        self.size = size
        self.controls = controls
        self.stop = stop
        self.batches = batches
        self.notices = notices
        self.engine_factory = engine_factory
        self.ctrl_factory = ctrl_factory

    def run(self) -> None:
        try:
            self._run()
        except Exception as error:  # noqa: BLE001 - transport worker failures to the UI thread
            self.notices.put(RuntimeNotice("error", f"{type(error).__name__}: {error}"))
            self.stop.set()

    def _run(self) -> None:
        self.notices.put(RuntimeNotice("status", f"loading {self.model}"))
        if self.engine_factory is None or self.ctrl_factory is None:
            from quark import CtrlInput, Engine

            engine_factory = Engine
            ctrl_factory = CtrlInput
        else:
            engine_factory = self.engine_factory
            ctrl_factory = self.ctrl_factory

        started = time.perf_counter()
        engine = engine_factory(self.model, quant=self.quant)
        load_seconds = time.perf_counter() - started
        self.notices.put(RuntimeNotice("status", f"model loaded in {load_seconds:.1f}s; seeding"))

        seed_stack = load_seed_stack(self.seed, self.size)
        started = time.perf_counter()
        seed_pixels = as_pixels(engine.append_frame(seed_stack))  # type: ignore[attr-defined]
        self._put_batch(
            FrameBatch(seed_pixels, time.perf_counter() - started, sequence=0, seed=True)
        )
        self.notices.put(RuntimeNotice("ready", "ready"))

        sequence = 1
        while not self.stop.is_set():
            snapshot = self.controls.consume()
            ctrl = ctrl_factory(
                button=set(snapshot.buttons),
                mouse=snapshot.mouse,
                scroll_wheel=snapshot.scroll_wheel,
            )
            started = time.perf_counter()
            pixels = as_pixels(engine.gen_frame(ctrl=ctrl))  # type: ignore[attr-defined]
            batch = FrameBatch(pixels, time.perf_counter() - started, sequence=sequence)
            if not self._put_batch(batch):
                break
            sequence += 1

    def _put_batch(self, batch: FrameBatch) -> bool:
        while not self.stop.is_set():
            try:
                self.batches.put(batch, timeout=0.1)
                return True
            except queue.Full:
                continue
        return False
