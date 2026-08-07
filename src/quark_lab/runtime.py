from __future__ import annotations

import queue
import threading
import time
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from quark_lab.controls import ControllerState
from quark_lab.model_config import (
    ModelRuntimeConfig,
    QuarkBuild,
    cache_root,
    quark_build,
    runtime_config,
)
from quark_lab.performance import choose_mode, load_profile

DEFAULT_MODEL = "Overworld/Waypoint-1.5-1B-360P"
DEFAULT_SEED_URL = (
    "https://raw.githubusercontent.com/Overworldai/Biome/14343a6/seeds/sunken_city_depths.jpg"
)


@dataclass(frozen=True)
class FrameBatch:
    pixels: np.ndarray
    generation_seconds: float
    sequence: int
    presentation_fps: float
    seed: bool = False

    @property
    def subframes(self) -> int:
        return int(self.pixels.shape[0])


@dataclass(frozen=True)
class RuntimeNotice:
    kind: str
    message: str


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
    return np.repeat(frame[None, ...], temporal_compression, axis=0)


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
    """Own engine construction and submission while SDL stays on the UI thread."""

    def __init__(
        self,
        *,
        model: str,
        quant: str,
        seed: Path,
        size_override: tuple[int, int] | None,
        display_fps: float | None,
        engine_mode: str,
        uncapped: bool,
        controls: ControllerState,
        stop: threading.Event,
        batches: queue.Queue[FrameBatch],
        notices: queue.SimpleQueue[RuntimeNotice],
        engine_factory: Callable[..., object] | None = None,
        ctrl_factory: Callable[..., object] | None = None,
    ) -> None:
        super().__init__(name="quark-submit", daemon=True)
        self.model = model
        self.quant = quant
        self.seed = seed
        self.size_override = size_override
        self.display_fps = display_fps
        self.requested_mode = engine_mode
        self.uncapped = uncapped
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
        root = cache_root()
        build = quark_build()
        if self.engine_factory is None or self.ctrl_factory is None:
            from quark import CtrlInput, Engine
            from quark.device import current_device

            engine_factory = Engine
            ctrl_factory = CtrlInput
            device = current_device().fingerprint()
        else:
            engine_factory = self.engine_factory
            ctrl_factory = self.ctrl_factory
            device = "test-device"

        started = time.perf_counter()
        engine = engine_factory(
            self.model,
            quant=self.quant,
            taehv_cache_dir=root / "taehv",
        )
        load_seconds = time.perf_counter() - started
        cfg = runtime_config(engine, self.size_override)
        seed_stack = load_seed_stack(self.seed, cfg.seed_size, cfg.temporal_compression)
        profile = load_profile(
            root,
            device=device,
            model=self.model,
            quant=self.quant,
            quark_commit=build.commit,
        )
        mode = choose_mode(self.requested_mode, profile)
        presentation_fps = self.display_fps or cfg.inference_fps
        self.notices.put(
            RuntimeNotice(
                "status",
                _loaded_message(load_seconds, cfg, build, device, mode, profile is not None),
            )
        )

        started = time.perf_counter()
        seed_pixels = as_pixels(engine.append_frame(seed_stack))  # type: ignore[attr-defined]
        self._put_batch(
            FrameBatch(
                seed_pixels,
                time.perf_counter() - started,
                sequence=0,
                presentation_fps=presentation_fps,
                seed=True,
            )
        )
        self.notices.put(RuntimeNotice("ready", f"ready · {mode} execution"))

        if mode == "split":
            self._run_split(engine, ctrl_factory, cfg, presentation_fps)
        else:
            self._run_sync(engine, ctrl_factory, cfg, presentation_fps)

    def _run_sync(
        self,
        engine: object,
        ctrl_factory: Callable[..., object],
        cfg: ModelRuntimeConfig,
        presentation_fps: float,
    ) -> None:
        deadline = 0.0
        sequence = 1
        while not self.stop.is_set():
            deadline = self._pace(deadline, cfg.batch_interval)
            snapshot = self.controls.consume()
            ctrl = _ctrl(ctrl_factory, snapshot)
            started = time.perf_counter()
            pixels = as_pixels(engine.gen_frame(ctrl=ctrl))  # type: ignore[attr-defined]
            batch = FrameBatch(
                pixels,
                time.perf_counter() - started,
                sequence=sequence,
                presentation_fps=presentation_fps,
            )
            if not self._put_batch(batch):
                break
            sequence += 1

    def _run_split(
        self,
        engine: object,
        ctrl_factory: Callable[..., object],
        cfg: ModelRuntimeConfig,
        presentation_fps: float,
    ) -> None:
        slot = threading.Semaphore(1)
        submitted: queue.Queue[tuple[int, float]] = queue.Queue(maxsize=1)
        submit_done = threading.Event()

        def drain() -> None:
            try:
                while not submit_done.is_set() or not submitted.empty():
                    pixels_value = engine.next_pixels()  # type: ignore[attr-defined]
                    if pixels_value is None:
                        self.stop.wait(0.0005)
                        continue
                    sequence, started = submitted.get()
                    slot.release()
                    pixels = as_pixels(pixels_value)
                    if not self._put_batch(
                        FrameBatch(
                            pixels,
                            time.perf_counter() - started,
                            sequence=sequence,
                            presentation_fps=presentation_fps,
                        )
                    ):
                        return
            except Exception as error:  # noqa: BLE001 - surface Quark drain failures
                self.notices.put(RuntimeNotice("error", f"{type(error).__name__}: {error}"))
                self.stop.set()
                slot.release()

        drainer = threading.Thread(target=drain, name="quark-drain", daemon=True)
        drainer.start()
        deadline = 0.0
        sequence = 1
        try:
            while not self.stop.is_set():
                if not _acquire(slot, self.stop):
                    break
                deadline = self._pace(deadline, cfg.batch_interval)
                snapshot = self.controls.consume()
                ctrl = _ctrl(ctrl_factory, snapshot)
                started = time.perf_counter()
                engine.submit_frame(ctrl=ctrl)  # type: ignore[attr-defined]
                submitted.put((sequence, started))
                sequence += 1
        finally:
            submit_done.set()
            drainer.join(timeout=2.0)

    def _pace(self, deadline: float, batch_interval: float) -> float:
        if self.uncapped:
            return 0.0
        now = time.perf_counter()
        if deadline > now:
            self.stop.wait(deadline - now)
            now = time.perf_counter()
        return max(deadline, now) + batch_interval

    def _put_batch(self, batch: FrameBatch) -> bool:
        while not self.stop.is_set():
            try:
                self.batches.put(batch, timeout=0.1)
                return True
            except queue.Full:
                continue
        return False


def _ctrl(factory: Callable[..., object], snapshot: object) -> object:
    return factory(
        button=set(snapshot.buttons),  # type: ignore[attr-defined]
        mouse=snapshot.mouse,  # type: ignore[attr-defined]
        scroll_wheel=snapshot.scroll_wheel,  # type: ignore[attr-defined]
    )


def _acquire(slot: threading.Semaphore, stop: threading.Event) -> bool:
    while not stop.is_set():
        if slot.acquire(timeout=0.1):
            return True
    return False


def _loaded_message(
    load_seconds: float,
    cfg: ModelRuntimeConfig,
    build: QuarkBuild,
    device: str,
    mode: str,
    tuned: bool,
) -> str:
    commit = build.commit[:8] if build.commit else "unknown"
    source = "tuned" if tuned else "default"
    return (
        f"loaded in {load_seconds:.1f}s · {cfg.seed_size[0]}x{cfg.seed_size[1]} · "
        f"{cfg.temporal_compression}x/{cfg.inference_fps:g}fps · {mode} ({source}) · "
        f"quark {build.version}@{commit} · {device}"
    )
