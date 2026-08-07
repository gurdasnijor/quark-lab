"""WorldSession: the application's only interface to the running model.

The UI calls load_seed()/poll_frame()/poll_notice()/close() and feeds
controls; it never sees threads, queues, engine modes, epochs, or Quark
tensors. All engine work happens on one dedicated model thread, preserving
Quark's thread-ownership contract. Reseeding resets the engine on that
thread between batches — no weight reload — and bumps an epoch so frames
from the previous world are discarded instead of presented.
"""

from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from quark_app.controls import ControllerState
from quark_app.quark_backend import (
    DEFAULT_MODEL,
    ModelRuntimeConfig,
    QuarkBackend,
    choose_mode,
)


@dataclass(frozen=True)
class FrameBatch:
    pixels: np.ndarray
    generation_seconds: float
    sequence: int
    presentation_fps: float
    seed: bool = False
    epoch: int = 0

    @property
    def subframes(self) -> int:
        return int(self.pixels.shape[0])


@dataclass(frozen=True)
class StatusNotice:
    kind: str  # "status" | "ready" | "error"
    message: str


class WorldSession:
    def __init__(
        self,
        *,
        seed: Path,
        model: str = DEFAULT_MODEL,
        quant: str = "bf16",
        mouse_sensitivity: float = 0.002,
        engine_mode: str = "auto",
        uncapped: bool = False,
        display_fps: float | None = None,
        backend: QuarkBackend | None = None,
    ) -> None:
        self.seed_path = seed
        self.controls = ControllerState(mouse_sensitivity=mouse_sensitivity)
        self._backend = backend or QuarkBackend(model=model, quant=quant)
        self._requested_mode = engine_mode
        self._uncapped = uncapped
        self._display_fps = display_fps
        self._stop = threading.Event()
        self._batches: queue.Queue[FrameBatch] = queue.Queue(maxsize=1)
        self._notices: queue.SimpleQueue[StatusNotice] = queue.SimpleQueue()
        self._commands: queue.SimpleQueue[tuple[int, Path]] = queue.SimpleQueue()
        self._epoch_lock = threading.Lock()
        self._epoch = 0
        self._active_epoch = 0  # model-thread-owned world currently in the engine
        self._thread = threading.Thread(target=self._run, name="quark-model", daemon=True)

    # ---- UI-facing API -------------------------------------------------

    def start(self) -> None:
        self._thread.start()

    def load_seed(self, path: Path) -> bool:
        """Restart the world from a new image. Safe from the UI thread."""
        path = path.expanduser().resolve()
        if not path.is_file():
            self._notify(f"seed rejected: image does not exist: {path}")
            return False
        with self._epoch_lock:
            self._epoch += 1
            epoch = self._epoch
        self.seed_path = path
        self.controls.release_all()
        self._commands.put((epoch, path))
        return True

    def poll_frame(self) -> FrameBatch | None:
        """Newest same-world frame batch, or None. Never blocks."""
        current = self._current_epoch()
        while True:
            try:
                batch = self._batches.get_nowait()
            except queue.Empty:
                return None
            if batch.epoch == current:
                return batch
            # stale world: drop it and keep draining

    def poll_notice(self) -> StatusNotice | None:
        try:
            return self._notices.get_nowait()
        except queue.Empty:
            return None

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)

    @property
    def closing(self) -> bool:
        return self._stop.is_set()

    def stop(self) -> None:
        self._stop.set()

    # ---- model thread --------------------------------------------------

    def _run(self) -> None:
        try:
            self._run_model()
        except Exception as error:  # noqa: BLE001 - surface to the UI thread
            self._notices.put(StatusNotice("error", f"{type(error).__name__}: {error}"))
            self._stop.set()

    def _run_model(self) -> None:
        backend = self._backend
        self._notify(f"loading {backend.model}")
        load_seconds = backend.load()
        cfg = backend.cfg
        assert cfg is not None
        profile = backend.profile()
        mode = choose_mode(self._requested_mode, profile)
        if profile is None and self._requested_mode == "auto":
            self._notify(
                "no tuning profile for this device yet · `uv run quark benchmark` saves one"
            )
        presentation_fps = self._display_fps or cfg.inference_fps
        self._notify(
            f"loaded in {load_seconds:.1f}s · {cfg.seed_size[0]}x{cfg.seed_size[1]} · "
            f"{cfg.temporal_compression}x/{cfg.inference_fps:g}fps · {mode} · "
            f"quark {backend.build.version}@{(backend.build.commit or 'unknown')[:8]}"
        )

        self._notify(f"seeding from {self.seed_path.name}")
        seeded = self._seed(
            self.seed_path,
            cfg,
            presentation_fps,
            reset=False,
            sequence=0,
            epoch=0,
        )
        if not seeded:
            raise ValueError(f"initial seed rejected: {self.seed_path}")
        self._notices.put(StatusNotice("ready", f"ready · {mode} execution"))

        if mode == "split":
            self._loop_split(cfg, presentation_fps)
        else:
            self._loop_sync(cfg, presentation_fps)

    def _loop_sync(self, cfg: ModelRuntimeConfig, presentation_fps: float) -> None:
        deadline = 0.0
        sequence = 1
        while not self._stop.is_set():
            sequence = self._drain_commands(cfg, presentation_fps, sequence)
            deadline = self._pace(deadline, cfg.batch_interval)
            snapshot = self.controls.consume()
            epoch = self._active_epoch
            started = time.perf_counter()
            pixels = self._backend.generate(snapshot)
            if not self._put(
                FrameBatch(
                    pixels,
                    time.perf_counter() - started,
                    sequence=sequence,
                    presentation_fps=presentation_fps,
                    epoch=epoch,
                )
            ):
                break
            sequence += 1

    def _loop_split(self, cfg: ModelRuntimeConfig, presentation_fps: float) -> None:
        slot = threading.Semaphore(1)
        submitted: queue.Queue[tuple[int, int, float]] = queue.Queue(maxsize=1)
        submit_done = threading.Event()

        def drain() -> None:
            try:
                while not submit_done.is_set() or not submitted.empty():
                    pixels = self._backend.next_pixels()
                    if pixels is None:
                        self._stop.wait(0.0005)
                        continue
                    sequence, epoch, started = submitted.get()
                    slot.release()
                    if not self._put(
                        FrameBatch(
                            pixels,
                            time.perf_counter() - started,
                            sequence=sequence,
                            presentation_fps=presentation_fps,
                            epoch=epoch,
                        )
                    ):
                        return
            except Exception as error:  # noqa: BLE001 - surface drain failures
                self._notices.put(StatusNotice("error", f"{type(error).__name__}: {error}"))
                self._stop.set()
                slot.release()

        drainer = threading.Thread(target=drain, name="quark-drain", daemon=True)
        drainer.start()
        deadline = 0.0
        sequence = 1
        try:
            while not self._stop.is_set():
                if not _acquire(slot, self._stop):
                    break
                # The drain thread releases the slot only after collecting the
                # previous frame, so the engine is quiescent here: reseeding
                # (engine.reset + append) on this thread is safe.
                sequence = self._drain_commands(cfg, presentation_fps, sequence)
                deadline = self._pace(deadline, cfg.batch_interval)
                snapshot = self.controls.consume()
                epoch = self._active_epoch
                started = time.perf_counter()
                self._backend.submit(snapshot)
                submitted.put((sequence, epoch, started))
                sequence += 1
        finally:
            submit_done.set()
            drainer.join(timeout=2.0)

    def _drain_commands(
        self,
        cfg: ModelRuntimeConfig | None,
        presentation_fps: float,
        sequence: int,
    ) -> int:
        latest: tuple[int, Path] | None = None
        while True:
            try:
                latest = self._commands.get_nowait()
            except queue.Empty:
                break
        if latest is None or cfg is None:
            return sequence
        epoch, path = latest
        self._seed(
            path,
            cfg,
            presentation_fps,
            reset=True,
            sequence=sequence,
            epoch=epoch,
        )
        return sequence + 1

    def _seed(
        self,
        path: Path,
        cfg: ModelRuntimeConfig,
        presentation_fps: float,
        *,
        reset: bool,
        sequence: int,
        epoch: int,
    ) -> bool:
        try:
            pixels, seconds = self._backend.seed_world(path, reset=reset)
        except (OSError, ValueError) as error:
            # The requested image was invalid, but this epoch is now active
            # for delivery so the previous world can keep running.
            self._active_epoch = epoch
            self._notify(f"seed rejected: {error}")
            return False
        self._active_epoch = epoch
        self._put(
            FrameBatch(
                pixels,
                seconds,
                sequence=sequence,
                presentation_fps=presentation_fps,
                seed=True,
                epoch=epoch,
            )
        )
        if reset:
            self._notify(f"world reseeded from {path.name}")
        return True

    def _pace(self, deadline: float, batch_interval: float) -> float:
        if self._uncapped:
            return 0.0
        now = time.perf_counter()
        if deadline > now:
            self._stop.wait(deadline - now)
            now = time.perf_counter()
        return max(deadline, now) + batch_interval

    def _put(self, batch: FrameBatch) -> bool:
        while not self._stop.is_set():
            if batch.epoch != self._current_epoch():
                return True  # a newer world was requested; drop this batch
            try:
                self._batches.put(batch, timeout=0.1)
                return True
            except queue.Full:
                continue
        return False

    def _current_epoch(self) -> int:
        with self._epoch_lock:
            return self._epoch

    def _notify(self, message: str) -> None:
        self._notices.put(StatusNotice("status", message))


def _acquire(slot: threading.Semaphore, stop: threading.Event) -> bool:
    while not stop.is_set():
        if slot.acquire(timeout=0.1):
            return True
    return False
