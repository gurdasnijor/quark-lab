from __future__ import annotations

import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar

import numpy as np
from PIL import Image

from quark_app.quark_backend import QuarkBackend, as_pixels, load_seed_stack
from quark_app.session import FrameBatch, WorldSession


class FakeTensor:
    def __init__(self, value: np.ndarray) -> None:
        self.value = value

    def detach(self) -> FakeTensor:
        return self

    def cpu(self) -> FakeTensor:
        return self

    def numpy(self) -> np.ndarray:
        return self.value


class FakeEngine:
    instances: ClassVar[list[FakeEngine]] = []

    def __init__(self, model: str, quant: str, **_kwargs: object) -> None:
        assert quant == "bf16"
        self.model = model
        self.controls: list[object] = []
        self.seeds: list[np.ndarray] = []
        self.resets = 0
        self.model_cfg = SimpleNamespace(
            model_type="waypoint-1.5",
            temporal_compression=4,
            inference_fps=60,
            n_frames=512,
            seed_target_size=(4, 8),
        )
        self.pending: FakeTensor | None = None
        self.instances.append(self)

    def reset(self) -> None:
        self.resets += 1

    def append_frame(self, seed: np.ndarray) -> FakeTensor:
        self.seeds.append(seed)
        return FakeTensor(seed)

    def gen_frame(self, ctrl: object) -> FakeTensor:
        self.controls.append(ctrl)
        return FakeTensor(np.zeros((4, 4, 8, 3), dtype=np.uint8))

    def submit_frame(self, ctrl: object) -> None:
        self.pending = self.gen_frame(ctrl)

    def next_pixels(self) -> FakeTensor | None:
        result = self.pending
        self.pending = None
        return result


def _session(
    seed: Path,
    *,
    engine_mode: str = "sync",
    display_fps: float | None = None,
    engine_factory=FakeEngine,
):
    backend = QuarkBackend(
        model="test-model",
        quant="bf16",
        engine_factory=engine_factory,
        ctrl_factory=lambda **values: values,
        device_fingerprint="test-device",
        device_family="metal",
    )
    return WorldSession(
        seed=seed,
        engine_mode=engine_mode,
        uncapped=True,
        display_fps=display_fps,
        backend=backend,
    )


def _next_batch(session: WorldSession, timeout: float = 2.0) -> FrameBatch:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        batch = session.poll_frame()
        if batch is not None:
            return batch
        time.sleep(0.002)
    raise AssertionError("no frame batch within timeout")


def _seed_image(path: Path, color: str) -> Path:
    Image.new("RGB", (8, 4), color).save(path)
    return path


def test_seed_stack_resizes_and_repeats(tmp_path: Path) -> None:
    path = _seed_image(tmp_path / "seed.png", "red")
    result = load_seed_stack(path, (8, 4))
    assert result.shape == (4, 4, 8, 3)
    assert result.dtype == np.uint8
    assert result.flags["C_CONTIGUOUS"]
    assert np.array_equal(result[0], result[3])


def test_as_pixels_accepts_cpu_tensor_contract() -> None:
    value = np.zeros((4, 2, 3, 3), dtype=np.uint8)
    assert as_pixels(FakeTensor(value)).shape == value.shape


def test_session_emits_seed_then_generated_batches(tmp_path: Path) -> None:
    session = _session(_seed_image(tmp_path / "seed.png", "blue"))
    session.controls.keyboard(87, True)
    session.start()
    seed_batch = _next_batch(session)
    generated_batch = _next_batch(session)
    session.close()

    assert seed_batch.seed
    assert seed_batch.pixels.shape == (4, 4, 8, 3)
    assert not generated_batch.seed
    assert generated_batch.presentation_fps == 60
    assert FakeEngine.instances[-1].controls[0]["button"] == {87}


def test_load_seed_resets_engine_and_discards_stale_frames(tmp_path: Path) -> None:
    session = _session(_seed_image(tmp_path / "first.png", "blue"))
    session.start()
    assert _next_batch(session).seed

    session.load_seed(_seed_image(tmp_path / "second.png", "green"))
    deadline = time.monotonic() + 2.0
    reseeded = None
    while time.monotonic() < deadline:
        batch = session.poll_frame()
        if batch is not None and batch.seed:
            reseeded = batch
            break
        time.sleep(0.002)
    session.close()

    assert reseeded is not None, "no reseeded batch arrived"
    engine = FakeEngine.instances[-1]
    assert engine.resets == 1, "reseed must reset the engine without reloading weights"
    assert len(engine.seeds) == 2
    # every batch the UI saw after load_seed belongs to the new world
    assert reseeded.epoch == 1


def test_load_seed_drops_in_flight_generation_and_coalesces_requests(tmp_path: Path) -> None:
    class BlockingEngine(FakeEngine):
        def __init__(self, model: str, quant: str, **kwargs: object) -> None:
            super().__init__(model, quant, **kwargs)
            self.generation_started = threading.Event()
            self.release_generation = threading.Event()

        def gen_frame(self, ctrl: object) -> FakeTensor:
            self.generation_started.set()
            assert self.release_generation.wait(timeout=2)
            return super().gen_frame(ctrl)

    session = _session(
        _seed_image(tmp_path / "first.png", "blue"),
        engine_factory=BlockingEngine,
    )
    session.start()
    assert _next_batch(session).seed
    engine = FakeEngine.instances[-1]
    assert isinstance(engine, BlockingEngine)
    assert engine.generation_started.wait(timeout=2)

    assert session.load_seed(_seed_image(tmp_path / "second.png", "green"))
    assert session.load_seed(_seed_image(tmp_path / "third.png", "red"))
    engine.release_generation.set()
    first_new_world_batch = _next_batch(session)
    session.close()

    assert first_new_world_batch.seed
    assert first_new_world_batch.epoch == 2
    assert engine.resets == 1
    assert tuple(engine.seeds[-1][0, 0, 0]) == (255, 0, 0)


def test_load_seed_rejects_missing_path_without_changing_world(tmp_path: Path) -> None:
    session = _session(_seed_image(tmp_path / "first.png", "blue"))
    assert not session.load_seed(tmp_path / "missing.png")


def test_split_session_uses_submit_and_drain(tmp_path: Path) -> None:
    session = _session(
        _seed_image(tmp_path / "seed.png", "blue"), engine_mode="split", display_fps=30
    )
    session.start()
    _next_batch(session)
    generated = _next_batch(session)
    session.close()
    assert generated.presentation_fps == 30
    assert generated.pixels.shape == (4, 4, 8, 3)


def test_error_surfaces_as_notice(tmp_path: Path) -> None:
    class ExplodingEngine(FakeEngine):
        def append_frame(self, seed: np.ndarray) -> FakeTensor:
            raise RuntimeError("boom")

    backend = QuarkBackend(
        model="test-model",
        quant="bf16",
        engine_factory=ExplodingEngine,
        ctrl_factory=lambda **values: values,
        device_fingerprint="test-device",
        device_family="metal",
    )
    session = WorldSession(
        seed=_seed_image(tmp_path / "seed.png", "blue"), uncapped=True, backend=backend
    )
    session.start()
    deadline = time.monotonic() + 2.0
    error = None
    while time.monotonic() < deadline:
        notice = session.poll_notice()
        if notice is not None and notice.kind == "error":
            error = notice
            break
        time.sleep(0.002)
    session.close()
    assert error is not None and "boom" in error.message
