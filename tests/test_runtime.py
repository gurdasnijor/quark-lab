from __future__ import annotations

import queue
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar

import numpy as np
from PIL import Image

from quark_lab.controls import ControllerState
from quark_lab.runtime import GenerationWorker, as_pixels, load_seed_stack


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
        self.model_cfg = SimpleNamespace(
            model_type="waypoint-1.5",
            temporal_compression=4,
            inference_fps=60,
            n_frames=512,
        )
        self.pending: FakeTensor | None = None
        self.instances.append(self)

    def append_frame(self, seed: np.ndarray) -> FakeTensor:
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


def test_seed_stack_resizes_and_repeats(tmp_path: Path) -> None:
    path = tmp_path / "seed.png"
    Image.new("RGB", (10, 10), "red").save(path)
    result = load_seed_stack(path, (8, 4))
    assert result.shape == (4, 4, 8, 3)
    assert result.dtype == np.uint8
    assert np.array_equal(result[0], result[3])


def test_as_pixels_accepts_cpu_tensor_contract() -> None:
    value = np.zeros((4, 2, 3, 3), dtype=np.uint8)
    assert as_pixels(FakeTensor(value)).shape == value.shape


def test_worker_emits_seed_and_generated_batch(tmp_path: Path) -> None:
    path = tmp_path / "seed.png"
    Image.new("RGB", (8, 4), "blue").save(path)
    controls = ControllerState()
    controls.keyboard(87, True)
    stop = threading.Event()
    batches = queue.Queue(maxsize=2)
    notices = queue.SimpleQueue()
    worker = GenerationWorker(
        model="test-model",
        quant="bf16",
        seed=path,
        size_override=(8, 4),
        display_fps=None,
        engine_mode="sync",
        uncapped=True,
        controls=controls,
        stop=stop,
        batches=batches,
        notices=notices,
        engine_factory=FakeEngine,
        ctrl_factory=lambda **values: values,
    )
    worker.start()
    seed_batch = batches.get(timeout=2)
    generated_batch = batches.get(timeout=2)
    stop.set()
    worker.join(timeout=2)

    assert seed_batch.seed
    assert seed_batch.pixels.shape == (4, 4, 8, 3)
    assert not generated_batch.seed
    assert generated_batch.presentation_fps == 60
    assert FakeEngine.instances[-1].controls[0]["button"] == {87}


def test_split_worker_uses_submit_and_drain(tmp_path: Path) -> None:
    path = tmp_path / "seed.png"
    Image.new("RGB", (8, 4), "blue").save(path)
    stop = threading.Event()
    batches = queue.Queue(maxsize=2)
    worker = GenerationWorker(
        model="test-model",
        quant="bf16",
        seed=path,
        size_override=(8, 4),
        display_fps=30,
        engine_mode="split",
        uncapped=True,
        controls=ControllerState(),
        stop=stop,
        batches=batches,
        notices=queue.SimpleQueue(),
        engine_factory=FakeEngine,
        ctrl_factory=lambda **values: values,
    )
    worker.start()
    batches.get(timeout=2)
    generated = batches.get(timeout=2)
    stop.set()
    worker.join(timeout=2)
    assert generated.presentation_fps == 30
    assert generated.pixels.shape == (4, 4, 8, 3)
