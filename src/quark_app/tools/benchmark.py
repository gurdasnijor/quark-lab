from __future__ import annotations

import argparse
import json
import queue
import statistics
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from quark_app.quark_backend import (
    DEFAULT_MODEL,
    PerformanceProfile,
    as_pixels,
    cache_root,
    load_seed_stack,
    quark_build,
    resolve_quant,
    resolve_seed,
    runtime_config,
    save_profile,
)


@dataclass(frozen=True)
class ModeResult:
    mode: str
    measured_batches: int
    subframes_per_batch: int
    mean_batch_ms: float
    median_batch_ms: float
    p95_batch_ms: float
    subframe_fps: float


def benchmark(
    *,
    model: str,
    quant: str,
    seed: Path,
    size: tuple[int, int] | None,
    warmup: int,
    batches: int,
    engine_mode: str,
    json_output: bool,
) -> None:
    from quark import CtrlInput, Engine
    from quark.device import current_device

    root = cache_root()
    build = quark_build()
    device = current_device()
    started = time.perf_counter()
    engine = Engine(model, quant=quant, taehv_cache_dir=root / "taehv")
    model_load_seconds = time.perf_counter() - started
    cfg = runtime_config(engine, size)
    seed_stack = load_seed_stack(seed, cfg.seed_size, cfg.temporal_compression)

    modes = ("sync", "split") if engine_mode == "both" else (engine_mode,)
    results: list[ModeResult] = []
    seed_seconds = 0.0
    for mode in modes:
        engine.reset()
        started = time.perf_counter()
        as_pixels(engine.append_frame(seed_stack))
        seed_seconds = time.perf_counter() - started
        for _ in range(warmup):
            as_pixels(engine.gen_frame(CtrlInput()))
        if mode == "split":
            results.append(_measure_split(engine, CtrlInput, batches, cfg.temporal_compression))
        else:
            results.append(_measure_sync(engine, CtrlInput, batches, cfg.temporal_compression))

    recommended = max(results, key=lambda result: result.subframe_fps).mode
    profile_path = None
    if len(results) == 2:
        by_mode = {result.mode: result for result in results}
        profile = PerformanceProfile(
            device=device.fingerprint(),
            model=model,
            quant=quant,
            quark_commit=build.commit,
            recommended_mode=recommended,
            sync_subframe_fps=by_mode["sync"].subframe_fps,
            split_subframe_fps=by_mode["split"].subframe_fps,
        )
        profile_path = save_profile(root, profile)

    report = {
        "model": model,
        "quant": quant,
        "device": device.fingerprint(),
        "quark_version": build.version,
        "quark_commit": build.commit,
        "model_load_seconds": round(model_load_seconds, 3),
        "seed_seconds": round(seed_seconds, 3),
        "config": cfg.as_dict(),
        "warmup_batches": warmup,
        "results": [asdict(result) for result in results],
        "recommended_mode": recommended,
        "profile_path": str(profile_path) if profile_path else None,
    }
    if json_output:
        print(json.dumps(report, indent=2))
        return
    print(f"model             {model}")
    print(f"device            {device.fingerprint()}")
    print(f"quark             {build.version}@{(build.commit or 'unknown')[:8]}")
    print(f"quantization      {quant}")
    print(f"resolution        {cfg.seed_size[0]}x{cfg.seed_size[1]}")
    print(f"load / seed       {model_load_seconds:.3f}s / {seed_seconds:.3f}s")
    for result in results:
        print(
            f"{result.mode:18} {result.mean_batch_ms:.3f}ms mean · "
            f"{result.p95_batch_ms:.3f}ms p95 · {result.subframe_fps:.3f} RGB fps"
        )
    print(f"recommended       {recommended}")
    if profile_path:
        print(f"saved profile     {profile_path}")


def _measure_sync(engine: object, ctrl_factory: type, count: int, subframes: int) -> ModeResult:
    samples: list[float] = []
    started_all = time.perf_counter()
    for _ in range(count):
        started = time.perf_counter()
        as_pixels(engine.gen_frame(ctrl_factory()))  # type: ignore[attr-defined]
        samples.append(time.perf_counter() - started)
    elapsed = time.perf_counter() - started_all
    return _result("sync", samples, elapsed, count, subframes)


def _measure_split(engine: object, ctrl_factory: type, count: int, subframes: int) -> ModeResult:
    slot = threading.Semaphore(1)
    metadata: queue.Queue[float] = queue.Queue(maxsize=1)
    samples: list[float] = []
    errors: list[BaseException] = []
    submit_done = threading.Event()

    def submit() -> None:
        try:
            for _ in range(count):
                slot.acquire()
                started = time.perf_counter()
                engine.submit_frame(ctrl_factory())  # type: ignore[attr-defined]
                metadata.put(started)
        except BaseException as error:  # noqa: BLE001 - re-raise cross-thread below
            errors.append(error)
        finally:
            submit_done.set()

    def drain() -> None:
        try:
            while len(samples) < count:
                pixels = engine.next_pixels()  # type: ignore[attr-defined]
                if pixels is None:
                    if submit_done.is_set() and metadata.empty():
                        return
                    time.sleep(0.0005)
                    continue
                started = metadata.get()
                slot.release()
                as_pixels(pixels)
                samples.append(time.perf_counter() - started)
        except BaseException as error:  # noqa: BLE001 - re-raise cross-thread below
            errors.append(error)
            slot.release()

    started_all = time.perf_counter()
    drain_thread = threading.Thread(target=drain, name="benchmark-drain")
    submit_thread = threading.Thread(target=submit, name="benchmark-submit")
    drain_thread.start()
    submit_thread.start()
    submit_thread.join()
    drain_thread.join()
    elapsed = time.perf_counter() - started_all
    if errors:
        raise errors[0]
    if len(samples) != count:
        raise RuntimeError(f"split benchmark drained {len(samples)} of {count} batches")
    return _result("split", samples, elapsed, count, subframes)


def _result(
    mode: str,
    samples: list[float],
    elapsed: float,
    count: int,
    subframes: int,
) -> ModeResult:
    sorted_ms = sorted(sample * 1000.0 for sample in samples)
    p95_index = max(0, min(len(sorted_ms) - 1, round(0.95 * len(sorted_ms)) - 1))
    return ModeResult(
        mode=mode,
        measured_batches=count,
        subframes_per_batch=subframes,
        mean_batch_ms=round(statistics.fmean(sorted_ms), 3),
        median_batch_ms=round(statistics.median(sorted_ms), 3),
        p95_batch_ms=round(sorted_ms[p95_index], 3),
        subframe_fps=round(count * subframes / elapsed, 3),
    )


def main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(
        prog="quark benchmark",
        description="Measure Quark generation/decode and save the auto-tuning profile",
    )
    parser.add_argument("seed", nargs="?", type=Path, help="seed image (cached sample if omitted)")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--quant", choices=("auto", "bf16", "fp8"), default="auto")
    parser.add_argument("--size", type=_size, help="seed/output size override, WIDTHxHEIGHT")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--batches", type=int, default=30)
    parser.add_argument(
        "--engine-mode",
        choices=("both", "sync", "split"),
        default="both",
        help="'both' measures both modes and saves the tuning profile",
    )
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    benchmark(
        model=args.model,
        quant=resolve_quant(args.quant),
        seed=resolve_seed(args.seed),
        size=args.size,
        warmup=args.warmup,
        batches=args.batches,
        engine_mode=args.engine_mode,
        json_output=args.json,
    )


def _size(value: str) -> tuple[int, int]:
    try:
        width, height = (int(part) for part in value.lower().split("x", maxsplit=1))
    except (TypeError, ValueError):
        raise argparse.ArgumentTypeError("size must be WIDTHxHEIGHT, for example 640x360")
    if width <= 0 or height <= 0 or width % 2 or height % 2:
        raise argparse.ArgumentTypeError("width and height must be positive even integers")
    return width, height
