from __future__ import annotations

import json
import statistics
import time
from pathlib import Path

from quark_lab.runtime import as_pixels, load_seed_stack


def benchmark(
    *,
    model: str,
    quant: str,
    seed: Path,
    size: tuple[int, int],
    warmup: int,
    batches: int,
    json_output: bool,
) -> None:
    from quark import CtrlInput, Engine

    started = time.perf_counter()
    engine = Engine(model, quant=quant)
    model_load_seconds = time.perf_counter() - started

    seed_stack = load_seed_stack(seed, size)
    started = time.perf_counter()
    as_pixels(engine.append_frame(seed_stack))
    seed_seconds = time.perf_counter() - started

    for _ in range(warmup):
        as_pixels(engine.gen_frame(CtrlInput()))

    samples: list[float] = []
    subframes = 0
    for _ in range(batches):
        started = time.perf_counter()
        pixels = as_pixels(engine.gen_frame(CtrlInput()))
        samples.append(time.perf_counter() - started)
        subframes += int(pixels.shape[0])

    elapsed = sum(samples)
    sorted_ms = sorted(sample * 1000.0 for sample in samples)
    p95_index = max(0, min(len(sorted_ms) - 1, round(0.95 * len(sorted_ms)) - 1))
    result = {
        "model": model,
        "quant": quant,
        "size": f"{size[0]}x{size[1]}",
        "model_load_seconds": round(model_load_seconds, 3),
        "seed_seconds": round(seed_seconds, 3),
        "warmup_batches": warmup,
        "measured_batches": batches,
        "mean_batch_ms": round(statistics.fmean(sorted_ms), 3),
        "median_batch_ms": round(statistics.median(sorted_ms), 3),
        "p95_batch_ms": round(sorted_ms[p95_index], 3),
        "subframe_fps": round(subframes / elapsed, 3),
    }
    if json_output:
        print(json.dumps(result, indent=2))
        return
    print(f"model             {result['model']}")
    print(f"quantization      {result['quant']}")
    print(f"resolution        {result['size']}")
    print(f"load / seed       {result['model_load_seconds']}s / {result['seed_seconds']}s")
    print(
        "batch latency     "
        f"{result['mean_batch_ms']}ms mean · {result['median_batch_ms']}ms median · "
        f"{result['p95_batch_ms']}ms p95"
    )
    print(f"decoded RGB rate  {result['subframe_fps']} fps")
