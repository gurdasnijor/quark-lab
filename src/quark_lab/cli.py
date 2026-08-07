from __future__ import annotations

import argparse
import os
import platform
import queue
import sys
import threading
from pathlib import Path

from quark_lab.model_config import cache_root, quark_build
from quark_lab.runtime import DEFAULT_MODEL, GenerationWorker, resolve_seed

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")


def main() -> None:
    args = _parser().parse_args()
    if args.command == "probe":
        _probe()
    elif args.command == "bench":
        _bench(args)
    else:
        _play(args)


def _play(args: argparse.Namespace) -> None:
    _require_supported_platform()
    from quark_lab.controls import ControllerState
    from quark_lab.display import run_native_window

    seed = resolve_seed(args.seed)
    controls = ControllerState(mouse_sensitivity=args.mouse_sensitivity)
    stop = threading.Event()
    batches = queue.Queue(maxsize=1)
    notices = queue.SimpleQueue()
    worker = GenerationWorker(
        model=args.model,
        quant=_resolve_quant(args.quant),
        seed=seed,
        size_override=args.size,
        display_fps=args.display_fps,
        engine_mode=args.engine_mode,
        uncapped=args.uncapped,
        controls=controls,
        stop=stop,
        batches=batches,
        notices=notices,
    )
    run_native_window(
        worker=worker,
        controls=controls,
        stop=stop,
        batches=batches,
        notices=notices,
        vsync=not args.no_vsync,
        capture_dir=args.capture_dir,
        max_batches=args.batches,
        capture_first_generated=args.capture_first_generated,
    )


def _bench(args: argparse.Namespace) -> None:
    _require_supported_platform()
    from quark_lab.benchmark import benchmark

    benchmark(
        model=args.model,
        quant=_resolve_quant(args.quant),
        seed=resolve_seed(args.seed),
        size=args.size,
        warmup=args.warmup,
        batches=args.batches,
        engine_mode=args.engine_mode,
        json_output=args.json,
    )


def _probe() -> None:
    _require_supported_platform()
    from pygame._sdl2 import get_drivers
    from quark.device import current_device

    device = current_device()
    build = quark_build()
    render_drivers = [driver.name for driver in get_drivers()]
    print(f"{platform.system()} {platform.release()} · {platform.machine()}")
    print(f"{device.caps.name} · {device.caps.family.value} · {device.caps.arch_tag}")
    if device.caps.family.value == "metal":
        print(f"Metal 4: {device.caps.supports_metal4} · NAX: {device.caps.supports_nax}")
    else:
        print(f"graph capture: {device.caps.supports_graph_capture}")
    print(f"BF16 MMA: {device.caps.supports_bf16_mma} · fingerprint: {device.fingerprint()}")
    print(f"FP8 E4M3: {device.caps.supports_fp8_e4m3} · auto quant: {_resolve_quant('auto')}")
    print(f"SDL renderers: {', '.join(render_drivers)}")
    print(f"Quark: {build.version}@{(build.commit or 'unknown')[:8]}")
    print(f"Lab cache: {cache_root()}")


def _require_supported_platform() -> None:
    apple_silicon = sys.platform == "darwin" and platform.machine() == "arm64"
    if not apple_silicon and not sys.platform.startswith("linux"):
        raise SystemExit("quark-lab supports Apple Silicon macOS and NVIDIA Linux")


def _resolve_quant(requested: str) -> str:
    if requested != "auto":
        return requested
    from quark.device import current_device

    return "fp8" if current_device().caps.supports_fp8_e4m3 else "bf16"


def _size(value: str) -> tuple[int, int]:
    try:
        width, height = (int(part) for part in value.lower().split("x", maxsplit=1))
    except (TypeError, ValueError):
        raise argparse.ArgumentTypeError("size must be WIDTHxHEIGHT, for example 640x360")
    if width <= 0 or height <= 0 or width % 2 or height % 2:
        raise argparse.ArgumentTypeError("width and height must be positive even integers")
    return width, height


def _common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "seed", nargs="?", type=Path, help="seed image (uses a cached sample if omitted)"
    )
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Hugging Face model id")
    parser.add_argument("--size", type=_size, help="seed/output size override, WIDTHxHEIGHT")
    parser.add_argument(
        "--quant",
        choices=("auto", "bf16", "fp8"),
        default="auto",
        help="weight/compute quantization (auto follows device capabilities)",
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Native Quark world-model lab")
    commands = parser.add_subparsers(dest="command", required=True)

    play = commands.add_parser("play", help="open the native accelerated interactive window")
    _common(play)
    play.add_argument("--display-fps", type=_positive_float, help="override model presentation FPS")
    play.add_argument("--mouse-sensitivity", type=_positive_float, default=0.002)
    play.add_argument(
        "--engine-mode",
        choices=("auto", "sync", "split"),
        default="auto",
        help="auto uses this device/model's saved tuning result, then falls back to sync",
    )
    play.add_argument("--uncapped", action="store_true", help="generate without model-FPS pacing")
    play.add_argument("--no-vsync", action="store_true", help="disable SDL renderer vsync")
    play.add_argument("--capture-dir", type=Path, default=Path("captures"))
    play.add_argument(
        "--batches", type=_positive_int, help="stop after this many generated batches"
    )
    play.add_argument("--capture-first-generated", action="store_true")

    bench = commands.add_parser("bench", help="measure Quark generation and decode without display")
    _common(bench)
    bench.add_argument("--warmup", type=_nonnegative_int, default=3)
    bench.add_argument("--batches", type=_positive_int, default=30)
    bench.add_argument(
        "--engine-mode",
        choices=("both", "sync", "split"),
        default="both",
        help="benchmark both modes to save an auto-tuning profile",
    )
    bench.add_argument("--json", action="store_true")

    commands.add_parser("probe", help="verify the Quark and SDL device paths")
    return parser


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be greater than zero")
    return parsed


def _nonnegative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("value must be zero or greater")
    return parsed


def _positive_float(value: str) -> float:
    parsed = float(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be greater than zero")
    return parsed
