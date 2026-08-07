"""Entry point: `uv run quark` launches the app; benchmark/diagnose are
advanced subcommands. Backend and quantization default from hardware; model
choice implicitly selects resolution."""

from __future__ import annotations

import argparse
import os
import platform
import sys
from pathlib import Path

from quark_app.quark_backend import DEFAULT_MODEL, resolve_quant, resolve_seed
from quark_app.session import WorldSession

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

SUBCOMMANDS = ("benchmark", "diagnose")


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] in SUBCOMMANDS:
        _require_supported_platform()
        if argv[0] == "benchmark":
            from quark_app.tools.benchmark import main as benchmark_main

            benchmark_main(argv[1:])
        else:
            from quark_app.tools.diagnose import main as diagnose_main

            diagnose_main(argv[1:])
        return
    _launch(_parser().parse_args(argv))


def _launch(args: argparse.Namespace) -> None:
    _require_supported_platform()
    from quark_app.ui import run_app

    seed = resolve_seed(args.seed)
    session = WorldSession(
        seed=seed,
        model=args.model,
        quant=resolve_quant("auto"),
        mouse_sensitivity=args.mouse_sensitivity,
    )
    run_app(
        session=session,
        capture_dir=args.capture_dir,
        max_batches=args.batches,
        capture_first_generated=args.capture_first_generated,
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="quark",
        description=(
            "Interactive Waypoint world model. Starts with a bundled sample world; "
            "drop any image onto the window to create your own. "
            "Advanced: `quark benchmark`, `quark diagnose`."
        ),
    )
    parser.add_argument(
        "seed", nargs="?", type=Path, help="optional seed image (drag & drop works too)"
    )
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Hugging Face model id")
    parser.add_argument("--mouse-sensitivity", type=float, default=0.002)
    parser.add_argument("--capture-dir", type=Path, default=Path("captures"))
    # Smoke-test hooks for GPU certification runs; not part of the normal UI.
    parser.add_argument("--batches", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--capture-first-generated", action="store_true", help=argparse.SUPPRESS)
    return parser


def _require_supported_platform() -> None:
    apple_silicon = sys.platform == "darwin" and platform.machine() == "arm64"
    if not apple_silicon and not sys.platform.startswith("linux"):
        raise SystemExit("quark supports Apple Silicon macOS and NVIDIA Linux")
