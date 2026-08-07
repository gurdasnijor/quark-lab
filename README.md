# Quark App

Play Overworld's Waypoint world model natively — an image becomes an
explorable, steerable world.

```sh
git clone https://github.com/gurdasnijor/quark-lab
cd quark-lab
uv run quark
```

That's the whole setup: `uv run` creates the environment, installs the
project, downloads a sample seed and the model weights on first launch, and
opens the window. Start with the bundled sample world, then **drop any image
onto the window to create your own** — no restart, no reload.

```sh
uv run quark ~/Pictures/scene.png     # or start from your own image
```

Prerequisites: [`uv`](https://docs.astral.sh/uv/), plus Apple Silicon (M5 or
newer, Xcode Command Line Tools) or NVIDIA Linux (recent driver; fp8 needs
≥ 550 series). The repository is currently private, so clone with
authenticated HTTPS or SSH.

## Controls

| Input | Effect |
|---|---|
| click | capture the mouse; steer with mouse + WASD/letters/digits/arrows/Space/wheel |
| Esc | release the mouse · press again to quit |
| drop an image | restart the world from that picture (no model reload) |
| O | choose a new seed image with the native file picker |
| F1 | show/hide the controls overlay (shown on launch, fades once you play) |
| F2 | diagnostics overlay: model/presented fps, upload time, backend selection |
| F12 | save a PNG under `captures/` |

The default model is `Overworld/Waypoint-1.5-1B-360P` (640×360), chosen for
responsiveness; pass `--model Overworld/Waypoint-1.5-1B` for the 720p
quality-first experiment. Quantization and execution mode are selected
automatically from your hardware.

## Advanced

```sh
uv run quark benchmark     # measure generation/decode; saves the tuning profile
uv run quark diagnose      # device, renderer, quantization, and cache facts
```

`benchmark` measures both Quark scheduling modes and records the faster one
for this exact device, model, quantization, and Quark commit; the app uses
that profile automatically (and defaults to sync when none exists). Re-run it
after changing any of those inputs. Developer flags (`--quant`, engine mode,
and batch counts) live on `benchmark`, not on the app. Resolution is selected
by the model; resizing a seed cannot change the model's output geometry.

## Architecture

```text
SDL UI (ui.py)
  │  load_seed(path) / controls / close()
  ▼
WorldSession (session.py)      one dedicated model thread; commands, epochs,
  │                            frame delivery and backpressure live here
  ▼
QuarkBackend (quark_backend.py) every Quark-specific detail: engine calls,
  │                             model config, caches, tuning profiles, seed
  ▼                             conversion (the CUDA buffer boundary)
quark.Engine
```

The UI never sees threads, queues, engine modes, cache paths, or Quark
tensors. Dropping an image calls `session.load_seed(path)`, which immediately
invalidates queued and in-flight output. The model thread finishes its current
call, resets Quark on the thread that owns the engine, and encodes the new seed
without reloading weights. Only then does the new epoch begin presenting.

Waypoint 1.5 emits four decoded subframes per model step. At the model's
nominal 60 presentation fps that means 15 fresh controller samples per second.
The frame queue is bounded to one batch, and input is sampled immediately
before model submission, to avoid accumulating stale interactive work.

On Apple Silicon, Quark runs the DiT through Metal/NAX and the VAE through
CoreML/Apple Neural Engine; SDL presents through its Metal renderer. The same
app selects Quark's CUDA backend and a hardware SDL renderer on NVIDIA Linux.

## Measured performance

On an M5 Pro with the pinned Quark revision and the 360p model, a cached
30-step run measured:

| Engine path | Mean batch | p95 batch | Decoded RGB fps |
|---|---:|---:|---:|
| synchronous | 95.3 ms | 97.6 ms | 42.0 |
| split submit/drain | 101.8 ms | 103.9 ms | 41.7 |

The native window measured only 0.405 ms mean for SDL texture upload plus
presentation, so inference and decode — not the surface — are the current
bottleneck. Treat all numbers as orientation, not a hardware compatibility
promise.

Quark currently returns CPU-backed `uint8` RGB after CoreML decode. SDL
uploads that buffer once to a streaming texture. A true zero-copy path would
require Quark to expose a Metal texture or `IOSurface`; it is not useful to
add presentation complexity before that API exists.

## Development

```sh
uv run pytest                          # unit suite (no GPU or model needed)
uv run ruff check src tests           # lint
uv run ruff format src tests          # format
```

The engine dependency is pinned to commit
`e2a14aab7c7ce47b40d412b0848ca9b202f6d9b3`. To use a local Quark checkout:

```sh
quark_repo="$(ghq list -p -e github.com/Overworldai/quark)"
uv pip install --python .venv/bin/python --editable "${quark_repo}[engine]"
```

Edit this repository for windowing, controls, session behavior, seed
processing, and benchmark behavior. Edit the Quark checkout for engine,
Metal/NAX, CoreML, or model-loading changes. `uv sync` restores the pinned
Quark dependency.

Quark is GPL-3.0-or-later, and this app uses the same license.
