# Quark local lab

A standalone native experiment surface for Overworld's Quark Waypoint engine.
It is deliberately a desktop application, not infrastructure: there is no
browser, WebRTC, video encoder, server, or network transport in the hot path.

On Apple Silicon, Quark runs the DiT through Metal/NAX and the VAE through
CoreML/Apple Neural Engine; SDL presents through its Metal renderer. The same
runner selects Quark's CUDA backend and a hardware SDL renderer on NVIDIA
Linux.

The default `Overworld/Waypoint-1.5-1B-360P` model runs at 640×360 because the
lab prioritizes responsiveness. The 720p model is available as an explicit
quality experiment.

## Set up on a Mac

Prerequisites are Apple Silicon M5 or newer, Xcode Command Line Tools, `uv`, and
enough free disk for PyTorch, model weights, and CoreML artifacts.

```sh
git clone https://github.com/gurdasnijor/quark-lab
cd quark-lab
make setup
make probe
make tune
make run
```

The repository is currently private, so clone with authenticated GitHub HTTPS
or SSH. `make run` downloads a pinned sample seed when no path is supplied. The
first model run downloads weights and prepares Quark/CoreML artifacts; later
runs reuse the Hugging Face, Quark, and `~/Library/Caches/quark-lab` caches.

`make tune` benchmarks both Quark scheduling modes and records the faster one
for the current device, model, quantization, and Quark commit. `make run` uses
that profile automatically. Run tuning again after changing any of those
inputs.

## Seed images and models

Pass any local image as the seed. It is center-cropped to the model's aspect
ratio and resized to the dimensions derived from the model configuration:

```sh
make run SEED=/absolute/path/to/seed.jpg
uv run quark-lab play ~/Pictures/scene.png
```

Use the 720p model for a quality-first experiment:

```sh
make run MODEL=Overworld/Waypoint-1.5-1B
uv run quark-lab play scene.jpg \
  --model Overworld/Waypoint-1.5-1B --size 1280x720
```

Useful performance overrides are `--engine-mode sync|split`, `--uncapped`,
`--no-vsync`, and `--quant bf16|fp8`. `auto` quantization uses BF16 on Apple
Metal and FP8 only when the CUDA device advertises FP8 E4M3 support.

For a finite smoke run that captures the first generated image and exits:

```sh
uv run quark-lab play --batches 1 --capture-first-generated
```

## Controls

- Click the window to capture the mouse.
- WASD, letter and number keys, arrows, Space, Shift, Control, Alt, Tab, mouse
  buttons, relative motion, and the wheel feed Waypoint's controller input.
- Escape releases a captured mouse; press it again to quit.
- F12 saves a PNG under `captures/`.

Waypoint 1.5 emits four decoded subframes per model step. At the model's nominal
60 presentation fps that means 15 fresh controller samples per second. The
queue is bounded to one batch, and input is sampled immediately before model
submission, to avoid accumulating stale interactive work.

## Architecture

```text
SDL input snapshot -> dedicated model thread -> Quark Engine
                                             -> Metal/NAX DiT (Mac)
                                             -> CoreML/ANE VAE (Mac)
                                             -> CPU uint8 RGB batch
                    <- bounded depth-1 queue <-+
SDL Metal texture upload -> native window presentation
```

Model ownership stays on one dedicated thread. Configuration supplies seed
dimensions, temporal compression, context length, and presentation rate rather
than duplicating those facts in the application. The lab owns its TAEHV and
tuning caches, copies returned frames before the engine can reuse buffers, and
prints the complete device/model/build selection at startup.

These contracts follow the useful parts of Overworld's Biome Quark integration
on `feat/quark-engine-macos-v2`: platform dispatch through `Engine`, BF16 on
Apple, dedicated device-thread ownership, application-owned cache paths,
explicit buffer lifetime, and model-derived timing. They belong here because
they are application/runtime concerns; the infra repository should only own a
deployment if this lab eventually becomes a service.

## Measured performance

Run the decode-inclusive benchmark without presentation:

```sh
make tune
uv run quark-lab bench --warmup 3 --batches 60 --engine-mode both --json
```

On an M5 Pro with the pinned Quark revision and the 360p model, a cached 30-step
run measured:

| Engine path | Mean batch | p95 batch | Decoded RGB fps |
|---|---:|---:|---:|
| synchronous | 95.3 ms | 97.6 ms | 42.0 |
| split submit/drain | 101.8 ms | 103.9 ms | 41.7 |

The tuner therefore selected synchronous execution for this exact machine.
That is consistent with Quark's own observation that split scheduling can add
CoreML/host contention at 360p. The native window measured only 0.405 ms mean
for SDL texture upload plus presentation, so inference and decode—not the
surface—are the current bottleneck. Treat all numbers as orientation, not a
hardware compatibility promise.

Quark currently returns CPU-backed `uint8` RGB after CoreML decode. SDL uploads
that buffer once to a streaming texture. A true zero-copy path would require
Quark to expose a Metal texture or `IOSurface`; it is not useful to add more
presentation complexity before that API exists.

## Develop against Quark

The engine dependency is pinned to commit
`e2a14aab7c7ce47b40d412b0848ca9b202f6d9b3`. To use a local Quark checkout:

```sh
quark_repo="$(ghq list -p -e github.com/Overworldai/quark)"
uv pip install --python .venv/bin/python --editable "${quark_repo}[engine]"
```

Edit this repository for windowing, controls, scheduling, seed processing, and
benchmark behavior. Edit the Quark checkout for engine, Metal/NAX, CoreML, or
model-loading changes. Running `uv sync` restores the pinned Quark dependency.

## NVIDIA Linux portability

The Python runtime and lock file are platform-aware: Quark builds its Metal
extension only on macOS and resolves its CUDA stack on x86_64 Linux. Run the
same `make setup`, `make probe`, `make tune`, and `make run` sequence on a
supported NVIDIA host. The dependency graph is checked for Linux in
development, but the GPU runtime still needs certification on the target card
and driver.

The portable NVIDIA surface also stages CPU RGB before SDL upload; it is not a
CUDA graphics-interop implementation. Quark does not currently implement prompt
conditioning, so this lab intentionally has no prompt input.

Quark is GPL-3.0-or-later, and this lab uses the same license.
