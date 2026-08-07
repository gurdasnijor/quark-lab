# Quark local lab

A local, native experiment surface for Overworld's Quark Waypoint engine. On
Apple Silicon it uses Quark's Metal/NAX DiT backend, CoreML/Apple Neural Engine
VAE, and SDL's Metal renderer. The same runner selects Quark's CUDA backend and
an accelerated SDL renderer on NVIDIA Linux. There is no browser, WebRTC,
video encoder, server, or network transport in the hot path.

The default model is `Overworld/Waypoint-1.5-1B-360P` at 640×360 because this
lab prioritizes throughput. The 720p model is available as an explicit quality
experiment.

## Mac prerequisites

- Apple Silicon M5 or newer
- Xcode Command Line Tools (`xcode-select --install`)
- `uv`
- enough free disk for Quark, PyTorch, model weights, and CoreML artifacts

## Set up

```sh
cd apps/quark-lab
make setup
make probe
make run
```

`make run` downloads a pinned sample seed if no path is supplied. The first
model run downloads weights and CoreML packages and performs Quark autotuning,
so the initial frame is not a steady-state measurement. Caches survive later
runs under Hugging Face's cache, `~/.cache/quark`, and
`~/Library/Caches/quark-lab`.

Use your own seed or switch resolution/model:

```sh
make run SEED=/absolute/path/to/seed.jpg
make run MODEL=Overworld/Waypoint-1.5-1B
uv run quark-lab play seed.jpg --model Overworld/Waypoint-1.5-1B --size 1280x720
```

For a finite smoke run that saves the first generated frame and exits:

```sh
uv run quark-lab play --batches 1 --capture-first-generated
```

The Quark dependency is pinned to commit
`e2a14aab7c7ce47b40d412b0848ca9b202f6d9b3`. To develop against a local Quark
checkout after `make setup`:

```sh
quark_repo="$(ghq list -p -e github.com/Overworldai/quark)"
uv pip install --python .venv/bin/python --editable "${quark_repo}[engine]"
```

Re-running `uv sync` restores the pinned dependency.

## NVIDIA Linux portability

This is one Python code path, not a separate streaming service or Mac-only
frontend. On a Linux machine with a supported NVIDIA GPU and driver, copy or
check out the repository and run the same `make setup`, `make probe`, and
`make run` commands. `--quant auto` chooses BF16 on Apple Metal and FP8 on a
CUDA device that advertises FP8 E4M3 support; `--quant bf16` is the explicit
fallback. SDL selects the first hardware renderer rather than requiring Metal.

The app currently stages Quark's output through CPU RGB before SDL uploads it,
which favors portability over CUDA/OpenGL interop. That is sufficient for a
local NVIDIA experiment surface, but it is not a zero-copy NVIDIA presentation
path. The `uv.lock` is platform-aware; Quark compiles its Metal extension only
on macOS and uses its CUDA implementation on Linux.

## Controls

- Click the window to capture the mouse.
- WASD, letter/number keys, arrows, Space, Shift, Control, Alt, Tab, mouse
  buttons, relative mouse motion, and the wheel feed Waypoint's controller
  conditioning.
- Escape releases a captured mouse. Press Escape again to quit.
- F12 saves a PNG under `captures/`.

Quark samples input once per generated four-subframe batch, or nominally 15
control samples per second for a 60 fps model. The generation queue is bounded
to one batch to keep interactive input latency predictable.

## Measure the model separately from presentation

Run the decode-inclusive, display-free benchmark:

```sh
make bench
uv run quark-lab bench --batches 60 --json
```

The result reports generation plus VAE decode latency and decoded RGB subframe
FPS. The window title separately reports generated and presented FPS, so
display pacing is not mistaken for model speed. FPS is an observation, not a
launch gate for this lab.

An initial cached run on an M5 Pro with the pinned Quark revision produced 30
four-frame 360P batches at 95.2 ms mean / 97.6 ms p95, or 42.0 decoded RGB fps.
The first uncached seed/autotune took about 271 seconds; the next cached seed
took 0.24 seconds. Treat these as one-machine orientation numbers, not a
compatibility promise.

## Render path and current limit

On macOS, Quark currently returns a CPU-backed `uint8` RGB tensor after the
CoreML decode. SDL uploads that buffer once into a streaming texture and the
native accelerated renderer presents it through Metal with optional vsync.
This is the shortest practical path with Quark's public API, but it is not
zero-copy: eliminating the final CPU-to-GPU upload requires Quark to expose a
Metal texture or `IOSurface` from its decoder. The portable NVIDIA path also
uses CPU RGB staging until the lab grows an explicit CUDA graphics interop
adapter.

Quark does not yet implement prompt conditioning, so this lab intentionally
has no prompt input. Its dependency is GPL-3.0-or-later, and this lab uses the
same license.
