from __future__ import annotations

import queue
import sys
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import numpy as np

from quark_lab.controls import ControllerState
from quark_lab.runtime import FrameBatch, GenerationWorker, RuntimeNotice


def run_native_window(
    *,
    worker: GenerationWorker,
    controls: ControllerState,
    stop: threading.Event,
    batches: queue.Queue[FrameBatch],
    notices: queue.SimpleQueue[RuntimeNotice],
    vsync: bool,
    capture_dir: Path,
    max_batches: int | None,
    capture_first_generated: bool,
) -> None:
    import pygame
    from pygame._sdl2 import get_drivers
    from pygame._sdl2.video import Renderer, Texture, Window

    pygame.init()
    window = Window(
        "Quark Lab · starting",
        size=(960, 540),
        resizable=True,
        allow_high_dpi=True,
    )
    drivers = list(get_drivers())
    renderer_index = _renderer_index([driver.name for driver in drivers])
    if renderer_index is None:
        pygame.quit()
        raise RuntimeError("SDL2 did not expose an accelerated renderer")
    renderer = Renderer(window, index=renderer_index, accelerated=True, vsync=vsync)
    renderer.draw_color = (0, 0, 0, 255)
    renderer.clear()
    renderer.present()

    worker.start()
    texture: Texture | None = None
    texture_size: tuple[int, int] | None = None
    pending: deque[tuple[np.ndarray, bool, float]] = deque()
    latest: np.ndarray | None = None
    generation_samples: deque[float] = deque(maxlen=60)
    render_samples: deque[float] = deque(maxlen=120)
    subframes_per_batch = 4
    presented = 0
    presented_since_title = 0
    title_started = time.perf_counter()
    next_frame_at = title_started
    interval = 1.0 / 60.0
    captured = False
    status = "starting"
    generated_batches = 0
    stop_after_pending = False
    first_generated_captured = False
    key_map = _key_map(pygame)
    clock = pygame.time.Clock()

    try:
        while True:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    stop.set()
                elif event.type in (pygame.KEYDOWN, pygame.KEYUP):
                    pressed = event.type == pygame.KEYDOWN
                    if pressed and event.key == pygame.K_ESCAPE:
                        if captured:
                            captured = False
                            pygame.event.set_grab(False)
                            pygame.mouse.set_visible(True)
                            controls.release_all()
                        else:
                            stop.set()
                        continue
                    if pressed and event.key == pygame.K_F12 and latest is not None:
                        _capture(pygame, latest, capture_dir)
                        status = f"captured frame in {capture_dir}"
                        continue
                    if code := key_map.get(event.key):
                        controls.keyboard(code, pressed)
                elif event.type == pygame.MOUSEBUTTONDOWN:
                    if not captured:
                        captured = True
                        pygame.event.set_grab(True)
                        pygame.mouse.set_visible(False)
                        pygame.mouse.get_rel()
                    elif event.button in (1, 2, 3):
                        controls.keyboard(event.button, True)
                elif event.type == pygame.MOUSEBUTTONUP and captured:
                    if event.button in (1, 2, 3):
                        controls.keyboard(event.button, False)
                elif event.type == pygame.MOUSEMOTION and captured:
                    controls.mouse_relative(*event.rel)
                elif event.type == pygame.MOUSEWHEEL:
                    controls.scroll(event.y)

            while True:
                try:
                    notice = notices.get_nowait()
                except queue.Empty:
                    break
                status = notice.message
                print(f"[quark-lab] {status}", flush=True)
                if notice.kind == "error":
                    raise RuntimeError(notice.message)

            if stop.is_set():
                break

            now = time.perf_counter()
            if not pending:
                try:
                    batch = batches.get_nowait()
                except queue.Empty:
                    batch = None
                if batch is not None:
                    interval = 1.0 / batch.presentation_fps
                    pending.extend((frame, batch.seed, interval) for frame in batch.pixels)
                    if not batch.seed:
                        generated_batches += 1
                        subframes_per_batch = batch.subframes
                        generation_samples.append(batch.generation_seconds)
                        stop_after_pending = (
                            max_batches is not None and generated_batches >= max_batches
                        )
                    next_frame_at = max(next_frame_at, now)

            if pending and now >= next_frame_at:
                latest, is_seed, interval = pending.popleft()
                height, width = latest.shape[:2]
                if texture_size != (width, height):
                    texture = Texture(renderer, (width, height), streaming=True, scale_quality=1)
                    texture_size = (width, height)
                    renderer.logical_size = (width, height)
                surface = pygame.image.frombuffer(latest, (width, height), "RGB")
                render_started = time.perf_counter()
                texture.update(surface)
                renderer.clear()
                renderer.blit(texture)
                renderer.present()
                render_samples.append(time.perf_counter() - render_started)
                presented += 1
                presented_since_title += 1
                next_frame_at += interval
                if capture_first_generated and not is_seed and not first_generated_captured:
                    capture_path = _capture(pygame, latest, capture_dir)
                    status = f"captured first generated frame at {capture_path}"
                    print(f"[quark-lab] {status}", flush=True)
                    first_generated_captured = True
                if stop_after_pending and not pending:
                    stop.set()

            if now - title_started >= 0.5:
                elapsed = now - title_started
                present_fps = presented_since_title / elapsed
                if generation_samples:
                    mean = sum(generation_samples) / len(generation_samples)
                    generated_fps = subframes_per_batch / mean
                    render_ms = (
                        1000.0 * sum(render_samples) / len(render_samples)
                        if render_samples
                        else 0.0
                    )
                    perf = (
                        f"{generated_fps:5.1f} generated · {present_fps:5.1f} presented fps · "
                        f"{render_ms:.2f}ms render"
                    )
                else:
                    perf = status
                capture_hint = "mouse captured · Esc releases" if captured else "click to capture"
                window.title = f"Quark Lab · {perf} · {capture_hint} · F12 screenshot"
                title_started = now
                presented_since_title = 0

            clock.tick(240)
    finally:
        stop.set()
        controls.release_all()
        worker.join(timeout=2.0)
        pygame.quit()

    if presented == 0:
        raise RuntimeError(f"Quark stopped before presenting a frame ({status})")
    mean_render_ms = 1000.0 * sum(render_samples) / len(render_samples) if render_samples else 0.0
    print(
        f"[quark-lab] session complete · {presented} frames presented · "
        f"{mean_render_ms:.3f}ms mean SDL upload/present",
        flush=True,
    )


def _capture(pygame, frame: np.ndarray, capture_dir: Path) -> Path:
    capture_dir.mkdir(parents=True, exist_ok=True)
    height, width = frame.shape[:2]
    surface = pygame.image.frombuffer(frame, (width, height), "RGB")
    timestamp = datetime.now().astimezone().strftime("%Y%m%d-%H%M%S-%f")
    target = capture_dir / f"quark-{timestamp}.png"
    pygame.image.save(surface, target)
    return target


def _renderer_index(driver_names: list[str]) -> int | None:
    if sys.platform == "darwin":
        return driver_names.index("metal") if "metal" in driver_names else None
    return next((index for index, name in enumerate(driver_names) if name != "software"), None)


def _key_map(pygame) -> dict[int, int]:
    mapping = {
        pygame.K_SPACE: 32,
        pygame.K_LSHIFT: 16,
        pygame.K_RSHIFT: 16,
        pygame.K_LCTRL: 17,
        pygame.K_RCTRL: 17,
        pygame.K_LALT: 18,
        pygame.K_RALT: 18,
        pygame.K_TAB: 9,
        pygame.K_RETURN: 13,
        pygame.K_LEFT: 37,
        pygame.K_UP: 38,
        pygame.K_RIGHT: 39,
        pygame.K_DOWN: 40,
    }
    mapping.update(
        {
            getattr(pygame, f"K_{letter}"): ord(letter.upper())
            for letter in "abcdefghijklmnopqrstuvwxyz"
        }
    )
    mapping.update({getattr(pygame, f"K_{digit}"): ord(digit) for digit in "0123456789"})
    return mapping
