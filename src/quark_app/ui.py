"""SDL window, events, overlays, and presentation. Talks only to WorldSession."""

from __future__ import annotations

import sys
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import numpy as np

from quark_app.picker import pick_image
from quark_app.session import WorldSession

WELCOME_FADE_SECONDS = 10.0
TOAST_SECONDS = 3.0
DROP_HINT = "Drop an image onto the window to create your own world"
WELCOME_LINES = (
    DROP_HINT,
    "click captures the mouse · steer with mouse + WASD",
    "O choose image · F12 screenshot · F1 help · F2 stats · Esc release / quit",
)


class _Panel:
    """A translucent text panel cached as a texture until its lines change."""

    padding = 8

    def __init__(self, pygame_module, renderer, font) -> None:
        self._pygame = pygame_module
        self._renderer = renderer
        self._font = font
        self._lines: tuple[str, ...] = ()
        self._texture = None
        self.size = (0, 0)

    def set_lines(self, lines: list[str] | tuple[str, ...]) -> bool:
        cleaned = tuple(line for line in lines if line)
        if cleaned == self._lines:
            return False
        self._lines = cleaned
        self._texture = None
        return True

    def draw(self, position: tuple[int, int]) -> None:
        if not self._lines:
            return
        if self._texture is None:
            self._build()
        self._texture.draw(dstrect=self._pygame.Rect(position, self.size))

    def _build(self) -> None:
        pygame = self._pygame
        from pygame._sdl2.video import Texture

        rendered = [self._font.render(line, True, (235, 235, 235)) for line in self._lines]
        width = max(surface.get_width() for surface in rendered) + 2 * self.padding
        height = (
            sum(surface.get_height() for surface in rendered)
            + 2 * self.padding
            + 2 * (len(rendered) - 1)
        )
        panel = pygame.Surface((width, height), pygame.SRCALPHA)
        panel.fill((10, 10, 14, 190))
        y = self.padding
        for surface in rendered:
            panel.blit(surface, (self.padding, y))
            y += surface.get_height() + 2
        self._texture = Texture.from_surface(self._renderer, panel)
        self._texture.blend_mode = getattr(pygame, "BLENDMODE_BLEND", 1)
        self.size = (width, height)


def run_app(
    *,
    session: WorldSession,
    capture_dir: Path,
    max_batches: int | None,
    capture_first_generated: bool,
) -> None:
    import pygame
    from pygame._sdl2 import get_drivers
    from pygame._sdl2.video import Renderer, Texture, Window

    pygame.init()
    pygame.font.init()
    window = Window("Quark", size=(960, 540), resizable=True, allow_high_dpi=True)
    drivers = list(get_drivers())
    renderer_index = _renderer_index([driver.name for driver in drivers])
    if renderer_index is None:
        pygame.quit()
        raise RuntimeError("SDL2 did not expose an accelerated renderer")
    renderer = Renderer(window, index=renderer_index, accelerated=True, vsync=True)
    renderer.draw_color = (0, 0, 0, 255)
    font = pygame.font.SysFont("menlo,consolas,dejavusansmono", 13)
    center_panel = _Panel(pygame, renderer, font)
    welcome_panel = _Panel(pygame, renderer, font)
    diag_panel = _Panel(pygame, renderer, font)
    toast_panel = _Panel(pygame, renderer, font)

    session.start()
    controls = session.controls
    texture: Texture | None = None
    texture_size: tuple[int, int] | None = None
    pending: deque[tuple[np.ndarray, bool, float]] = deque()
    latest: np.ndarray | None = None
    generation_samples: deque[float] = deque(maxlen=60)
    render_samples: deque[float] = deque(maxlen=120)
    subframes_per_batch = 4
    presented = 0
    presented_since_tick = 0
    tick_started = time.perf_counter()
    next_frame_at = tick_started
    interval = 1.0 / 60.0
    captured = False
    status = "starting"
    backend_line = ""
    seed_name = session.seed_path.name
    generated_batches = 0
    stop_after_pending = False
    first_generated_captured = False
    welcome_state = "auto"  # auto -> fades after play begins; F1 pins/hides
    welcome_fade_at: float | None = None
    diag_visible = False
    toast_text = ""
    toast_until = 0.0
    perf_line = ""
    present_fps = 0.0
    dirty = True
    key_map = _key_map(pygame)
    clock = pygame.time.Clock()

    def output_size() -> tuple[int, int]:
        return texture_size if texture_size is not None else window.size

    def present() -> None:
        renderer.clear()
        if texture is not None:
            renderer.blit(texture)
        width, height = output_size()
        if texture is None:
            cw, ch = center_panel.size
            center_panel.draw(((width - cw) // 2, (height - ch) // 2))
        else:
            now = time.perf_counter()
            welcome_visible = welcome_state == "pinned" or (
                welcome_state == "auto"
                and (not captured or welcome_fade_at is None or now < welcome_fade_at)
            )
            if welcome_visible:
                welcome_panel.draw((8, 8))
            if diag_visible:
                diag_panel.draw((width - diag_panel.size[0] - 8, 8))
            if now < toast_until:
                toast_panel.draw((8, height - toast_panel.size[1] - 8))
        renderer.present()

    def show_toast(text: str) -> None:
        nonlocal toast_text, toast_until, dirty
        toast_text = text
        toast_until = time.perf_counter() + TOAST_SECONDS
        dirty = True

    def release_mouse() -> None:
        nonlocal captured
        captured = False
        pygame.event.set_grab(False)
        pygame.mouse.set_visible(True)
        controls.release_all()

    def open_image(path: Path) -> None:
        nonlocal seed_name
        if not session.load_seed(path):
            show_toast(f"could not open {path.name}")
            return
        pending.clear()
        seed_name = path.name
        show_toast(f"creating a new world from {path.name}")

    try:
        while True:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    session.stop()
                elif event.type == pygame.DROPFILE:
                    open_image(Path(event.file))
                elif event.type in (pygame.KEYDOWN, pygame.KEYUP):
                    pressed = event.type == pygame.KEYDOWN
                    if pressed and event.key == pygame.K_ESCAPE:
                        if captured:
                            release_mouse()
                            dirty = True
                        else:
                            session.stop()
                        continue
                    if pressed and event.key == pygame.K_F1:
                        welcome_state = "off" if welcome_state in ("auto", "pinned") else "pinned"
                        dirty = True
                        continue
                    if pressed and event.key == pygame.K_F2:
                        diag_visible = not diag_visible
                        dirty = True
                        continue
                    if pressed and event.key == pygame.K_F12 and latest is not None:
                        target = _capture(pygame, latest, capture_dir)
                        show_toast(f"saved {target.name}")
                        continue
                    if pressed and event.key == pygame.K_o:
                        release_mouse()
                        if picked := pick_image(session.seed_path.parent):
                            open_image(picked)
                        dirty = True
                        continue
                    if code := key_map.get(event.key):
                        controls.keyboard(code, pressed)
                elif event.type == pygame.MOUSEBUTTONDOWN:
                    if not captured:
                        captured = True
                        pygame.event.set_grab(True)
                        pygame.mouse.set_visible(False)
                        pygame.mouse.get_rel()
                        dirty = True
                    elif event.button in (1, 2, 3):
                        controls.keyboard(event.button, True)
                elif event.type == pygame.MOUSEBUTTONUP and captured:
                    if event.button in (1, 2, 3):
                        controls.keyboard(event.button, False)
                elif event.type == pygame.MOUSEMOTION and captured:
                    controls.mouse_relative(*event.rel)
                elif event.type == pygame.MOUSEWHEEL:
                    controls.scroll(event.y)

            while (notice := session.poll_notice()) is not None:
                status = notice.message
                print(f"[quark] {status}", flush=True)
                if notice.kind == "error":
                    raise RuntimeError(notice.message)
                if status.startswith("loaded in"):
                    backend_line = status
                if texture is not None:
                    show_toast(status)
                dirty = True

            if session.closing:
                break

            now = time.perf_counter()
            if not pending:
                batch = session.poll_frame()
                if batch is not None:
                    interval = 1.0 / batch.presentation_fps
                    pending.extend((frame, batch.seed, interval) for frame in batch.pixels)
                    if not batch.seed:
                        generated_batches += 1
                        subframes_per_batch = batch.subframes
                        generation_samples.append(batch.generation_seconds)
                        if welcome_fade_at is None:
                            welcome_fade_at = now + WELCOME_FADE_SECONDS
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
                present()
                render_samples.append(time.perf_counter() - render_started)
                presented += 1
                presented_since_tick += 1
                next_frame_at += interval
                if capture_first_generated and not is_seed and not first_generated_captured:
                    capture_path = _capture(pygame, latest, capture_dir)
                    print(f"[quark] captured first generated frame at {capture_path}", flush=True)
                    first_generated_captured = True
                if stop_after_pending and not pending:
                    session.stop()

            tick_interval = 0.5 if texture is not None else 0.25
            if now - tick_started >= tick_interval or dirty:
                if now - tick_started >= tick_interval:
                    present_fps = presented_since_tick / (now - tick_started)
                    tick_started = now
                    presented_since_tick = 0
                if generation_samples:
                    mean = sum(generation_samples) / len(generation_samples)
                    render_ms = (
                        1000.0 * sum(render_samples) / len(render_samples)
                        if render_samples
                        else 0.0
                    )
                    perf_line = (
                        f"{subframes_per_batch / mean:5.1f} model fps · "
                        f"{present_fps:5.1f} presented · {render_ms:.2f}ms upload/present"
                    )
                dots = "·" * (1 + int(now * 3) % 3)
                changed = center_panel.set_lines(["Q U A R K", f"{status} {dots}", DROP_HINT])
                changed |= welcome_panel.set_lines(list(WELCOME_LINES))
                changed |= diag_panel.set_lines([perf_line, backend_line, f"world: {seed_name}"])
                changed |= toast_panel.set_lines([toast_text])
                if changed or dirty or texture is None:
                    present()
                dirty = False

            clock.tick(240)
    finally:
        session.close()
        controls.release_all()
        pygame.quit()

    if presented == 0:
        raise RuntimeError(f"Quark stopped before presenting a frame ({status})")
    mean_render_ms = 1000.0 * sum(render_samples) / len(render_samples) if render_samples else 0.0
    print(
        f"[quark] session complete · {presented} frames presented · "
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
            if letter != "o"  # O opens the image picker instead of steering
        }
    )
    mapping.update({getattr(pygame, f"K_{digit}"): ord(digit) for digit in "0123456789"})
    return mapping
