from __future__ import annotations

import threading
from dataclasses import dataclass


@dataclass(frozen=True)
class ControlSnapshot:
    buttons: frozenset[int]
    mouse: tuple[float, float]
    scroll_wheel: int = 0


class ControllerState:
    """Thread-safe held-key state with consumable relative mouse input."""

    def __init__(self, mouse_sensitivity: float = 0.002) -> None:
        self._lock = threading.Lock()
        self._buttons: set[int] = set()
        self._mouse = (0.0, 0.0)
        self._scroll_wheel = 0
        self._mouse_sensitivity = mouse_sensitivity

    def keyboard(self, key_code: int, pressed: bool) -> None:
        if not 0 <= key_code <= 255:
            return
        with self._lock:
            if pressed:
                self._buttons.add(key_code)
            else:
                self._buttons.discard(key_code)

    def mouse_relative(self, dx: int, dy: int) -> None:
        with self._lock:
            x = self._mouse[0] + dx * self._mouse_sensitivity
            y = self._mouse[1] + dy * self._mouse_sensitivity
            self._mouse = (_clamp(x), _clamp(y))

    def scroll(self, amount: int) -> None:
        with self._lock:
            self._scroll_wheel = max(-127, min(127, self._scroll_wheel + amount))

    def release_all(self) -> None:
        with self._lock:
            self._buttons.clear()
            self._mouse = (0.0, 0.0)
            self._scroll_wheel = 0

    def consume(self) -> ControlSnapshot:
        with self._lock:
            snapshot = ControlSnapshot(
                buttons=frozenset(self._buttons),
                mouse=self._mouse,
                scroll_wheel=self._scroll_wheel,
            )
            self._mouse = (0.0, 0.0)
            self._scroll_wheel = 0
            return snapshot


def _clamp(value: float) -> float:
    return max(-1.0, min(1.0, value))
