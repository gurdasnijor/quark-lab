from quark_app import ui as display


def test_renderer_requires_metal_on_macos(monkeypatch) -> None:
    monkeypatch.setattr(display.sys, "platform", "darwin")
    assert display._renderer_index(["metal", "opengl", "software"]) == 0
    assert display._renderer_index(["opengl", "software"]) is None


def test_renderer_selects_hardware_backend_on_linux(monkeypatch) -> None:
    monkeypatch.setattr(display.sys, "platform", "linux")
    assert display._renderer_index(["software", "opengl", "opengles2"]) == 1
    assert display._renderer_index(["software"]) is None
