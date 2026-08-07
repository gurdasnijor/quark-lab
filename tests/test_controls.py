from quark_lab.controls import ControllerState


def test_controller_tracks_held_keys_and_consumes_relative_input() -> None:
    controls = ControllerState(mouse_sensitivity=0.01)
    controls.keyboard(87, True)
    controls.keyboard(16, True)
    controls.mouse_relative(5, -2)
    controls.scroll(2)

    first = controls.consume()
    assert first.buttons == frozenset({87, 16})
    assert first.mouse == (0.05, -0.02)
    assert first.scroll_wheel == 2

    second = controls.consume()
    assert second.buttons == first.buttons
    assert second.mouse == (0.0, 0.0)
    assert second.scroll_wheel == 0


def test_controller_clamps_input_and_release_all() -> None:
    controls = ControllerState(mouse_sensitivity=1.0)
    controls.keyboard(87, True)
    controls.keyboard(999, True)
    controls.mouse_relative(50, -50)
    assert controls.consume().mouse == (1.0, -1.0)

    controls.release_all()
    assert controls.consume().buttons == frozenset()
