"""Hardware and toolchain diagnosis: the device, renderer, quantization,
and cache facts the app selects automatically at startup."""

from __future__ import annotations

import platform


def main(argv: list[str]) -> None:
    if argv:
        raise SystemExit("quark diagnose takes no arguments")
    from pygame._sdl2 import get_drivers
    from quark.device import current_device

    from quark_app.quark_backend import cache_root, quark_build, resolve_quant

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
    print(f"FP8 E4M3: {device.caps.supports_fp8_e4m3} · auto quant: {resolve_quant('auto')}")
    print(f"SDL renderers: {', '.join(render_drivers)}")
    print(f"Quark: {build.version}@{(build.commit or 'unknown')[:8]}")
    print(f"App cache: {cache_root()}")
