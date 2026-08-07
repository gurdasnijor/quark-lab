from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class PerformanceProfile:
    device: str
    model: str
    quant: str
    quark_commit: str | None
    recommended_mode: str
    sync_subframe_fps: float
    split_subframe_fps: float


def load_profile(
    root: Path,
    *,
    device: str,
    model: str,
    quant: str,
    quark_commit: str | None,
) -> PerformanceProfile | None:
    path = _profile_path(root, device, model, quant, quark_commit)
    if not path.is_file():
        return None
    try:
        return PerformanceProfile(**json.loads(path.read_text()))
    except (OSError, TypeError, json.JSONDecodeError):
        return None


def save_profile(root: Path, profile: PerformanceProfile) -> Path:
    path = _profile_path(
        root,
        profile.device,
        profile.model,
        profile.quant,
        profile.quark_commit,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(asdict(profile), indent=2) + "\n")
    temporary.replace(path)
    return path


def choose_mode(requested: str, profile: PerformanceProfile | None) -> str:
    if requested != "auto":
        return requested
    return profile.recommended_mode if profile is not None else "sync"


def _profile_path(
    root: Path,
    device: str,
    model: str,
    quant: str,
    quark_commit: str | None,
) -> Path:
    identity = json.dumps(
        {
            "device": device,
            "model": model,
            "quant": quant,
            "quark_commit": quark_commit,
        },
        sort_keys=True,
    )
    digest = hashlib.sha256(identity.encode()).hexdigest()[:20]
    return root / "performance" / f"{digest}.json"
