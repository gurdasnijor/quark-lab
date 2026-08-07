from pathlib import Path

from quark_lab.performance import PerformanceProfile, choose_mode, load_profile, save_profile


def test_profile_round_trip_and_mode_selection(tmp_path: Path) -> None:
    profile = PerformanceProfile(
        device="metal-m5",
        model="model",
        quant="bf16",
        quark_commit="abc",
        recommended_mode="sync",
        sync_subframe_fps=42.0,
        split_subframe_fps=40.0,
    )
    path = save_profile(tmp_path, profile)
    assert path.is_file()
    loaded = load_profile(
        tmp_path,
        device="metal-m5",
        model="model",
        quant="bf16",
        quark_commit="abc",
    )
    assert loaded == profile
    assert choose_mode("auto", loaded) == "sync"
    assert choose_mode("split", loaded) == "split"
