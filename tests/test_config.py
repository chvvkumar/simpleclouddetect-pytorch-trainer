import os

from cloudtrainer.config import (
    PRESETS, resolve_params, runs_root, default_data_dir, raw_data_dir,
    thinned_dir, presorted_dir, prepared_dir)
from cloudtrainer import settings as S


# (config function, env var, settings key, workspace subdir)
_PATH_CASES = [
    (runs_root, "RUNS_DIR", "runs", "TrainerRuns"),
    (default_data_dir, "DATA_DIR", "data", "CuratedData"),
    (raw_data_dir, "RAW_DIR", "raw", "RawData"),
    (thinned_dir, "THINNED_DIR", "thinned", "ThinnedData"),
    (presorted_dir, "SORTED_DIR", "sorted", "SortedData"),
    (prepared_dir, "PREPARED_DIR", "prepared", "PreparedData"),
]


def test_presets_exist():
    assert set(PRESETS) == {"fast", "balanced", "best"}
    for p in PRESETS.values():
        assert {"epochs", "batch_size", "lr", "val_split", "arch",
                "freeze_backbone", "patience", "aug_intensity"} <= set(p)


def test_overrides_win_over_preset():
    params = resolve_params("balanced", {"epochs": 3, "lr": 0.01})
    assert params["epochs"] == 3
    assert params["lr"] == 0.01
    assert params["arch"] == PRESETS["balanced"]["arch"]


def test_unknown_preset_raises():
    import pytest
    with pytest.raises(ValueError):
        resolve_params("nope", {})


import pytest


@pytest.mark.parametrize("fn,env,key,subdir", _PATH_CASES)
def test_env_var_wins(fn, env, key, subdir, tmp_path, monkeypatch):
    # Point settings at an empty temp file so settings can't interfere.
    monkeypatch.setenv("CLOUDTRAINER_SETTINGS_FILE", str(tmp_path / "s.json"))
    monkeypatch.setenv(env, "/env/path")
    assert fn() == "/env/path"


@pytest.mark.parametrize("fn,env,key,subdir", _PATH_CASES)
def test_falls_through_to_workspace_default_when_env_unset(
        fn, env, key, subdir, tmp_path, monkeypatch):
    monkeypatch.delenv(env, raising=False)
    f = str(tmp_path / "s.json")
    monkeypatch.setenv("CLOUDTRAINER_SETTINGS_FILE", f)
    S.save_settings({"workspace_root": str(tmp_path / "ws")})
    assert fn() == os.path.join(str(tmp_path / "ws"), subdir)


@pytest.mark.parametrize("fn,env,key,subdir", _PATH_CASES)
def test_settings_override_used_when_env_unset(
        fn, env, key, subdir, tmp_path, monkeypatch):
    monkeypatch.delenv(env, raising=False)
    f = str(tmp_path / "s.json")
    monkeypatch.setenv("CLOUDTRAINER_SETTINGS_FILE", f)
    S.save_settings({"workspace_root": str(tmp_path / "ws"),
                     "paths": {key: "/explicit"}})
    assert fn() == "/explicit"
