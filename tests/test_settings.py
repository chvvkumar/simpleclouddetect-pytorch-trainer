import json
import os

from cloudtrainer import settings as S


def _settings_file(tmp_path):
    return os.path.join(tmp_path, "settings.json")


def test_settings_path_env_override(tmp_path, monkeypatch):
    f = _settings_file(tmp_path)
    monkeypatch.setenv("CLOUDTRAINER_SETTINGS_FILE", f)
    assert S.settings_path() == f


def test_settings_path_appdata(tmp_path, monkeypatch):
    monkeypatch.delenv("CLOUDTRAINER_SETTINGS_FILE", raising=False)
    monkeypatch.setenv("APPDATA", str(tmp_path))
    assert S.settings_path() == os.path.join(
        str(tmp_path), "CloudDetectTrainer", "settings.json")


def test_settings_path_fallback_when_appdata_unset(tmp_path, monkeypatch):
    monkeypatch.delenv("CLOUDTRAINER_SETTINGS_FILE", raising=False)
    monkeypatch.delenv("APPDATA", raising=False)
    expected = os.path.join(
        os.path.expanduser("~"), ".config", "CloudDetectTrainer", "settings.json")
    assert S.settings_path() == expected


def test_load_missing_file_returns_empty(tmp_path, monkeypatch):
    monkeypatch.setenv("CLOUDTRAINER_SETTINGS_FILE", _settings_file(tmp_path))
    assert S.load_settings() == {}


def test_load_corrupt_file_returns_empty(tmp_path, monkeypatch):
    f = _settings_file(tmp_path)
    with open(f, "w", encoding="utf-8") as fh:
        fh.write("{ not valid json ")
    monkeypatch.setenv("CLOUDTRAINER_SETTINGS_FILE", f)
    assert S.load_settings() == {}


def test_save_then_load_round_trip(tmp_path, monkeypatch):
    f = _settings_file(tmp_path)
    monkeypatch.setenv("CLOUDTRAINER_SETTINGS_FILE", f)
    S.save_settings({"workspace_root": "X", "paths": {"raw": "Y"}})
    assert os.path.exists(f)
    assert S.load_settings() == {"workspace_root": "X", "paths": {"raw": "Y"}}


def test_save_creates_parent_dirs(tmp_path, monkeypatch):
    f = os.path.join(tmp_path, "a", "b", "settings.json")
    monkeypatch.setenv("CLOUDTRAINER_SETTINGS_FILE", f)
    S.save_settings({"workspace_root": "Z"})
    assert os.path.exists(f)


def test_default_workspace_root():
    assert S.default_workspace_root() == os.path.join(
        os.path.expanduser("~"), "CloudDetectTrainer")


def test_workspace_root_uses_default_when_unset(tmp_path, monkeypatch):
    monkeypatch.setenv("CLOUDTRAINER_SETTINGS_FILE", _settings_file(tmp_path))
    assert S.workspace_root() == S.default_workspace_root()


def test_workspace_root_uses_settings(tmp_path, monkeypatch):
    f = _settings_file(tmp_path)
    monkeypatch.setenv("CLOUDTRAINER_SETTINGS_FILE", f)
    S.save_settings({"workspace_root": str(tmp_path / "ws")})
    assert S.workspace_root() == str(tmp_path / "ws")


def test_resolve_path_falls_through_to_workspace_subdir(tmp_path, monkeypatch):
    f = _settings_file(tmp_path)
    monkeypatch.setenv("CLOUDTRAINER_SETTINGS_FILE", f)
    S.save_settings({"workspace_root": str(tmp_path / "ws")})
    assert S.resolve_path("raw", "RawData") == os.path.join(
        str(tmp_path / "ws"), "RawData")


def test_resolve_path_uses_explicit_override(tmp_path, monkeypatch):
    f = _settings_file(tmp_path)
    monkeypatch.setenv("CLOUDTRAINER_SETTINGS_FILE", f)
    S.save_settings({"workspace_root": str(tmp_path / "ws"),
                     "paths": {"raw": "/custom/raw"}})
    assert S.resolve_path("raw", "RawData") == "/custom/raw"


def test_resolve_path_default_workspace_when_no_settings(tmp_path, monkeypatch):
    monkeypatch.setenv("CLOUDTRAINER_SETTINGS_FILE", _settings_file(tmp_path))
    assert S.resolve_path("runs", "TrainerRuns") == os.path.join(
        S.default_workspace_root(), "TrainerRuns")
