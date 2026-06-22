"""Tests for the stdlib-only Windows launcher (windows/launcher.py).

The launcher lives outside the importable package, so it is loaded from its
file path via importlib. No real uv / nvidia-smi processes are executed: the
only subprocess-touching test mocks subprocess.run.
"""

import importlib.util
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

_LAUNCHER_PATH = (
    Path(__file__).resolve().parent.parent / "windows" / "launcher.py"
)


def _load_launcher():
    spec = importlib.util.spec_from_file_location("win_launcher", _LAUNCHER_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


launcher = _load_launcher()


def _completed(returncode=0, stdout=""):
    return subprocess.CompletedProcess(
        args=["nvidia-smi", "-L"], returncode=returncode, stdout=stdout, stderr=""
    )


# --- detect_gpu ------------------------------------------------------------

def test_detect_gpu_true_when_gpu_listed(monkeypatch):
    monkeypatch.delenv("CLOUDTRAINER_FORCE_CPU", raising=False)
    out = "GPU 0: NVIDIA GeForce RTX 4090 (UUID: GPU-abc)\n"
    monkeypatch.setattr(
        launcher.subprocess, "run", lambda *a, **k: _completed(0, out)
    )
    assert launcher.detect_gpu() is True


def test_detect_gpu_false_on_nonzero_returncode(monkeypatch):
    monkeypatch.delenv("CLOUDTRAINER_FORCE_CPU", raising=False)
    monkeypatch.setattr(
        launcher.subprocess, "run", lambda *a, **k: _completed(1, "")
    )
    assert launcher.detect_gpu() is False


def test_detect_gpu_false_when_no_gpu_in_output(monkeypatch):
    monkeypatch.delenv("CLOUDTRAINER_FORCE_CPU", raising=False)
    monkeypatch.setattr(
        launcher.subprocess, "run", lambda *a, **k: _completed(0, "no devices\n")
    )
    assert launcher.detect_gpu() is False


def test_detect_gpu_false_when_nvidia_smi_missing(monkeypatch):
    monkeypatch.delenv("CLOUDTRAINER_FORCE_CPU", raising=False)

    def _raise(*a, **k):
        raise FileNotFoundError("nvidia-smi not found")

    monkeypatch.setattr(launcher.subprocess, "run", _raise)
    assert launcher.detect_gpu() is False


def test_detect_gpu_force_cpu_env_short_circuits(monkeypatch):
    monkeypatch.setenv("CLOUDTRAINER_FORCE_CPU", "1")

    def _should_not_run(*a, **k):
        raise AssertionError("subprocess.run must not be called when forced CPU")

    monkeypatch.setattr(launcher.subprocess, "run", _should_not_run)
    assert launcher.detect_gpu() is False


# --- torch_index -----------------------------------------------------------

def test_torch_index_gpu():
    assert launcher.torch_index(True) == "https://download.pytorch.org/whl/cu128"


def test_torch_index_cpu():
    assert launcher.torch_index(False) == "https://download.pytorch.org/whl/cpu"


# --- parse_torch_requirements ---------------------------------------------

def test_parse_torch_requirements(tmp_path):
    req = tmp_path / "requirements-torch.txt"
    req.write_text(
        "# pinned\ntorch==2.7.0\ntorchvision==0.22.0\n\n", encoding="utf-8"
    )
    versions = launcher.parse_torch_requirements(str(req))
    assert versions == {"torch": "2.7.0", "torchvision": "0.22.0"}


def test_parse_torch_requirements_real_repo_file():
    repo_req = _LAUNCHER_PATH.parent.parent / "requirements-torch.txt"
    versions = launcher.parse_torch_requirements(str(repo_req))
    assert versions["torch"] == "2.7.0"
    assert versions["torchvision"] == "0.22.0"


# --- install/venv dirs -----------------------------------------------------

def test_install_dir_uses_localappdata(monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", os.path.join("C:", "Users", "x", "AppData"))
    d = launcher.install_dir()
    assert d.endswith("CloudDetectTrainer")
    assert "AppData" in d


def test_install_dir_fallback_when_unset(monkeypatch):
    monkeypatch.delenv("LOCALAPPDATA", raising=False)
    d = launcher.install_dir()
    assert d.endswith(os.path.join("CloudDetectTrainer"))
    assert "CloudDetectTrainer" in d


def test_venv_dir_under_install_dir():
    assert launcher.venv_dir().endswith(os.path.join("CloudDetectTrainer", "venv"))


# --- stdlib-only sanity ----------------------------------------------------

def test_launcher_exposes_stdlib_modules():
    # Names imported at module top level should all be stdlib modules.
    for name in ("os", "re", "shutil", "subprocess", "sys", "threading"):
        assert isinstance(getattr(launcher, name), types.ModuleType)


def test_launcher_imports_only_stdlib():
    # Importing the launcher must not pull in any banned third-party package.
    # This is checked in a CLEAN subprocess: the in-process sys.modules is
    # polluted by sibling tests (torch, fastapi, ...), so it cannot attribute
    # imports to the launcher. A fresh interpreter can.
    probe = (
        "import importlib.util, sys\n"
        f"spec = importlib.util.spec_from_file_location('win_launcher', r'{_LAUNCHER_PATH}')\n"
        "m = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(m)\n"
        "banned = {'fastapi', 'httpx', 'pywebview', 'webview', 'torch', 'uvicorn'}\n"
        "loaded = {n.split('.')[0] for n in sys.modules}\n"
        "hit = banned & loaded\n"
        "assert not hit, 'launcher imported third-party: ' + repr(hit)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", probe], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
