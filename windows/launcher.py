"""CloudDetectTrainer native Windows launcher.

This module is the PyInstaller-frozen bootstrap stub for the native Windows
build. It runs BEFORE any virtual environment or third-party package exists,
so it MUST import only the Python standard library. Do not add imports for
fastapi, httpx, pywebview, torch, uvicorn, or anything else outside the stdlib.

Responsibilities:
  1. Detect whether an NVIDIA GPU is present (nvidia-smi).
  2. Use ``uv`` to create a venv and install the app plus the matching torch
     build (cu128 for GPU, cpu otherwise) on first run.
  3. Show a minimal Tkinter progress window during that one-time setup.
  4. Hand off to the venv's Python running ``cloudtrainer.desktop``.

Frozen layout assumption (set by windows/launcher.spec):
  When frozen, ``uv.exe`` and the application source tree ``src/`` plus
  ``requirements-torch.txt`` are bundled next to / inside the exe bundle
  (``sys._MEIPASS`` for one-dir). When run as a plain script during
  development the paths are resolved relative to the repository root.
"""

import os
import re
import shutil
import subprocess
import sys
import threading
from pathlib import Path


# --- index URLs ------------------------------------------------------------

CPU_INDEX_URL = "https://download.pytorch.org/whl/cpu"
GPU_INDEX_URL = "https://download.pytorch.org/whl/cu128"

APP_DIR_NAME = "CloudDetectTrainer"


# --- GPU detection ---------------------------------------------------------

def detect_gpu() -> bool:
    """Return True iff an NVIDIA GPU is usable.

    Runs ``nvidia-smi -L`` and treats the result as a GPU only when the
    process exits 0 and its stdout mentions "GPU". The environment variable
    ``CLOUDTRAINER_FORCE_CPU=1`` forces a False result (used for testing and
    to let users opt out of CUDA). Any failure to launch nvidia-smi (e.g. it
    is not installed) is treated as "no GPU".
    """
    if os.environ.get("CLOUDTRAINER_FORCE_CPU") == "1":
        return False
    try:
        proc = subprocess.run(
            ["nvidia-smi", "-L"],
            capture_output=True,
            text=True,
        )
    except (FileNotFoundError, OSError):
        return False
    if proc.returncode != 0:
        return False
    return "GPU" in (proc.stdout or "")


def torch_index(gpu: bool) -> str:
    """Return the PyTorch wheel index URL for the given GPU flag."""
    return GPU_INDEX_URL if gpu else CPU_INDEX_URL


# --- install locations -----------------------------------------------------

def install_dir() -> str:
    """Return the per-user install/data directory.

    Uses ``%LOCALAPPDATA%\\CloudDetectTrainer``; falls back to
    ``~/.local/share/CloudDetectTrainer`` when LOCALAPPDATA is unset (e.g. on
    non-Windows dev machines running the tests).
    """
    base = os.environ.get("LOCALAPPDATA")
    if base:
        return os.path.join(base, APP_DIR_NAME)
    return os.path.join(os.path.expanduser("~"), ".local", "share", APP_DIR_NAME)


def venv_dir() -> str:
    """Return the venv directory under the install dir."""
    return os.path.join(install_dir(), "venv")


def _venv_python(venv: str) -> str:
    """Return the path to the venv's Python interpreter.

    Windows venvs put python under ``Scripts``; POSIX venvs under ``bin``.
    """
    if os.name == "nt":
        return os.path.join(venv, "Scripts", "python.exe")
    return os.path.join(venv, "bin", "python")


# --- requirements parsing --------------------------------------------------

def parse_torch_requirements(path: str) -> dict:
    """Parse requirements-torch.txt into a ``{package: version}`` mapping.

    Handles only the simple ``name==version`` pinned form used by this repo,
    ignoring blank lines and ``#`` comments. Returns e.g.
    ``{"torch": "2.7.0", "torchvision": "0.22.0"}``.
    """
    versions: dict = {}
    text = Path(path).read_text(encoding="utf-8")
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        m = re.match(r"^([A-Za-z0-9_.\-]+)\s*==\s*([A-Za-z0-9_.\-+]+)$", line)
        if m:
            versions[m.group(1).lower()] = m.group(2)
    return versions


# --- frozen / script path resolution ---------------------------------------

def _bundle_root() -> str:
    """Return the directory holding bundled assets (uv.exe, src/, reqs).

    When frozen by PyInstaller, ``sys._MEIPASS`` points at the unpacked
    bundle for one-file mode; for one-dir mode the data sits next to the exe.
    We prefer ``sys._MEIPASS`` when present and otherwise use the exe dir.
    When run as a script we use the repository root (two levels up from this
    file: windows/ -> repo root).
    """
    if getattr(sys, "frozen", False):
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            return meipass
        return os.path.dirname(sys.executable)
    # windows/launcher.py -> windows/ -> repo root
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _resolve_uv_exe() -> str:
    """Locate the bundled uv executable.

    CI places ``uv.exe`` into ``windows/`` before building, so the spec
    bundles it at the bundle root. Falls back to ``uv`` on PATH for dev use.
    """
    root = _bundle_root()
    name = "uv.exe" if os.name == "nt" else "uv"
    candidate = os.path.join(root, name)
    if os.path.isfile(candidate):
        return candidate
    on_path = shutil.which(name) or shutil.which("uv")
    return on_path or candidate


def _resolve_app_src() -> str:
    """Locate the bundled application source directory (the ``src`` tree).

    ``uv pip install <app_src>[desktop]`` is run against this path, which must
    contain ``pyproject.toml``. Both the project root and a nested ``src`` are
    checked; the project root (containing pyproject.toml) is what pip needs.
    """
    root = _bundle_root()
    if os.path.isfile(os.path.join(root, "pyproject.toml")):
        return root
    # Fall back to a bundled "app" subdir if the spec nests it there.
    nested = os.path.join(root, "app")
    if os.path.isfile(os.path.join(nested, "pyproject.toml")):
        return nested
    return root


def _torch_requirements_path() -> str:
    """Locate the bundled requirements-torch.txt."""
    return os.path.join(_bundle_root(), "requirements-torch.txt")


# --- env setup -------------------------------------------------------------

def ensure_env(app_src: str, uv_exe: str, status=None) -> None:
    """Create the venv and install dependencies if needed (idempotent).

    If the venv's Python already exists this returns immediately. Otherwise it
    runs, in order:
      1. ``uv venv <venv_dir>``
      2. ``uv pip install --python <py> <app_src>[desktop]``
      3. ``uv pip install --python <py> torch==<v> torchvision==<v>
          --index-url <torch_index(detect_gpu())>``
    Torch/torchvision versions are parsed from the bundled
    requirements-torch.txt (never hardcoded). All commands use check=True so a
    failure (e.g. no internet) raises and is surfaced by the caller.

    ``status`` is an optional callable ``status(text: str)`` used to report
    progress to the UI; it is tolerant of None.
    """
    def report(msg: str) -> None:
        if status is not None:
            try:
                status(msg)
            except Exception:
                pass

    venv = venv_dir()
    py = _venv_python(venv)
    if os.path.isfile(py):
        report("Environment ready.")
        return

    os.makedirs(install_dir(), exist_ok=True)

    report("Creating virtual environment...")
    subprocess.run([uv_exe, "venv", venv], check=True)

    report("Installing application...")
    subprocess.run(
        [uv_exe, "pip", "install", "--python", py, f"{app_src}[desktop]"],
        check=True,
    )

    gpu = detect_gpu()
    versions = parse_torch_requirements(_torch_requirements_path())
    torch_ver = versions.get("torch")
    tv_ver = versions.get("torchvision")
    torch_spec = f"torch=={torch_ver}" if torch_ver else "torch"
    tv_spec = f"torchvision=={tv_ver}" if tv_ver else "torchvision"
    report("Installing PyTorch (this can take several minutes)...")
    subprocess.run(
        [
            uv_exe, "pip", "install", "--python", py,
            torch_spec, tv_spec,
            "--index-url", torch_index(gpu),
        ],
        check=True,
    )
    report("Setup complete.")


# --- progress window -------------------------------------------------------

def show_progress(work, title: str = "CloudDetectTrainer setup"):
    """Show a minimal Tkinter progress window while ``work`` runs.

    ``work`` is a callable taking a single ``status(text)`` argument used to
    update the on-screen label. It runs on a background thread so the Tk event
    loop stays responsive and the indeterminate progress bar animates. When
    the work finishes (or raises) the window closes. Any exception raised by
    ``work`` is re-raised on the calling thread after the window closes.

    If Tkinter cannot be imported or a display cannot be initialised, this
    falls back to running ``work`` directly with a print-based status.
    """
    try:
        import tkinter as tk
        from tkinter import ttk
    except Exception:
        return _run_with_print(work)

    try:
        root = tk.Tk()
    except Exception:
        return _run_with_print(work)

    root.title(title)
    root.resizable(False, False)
    try:
        root.geometry("420x120")
    except Exception:
        pass

    status_var = tk.StringVar(value="Starting...")
    label = ttk.Label(root, textvariable=status_var, anchor="w")
    label.pack(fill="x", padx=16, pady=(18, 8))

    bar = ttk.Progressbar(root, mode="indeterminate", length=380)
    bar.pack(padx=16, pady=(0, 16))
    bar.start(12)

    result = {"error": None, "done": False}

    def status(text: str) -> None:
        # Marshal the label update onto the Tk thread.
        try:
            root.after(0, status_var.set, text)
        except Exception:
            pass

    def runner() -> None:
        try:
            work(status)
        except BaseException as exc:  # noqa: BLE001 - re-raised below
            result["error"] = exc
        finally:
            result["done"] = True
            try:
                root.after(0, root.destroy)
            except Exception:
                pass

    thread = threading.Thread(target=runner, daemon=True)
    thread.start()

    try:
        root.mainloop()
    except Exception:
        pass
    thread.join()

    if result["error"] is not None:
        raise result["error"]


def _run_with_print(work) -> None:
    """Fallback: run ``work`` with a print-based status reporter."""
    def status(text: str) -> None:
        print(f"[setup] {text}", flush=True)

    work(status)


# --- launch ----------------------------------------------------------------

def launch_app() -> int:
    """Run the desktop app from the venv and return its exit code.

    The app is pip-installed into the venv by :func:`ensure_env`, so
    ``python -m cloudtrainer.desktop`` resolves against the venv's
    site-packages. The working directory is set to the install dir so any
    relative paths land in the per-user data area.
    """
    py = _venv_python(venv_dir())
    try:
        proc = subprocess.run(
            [py, "-m", "cloudtrainer.desktop"],
            cwd=install_dir(),
        )
    except KeyboardInterrupt:
        # Ctrl+C (or closing the window, which forwards the console signal)
        # is a normal way to quit; exit cleanly rather than dumping a trace.
        return 0
    return proc.returncode


# --- entrypoint ------------------------------------------------------------

def main() -> int:
    """Detect GPU, bootstrap the env with a progress window, launch the app."""
    uv_exe = _resolve_uv_exe()
    app_src = _resolve_app_src()

    def work(status) -> None:
        ensure_env(app_src, uv_exe, status=status)

    try:
        show_progress(work)
    except Exception as exc:  # noqa: BLE001
        # Surface a clear message and exit non-zero; re-running retries.
        print(f"Setup failed: {exc}", file=sys.stderr, flush=True)
        return 1

    return launch_app()


if __name__ == "__main__":
    raise SystemExit(main())
