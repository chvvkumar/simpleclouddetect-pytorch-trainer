# Windows launcher

`launcher.py` is the native Windows bootstrap stub. It is frozen by PyInstaller
into `CloudDetectTrainer.exe` and runs before any virtual environment exists.

## What it does

1. Detects an NVIDIA GPU by running `nvidia-smi -L`. The environment variable
   `CLOUDTRAINER_FORCE_CPU=1` forces the CPU path.
2. Uses `uv` to create a per-user virtual environment under
   `%LOCALAPPDATA%\CloudDetectTrainer\venv` and installs the application plus
   the matching PyTorch build:
   - GPU: `https://download.pytorch.org/whl/cu128`
   - CPU: `https://download.pytorch.org/whl/cpu`
   torch and torchvision versions are parsed from `requirements-torch.txt` at
   runtime (not hardcoded).
3. Shows a minimal Tkinter progress window during this one-time setup, falling
   back to console output if Tkinter is unavailable.
4. Launches the app with the venv's Python: `python -m cloudtrainer.desktop`.

Setup is idempotent: once the venv's Python exists, later launches skip
straight to step 4.

## Stdlib-only constraint

`launcher.py` imports only the Python standard library (os, re, shutil,
subprocess, sys, threading, pathlib, tkinter). It executes before the venv and
any third-party packages exist, so it must not import fastapi, httpx, pywebview,
uvicorn, torch, or anything else outside the stdlib. Keep it that way.

## Building with PyInstaller

`launcher.spec` is a one-dir spec. Before building, CI downloads a pinned
`uv.exe` release and copies it into this `windows/` directory; the spec bundles
it (along with `src/`, `pyproject.toml`, and `requirements-torch.txt`) as data.

From the repository root:

```
pip install pyinstaller
pyinstaller windows/launcher.spec
```

Output: `dist/CloudDetectTrainer/CloudDetectTrainer.exe`.

To add an application icon, place `windows/app.ico` next to the spec; the spec
picks it up automatically and the build still succeeds without it.
