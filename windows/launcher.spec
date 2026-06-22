# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for the CloudDetectTrainer launcher (one-dir build).

Produces a windowed (no console) CloudDetectTrainer.exe from
windows/launcher.py. The launcher is stdlib-only, so no third-party hidden
imports are required and the resulting bundle is small.

Bundled data (placed at the bundle root, i.e. sys._MEIPASS at runtime):
  - uv.exe                 the uv bootstrapper. CI downloads a pinned uv
                           release and copies it into windows/ BEFORE running
                           PyInstaller, so the path below resolves at build
                           time. (Not committed to the repo.)
  - src/                   the application source tree.
  - pyproject.toml         project metadata so `uv pip install <app_src>` works.
  - requirements-torch.txt pinned torch/torchvision versions parsed at runtime.

App icon: leave unset by default. To add one, drop windows/app.ico next to this
spec and set `icon='app.ico'` on the EXE() call below. The build does not fail
if the icon is absent.

Build locally from the repo root:
    pyinstaller windows/launcher.spec
The output is dist/CloudDetectTrainer/CloudDetectTrainer.exe.
"""

import os

# SPECPATH is the directory containing this spec file (windows/).
spec_dir = SPECPATH
repo_root = os.path.dirname(spec_dir)

# Assemble bundled data. uv.exe is optional at analysis time so the spec can be
# parsed for inspection without it; CI must place it before a real build.
datas = [
    (os.path.join(repo_root, "src"), "src"),
    (os.path.join(repo_root, "pyproject.toml"), "."),
    (os.path.join(repo_root, "requirements-torch.txt"), "."),
]

_uv = os.path.join(spec_dir, "uv.exe")
if os.path.isfile(_uv):
    datas.append((_uv, "."))

# Optional app icon (see module docstring).
_icon = os.path.join(spec_dir, "app.ico")
icon = _icon if os.path.isfile(_icon) else None


a = Analysis(
    [os.path.join(spec_dir, "launcher.py")],
    pathex=[spec_dir],
    binaries=[],
    datas=datas,
    hiddenimports=[],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="CloudDetectTrainer",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,  # UPX worsens antivirus false positives; we ship unsigned
    console=False,  # windowed; the launcher uses a Tkinter progress window
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=icon,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,  # see note on EXE() above
    upx_exclude=[],
    name="CloudDetectTrainer",
)
