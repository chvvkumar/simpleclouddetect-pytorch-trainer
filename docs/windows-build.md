# Windows Installer Build

This document describes the Windows installer for CloudDetectTrainer, how to build
it on a local machine, and how the tag-triggered CI release works.

## Installer contents

The installer is produced by Inno Setup from `installer/CloudDetectTrainer.iss`. It
performs a per-user install (no administrator privileges) to
`%LOCALAPPDATA%\Programs\CloudDetectTrainer`.

The installed payload is the PyInstaller one-dir output from
`windows/launcher.spec`:

- `CloudDetectTrainer.exe`, the frozen launcher (Stream C).
- `_internal\`, the launcher's bundled data, including `uv.exe` and the application
  source `src/`.

The installer also performs these actions:

- Runs the Microsoft Edge WebView2 Evergreen bootstrapper if the WebView2 runtime
  is not detected. pywebview requires this runtime. The bootstrapper is bundled in
  the installer and removed after install. It is a no-op when the runtime is
  already present.
- Creates a Start Menu shortcut. A desktop shortcut is offered as an optional task
  (unchecked by default).
- Creates an uninstaller entry.

The launcher creates a per-user virtual environment at
`%LOCALAPPDATA%\CloudDetectTrainer\venv` on first run. The uninstaller removes that
venv. The uninstaller does not remove the user's workspace data (default
`%USERPROFILE%\CloudDetectTrainer`, or a custom path set in Settings) or the
settings file under `%APPDATA%\CloudDetectTrainer`.

## Identity and versioning

`installer/CloudDetectTrainer.iss` defines a fixed `AppId` GUID. This GUID is the
stable product identity used for upgrade detection and uninstall. Do not change it
across releases; a changed GUID causes Windows to treat a new version as a separate
product.

The version string is passed to the Inno Setup compiler with
`/DMyAppVersion=<version>`. The output file is
`dist-installer/CloudDetectTrainer-Setup-<version>.exe`. When compiled without
`/DMyAppVersion`, the version defaults to `0.0.0-dev`.

## Build locally

Requirements:

- Windows x64.
- Python 3.11.
- Inno Setup 6 (`ISCC.exe`). Install from https://jrsoftware.org/isdl.php.

Steps, run from the repository root:

1. Install PyInstaller.

   ```
   pip install pyinstaller
   ```

2. Place `uv.exe` in `windows/`. Download the pinned uv release archive for
   `x86_64-pc-windows-msvc`, extract it, and copy `uv.exe` into `windows\`. The
   pinned version is defined as `UV_VERSION` in
   `.github/workflows/windows-release.yml`.

   ```
   Invoke-WebRequest -Uri "https://github.com/astral-sh/uv/releases/download/<UV_VERSION>/uv-x86_64-pc-windows-msvc.zip" -OutFile uv.zip
   Expand-Archive uv.zip -DestinationPath uv-extract -Force
   Copy-Item uv-extract\uv.exe windows\uv.exe
   ```

3. Build the launcher. This produces `dist/CloudDetectTrainer/`.

   ```
   pyinstaller windows/launcher.spec --noconfirm
   ```

4. Download the WebView2 Evergreen bootstrapper into `installer/`.

   ```
   Invoke-WebRequest -Uri "https://go.microsoft.com/fwlink/p/?LinkId=2124703" -OutFile installer\MicrosoftEdgeWebview2Setup.exe
   ```

5. Compile the installer. Pass the version with `/D`.

   ```
   & "C:\Program Files (x86)\Inno Setup 6\ISCC.exe" /DMyAppVersion=0.1.0 installer\CloudDetectTrainer.iss
   ```

The installer is written to `dist-installer/CloudDetectTrainer-Setup-0.1.0.exe`.

## CI release flow

The workflow is `.github/workflows/windows-release.yml`. It runs on
`windows-latest`.

Triggers:

- Push of a tag matching `v*`. The version is the tag with the leading `v`
  stripped. The installer is attached to the GitHub Release for that tag.
- Manual `workflow_dispatch`. The version is `0.0.0-dev`. The installer is uploaded
  as a workflow artifact only.

Step order:

1. Checkout.
2. Set up Python 3.11.
3. Install PyInstaller.
4. Download the pinned `uv.exe` into `windows/`. This runs before PyInstaller so
   the launcher can bundle it.
5. Build the launcher with `pyinstaller windows/launcher.spec`, producing
   `dist/CloudDetectTrainer/`.
6. Download the WebView2 bootstrapper into `installer/`.
7. Determine the version from the ref.
8. Compile `installer/CloudDetectTrainer.iss` with `ISCC.exe`. The workflow locates
   `ISCC.exe` on `PATH` first, then falls back to
   `C:\Program Files (x86)\Inno Setup 6\ISCC.exe`.
9. Upload the installer as a workflow artifact (all runs).
10. Attach the installer to the GitHub Release (tag pushes only) via
    `softprops/action-gh-release`.

To cut a release:

```
git tag v0.1.0
git push origin v0.1.0
```

The workflow builds the installer and attaches
`CloudDetectTrainer-Setup-0.1.0.exe` to the release for tag `v0.1.0`.
