"""Per-user settings for the native Windows app.

A single user-chosen workspace root with optional per-path overrides is persisted
to a per-user JSON settings file. Environment variables still take precedence in
config.py, so the Docker path (env always set) never reads this file and the file
need not exist.

The settings file location is %APPDATA%\\CloudDetectTrainer\\settings.json, falling
back to ~/.config/CloudDetectTrainer/settings.json when APPDATA is unset. Tests can
override the location with the CLOUDTRAINER_SETTINGS_FILE environment variable.
"""
import json
import os


def settings_path() -> str:
    """Absolute path to the settings file.

    Override with CLOUDTRAINER_SETTINGS_FILE. Otherwise
    %APPDATA%\\CloudDetectTrainer\\settings.json, falling back to
    ~/.config/CloudDetectTrainer/settings.json when APPDATA is unset.
    """
    override = os.environ.get("CLOUDTRAINER_SETTINGS_FILE")
    if override:
        return override
    appdata = os.environ.get("APPDATA")
    if appdata:
        return os.path.join(appdata, "CloudDetectTrainer", "settings.json")
    return os.path.join(
        os.path.expanduser("~"), ".config", "CloudDetectTrainer", "settings.json")


def load_settings() -> dict:
    """Return the persisted settings, or {} if the file is absent or unreadable.

    Never raises.
    """
    try:
        with open(settings_path(), "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def save_settings(data: dict) -> None:
    """Write settings atomically, creating parent directories."""
    path = settings_path()
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, path)


def default_workspace_root() -> str:
    """Default workspace root: %USERPROFILE%\\CloudDetectTrainer."""
    return os.path.join(os.path.expanduser("~"), "CloudDetectTrainer")


def workspace_root() -> str:
    """Settings `workspace_root` if set and non-empty, else the default."""
    return load_settings().get("workspace_root") or default_workspace_root()


def resolve_path(key: str, subdir: str) -> str:
    """Resolve a path: settings paths[key] if non-empty, else workspace_root()/subdir."""
    override = (load_settings().get("paths") or {}).get(key)
    if override:
        return override
    return os.path.join(workspace_root(), subdir)
