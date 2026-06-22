import os

from cloudtrainer.settings import resolve_path

PRESETS = {
    "fast": {
        "epochs": 8, "batch_size": 32, "lr": 1e-3, "val_split": 0.2,
        "arch": "mobilenet_v3_large", "freeze_backbone": True,
        "patience": 3, "aug_intensity": "light",
    },
    "balanced": {
        "epochs": 25, "batch_size": 32, "lr": 5e-4, "val_split": 0.2,
        "arch": "mobilenet_v3_large", "freeze_backbone": False,
        "patience": 5, "aug_intensity": "medium",
    },
    "best": {
        "epochs": 60, "batch_size": 32, "lr": 3e-4, "val_split": 0.2,
        "arch": "mobilenet_v3_large", "freeze_backbone": False,
        "patience": 8, "aug_intensity": "strong",
    },
}

ALLOWED_OVERRIDES = {
    "epochs", "batch_size", "lr", "val_split", "arch",
    "freeze_backbone", "patience", "aug_intensity", "class_weighted", "cache_ram",
    "num_workers",
}


def resolve_params(preset: str, overrides: dict | None) -> dict:
    if preset not in PRESETS:
        raise ValueError(f"unknown preset: {preset}")
    params = dict(PRESETS[preset])
    params.setdefault("class_weighted", False)
    # On by default: the dataset caches the RESIZED image (~270KB each), so a
    # large set fits in RAM (e.g. 40k images ~= 11GB) and the GPU is not starved
    # by re-decoding every epoch. Set False for extremely large sets.
    params.setdefault("cache_ram", True)
    for k, v in (overrides or {}).items():
        if k not in ALLOWED_OVERRIDES:
            raise ValueError(f"unknown override: {k}")
        params[k] = v
    return params


# Path resolution: each function keeps environment-variable precedence, then falls
# through to the per-user settings file (settings.resolve_path). Because the settings
# file is read only when the env var is unset, Docker (which always sets these vars in
# the Dockerfile / docker-compose.yaml, e.g. /raw, /sorted) never touches the file and
# the file need not exist. Native Windows runs leave the env vars unset and get a
# workspace-root-relative default (or a per-path override) from settings.
def runs_root() -> str:
    return os.environ.get("RUNS_DIR") or resolve_path("runs", "TrainerRuns")


def default_data_dir() -> str:
    """Default curated training set the Train step reads (subdir: CuratedData)."""
    return os.environ.get("DATA_DIR") or resolve_path("data", "CuratedData")


def raw_data_dir() -> str:
    """Default source folder of unsorted images for the Thin step (subdir: RawData)."""
    return os.environ.get("RAW_DIR") or resolve_path("raw", "RawData")


def thinned_dir() -> str:
    """Default output of the Thin step: temporally-thinned, deduplicated raw subset
    and the default Sort input (subdir: ThinnedData)."""
    return os.environ.get("THINNED_DIR") or resolve_path("thinned", "ThinnedData")


def presorted_dir() -> str:
    """Default output folder for model-sorted images (subdir: SortedData)."""
    return os.environ.get("SORTED_DIR") or resolve_path("sorted", "SortedData")


def prepared_dir() -> str:
    """Default output for the resized, training-ready dataset (subdir: PreparedData)."""
    return os.environ.get("PREPARED_DIR") or resolve_path("prepared", "PreparedData")
