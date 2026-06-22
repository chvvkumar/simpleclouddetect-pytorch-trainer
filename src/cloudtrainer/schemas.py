from pydantic import BaseModel, Field


class ScanRequest(BaseModel):
    data_dir: str


class JobRequest(BaseModel):
    data_dir: str
    preset: str = "balanced"
    overrides: dict = Field(default_factory=dict)


class PredictUrlRequest(BaseModel):
    image_url: str


class SortRequest(BaseModel):
    run_id: str
    source_dir: str
    out_dir: str | None = None
    threshold: float = 0.6
    move: bool = False
    skip_review: bool = False


class ThinRequest(BaseModel):
    source_dir: str
    out_dir: str | None = None
    min_interval_sec: int = 120
    hash_threshold: int = 6


class PrepareRequest(BaseModel):
    source_dir: str
    out_dir: str | None = None


class SettingsRequest(BaseModel):
    workspace_root: str | None = None
    paths: dict = Field(default_factory=dict)
