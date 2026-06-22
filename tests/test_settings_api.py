import os

import pytest
from fastapi.testclient import TestClient

from cloudtrainer.app import create_app


@pytest.fixture
def client(tmp_path, monkeypatch, runs_dir):
    monkeypatch.setenv("CLOUDTRAINER_SETTINGS_FILE", str(tmp_path / "settings.json"))
    # Clear path env vars so settings is actually consulted.
    for env in ("RUNS_DIR", "DATA_DIR", "RAW_DIR", "THINNED_DIR",
                "SORTED_DIR", "PREPARED_DIR"):
        monkeypatch.delenv(env, raising=False)

    def fake_run_fn(job, store):
        pass

    app = create_app(runs_root=runs_dir, run_fn=fake_run_fn)
    return TestClient(app)


def test_get_settings_shape(client):
    r = client.get("/api/settings")
    assert r.status_code == 200
    body = r.json()
    assert set(body) == {"workspace_root", "paths", "resolved"}
    assert body["paths"] == {}
    assert set(body["resolved"]) == {
        "raw", "thinned", "sorted", "data", "prepared", "runs"}


def test_post_round_trip_persists_and_creates_dirs(client, tmp_path):
    ws = os.path.join(str(tmp_path), "workspace")
    r = client.post("/api/settings", json={"workspace_root": ws, "paths": {}})
    assert r.status_code == 200
    body = r.json()
    assert body["workspace_root"] == ws
    assert body["resolved"]["raw"] == os.path.join(ws, "RawData")
    # Directories were created.
    for p in body["resolved"].values():
        assert os.path.isdir(p)

    # A fresh GET reflects the persisted workspace root.
    g = client.get("/api/settings").json()
    assert g["workspace_root"] == ws
    assert g["resolved"]["runs"] == os.path.join(ws, "TrainerRuns")


def test_post_with_path_override(client, tmp_path):
    ws = os.path.join(str(tmp_path), "ws")
    override = os.path.join(str(tmp_path), "custom_raw")
    r = client.post("/api/settings",
                    json={"workspace_root": ws, "paths": {"raw": override}})
    body = r.json()
    assert body["paths"]["raw"] == override
    assert body["resolved"]["raw"] == override
    assert os.path.isdir(override)

    g = client.get("/api/settings").json()
    assert g["paths"]["raw"] == override
