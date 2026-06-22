from fastapi.testclient import TestClient
from cloudtrainer.app import create_app


def _client(runs_dir):
    # Stub run_fn so API tests do not require torch.
    def fake_run_fn(job, store):
        store.append_event(job["run_id"], {"epoch": 1, "val_accuracy": 1.0})
        store.finish_run(job["run_id"], status="succeeded",
                         metrics={"accuracy": 1.0, "confusion": [[3, 0], [0, 3]],
                                  "class_names": ["Clear", "Cloudy"], "per_class": {},
                                  "history": [{"epoch": 1, "val_accuracy": 1.0}]})
    app = create_app(runs_root=runs_dir, run_fn=fake_run_fn)
    return TestClient(app)


def test_health_and_device(runs_dir):
    c = _client(runs_dir)
    assert c.get("/api/health").json()["status"] == "ok"
    assert "device" in c.get("/api/device").json()


def test_scan_endpoint(runs_dir, tiny_dataset):
    data_dir, names = tiny_dataset
    c = _client(runs_dir)
    r = c.post("/api/scan", json={"data_dir": data_dir})
    assert r.status_code == 200
    assert r.json()["class_names"] == names


def test_scan_rejects_single_class(runs_dir, tmp_path):
    import os
    one = os.path.join(tmp_path, "one")
    os.makedirs(os.path.join(one, "A"))
    c = _client(runs_dir)
    r = c.post("/api/scan", json={"data_dir": one})
    assert r.status_code == 400


def test_job_lifecycle_and_runs(runs_dir, tiny_dataset):
    import time
    data_dir, names = tiny_dataset
    c = _client(runs_dir)
    rid = c.post("/api/jobs", json={"data_dir": data_dir, "preset": "fast"}).json()["job_id"]
    for _ in range(50):
        if c.get(f"/api/jobs/{rid}").json()["status"] == "succeeded":
            break
        time.sleep(0.05)
    assert c.get(f"/api/jobs/{rid}").json()["status"] == "succeeded"
    runs = c.get("/api/runs").json()
    assert any(r["id"] == rid for r in runs)
    full = c.get(f"/api/runs/{rid}").json()
    assert full["metrics"]["accuracy"] == 1.0
