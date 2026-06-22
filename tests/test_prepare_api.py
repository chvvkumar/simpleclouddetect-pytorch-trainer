import os
import time
from fastapi.testclient import TestClient
from cloudtrainer.app import create_app


def _client(runs_dir):
    app = create_app(runs_root=runs_dir, run_fn=lambda job, store: None)
    return TestClient(app)


def test_prepare_endpoint_end_to_end(runs_dir, tiny_dataset, tmp_path):
    src, names = tiny_dataset
    c = _client(runs_dir)
    out = os.path.join(tmp_path, "prepared")

    r = c.post("/api/prepare", json={"source_dir": src, "out_dir": out})
    assert r.status_code == 200
    jid = r.json()["prepare_job_id"]
    assert jid.startswith("prep-")

    for _ in range(100):
        st = c.get(f"/api/prepare/{jid}").json()
        if st["status"] in ("succeeded", "failed"):
            break
        time.sleep(0.05)

    st = c.get(f"/api/prepare/{jid}").json()
    assert st["status"] == "succeeded"
    assert st["summary"]["total"] == 18
    assert os.path.isdir(out)


def test_prepare_rejects_missing_source(runs_dir, tmp_path):
    c = _client(runs_dir)
    r = c.post("/api/prepare", json={"source_dir": os.path.join(tmp_path, "nope")})
    assert r.status_code == 400
