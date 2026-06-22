import os
import time
import pytest
torch = pytest.importorskip("torch")
from PIL import Image
from fastapi.testclient import TestClient
from cloudtrainer.app import create_app
from cloudtrainer.jobs.store import RunStore
from cloudtrainer.model import build_model
from cloudtrainer.export import export_run


def _seed_run(runs_dir, classes=("A", "B", "C")):
    store = RunStore(runs_dir)
    classes = list(classes)
    rid = store.create_run("fast", "/data", classes)
    export_run(build_model("mobilenet_v3_large", len(classes), pretrained=False),
               classes, store.run_dir(rid), device="cpu", metadata={})
    store.finish_run(rid, status="succeeded",
                     metrics={"accuracy": 1.0, "class_names": classes,
                              "confusion": [], "per_class": {}})
    return rid, classes


def test_sort_endpoint_end_to_end(runs_dir, tmp_path):
    rid, classes = _seed_run(runs_dir)
    app = create_app(runs_root=runs_dir, run_fn=lambda job, store: None)
    c = TestClient(app)

    src = os.path.join(tmp_path, "src")
    os.makedirs(src)
    for i in range(4):
        Image.new("RGB", (64, 64), (i * 30, 80, 80)).save(os.path.join(src, f"i{i}.jpg"))
    out = os.path.join(tmp_path, "out")

    r = c.post("/api/sort", json={"run_id": rid, "source_dir": src, "out_dir": out, "threshold": 0.0})
    assert r.status_code == 200
    sid = r.json()["sort_job_id"]

    for _ in range(100):
        st = c.get(f"/api/sort/{sid}").json()
        if st["status"] in ("succeeded", "failed"):
            break
        time.sleep(0.05)

    st = c.get(f"/api/sort/{sid}").json()
    assert st["status"] == "succeeded"
    assert st["summary"]["total"] == 4
    assert os.path.exists(os.path.join(out, "predictions.csv"))


def test_sort_skip_review_drops_low_confidence(runs_dir, tmp_path):
    rid, classes = _seed_run(runs_dir)
    app = create_app(runs_root=runs_dir, run_fn=lambda job, store: None)
    c = TestClient(app)

    src = os.path.join(tmp_path, "src")
    os.makedirs(src)
    for i in range(4):
        Image.new("RGB", (64, 64), (i * 30, 80, 80)).save(os.path.join(src, f"i{i}.jpg"))
    out = os.path.join(tmp_path, "out")

    # threshold > 1.0 forces every prediction below it; skip_review drops them all.
    r = c.post("/api/sort", json={"run_id": rid, "source_dir": src, "out_dir": out,
                                  "threshold": 1.1, "skip_review": True})
    assert r.status_code == 200
    sid = r.json()["sort_job_id"]

    for _ in range(100):
        st = c.get(f"/api/sort/{sid}").json()
        if st["status"] in ("succeeded", "failed"):
            break
        time.sleep(0.05)

    st = c.get(f"/api/sort/{sid}").json()
    assert st["status"] == "succeeded"
    assert st["summary"]["total"] == 4
    assert st["summary"]["counts"]["_review"] == 4          # all counted as dropped
    assert not os.path.isdir(os.path.join(out, "_review"))  # but no _review folder
    for cls in classes:
        assert not os.path.isdir(os.path.join(out, cls))    # nothing kept
    assert os.path.exists(os.path.join(out, "predictions.csv"))


def test_sort_rejects_missing_source(runs_dir, tmp_path):
    rid, _ = _seed_run(runs_dir)
    app = create_app(runs_root=runs_dir, run_fn=lambda job, store: None)
    c = TestClient(app)
    r = c.post("/api/sort", json={"run_id": rid, "source_dir": os.path.join(tmp_path, "nope")})
    assert r.status_code == 400


def test_sort_unknown_run_404(runs_dir):
    app = create_app(runs_root=runs_dir, run_fn=lambda job, store: None)
    c = TestClient(app)
    r = c.post("/api/sort", json={"run_id": "run-9999", "source_dir": "."})
    assert r.status_code == 404
