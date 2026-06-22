import pytest
torch = pytest.importorskip("torch")
import os
import time
from fastapi.testclient import TestClient
from cloudtrainer.app import create_app
from cloudtrainer.jobs.worker import make_training_run_fn


def test_full_train_export_predict(runs_dir, tiny_dataset):
    data_dir, names = tiny_dataset
    run_fn = make_training_run_fn(device="cpu", pretrained=False)
    app = create_app(runs_root=runs_dir, run_fn=run_fn)
    c = TestClient(app)

    rid = c.post("/api/jobs", json={"data_dir": data_dir, "preset": "fast",
                                    "overrides": {"epochs": 1, "batch_size": 8}}).json()["job_id"]
    for _ in range(200):
        if c.get(f"/api/jobs/{rid}").json()["status"] in ("succeeded", "failed"):
            break
        time.sleep(0.1)
    assert c.get(f"/api/jobs/{rid}").json()["status"] == "succeeded"

    # ONNX exists and matches the detection-app contract
    import onnxruntime as ort
    model_path = os.path.join(runs_dir, rid, "model.onnx")
    sess = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    assert sess.get_inputs()[0].name == "input"
    assert [d if isinstance(d, int) else None for d in sess.get_inputs()[0].shape] == [1, 3, 300, 300]
    assert sess.get_outputs()[0].name == "output"

    # Try it: upload one of the training images
    img_path = os.path.join(data_dir, names[0], "img_0.jpg")
    with open(img_path, "rb") as f:
        r = c.post(f"/api/runs/{rid}/predict-upload", files={"file": ("img.jpg", f, "image/jpeg")})
    assert r.status_code == 200
    body = r.json()
    assert body["class_name"] in names
    assert abs(sum(body["probabilities"].values()) - 1.0) < 1e-4
