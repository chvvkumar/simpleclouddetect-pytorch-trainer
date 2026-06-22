import os
import json
import pytest
torch = pytest.importorskip("torch")
import onnxruntime as ort
import numpy as np
from cloudtrainer.model import build_model
from cloudtrainer.export import export_run


def test_export_matches_detection_contract(tmp_path):
    class_names = ["A", "B", "C"]
    model = build_model("mobilenet_v3_large", len(class_names), pretrained=False)
    out_dir = os.path.join(tmp_path, "run1")
    paths = export_run(model, class_names, out_dir, device="cpu",
                       metadata={"preset": "fast"})

    # labels.txt order == class order
    with open(paths["labels"]) as f:
        assert [l.strip() for l in f if l.strip()] == class_names

    sess = ort.InferenceSession(paths["model"], providers=["CPUExecutionProvider"])
    inp, out = sess.get_inputs()[0], sess.get_outputs()[0]
    assert inp.name == "input"
    assert [d if isinstance(d, int) else None for d in inp.shape] == [1, 3, 300, 300]
    assert out.name == "output"

    # metadata present
    meta = json.load(open(paths["metadata"]))
    assert meta["class_names"] == class_names
    assert meta["input_shape"] == [1, 3, 300, 300]


def test_export_logit_parity(tmp_path):
    class_names = ["A", "B"]
    model = build_model("resnet18", len(class_names), pretrained=False).eval()
    out_dir = os.path.join(tmp_path, "run2")
    paths = export_run(model, class_names, out_dir, device="cpu", metadata={})
    x = np.zeros((1, 3, 300, 300), dtype=np.float32)
    with torch.no_grad():
        torch_out = model(torch.from_numpy(x)).numpy()
    sess = ort.InferenceSession(paths["model"], providers=["CPUExecutionProvider"])
    onnx_out = sess.run(None, {"input": x})[0]
    assert np.allclose(torch_out, onnx_out, atol=1e-4)


def test_export_from_cuda_model_passes_parity(tmp_path):
    # Regression: a model trained on CUDA must still export and pass the parity
    # self-check. The check must compare CPU-torch vs CPU-onnx, not GPU vs CPU.
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    class_names = ["A", "B", "C"]
    model = build_model("mobilenet_v3_large", len(class_names), pretrained=False).cuda()
    out_dir = os.path.join(tmp_path, "run_cuda")
    paths = export_run(model, class_names, out_dir, device="cuda", metadata={})
    sess = ort.InferenceSession(paths["model"], providers=["CPUExecutionProvider"])
    assert sess.get_inputs()[0].name == "input"
    assert sess.get_outputs()[0].name == "output"
