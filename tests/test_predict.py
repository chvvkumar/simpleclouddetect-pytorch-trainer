import os
import pytest
torch = pytest.importorskip("torch")
from PIL import Image
from cloudtrainer.model import build_model
from cloudtrainer.export import export_run
from cloudtrainer.predict import Predictor


def test_predict_returns_probabilities_summing_to_one(tmp_path):
    class_names = ["A", "B", "C"]
    model = build_model("mobilenet_v3_large", len(class_names), pretrained=False)
    paths = export_run(model, class_names, os.path.join(tmp_path, "r"), device="cpu", metadata={})
    pred = Predictor(paths["model"], class_names)
    img = Image.new("RGB", (300, 300), (10, 200, 50))
    result = pred.predict_image(img)
    assert set(result) >= {"class_name", "confidence", "probabilities", "inference_ms"}
    assert abs(sum(result["probabilities"].values()) - 1.0) < 1e-4
    assert result["class_name"] in class_names
    assert 0.0 <= result["confidence"] <= 1.0
