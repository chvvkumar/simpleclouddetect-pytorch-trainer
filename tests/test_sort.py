import os
import pytest
torch = pytest.importorskip("torch")
from PIL import Image
from cloudtrainer.model import build_model
from cloudtrainer.export import export_run
from cloudtrainer.sort import classify_and_copy, list_images


def _make_model(tmp_path, classes):
    model = build_model("mobilenet_v3_large", len(classes), pretrained=False)
    paths = export_run(model, classes, os.path.join(tmp_path, "run"), device="cpu", metadata={})
    return paths["model"]


def _make_images(src, n):
    os.makedirs(src, exist_ok=True)
    for i in range(n):
        Image.new("RGB", (64, 64), (i * 10 % 255, 100, 50)).save(os.path.join(src, f"img{i}.jpg"))


def test_classify_and_copy_files_into_class_folders(tmp_path):
    classes = ["A", "B", "C"]
    model = _make_model(tmp_path, classes)
    src = os.path.join(tmp_path, "src")
    _make_images(src, 5)
    out = os.path.join(tmp_path, "out")

    summary = classify_and_copy(model, classes, src, out, threshold=0.0)

    assert summary["total"] == 5
    filed = sum(summary["counts"][c] for c in classes)
    assert filed == 5                          # threshold 0 -> nothing to review
    assert summary["counts"]["_review"] == 0
    assert len(os.listdir(src)) == 5            # source untouched (copy)
    assert os.path.exists(os.path.join(out, "predictions.csv"))


def test_low_confidence_routes_to_review(tmp_path):
    classes = ["A", "B", "C"]
    model = _make_model(tmp_path, classes)
    src = os.path.join(tmp_path, "src")
    _make_images(src, 3)
    out = os.path.join(tmp_path, "out")

    # threshold above 1.0 is impossible to meet -> everything goes to _review
    summary = classify_and_copy(model, classes, src, out, threshold=1.1)
    assert summary["counts"]["_review"] == 3
    assert os.path.isdir(os.path.join(out, "_review"))


def test_move_removes_from_source(tmp_path):
    classes = ["A", "B"]
    model = _make_model(tmp_path, classes)
    src = os.path.join(tmp_path, "src")
    _make_images(src, 2)
    out = os.path.join(tmp_path, "out")

    summary = classify_and_copy(model, classes, src, out, threshold=0.0, move=True)
    assert summary["total"] == 2
    assert len(os.listdir(src)) == 0            # moved out


def test_list_images_recursive_and_filters(tmp_path):
    os.makedirs(os.path.join(tmp_path, "a"))
    Image.new("RGB", (8, 8)).save(os.path.join(tmp_path, "a", "p.jpg"))
    Image.new("RGB", (8, 8)).save(os.path.join(tmp_path, "q.png"))
    open(os.path.join(tmp_path, "note.txt"), "w").close()
    imgs = list_images(str(tmp_path))
    assert len(imgs) == 2
