import pytest
torch = pytest.importorskip("torch")
from cloudtrainer.dataset import scan_dataset, stratified_split
from cloudtrainer.trainer import train_model


def test_train_emits_events_and_returns_model(tiny_dataset):
    root, names = tiny_dataset
    split = stratified_split(scan_dataset(root), val_split=0.34, seed=3)
    events = []
    result = train_model(
        split,
        params={"epochs": 2, "batch_size": 8, "lr": 1e-3, "arch": "mobilenet_v3_large",
                "freeze_backbone": True, "patience": 5, "aug_intensity": "light",
                "class_weighted": False, "cache_ram": True},
        device="cpu",
        on_epoch=lambda e: events.append(e),
        pretrained=False,
    )
    assert len(events) == 2
    assert {"epoch", "train_loss", "val_loss", "val_accuracy"} <= set(events[0])
    assert result.model is not None
    assert result.class_names == names
    assert 0.0 <= result.best_val_accuracy <= 1.0


def test_train_reports_intra_epoch_step_progress(tiny_dataset):
    root, names = tiny_dataset
    split = stratified_split(scan_dataset(root), val_split=0.34, seed=3)
    steps = []
    train_model(
        split,
        params={"epochs": 1, "batch_size": 4, "lr": 1e-3, "arch": "mobilenet_v3_large",
                "freeze_backbone": True, "patience": 5, "aug_intensity": "light",
                "class_weighted": False, "cache_ram": True},
        device="cpu",
        on_step=lambda info: steps.append(info),
        pretrained=False,
    )
    assert steps, "on_step should fire during the epoch"
    s = steps[-1]
    assert {"epoch", "total_epochs", "batch", "total_batches"} <= set(s)
    assert s["total_batches"] >= 1
    assert 1 <= s["batch"] <= s["total_batches"]
