import os
import pytest
from cloudtrainer.dataset import scan_dataset, stratified_split, ScanResult


def test_scan_lists_sorted_classes_and_counts(tiny_dataset):
    root, names = tiny_dataset
    res = scan_dataset(root)
    assert isinstance(res, ScanResult)
    assert res.class_names == names               # sorted
    assert res.counts == {n: 6 for n in names}
    assert res.total == 18
    assert res.warnings == [] or all(isinstance(w, str) for w in res.warnings)


def test_scan_rejects_fewer_than_two_classes(tmp_path):
    root = os.path.join(tmp_path, "one")
    os.makedirs(os.path.join(root, "OnlyClass"))
    with pytest.raises(ValueError, match="at least 2"):
        scan_dataset(root)


def test_scan_warns_on_small_class(tmp_path):
    from tests.fixtures.synth import make_dataset
    root = os.path.join(tmp_path, "d")
    make_dataset(root, classes=("A", "B"), per_class=3)
    res = scan_dataset(root)
    assert any("A" in w or "B" in w for w in res.warnings)


def test_stratified_split_is_deterministic_and_per_class(tiny_dataset):
    root, names = tiny_dataset
    res = scan_dataset(root)
    a = stratified_split(res, val_split=0.34, seed=42)
    b = stratified_split(res, val_split=0.34, seed=42)
    assert a.train_items == b.train_items   # deterministic
    # every class present in both splits
    train_classes = {lbl for _, lbl in a.train_items}
    val_classes = {lbl for _, lbl in a.val_items}
    assert train_classes == set(range(len(names)))
    assert val_classes == set(range(len(names)))
