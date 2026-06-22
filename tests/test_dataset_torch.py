import pytest
torch = pytest.importorskip("torch")
from cloudtrainer.dataset import scan_dataset, stratified_split, ImageItemsDataset, build_transforms


def test_dataset_yields_normalized_tensor(tiny_dataset):
    root, names = tiny_dataset
    split = stratified_split(scan_dataset(root), val_split=0.34, seed=1)
    ds = ImageItemsDataset(split.val_items, build_transforms(train=False, intensity="medium"))
    x, y = ds[0]
    assert x.shape == (3, 300, 300)
    assert x.dtype == torch.float32
    assert isinstance(y, int)
