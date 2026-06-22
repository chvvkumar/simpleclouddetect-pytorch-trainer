import os
import pytest
from tests.fixtures.synth import make_dataset


@pytest.fixture
def tiny_dataset(tmp_path):
    root = os.path.join(tmp_path, "data")
    names = make_dataset(root)
    return root, names


@pytest.fixture
def runs_dir(tmp_path):
    d = os.path.join(tmp_path, "runs")
    os.makedirs(d, exist_ok=True)
    return d
