import pytest
torch = pytest.importorskip("torch")
from cloudtrainer.model import build_model


def test_mobilenet_head_matches_num_classes():
    m = build_model("mobilenet_v3_large", num_classes=5, pretrained=False)
    x = torch.zeros(1, 3, 300, 300)
    out = m(x)
    assert out.shape == (1, 5)


def test_resnet_head_matches_num_classes():
    m = build_model("resnet18", num_classes=3, pretrained=False)
    out = m(torch.zeros(2, 3, 300, 300))
    assert out.shape == (2, 3)


def test_freeze_backbone_leaves_head_trainable():
    m = build_model("mobilenet_v3_large", num_classes=4, pretrained=False, freeze_backbone=True)
    trainable = [n for n, p in m.named_parameters() if p.requires_grad]
    assert trainable, "head must remain trainable"
    assert all("classifier" in n for n in trainable)
