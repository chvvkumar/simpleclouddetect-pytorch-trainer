import numpy as np
from PIL import Image
from cloudtrainer.preprocess import preprocess_to_nchw, IMAGENET_MEAN, IMAGENET_STD


def test_shape_and_dtype():
    img = Image.new("RGB", (500, 480), (123, 50, 200))
    out = preprocess_to_nchw(img)
    assert out.shape == (1, 3, 300, 300)
    assert out.dtype == np.float32


def test_imagenet_normalization_golden_values():
    # Pure red image must match the detection app golden values exactly.
    arr = np.zeros((300, 300, 3), dtype=np.uint8)
    arr[:, :, 0] = 255
    out = preprocess_to_nchw(Image.fromarray(arr, "RGB"))
    expected_red = (1.0 - 0.485) / 0.229
    expected_green = (0.0 - 0.456) / 0.224
    assert np.allclose(out[0, 0].mean(), expected_red, atol=1e-4)
    assert np.allclose(out[0, 1].mean(), expected_green, atol=1e-4)


def test_converts_non_rgb():
    img = Image.new("L", (300, 300), 128)  # grayscale
    out = preprocess_to_nchw(img)
    assert out.shape == (1, 3, 300, 300)


def test_constants():
    assert IMAGENET_MEAN == [0.485, 0.456, 0.406]
    assert IMAGENET_STD == [0.229, 0.224, 0.225]
