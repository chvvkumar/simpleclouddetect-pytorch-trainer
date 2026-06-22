import numpy as np
from PIL import Image

INPUT_SIZE = (300, 300)  # (width, height)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def preprocess_to_nchw(image: Image.Image) -> np.ndarray:
    """Mirror of simpleCloudDetect detect.py._preprocess_image.

    Plain resize to 300x300, scale to [0,1], ImageNet-normalize, NCHW float32.
    This is the single source of truth for train/serve parity.
    """
    if image.mode != "RGB":
        image = image.convert("RGB")
    image = image.resize(INPUT_SIZE, Image.Resampling.LANCZOS)
    data = np.asarray(image).astype(np.float32) / 255.0
    mean = np.array(IMAGENET_MEAN, dtype=np.float32)
    std = np.array(IMAGENET_STD, dtype=np.float32)
    data = (data - mean) / std
    data = data.transpose(2, 0, 1)
    return np.expand_dims(data, axis=0)
