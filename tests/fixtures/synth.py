import os
from PIL import Image
import numpy as np


def make_dataset(root: str, classes=("Clear", "Cloudy", "Rain"), per_class=6, size=(64, 64)):
    """Create root/<class>/img_*.jpg with a distinct solid-ish color per class.

    Returns sorted class names. Images are small for fast tests; the trainer
    resizes to 300x300 regardless.
    """
    os.makedirs(root, exist_ok=True)
    rng = np.random.RandomState(0)
    base_colors = [(200, 60, 60), (60, 200, 60), (60, 60, 200), (200, 200, 60)]
    names = sorted(classes)
    for ci, cls in enumerate(names):
        d = os.path.join(root, cls)
        os.makedirs(d, exist_ok=True)
        color = base_colors[ci % len(base_colors)]
        for i in range(per_class):
            arr = np.zeros((size[1], size[0], 3), dtype=np.uint8)
            for ch in range(3):
                noise = rng.randint(-20, 20, size=(size[1], size[0]))
                arr[:, :, ch] = np.clip(color[ch] + noise, 0, 255)
            Image.fromarray(arr, "RGB").save(os.path.join(d, f"img_{i}.jpg"))
    return names
