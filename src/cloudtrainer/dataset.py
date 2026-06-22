import os
import random
from dataclasses import dataclass, field

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
SMALL_CLASS_THRESHOLD = 5


@dataclass
class ScanResult:
    root: str
    class_names: list
    counts: dict
    files: dict                 # class_name -> list[abspath]
    total: int
    warnings: list = field(default_factory=list)


@dataclass
class SplitResult:
    class_names: list
    train_items: list           # list[(path, label_index)]
    val_items: list


def scan_dataset(root: str) -> ScanResult:
    if not os.path.isdir(root):
        raise ValueError(f"data dir not found: {root}")
    subdirs = sorted(
        d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))
    )
    if len(subdirs) < 2:
        raise ValueError("need at least 2 class folders")
    counts, files, warnings = {}, {}, []
    for cls in subdirs:
        paths = []
        for f in sorted(os.listdir(os.path.join(root, cls))):
            if f.lower().endswith(IMG_EXT):
                paths.append(os.path.join(root, cls, f))
        files[cls] = paths
        counts[cls] = len(paths)
        if len(paths) == 0:
            raise ValueError(f"class '{cls}' has no images")
        if len(paths) < SMALL_CLASS_THRESHOLD:
            warnings.append(f"class '{cls}' has only {len(paths)} images; add more for better accuracy")
    total = sum(counts.values())
    return ScanResult(root, subdirs, counts, files, total, warnings)


def stratified_split(res: ScanResult, val_split: float, seed: int = 42) -> SplitResult:
    rng = random.Random(seed)
    train_items, val_items = [], []
    for idx, cls in enumerate(res.class_names):
        paths = list(res.files[cls])
        rng.shuffle(paths)
        n_val = max(1, int(round(len(paths) * val_split))) if len(paths) > 1 else 0
        val = paths[:n_val]
        train = paths[n_val:] or paths           # never leave train empty
        train_items.extend((p, idx) for p in train)
        val_items.extend((p, idx) for p in val)
    rng.shuffle(train_items)
    rng.shuffle(val_items)
    return SplitResult(res.class_names, train_items, val_items)


def build_transforms(train: bool, intensity: str = "medium"):
    """Train/val transforms. Augmentation suits a fixed-orientation fisheye:
    horizontal flip + photometric jitter + small rotation, NO vertical flip."""
    from torchvision import transforms
    from cloudtrainer.preprocess import INPUT_SIZE, IMAGENET_MEAN, IMAGENET_STD

    norm = transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    resize = transforms.Resize((INPUT_SIZE[1], INPUT_SIZE[0]))  # (H, W)
    if not train:
        return transforms.Compose([resize, transforms.ToTensor(), norm])

    jitter = {"light": 0.1, "medium": 0.2, "strong": 0.3}.get(intensity, 0.2)
    rot = {"light": 5, "medium": 10, "strong": 15}.get(intensity, 10)
    return transforms.Compose([
        resize,
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(rot),
        transforms.ColorJitter(brightness=jitter, contrast=jitter, saturation=jitter),
        transforms.ToTensor(),
        norm,
    ])


# Module-level (picklable) Dataset so multiprocessing DataLoader workers can use
# the 'spawn' start method. Spawn is required because training runs inside the web
# server's threaded process, where forking workers can deadlock; spawn forks a
# clean interpreter, but it must pickle the dataset, which a closure class cannot.
from torch.utils.data import Dataset as _TorchDataset


class ImageItemsDataset(_TorchDataset):
    def __init__(self, items, transform, cache_ram=False):
        self.items = items
        self.transform = transform
        self.cache_ram = cache_ram
        self._cache = {}

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        from PIL import Image
        from cloudtrainer.preprocess import INPUT_SIZE
        path, label = self.items[i]
        if self.cache_ram and path in self._cache:
            img = self._cache[path]
        else:
            img = Image.open(path)
            img.draft("RGB", INPUT_SIZE)        # reduced-scale decode for speed
            img = img.convert("RGB")
            if self.cache_ram:
                # Cache the resized image, not the full-resolution original.
                # Source frames can be ~3336x3360 (~33MB decoded each); caching
                # those exhausts RAM. The pipeline resizes to INPUT_SIZE first
                # anyway, so caching at that size is equivalent and ~125x smaller.
                img = img.resize(INPUT_SIZE)
                self._cache[path] = img
        return self.transform(img), label
