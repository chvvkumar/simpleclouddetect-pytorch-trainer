import os
import threading
from concurrent.futures import ThreadPoolExecutor

from PIL import Image

from cloudtrainer.dataset import scan_dataset
from cloudtrainer.preprocess import INPUT_SIZE
from cloudtrainer.sort import _worker_count


def prepare_dataset(source_dir, out_dir, size=INPUT_SIZE, progress_cb=None,
                    workers=None, should_stop=None):
    """Write a resized (size x size) copy of a folder-per-class dataset to out_dir,
    preserving the class structure. Training on the prepared folder makes the cold
    first epoch fast because decode is trivial.

    Returns {total, counts (per class), errors, out_dir, class_names, workers}.
    """
    scan = scan_dataset(source_dir)            # validates >=2 classes, lists files
    out_dir = os.path.abspath(out_dir)
    os.makedirs(out_dir, exist_ok=True)

    items = [(p, cls) for cls in scan.class_names for p in scan.files[cls]]
    total = len(items)
    counts = {c: 0 for c in scan.class_names}
    errors = []
    lock = threading.Lock()
    progress = {"done": 0}

    for cls in scan.class_names:
        os.makedirs(os.path.join(out_dir, cls), exist_ok=True)

    def handle(item):
        if should_stop and should_stop():
            return  # cooperative cancel: remaining files become quick no-ops
        path, cls = item
        try:
            with Image.open(path) as img:
                img.draft("RGB", size)                 # reduced-scale decode
                img = img.convert("RGB").resize(size)
            dest = os.path.join(out_dir, cls, os.path.basename(path))
            ext = os.path.splitext(path)[1].lower()
            if ext in (".jpg", ".jpeg"):
                img.save(dest, "JPEG", quality=95)
            elif ext == ".png":
                img.save(dest, "PNG")
            else:
                img.save(dest)
            with lock:
                counts[cls] += 1
        except Exception as e:
            with lock:
                errors.append([path, str(e)])
        finally:
            with lock:
                progress["done"] += 1
                done = progress["done"]
                snapshot = dict(counts)
            if progress_cb:
                progress_cb(done, total, snapshot)

    with ThreadPoolExecutor(max_workers=_worker_count(workers)) as pool:
        list(pool.map(handle, items))

    return {"total": total, "counts": counts, "errors": errors,
            "out_dir": out_dir, "class_names": scan.class_names,
            "workers": _worker_count(workers)}
