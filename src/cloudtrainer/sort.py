import os
import csv
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor

from PIL import Image

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
REVIEW_DIR = "_review"
DECODE_TARGET = (300, 300)


def _worker_count(requested):
    if requested and requested > 0:
        return requested
    return min(32, (os.cpu_count() or 4))


def list_images(source_dir, skip_under=None):
    """Recursively list image files under source_dir.

    skip_under: an absolute path; any file inside it is skipped (used to avoid
    re-ingesting files already copied into the output folder).
    """
    skip_abs = os.path.abspath(skip_under) if skip_under else None
    out = []
    for root, _dirs, files in os.walk(source_dir):
        for f in sorted(files):
            if not f.lower().endswith(IMAGE_EXTS):
                continue
            p = os.path.join(root, f)
            if skip_abs and os.path.abspath(p).startswith(skip_abs + os.sep):
                continue
            out.append(p)
    return sorted(out)


def _unique_dest(dest_dir, filename):
    base, ext = os.path.splitext(filename)
    candidate = os.path.join(dest_dir, filename)
    i = 1
    while os.path.exists(candidate):
        candidate = os.path.join(dest_dir, f"{base}_{i}{ext}")
        i += 1
    return candidate


def classify_and_copy(model_path, class_names, source_dir, out_dir,
                      threshold=0.6, move=False, progress_cb=None,
                      fast_decode=True, workers=None, should_stop=None,
                      skip_review=False):
    """Classify every image under source_dir with the run's ONNX model and copy
    (or move) it into out_dir/<predicted_class>/. Predictions below `threshold`
    confidence go to out_dir/_review/. Writes a predictions.csv manifest.

    skip_review: when True, images below `threshold` are dropped instead of being
    filed under _review/ -- no _review folder is created and the source image is
    left untouched (even when move=True). Use this to keep only high-confidence
    images (e.g. threshold=0.9). Dropped images are still counted (under the
    _review tally) and recorded in the manifest with filed_to="_dropped".

    Decoding and inference run on a thread pool sized to the CPU core count
    (override with `workers`). `fast_decode` uses a reduced-scale JPEG decode for
    speed, which is fine for a triage pre-sort. ONNX Runtime Run() and PIL decode
    both release the GIL, so threads scale.

    Returns {total, counts (per class + _review), errors, out_dir, manifest,
    workers}. The source folder is never modified when move=False.
    """
    from cloudtrainer.predict import Predictor

    out_dir = os.path.abspath(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    images = list_images(source_dir, skip_under=out_dir)
    total = len(images)
    n_workers = _worker_count(workers)

    # One session per call; ORT Run() is thread-safe. Keep intra-op threads at 1
    # so our pool, not nested ORT threads, owns the parallelism (avoids
    # oversubscription).
    predictor = Predictor(model_path, class_names, intra_op_threads=1)

    counts = {c: 0 for c in class_names}
    counts[REVIEW_DIR] = 0
    errors = []
    manifest = []
    lock = threading.Lock()
    progress = {"done": 0}

    def handle(path):
        if should_stop and should_stop():
            return  # cooperative cancel: remaining files become quick no-ops
        try:
            with Image.open(path) as img:
                if fast_decode:
                    img.draft("RGB", DECODE_TARGET)  # reduced-scale libjpeg decode
                result = predictor.predict_image(img)
            top, conf = result["class_name"], result["confidence"]
            if conf < threshold and skip_review:
                # Drop low-confidence image: no _review folder, no copy, and the
                # source is left as-is even under move=True.
                with lock:
                    counts[REVIEW_DIR] += 1
                    manifest.append({"file": path, "predicted_class": top,
                                     "confidence": round(conf, 4), "filed_to": "_dropped"})
                return
            target = top if conf >= threshold else REVIEW_DIR
            dest_dir = os.path.join(out_dir, target)
            with lock:
                os.makedirs(dest_dir, exist_ok=True)
                dest = _unique_dest(dest_dir, os.path.basename(path))
                open(dest, "a").close()  # reserve the name so concurrent calls differ
            if move:
                shutil.copy2(path, dest)
                os.remove(path)
            else:
                shutil.copy2(path, dest)
            with lock:
                counts[target] += 1
                manifest.append({"file": path, "predicted_class": top,
                                 "confidence": round(conf, 4), "filed_to": target})
        except Exception as e:  # unreadable/corrupt image, keep going
            with lock:
                errors.append([path, str(e)])
        finally:
            with lock:
                progress["done"] += 1
                done = progress["done"]
                snapshot = dict(counts)
            if progress_cb:
                progress_cb(done, total, snapshot)

    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        list(pool.map(handle, images))

    manifest.sort(key=lambda r: r["file"])  # stable, source-ordered manifest
    manifest_path = os.path.join(out_dir, "predictions.csv")
    with open(manifest_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["file", "predicted_class", "confidence", "filed_to"])
        writer.writeheader()
        writer.writerows(manifest)

    return {"total": total, "counts": counts, "errors": errors,
            "out_dir": out_dir, "manifest": manifest_path, "workers": n_workers}
