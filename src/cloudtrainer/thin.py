import os
import re
import shutil
import threading
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor

from PIL import Image

from cloudtrainer.sort import IMAGE_EXTS, _worker_count, _unique_dest

# Count keys (also shown in the UI counts table).
KEPT = "kept"
D_CLOSE = "dropped (close in time)"
D_DUP = "dropped (near-duplicate)"

# All-sky frames are named like image-YYYYMMDDHHMMSS.jpg.
_TS_RE = re.compile(r"(\d{8})(\d{6})")


def _capture_time(path):
    """Best-effort (epoch_seconds, day_key 'YYYYMMDD') for an image.

    Parsed from the filename timestamp when present, else the file mtime.
    The day_key groups a capture session so thinning runs per day.
    """
    m = _TS_RE.search(os.path.basename(path))
    if m:
        try:
            dt = datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S")
            return dt.timestamp(), m.group(1)
        except ValueError:
            pass
    mtime = os.path.getmtime(path)
    return mtime, datetime.fromtimestamp(mtime).strftime("%Y%m%d")


def _dhash(img, hash_size=8):
    """64-bit difference hash: compare adjacent pixels of a small grayscale image.
    Near-identical frames produce hashes a few bits apart (small Hamming distance).
    """
    g = img.convert("L").resize((hash_size + 1, hash_size), Image.BILINEAR)
    px = list(g.getdata())
    w = hash_size + 1
    bits = 0
    for row in range(hash_size):
        base = row * w
        for col in range(hash_size):
            bits = (bits << 1) | (1 if px[base + col] < px[base + col + 1] else 0)
    return bits


def _hamming(a, b):
    return bin(a ^ b).count("1")


def thin_dataset(source_dir, out_dir, min_interval_sec=120, hash_threshold=6,
                 progress_cb=None, workers=None, should_stop=None):
    """Copy a temporally-thinned, deduplicated subset of source_dir into out_dir.

    For each capture day (independently, in parallel) frames are walked in time
    order and a frame is KEPT only when both hold versus the last kept frame:
      - at least `min_interval_sec` seconds have passed (temporal thinning), and
      - its perceptual hash differs by >= `hash_threshold` bits (dedup).
    Set hash_threshold=0 to skip the visual dedup and thin by time only. The
    relative folder structure (the day folders) is preserved so a later
    day-disjoint train/val split stays possible. The source is never modified.

    Returns {total, counts, errors, out_dir, kept, min_interval_sec,
    hash_threshold, workers}.
    """
    source_dir = os.path.abspath(source_dir)
    out_dir = os.path.abspath(out_dir)
    os.makedirs(out_dir, exist_ok=True)

    # Gather (path, rel_dir, time, day), skipping anything already in out_dir.
    items = []
    for root, _dirs, files in os.walk(source_dir):
        for f in sorted(files):
            if not f.lower().endswith(IMAGE_EXTS):
                continue
            p = os.path.join(root, f)
            if os.path.abspath(p).startswith(out_dir + os.sep):
                continue
            t, day = _capture_time(p)
            items.append((p, os.path.relpath(root, source_dir), t, day))

    total = len(items)
    by_day = {}
    for it in items:
        by_day.setdefault(it[3], []).append(it)
    for day in by_day:
        by_day[day].sort(key=lambda x: x[2])  # chronological

    counts = {KEPT: 0, D_CLOSE: 0, D_DUP: 0}
    errors = []
    lock = threading.Lock()
    progress = {"done": 0}

    def process_day(day_items):
        last_t = None
        last_hash = None
        for (path, rel, t, _day) in day_items:
            if should_stop and should_stop():
                return
            try:
                if last_t is not None and (t - last_t) < min_interval_sec:
                    with lock:
                        counts[D_CLOSE] += 1
                    continue
                if hash_threshold > 0:
                    with Image.open(path) as img:
                        img.draft("L", (64, 64))  # fast reduced-scale decode
                        h = _dhash(img)
                    if last_hash is not None and _hamming(h, last_hash) < hash_threshold:
                        with lock:
                            counts[D_DUP] += 1
                        continue
                    last_hash = h
                dest_dir = out_dir if rel in (".", "") else os.path.join(out_dir, rel)
                with lock:
                    os.makedirs(dest_dir, exist_ok=True)
                    dest = _unique_dest(dest_dir, os.path.basename(path))
                    open(dest, "a").close()  # reserve the name under the lock
                shutil.copy2(path, dest)
                last_t = t
                with lock:
                    counts[KEPT] += 1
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

    n_workers = _worker_count(workers)
    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        list(pool.map(process_day, by_day.values()))

    return {"total": total, "counts": counts, "errors": errors,
            "out_dir": out_dir, "kept": counts[KEPT],
            "min_interval_sec": min_interval_sec, "hash_threshold": hash_threshold,
            "workers": n_workers}
