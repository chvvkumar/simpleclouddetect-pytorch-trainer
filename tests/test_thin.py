import os
from PIL import Image
from cloudtrainer.thin import thin_dataset, KEPT, D_CLOSE, D_DUP


def _frame(folder, hhmmss, color, day="20260101"):
    Image.new("RGB", (64, 64), color).save(
        os.path.join(folder, f"image-{day}{hhmmss}.jpg"))


def test_temporal_thinning_drops_close_frames(tmp_path):
    src = tmp_path / "src" / "20260101-clean"
    src.mkdir(parents=True)
    # 5 distinct colors at 0, 30, 60, 90, 120 seconds.
    for i, hhmmss in enumerate(("000000", "000030", "000100", "000130", "000200")):
        _frame(str(src), hhmmss, (i * 50, 30, 200 - i * 20))
    out = tmp_path / "out"

    # 60s spacing, dedupe disabled: keep t=0, drop 30 (close), keep 60, drop 90, keep 120.
    r = thin_dataset(str(tmp_path / "src"), str(out),
                     min_interval_sec=60, hash_threshold=0)

    assert r["total"] == 5
    assert r["counts"][KEPT] == 3
    assert r["counts"][D_CLOSE] == 2
    # day folder structure is preserved
    kept = os.listdir(out / "20260101-clean")
    assert len(kept) == 3


def test_dedup_drops_near_duplicates(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    # 3 identical frames spaced past the temporal floor, so only dedupe can drop them.
    for hhmmss in ("000000", "000200", "000400"):
        _frame(str(src), hhmmss, (120, 120, 120))
    out = tmp_path / "out"

    r = thin_dataset(str(src), str(out), min_interval_sec=60, hash_threshold=8)

    assert r["total"] == 3
    assert r["counts"][KEPT] == 1
    assert r["counts"][D_DUP] == 2


def test_cancel_stops_early(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    for i in range(6):
        _frame(str(src), f"0000{i:02d}", (i, i, i))
    out = tmp_path / "out"

    r = thin_dataset(str(src), str(out), min_interval_sec=0, hash_threshold=0,
                     should_stop=lambda: True)
    # Stopped before copying anything.
    assert r["counts"][KEPT] == 0
