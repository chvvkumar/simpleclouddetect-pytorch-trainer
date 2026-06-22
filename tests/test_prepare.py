import os
from PIL import Image
from cloudtrainer.prepare import prepare_dataset


def test_prepare_resizes_into_new_folder_leaving_source_untouched(tiny_dataset, tmp_path):
    src, names = tiny_dataset
    out = os.path.join(tmp_path, "prepared")

    # record source state before
    src_before = {f for f in os.listdir(os.path.join(src, names[0]))}
    summary = prepare_dataset(src, out, size=(300, 300))

    assert summary["total"] == 18
    assert summary["class_names"] == names
    assert sum(summary["counts"][c] for c in names) == 18

    # output exists, resized to 300x300, class structure preserved
    for cls in names:
        outs = os.listdir(os.path.join(out, cls))
        assert len(outs) == 6
        im = Image.open(os.path.join(out, cls, outs[0]))
        assert im.size == (300, 300)

    # source untouched: same files, originals not resized
    src_after = {f for f in os.listdir(os.path.join(src, names[0]))}
    assert src_after == src_before
    orig = Image.open(os.path.join(src, names[0], sorted(src_before)[0]))
    assert orig.size == (64, 64)        # still the original size, not resized

    # source and output are different folders
    assert os.path.abspath(out) != os.path.abspath(src)


def test_prepare_rejects_single_class(tmp_path):
    one = os.path.join(tmp_path, "one")
    os.makedirs(os.path.join(one, "OnlyClass"))
    Image.new("RGB", (10, 10)).save(os.path.join(one, "OnlyClass", "a.jpg"))
    out = os.path.join(tmp_path, "out")
    import pytest
    with pytest.raises(ValueError):
        prepare_dataset(one, out)
