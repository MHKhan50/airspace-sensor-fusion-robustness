import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "image_study"))
import image_study as im  # noqa: E402


def _imgs(tmp):
    from PIL import Image

    rng = np.random.default_rng(0)
    for lab, val in (("Birds", 40), ("drone_images", 200)):
        d = tmp / "data" / lab
        d.mkdir(parents=True)
        for i in range(40):
            a = np.clip(rng.normal(val, 20, (32, 32, 3)), 0, 255).astype(np.uint8)
            Image.fromarray(a).save(d / f"{i}.png")
    return im.find_images([str(tmp)])


def _encode(paths, kind, sev, rng):
    from PIL import Image

    out = []
    for p in paths:
        a = np.asarray(im.corrupt(Image.open(p).convert("RGB"), kind, sev, rng)).astype(float)
        out.append([a.mean(), a.std()])
    return np.array(out)


def test_find_and_run(tmp_path):
    items = _imgs(tmp_path)
    assert len(items) == 80 and {l for _, l in items} == {"bird", "drone"}
    res = im.run(items, str(tmp_path / "out"), _encode)
    assert res["conditions"]["clean-1"]["accuracy"] > 0.9
    assert res["conditions"]["low_contrast-3"]["accuracy"] <= 1.0
    im.figure(res, str(tmp_path / "f.png"))


def test_label_of():
    assert im.label_of("/kaggle/input/bird-vs-drone/Dataset/train/images/BT (12).jpg") == "bird"
    assert im.label_of("/kaggle/input/bird-vs-drone/Dataset/test/DT/x.jpg") == "drone"
    assert im.label_of("/kaggle/input/bird-vs-drone/Dataset/train/labels/a.jpg") is None


def test_yolo_fallback(tmp_path):
    from PIL import Image

    for split in ("train",):
        (tmp_path / split / "images").mkdir(parents=True)
        (tmp_path / split / "labels").mkdir()
        for i, c in enumerate([0, 1, 1]):
            Image.fromarray(np.zeros((8, 8, 3), np.uint8)).save(tmp_path / split / "images" / f"x{i}.jpg")
            (tmp_path / split / "labels" / f"x{i}.txt").write_text(f"{c} 0.5 0.5 0.2 0.2\n")
    (tmp_path / "data.yaml").write_text("names: ['bird', 'drone']\n")
    items = im.find_images([str(tmp_path)])
    assert sorted(l for _, l in items) == ["bird", "drone", "drone"]


def test_followup(tmp_path):
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "image_study"))
    import followup as fu
    from PIL import Image

    main = _imgs(tmp_path / "m")
    rng = np.random.default_rng(1)
    for lab, val in (("bird", 50), ("drone", 190)):
        d = tmp_path / "e" / lab
        d.mkdir(parents=True)
        for i in range(30):
            Image.fromarray(np.clip(rng.normal(val, 25, (32, 32, 3)), 0, 255).astype(np.uint8)).save(d / f"e{i}.png")
    ext = im.find_images([str(tmp_path / "e")])
    res = fu.run(main, ext, str(tmp_path / "o"), _encode, n_boot=20)
    assert 0 <= res["near_duplicates"]["test_with_near_copy_in_train"] <= 1
    lo, hi = res["conditions"]["clean-1"]["ci95"]["accuracy"]
    assert lo <= res["conditions"]["clean-1"]["accuracy"] <= hi
    assert "external" in res and 0 <= res["external"]["near_copy_of_training_image"] <= 1
    fu.figure(res, str(tmp_path / "f.png"))
    assert fu.find_dir(str(tmp_path), "e") is not None
