import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "image_study"))
import image_study as im  # noqa: E402


def _imgs(tmp):
    from PIL import Image
    rng = np.random.default_rng(0)
    for lab, val in (("Birds", 40), ("drone_images", 200)):
        d = tmp / "data" / lab; d.mkdir(parents=True)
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
