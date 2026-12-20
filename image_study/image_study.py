"""Bird or drone? How a camera classifier degrades when the sensor degrades, and whether abstaining helps.

Data: the Kaggle "Bird vs Drone" image set (Pexels images; Srivastav et al., Mendeley Data 2023), attached to the
notebook as an input dataset; labels come from the BT/DT (bird/drone) folder or file names. Images are not
redistributed.

Method: features from an ImageNet-pretrained ResNet-18 (frozen, CPU), logistic regression on top, trained on clean
images. The test images are then degraded as a camera in bad conditions would: Gaussian blur, sensor noise, low
resolution, low contrast (fog/dusk) and partial occlusion, each at three severities. For every condition: accuracy,
the share of drones called birds (the costly miss), expected calibration error, and the accuracy and coverage when
the system abstains ("unknown") below a confidence threshold chosen on clean validation images for 95% coverage.
"""

from __future__ import annotations

import argparse
import json
import os
import random

import numpy as np

EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
SEED = 0
SEVERITIES = (1, 2, 3)


def label_of(path: str):
    """Label from the file name, then the nearest folders: 'bird'/'BT...' or 'drone'/'uav'/'DT...'.
    Folder names that mention both (e.g. 'bird-vs-drone') are skipped."""
    parts = path.replace("\\", "/").split("/")[::-1][:4]
    for comp in parts:
        c = comp.lower()
        b = "bird" in c or c.startswith("bt")
        d = "drone" in c or "uav" in c or c.startswith("dt")
        if b != d:
            return "bird" if b else "drone"
    return None


def find_images(roots):
    items = []
    for root in roots:
        for d, _, files in os.walk(root, followlinks=True):
            for f in files:
                if f.lower().endswith(EXT):
                    p = os.path.join(d, f)
                    lab = label_of(p)
                    if lab:
                        items.append((p, lab))
    if not items:
        items = yolo_items(roots)
    return sorted(set(items))


def yolo_items(roots):
    """YOLO layout fallback: images/x.jpg with labels/x.txt; class names from a data.yaml if present
    (else class 0 = bird, 1 = drone). An image is used only if all its boxes share one class."""
    import re

    names = None
    for root in roots:
        for d, _, files in os.walk(root, followlinks=True):
            for f in files:
                if f.endswith((".yaml", ".yml")) and names is None:
                    txt = open(os.path.join(d, f), errors="ignore").read()
                    m = re.search(r"names\s*:\s*\[([^\]]+)\]", txt)
                    if m:
                        names = [x.strip(" '\"").lower() for x in m.group(1).split(",")]
    names = names or ["bird", "drone"]
    items = []
    for root in roots:
        for d, _, files in os.walk(root, followlinks=True):
            if os.path.basename(d).lower() != "images":
                continue
            ldir = os.path.join(os.path.dirname(d), "labels")
            for f in files:
                if not f.lower().endswith(EXT):
                    continue
                lf = os.path.join(ldir, os.path.splitext(f)[0] + ".txt")
                if not os.path.exists(lf):
                    continue
                cls = {line.split()[0] for line in open(lf) if line.strip()}
                if len(cls) == 1:
                    k = int(float(cls.pop()))
                    lab = names[k] if k < len(names) else None
                    lab = (
                        "bird"
                        if lab and "bird" in lab
                        else ("drone" if lab and ("drone" in lab or "uav" in lab) else None)
                    )
                    if lab:
                        items.append((os.path.join(d, f), lab))
    return items


def show_inputs(roots, depth=3):
    for root in roots:
        for d, sub, files in os.walk(root, followlinks=True):
            lvl = d[len(root) :].count(os.sep)
            if lvl <= depth:
                print("  " * lvl + os.path.basename(d) + "/", len(files), "files", files[:3], flush=True)
            else:
                sub[:] = []


def corrupt(img, kind, sev, rng):
    from PIL import Image, ImageEnhance, ImageFilter

    if kind == "clean":
        return img
    if kind == "blur":
        return img.filter(ImageFilter.GaussianBlur(radius=(1.5, 3, 5)[sev - 1]))
    if kind == "noise":
        a = np.asarray(img).astype(np.float32)
        a = a + rng.normal(0, (15, 35, 60)[sev - 1], a.shape)
        return Image.fromarray(a.clip(0, 255).astype(np.uint8))
    if kind == "low_resolution":
        s = (48, 24, 12)[sev - 1]
        return img.resize((s, s), Image.BILINEAR).resize(img.size, Image.NEAREST)
    if kind == "low_contrast":
        return ImageEnhance.Contrast(img).enhance((0.5, 0.3, 0.15)[sev - 1])
    if kind == "occlusion":
        a = np.asarray(img).copy()
        h, w = a.shape[:2]
        f = (0.25, 0.4, 0.55)[sev - 1]
        ph, pw = int(h * f), int(w * f)
        y, x = rng.integers(0, h - ph + 1), rng.integers(0, w - pw + 1)
        a[y : y + ph, x : x + pw] = 0
        return Image.fromarray(a)
    raise ValueError(kind)


def ece(p, y, bins=10):
    conf = np.maximum(p, 1 - p)
    pred = (p >= 0.5).astype(int)
    e = 0.0
    for lo in np.linspace(0.5, 1, bins, endpoint=False):
        m = (conf >= lo) & (conf < lo + 0.5 / bins)
        if m.any():
            e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(e)


def split_items(items, max_per_class=1500):
    """Balanced 60/15/25 split; the same seed gives the same split in every script."""
    random.seed(SEED)
    by = {"bird": [i for i in items if i[1] == "bird"], "drone": [i for i in items if i[1] == "drone"]}
    for k in by:
        random.shuffle(by[k])
        by[k] = by[k][:max_per_class]
    data = by["bird"] + by["drone"]
    random.shuffle(data)
    n = len(data)
    return by, (data[: int(0.6 * n)], data[int(0.6 * n) : int(0.75 * n)], data[int(0.75 * n) :])


def run(items, out, encode, max_per_class=1500):
    from sklearn.linear_model import LogisticRegression

    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(SEED)
    by, (tr, va, te) = split_items(items, max_per_class)
    y = lambda s: np.array([1 if l == "drone" else 0 for _, l in s])  # noqa: E731
    Xtr, Xva = encode([p for p, _ in tr], "clean", 1, rng), encode([p for p, _ in va], "clean", 1, rng)
    m = LogisticRegression(max_iter=3000, C=1.0).fit(Xtr, y(tr))
    pva = m.predict_proba(Xva)[:, 1]
    cva = np.maximum(pva, 1 - pva)
    thr = float(np.quantile(cva, 0.05))
    res = {
        "images": {"bird": len(by["bird"]), "drone": len(by["drone"])},
        "split": [len(tr), len(va), len(te)],
        "abstain_threshold": thr,
        "conditions": {},
    }
    yt = y(te)
    for kind in ("clean", "blur", "noise", "low_resolution", "low_contrast", "occlusion"):
        for sev in (1,) if kind == "clean" else SEVERITIES:
            p = m.predict_proba(encode([q for q, _ in te], kind, sev, rng))[:, 1]
            pred = (p >= 0.5).astype(int)
            conf = np.maximum(p, 1 - p)
            keep = conf >= thr
            res["conditions"][f"{kind}-{sev}"] = {
                "accuracy": float((pred == yt).mean()),
                "drones_called_birds": float(((pred == 0) & (yt == 1)).sum() / max(1, (yt == 1).sum())),
                "ece": ece(p, yt),
                "coverage": float(keep.mean()),
                "accuracy_when_answering": float((pred[keep] == yt[keep]).mean()) if keep.any() else float("nan"),
                "drones_called_birds_when_answering": float(
                    ((pred == 0) & (yt == 1) & keep).sum() / max(1, (yt == 1).sum())
                ),
            }
            print(kind, sev, {k: round(v, 3) for k, v in res["conditions"][f"{kind}-{sev}"].items()}, flush=True)
    with open(os.path.join(out, "summary.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    return res


def figure(res, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    C = res["conditions"]
    kinds = ["blur", "noise", "low_resolution", "low_contrast", "occlusion"]
    col = {
        "blur": "#1f5fbf",
        "noise": "#f2c12e",
        "low_resolution": "#d62728",
        "low_contrast": "#7cc47c",
        "occlusion": "#9e9e9e",
    }
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
    for k in kinds:
        xs = [0, 1, 2, 3]
        for j, (key, a) in enumerate((("accuracy", ax[0]), ("drones_called_birds", ax[1]), ("coverage", ax[2]))):
            a.plot(
                xs,
                [C["clean-1"][key]] + [C[f"{k}-{s}"][key] for s in (1, 2, 3)],
                "o-",
                color=col[k],
                label=k.replace("_", " "),
            )
    for a, t in zip(ax, ("Accuracy", "Drones called birds", "Share answered (rest: 'unknown')")):
        a.set_title(t)
        a.set_xticks([0, 1, 2, 3])
        a.set_xticklabels(["clean", "mild", "medium", "severe"])
        a.spines[["top", "right"]].set_visible(False)
        a.grid(alpha=0.3)
        a.set_ylim(0, 1)
    ax[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=160)


def make_encoder():
    import torch
    import torchvision
    from PIL import Image

    w = torchvision.models.ResNet18_Weights.IMAGENET1K_V1
    net = torchvision.models.resnet18(weights=w)
    net.fc = torch.nn.Identity()
    net.eval()
    tf = w.transforms()

    def encode(paths, kind, sev, rng, bs=64):
        feats = []
        for i in range(0, len(paths), bs):
            ims = []
            for p in paths[i : i + bs]:
                im = Image.open(p).convert("RGB").resize((224, 224))
                ims.append(tf(corrupt(im, kind, sev, rng)))
            with torch.no_grad():
                feats.append(net(torch.stack(ims)).numpy())
        return np.concatenate(feats)

    return encode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="image_study/results")
    ap.add_argument("--roots", nargs="+", default=["/kaggle/input"])
    a = ap.parse_args()
    items = find_images(a.roots)
    print("images", len(items), {l: sum(1 for _, x in items if x == l) for l in ("bird", "drone")}, flush=True)
    if not items:
        show_inputs(a.roots)
        raise SystemExit("No bird/drone images found: add a bird-vs-drone image dataset as notebook input")
    res = run(items, a.out, make_encoder())
    figure(res, os.path.join(a.out, "image_robustness.png"))


if __name__ == "__main__":
    main()
