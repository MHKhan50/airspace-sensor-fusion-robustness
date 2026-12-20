"""Follow-up checks on the bird-vs-drone study (a reviewer's three questions).

1. Near duplicates: are test images near copies of training images? Each test image is matched to its nearest
   training image by a 64-bit difference hash (Hamming distance <= 6) and by ResNet-18 feature cosine (>= 0.95);
   clean results are recomputed on the test images with no near copy.
2. Intervals: 95% bootstrap intervals (1,000 resamples of test images) for every condition of the main study.
3. Another dataset: the classifier and the abstention threshold, both fixed on the first dataset, are applied
   unchanged to a second bird-vs-drone image set, clean and under blur and low resolution. Images of the second set
   that are near copies of training images are reported and excluded.

Same split (same seed) as image_study.py. Images are not redistributed.
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np

import image_study as im

KINDS = ("clean", "blur", "noise", "low_resolution", "low_contrast", "occlusion")
EXTERNAL = (
    ("clean", 1),
    ("blur", 1),
    ("blur", 2),
    ("blur", 3),
    ("low_resolution", 1),
    ("low_resolution", 2),
    ("low_resolution", 3),
)


def find_dir(base: str, name: str):
    """Directory called `name` under `base`, up to 4 levels down (Kaggle input paths vary)."""
    for d, sub, _ in os.walk(base, followlinks=True):
        if os.path.basename(d) == name:
            return d
        if d[len(base) :].count(os.sep) >= 4:
            sub[:] = []
    return None


def dhash(path: str) -> np.ndarray:
    from PIL import Image

    a = np.asarray(Image.open(path).convert("L").resize((9, 8)), dtype=np.int16)
    return np.packbits((a[:, 1:] > a[:, :-1]).ravel())


def nearest(Ha, Hb, Fa, Fb):
    """For each row of a: smallest Hamming distance to b, and highest feature cosine to b."""
    ham = np.array([np.unpackbits(np.bitwise_xor(Hb, h), axis=1).sum(1).min() for h in Ha])
    na = Fa / np.linalg.norm(Fa, axis=1, keepdims=True)
    nb = Fb / np.linalg.norm(Fb, axis=1, keepdims=True)
    cos = np.concatenate([(na[i : i + 512] @ nb.T).max(1) for i in range(0, len(na), 512)])
    return ham, cos


def metrics(p, y, thr):
    if len(y) == 0:
        return {
            "n": 0,
            "accuracy": None,
            "drones_called_birds": None,
            "coverage": None,
            "accuracy_when_answering": None,
            "drones_called_birds_when_answering": None,
        }
    pred = (p >= 0.5).astype(int)
    keep = np.maximum(p, 1 - p) >= thr
    dr = y == 1
    return {
        "n": int(len(y)),
        "accuracy": float((pred == y).mean()),
        "drones_called_birds": float(((pred == 0) & dr).sum() / max(1, dr.sum())),
        "coverage": float(keep.mean()),
        "accuracy_when_answering": float((pred[keep] == y[keep]).mean()) if keep.any() else None,
        "drones_called_birds_when_answering": float(((pred == 0) & dr & keep).sum() / max(1, dr.sum())),
    }


def boot(p, y, thr, n=1000, seed=0):
    if len(y) == 0:
        return None
    rng = np.random.default_rng(seed)
    out = {}
    draws = [metrics(p[b], y[b], thr) for b in (rng.integers(0, len(y), len(y)) for _ in range(n))]
    for k in (
        "accuracy",
        "drones_called_birds",
        "coverage",
        "accuracy_when_answering",
        "drones_called_birds_when_answering",
    ):
        v = [d[k] for d in draws if d[k] is not None]
        out[k] = [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if v else None
    return out


def run(items, ext_items, out, encode, max_per_class=1500, ext_per_class=1000, n_boot=1000):
    from sklearn.linear_model import LogisticRegression

    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(1)
    _, (tr, va, te) = im.split_items(items, max_per_class)
    y = lambda s: np.array([1 if lab == "drone" else 0 for _, lab in s])  # noqa: E731
    Ftr, Fva, Fte = (encode([p for p, _ in s], "clean", 1, rng) for s in (tr, va, te))
    m = LogisticRegression(max_iter=3000, C=1.0).fit(Ftr, y(tr))
    pva = m.predict_proba(Fva)[:, 1]
    thr = float(np.quantile(np.maximum(pva, 1 - pva), 0.05))
    Htr = np.stack([dhash(p) for p, _ in tr])
    Hte = np.stack([dhash(p) for p, _ in te])
    res = {"split": [len(tr), len(va), len(te)], "abstain_threshold": thr, "bootstrap_resamples": n_boot}

    # 1. near duplicates
    ham, cos = nearest(Hte, Htr, Fte, Ftr)
    dup = (ham <= 6) | (cos >= 0.95)
    yte = y(te)
    pte = m.predict_proba(Fte)[:, 1]
    res["near_duplicates"] = {
        "test_with_near_copy_in_train": float(dup.mean()),
        "by_hash": float((ham <= 6).mean()),
        "by_features": float((cos >= 0.95).mean()),
        "clean_all": metrics(pte, yte, thr),
        "clean_without_near_copies": metrics(pte[~dup], yte[~dup], thr),
    }
    print("near duplicates", res["near_duplicates"], flush=True)

    # 2. intervals for every condition
    res["conditions"] = {}
    for kind in KINDS:
        for sev in (1,) if kind == "clean" else im.SEVERITIES:
            p = pte if kind == "clean" else m.predict_proba(encode([q for q, _ in te], kind, sev, rng))[:, 1]
            res["conditions"][f"{kind}-{sev}"] = {**metrics(p, yte, thr), "ci95": boot(p, yte, thr, n_boot)}
            print(kind, sev, round(res["conditions"][f"{kind}-{sev}"]["accuracy"], 3), flush=True)

    # 3. another dataset, everything fixed
    if ext_items:
        _, (a, b, c) = im.split_items(ext_items, ext_per_class)
        ext = a + b + c
        He = np.stack([dhash(p) for p, _ in ext])
        Fe = encode([p for p, _ in ext], "clean", 1, rng)
        eh, ec = nearest(He, Htr, Fe, Ftr)
        edup = (eh <= 6) | (ec >= 0.95)
        ye = y(ext)
        res["external"] = {
            "images": {"bird": int((ye == 0).sum()), "drone": int((ye == 1).sum())},
            "near_copy_of_training_image": float(edup.mean()),
            "conditions": {},
        }
        keep = ~edup
        paths = [q for (q, _), k in zip(ext, keep) if k]
        yk = ye[keep]
        for kind, sev in EXTERNAL if keep.any() else ():
            F = Fe[keep] if kind == "clean" else encode(paths, kind, sev, rng)
            p = m.predict_proba(F)[:, 1]
            res["external"]["conditions"][f"{kind}-{sev}"] = {**metrics(p, yk, thr), "ci95": boot(p, yk, thr, n_boot)}
            print(
                "external", kind, sev, round(res["external"]["conditions"][f"{kind}-{sev}"]["accuracy"], 3), flush=True
            )
    with open(os.path.join(out, "followup_summary.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    return res


def figure(res, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
    nd = res["near_duplicates"]
    lab = ["all test", "no near copy"]
    for j, (k, c) in enumerate((("accuracy", "#1f5fbf"), ("accuracy_when_answering", "#7cc47c"))):
        v = [nd["clean_all"][k] or 0, nd["clean_without_near_copies"][k] or 0]
        ax[0].bar(np.arange(2) + (j - 0.5) * 0.38, v, 0.38, color=c, label=k.replace("_", " "))
    ax[0].set_xticks(
        range(2), [f"{lab[0]}\n(n={nd['clean_all']['n']})", f"{lab[1]}\n(n={nd['clean_without_near_copies']['n']})"]
    )
    ax[0].set_ylim(0.8, 1.0)
    ax[0].legend(frameon=False, fontsize=8, loc="lower right")
    ax[0].set_title(f"Clean test: {nd['test_with_near_copy_in_train']:.1%} have a near copy in training", fontsize=10)
    C = res["conditions"]
    names = list(C)
    x = np.arange(len(names))
    for k, c in (("accuracy", "#1f5fbf"), ("drones_called_birds", "#d62728")):
        v = np.array([C[n][k] for n in names])
        lo = np.array([C[n]["ci95"][k] for n in names])
        ax[1].errorbar(x, v, yerr=[v - lo[:, 0], lo[:, 1] - v], fmt="o", color=c, capsize=2, label=k.replace("_", " "))
    ax[1].set_xticks(
        x,
        [n.replace("low_resolution", "lowres").replace("low_contrast", "contrast") for n in names],
        rotation=70,
        fontsize=7,
    )
    ax[1].set_ylim(0, 1.02)
    ax[1].legend(frameon=False, fontsize=8)
    ax[1].set_title("All conditions with 95% bootstrap intervals", fontsize=10)
    if "external" in res:
        E = res["external"]["conditions"]
        en = list(E)
        xe = np.arange(len(en))
        for k, c in (
            ("accuracy", "#1f5fbf"),
            ("drones_called_birds", "#d62728"),
            ("coverage", "#f2c12e"),
            ("accuracy_when_answering", "#7cc47c"),
        ):
            v = np.array([E[n][k] if E[n][k] is not None else np.nan for n in en])
            ax[2].plot(xe, v, "o-", color=c, label=k.replace("_", " "))
        ax[2].set_xticks(xe, [n.replace("low_resolution", "lowres") for n in en], rotation=40, fontsize=8)
        ax[2].set_ylim(0, 1.02)
        ax[2].legend(frameon=False, fontsize=8)
        ax[2].set_title(
            f"Second dataset, model and threshold unchanged\n({res['external']['near_copy_of_training_image']:.1%} near copies of training images excluded)",
            fontsize=10,
        )
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
        a.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=160)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="image_study/results")
    ap.add_argument("--base", default="/kaggle/input")
    ap.add_argument("--main", default="bird-vs-drone")
    ap.add_argument("--external", default="birds-vs-drone-dataset")
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args()
    md, ed = find_dir(a.base, a.main), find_dir(a.base, a.external)
    print("main dataset:", md, "| second dataset:", ed, flush=True)
    if md is None:
        im.show_inputs([a.base])
        raise SystemExit(f"Dataset folder '{a.main}' not found: add the stealthknight Bird vs Drone dataset")
    items = im.find_images([md])
    ext = im.find_images([ed]) if ed else []
    print(
        "main",
        len(items),
        "second",
        len(ext),
        {l: sum(1 for _, x in ext if x == l) for l in ("bird", "drone")},
        flush=True,
    )
    if ed and not ext:
        im.show_inputs([ed])
    res = run(items, ext, a.out, im.make_encoder(), n_boot=a.boot)
    figure(res, os.path.join(a.out, "followup.png"))


if __name__ == "__main__":
    main()
