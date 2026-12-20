from pathlib import Path

import numpy as np
import pandas as pd

FEATURES = [
    "rgb_shape",
    "rgb_motion",
    "rgb_brightness",
    "audio_low",
    "audio_high",
    "audio_periodicity",
    "telemetry_speed",
    "telemetry_altitude",
    "rgb_available",
    "audio_available",
    "telemetry_available",
]
LABELS = ["bird_like", "small_uav_like", "unknown_object"]


def make_data(n=1200, seed=42):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 3, n)
    centers = np.array(
        [
            [0.25, 0.35, 0.6, 0.65, 0.2, 0.25, 0.25, 0.4],
            [0.7, 0.65, 0.45, 0.2, 0.75, 0.7, 0.65, 0.6],
            [0.45, 0.5, 0.5, 0.45, 0.45, 0.45, 0.45, 0.5],
        ]
    )
    x = np.clip(centers[y] + rng.normal(0, 0.16, (n, 8)), 0, 1)
    avail = (rng.random((n, 3)) > 0.08).astype(float)
    x[:, :3] *= avail[:, [0]]
    x[:, 3:6] *= avail[:, [1]]
    x[:, 6:8] *= avail[:, [2]]
    df = pd.DataFrame(x, columns=FEATURES[:8])
    df[FEATURES[8:]] = avail
    df["label"] = [LABELS[i] for i in y]
    return df


def save(path="data/synthetic_sensor_data.csv", n=1200, seed=42):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    make_data(n, seed).to_csv(path, index=False)
    return path
