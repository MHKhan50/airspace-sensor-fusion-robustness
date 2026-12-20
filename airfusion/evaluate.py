from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split

from .data import FEATURES, save
from .train import main as train


def main():
    if not Path("data/synthetic_sensor_data.csv").exists():
        save()
    if not Path("artifacts/baseline.joblib").exists():
        train()
    d = pd.read_csv("data/synthetic_sensor_data.csv")
    _, x, _, y = train_test_split(d[FEATURES], d.label, test_size=0.2, random_state=42, stratify=d.label)
    p = joblib.load("artifacts/baseline.joblib").predict(x)
    print(classification_report(y, p, zero_division=0))
    print("Balanced accuracy:", balanced_accuracy_score(y, p))
    print("Macro F1:", f1_score(y, p, average="macro"))


if __name__ == "__main__":
    main()
