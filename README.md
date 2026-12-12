# AirFusion

Research code for **reliability-aware multimodal sensor fusion** in civilian airspace safety: classifying an airborne
object as bird-like, small-UAV-like or unknown from passive image-summary, acoustic-summary and telemetry-summary
features, and testing how the classifier behaves when sensors are noisy or missing. It is a classification study only;
it does not control aircraft or act on what it classifies.

**Status:** the fusion pipeline in `airfusion/` runs on **synthetic** data and makes no claim. The camera study in
`image_study/` uses **real images** and its results are below.

## Results: bird or drone when the camera degrades

**Question.** A camera classifier that separates birds from small drones works on clean images. How does it fail when
the image is blurred, noisy, low-resolution, low-contrast or partly blocked, and does letting it say "unknown" make
its answers safe?

**Data and method.** 1,500 bird and 1,500 drone images from the Kaggle "Bird vs Drone" set (Pexels photographs;
images are not redistributed), split 60/15/25 (1,800 train, 450 validation, 750 test; 367 test drones). Features from a
frozen ImageNet ResNet-18, logistic regression on top, trained on clean images only. Test images are degraded at
three severities: Gaussian blur (radius 1.5/3/5 px), sensor noise (sd 15/35/60 grey levels), low resolution
(48/24/12 px and back), low contrast (factor 0.5/0.3/0.15) and a black occluding patch (25/40/55% of each side). The
"unknown" threshold (confidence 0.989) is fixed on clean validation images so that 95% of them get an answer, and
then left unchanged. Code: `image_study/image_study.py`; Kaggle notebook `notebooks/bird_drone_robustness_cpu.ipynb`;
numbers in `image_study/results/summary.json`.

![Accuracy, drones called birds and share answered by corruption and severity](image_study/results/image_robustness.png)

| Condition (severity) | Accuracy | Drones called birds | Answered | Accuracy when answering | Drones called birds when answering |
|---|---|---|---|---|---|
| Clean | 99.7% | 0.3% | 95% | 100% | 0.0% |
| Blur (1 / 2 / 3) | 96.7 / 91.9 / 74.7% | 5.2 / 12.3 / 49.3% | 80 / 57 / 40% | 100 / 99.8 / 94.6% | 0.0 / 0.3 / 4.4% |
| Noise | 98.8 / 96.3 / 92.1% | 2.2 / 5.7 / 10.6% | 88 / 75 / 47% | 100 / 99.8 / 100% | 0.0 / 0.3 / 0.0% |
| Low resolution | 87.2 / 71.2 / 55.2% | 0.8 / 25.1 / 81.7% | 46 / 1.3 / 0.3% | 99.1 / 100 / 100% | 0.0 / 0.0 / 0.0% |
| Low contrast | 98.9 / 97.9 / 95.7% | 1.9 / 4.4 / 8.7% | 89 / 79 / 65% | 100 / 100 / 100% | 0.0 / 0.0 / 0.0% |
| Occlusion | 99.3 / 98.3 / 93.1% | 0.8 / 3.0 / 14.2% | 91 / 86 / 72% | 99.4% at severity 3 | 0.8% at severity 3 |

**Findings.**

1. **Clean accuracy says little about the field.** The classifier is near perfect on clean images (99.7%), but at
   12-pixel resolution it calls 82% of drones birds, and under strong blur 49%. Low resolution, the normal case for a
   small object far away, is by far the most damaging corruption; contrast and occlusion matter least.
2. **The costly error grows faster than the overall error.** Under severe blur accuracy falls 25 points, but the share
   of drones called birds rises from 0.3% to 49%: as images degrade, the model drifts towards "bird", so misses of
   drones dominate the errors.
3. **Abstaining keeps the answers it does give reliable.** With a threshold set once on clean images, the accuracy of
   the answers it still gives stays at 99-100% in 14 of 15 conditions (94.6% under severe blur), and drones called
   birds among those answers stays at or below 0.8%, except for 4.4% under severe blur.
4. **The price is silence, and it is the right silence.** Under low resolution the system answers 46%, then 1.3%, then
   0.3% of images: it declines almost everything it would have got wrong. An operator learns that the camera cannot
   decide, rather than being told "bird".

**Limits.** One image source: the Pexels photographs are clean, well framed and often close-up, which explains the
near-perfect clean accuracy, and near-duplicate images across the split are possible, so the clean figure is an upper
bound. Corruptions are synthetic stand-ins for real optics and weather, applied to the whole frame. One frozen
backbone and one random split, without confidence intervals (with 367 test drones, 1 drone is 0.27 points). The
threshold is a single global one; an operational system would also need tests on real long-range footage and on other
object classes (aircraft, kites, balloons).

## Run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m airfusion.generate_demo   # writes data/synthetic_sensor_data.csv
python -m airfusion.train           # trains the baseline
python -m airfusion.evaluate        # macro-F1, balanced accuracy, per-class report
python -m pytest -q
```

On the synthetic data the baseline reaches macro-F1 0.93 on 240 test rows; this only shows that the pipeline runs.

## Code

| Module | Role |
|---|---|
| `airfusion/data.py` | Feature definitions and synthetic data generator |
| `airfusion/fusion.py` | One model per sensor, and late fusion that averages the probabilities of the sensors that are available |
| `airfusion/model.py`, `train.py`, `evaluate.py` | Baseline model, training, evaluation |
| `airfusion/robustness.py` | Noise and missing-modality stress tests |

Planned evaluation (see `research/PAPER_OUTLINE.md`): early vs late vs reliability-aware fusion, macro-F1, balanced
accuracy, Brier score and calibration error under modality dropout, with confidence intervals.

## How to cite

```bibtex
@software{hussain2026airfusion,
  author = {Hussain, Muzammal},
  title  = {{AirFusion: bird or drone under camera degradation, robustness and abstention of an image classifier}},
  year   = {2026},
  url    = {https://github.com/MHKhan50/airspace-sensor-fusion-robustness}
}
```

## Author

Muzammal Hussain, independent researcher, Glasgow, United Kingdom.
ORCID: [0009-0001-2570-5686](https://orcid.org/0009-0001-2570-5686)

## Licence

MIT. See `LICENSE`.

