# Trigger-Ready Anomaly Detector — Stage 1

## Project goal

This project builds a small calibrated anomaly detector for LHC jets. The long-term
goal is a trigger-ready model that can run on an FPGA in Stage 3.

This repository currently does **Stage 1 only**: a compressed dense autoencoder
(`48-32-16-8-16-32-48`) with ReLU hidden layers, MSE loss, and a per-jet anomaly
score equal to the reconstruction MSE. Top jets are used only for evaluation as
an anomaly proxy. Stage 2 has not started.

## Data and features

The data is the Top Quark Tagging Reference Dataset. Each jet has up to 200
constituent four-momenta. The loader reads the HDF5 table directly with PyTables.

Feature extraction keeps the 16 highest-pT constituents. For each constituent it
builds three features:

- relative pT: constituent pT divided by jet pT;
- delta-eta: constituent eta minus jet eta;
- delta-phi: constituent phi minus jet phi, wrapped to `[-pi, pi)`.

The jet four-vector is the sum of all 200 constituents. Particle eta uses
`arcsinh(pz / pT)` and phi uses `atan2(py, px)`. The jet axis comes from the summed
four-vector. Slots with no constituent become three zeros. This gives 48 features
per jet.

Only QCD jets (`is_signal_new == 0`) are used to train the model and to fit the
scaler. Top jets (`is_signal_new == 1`) are used only for evaluation. `data/test.h5`
is kept untouched for final evaluation.

## Repository layout

- `configs/stage1.yaml` — Stage 1 settings (seed, split, model, training, evaluation).
- `src/data.py` — raw HDF5 loader and deterministic QCD split.
- `src/features.py` — 48-feature builder and QCD-only scaler.
- `src/model.py` — dense autoencoder builder.
- `src/train.py` — training and artifact saving.
- `src/evaluate.py` — anomaly scores, ROC AUC, TPR at 1% FPR, and CPU timing.
- `tests/` — feature, data, model, and metric tests.
- `scripts/smoke_test_hls4ml.py` — Stage 3 environment smoke test only.
- `results/` — computed Stage 1 metrics and training summary.
- `docs/learning-log.md` — your own notes after each step.

## How to run

Use the Stage 1 virtual environment. Install the pinned Stage 1 packages:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

Put the data files in `data/`. The development run uses `data/val.h5`. Do not use
`data/test.h5` until final evaluation.

Run the tests:

```bash
.venv/bin/python -m pytest -q
```

Train on QCD jets from `data/val.h5`:

```bash
.venv/bin/python -m src.train --config configs/stage1.yaml
```

Evaluate the saved model and write `results/stage1_metrics.json`:

```bash
.venv/bin/python -m src.evaluate --config configs/stage1.yaml
```

The training script writes the model and scaler to `models/`, which is ignored by
git. The Stage 3 environment `.venv-stage3` is separate and is not needed for
Stage 1.

## Results

These are the computed Stage 1 development results from `data/val.h5`. They come
from `results/stage1_training.json` and `results/stage1_metrics.json`. This is not
a final test result, because `data/test.h5` was not used.

| Item | Measured value |
| --- | --- |
| QCD training jets | 145,082 |
| QCD validation jets | 16,120 |
| Held-out QCD evaluation jets | 40,301 |
| Top evaluation jets | 201,497 |
| Seed | 42 |
| Epochs run | 200 (configured 200) |
| Best epoch | 199 |
| Best training MSE | 0.458971 |
| Best validation MSE | 0.466646 |
| ROC AUC | 0.855039 |
| TPR at 1% FPR | 0.035018 (3.5018% of top jets) |
| Model parameters | 4,504 |
| Saved model file size | 94,801 bytes |
| CPU inference, batch size 1024 | 4.238 ms per batch (mean) |
| CPU inference, batch size 1024 | 4.120 ms per batch (median) |

The trivial baseline uses the number of non-zero constituent slots as its score.
A higher count means a more anomalous jet.

| Baseline item | Measured value |
| --- | --- |
| Constituent-count ROC AUC | 0.703492 |
| Constituent-count TPR at 1% FPR | 0.009648 (0.9648% of top jets) |

Timing used 20 batches repeated 5 times after warm-up, on an Intel Core
i7-8850H CPU at 2.60 GHz, 12 logical CPUs, CPU only. TPR at 1% FPR is the
highest true positive rate whose false positive rate is at most 1% on the ROC
curve. No Stage 3 synthesis, resource, timing, or power results are reported.

## AI assistance and human review

AI coding assistance (Freebuff / Buffy) helped draft the code, tests, config, and
documentation. The human owner reviews the changes and explanations, and is
responsible for understanding and approving the code before merge.

## Dataset credit

Top Quark Tagging Reference Dataset:

- Kasieczka, G., Plehn, T., Thompson, J., and Russel, M. (2019). *Top Quark
  Tagging Reference Dataset* (Version v0). Zenodo.
  https://doi.org/10.5281/zenodo.2603256
- Reference paper: Butter et al., *The Machine Learning Landscape of Top
  Taggers*, SciPost Phys. 7, 014 (2019).
  https://doi.org/10.21468/SciPostPhys.7.1.014

Reference tutorials and documentation:

- hls4ml documentation and tutorials: https://fastmachinelearning.org/hls4ml/
- Lewis Tunstall, *Deep Learning for Particle Physicists*:
  https://lewtun.github.io/dl4phys/

## Scope and limitations

- The dataset is **simulated Monte Carlo data**, not real detector data. It does
  not include pile-up or multiple interactions.
- Top jets are an **anomaly proxy**, not a true new-physics anomaly.
- This project is **not affiliated with CERN**.
- Stage 1 is not quantized and is not an FPGA implementation. Stage 3 work comes
  later.
