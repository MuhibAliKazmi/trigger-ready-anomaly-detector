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
- `src/data.py` — raw HDF5 loader and deterministic QCD train/validation split.
- `src/features.py` — 48-feature builder and QCD-only scaler.
- `src/model.py` — dense autoencoder builder.
- `src/train.py` — seed-loop training and artifact saving.
- `src/evaluate.py` — seed-loop anomaly scores, PCA baseline, ROC AUC, TPR at 1% FPR, and CPU timing.
- `src/sweep.py` — bottleneck sweep (4, 8, 16) for the autoencoder and PCA, with an AUC plot.
- `tests/` — feature, data, model, metric, and sweep tests.
- `scripts/smoke_test_hls4ml.py` — Stage 3 environment smoke test only.
- `results/` — computed metrics, training summary, ROC curve, and score histogram.
- `docs/learning-log.md` — your own notes after each step.

## How to run

Use the Stage 1 virtual environment. Install the pinned Stage 1 packages:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

Put the data files in `data/`. Training reads `data/train.h5` and evaluation
reads `data/val.h5`. Do not use `data/test.h5` until final evaluation.

### Download and verify `train.h5`

Download only `train.h5` from Zenodo and check its MD5 checksum:

```bash
curl -L --fail -o data/train.h5 \
  "https://zenodo.org/api/records/2603256/files/train.h5/content"
printf '%s  %s\n' 45663819f47c13724f67eb0fd80bfa5c data/train.h5 | md5sum -c -
```

The expected output is `data/train.h5: OK`. The official size is 1,038,496,555
bytes. The official checksum and size come from the Zenodo record metadata.

Memory note (ESTIMATE): `data/val.h5` (403,000 rows) peaked at 1.29 GiB (1.38 GB)
with `load_raw_jets`. `train.h5` has 1,211,000 rows, so the same loader should
peak at about 3.6 GiB (3.9 GB). `extract_features` processes rows in 100,000-row
chunks, so feature extraction on `train.h5` should peak at about 4.2 GiB (4.5 GB).
Training after that should peak at about 1–1.5 GiB. The overall pipeline peak is
estimated at about 4.5–5 GB.

Run the tests:

```bash
.venv/bin/python -m pytest -q
```

Train on QCD jets from `data/train.h5`, with a held-out QCD slice for early
stopping. The config trains one autoencoder per seed in `training.seeds`:

```bash
.venv/bin/python -m src.train --config configs/stage1.yaml
```

Evaluate the saved models and write `results/stage1_metrics.json`:

```bash
.venv/bin/python -m src.evaluate --config configs/stage1.yaml
```

Run the bottleneck sweep and write `results/bottleneck_sweep.json` and
`results/bottleneck_sweep.png`:

```bash
.venv/bin/python -m src.sweep --config configs/stage1.yaml
```

The training script writes the model and scaler to `models/`, which is ignored by
git. The Stage 3 environment `.venv-stage3` is separate and is not needed for
Stage 1.

Note: the pinned `qkeras-v3` package reports version 1.3.2 in pip metadata,
but `qkeras.__version__` reports 1.2.1 at runtime. This mismatch is expected
and harmless; it is recorded here so the quantization tests run in the same
environment as Stage 1.

## Results

These are the computed Stage 1 results: trained on `train.h5`, evaluated on
`val.h5`. They come from `results/stage1_training.json` and
`results/stage1_metrics.json`. The QCD validation slice for early stopping is
held out from `train.h5`. This is not a final test result, because
`data/test.h5` was not used.

Exact setup for the seed loop: the split seed is 42. It makes the QCD
train/validation split, fits the scaler, and fits the PCA baseline once. The
autoencoder trains with model seeds 0, 1, and 2. Each seed uses the same data,
architecture, and training settings. The seed sets the weight initialisation and
the shuffle order. Early stopping restores the best validation weights. Mean and
standard deviation are over the 3 model seeds. The standard deviation is the
population value (`ddof=0`). The ROC curve, score histogram, and CPU timing use
the seed 0 model.

| Item | Measured value |
| --- | --- |
| Training data | `train.h5` QCD jets |
| Evaluation data | `val.h5` QCD and top jets |
| QCD training jets | 544,971 |
| Held-out QCD validation jets | 60,552 |
| Evaluation QCD jets | 201,503 |
| Evaluation top jets | 201,497 |
| Split seed | 42 |
| Autoencoder model seeds | 0, 1, 2 |
| Epochs configured | 200 |
| Model parameters | 4,504 |
| Saved model file size | 94,801 bytes |
| CPU inference (seed 0), batch size 1024 | 5.807 ms per batch (mean) |
| CPU inference (seed 0), batch size 1024 | 5.605 ms per batch (median) |

Training results per model seed:

| Seed | Epochs run | Best epoch | Best training MSE | Best validation MSE |
| --- | --- | --- | --- | --- |
| 0 | 124 | 114 | 0.448191 | 0.450073 |
| 1 | 119 | 109 | 0.447513 | 0.448701 |
| 2 | 123 | 113 | 0.441611 | 0.442907 |

Autoencoder anomaly-detection results per model seed:

| Seed | ROC AUC | TPR at 1% FPR |
| --- | --- | --- |
| 0 | 0.848399 | 0.029018 (2.9018% of top jets) |
| 1 | 0.851301 | 0.030244 (3.0244% of top jets) |
| 2 | 0.856004 | 0.035167 (3.5167% of top jets) |
| Mean ± std (ddof=0) | 0.851901 ± 0.003134 | 0.031476 ± 0.002657 |

The trivial baseline uses the number of non-zero constituent slots as its score.
A higher count means a more anomalous jet. The PCA baseline is fitted once on
the standardised QCD training features only (split seed 42, 8 components), then
scores each jet by its reconstruction MSE. A higher MSE means a more anomalous
jet. PCA is deterministic, so it has no seed loop.

| Baseline item | Measured value |
| --- | --- |
| Constituent-count ROC AUC | 0.703783 |
| Constituent-count TPR at 1% FPR | 0.008452 (0.8452% of top jets) |
| PCA (8 components, fitted once) ROC AUC | 0.858519 |
| PCA (8 components, fitted once) TPR at 1% FPR | 0.022105 (2.2105% of top jets) |

Plain findings:

- A simple linear PCA baseline matches the autoencoder. The PCA ROC AUC is
  0.858519. The autoencoder mean is 0.851901 ± 0.003134 over 3 seeds. The PCA
  ROC AUC is slightly higher than the autoencoder mean, and the gap is small.
- Both methods are modest at 1% FPR. At 1% FPR, the autoencoder flags
  3.15% ± 0.27% of top jets, and PCA flags 2.21% of top jets. Most top jets are
  missed at this false-positive rate.
- An earlier result (ROC AUC 0.855039, TPR at 1% FPR 0.035018) used a smaller
  held-out evaluation set. That run trained on a QCD subset of `val.h5` and
  evaluated on a held-out slice of the same file. It is not directly comparable
  to the results above.

### Bottleneck sweep

Exact setup: bottleneck sizes 4, 8, and 16. For each size, the autoencoder has
layer sizes `48-32-16-<bottleneck>-16-32-48`. It trains with model seed 0 and
the split seed 42. The PCA baseline fits once per size on the same QCD training
features. Both are evaluated on `val.h5`. The table comes from
`results/bottleneck_sweep.json` and the plot is `results/bottleneck_sweep.png`.

| Bottleneck | AE layer sizes | AE parameters | AE epochs run | AE best epoch | AE ROC AUC | AE TPR at 1% FPR | PCA ROC AUC | PCA TPR at 1% FPR |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 4 | 48-32-16-4-16-32-48 | 4,372 | 163 | 153 | 0.870026 | 0.053862 | 0.872608 | 0.019832 |
| 8 | 48-32-16-8-16-32-48 | 4,504 | 124 | 114 | 0.848399 | 0.029018 | 0.858519 | 0.022105 |
| 16 | 48-32-16-16-16-32-48 | 4,768 | 60 | 50 | 0.825454 | 0.027023 | 0.772543 | 0.014988 |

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

## Limitations

- The dataset is **simulated Monte Carlo data**, not real detector data. It does
  not include pile-up or multiple interactions.
- Top jets are an **anomaly proxy**, not a true new-physics anomaly.
- The dataset has a **50/50 class balance** between QCD and top jets. Real LHC
  collisions have far fewer top jets than QCD jets, so these results do not
  predict real trigger rates.
- Results are **trained on `train.h5` and evaluated on `val.h5`**. No results
  use `test.h5` yet, so these are development results, not final test results.
- This project is **not affiliated with CERN**.
- Stage 1 is not quantized and is not an FPGA implementation. Stage 3 work comes
  later.
