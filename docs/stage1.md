# Stage 1 — QCD Autoencoder Baseline

## Scope
Stage 1 delivers a QCD-trained dense autoencoder anomaly detector on 48
constituent features, plus PCA and constituent-count baselines, a 3-seed
training loop, ROC/TPR metrics, CPU timing, and a bottleneck sweep. It does
not include quantization, hls4ml synthesis or hardware numbers, trigger
deployment, or final evaluation on `data/test.h5`. `scripts/smoke_test_hls4ml.py`
is a Stage 3 environment check only.

## Dataset and features
- Source: Top Quark Tagging Reference Dataset (Kasieczka et al. 2019); loader
  `src/data.py` uses PyTables.
- `data/train.h5`: 1,211,000 rows; `data/val.h5`: 403,000 rows. `data/test.h5`
  is not used.
- QCD split, seed 42, validation fraction 0.1: 544,971 train jets, 60,552
  held-out validation jets.
- Evaluation set: 201,503 QCD + 201,497 top = 403,000 jets.
- Features: 200 constituents -> 16 highest-pT; 3 features each (relative pT,
  delta-eta, delta-phi) = 48. Missing slots are zero. Jet four-vector sums
  all 200 constituents; particle eta uses `arcsinh(pz / pT)`, phi uses
  `atan2(py, px)`. See `src/features.py`.
- Scaler: QCD-only mean/std (`fit_scaler`), float32 output; constant features
  get std 1.0.
- Excluded from training: top jets, truth columns beyond `is_signal_new`,
  `data/test.h5`, and slots 17-200 as individual features (they still feed
  the jet axis).

## Model
- Dense autoencoder, symmetric: `48-32-16-8-16-32-48`. ReLU hidden layers,
  linear output. 4,504 parameters. Config: `configs/stage1.yaml`
  (`model.layer_sizes`). Builder: `src/model.py`.
- Sweep variants use `48-32-16-<bottleneck>-16-32-48` for bottlenecks 4, 8, 16.

## Training protocol
- Input/target: standardised QCD train features (autoencoder reconstruction).
- Optimizer: Adam, learning rate 0.001. Loss: MSE. Batch size: 256. Epochs:
  200. EarlyStopping: monitor `val_loss`, patience 10, restore best weights,
  shuffle True.
- Split seed: 42. Model seeds: 0, 1, 2. Same data, architecture, and settings;
  seed sets weight init and shuffle order.
- Artifacts: `models/stage1_autoencoder_seed{seed}.keras`,
  `models/stage1_scaler.npz`, `results/stage1_training.json`. `models/` is
  gitignored.
- Best runs: seed 0: 124 epochs, best epoch 114, train MSE 0.448191, val MSE
  0.450073; seed 1: 119 epochs, best epoch 109, 0.447513 / 0.448701; seed
  2: 123 epochs, best epoch 113, 0.441611 / 0.442907.
- Reproduce:

```bash
.venv/bin/python -m src.train --config configs/stage1.yaml
.venv/bin/python -m src.evaluate --config configs/stage1.yaml
.venv/bin/python -m src.sweep --config configs/stage1.yaml
```