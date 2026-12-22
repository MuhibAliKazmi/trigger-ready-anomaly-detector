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
## Evaluation metrics
- Anomaly score: per-jet mean squared reconstruction error over the 48
  standardised features.
- Metrics: ROC AUC and TPR at 1% FPR (highest TPR with FPR at most 1%).
- Baselines:
  - Constituent count: number of non-zero constituent slots; a higher count
    means a more anomalous jet.
  - PCA: 8 components fitted once on the standardised QCD training features;
    score is the per-jet reconstruction MSE.
- CPU timing: seed 0 model, batch size 1024, 20 batches repeated 5 times
  after warm-up, CPU only.

## Results
Trained on `data/train.h5`, evaluated on `data/val.h5`. The QCD validation
slice is held out from `train.h5`. These are development results, not final
test results, because `data/test.h5` was not used.

Exact setup: split seed 42 makes the QCD train/validation split, fits the
scaler, and fits the PCA baseline once. The autoencoder trains with model
seeds 0, 1, and 2. Each seed uses the same data, architecture, and settings;
the seed sets weight initialisation and shuffle order. Early stopping
restores the best validation weights. Mean and standard deviation are over
the 3 model seeds (population, ddof=0). The ROC curve, score histogram, and
CPU timing use the seed 0 model.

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

Baselines:

| Baseline item | Measured value |
| --- | --- |
| Constituent-count ROC AUC | 0.703783 |
| Constituent-count TPR at 1% FPR | 0.008452 (0.8452% of top jets) |
| PCA (8 components, fitted once) ROC AUC | 0.858519 |
| PCA (8 components, fitted once) TPR at 1% FPR | 0.022105 (2.2105% of top jets) |

Plain findings:
- A simple linear PCA baseline matches the autoencoder. PCA ROC AUC is
  0.858519; the autoencoder mean is 0.851901 ± 0.003134 over 3 seeds. The
  PCA ROC AUC is slightly higher than the autoencoder mean, and the gap is
  small.
- Both methods are modest at 1% FPR. At 1% FPR, the autoencoder flags
  3.15% ± 0.27% of top jets, and PCA flags 2.21% of top jets. Most top jets
  are missed at this false-positive rate.
- An earlier result (ROC AUC 0.855039, TPR at 1% FPR 0.035018) used a
  smaller held-out evaluation set. That run trained on a QCD subset of
  `val.h5` and evaluated on a held-out slice of the same file. It is not
  directly comparable to the results above.

PCA note: PCA is deterministic, so it has no seed loop. It is fitted once on
the standardised QCD training features only (split seed 42, 8 components),
then scores each jet by its reconstruction MSE. A higher MSE means a more
anomalous jet.

## Bottleneck sweep
Exact setup: bottleneck sizes 4, 8, and 16. For each size, the autoencoder
has layer sizes `48-32-16-<bottleneck>-16-32-48`. It trains with model seed 0
and split seed 42. The PCA baseline fits once per size on the same QCD
training features. Both are evaluated on `val.h5`. The table comes from
`results/bottleneck_sweep.json` and the plot is
`results/bottleneck_sweep.png`.

| Bottleneck | AE layer sizes | AE parameters | AE epochs run | AE best epoch | AE ROC AUC | AE TPR at 1% FPR | PCA ROC AUC | PCA TPR at 1% FPR |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 4 | 48-32-16-4-16-32-48 | 4,372 | 163 | 153 | 0.870026 | 0.053862 | 0.872608 | 0.019832 |
| 8 | 48-32-16-8-16-32-48 | 4,504 | 124 | 114 | 0.848399 | 0.029018 | 0.858519 | 0.022105 |
| 16 | 48-32-16-16-16-32-48 | 4,768 | 60 | 50 | 0.825454 | 0.027023 | 0.772543 | 0.014988 |

Bottleneck 4 note: the smallest bottleneck (4) gives the best ROC AUC for
both the autoencoder and PCA, but it trains longest (163 epochs) and has the
highest reconstruction loss. A smaller bottleneck compresses more and can
improve anomaly separation, at the cost of harder training.

Plot/CPU note: timing used 20 batches repeated 5 times after warm-up, on an
Intel Core i7-8850H CPU at 2.60 GHz, 12 logical CPUs, CPU only. TPR at 1%
FPR is the highest true positive rate whose false positive rate is at most 1%
on the ROC curve. No Stage 3 synthesis, resource, timing, or power results
are reported. The sweep plot is `results/bottleneck_sweep.png`.

Takeaway: a simple PCA baseline matches the autoencoder, and a 4-unit
bottleneck gives the best AUC in the sweep; most top jets are still missed at
1% FPR, so Stage 1 is a modest baseline rather than a final detector.

## Tests
- `tests/test_data.py`
- `tests/test_features.py`
- `tests/test_model.py`
- `tests/test_evaluate.py`
- `tests/test_sweep.py`
- Run: `.venv/bin/python -m pytest -q` → 41 passed.

## Limitations
- The dataset is simulated Monte Carlo data, not real detector data. It does
  not include pile-up or multiple interactions.
- Top jets are an anomaly proxy, not a true new-physics anomaly.
- The dataset has a 50/50 class balance between QCD and top jets. Real LHC
  collisions have far fewer top jets than QCD jets, so these results do not
  predict real trigger rates.
- Results are trained on `train.h5` and evaluated on `val.h5`. No results use
  `test.h5` yet, so these are development results, not final test results.
- This project is not affiliated with CERN.
- Stage 1 is not quantized and is not an FPGA implementation. Stage 3 work
  comes later.

## Files
- `configs/stage1.yaml` — Stage 1 settings (seed, split, model, training,
  evaluation).
- `src/data.py` — raw HDF5 loader and deterministic QCD train/validation
  split.
- `src/features.py` — 48-feature builder and QCD-only scaler.
- `src/model.py` — dense autoencoder builder.
- `src/train.py` — seed-loop training and artifact saving.
- `src/evaluate.py` — seed-loop anomaly scores, PCA baseline, ROC AUC, TPR
  at 1% FPR, and CPU timing.
- `src/sweep.py` — bottleneck sweep (4, 8, 16) for the autoencoder and PCA,
  with an AUC plot.
- `tests/` — feature, data, model, metric, and sweep tests.
- `scripts/smoke_test_hls4ml.py` — Stage 3 environment smoke test only.
- `results/` — computed metrics, training summary, ROC curve, and score
  histogram.
- `docs/learning-log.md` — notes after each step.
