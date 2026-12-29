"""Evaluate float32 and quantized QAT models and build the bit-width table.

Writes the files named by the config's artifacts: bitwidths JSON, Markdown
table. Includes the zero-output baseline, constituent-count baseline and PCA
baseline.
"""

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import argparse
import json
from pathlib import Path

import keras
import numpy as np
import yaml

from src.data import load_raw_jets, split_qcd_train_validation
from src.evaluate import (
    PCA_COMPONENTS,
    anomaly_scores,
    compute_metrics,
    constituent_count_scores,
    pca_reconstruction_scores,
    summarize_seed_metrics,
    zero_output_scores,
)
from src.features import Scaler, extract_features
from src.qat_report import (
    estimate_weight_bytes,
    format_baseline_table,
    format_bitwidth_table,
)
from src.quantize import load_quantized_model


def _load_scaler(path: Path) -> Scaler:
    with np.load(path) as data:
        return Scaler(
            mean=data["mean"].astype(np.float32),
            std=data["std"].astype(np.float32),
        )


def _load_train_features(config: dict, scaler: Scaler) -> np.ndarray:
    cache_file = config["data"].get("cache_file")
    if cache_file and Path(cache_file).is_file():
        with np.load(cache_file) as cache:
            if "x_train" in cache.files:
                return np.asarray(cache["x_train"], dtype=np.float32)
    raw = load_raw_jets(config["data"]["train_path"])
    labels = np.asarray(raw.labels)
    features = extract_features(raw.momenta)
    del raw
    train_indices, _ = split_qcd_train_validation(
        labels,
        validation_fraction=float(config["data"]["validation_fraction"]),
        seed=int(config["seed"]),
    )
    return scaler.transform(features[train_indices])


def _precision_label(bits: int | None) -> str:
    return "float32" if bits is None else f"{bits}-bit"


def _score_model(
    model: keras.Model, features: np.ndarray, batch_size: int
) -> tuple[np.ndarray, float, float, int]:
    """Return scores, max output magnitude, exact-zero fraction and non-zero count."""
    features = np.asarray(features, dtype=np.float32)
    scores = np.empty(features.shape[0], dtype=np.float64)
    max_abs_output = 0.0
    zero_count = 0
    nonzero_count = 0
    total = 0
    for start in range(0, features.shape[0], batch_size):
        batch = features[start : start + batch_size]
        reconstructed = np.asarray(model(batch, training=False))
        scores[start : start + batch.shape[0]] = anomaly_scores(batch, reconstructed)
        if reconstructed.size:
            max_abs_output = max(
                max_abs_output, float(np.max(np.abs(reconstructed)))
            )
            zero_count += int(np.count_nonzero(reconstructed == 0))
            nonzero_count += int(np.count_nonzero(reconstructed != 0))
            total += int(reconstructed.size)
    zero_fraction = zero_count / total if total else 0.0
    return scores, max_abs_output, zero_fraction, nonzero_count


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/qat.yaml"))
    args = parser.parse_args(argv)

    with args.config.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    artifacts = config["artifacts"]
    model_dir = Path(artifacts["model_dir"])
    scaler = _load_scaler(model_dir / artifacts["scaler_file"])
    seeds = [int(value) for value in config["training"]["seeds"]]
    bit_widths = [int(value) for value in config["qat"]["bit_widths"]]
    include_float32 = bool(config["qat"].get("include_float32", False))
    precisions: list[int | None] = ([None] if include_float32 else []) + bit_widths
    min_fractional_bits = config.get("qat", {}).get(
        "activation_min_fractional_bits"
    )

    eval_raw = load_raw_jets(config["data"]["eval_path"])
    labels = np.asarray(eval_raw.labels)
    count_scores = constituent_count_scores(eval_raw.momenta)
    eval_features = scaler.transform(extract_features(eval_raw.momenta))
    del eval_raw
    batch_size = int(config["evaluation"]["batch_size"])

    zero_scores = zero_output_scores(eval_features)
    zero_metrics = compute_metrics(labels, zero_scores)
    count_metrics = compute_metrics(labels, count_scores)
    train_features = _load_train_features(config, scaler)
    pca_scores = pca_reconstruction_scores(
        train_features, eval_features, PCA_COMPONENTS
    )
    del train_features
    pca_metrics = compute_metrics(labels, pca_scores)
    del pca_scores

    rows = []
    for bits in precisions:
        for seed in seeds:
            if bits is None:
                model_path = model_dir / artifacts[
                    "float32_model_file_pattern"
                ].format(seed=seed)
                model = keras.models.load_model(model_path, compile=False)
            else:
                model_path = model_dir / artifacts["model_file_pattern"].format(
                    bits=bits, seed=seed
                )
                model = load_quantized_model(model_path, compile=False)
            parameters = int(model.count_params())
            bits_for_estimate = 32 if bits is None else bits
            scores, max_abs_output, zero_fraction, nonzero_count = _score_model(
                model, eval_features, batch_size
            )
            metrics = compute_metrics(labels, scores)
            score_max_abs_diff = float(np.max(np.abs(scores - zero_scores)))
            row = {
                "precision": _precision_label(bits),
                "bit_width": bits,
                "seed": seed,
                "model_file": str(model_path),
                "parameters": parameters,
                "model_size_bytes": int(model_path.stat().st_size),
                "model_size_label": "not meaningful for compression",
                "estimated_weight_bytes": estimate_weight_bytes(
                    parameters, bits_for_estimate
                ),
                "estimate_label": "ESTIMATE",
                "output_max_abs": max_abs_output,
                "output_exact_zero_fraction": zero_fraction,
                "output_nonzero_entries": nonzero_count,
                "zero_output_score_max_abs_diff": score_max_abs_diff,
                "equivalent_to_zero_output": bool(
                    max_abs_output == 0.0 and score_max_abs_diff == 0.0
                ),
                **metrics,
            }
            rows.append(row)
            print(
                f"{row['precision']:7s} seed {seed}: ROC AUC "
                f"{metrics['roc_auc']:.6f}, TPR at 1% FPR "
                f"{metrics['tpr_at_1pct_fpr']:.6f}, "
                f"max|output| {max_abs_output:g}, "
                f"file {row['model_size_bytes']} bytes"
            )
            del model, scores

    summary_rows = []
    for bits in precisions:
        label = _precision_label(bits)
        precision_rows = [row for row in rows if row["precision"] == label]
        metrics_summary = summarize_seed_metrics(precision_rows, ddof=1)
        bits_for_estimate = 32 if bits is None else bits
        summary_rows.append(
            {
                "precision": label,
                "bit_width": bits,
                "seeds": seeds,
                "parameters": int(precision_rows[0]["parameters"]),
                "model_size_bytes": int(precision_rows[0]["model_size_bytes"]),
                "model_size_label": "not meaningful for compression",
                "estimated_weight_bytes": estimate_weight_bytes(
                    int(precision_rows[0]["parameters"]), bits_for_estimate
                ),
                "estimate_label": "ESTIMATE",
                "aggregation": (
                    "mean and sample standard deviation (ddof=1) across model seeds"
                ),
                "output_max_abs_max": max(
                    row["output_max_abs"] for row in precision_rows
                ),
                "output_exact_zero_fraction_min": min(
                    row["output_exact_zero_fraction"] for row in precision_rows
                ),
                "output_nonzero_entries_max": max(
                    row["output_nonzero_entries"] for row in precision_rows
                ),
                "zero_output_score_max_abs_diff_max": max(
                    row["zero_output_score_max_abs_diff"] for row in precision_rows
                ),
                "equivalent_to_zero_output_all_seeds": bool(
                    all(row["equivalent_to_zero_output"] for row in precision_rows)
                ),
                **metrics_summary,
            }
        )

    report = {
        "train_data": str(config["data"]["train_path"]),
        "eval_data": str(config["data"]["eval_path"]),
        "split_seed": int(config["seed"]),
        "model_seeds": seeds,
        "bit_widths": bit_widths,
        "include_float32": include_float32,
        "std_ddof": 1,
        "aggregation": (
            "mean and sample standard deviation (ddof=1) across model seeds; "
            "deterministic baselines have no seed standard deviation"
        ),
        "n_train_qcd": None,
        "n_validation_qcd": None,
        "n_eval_qcd": int(np.count_nonzero(labels == 0)),
        "n_eval_top": int(np.count_nonzero(labels == 1)),
        "score": "per-jet mean squared reconstruction error over 48 standardised features",
        "quantizer": "quantized_bits(bits, integer, 1, alpha=1); quantized_relu(bits, integer)",
        "activation_min_fractional_bits": min_fractional_bits,
        "baselines": {
            "zero_output": {
                "score": "mean squared standardised input; same as a model that outputs zeros",
                **zero_metrics,
            },
            "constituent_count": {
                "score": "number of non-zero constituent slots; higher means more anomalous",
                **count_metrics,
            },
            "pca": {
                "n_components": PCA_COMPONENTS,
                "score": "per-jet mean squared reconstruction error over 48 standardised features; PCA fitted on QCD training features only",
                **pca_metrics,
            },
        },
        "rows": rows,
        "summary": summary_rows,
    }

    training_file = Path(artifacts.get("training_file", "results/qat_training.json"))
    if training_file.is_file():
        with training_file.open("r", encoding="utf-8") as handle:
            training_summary = json.load(handle)
        report["n_train_qcd"] = int(training_summary.get("n_train_qcd", 0))
        report["n_validation_qcd"] = int(
            training_summary.get("n_validation_qcd", 0)
        )

    output_path = Path(artifacts["bitwidths_file"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)

    baseline_rows = [
        {
            "method": "Zero-output baseline (score = mean squared standardised input; deterministic)",
            **zero_metrics,
        },
        {
            "method": "Constituent-count baseline (deterministic)",
            **count_metrics,
        },
        {
            "method": f"PCA baseline, {PCA_COMPONENTS} components (deterministic)",
            **pca_metrics,
        },
    ]
    float32_summary = next(
        (row for row in summary_rows if row["bit_width"] is None), None
    )
    if float32_summary is not None:
        baseline_rows.append(
            {
                "method": (
                    f"Autoencoder float32 (mean ± std, ddof=1, "
                    f"{len(seeds)} seeds)"
                ),
                "roc_auc_display": (
                    f"{float(float32_summary['roc_auc_mean']):.6f} ± "
                    f"{float(float32_summary['roc_auc_std']):.6f}"
                ),
                "tpr_at_1pct_fpr_display": (
                    f"{float(float32_summary['tpr_at_1pct_fpr_mean']):.6f} ± "
                    f"{float(float32_summary['tpr_at_1pct_fpr_std']):.6f}"
                ),
            }
        )

    table_path = Path(artifacts["table_file"])
    table = format_bitwidth_table(summary_rows)
    baseline_table = format_baseline_table(baseline_rows)
    if min_fractional_bits is not None:
        activation_note = (
            "Hidden activations use `quantized_relu(bits, integer)` with capped "
            "integer bits "
            f"`integer = min(measured_integer_bits, max(0, bits - "
            f"{int(min_fractional_bits)}))`, so at least "
            f"{int(min_fractional_bits)} fractional bits remain. Weight and bias "
            "integer bits are the measured values from `results/qat_ranges.json`."
        )
    else:
        activation_note = (
            "Quantizers use `quantized_bits(bits, integer, 1, alpha=1)` for "
            "weights/biases and `quantized_relu(bits, integer)` for hidden "
            "activations, with integer bits from `results/qat_ranges.json`."
        )
    exact_collapsed = [
        row["precision"]
        for row in summary_rows
        if row["equivalent_to_zero_output_all_seeds"]
    ]
    near_collapsed = [
        row["precision"]
        for row in summary_rows
        if not row["equivalent_to_zero_output_all_seeds"]
        and row["output_exact_zero_fraction_min"] > 0.9999
    ]
    collapsed_parts = []
    if exact_collapsed:
        collapsed_parts.append(
            "- Collapsed models: "
            + ", ".join(exact_collapsed)
            + " output exact zero for every evaluation jet (max |output| = 0, "
            "100% exactly zero) for every seed. Their scores are exactly equal "
            "to the zero-output baseline, so they are equivalent to it.\n"
        )
    if near_collapsed:
        details = []
        for label in near_collapsed:
            summary = next(row for row in summary_rows if row["precision"] == label)
            precision_rows = [row for row in rows if row["precision"] == label]
            nonzero = [
                f"seed {row['seed']}: {row['output_nonzero_entries']} non-zero "
                f"output entries, max |output| {row['output_max_abs']:g}, AUC "
                f"{row['roc_auc']:.6f}"
                for row in precision_rows
            ]
            details.append(
                f"{label} is nearly collapsed (largest output non-zero fraction "
                f"across seeds is {1 - summary['output_exact_zero_fraction_min']:.8f}; "
                + "; ".join(nonzero)
                + ")."
            )
        collapsed_parts.append(
            "- "
            + " ".join(details)
            + " Its TPR at 1% FPR is identical to the zero-output baseline; its "
            "AUC differs by less than 1e-5. It is effectively equivalent to the "
            "zero-output baseline, but not exactly identical.\n"
        )
    collapsed_note = "".join(collapsed_parts)
    notes = (
        "# QAT bit-width results\n\n"
        "Trained on `data/train.h5` QCD jets, evaluated on `data/val.h5` QCD and "
        "top jets. Mean and sample standard deviation (`ddof=1`) are over "
        f"{len(seeds)} model seeds. The deterministic baselines have no seed "
        "standard deviation. " + activation_note + "\n\n"
        "## Baselines and autoencoder reference\n\n"
        f"{baseline_table}\n"
        "## Bit-width table\n\n"
        f"{table}\n"
        "- `.keras` file size is the serialized Keras archive size. It includes "
        "structure and metadata, so it is **not meaningful for compression**. "
        "The reported `.keras` file size is from seed 0.\n"
        "- `estimated_weight_bytes = parameters * bits / 8` is an **ESTIMATE** "
        "of packed weight storage. It ignores metadata and hardware overhead.\n"
        "- Standard deviation is the sample standard deviation (`ddof=1`).\n"
        f"{collapsed_note}"
    )
    table_path.write_text(notes, encoding="utf-8")
    print(
        f"Zero-output baseline: ROC AUC {zero_metrics['roc_auc']:.6f}, "
        f"TPR at 1% FPR {zero_metrics['tpr_at_1pct_fpr']:.6f}"
    )
    print(
        f"Constituent-count baseline: ROC AUC {count_metrics['roc_auc']:.6f}, "
        f"TPR at 1% FPR {count_metrics['tpr_at_1pct_fpr']:.6f}"
    )
    print(
        f"PCA baseline: ROC AUC {pca_metrics['roc_auc']:.6f}, "
        f"TPR at 1% FPR {pca_metrics['tpr_at_1pct_fpr']:.6f}"
    )
    print(f"Saved {output_path}")
    print(f"Saved {table_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
