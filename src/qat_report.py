"""Helpers for QAT tables and quantization verification."""

from collections.abc import Sequence, Mapping


def estimate_weight_bytes(parameters: int, bits: int) -> int:
    """Estimate packed weight storage as parameters * bits / 8 bytes (ESTIMATE)."""
    parameters = int(parameters)
    bits = int(bits)
    if parameters < 0:
        raise ValueError("parameters must not be negative")
    if bits <= 0:
        raise ValueError("bits must be positive")
    return int(round(parameters * bits / 8.0))


def relu_clip_fraction(pre_activation, bits: int, integer: int) -> float:
    """Fraction of activation entries clipped at the quantized_relu upper bound.

    This mirrors quantized_relu(bits, integer) with negative_slope=0 and
    is_quantized_clip=True. The upper bound is 2**integer - 2**(integer-bits).
    """
    import numpy as np

    values = np.asarray(pre_activation, dtype=np.float64)
    if values.size == 0:
        return 0.0
    upper = float(2 ** int(integer) - 2 ** (int(integer) - int(bits)))
    return float(np.count_nonzero(values > upper) / values.size)


def format_bitwidth_table(rows: Sequence[Mapping]) -> str:
    """Build the Markdown QAT table with file-size and ESTIMATE columns."""
    header = (
        "| Precision | Parameters | .keras file size (seed 0, bytes; "
        "not meaningful for compression) | Estimated weight bytes = "
        "parameters * bits / 8 (ESTIMATE) | ROC AUC (mean ± std, ddof=1) | "
        "TPR at 1% FPR (mean ± std, ddof=1) |\n"
        "| --- | --- | --- | --- | --- | --- |"
    )
    lines = [header]
    for row in rows:
        lines.append(
            "| {precision} | {parameters:,} | {size:,} | {weight_bytes:,} | "
            "{auc:.6f} ± {auc_std:.6f} | {tpr:.6f} ± {tpr_std:.6f} |".format(
                precision=row["precision"],
                parameters=int(row["parameters"]),
                size=int(row["model_size_bytes"]),
                weight_bytes=int(row["estimated_weight_bytes"]),
                auc=float(row["roc_auc_mean"]),
                auc_std=float(row["roc_auc_std"]),
                tpr=float(row["tpr_at_1pct_fpr_mean"]),
                tpr_std=float(row["tpr_at_1pct_fpr_std"]),
            )
        )
    return "\n".join(lines) + "\n"


def format_baseline_table(rows: Sequence[Mapping]) -> str:
    """Build the Markdown table for deterministic baselines and seed averages.

    Rows need ``method`` and either ``roc_auc``/``tpr_at_1pct_fpr`` numbers or
    ``roc_auc_display``/``tpr_at_1pct_fpr_display`` strings.
    """
    header = "| Method | ROC AUC | TPR at 1% FPR |\n| --- | --- | --- |"
    lines = [header]
    for row in rows:
        auc = row.get("roc_auc_display")
        if auc is None:
            auc = f"{float(row['roc_auc']):.6f}"
        tpr = row.get("tpr_at_1pct_fpr_display")
        if tpr is None:
            tpr = f"{float(row['tpr_at_1pct_fpr']):.6f}"
        lines.append(f"| {row['method']} | {auc} | {tpr} |")
    return "\n".join(lines) + "\n"
