import numpy as np
import pytest

from src.qat_report import (
    estimate_weight_bytes,
    format_baseline_table,
    format_bitwidth_table,
    relu_clip_fraction,
)


def test_estimate_weight_bytes():
    assert estimate_weight_bytes(4504, 8) == 4504
    assert estimate_weight_bytes(4504, 16) == 9008
    assert estimate_weight_bytes(4504, 32) == 18016
    assert estimate_weight_bytes(4504, 3) == 1689
    with pytest.raises(ValueError, match="bits"):
        estimate_weight_bytes(10, 0)
    with pytest.raises(ValueError, match="parameters"):
        estimate_weight_bytes(-1, 8)


def test_relu_clip_fraction_uses_upper_bound():
    # 4 bits, 2 integer bits -> upper = 4 - 0.25 = 3.75
    values = np.array([0.0, 1.0, 3.75, 4.0, 8.0], dtype=np.float32)
    assert relu_clip_fraction(values, 4, 2) == pytest.approx(2 / 5)
    # integer > bits: 4 bits, 6 integer bits -> upper = 64 - 4 = 60
    values_large = np.array([0.0, 10.0, 60.0, 61.0], dtype=np.float32)
    assert relu_clip_fraction(values_large, 4, 6) == pytest.approx(1 / 4)


def test_format_bitwidth_table_labels_estimate_and_file_size():
    rows = [
        {
            "precision": "8-bit",
            "parameters": 4504,
            "model_size_bytes": 103553,
            "estimated_weight_bytes": 4504,
            "roc_auc_mean": 0.85,
            "roc_auc_std": 0.001,
            "tpr_at_1pct_fpr_mean": 0.03,
            "tpr_at_1pct_fpr_std": 0.002,
        }
    ]
    table = format_bitwidth_table(rows)
    assert "not meaningful for compression" in table
    assert "ESTIMATE" in table
    assert "4,504" in table
    assert "103,553" in table
    assert "ddof=1" in table


def test_format_baseline_table_accepts_numbers_and_display_text():
    table = format_baseline_table(
        [
            {"method": "Zero-output", "roc_auc": 0.835602, "tpr_at_1pct_fpr": 0.013697},
            {
                "method": "Autoencoder",
                "roc_auc_display": "0.851901 ± 0.003446",
                "tpr_at_1pct_fpr_display": "0.031476 ± 0.002922",
            },
        ]
    )
    assert "Zero-output" in table
    assert "0.835602" in table
    assert "0.013697" in table
    assert "Autoencoder" in table
    assert "± 0.003446" in table
