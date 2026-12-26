"""Merge per-(precision, seed) QAT shards into results/qat_training.json.

Run after training:
    PYTHONPATH=. .venv/bin/python scripts/collect_qat.py
"""

import argparse
import json
from pathlib import Path

import yaml


def _sort_key(run: dict) -> tuple[int, int]:
    bits = run.get("bits")
    if bits is None:
        return (0, 0)
    return (1, -int(bits))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/qat.yaml"))
    args = parser.parse_args(argv)

    with args.config.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    artifacts = config["artifacts"]
    runs_dir = Path(artifacts["runs_dir"])
    shards = sorted(runs_dir.glob("*.json"))
    if not shards:
        raise FileNotFoundError(f"No QAT shards found in {runs_dir}")

    runs = []
    for shard in shards:
        with shard.open("r", encoding="utf-8") as handle:
            runs.append(json.load(handle))
    runs.sort(key=lambda run: (_sort_key(run), int(run["seed"])))

    bit_widths = sorted(
        {int(run["bits"]) for run in runs if run.get("bits") is not None},
        reverse=True,
    )
    model_seeds = sorted({int(run["seed"]) for run in runs})
    first = runs[0]
    summary = {
        "split_seed": int(first.get("split_seed", config["seed"])),
        "model_seeds": model_seeds,
        "bit_widths": bit_widths,
        "include_float32": any(run.get("bits") is None for run in runs),
        "train_data": str(config["data"]["train_path"]),
        "n_train_qcd": int(first["n_train_qcd"]),
        "n_validation_qcd": int(first["n_validation_qcd"]),
        "epochs_configured": int(config["training"]["epochs"]),
        "scaler_file": str(
            Path(artifacts["model_dir"]) / artifacts["scaler_file"]
        ),
        "ranges_file": str(config["qat"]["ranges_file"]),
        "runs": runs,
    }
    output_path = Path(artifacts["training_file"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    print(f"Merged {len(runs)} runs into {output_path}")
    for run in runs:
        print(
            f"  {run['precision']:7s} seed {run['seed']}: best epoch "
            f"{run['best_epoch']}/{run['epochs_run']}, "
            f"val loss {run['best_validation_loss']:.6f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
