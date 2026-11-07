"""Compare controlled-ablation OOF predictions under a frozen threshold."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, matthews_corrcoef, roc_auc_score


def _metrics(labels: np.ndarray, probabilities: np.ndarray, threshold: float) -> dict[str, float]:
    predictions = probabilities >= threshold
    clipped = np.clip(probabilities, 1e-7, 1.0 - 1e-7)
    entropy = -(clipped * np.log(clipped) + (1.0 - clipped) * np.log(1.0 - clipped))
    return {
        "mcc": float(matthews_corrcoef(labels, predictions)),
        "auroc": float(roc_auc_score(labels, probabilities)),
        "auprc": float(average_precision_score(labels, probabilities)),
        "brier": float(np.mean((probabilities - labels) ** 2)),
        "ece_10": float(
            sum(
                abs(float(probabilities[mask].mean()) - float(labels[mask].mean()))
                * float(mask.mean())
                for mask in ((probabilities >= edge) & (probabilities < edge + 0.1) for edge in np.arange(0.0, 1.0, 0.1))
                if mask.any()
            )
        ),
        "errors": int(np.count_nonzero(predictions != labels)),
        "mean_entropy": float(entropy.mean()),
    }


def _bootstrap(
    frame: pd.DataFrame,
    sequence_probability: np.ndarray,
    spatial_probability: np.ndarray,
    threshold: float,
    seed: int,
    replicates: int,
) -> dict[str, dict[str, float]]:
    groups = frame["group_id"].astype(str).to_numpy()
    unique_groups = np.unique(groups)
    rows_by_group = [np.flatnonzero(groups == group) for group in unique_groups]
    rng = np.random.default_rng(seed)
    values = {key: [] for key in ("mcc", "auroc", "auprc", "brier", "ece_10")}
    labels = frame["label"].to_numpy(dtype=int)
    for _ in range(replicates):
        selected_groups = rng.integers(0, len(rows_by_group), size=len(rows_by_group))
        indices = np.concatenate([rows_by_group[index] for index in selected_groups])
        sequence_metrics = _metrics(labels[indices], sequence_probability[indices], threshold)
        spatial_metrics = _metrics(labels[indices], spatial_probability[indices], threshold)
        for key in values:
            values[key].append(spatial_metrics[key] - sequence_metrics[key])
    return {
        key: {
            "mean": float(np.mean(value)),
            "q025": float(np.quantile(value, 0.025)),
            "q975": float(np.quantile(value, 0.975)),
        }
        for key, value in values.items()
    }


def compare(
    sequence_csv: str | Path,
    spatial_csv: str | Path,
    fold_manifest: str | Path,
    threshold: float = 0.5,
    bootstrap_replicates: int = 2000,
    seed: int = 20261107,
    baseline_name: str = "sequence",
    candidate_name: str = "candidate",
) -> dict[str, object]:
    sequence = pd.read_csv(sequence_csv)
    spatial = pd.read_csv(spatial_csv)
    manifest = pd.read_csv(fold_manifest, dtype={"sample_id": str, "group_id": str})
    required = {"source_index", "sample_id", "fold", "label", "toxicity_probability"}
    for name, frame in (("sequence", sequence), ("spatial", spatial)):
        missing = sorted(required - set(frame.columns))
        if missing:
            raise ValueError(f"{name} OOF file is missing columns: {missing}")
    merged = sequence[
        ["source_index", "sample_id", "fold", "label", "toxicity_probability"]
    ].merge(
        spatial[["source_index", "sample_id", "fold", "label", "toxicity_probability"]],
        on=["source_index", "sample_id", "fold", "label"],
        how="inner",
        suffixes=("_sequence", "_spatial"),
        validate="one_to_one",
    ).merge(
        manifest[["source_index", "sample_id", "fold", "label", "group_id"]],
        on=["source_index", "sample_id", "fold", "label"],
        how="inner",
        validate="one_to_one",
    )
    if len(merged) != len(manifest) or len(merged) != len(sequence) or len(merged) != len(spatial):
        raise ValueError("OOF files do not provide identical complete coverage.")
    labels = merged["label"].to_numpy(dtype=int)
    sequence_probability = merged["toxicity_probability_sequence"].to_numpy(dtype=float)
    spatial_probability = merged["toxicity_probability_spatial"].to_numpy(dtype=float)
    pooled = {
        baseline_name: _metrics(labels, sequence_probability, threshold),
        candidate_name: _metrics(labels, spatial_probability, threshold),
    }
    fold_rows = []
    for fold, part in merged.groupby("fold", sort=True):
        indices = part.index.to_numpy()
        sequence_metrics = _metrics(labels[indices], sequence_probability[indices], threshold)
        spatial_metrics = _metrics(labels[indices], spatial_probability[indices], threshold)
        fold_rows.append(
            {
                "fold": int(fold),
                "n": int(len(part)),
                baseline_name: sequence_metrics,
                candidate_name: spatial_metrics,
                f"delta_{candidate_name}_minus_{baseline_name}": {
                    key: spatial_metrics[key] - sequence_metrics[key]
                    for key in ("mcc", "auroc", "auprc", "brier", "ece_10", "errors")
                },
            }
        )
    return {
        "protocol": {
            "threshold": threshold,
            "bootstrap": "group bootstrap over sequence groups",
            "bootstrap_replicates": bootstrap_replicates,
            "seed": seed,
            "selection": "no pooled OOF threshold search",
        },
        "coverage": {
            "samples": int(len(merged)),
            "groups": int(merged["group_id"].nunique()),
            "folds": int(merged["fold"].nunique()),
        },
        "pooled": pooled,
        f"pooled_delta_{candidate_name}_minus_{baseline_name}": {
            key: pooled[candidate_name][key] - pooled[baseline_name][key]
            for key in ("mcc", "auroc", "auprc", "brier", "ece_10", "errors")
        },
        "folds": fold_rows,
        f"group_bootstrap_delta_{candidate_name}_minus_{baseline_name}": _bootstrap(
            merged,
            sequence_probability,
            spatial_probability,
            threshold,
            seed,
            bootstrap_replicates,
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sequence-csv", required=True)
    parser.add_argument("--spatial-csv", required=True)
    parser.add_argument("--fold-manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--bootstrap-replicates", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261107)
    parser.add_argument("--baseline-name", default="sequence")
    parser.add_argument("--candidate-name", default="candidate")
    args = parser.parse_args()
    result = compare(
        args.sequence_csv,
        args.spatial_csv,
        args.fold_manifest,
        threshold=args.threshold,
        bootstrap_replicates=args.bootstrap_replicates,
        seed=args.seed,
        baseline_name=args.baseline_name,
        candidate_name=args.candidate_name,
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
