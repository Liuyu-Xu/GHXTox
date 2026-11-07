"""Permutation null for the fixed six-seed + 3D OOF fusion.

This is a post-hoc diagnostic only.  It keeps every row in its original outer
fold and exact-length stratum, then permutes the structural probability across
rows while avoiding a donor from the same sequence group.  Labels are never
used to construct a permutation.  The script does not fit a model or select a
weight/threshold.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    matthews_corrcoef,
    roc_auc_score,
)


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = ROOT / "analysis/sequence_structure_cys_20261106/branch_predictions.csv"
DEFAULT_OUTPUT = Path(__file__).resolve().with_name("supplement_permutation.json")
WEIGHT_3D = 0.28
THRESHOLD = 0.47022256531284556
DEFAULT_SEED = 20261107
DEFAULT_PERMUTATIONS = 2000
DEFAULT_BOOTSTRAPS = 2000


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def metric_vector(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    pred = p >= THRESHOLD
    return {
        "mcc": float(matthews_corrcoef(y, pred)),
        "auroc": float(roc_auc_score(y, p)),
        "auprc": float(average_precision_score(y, p)),
        "brier": float(np.mean((p - y) ** 2)),
        "errors": int(np.count_nonzero(pred != y)),
    }


def metric_delta(y: np.ndarray, p_sequence: np.ndarray, p_fused: np.ndarray) -> dict[str, float]:
    seq = metric_vector(y, p_sequence)
    fused = metric_vector(y, p_fused)
    return {
        "mcc": fused["mcc"] - seq["mcc"],
        "auroc": fused["auroc"] - seq["auroc"],
        "auprc": fused["auprc"] - seq["auprc"],
        "brier": fused["brier"] - seq["brier"],
        "errors": fused["errors"] - seq["errors"],
    }


def _validate_input(frame: pd.DataFrame) -> None:
    required = {
        "sample_id",
        "group_id",
        "fold",
        "label",
        "sequence",
        "length",
        "p_sequence",
        "p_structure",
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    if frame.empty or frame["sample_id"].duplicated().any():
        raise ValueError("Input must contain non-empty unique sample_id rows")
    if not frame["label"].isin([0, 1]).all():
        raise ValueError("label must be binary")
    if not frame["fold"].isin([0, 1, 2, 3, 4]).all():
        raise ValueError("Expected five outer folds numbered 0..4")
    if (frame["length"].astype(int) != frame["sequence"].str.len()).any():
        raise ValueError("length does not match sequence length")
    for column in ("p_sequence", "p_structure"):
        if not frame[column].between(0.0, 1.0).all():
            raise ValueError(f"{column} must be in [0, 1]")
    # Group-aware folds are a prerequisite for the null: no donor group can
    # occur in two outer folds, otherwise a permutation could leak across folds.
    if frame.groupby("group_id")["fold"].nunique().max() != 1:
        raise ValueError("group_id crosses outer folds")


def _strata(frame: pd.DataFrame) -> list[np.ndarray]:
    return [
        part.index.to_numpy(dtype=np.int64)
        for (_, _), part in frame.groupby(["fold", "length"], sort=False)
    ]


def deranged_structure_indices(
    strata: list[np.ndarray], group_codes: np.ndarray, rng: np.random.Generator
) -> tuple[np.ndarray, int]:
    """Return row indices whose structural scores are safe donors.

    Permutation is stratified by (outer fold, exact sequence length).  A cyclic
    shift of a random row order is selected to eliminate same-group donors;
    this preserves the exact stratum counts and does not inspect labels.
    """

    donor = np.arange(len(group_codes), dtype=np.int64)
    same_group_fallbacks = 0
    for rows in strata:
        if len(rows) < 2:
            raise ValueError("Each fold/length stratum needs at least two rows")
        recipient_groups = group_codes[rows]
        chosen = None
        # A cyclic shift preserves a random permutation while avoiding donors
        # from the recipient's own group whenever a valid shift exists.
        for _attempt in range(20):
            order = rows[rng.permutation(len(rows))]
            for shift in range(1, len(rows)):
                candidate = np.roll(order, shift)
                if not np.any(group_codes[candidate] == recipient_groups):
                    chosen = candidate
                    break
            if chosen is not None:
                break
        if chosen is None:
            # This branch is only possible for a pathological stratum dominated
            # by one group.  Retain a valid permutation and report the count.
            same_group_fallbacks += 1
            chosen = np.roll(order, 1)
        donor[rows] = chosen
    return donor, same_group_fallbacks


def bootstrap_delta(
    frame: pd.DataFrame,
    p_sequence: np.ndarray,
    p_fused: np.ndarray,
    rng: np.random.Generator,
    n_bootstrap: int,
) -> dict[str, object]:
    groups = frame["group_id"].to_numpy()
    unique_groups, inverse = np.unique(groups, return_inverse=True)
    row_by_group = [np.flatnonzero(inverse == group_index) for group_index in range(len(unique_groups))]
    y = frame["label"].to_numpy(dtype=int)
    values = {key: [] for key in ("mcc", "auroc", "auprc", "brier")}
    for _ in range(n_bootstrap):
        sampled_groups = rng.integers(0, len(row_by_group), size=len(row_by_group))
        indices = np.concatenate([row_by_group[index] for index in sampled_groups])
        delta = metric_delta(y[indices], p_sequence[indices], p_fused[indices])
        for key in values:
            values[key].append(delta[key])
    return {
        key: {
            "mean": float(np.mean(vals)),
            "q025": float(np.quantile(vals, 0.025)),
            "q975": float(np.quantile(vals, 0.975)),
        }
        for key, vals in values.items()
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--permutations", type=int, default=DEFAULT_PERMUTATIONS)
    parser.add_argument("--bootstraps", type=int, default=DEFAULT_BOOTSTRAPS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()
    if args.permutations < 100 or args.bootstraps < 100:
        raise ValueError("Use at least 100 permutations and bootstraps")

    frame = pd.read_csv(args.input, dtype={"sample_id": str, "group_id": str})
    _validate_input(frame)
    frame = frame.reset_index(drop=True)
    y = frame["label"].to_numpy(dtype=int)
    p_sequence = frame["p_sequence"].to_numpy(dtype=float)
    p_structure = frame["p_structure"].to_numpy(dtype=float)
    group_codes = pd.Categorical(frame["group_id"]).codes.astype(np.int64)
    strata = _strata(frame)
    p_fused = (1.0 - WEIGHT_3D) * p_sequence + WEIGHT_3D * p_structure
    true_delta = metric_delta(y, p_sequence, p_fused)

    rng = np.random.default_rng(args.seed)
    null_deltas = {key: [] for key in ("mcc", "auroc", "auprc", "brier")}
    fallback_count = 0
    min_same_group_donors = None
    for _ in range(args.permutations):
        donor, fallback = deranged_structure_indices(strata, group_codes, rng)
        fallback_count += fallback
        same_group_donors = int(np.count_nonzero(group_codes[donor] == group_codes))
        min_same_group_donors = (
            same_group_donors
            if min_same_group_donors is None
            else min(min_same_group_donors, same_group_donors)
        )
        p_null = (1.0 - WEIGHT_3D) * p_sequence + WEIGHT_3D * p_structure[donor]
        delta = metric_delta(y, p_sequence, p_null)
        for key in null_deltas:
            null_deltas[key].append(delta[key])

    null_summary = {}
    empirical_p = {}
    for key, values in null_deltas.items():
        arr = np.asarray(values, dtype=float)
        null_summary[key] = {
            "mean": float(arr.mean()),
            "std": float(arr.std(ddof=1)),
            "q025": float(np.quantile(arr, 0.025)),
            "q50": float(np.quantile(arr, 0.5)),
            "q975": float(np.quantile(arr, 0.975)),
        }
        # For MCC/AUROC/AUPRC, larger positive deltas are the claimed gain;
        # for Brier, smaller (negative) deltas are better.
        if key == "brier":
            empirical_p[key] = float((np.count_nonzero(arr <= true_delta[key]) + 1) / (len(arr) + 1))
        else:
            empirical_p[key] = float((np.count_nonzero(arr >= true_delta[key]) + 1) / (len(arr) + 1))

    per_fold = []
    for fold, part in frame.groupby("fold", sort=True):
        indices = part.index.to_numpy(dtype=np.int64)
        fold_y = y[indices]
        fold_seq = p_sequence[indices]
        fold_fused = p_fused[indices]
        fold_delta = metric_delta(fold_y, fold_seq, fold_fused)
        fold_null_values = {key: [] for key in null_deltas}
        fold_rng = np.random.default_rng(args.seed + 1000 + int(fold))
        fold_frame = part.reset_index(drop=True)
        fold_group_codes = pd.Categorical(fold_frame["group_id"]).codes.astype(np.int64)
        fold_strata = _strata(fold_frame)
        fold_seq_local = fold_frame["p_sequence"].to_numpy(dtype=float)
        fold_struct_local = fold_frame["p_structure"].to_numpy(dtype=float)
        fold_y_local = fold_frame["label"].to_numpy(dtype=int)
        for _ in range(max(500, args.permutations // 4)):
            donor, _ = deranged_structure_indices(fold_strata, fold_group_codes, fold_rng)
            null_p = (1.0 - WEIGHT_3D) * fold_seq_local + WEIGHT_3D * fold_struct_local[donor]
            delta = metric_delta(fold_y_local, fold_seq_local, null_p)
            for key in fold_null_values:
                fold_null_values[key].append(delta[key])
        per_fold.append(
            {
                "fold": int(fold),
                "n": int(len(part)),
                "groups": int(part["group_id"].nunique()),
                "true_delta": fold_delta,
                "direction": {
                    key: "positive" if fold_delta[key] > 0 else "negative" if fold_delta[key] < 0 else "zero"
                    for key in fold_delta
                },
                "null_mean": {key: float(np.mean(values)) for key, values in fold_null_values.items()},
                "null_q025": {key: float(np.quantile(values, 0.025)) for key, values in fold_null_values.items()},
                "null_q975": {key: float(np.quantile(values, 0.975)) for key, values in fold_null_values.items()},
            }
        )

    try:
        input_label = args.input.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        input_label = str(args.input)
    result = {
        "protocol": {
            "input": input_label,
            "input_sha256": sha256(args.input),
            "n": int(len(frame)),
            "outer_folds": sorted(int(x) for x in frame["fold"].unique()),
            "stratification": ["outer_fold", "exact_sequence_length"],
            "same_group_donor_policy": "cyclic derangement within each fold/length stratum",
            "weight_3d": WEIGHT_3D,
            "weight_sequence": 1.0 - WEIGHT_3D,
            "threshold": THRESHOLD,
            "permutations": int(args.permutations),
            "group_bootstraps": int(args.bootstraps),
            "seed": int(args.seed),
            "labels_used_for_permutation": False,
        },
        "real": {
            "sequence": metric_vector(y, p_sequence),
            "fusion": metric_vector(y, p_fused),
            "delta_fusion_minus_sequence": true_delta,
            "group_bootstrap_ci": bootstrap_delta(
                frame, p_sequence, p_fused, np.random.default_rng(args.seed + 1), args.bootstraps
            ),
        },
        "permutation_null": {
            "delta_fusion_minus_sequence": null_summary,
            "empirical_upper_p": empirical_p,
            "same_group_donor_minimum": int(min_same_group_donors or 0),
            "derangement_fallback_strata_total": int(fallback_count),
        },
        "per_fold": per_fold,
        "limitations": [
            "This is a post-hoc OOF permutation diagnostic, not a new trained model or independent validation.",
            "The null preserves outer fold and exact sequence-length margins; group IDs are kept within folds and same-group donors are avoided, but this is not a full group-block permutation because groups can contain multiple lengths.",
            "The structural branch also uses ESM2 sequence representations, so this cannot isolate geometric contribution.",
            "Existing OOF calibration and upstream structural training lineage remain as documented in the source report.",
            "Test1/Test2 are not used by this experiment and remain retrospective subsets previously seen during development.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
