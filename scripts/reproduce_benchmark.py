
"""Reproduce the paper benchmark metrics from the frozen prediction files."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from _metrics import draws, interval, metrics, point_table

ROOT = Path(__file__).resolve().parents[1]
MODELS = ("GHXTox", "Sequence submodel", "ToxMSRC", "ToxPLTC", "StrucToxNet", "PeptiTox")
COHORTS = {"test1": (1126, 320), "test2": (582, 46)}
STRATA = ("<=40%", "40-70%", ">70%")


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def verify_shape(split, labels, rows):
    if len(set(row["sample"] for row in rows)) != len(rows):
        raise ValueError(f"{split} has a duplicate sample identifier.")
    if (len(labels), int(labels.sum())) != COHORTS[split] or set(labels) != {0, 1}:
        raise ValueError(f"{split} has unexpected sample or label counts.")


def load_cohort(split, config):
    rows = read_rows(ROOT / "data" / f"{split}_scores.csv")
    labels = np.array([int(row["label"]) for row in rows])
    verify_shape(split, labels, rows)
    ids = {row["sample"]: int(row["label"]) for row in rows}
    identity = np.array([float(row["max_identity"]) for row in rows])
    strata = np.select([identity <= .40, identity <= .70], STRATA[:2], default=STRATA[2])
    seeds = config["sequence_seeds"]

    probabilities = np.array([[float(row[f"seed_{seed}"]) for seed in seeds] for row in rows])
    raw_sequence = probabilities.mean(axis=1)
    calibration = config["sequence_calibration"]
    clipped = np.clip(raw_sequence, calibration["clip_epsilon"], 1 - calibration["clip_epsilon"])
    logits = np.log(clipped) - np.log1p(-clipped)
    sequence = 1 / (1 + np.exp(-(calibration["slope"] * logits + calibration["intercept"])))
    structure = np.array([float(row["structural_probability"]) for row in rows])
    fusion = config["sequence_weight"] * sequence + config["structural_weight"] * structure
    np.testing.assert_allclose(sequence, [float(row["sequence_probability"]) for row in rows],
                               atol=1e-12, rtol=0)
    np.testing.assert_allclose(fusion, [float(row["ghxtox_probability"]) for row in rows],
                               atol=1e-12, rtol=0)

    threshold = config["decision_threshold"]
    predictions = {"GHXTox": (fusion, fusion >= threshold),
                   "Sequence submodel": (sequence, sequence >= threshold)}
    for name in MODELS[2:]:
        scores = np.array([float(row[f"{name}_probability"]) for row in rows])
        original_calls = np.array([int(row[f"{name}_prediction"]) for row in rows])
        if not set(original_calls) <= {0, 1}:
            raise ValueError(f"{name} has unexpected hard predictions.")
        predictions[name] = scores, original_calls.astype(bool)
    return ids, labels, strata, predictions, raw_sequence


def cohort_metrics(labels, predictions, seed):
    weights = draws(labels, seed)
    return {name: metrics(labels, scores, calls, weights)
            for name, (scores, calls) in predictions.items()}


def difference_table(results, split, identity, pairs):
    rows = []
    for model, comparator in pairs:
        row = dict(split=split, identity=identity, model=model, comparator=comparator)
        for name in ("mcc", "auroc", "ap", "sensitivity", "specificity", "bacc"):
            difference = results[model][name] - results[comparator][name]
            row[f"delta_{name}"] = float(difference[0])
            row[f"delta_{name}_lo95"], row[f"delta_{name}_hi95"] = interval(difference)
        rows.append(row)
    return rows


def verify_table(filename, results, id_columns):
    expected = read_rows(ROOT / "results" / filename)
    key = lambda row: tuple(row[column] for column in id_columns)
    index = {key(row): row for row in results}
    if len(index) != len(results) or set(index) != {key(row) for row in expected}:
        raise ValueError(f"Rows do not match {filename}.")
    ordered = []
    for reference in expected:
        result = index[key(reference)]
        if set(result) != set(reference):
            raise ValueError(f"Columns do not match {filename}.")
        for field, value in reference.items():
            if field not in id_columns:
                np.testing.assert_allclose(float(result[field]), float(value), atol=1e-12, rtol=0,
                                           err_msg=f"{filename}, {key(reference)}, {field}")
        ordered.append({field: result[field] for field in reference})
    return ordered


def write_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    config = json.loads((ROOT / "configs/paper_v2.json").read_text(encoding="utf-8"))
    overall, by_identity, paired, brier = [], [], [], []
    cohort_ids = {}
    pair = ("GHXTox", "Sequence submodel")
    for i, split in enumerate(COHORTS):
        ids, labels, groups, predictions, raw_sequence = load_cohort(split, config)
        cohort_ids[split] = ids
        results = cohort_metrics(labels, predictions, config["whole_test_bootstrap_seeds"][i])
        overall.extend(point_table(results, split, "all", labels))
        pairs = [pair] + [(name, comp) for name in pair for comp in MODELS[2:]]
        paired.extend(difference_table(results, split, "all", pairs))
        for j, stratum in enumerate(STRATA):
            keep = groups == stratum
            subset = {name: (scores[keep], calls[keep]) for name, (scores, calls) in predictions.items()
                      if name in pair}
            results = cohort_metrics(labels[keep], subset,
                                     config["identity_bootstrap_seed_start"] + i * len(STRATA) + j)
            by_identity.extend(point_table(results, split, stratum, labels[keep]))
            paired.extend(difference_table(results, split, stratum, [pair]))
        for name, probabilities in (("Sequence submodel (uncalibrated)", raw_sequence),
                                    ("Sequence submodel (calibrated)", predictions["Sequence submodel"][0]),
                                    ("GHXTox", predictions["GHXTox"][0])):
            brier.append(dict(split=split, model=name,
                              brier=float(np.mean((probabilities - labels) ** 2))))
    if not cohort_ids["test2"].items() <= cohort_ids["test1"].items():
        raise ValueError("Test set 2 must be a label-preserving subset of test set 1.")

    out_tables = {}
    for filename, rows, ids in (("benchmark.csv", overall, ("split", "identity", "model")),
                                ("identity_strata.csv", by_identity, ("split", "identity", "model")),
                                ("paired_differences.csv", paired,
                                 ("split", "identity", "model", "comparator"))):
        out_tables[filename] = verify_table(filename, rows, ids)
    out_tables["calibration_brier.csv"] = brier
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in out_tables.items():
        write_rows(args.output_dir / name, rows)
    for row in out_tables["benchmark.csv"]:
        if row["model"] == "GHXTox":
            print(f'{row["split"]}: MCC={row["mcc"]:.4f}, AUPRC={row["ap"]:.4f}')
    print("Verified the benchmark, sequence-identity, and paired-comparison tables.")


if __name__ == "__main__":
    main()
