import csv

import pytest

from ghxtox.lora_mamba_1d import _load_fold_indices, load_train_records


def _write_manifest(path):
    rows = [
        {"source_index": "10", "sample_id": "a", "sequence": "AAAA", "label": "0", "fold": "0"},
        {"source_index": "11", "sample_id": "b", "sequence": "CCCC", "label": "1", "fold": "1"},
        {"source_index": "12", "sample_id": "c", "sequence": "DDDD", "label": "0", "fold": "0"},
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def test_pilot_source_indices_map_to_retained_record_positions(tmp_path):
    manifest = tmp_path / "folds.csv"
    _write_manifest(manifest)

    records = load_train_records(manifest)
    assert [record.source_index for record in records] == [10, 11, 12]

    train, validation = _load_fold_indices(
        manifest,
        validation_fold=1,
        expected_size=2,
        source_indices=[10, 11],
    )
    assert train == [0]
    assert validation == [1]


def test_selected_source_indices_must_exist_and_be_unique(tmp_path):
    manifest = tmp_path / "folds.csv"
    _write_manifest(manifest)

    with pytest.raises(ValueError, match="missing selected source indices"):
        _load_fold_indices(manifest, 0, 2, source_indices=[10, 99])
    with pytest.raises(ValueError, match="must be unique"):
        _load_fold_indices(manifest, 0, 2, source_indices=[10, 10])


def test_manifest_duplicate_source_index_is_rejected(tmp_path):
    manifest = tmp_path / "folds.csv"
    _write_manifest(manifest)
    with manifest.open("a", encoding="utf-8", newline="") as handle:
        handle.write("10,d,EEEE,1,0\n")

    with pytest.raises(ValueError, match="duplicate source_index"):
        _load_fold_indices(manifest, 0, 3, source_indices=[10, 11, 12])
