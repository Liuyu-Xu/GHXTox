import torch

from ghxtox.train import _apply_coordinate_noise, _shuffle_structure_batch


def test_coordinate_noise_skips_batches_without_structure_tensors():
    batch = {
        "mask": torch.ones(2, 4, dtype=torch.bool),
        "plddt": torch.ones(2, 4),
        "aa_ids": torch.zeros(2, 4, dtype=torch.long),
    }

    result = _apply_coordinate_noise(batch, base_std=0.12, plddt_scale=2.0)

    assert result is batch


def test_coordinate_noise_keeps_structure_batch_shape():
    batch = {
        "mask": torch.ones(1, 3, dtype=torch.bool),
        "plddt": torch.ones(1, 3),
        "coords": torch.zeros(1, 3, 3),
    }

    result = _apply_coordinate_noise(batch, base_std=0.12, plddt_scale=2.0)

    assert result is not batch
    assert result["coords"].shape == batch["coords"].shape


def test_structure_shuffle_is_deterministic_and_preserves_sequence_fields():
    batch = {
        "sample_id": ["a", "b", "c"],
        "sequence": ["AAA", "BBB", "CCC"],
        "labels": torch.tensor([0.0, 1.0, 0.0]),
        "coords": torch.arange(27, dtype=torch.float32).reshape(3, 3, 3),
        "plddt": torch.tensor([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6], [0.7, 0.8, 0.9]]),
        "residue_features": torch.tensor([[1.0], [2.0], [3.0]]),
    }

    first = _shuffle_structure_batch(batch, seed=17, epoch=2, batch_index=4)
    second = _shuffle_structure_batch(batch, seed=17, epoch=2, batch_index=4)

    torch.testing.assert_close(first["coords"], second["coords"])
    torch.testing.assert_close(first["plddt"], second["plddt"])
    assert first["sample_id"] == batch["sample_id"]
    assert first["sequence"] == batch["sequence"]
    torch.testing.assert_close(first["labels"], batch["labels"])
    torch.testing.assert_close(first["residue_features"], batch["residue_features"])
    assert not torch.equal(first["coords"], batch["coords"])
