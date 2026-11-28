# Data files

The original peptide sequences and labels are available in the [ToxMSRC data archive](https://doi.org/10.5281/zenodo.15668530). The score files use release-specific identifiers shared by both test sets.

| Field | Description |
| --- | --- |
| sample | Evaluation identifier shared across the two test sets |
| label | Recorded binary toxicity label |
| max_identity | Maximum global sequence identity to a training peptide |
| seed_* | Individual sequence submodel probabilities |
| sequence_probability | Platt-calibrated sequence probability |
| structural_probability | Single-structure submodel probability |
| ghxtox_probability | Fixed-weight fusion probability |
| *_probability, *_prediction | Stored comparator score and decision |

The training fold manifest records the fold, source row index, label, and sequence group from the frozen five-fold split.
