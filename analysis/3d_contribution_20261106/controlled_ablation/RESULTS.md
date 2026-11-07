# Controlled 3D Ablation Results

## Protocol

- Five fixed folds from `data/folds/train_cdhit080_fallback_folds.csv`.
- 6,387 samples and 5,258 sequence groups.
- Same seed, training budget, early stopping rule, checkpoint selection, and cached inputs across completed arms.
- Classification threshold fixed at `0.5`; no pooled OOF threshold search.
- Primary metric: MCC. Secondary metrics: AUROC, AUPRC, Brier score, and ECE10.
- Paired uncertainty uses 2,000 sequence-group bootstrap replicates.

## Engineering smoke results

All four one-fold CUDA smoke runs completed one training epoch, emitted finite
metrics, and preserved fold/sample alignment. Validation MCC values were
`0.7547` (sequence-only), `0.7574` (full 3D), `0.7634`
(capacity-matched sequence-only), and `0.7601` (structure-shuffle). These are
engineering checks only and are not used as performance evidence.

## Pooled OOF results

| Arm | MCC | AUROC | AUPRC | Brier | ECE10 | Errors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Sequence-only baseline | 0.799149 | 0.970984 | 0.939991 | 0.065916 | 0.057838 | 547 |
| Capacity-matched sequence-only | 0.782070 | 0.962442 | 0.916193 | 0.069713 | 0.056819 | 595 |
| Full 3D | 0.788375 | 0.963968 | 0.927486 | 0.069198 | 0.060334 | 575 |

## Paired comparisons

### Full 3D versus the original sequence-only baseline

- MCC delta: `-0.010773`; group-bootstrap 95% interval `[-0.024175, +0.002686]`.
- AUROC delta: `-0.007016`; interval `[-0.009748, -0.004432]`.
- AUPRC delta: `-0.012506`; interval `[-0.018317, -0.007627]`.
- Brier delta: `+0.003282`; interval `[+0.000390, +0.006215]` (worse).
- Fold MCC deltas: `+0.042786, -0.000311, -0.036937, -0.009058, -0.047675`.

The full 3D arm does not improve the established sequence-only baseline.

### Full 3D versus the capacity-matched sequence-only control

- MCC delta: `+0.006305`; group-bootstrap 95% interval `[-0.007155, +0.021244]`.
- AUROC delta: `+0.001527`; interval `[-0.001494, +0.004454]`.
- AUPRC delta: `+0.011293`; interval `[+0.001446, +0.021134]`.
- Brier delta: `-0.000515`; interval `[-0.003797, +0.002669]`.
- ECE10 delta: `+0.003516`; interval `[-0.002355, +0.009076]` (higher is worse).
- Fold MCC deltas: `+0.023606, -0.003592, -0.038462, +0.054679, -0.007060`.

The ranking metric AUPRC improves over the capacity-matched control, but the primary MCC interval crosses zero, and the full 3D arm remains below the original sequence-only baseline. The structure-shuffle negative control was completed only as a smoke test and was not run as a five-fold study after the full 3D arm failed the baseline promotion gate.

## Decision

- Do not change the public default model, weights, threshold, or release configuration.
- Do not claim a stable geometry-driven MCC improvement.
- Keep the full 3D arm as an exploratory research candidate with an explicitly limited ranking claim against the capacity-matched control.
- Stop architecture-level performance tuning for this experiment family. The next high-value evidence would be an independently audited external dataset or a separately authorized structure-shuffle five-fold study.

## Reproducibility artifacts

- `full_3d_vs_sequence_comparison.json`
- `capacity_matched_vs_sequence_comparison.json`
- `full_3d_vs_capacity_matched_comparison.json`
- `compare_oof.py`
