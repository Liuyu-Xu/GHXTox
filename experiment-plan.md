# Controlled 3D Ablation Experiment Plan

## Scope

This plan evaluates whether the spatial branch adds reproducible information beyond the sequence branch. It is a research experiment and does not change the public default model or release packaging.

The run uses the existing environment and data caches. No new virtual environment, release audit, or large asset export is required.

## Frozen question

Does the full sequence-plus-spatial model improve classification because of structural geometry, rather than because of extra capacity or the ESM2 sequence representation already present in the spatial branch?

## Evidence already available

- OOF sample count: 6,387.
- Fixed fusion delta MCC: +0.003575.
- Group-bootstrap 95% CI: [-0.003153, +0.010354].
- Fold-level MCC deltas are mixed and therefore do not support a stable promotion.
- Test2 is a subset of Test1 and its fusion MCC is lower than the sequence baseline.
- The existing permutation result does not isolate geometry because the spatial branch also receives ESM2 sequence features.

## Arms

1. `sequence_only.json`: executable baseline. This is a capacity-imbalanced baseline and is retained for continuity.
2. `full_3d.json`: executable sequence-plus-spatial model.
3. `capacity_matched_sequence_only.json`: sequence-only model with four transformer layers, matching the active trainable parameter budget of the full arm within 4.1%.
4. `structure_shuffle_negative_control.json`: full model with deterministic within-fold structure-tensor permutation; labels and sequence-derived tensors remain unchanged.

## Fixed protocol

- Use the same five-fold manifest for every arm.
- Use the same seed, training budget, checkpoint selection rule, and calibration procedure.
- Use a predeclared classification threshold of `0.5` for every arm; do not search a threshold on pooled OOF predictions.
- Do not select the best arm or threshold using Test2.
- Run one-fold smoke first; remove smoke outputs after inspection.
- Run the full five-fold comparison only after the smoke gate passes.
- Keep public configuration and research candidate configuration separate.

## Metrics

Primary metric: MCC at the predeclared threshold `0.5`.

Secondary metrics: AUPRC, AUROC, Brier score, and calibration error when available.

Report pooled OOF values, fold-level values, paired deltas, and a group-bootstrap confidence interval. Do not promote a claim from a pooled point estimate alone.

## Engineering smoke gate

The arm must load the same fold manifest, produce non-empty train and validation splits, complete at least one training and validation step, emit finite logits and metrics, and preserve sample IDs and labels. A failure at this stage is an engineering failure and must be fixed before interpretation.

## Scientific promotion gate

A geometry claim requires all of the following under the frozen protocol:

- Full 3D improves the capacity-matched sequence control on MCC.
- The paired MCC interval supports a positive improvement.
- The structure-shuffle negative control removes the improvement or clearly degrades it.
- No fold-level or calibration regression invalidates the intended claim.

If only AUPRC, AUROC, or Brier improves, use a ranking or calibration claim. If MCC remains unstable, keep the public default unchanged and report the 3D arm as exploratory.

## Planned outputs

- One JSON result per arm and fold.
- A paired comparison table with MCC, AUPRC, AUROC, Brier, and calibration error.
- A fold-level delta plot or CSV.
- A short failure analysis stratified by structure quality, sequence length, low-cysteine positives, and sequence similarity groups.

## Next action

The four single-fold smoke tests passed. The full-3D arm then failed the scientific promotion gate: pooled MCC, AUROC, and AUPRC decreased, and the group-bootstrap MCC interval crossed zero. Continue only with the capacity-matched sequence-only arm as a performance candidate. The structure-shuffle arm remains an optional diagnostic and is not scheduled for a full five-fold run after the full-3D failure. Do not alter the public default.

## Final controlled-ablation decision

The capacity-matched sequence-only arm completed the five-fold OOF run and underperformed the original sequence-only baseline (MCC delta `-0.017078`, 95% group-bootstrap interval `[-0.032353, -0.002571]`). The full 3D arm exceeded the capacity-matched control on AUPRC (delta `+0.011293`, interval `[+0.001446, +0.021134]`) but its primary MCC delta was `+0.006305` with interval `[-0.007155, +0.021244]`. Because the MCC interval crosses zero, the structure-shuffle five-fold evidence is absent, and full 3D remains below the original sequence-only baseline, no public or paper-level geometry promotion is justified. The detailed record is in `analysis/3d_contribution_20261106/controlled_ablation/RESULTS.md`.
