# Length-Stratified Structural-Score Permutation Diagnostic

This post-hoc diagnostic reuses the 6,387 OOF predictions in
`analysis/sequence_structure_cys_20261106/branch_predictions.csv`. It does not
train a model, recalibrate probabilities, select a new weight, or read Test1 or
Test2. The fusion protocol is frozen at

```text
p_fused = 0.72 * p_sequence + 0.28 * p_structure
threshold = 0.47022256531284556
```

For each permutation, structural probabilities were reassigned within the
same outer fold and exact sequence-length stratum. The procedure preserves
fold and length margins and attempts to avoid a donor from the same sequence
group. It used 2,000 permutations and 2,000 group bootstrap replicates with
seed `20261107`. The executable protocol and machine-readable output are
[`supplement_permutation.py`](supplement_permutation.py) and
[`supplement_permutation.json`](supplement_permutation.json).

| Metric | Fusion minus sequence | Group-bootstrap 95% CI |
|---|---:|---:|
| MCC | +0.003575 | [-0.003153, +0.010354] |
| AUROC | +0.002327 | [+0.000786, +0.004060] |
| AUPRC | +0.003805 | [+0.001397, +0.006382] |
| Brier | -0.000644 | [-0.001434, +0.000136] |
| Classification errors | -9 | — |

The matched permutation null had MCC mean `-0.015469` and 2.5%--97.5%
quantiles `[-0.022138, -0.009184]`. Its empirical upper-tail rank for the
observed MCC, AUROC, AUPRC, and Brier directions was `0.0005`, the finite
resolution floor `1/(2000+1)`.

The result supports a narrow claim: the observed structural scores contain
sample-specific matching information beyond random length-matched scores. The
MCC bootstrap interval still crosses zero, so this does not establish a stable
classification gain or independent generalization. The permutation rank is a
descriptive conditional null ranking on a frozen OOF snapshot, not an
independent significance test and not a correction for training, calibration,
or researcher-selection uncertainty.

The fold-level MCC changes were `[-0.000102, +0.015915, +0.003892,
-0.001315, +0.000129]`, which shows that the positive thresholded change is
not uniform across folds. A total of 1,252 stratum-permutation attempts used
the fallback cyclic shift because a completely different-group donor was not
found. The structural branch also contains ESM2 sequence representations, so
this experiment cannot isolate a geometric causal contribution. Test1 and
Test2 remain retrospective development benchmarks, and Test2 is a subset of
Test1.

The public default model, fusion weights, and threshold remain unchanged.
