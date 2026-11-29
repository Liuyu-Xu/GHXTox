# Benchmark protocol

## Data and labels

The [ToxMSRC archive](https://doi.org/10.5281/zenodo.15668530) supplies the sequence and label sets. The training set consists of 6,387 peptides, including 1,818 records labeled toxic. Test sets 1 and 2 contain 1,126 and 582 peptides, respectively, with 320 and 46 recorded toxic labels. Test set 2 is a subset of test set 1.

## Manuscript model

The sequence submodel uses a frozen ProtT5 encoder and a bidirectional Mamba classifier. Six independently fitted classifiers contribute equal weight to the mean sequence probability. A Platt calibrator is fitted to the logit of the mean out-of-fold probability using the training labels. All six seeds used the same five outer folds for calibration. For seeds 42, 123, and 2025, calibration used the held-out predictions from the original five-fold runs. For seeds 314, 2718, and 2026, it used the outer-fold predictions from runs with a group-based inner split. In those runs, only the inner training subset was used for gradient updates.

The structural submodel uses ESM-2 residue features and C-alpha geometry from one ESMFold-predicted structure per peptide. It uses two residue Transformer layers, three EGNN layers, and cross-attention with pLDDT-aware weighting and gating. Manuscript inference uses the single-structure base output. Chemical sites and multi-conformer residual corrections are disabled for this prediction mode. The structural checkpoint configuration records auxiliary modules needed to load the saved state.

GHXTox assigns weights of 0.72 to the calibrated sequence probability and 0.28 to the structural probability. The retained decision threshold is 0.47022256531284556. The manuscript comparisons use the same threshold for the sequence submodel and GHXTox. The equal-size five-fold experiment uses five shared sequence members and compares an additional sequence member with one structural member.

## Evaluation

Test-set metrics are reconstructed from the aligned frozen score files. The archived hard calls for ToxMSRC, ToxPLTC, StrucToxNet and PeptiTox preserve the decision rules and tie handling used in the comparison. ToxMSRC uses the released weights and features. ToxPLTC uses the released weights and features, with ranking scores taken from the positive-class softmax probability. StrucToxNet uses released weights and reconstructed structure and sequence inputs. The PeptiTox comparator was retrained on the benchmark training set using the author implementation and reconstructed inputs.

Paired percentile intervals use 5,000 label-stratified bootstrap replicates. Sequence identity is the maximum identity to any training sequence, calculated as identical residues divided by the full global alignment length. Test-set strata are at most 40%, greater than 40% up to 70%, and above 70%. The five-fold comparison uses the corresponding training fold as the reference.

The structural ablation, five-fold ensemble, and evidence-review outputs are provided as archived summaries. The CPU script regenerates the test-set benchmark and identity tables from the included scores.

## Model source

To install the optional model dependencies, run `python -m pip install -e ".[models]"`. Source modules are provided for inspection and reuse with the corresponding model artifacts. [Checkpoint checksums](../configs/checkpoint_digests.json) identify the models used in the manuscript. [Source digests](source_digests.json) record the original tracked or experimental source files from which the model modules were copied. The sequence module's header was edited for clarity.
