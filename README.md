# GHXTox

GHXTox combines a sequence submodel and a structural submodel to predict peptide toxicity. This repository contains the model code, predictions on two published test sets, and the scripts used to calculate the benchmark results.

| Test set | Peptides | MCC | AUPRC |
| --- | ---: | ---: | ---: |
| Test set 1 | 1,126 | 0.8778 | 0.9686 |
| Test set 2 | 582 | 0.6534 | 0.8049 |

Test set 2 is a subset of test set 1. AUPRC is computed as average precision.

## Reproduce the benchmark results

The evaluation script runs on a CPU with Python 3.10 or later.

```bash
python -m pip install -r requirements.txt
python scripts/reproduce_benchmark.py --output-dir outputs
```

The script uses the saved predictions to recalculate the reported metrics, including results by sequence identity and paired confidence intervals. The [benchmark methods](docs/benchmark.md) describe the datasets, model settings, and comparison methods.

## Files

| Path | Contents |
| --- | --- |
| [configs/](configs/) | Model settings and checkpoint checksums |
| [src/ghxtox/](src/ghxtox/) | Sequence and structural model code |
| [data/](data/) | Prediction scores and training fold assignments |
| [results/](results/) | Benchmark, ablation, and evidence review results |
| [docs/evidence_review.md](docs/evidence_review.md) | Record review and assay references |

Predicting toxicity for new sequences requires trained GHXTox checkpoints, pretrained encoders, and predicted structures. The [checkpoint checksums](configs/checkpoint_digests.json) identify the GHXTox models used in the study.

## Data and citation

The benchmark datasets are available from the [ToxMSRC archive](https://doi.org/10.5281/zenodo.15668530). The training set and test set 1 originated from [CAPTP](https://doi.org/10.1093/bioinformatics/btae297). Citation details are provided in [CITATION.cff](CITATION.cff).
