# GHXTox

GHXTox is a peptide-toxicity prediction framework that combines a task-adapted
ProtT5 sequence expert with a pLDDT-aware three-scale structural expert. The
public inference entry point is `ghxtox-predict`.

## Public model contract

The tracked public configuration is the source of truth for deployment. It
uses three sequence seeds, one structural checkpoint, fixed fusion weights:

```text
p(GHXTox) = 0.76 * p(sequence) + 0.24 * p(structure)
decision threshold = 0.5063534555
```

The default structural model is the extra-Transformer removal variant. It uses
one ESMFold structure per peptide. Checkpoints, processed features, and local
datasets are not part of the source release.

## Research status

The six-seed sequence plus structural fusion was evaluated as an exploratory
development experiment with the historical 0.72/0.28 ratio. OOF MCC changed
from 0.85580 to 0.85937, Test1 from 0.87225 to 0.87776, and Test2 from 0.65989
to 0.65339. These results do not establish a stable gain. Test2 is a subset
of Test1, and both benchmarks were observed during development.

The structural branch also contains ESM2 sequence representations. Current
ablations therefore do not isolate a geometric causal contribution. The
controlled five-fold ablation record and decision are in
[`analysis/3d_contribution_20261106/controlled_ablation/RESULTS.md`](analysis/3d_contribution_20261106/controlled_ablation/RESULTS.md).
These are research diagnostics and do not change the public configuration.

## Installation

GHXTox requires Python 3.9 or later.

```bash
python -m pip install -e .
```

Optional dependencies are grouped by workflow:

```bash
python -m pip install -e ".[metrics,plm,esmfold,atom-graph]"
python -m pip install -e ".[dev]"
```

## Verification

Run the public test suite from the repository root:

```bash
python -m pytest -q
```

The test configuration intentionally excludes archived research snapshots and
their copied test suites.

## Data and checkpoints

The source repository does not distribute labeled datasets, processed
structure caches, language-model weights, or model checkpoints. With an
authorized local asset bundle, use the paths declared by
`configs/default_multidimensional_fusion.json`.

The expected FASTA convention is:

```text
>sample_id|label
SEQUENCE
```

where `label` is `1` for toxic and `0` for non-toxic. Test1 and Test2 are
retrospective development benchmarks; Test2 is an exact sequence-and-label
subset of Test1.

## Inference

For processed structural features and sequence records:

```bash
ghxtox-predict predict \
  --processed data/processed/test_set_1.pt \
  --sequence-records data/processed/test_set_1_sequence_records.pt \
  --output-csv results/test_set_1_predictions.csv \
  --output-metrics results/test_set_1_metrics.json \
  --device cuda
```

When calibrated probabilities already exist, apply the frozen fusion without
loading either neural network:

```bash
ghxtox-predict assemble \
  --cal-1d sequence_predictions.csv \
  --structure-csv structure_predictions.csv \
  --output-csv ghxtox_predictions.csv \
  --output-metrics ghxtox_metrics.json
```

The two probability files must contain aligned sample identifiers and labels.
Use probabilities produced by the checkpoint and calibration lineage declared
in the public configuration.

## Training entry points

The structural model can be trained with:

```bash
ghxtox-train \
  --train data/processed/training_set.pt \
  --config configs/default.json \
  --output-dir results/structural_submodel \
  --device cuda
```

The sequence expert exposes its command line interface through:

```bash
python -m ghxtox.lora_mamba_1d --help
```

Training requires external data, ProtT5 weights, structure caches, and a
compatible PyTorch/CUDA environment. Record the Python, PyTorch, Transformers,
tokenizer, checkpoint, and configuration versions or hashes for every reported
run.

## Repository boundaries

The public source tree contains model code, public configurations, tests, and
selected experiment documentation. Local datasets, checkpoints, generated
figures, paper manuscripts, review material, raw experiment dumps, and
third-party dependency snapshots are excluded from the submission copy.

The full working tree retains historical research material for internal
traceability. Those archives are not part of the public inference contract and
must not be used to claim an independent performance improvement.

## Citation

Use [`CITATION.cff`](CITATION.cff) when citing the software. The associated
paper link will be added when it is public.
