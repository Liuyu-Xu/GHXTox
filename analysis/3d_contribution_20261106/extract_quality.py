"""Extract pLDDT summaries from frozen structure caches.

This audit is CPU-only and never runs model inference.  All input and output
locations are explicit CLI arguments so the result can be reproduced on a
different machine without editing the script.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ASSETS = ROOT / 'data' / 'processed'
DEFAULT_OUTPUT = Path(__file__).resolve().parent
DEFAULT_CASES = ROOT / 'analysis/six_seed_fusion_cys_20261106/cases.csv'
DEFAULT_AUDIT = ROOT / 'analysis/reviewer_response_20261102/chemical_free_candidate_20261106/audit.json'
EXPECTED_TRAIN_HASH = 'f8a6ddf7dd81198142ad8c30a0f7926de1967618b01720bd90cb483a45dfdb5b'


def cache_files(assets: Path) -> dict[str, Path]:
    """Return the expected cache files below ``assets``."""
    return {
        'training_oof': assets / 'train_chemical_sites_final_esm2_multisource_1_30_full2795.pt',
        'test1': assets / 'test1_chemical_sites_final_esm2.pt',
        'test2': assets / 'test2_chemical_sites_final_esm2.pt',
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Extract pLDDT summaries from frozen structure caches.'
    )
    parser.add_argument(
        '--assets',
        type=Path,
        default=DEFAULT_ASSETS,
        help='directory containing the three processed .pt cache files '
             f'(default: {DEFAULT_ASSETS})',
    )
    parser.add_argument('--cases', type=Path, default=DEFAULT_CASES)
    parser.add_argument('--prior-audit', type=Path, default=DEFAULT_AUDIT)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def _require_file(path: Path, description: str) -> Path:
    if not path.is_file():
        raise FileNotFoundError(f'{description} does not exist: {path}')
    return path


def _load_cases(path: Path) -> dict[tuple[str, str], dict[str, str]]:
    cases: dict[tuple[str, str], dict[str, str]] = {}
    with path.open(encoding='utf-8-sig', newline='') as handle:
        for row in csv.DictReader(handle):
            key = (row['split'], row['sample_id'])
            if key in cases:
                raise ValueError(f'duplicate case key: {key}')
            cases[key] = row
    return cases


def main() -> None:
    args = parse_args()
    assets = args.assets.expanduser().resolve()
    files = cache_files(assets)
    missing = [path for path in files.values() if not path.is_file()]
    if missing:
        names = '\n'.join(f'  - {path}' for path in missing)
        raise FileNotFoundError(
            'Structure cache input is incomplete. Provide --assets pointing to '
            f'the directory containing the required .pt files. Missing:\n{names}'
        )
    prior_audit_path = _require_file(args.prior_audit.expanduser().resolve(), 'Prior audit')
    cases_path = _require_file(args.cases.expanduser().resolve(), 'Cases CSV')
    prior_audit: dict[str, Any] = json.loads(prior_audit_path.read_text(encoding='utf-8'))
    cases = _load_cases(cases_path)
    output, provenance = [], {}
    for split, path in files.items():
        digest = sha(path)
        if split == 'training_oof':
            if digest != EXPECTED_TRAIN_HASH:
                raise ValueError('Training cache differs from the recorded 3D experiment hash.')
        else:
            expected = prior_audit['datasets'][split]['input_cache_sha256']
            if digest != expected:
                raise ValueError(f'{split} cache differs from the recorded deployment-evaluation hash.')
        payload = torch.load(path, map_location='cpu', weights_only=False)
        records = payload['records']
        expected_count = sum(key[0] == split for key in cases)
        if len(records) != expected_count:
            raise ValueError(f'{split} cache has {len(records)} records; expected {expected_count}.')
        seen = set()
        for record in records:
            key = (split, record['sample_id'])
            if key not in cases:
                raise ValueError(f'{split} cache contains unknown sample: {key[1]}')
            if key in seen:
                raise ValueError(f'{split} cache contains duplicate sample: {key[1]}')
            row = cases[key]
            if record['sequence'] != row['sequence'] or int(record['label']) != int(row['label']):
                raise ValueError(f'{split} cache identity mismatch for sample: {key[1]}')
            p = [float(x) for x in record['plddt'].flatten().tolist()]
            if not p or len(p) != len(row['sequence']) or not all(0 <= x <= 1 for x in p):
                raise ValueError(f'{split} pLDDT vector is invalid for sample: {key[1]}')
            output.append({'split': split, 'sample_id': key[1], 'mean_plddt': sum(p) / len(p),
                           'min_plddt': min(p), 'low_plddt_fraction': sum(x < .55 for x in p) / len(p),
                           'structure_source': record.get('structure_source', '')})
            seen.add(key)
        provenance[split] = {'path': str(path), 'sha256': digest, 'n': len(records),
                             'identity_checks': 'sample_id, sequence, original label',
                             'cache_hash_matches_prediction_run': True}
        del payload, records
    if len(output) != len(cases):
        raise ValueError(f'Extracted {len(output)} rows; expected {len(cases)}.')
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / 'quality.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)
    (output_dir / 'quality_provenance.json').write_text(json.dumps(provenance, indent=2), encoding='utf-8')
    print(json.dumps(provenance, indent=2))


if __name__ == '__main__':
    main()
