"""Validate the exact 60k triplets, content hashes, finite values and patient split."""
import argparse
import csv
import gzip
import hashlib
import json
import random
from collections import Counter
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODALITIES = ('ppg', 'ecg', 'abp')


def scan(data_root):
    maps = {}
    for modality in MODALITIES:
        folder = data_root / modality
        if not folder.is_dir():
            raise ValueError(f'Missing modality directory: {folder}')
        files = sorted(folder.glob('*.npy'))
        mapping = {}
        for path in files:
            parts = path.stem.rsplit('_', 2)
            if len(parts) != 3 or parts[2] != modality or not parts[1].isdigit():
                raise ValueError(f'Unexpected filename: {path.name}')
            patient = parts[0]
            if not patient.removeprefix('p').removeprefix('_').isdigit():
                raise ValueError(f'Unexpected patient identifier: {path.name}')
            mapping[path.stem.rsplit('_', 1)[0]] = path
        if len(files) != 60000 or len(mapping) != 60000:
            raise ValueError(f'{modality}: expected 60000 unique files; found {len(files)}')
        maps[modality] = mapping
    keys = sorted(maps['ppg'])
    if any(set(mapping) != set(keys) for mapping in maps.values()):
        raise ValueError('PPG, ECG and ABP identifiers do not match exactly.')
    return maps, keys


def expected_split(keys):
    counts = Counter(key.rsplit('_', 1)[0] for key in keys)
    patients = sorted(counts)
    random.Random(2026).shuffle(patients)
    assignments = {}
    train_n = val_n = 0
    for patient in patients:
        if train_n < 42000:
            split = 'train'; train_n += counts[patient]
        elif val_n < 9000:
            split = 'val'; val_n += counts[patient]
        else:
            split = 'test'
        assignments[patient] = split
    return counts, assignments


def validate(data_root, full=False):
    maps, keys = scan(data_root)
    counts, assignments = expected_split(keys)
    snapshot = json.loads((ROOT / 'data' / 'dataset_manifest.json').read_text(encoding='utf-8'))
    if len(counts) != snapshot['patients']:
        raise ValueError('Patient count differs from the curated snapshot.')
    actual_split = Counter(assignments[key.rsplit('_', 1)[0]] for key in keys)
    if dict(actual_split) != snapshot['segments_per_split']:
        raise ValueError(f'Patient split mismatch: {actual_split}')
    expected = {}
    if full:
        with gzip.open(ROOT / 'data' / 'files.sha256.csv.gz', 'rt', newline='', encoding='utf-8') as f:
            expected = {row['path']: row['sha256'] for row in csv.DictReader(f)}
        if len(expected) != 180000:
            raise ValueError('The content manifest must describe 180000 files.')
    checked = 0
    for modality in MODALITIES:
        selected = keys if full else [keys[0], keys[len(keys)//2], keys[-1]]
        for key in selected:
            path = maps[modality][key]
            raw = path.read_bytes()
            array = np.load(path, allow_pickle=False)
            if array.size != 250 or array.shape != (250,) or not np.isfinite(array).all():
                raise ValueError(f'Invalid shape or nonfinite values: {path}')
            if full:
                relative = f'{modality}/{path.name}'
                if hashlib.sha256(raw).hexdigest() != expected.get(relative):
                    raise ValueError(f'Content checksum mismatch: {relative}')
            checked += 1
    return {'matched_triplets': len(keys), 'patients': len(counts),
            'segments_per_split': dict(actual_split), 'files_checked': checked,
            'validation': 'full content checksum and signal scan' if full else 'structure and nine representative signals'}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=ROOT / 'data' / 'DATA')
    parser.add_argument('--full', action='store_true', help='Check all 180000 file hashes and signals.')
    args = parser.parse_args()
    print(json.dumps(validate(args.data_root.resolve(), args.full), indent=2))

