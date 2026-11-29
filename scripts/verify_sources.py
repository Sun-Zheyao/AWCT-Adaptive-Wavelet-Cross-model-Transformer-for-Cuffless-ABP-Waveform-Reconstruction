"""Verify that every published notebook cell matches the source snapshot."""
import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def verify_sources(root=ROOT):
    manifest = json.loads((root / 'source_manifest.json').read_text(encoding='utf-8'))
    for relative, entry in manifest['notebooks'].items():
        notebook = json.loads((root / relative).read_text(encoding='utf-8'))
        hashes = []
        for index, cell in enumerate(notebook['cells']):
            source = ''.join(cell.get('source', []))
            hashes.append(hashlib.sha256(source.encode('utf-8')).hexdigest())
            if cell['cell_type'] == 'code':
                ast.parse(source, filename=f'{relative}:cell{index}')
        if hashes != entry['cell_source_sha256']:
            raise ValueError(f'Source-cell integrity mismatch: {relative}')
    return manifest


if __name__ == '__main__':
    verify_sources()
    print('PASS: all source cells match the archived source snapshot and parse as Python.')
