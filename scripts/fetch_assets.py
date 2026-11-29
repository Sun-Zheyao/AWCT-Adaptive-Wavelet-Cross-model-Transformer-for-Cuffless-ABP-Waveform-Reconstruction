"""Download checksummed release assets and safely unpack the exact data snapshot."""
import argparse
import hashlib
import json
import re
import shutil
import zipfile
import tempfile
import urllib.request
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def unpack(archive, destination):
    """Accept only regular DATA/{ppg,ecg,abp}/*.npy files, never links or traversal."""
    destination.mkdir(parents=True, exist_ok=True)
    if (destination/'DATA').exists():
        raise ValueError('DATA already exists. Use --asset checkpoint for weights only, or a fresh --data-dir.')
    with tempfile.TemporaryDirectory(prefix='awct-extract-', dir=destination) as temporary:
        stage = Path(temporary); count = 0; seen = set()
        with zipfile.ZipFile(archive) as zipped:
            for member in zipped.infolist():
                if member.is_dir():
                    continue
                name = member.filename
                parts = PurePosixPath(name).parts
                if name in {'DATA/manifest.csv','DATA/quality_summary.json','DATA/selected_segments_scores.csv'}:
                    continue
                if (((member.external_attr >> 16) & 0o170000) == 0o120000 or len(parts) != 3 or parts[0] != 'DATA'
                    or parts[1] not in {'ppg','ecg','abp'} or '\\' in name
                    or not re.fullmatch(r'p_?\d+_\d+_' + parts[1] + r'\.npy', parts[2])
                    or member.file_size > 8192 or name in seen):
                    raise ValueError(f'Unexpected archive member: {name}')
                seen.add(name)
                target = stage.joinpath(*parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                with zipped.open(member) as source, target.open('wb') as sink:
                    shutil.copyfileobj(source, sink)
                count += 1
        if count != 180000:
            raise ValueError(f'Expected 180000 signal files; found {count}')
        (stage/'DATA').rename(destination/'DATA')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--asset', choices=['all','dataset','checkpoint'], default='all')
    parser.add_argument('--data-dir', type=Path, default=ROOT/'data')
    parser.add_argument('--download-dir', type=Path, default=ROOT/'artifacts')
    args = parser.parse_args()
    manifest = json.loads((ROOT/'release_manifest.json').read_text(encoding='utf-8'))
    folder = args.download_dir.resolve(); folder.mkdir(parents=True, exist_ok=True)
    for item in manifest['assets']:
        kind = 'dataset' if item['name'].endswith('.zip') else 'checkpoint'
        if args.asset not in {'all', kind}:
            continue
        target = folder/item['name']
        if not target.is_file() or sha256(target) != item['sha256']:
            url = f'https://github.com/{manifest["repository"]}/releases/download/{manifest["tag"]}/{item["name"]}'
            partial = target.with_suffix(target.suffix+'.part')
            print(f'Downloading {item["name"]} ({item["bytes"]:,} bytes)', flush=True)
            with urllib.request.urlopen(url, timeout=60) as source, partial.open('wb') as sink:
                shutil.copyfileobj(source, sink)
            if partial.stat().st_size != item['bytes'] or sha256(partial) != item['sha256']:
                partial.unlink()
                raise ValueError(f'Checksum mismatch: {item["name"]}')
            partial.replace(target)
        print('SHA-256 verified:',item['name'],flush=True)
        if kind == 'dataset':
            unpack(target,args.data_dir.resolve())
            print('Data unpacked:',args.data_dir.resolve()/'DATA',flush=True)


if __name__ == '__main__':
    main()
