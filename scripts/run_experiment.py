"""Run the original AWCT notebooks with explicit local input/output paths."""
import argparse
import json
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

from verify_sources import ROOT, verify_sources

NAMES = {'main': '01_main_experiment.ipynb', 'robustness': '02_robustness_interpretability.ipynb'}
LEGACY_ROOT = 'PROJECT_ROOT = Path("/root/autodl-tmp/AWCT_ABP")'
LEGACY_MAIN = 'AWCT_initial_new50k_E1E2'
LEGACY_ROBUST = 'AWCT_E4_robustness_E6_interpretability'
CHECKPOINT_NAME = 'best_awct_initial_new50k.pt'


def prepare_notebook(mode, data_root, output_root, *, smoke=False, num_workers=None, device='auto'):
    """Adapt I/O paths in an in-memory copy; source notebooks stay unchanged."""
    verify_sources()
    notebook_name = NAMES['robustness' if mode == 'robustness' else 'main']
    notebook = json.loads((ROOT / 'notebooks' / notebook_name).read_text(encoding='utf-8-sig'))
    changes = []
    for index, cell in enumerate(notebook['cells']):
        if cell['cell_type'] != 'code':
            continue
        source = ''.join(cell['source'])
        original = source
        source = source.replace(LEGACY_ROOT, f'PROJECT_ROOT = Path({str(output_root)!r})')
        source = source.replace('RAW_ROOT = PROJECT_ROOT / "DATA2" / "DATA"', f'RAW_ROOT = Path({str(data_root)!r})')
        source = source.replace(f'PROJECT_ROOT / "experiments" / "{LEGACY_MAIN}"', 'PROJECT_ROOT / "main"')
        source = source.replace(f'PROJECT_ROOT / "experiments" / "{LEGACY_ROBUST}"', 'PROJECT_ROOT / "robustness_interpretability"')
        overrides = []
        if num_workers is not None:
            overrides.append(f'CFG.num_workers = {num_workers}')
        if smoke:
            overrides += ['CFG.batch_size = 2', 'CFG.num_workers = 0', 'CFG.pin_memory = False', 'CFG.amp = False', 'CFG.max_test_samples = 2']
            if mode == 'robustness':
                overrides += ['CFG.max_interpret_samples = 2']
            else:
                overrides += ['CFG.max_train_samples = 2', 'CFG.max_val_samples = 2', 'CFG.epochs = 1']
        if overrides:
            source = source.replace('CFG = Config()', 'CFG = Config()\n' + '\n'.join(overrides))
        if mode == 'evaluate' and index == 10:
            source = '# Evaluation-only: load the supplied checkpoint in the original next cell.\nbest_ckpt_path = CKPT_DIR / ' + repr(CHECKPOINT_NAME)
        if smoke:
            keep = {1,2,4,5,6,7,8,9,10,11,12} if mode != 'robustness' else {1,2,3,4,5,6,7,9,11,15}
            if index not in keep:
                source = f'# Smoke check: original cell {index} is preserved in the source notebook and skipped here.'
        if source != original:
            changes.append(index)
        cell['source'] = source
        cell['outputs'] = []
        cell['execution_count'] = None
    bootstrap = ['import os', 'from IPython.display import display']
    if device == 'cpu':
        bootstrap.append('os.environ["CUDA_VISIBLE_DEVICES"] = "-1"')
    bootstrap += ['import torch', 'torch.set_num_threads(min(4, os.cpu_count() or 1))']
    notebook['cells'].insert(0, {'cell_type':'code', 'id':'awct-runtime-bootstrap', 'metadata':{}, 'execution_count':None,
                               'outputs':[], 'source':'\n'.join(bootstrap)})
    return notebook, {'source_notebook': 'notebooks/' + notebook_name, 'adapted_original_cell_indices': changes,
                      'adaptations': ['input/output paths', 'explicit display import', 'CPU thread limit'] +
                        (['one-epoch/two-sample smoke configuration; plots and full-signal scan skipped; launcher checks nine signals'] if smoke else []) +
                        (['skip training loop and load supplied checkpoint'] if mode == 'evaluate' else []) +
                        (['DataLoader worker override'] if num_workers is not None else [])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['main','evaluate','robustness'])
    parser.add_argument('--data-root', type=Path, default=ROOT/'data'/'DATA')
    parser.add_argument('--output-root', type=Path, default=ROOT/'runs'/'full')
    parser.add_argument('--checkpoint', type=Path, default=ROOT/'artifacts'/'awct60k-checkpoint.pt')
    parser.add_argument('--num-workers', type=int, default=0 if os.name == 'nt' else None)
    parser.add_argument('--device', choices=['auto','cpu'], default='auto')
    parser.add_argument('--smoke', action='store_true', help='Two-sample integration check; not a research result.')
    parser.add_argument('--prepare-only', action='store_true', help='Write a portable notebook without executing it.')
    parser.add_argument('--timeout', type=int, default=-1, help='Seconds per cell; -1 disables the timeout.')
    args = parser.parse_args()
    if args.num_workers is not None and args.num_workers < 0:
        parser.error('--num-workers must be nonnegative')
    data_root = args.data_root.resolve(); output_root = args.output_root.resolve()
    if args.smoke and output_root == (ROOT/'runs'/'full').resolve():
        output_root = ROOT/'runs'/'smoke'
    target = output_root / ('robustness_interpretability' if args.mode == 'robustness' else 'main')
    if target.exists() and not args.prepare_only:
        parser.error(f'Refusing to overwrite an existing experiment: {target}. Use a new --output-root.')
    if not args.prepare_only:
        from verify_data import validate
        print(json.dumps(validate(data_root), indent=2), flush=True)
        if args.mode == 'evaluate' and not args.checkpoint.is_file():
            parser.error('Checkpoint is missing. Run scripts/fetch_assets.py first or supply --checkpoint.')
        if args.mode == 'robustness':
            for relative in ['manifests/test_manifest.csv', 'results/normalization.json', 'checkpoints/'+CHECKPOINT_NAME]:
                if not (output_root/'main'/relative).is_file():
                    parser.error(f'Missing main output: {relative}. Run main or evaluate using this --output-root first.')
            provenance = json.loads((output_root/'prepared'/'main_run.json').read_text(encoding='utf-8'))
            if bool(provenance['smoke']) != bool(args.smoke):
                parser.error('Keep full and smoke outputs in separate output roots.')
            if Path(provenance['data_root']).resolve() != data_root:
                parser.error('Use the same --data-root as the main experiment so its manifests remain valid.')
    notebook, adaptations = prepare_notebook(args.mode, data_root, output_root, smoke=args.smoke,
                         num_workers=args.num_workers, device=args.device)
    prepared = output_root/'prepared'; prepared.mkdir(parents=True, exist_ok=True)
    notebook_path = prepared/(args.mode+'.ipynb')
    notebook_path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1)+'\n',encoding='utf-8')
    record = {'mode':args.mode, 'smoke':args.smoke, 'data_root':str(data_root), 'output_root':str(output_root),
              'created_utc':datetime.now(timezone.utc).isoformat(), 'status':'prepared', **adaptations}
    record_path = prepared/(('robustness' if args.mode=='robustness' else 'main')+'_run.json')
    record_path.write_text(json.dumps(record,indent=2)+'\n',encoding='utf-8')
    print(f'Prepared notebook: {notebook_path}',flush=True)
    if args.prepare_only:
        return
    if args.mode == 'evaluate':
        destination = output_root/'main'/'checkpoints'/CHECKPOINT_NAME
        destination.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(args.checkpoint, destination)
    import nbformat
    from nbclient import NotebookClient
    notebook = nbformat.read(notebook_path, as_version=4)
    client = NotebookClient(notebook, timeout=args.timeout, kernel_name='python3',
                            resources={'metadata':{'path':str(ROOT)}})
    record['status'] = 'running'; record_path.write_text(json.dumps(record,indent=2)+'\n',encoding='utf-8')
    try:
        client.execute()
        record['status'] = 'completed'
        print('Completed. Executed notebook and run provenance:',prepared,flush=True)
    except BaseException:
        record['status'] = 'failed'
        raise
    finally:
        nbformat.write(notebook, notebook_path)
        record_path.write_text(json.dumps(record,indent=2)+'\n',encoding='utf-8')


if __name__ == '__main__':
    main()
