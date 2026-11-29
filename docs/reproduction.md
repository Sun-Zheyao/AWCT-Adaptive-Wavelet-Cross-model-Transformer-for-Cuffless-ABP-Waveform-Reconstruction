# Reproducing AWCT

## 1. Environment

The original `awctabp` notebook kernel was inspected directly. Its primary versions are fixed in `environment.yml` and `requirements.txt`: Python 3.10.20, PyTorch 2.4.1, NumPy 1.26.4, pandas 2.2.2, SciPy 1.11.4, scikit-learn 1.4.2, PyWavelets 1.6.0, matplotlib 3.8.4 and tqdm 4.66.4. The related transitive dependency versions are captured in `requirements-lock-linux.txt`; use it as a constraints file for the original Linux environment. Platform-only packages are not forced on other platforms. The source environment has a CUDA 12.1 build of PyTorch. NVIDIA RTX 4090 is the hardware described in the manuscript; GPU access was unavailable during packaging, so GPU training was not re-run.

Preferred NVIDIA/Linux setup, from the repository root:

```bash
conda env create -f environment.yml
conda activate awct-abp
python -m ipykernel install --sys-prefix --name python3 --display-name "Python 3 (AWCT)"
```

A standard virtual environment also works. Create it with Python 3.10, activate it, then install PyTorch separately before the remaining pinned dependencies:

```bash
python -m pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt -c requirements-lock-linux.txt
python -m ipykernel install --sys-prefix --name python3 --display-name "Python 3 (AWCT)"
```

For a CPU environment, substitute `https://download.pytorch.org/whl/cpu` for the CUDA index. These are the [official PyTorch previous-version installation sources](https://pytorch.org/get-started/previous-versions/). Windows notebook execution uses zero DataLoader workers by default to avoid multiprocessing/pickling problems; Linux retains the original four workers. An explicit `--num-workers 0` is available on either platform.

## 2. Exact dataset and checkpoint

```bash
python scripts/fetch_assets.py
python scripts/verify_sources.py
python scripts/verify_data.py --full
python scripts/check_model.py --checkpoint artifacts/awct60k-checkpoint.pt
```

The downloader checks archive/checkpoint hashes from `release_manifest.json`. `verify_data.py --full` checks all 180,000 signal-file SHA-256 values, shapes and finite values. Without `--full`, it checks file identities, patient split/counts and nine representative signals. Content checksums and the patient split are versioned with the code.

You can reuse an existing DATA directory without copying it:

```bash
python scripts/verify_data.py --data-root /path/to/DATA
python scripts/fetch_assets.py --asset checkpoint
python scripts/run_experiment.py evaluate --data-root /path/to/DATA --output-root runs/checkpoint
python scripts/run_experiment.py robustness --data-root /path/to/DATA --output-root runs/checkpoint
```

On Windows, quote the path, for example `--data-root "D:\research\DATA"`. The three modality folders must be direct children of DATA. A run's manifests contain resolved paths, so keep its data directory in place and use the same `--data-root` for the second stage. Download the supplied checkpoint only from this repository's release, or use your own trusted checkpoint: the preserved notebook uses `torch.load(..., weights_only=False)`.

## 3. Main experiment

Choose one starting point:

| Command | Behavior |
|:--|:--|
| `python scripts/run_experiment.py main --output-root runs/training` | Runs the original training, clean evaluation and plotting cells |
| `python scripts/run_experiment.py evaluate --output-root runs/checkpoint` | Runs the same preparation/evaluation, loads the released weight file and skips the training loop |

The data scan sorts matched identifiers. The original seeded patient assignment is rebuilt, ABP statistics are computed from training segments, and the untouched model/loss code is executed. The main run writes manifests, checkpoints, results, figures and training logs beneath `runs/<run>/main/`.

## 4. Robustness and interpretability

```bash
python scripts/run_experiment.py robustness --output-root runs/checkpoint
```

Use the output root created in step 3. The original second notebook reads the main checkpoint, test manifest and normalization. Its full protocol includes:

- Clean input reference and Gaussian noise at SNR 30, 24, 18, 12, 6 and 0 dB.
- Two-block dropout at nominal fractions 0.10, 0.20 and 0.30. Blocks can overlap, so realized masked coverage may be smaller than the nominal fraction.
- PPG-only, ECG-only and joint corruption, with fixed sample/condition-dependent seeds.
- Candidate wavelet weights, normalized modality/scale gates, error-stratified routing, noise-responsive routing, cross-modal attention/lag profiles and temporal input-gradient saliency.

ABP labels stay clean under input perturbations. The default aggregate interpretability subset is 2,048 test segments. Outputs are written beneath `runs/<run>/robustness_interpretability/`. This notebook performs input-gradient sensitivity analysis; it does not run a separate hyperparameter sweep.

## 5. Short integration check

```bash
python scripts/run_experiment.py main --smoke --device cpu --output-root runs/smoke
python scripts/run_experiment.py robustness --smoke --device cpu --output-root runs/smoke
```

Smoke mode uses two training/validation/test segments, one epoch, batch size two and zero workers. It executes the core main cells, the original robustness conditions and clean auxiliary collection; expensive plotting and attention/saliency figure cells are skipped. Its metrics are diagnostics, never research results. Full-data structural checks and nine representative signal checks still run; the full 180,000-file signal scan is skipped in smoke mode. Use a separate output root from a full experiment.

To inspect portable notebooks before execution, add `--prepare-only`. Open the generated notebook under `runs/<run>/prepared/` and use an AWCT environment kernel. The original notebooks retain their historical absolute paths for source fidelity; the CLI is the supported portable entry point.

## Outputs and numerical reproducibility

Each invocation saves an executed notebook and run settings under `prepared/`, including the mode, paths, adapted cell indices and completion/failure status. A failed notebook is retained for diagnosis. Existing experiment directories are not overwritten.

The original seed and training implementation are preserved. In particular, `cudnn.benchmark=True` is retained and strict deterministic kernels are not forced. CUDA kernels, GPU models and library versions can cause numerical differences. Restoring the released checkpoint enables a common model starting point; training from scratch is not guaranteed bitwise identical.

The model has 323,666 parameters and produces `[batch, 1, 250]` waveforms. SBP, DBP and MAP are the reconstructed segment's maximum, minimum and mean. In both notebooks, the headline waveform Pearson correlation and R² flatten all evaluated windows; per-window statistics are additionally used for ranking and interpretability. Do not relabel the headline values as averages of per-window statistics.

Very high-resolution figures in the original cells can require considerable RAM and disk space. CPU integration checks validate functionality; full training and robustness across the complete test set are substantially longer computations.
