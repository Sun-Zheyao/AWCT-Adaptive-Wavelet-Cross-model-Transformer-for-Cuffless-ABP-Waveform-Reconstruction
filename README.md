# AWCT: Adaptive Wavelet Cross-model Transformer for Cuffless Arterial Blood Pressure Waveform Reconstruction

### Adaptive Wavelet Cross-modal Transformer for cuffless ABP reconstruction

**Synchronized PPG + ECG → continuous arterial blood pressure waveform**

![AWCT architecture](assets/architecture.svg)

AWCT learns a waveform-level translation from peripheral pulse morphology and cardiac electrical timing to arterial blood pressure (ABP). Its modality-specific adaptive wavelet banks preserve aligned representations across six scales. Temporal, bidirectional cross-modal and cross-scale attention coordinate those representations before gated fusion and waveform reconstruction.

This repository provides the **main experiment, controlled input robustness study, and model interpretability / input-gradient sensitivity analyses**. The two research notebooks retain every original source cell. Portable execution, data checks and environment specifications are supplied alongside them.

[中文说明](README.zh-CN.md) · [Reproduction guide](docs/reproduction.md) · [Method](docs/method.md) · [Data and attribution](data/README.md) · [Source provenance](docs/provenance.md)

## Quick start

Run commands from the repository root. Python **3.10.20** and PyTorch **2.4.1** match the original notebook environment.

```bash
conda env create -f environment.yml
conda activate awct-abp
python -m ipykernel install --sys-prefix --name python3 --display-name "Python 3 (AWCT)"
python scripts/fetch_assets.py
python scripts/verify_sources.py
python scripts/verify_data.py --full
```

The [v1.0.0 release](https://github.com/Sun-Zheyao/AWCT-Adaptive-Wavelet-Cross-model-Transformer-for-Cuffless-ABP-Waveform-Reconstruction/releases/tag/v1.0.0) contains the exact curated data snapshot and the trained main-model checkpoint. The downloader verifies SHA-256 before unpacking. **Already have the data?** Supply `--data-root /path/to/DATA`, whose children are `ppg/`, `ecg/` and `abp/`; download only the checkpoint with `python scripts/fetch_assets.py --asset checkpoint`.

### Evaluate the supplied checkpoint

```bash
python scripts/run_experiment.py evaluate --output-root runs/checkpoint
python scripts/run_experiment.py robustness --output-root runs/checkpoint
```

The first command rebuilds the original patient split and training-only ABP normalization, then evaluates the released checkpoint. The second reuses that run's checkpoint, test manifest and normalization for robustness and interpretability. It performs no retraining.

### Train from scratch

```bash
python scripts/run_experiment.py main --output-root runs/training
python scripts/run_experiment.py robustness --output-root runs/training
```

A CUDA-capable GPU is recommended for full training. For a CPU installation or a short integration check, see the [reproduction guide](docs/reproduction.md). Existing experiment output directories are protected against accidental overwrite.

## Data and protocol

| Item | Implementation |
|:--|:--|
| Curated dataset | 60,000 aligned PPG–ECG–ABP triplets; 1,102 patients |
| Segment | 250 samples at 125 Hz; 2 seconds |
| Input / target | PPG + ECG / ABP waveform |
| Patient split | 42,017 training / 9,011 validation / 8,972 test segments |
| Split patients | 772 training / 159 validation / 171 test patients; no overlap |
| Seed | 2026 |
| Normalization | Each PPG/ECG segment is z-scored; ABP mean and standard deviation use training data only |
| Main training | AdamW, learning rate 8e-6, weight decay 5e-3, batch size 256, at most 180 epochs, early-stopping patience 15 |
| Input robustness | Gaussian noise at 30/24/18/12/6/0 dB; nominal 10/20/30% two-block dropout; PPG, ECG or both |

The prepared 60k snapshot is the reproducibility starting point. Selection and denoising before this snapshot are outside these two notebooks. The original MIMIC-BP dataset has a different size and its own published patient split; use the curated snapshot and split distributed here for this experiment.

## Repository map

```text
notebooks/     Original source cells; execution output cleared
scripts/       Download, validation, model check and portable execution
assets/        Architecture diagram
data/          Dataset description, per-file checksums and patient split
artifacts/     Downloaded checkpoint and archive (ignored by Git)
docs/          Method, reproduction and provenance notes
runs/          Prepared/executed notebooks and experiment outputs (ignored)
```

The runner writes portable notebook copies under `runs/<run>/prepared/`; it does not edit the research notebooks. Default full-run architecture, objective and training settings are preserved. Every execution records its path adaptations and any explicitly requested smoke/worker settings. See [source provenance](docs/provenance.md) for differences between executable settings and inherited comments.

## License and attribution

Code is released under the [MIT license](LICENSE). The curated data remains under [ODbL 1.0](licenses/DATA_LICENSE.md), separately from the code. Please cite [MIMIC-BP on Harvard Dataverse](https://doi.org/10.7910/DVN/DBM1NF) and its [data descriptor](https://doi.org/10.1038/s41597-024-04041-1) when using the data. This is a retrospective research implementation; it has not been prospectively validated as a clinical monitoring device.
