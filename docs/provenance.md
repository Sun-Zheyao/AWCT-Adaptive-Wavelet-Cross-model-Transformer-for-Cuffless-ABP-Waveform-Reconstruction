# Source provenance and implementation notes

The release includes precisely these source notebooks:

| Released path | Original source filename |
|:--|:--|
| `notebooks/01_main_experiment.ipynb` | `AAA-MainExp-AWCT60k_ORG.ipynb` |
| `notebooks/02_robustness_interpretability.ipynb` | `AAA-Robust&Inter.ipynb` |

Every source cell, including Markdown and comments, is preserved exactly. Cell outputs and execution counters are cleared; cell metadata is cleaned and the kernel metadata uses the portable `python3` name. `source_manifest.json` contains the original file hashes and one SHA-256 value per source cell. Run `python scripts/verify_sources.py` to check integrity and Python syntax. The original source machine was accessed read-only.

The source model class definitions are identical across both notebooks. The main notebook additionally instantiates the class and runs a shape check. The released checkpoint was checked using a strict state-dictionary load, rather than relying on the second notebook's permissive `strict=False` load.

## Portable execution

The runner creates separate notebook copies under the requested output root. Its default adaptations are limited to input/output paths, an explicit notebook `display` import and a CPU thread limit. The old experiment folder names map to `main/` and `robustness_interpretability/`; output filenames within them retain the source names for compatibility. On Windows, zero DataLoader workers are used by default. Optional smoke settings and the evaluation-only training skip are recorded explicitly.

The scientific model, loss, full-run optimizer settings, patient-split procedure, corruption functions and evaluation formulas are not changed. The supplied research notebooks themselves are never modified by the runner.

## Executable settings versus inherited text

Some historical comments and manuscript details differ from the executable code. The release documents actual behavior:

| Topic | Executable behavior |
|:--|:--|
| Dataset | 60,000 matched triplets of length 250; historical `50k` names remain in some output filenames |
| Split | 70/15/15 requested at the patient level; older comments/function names say 60/20/20 |
| Quality-check message | Checks `EXPECTED_LEN = 250`; a success message incorrectly says 375 |
| Early stopping | Patience 15 in code and checkpoint configuration; the manuscript's main-protocol table says 18 |
| Waveform headline metrics | Pearson r and R² use flattened test waveforms; per-window statistics are separate |
| Block dropout | Two blocks are sampled independently and may overlap; fractions describe nominal coverage |
| Sensitivity | Input perturbations and temporal input-gradient saliency; no separate hyperparameter sweep |

No source-cell edits were made to reconcile these differences. The prepared dataset is distributed as an exact snapshot; the supplied notebooks do not implement upstream data selection and denoising. This release therefore makes no claim that the original raw-record curation pipeline is reproduced by the two notebooks.
