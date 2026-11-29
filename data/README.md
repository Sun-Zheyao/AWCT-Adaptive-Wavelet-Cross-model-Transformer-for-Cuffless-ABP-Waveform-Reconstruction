# AWCT60k data snapshot

The release data contains **60,000 synchronized triplets** of PPG, ECG and ABP from **1,102 de-identified patients**, derived from [MIMIC-BP, Harvard Dataverse, version 2.2](https://doi.org/10.7910/DVN/DBM1NF). Each array contains 250 samples at 125 Hz (2 seconds). The source storage dtype is float64; the research Dataset classes cast signals to float32 at loading time.

```text
DATA/
  ppg/p_000188_028_ppg.npy
  ecg/p_000188_028_ecg.npy
  abp/p_000188_028_abp.npy
  ...
```

There are 60,000 files per modality and 180,000 signal files in total. Patient identity and window index must match across all three modalities. Do not substitute an 80k snapshot or the full upstream MIMIC-BP download.

| Split | Segments | Patients |
|:--|--:|--:|
| Training | 42,017 | 772 |
| Validation | 9,011 | 159 |
| Test | 8,972 | 171 |

`split.csv` records every segment's split and `patient_split.json` preserves the source patient assignment and summary. The original seeded procedure is also executable in the main notebook. `files.sha256.csv.gz` records every `.npy` file hash. Extra metadata files in an existing DATA folder are not model inputs and are ignored.

The prepared signals are the reproduction boundary. The data package preserves their bytes and does not rerun selection, filtering or denoising. Upstream MIMIC-BP contains 1,524 de-identified subjects and has its own split; this experiment uses the curated subset and patient split above.

## Attribution and licensing

The upstream [Dataverse record](https://doi.org/10.7910/DVN/DBM1NF) identifies **ODbL 1.0** as the data license. This curated/segmented database is offered under the same license; the repository's MIT code license does not replace the data license. See [the data license notice](../licenses/DATA_LICENSE.md).

Please credit the MIMIC-BP data creators (Samsung R&D Institute Brazil and collaborators) and cite both the dataset and its data descriptor:

- Samsung R&D Institute Brazil et al. *MIMIC-BP*, Harvard Dataverse, version 2.2 (2023). DOI: [10.7910/DVN/DBM1NF](https://doi.org/10.7910/DVN/DBM1NF).
- I. Sanches et al. *MIMIC-BP: A curated dataset for blood pressure estimation*. Scientific Data 11, 1233 (2024). DOI: [10.1038/s41597-024-04041-1](https://doi.org/10.1038/s41597-024-04041-1).

Retain this attribution and the ODbL notice when redistributing the data or an adapted database.
