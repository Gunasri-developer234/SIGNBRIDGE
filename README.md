# SIGNBRIDGE

**Bidirectional Indian Sign Language Translation System**

SIGNBRIDGE is an academic research prototype with separate pipelines for
Amrita SLR isolated sign recognition and ISL-CSLRT sentence-level research.
Its English-to-ISL page performs exact phrase retrieval from existing corpus
annotations; it is not unrestricted English-to-ISL translation.

## Environment and launch

Use the project interpreter explicitly so the terminal, Streamlit app, and
dependencies resolve to the same virtual environment:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run frontend\app.py
```

The NumPy/PyArrow versions are pinned to retain MediaPipe compatibility and
avoid the NumPy ABI error seen with PyArrow 26 and NumPy 1.26.

The workspace settings select `.venv` for VS Code/Cursor Python operations.
Always invoke Streamlit through that interpreter as shown above; the system
`streamlit` command may resolve to a different Python installation.

## Amrita isolated-sign workflow

```powershell
.\.venv\Scripts\python.exe preprocessing\prepare_amrita_sequences.py
.\.venv\Scripts\python.exe models\training\train_amrita_isolated.py
```

Preprocessing extracts one video at a time and stores normalized sequences under
`datasets/processed/amrita_isolated_sequences`. Training compares a compact GRU
with a temporal-statistics classifier using validation results. The test set is
evaluated only after model selection. Each run writes a new checkpoint and
results directory; existing checkpoints and reports are not overwritten.

The Amrita split is class-stratified at video level. Signer-independent
performance is not claimed because signer identities are not verified.

### Latest verified Amrita SLR run

The run in `results/amrita_isolated/run_20261213_121656` extracted all 978
videos into `(978, 32, 261)` sequences. A compact GRU was selected over a
temporal-statistics classifier using validation results only:

| Metric | Result |
| --- | ---: |
| Validation accuracy | 70.07% |
| Held-out test accuracy | 68.03% |
| Held-out macro precision | 68.95% |
| Held-out macro recall | 68.03% |
| Held-out macro F1 | 65.86% |
| Split | 684 train / 147 validation / 147 test |

These are video-level results on Amrita SLR, not signer-independent results.
The test set was not used for architecture selection. The checkpoint,
class mapping, classification report, confusion matrices, and training curves
are saved as separate run artifacts. The top-class softmax score is not
calibrated confidence.

## Existing ISL-CSLRT research baseline

Existing ISL-CSLRT arrays, BiLSTM checkpoints, and reports are preserved. The
saved sentence-classification model has 3.06% test accuracy; feature ablations
reported 1.02%. This dataset is not combined with Amrita SLR and the results are
not described as unrestricted continuous translation.

## Tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

See [the workspace inventory and implementation plan](documentation/PROJECT_INVENTORY_AND_PLAN.md)
for verified dataset counts, model limitations, and implementation details.
## Dataset Acknowledgements

This research project uses the following publicly available datasets:
1. **Amrita SLR â€“ Real Time ISL Dataset (2025)**
   Source: Mendeley Data
   DOI: 10.17632/dtg9s785v8.1

2. **ISL-CSLRT â€“ Indian Sign Language Dataset for Continuous Sign Language Translation and Recognition (2021)**
   Source: Mendeley Data
   DOI: 10.17632/kcmpdxky7p.1
   Licence: CC BY 4.0

The original dataset creators retain attribution for their respective datasets. SIGNBRIDGE is an independent academic research implementation and is not the original creator of these datasets.

Dataset recordings and private annotations are not included in this repository.
