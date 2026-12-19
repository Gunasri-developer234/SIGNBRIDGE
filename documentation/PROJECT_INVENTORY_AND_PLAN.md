# SIGNBRIDGE Workspace Inventory and Implementation Plan

## Workspace facts

- Python 3.12.3 is installed in both the project `.venv` and system Python.
- `python` and `streamlit` resolved from the current shell point to `C:\Python`, not the project `.venv`.
- Project `.venv` has NumPy 1.26.4, PyArrow 18.1.0, Pandas 2.3.3, Streamlit 1.41.1, MediaPipe 0.10.21, OpenCV 4.10.0.84, and CPU PyTorch 2.15.0.
- System Python has NumPy 2.3.5, PyArrow 24.0.0, Pandas 3.0.2, and Streamlit 1.57.0; it does not have PyTorch or MediaPipe.
- Importing PyArrow 26 in `.venv` failed because that version expects NumPy 2 or newer. Pinning PyArrow 18.1.0 fixes the compatibility error while retaining NumPy 1.26.4 for MediaPipe. Pandas-to-PyArrow conversion and the Model Performance page both pass in the project environment.
- The shell's bare `python` and `streamlit` commands resolve to system Python, not `.venv`. Launch using `.\.venv\Scripts\python.exe -m streamlit run frontend\app.py`.

## Existing project assets

- Amrita SLR annotations: 978 video records, 49 normalized labels, 18â€“21 videos per class. Prior audit reports all 978 videos readable.
- Amrita filenames contain unverified signer candidates; these must not be used as verified signer identities.
- ISL-CSLRT annotations: 492 valid records and 101 English sentence classes.
- ISL-CSLRT prepared arrays: 32 frames Ã— 261 features; existing class-aware split has 296 train, 98 validation, and 98 test items.
- Existing model checkpoint is a 101-class ISL-CSLRT BiLSTM with 3.06% test accuracy. Existing feature-ablation results report 1.02% test accuracy.
- The current validation and test subsets have one example per represented class. The small number of training samples per class limits generalisation.
- Existing ISL-CSLRT feature preparation normalizes pose relative to shoulder midpoint/width and hands relative to the wrist. The prior video inference implementation emitted unnormalized coordinates; inference must share the training feature transform.
- The workspace contains preprocessing scripts, annotations, saved ISL-CSLRT models, audit reports, and prior experiment results.
- At initial inspection, `frontend/app.py` and Python source files under `backend/` were absent; the existing application modules have since been recreated. No Amrita-trained model or Amrita feature-sequence pipeline existed at that point.
- No Amrita signer-disjoint split is currently established. Results must be described as class-stratified/video-level evaluation unless reliable signer metadata is independently verified.

## Completed implementation and Amrita run

- The frontend and backend now use the project virtual environment, separate Amrita SLR from ISL-CSLRT, and provide six navigable research pages. Streamlit AppTest passed all six pages; the Model Performance page renders real saved reports and plots.
- Full Amrita preprocessing completed for all 978 videos, producing a finite `(978, 32, 261)` tensor. The video-level split contains 684 training, 147 validation, and 147 test videos across 49 classes.
- A compact GRU (selected epoch 39) was selected over a temporal-statistics baseline using validation accuracy/loss only. Validation accuracy: 70.07%; test accuracy: 68.03%; test macro precision: 68.95%; recall: 68.03%; F1: 65.86%. The majority-class test baseline is 2.04%.
- The held-out test video `0403(78).mp4` from class `bird` was also processed through the application predictor: predicted `bird`, with 100% of sampled frames containing detected landmarks. The displayed score of 88.64% is an uncalibrated softmax score; this single example is not an evaluation result.
- Artifacts are stored under `results/amrita_isolated/run_20261213_121656`; checkpoint `models/saved_models/amrita_isolated_20261213_121656.pth`. Existing ISL-CSLRT weights/results remain untouched.
- Four focused unit tests pass; all six Streamlit pages pass AppTest. A headless Matplotlib backend is set for dashboard chart rendering.

## Implementation plan

1. **Runtime and startup (complete):** pinned the incompatible dependency, use the project interpreter explicitly, created the Streamlit app, and tested all pages.
2. **Amrita isolated-sign model (initial run complete):** separate video-to-landmark preprocessing and CPU training pipeline with validation-based selection, class weighting, augmentation, early stopping, evaluation artifacts, and a versioned checkpoint. Further research and independent validation remain valuable.
3. **ISL-CSLRT research model (pipeline alignment complete):** retained its separate mapping/checkpoint, aligned inference preprocessing, and show its real low results and limitations.
4. **English-to-ISL (complete as retrieval):** exact annotated phrase lookup and local clip retrieval are retained; this is not unrestricted linguistic translation.
5. **Application design (implemented):** responsive research dashboard, separate task pages, saved-result-based performance views, research limitations, and dataset-separated architecture diagram.
6. **Integration and submission (partially complete):** targeted preprocessing/model/UI tests pass and actual evaluation artifacts are generated. Webcam capture, speech output, signer-independent evaluation, independent linguistic validation, and full demonstration packaging are not provided.

## Research guardrails

- Amrita SLR is used only for isolated sign recognition.
- ISL-CSLRT is used only for continuous sentence-level research.
- No labels or training samples are merged across datasets.
- Test metrics are not used to select models or tune thresholds.
- No signer-independent claim is made without a verified signer-disjoint evaluation.
