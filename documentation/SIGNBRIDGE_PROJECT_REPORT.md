# SIGNBRIDGE Project Report

## A Multimodal and Signer-Independent Framework for Bidirectional Indian Sign Language Translation

**Project name:** SIGNBRIDGE
**Document status:** Technical project report draft based on the current implementation and saved experiment artifacts

> **Scope and claim note:** The project title is retained as supplied. The current experiments do **not** establish signer-independent performance: the Amrita split is video-level, and signer identities are not verified. Results below must not be presented as signer-independent.

## Abstract

SIGNBRIDGE is a CPU-compatible research prototype for Indian Sign Language (ISL) video understanding and annotation-based English-to-sign example retrieval. It presents three separate workflows: isolated sign classification using Amrita SLR, sentence-classification research using ISL-CSLRT, and exact English phrase lookup in ISL-CSLRT annotations with associated glosses and local video clips. The datasets and label spaces are kept separate.

For Amrita SLR, 978 annotated videos from 49 classes were processed into normalized 32-frame sequences of 261 pose, hand, and detection features. A compact bidirectional GRU was selected over a temporal-statistics classifier using validation results. On the fixed class-stratified video split, the selected model obtained 70.07% validation accuracy and 68.03% held-out test accuracy, with 65.86% macro F1. This split is not signer-disjoint. The existing ISL-CSLRT sentence classifier achieved 3.06% test accuracy on its separate 98-sample test set; this low result is reported rather than hidden or combined with Amrita metrics.

The application provides a Streamlit research dashboard for local video analysis, exact phrase retrieval, model performance inspection, research context, and a visual system architecture. It is a prototype: its isolated-sign classifier is closed-set, softmax scores are uncalibrated, English-to-ISL is corpus retrieval rather than unrestricted translation, and independent linguistic validation has not been conducted.

**Keywords:** Indian Sign Language, computer vision, MediaPipe, isolated sign recognition, GRU, temporal landmarks, ISL-CSLRT, Amrita SLR

## 1. Introduction

### 1.1 Background

Sign languages communicate through coordinated hand shape and motion, body posture, and non-manual signals. Computer-vision systems can investigate how video features support sign recognition and can help make research prototypes easier to demonstrate. However, isolated sign classification, continuous sentence understanding, and natural-language translation are distinct problems and require different data, labels, and evaluation.

### 1.2 Problem statement

The project workspace contained separate sign-language datasets and research artifacts, but did not initially provide a consistent end-to-end application for video preprocessing, inference, evaluation display, and corpus-based text lookup. The existing ISL-CSLRT model also performed poorly, and its inference feature handling required alignment with training preprocessing. A separate Amrita SLR pipeline was therefore implemented and evaluated without mixing the two datasets.

### 1.3 Objectives

1. Build an accessible research interface for the available ISL workflows.
2. Recognize isolated Amrita SLR sign classes from video using a reproducible preprocessing and model pipeline.
3. Keep the ISL-CSLRT sentence-classification task and its label mapping separate from Amrita SLR.
4. Provide exact English-phrase lookup against existing ISL-CSLRT annotations, including glosses and available local clips.
5. Display measured evaluation results, model artifacts, and limitations transparently.

### 1.4 Scope

The Amrita model predicts one label from its known isolated-sign classes. The ISL-CSLRT model predicts one of its sentence classes and is a low-performing research baseline. The English-to-ISL page searches exact annotation matches; it does not generate ISL grammar. The current application is not a general-purpose continuous sign-language translator.

## 2. Datasets and task boundaries

| Dataset | Verified project inventory | Role in SIGNBRIDGE |
|---|---:|---|
| Amrita SLR | 978 annotated videos; 49 normalized labels; 18â€“21 videos per class | Isolated sign classification only |
| ISL-CSLRT | 492 valid annotations; 101 English sentence classes | Sentence-level classification research and corpus phrase/gloss/video lookup |

The datasets are not merged, and no labels or training examples are shared between their classification tasks.

### 2.1 Amrita SLR

Amrita SLR is used for isolated sign recognition. The current experiment uses a seeded, class-stratified **video-level** split of 684 training, 147 validation, and 147 test videos. Filename-derived signer candidates are not treated as verified signer identities. Consequently, this evaluation does not establish signer independence.

### 2.2 ISL-CSLRT

ISL-CSLRT is used for continuous sentence-level research. The existing prepared split contains 296 training, 98 validation, and 98 test items across 101 sentence classes. The validation and test subsets contain one example per represented class, limiting the strength of conclusions. The task is not combined with Amrita isolated-sign classification.

## 3. System architecture

```text
Amrita SLR videos
    â†’ frame sampling and normalization
    â†’ MediaPipe pose/hand features
    â†’ Amrita isolated-sign GRU
    â†’ English isolated-sign label

ISL-CSLRT videos
    â†’ frame sampling and normalization
    â†’ MediaPipe pose/hand features
    â†’ ISL-CSLRT BiLSTM sentence classifier
    â†’ sentence class / associated gloss research

English text
    â†’ exact valid annotation lookup
    â†’ annotated gloss sequence
    â†’ matching local ISL-CSLRT video clips
```

These are separate data paths. The sentence-classification path and annotation lookup may use the same corpus, but lookup does not use a generated translation model.

## 4. Methodology

### 4.1 Video preprocessing and feature representation

The shared video feature extractor samples at a target rate of 5 frames per second, with no more than 32 selected source frames. Frames are resized with aspect ratio preserved and padded to 256 Ã— 256 pixels. MediaPipe Holistic extracts pose and hand landmarks.

Each frame is represented by 261 values:

- **Pose:** 33 landmarks Ã— 4 values (x, y, z, visibility) = 132 features.
- **Left hand:** 21 landmarks Ã— 3 coordinates = 63 features.
- **Right hand:** 21 landmarks Ã— 3 coordinates = 63 features.
- **Detection indicators:** pose, left hand, and right hand = 3 features.

Pose coordinates are centered at the shoulder midpoint and scaled by shoulder width. Hand coordinates are represented relative to each hand's wrist. Missing or invalid landmark coordinates are zero-filled; the three detection indicators retain information about landmark availability. Sequences are resampled to 32 timesteps. The same extractor is used for Amrita training data and Amrita inference.

### 4.2 Amrita model candidates

Two lightweight candidates were compared:

1. **Bidirectional GRU:** one bidirectional GRU layer with 64 hidden units per direction. Mean and maximum temporal pooling are concatenated, followed by dropout and a linear 49-class output layer.
2. **Temporal-statistics classifier:** per-feature temporal mean, standard deviation, and average absolute frame-to-frame difference are concatenated and passed to a small feed-forward classifier.

Training uses AdamW with learning rate 0.001 and weight decay 0.001, class-weighted cross-entropy, gradient clipping, a validation-loss learning-rate scheduler, and early stopping. Landmark jitter is applied only to features whose corresponding detector flag is present. The experiment is configured for CPU-compatible execution. The random seed is 42.

The architecture is selected using validation accuracy, with validation loss as a tie-breaker. The held-out test set is evaluated only after selection; it is not used to choose the architecture.

### 4.3 ISL-CSLRT model and text lookup

The existing ISL-CSLRT checkpoint is a bidirectional LSTM sentence classifier with its original 101-class mapping. Its checkpoint and results were preserved. Inference uses the shared landmark feature pipeline with the historical JPEG quality-85 frame handling required by this path.

English phrase lookup lowercases and normalizes whitespace, then searches for an exact valid English sentence in the annotation file. When found, the application returns the recorded gloss and up to five matching local video paths. Unsupported text is reported; no gloss or sign is invented.

## 5. Implementation

### 5.1 Application features

The Streamlit application contains:

- **Home dashboard:** project overview, task cards, and verified dataset counts.
- **ISL to English:** local video upload, preview, model selection, prediction label, landmark coverage, softmax score, and session recognition history.
- **English to ISL:** exact phrase lookup, recorded gloss sequence, and sequential local clip playback controls.
- **Model performance:** saved metrics, training history charts, class-wise reports, and confusion matrices, with Amrita and ISL-CSLRT results shown separately.
- **About and research:** motivation, dataset roles, methodology, limitations, and future work.
- **System architecture:** visual representation of independent video and text-lookup paths.

Uploaded video is written to a temporary file for inference and removed in a `finally` block. Webcam video capture and text-to-speech are not implemented.

### 5.2 Software and environment

The verified project environment is Python 3.12.3 with NumPy 1.26.4, PyArrow 18.1.0, Pandas 2.3.3, Streamlit 1.41.1, MediaPipe 0.10.21, and CPU PyTorch 2.15.0. PyArrow 18.1.0 is pinned to fix the PyArrow/NumPy compatibility failure while retaining the NumPy version used with MediaPipe.

Use the project interpreter rather than relying on whichever `python` command is first on the system `PATH`:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run frontend\app.py
```

## 6. Experimental results

### 6.1 Amrita SLR

The full extraction produced 978 sequences of shape `(32, 261)` across 49 labels. The class-stratified video-level split contains 684 training, 147 validation, and 147 test videos.

| Candidate | Best validation epoch | Best validation accuracy | Selected |
|---|---:|---:|---|
| Bidirectional GRU | 39 | 70.07% | Yes |
| Temporal statistics | 24 | 40.14% | No |

Held-out test metrics for the selected GRU:

| Metric | Result |
|---|---:|
| Training accuracy at selected epoch | 83.33% |
| Validation accuracy | 70.07% |
| Test accuracy | **68.03%** |
| Test macro precision | 68.95% |
| Test macro recall | 68.03% |
| Test macro F1 | 65.86% |
| Test loss | 0.9923 |
| Majority-class test baseline | 2.04% |

No previous Amrita model result was available for a like-for-like before/after comparison. The ISL-CSLRT score below is a different task and must not be presented as that comparison.

### 6.2 ISL-CSLRT

The saved ISL-CSLRT sentence-classification model has **3.06% test accuracy (3 correct out of 98)**. The saved classification report shows 1.07% macro precision, 2.97% macro recall, and 1.55% macro F1; 98 classes have zero recall in this test evaluation. Existing feature-ablation results report 1.02% test accuracy. These low results are retained unchanged and indicate that the current model is not a reliable continuous translation system.

### 6.3 Inference smoke test

One held-out Amrita video annotated as `bird` was processed by the application predictor. It predicted `bird`, with pose or hand landmarks detected in 100% of sampled frames. The top-class softmax score was 88.64%. This score is **uncalibrated**, and a single correct example is not an accuracy estimate.

### 6.4 Result artifacts

The Amrita run directory contains the metrics JSON, class mapping, split metadata, architecture comparison, per-epoch histories, class-wise classification report, confusion-matrix CSV and image, and training-curves image:

- `results/amrita_isolated/run_20261213_121656/`
- `models/saved_models/amrita_isolated_20261213_121656.pth`
- `models/saved_models/amrita_isolated_latest.json`

## 7. Testing and verification

- Four focused unit tests passed for sequence resampling and exact/unsupported phrase lookup.
- Streamlit AppTest passed for all six pages.
- The Model Performance page rendered saved metrics, charts, reports, and confusion matrices.
- `pip check` reported no broken requirements.
- Pandas-to-PyArrow conversion succeeded with the pinned versions.
- The local Streamlit health endpoint returned `ok`.
- The held-out video inference smoke test loaded the Amrita checkpoint and produced finite feature-based inference output.

These checks verify application behavior and selected pipeline paths; they do not prove generalization to new signers, environments, or unrestricted language.

## 8. Limitations and responsible interpretation

1. **Signer independence:** signer IDs are not verified and the Amrita split is video-level. Do not claim signer-independent performance.
2. **Closed-set recognition:** the Amrita classifier always selects among its known classes; an unsupported sign may still receive a known-class label.
3. **Uncalibrated scores:** softmax outputs are not calibrated confidence estimates and must not be interpreted as probabilities of correctness.
4. **Sentence-level performance:** ISL-CSLRT results are very low, and the current checkpoint is not suitable to claim accurate continuous translation.
5. **Dataset size and split:** the ISL-CSLRT training examples per class are sparse, with only one validation and one test sample per represented class in the existing split.
6. **English-to-ISL scope:** phrase lookup is exact corpus retrieval, not unrestricted translation or generated ISL grammar.
7. **Linguistic validation:** mappings and outputs have not been independently validated by qualified ISL interpreters.
8. **Interaction features:** webcam video capture and text-to-speech are not currently available.
9. **Generalization:** the video-level results do not establish robustness to unseen signers, cameras, lighting, backgrounds, or signing conditions.

## 9. Future work

- Establish verified signer identities and conduct a signer-disjoint evaluation.
- Add repeated seeds or cross-validation where dataset size permits, while reserving a final test set.
- Collect more sentence-level data and improve ISL-CSLRT feature and sequence modeling.
- Evaluate additional lightweight temporal models using validation-only model selection.
- Investigate facial and other non-manual features where dataset quality and consent permit.
- Add open-set rejection and calibrate prediction scores using a separate validation procedure.
- Conduct interpreter-led linguistic evaluation before expanding English-to-ISL beyond corpus retrieval.
- Consider webcam capture, text-to-speech, and accessible interaction after reliability and privacy testing.
- Prepare an independently reproducible demonstration and review the project with the academic supervisor.

## 10. Reproduction commands

### Run the application

```powershell
.\.venv\Scripts\python.exe -m streamlit run frontend\app.py
```

### Run tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

### Recreate Amrita preprocessing and training from annotations

On a fresh output directory, run:

```powershell
.\.venv\Scripts\python.exe preprocessing\prepare_amrita_sequences.py
.\.venv\Scripts\python.exe models\training\train_amrita_isolated.py
```

The preprocessing script intentionally refuses to overwrite existing extraction outputs. In the current workspace, the full sequence data already exists, so training can be rerun directly using the second command; each completed training run writes a new checkpoint and results directory.

## 11. Main project files

- `frontend/app.py` â€” Streamlit pages, user interactions, performance dashboard, and architecture view.
- `frontend/components.py` â€” reusable visual styling and presentation components.
- `backend/video_features.py` â€” video sampling, landmark extraction, normalization, missing-landmark handling, and sequence resampling.
- `backend/models.py` â€” Amrita GRU, temporal-statistics baseline, and ISL-CSLRT BiLSTM.
- `backend/predictors.py` â€” checkpoint loading and separate video inference paths.
- `backend/text_to_sign.py` â€” exact corpus phrase lookup and clip resolution.
- `preprocessing/prepare_amrita_sequences.py` â€” Amrita-only sequence extraction.
- `models/training/train_amrita_isolated.py` â€” validation-based comparison and held-out evaluation.
- `tests/test_signbridge_core.py` â€” focused regression tests.
- `requirements.txt` â€” pinned Python dependencies.
- `README.md` â€” setup and short project instructions.

## 12. Conclusion

SIGNBRIDGE now has a working research dashboard, separate task-specific data paths, a reproducible Amrita isolated-sign feature pipeline, and a validation-selected lightweight GRU checkpoint. The Amrita model achieved 68.03% test accuracy on the current class-stratified video-level split. The distinct ISL-CSLRT sentence model remains weak at 3.06% test accuracy. These findings support presenting SIGNBRIDGE as a research prototype with measurable progress and clear limitationsâ€”not as a verified signer-independent or unrestricted bidirectional translation system.

## 13. Requested new-signer evaluation

A separate evaluation on new clips from trained Amrita labels has been requested. The required evaluation videos and manifest have not yet been provided, so the new-signer result is not measured. See the [new-signer evaluation report](./AMRITA_NEW_SIGNER_EVALUATION.md) for the existing reference metrics, required manifest fields, and fixed-checkpoint evaluation protocol.
