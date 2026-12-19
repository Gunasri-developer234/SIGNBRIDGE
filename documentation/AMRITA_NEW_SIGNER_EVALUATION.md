# Amrita SLR New-Signer Evaluation

**Status:** Awaiting evaluation videos and their annotation manifest
**Prepared:** 2026-12-13
**Model:** SIGNBRIDGE Amrita SLR bidirectional GRU, 49 trained labels
**Checkpoint:** `models/saved_models/amrita_isolated_20261213_121656.pth`

## Executive summary

A new-signer evaluation was requested using new video clips whose labels belong to the model's existing trained classes. No separate evaluation video folder or Amrita evaluation manifest with video paths, ground-truth labels, and signer IDs was supplied or found in the workspace. Therefore, **the requested new-signer test has not been run**, and no new-signer accuracy or comparison can yet be reported.

The user indicated that the intended evaluation signers are disjoint from training. That assertion cannot be checked against actual samples or signer IDs until the evaluation data and manifest are available. The projectâ€™s existing Amrita evaluation uses a class-stratified video-level split; it does not verify signer independence.

## What â€œnew wordsâ€ means for this test

The selected scope is **new video examples of labels the model was trained to recognize**. The Amrita model is a 49-class closed-set classifier. Its standard classification accuracy is meaningful only when the test labels are among those 49 classes. Truly unseen labels require a separate open-set/rejection evaluation; the current model always returns one of its known labels and does not have a validated unknown-sign detector.

## Existing reference result

These are the existing Amrita video-level results, not results from new signers:

| Evaluation | Samples | Accuracy | Macro precision | Macro recall | Macro F1 |
|---|---:|---:|---:|---:|---:|
| Existing Amrita held-out test split | 147 | 68.03% | 68.95% | 68.03% | 65.86% |

The model was selected using validation data only (70.07% validation accuracy). The majority-class test baseline was 2.04%. The split is video-level, not signer-disjoint; therefore, these metrics must not be described as new-signer performance.

The existing results and confusion matrix are saved in `results/amrita_isolated/run_20261213_121656/`. The trained checkpoint is separate from the ISL-CSLRT model. ISL-CSLRT results concern a different dataset and task and are not included in this Amrita comparison.

## Data needed to run the requested evaluation

Place the new video clips in a separate folder and provide a CSV manifest with these columns:

```csv
video_path,true_label,signer_id
videos/signer_01/sample_001.mp4,known_amrita_label,signer_01
```

Requirements:

1. `video_path` resolves to a readable video in the evaluation folder.
2. `true_label` exactly matches one of the model's 49 trained Amrita labels.
3. `signer_id` is a stable, verified identifier for each performer.
4. Every evaluation signer must be absent from the model's training videos. The signer-to-training exclusion must be supported by reliable records, not inferred from filenames.
5. Keep these videos out of training, preprocessing-derived training arrays, threshold tuning, and model selection. Use the fixed saved checkpoint for evaluation.
6. Preserve signer privacy; use pseudonymous IDs and do not include unnecessary personal information in the report.

For an interpretable comparison, evaluate the same known-label set and report the number of clips and unique signers per class. If the class composition differs from the original test split, report that explicitly; do not imply the difference in accuracy is solely caused by signer identity.

## Planned comparison once data is supplied

The fixed model will be run on each valid manifest video. The report will include:

- Number of videos evaluated, unique verified signers, and covered trained labels.
- Top-1 accuracy, macro precision, macro recall, and macro F1.
- Per-class support and recall, plus a confusion matrix.
- Landmark-detection coverage and extraction failures.
- A comparison against the existing 68.03% video-level reference, with split composition and signer-verification caveats.

The model will not be retrained or tuned on the new-signer evaluation set. Invalid paths, unsupported labels, duplicate records, missing signer IDs, and extraction errors will be reported rather than silently omitted from the denominator.

## Current conclusion

The existing model has a measured **68.03% accuracy on the existing Amrita video-level test set**. There is currently insufficient supplied data to measure accuracy on genuinely new signers. The new-signer accuracy remains **not measured**, not zero and not assumed to match the existing result.
