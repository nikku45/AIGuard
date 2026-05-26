## Runtime Evaluation Report — Image & Video Pipelines

### Image Benchmark (datasets/image/benchmark)

- **Samples evaluated**: 300 (150 AI, 150 real)
- **Pipeline:** Full end-to-end (ViT neural model + 6 forensic signals + adaptive fusion)

#### Metrics

| Metric | Value |
|--------|-------|
| Accuracy | 66.0% |
| Precision (AI class) | 72.2% |
| Recall (AI class) | 52.0% |
| F1 Score | 0.605 |
| AUC | 0.669 |

#### Confusion Matrix (AI = positive class)

|  | Predicted AI | Predicted Real/Uncertain |
|---|---|---|
| **Actual AI** | 78 (TP) | 72 (FN) |
| **Actual Real** | 30 (FP) | 120 (TN) |

#### Diagnosis

- **Precision is good (72.2%):** Low false positive rate means when the system flags something as AI, it's usually correct.
- **Recall is the bottleneck (52%):** The ViT model outputs uncertain/low scores for ~48% of AI images, especially photorealistic outputs from newer generators.
- **Fusion working as designed:** When neural_confidence > 0.8 (strong ViT signal), the fused output is nearly always correct. The guard-rail correctly caps forensic influence on confident neural predictions.
- **Forensic baseline effect:** The 6 forensic signals average ~0.30-0.37, which pulls uncertain fused scores below the 0.5 threshold.

### Video Benchmark (datasets/video/benchmark)

- **Samples evaluated**: 2 (1 AI, 1 real)
- **Accuracy**: 100.0%
- **Precision**: 100.0%
- **Recall**: 100.0%
- **F1**: 1.00
- **AUC**: 1.00

| TP | FP | TN | FN |
|----|----|----|-----|
| 1  | 0  | 1  | 0   |

> Small sample — functional validation only. Add more labeled clips to `datasets/video/benchmark/{ai,real}` for statistically meaningful results.

### Comparison: Offline vs. Runtime

| Metric | Offline (Training Validation) | Runtime (Benchmark) |
|--------|------|---------|
| Accuracy | 85.6% | 66.0% |
| Precision | 86.2% | 72.2% |
| Recall | 84.8% | 52.0% |
| AUC | 0.915 | 0.669 |

**Gap drivers:** Distribution shift (different AI generators), fusion dilution on uncertain neural scores, and conservative threshold tuning favoring precision over recall.

### Next Steps

1. **Fine-tune ViT** on diverse AI generators (Midjourney v5/v6, DALL-E 3, SDXL).
2. **Optimize threshold** using ROC curve from `runtime_image_predictions.csv`.
3. **Calibrate forensic scores** to center at 0.5 instead of ~0.32.
4. **Expand video benchmark** with real labeled AI/real clips.
