import csv
import json
import time
from pathlib import Path

from services.video_detector import video_detector


def main():
    """
    Runtime evaluation of the full video detection pipeline on a labeled benchmark set.

    Expects:
      - datasets/video/benchmark/ai   (AI-generated / manipulated videos, label=1)
      - datasets/video/benchmark/real (Human-created / authentic videos, label=0)

    Outputs (if any videos are present):
      - ml/evaluation/runtime_video_predictions.csv
      - ml/evaluation/runtime_video_metrics.json
    """
    from models.model_manager import model_manager
    model_manager.load_models()

    project_root = Path(__file__).resolve().parents[1]
    benchmark_root = project_root / "datasets" / "video" / "benchmark"
    ai_dir = benchmark_root / "ai"
    real_dir = benchmark_root / "real"

    exts = (".mp4", ".avi", ".mov", ".mkv", ".webm")
    ai_paths = [p for p in ai_dir.iterdir() if p.suffix.lower() in exts] if ai_dir.exists() else []
    real_paths = [p for p in real_dir.iterdir() if p.suffix.lower() in exts] if real_dir.exists() else []

    if not ai_paths and not real_paths:
        print("No benchmark videos found in datasets/video/benchmark/{ai,real}")
        print("Create folders and add labeled clips to evaluate the video pipeline.")
        return

    y_true = []
    y_scores = []
    rows = []

    start = time.time()

    def _eval_group(paths, true_label):
        for p in paths:
            try:
                with open(p, "rb") as f:
                    b = f.read()
                score, label, explanation, details = video_detector.analyze(b, filename=p.name)
                frame_results = details.get("frame_results", [])
                min_p = details.get("min_probability")
                max_p = details.get("max_probability")
                avg_p = details.get("avg_probability")
                frames_analyzed = details.get("frames_analyzed")
            except Exception as e:
                print(f"Error analyzing video {p}: {e}")
                score = 0.5
                label = "Uncertain"
                explanation = str(e)
                frame_results = []
                min_p = max_p = avg_p = None
                frames_analyzed = 0

            y_true.append(true_label)
            y_scores.append(score)

            rows.append(
                {
                    "path": str(p),
                    "true_label": true_label,
                    "pred_score": score,
                    "pred_label": label,
                    "frames_analyzed": frames_analyzed,
                    "min_frame_prob": min_p,
                    "max_frame_prob": max_p,
                    "avg_frame_prob": avg_p,
                    "frame_results": json.dumps(frame_results),
                    "explanation": explanation,
                }
            )

    _eval_group(ai_paths, 1)
    _eval_group(real_paths, 0)

    end = time.time()
    print(f"Analyzed {len(y_true)} videos in {end - start:.1f}s")

    if not y_true:
        print("No labeled videos evaluated.")
        return

    # Metrics
    threshold = 0.5
    preds = [1 if s >= threshold else 0 for s in y_scores]

    TP = sum(1 for t, p in zip(y_true, preds) if t == 1 and p == 1)
    TN = sum(1 for t, p in zip(y_true, preds) if t == 0 and p == 0)
    FP = sum(1 for t, p in zip(y_true, preds) if t == 0 and p == 1)
    FN = sum(1 for t, p in zip(y_true, preds) if t == 1 and p == 0)

    accuracy = (TP + TN) / len(y_true)
    precision = TP / (TP + FP) if (TP + FP) > 0 else 0.0
    recall = TP / (TP + FN) if (TP + FN) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    # AUC
    try:
        from sklearn.metrics import roc_auc_score

        auc = float(roc_auc_score(y_true, y_scores))
    except Exception:
        sorted_pairs = sorted(zip(y_scores, y_true))
        xs = []
        ys = []
        P = sum(y_true)
        N = len(y_true) - P
        tp = 0
        fp = 0
        for score, label in sorted_pairs:
            if label == 1:
                tp += 1
            else:
                fp += 1
            xs.append(fp / N if N > 0 else 0)
            ys.append(tp / P if P > 0 else 0)
        auc_val = 0.0
        for i in range(1, len(xs)):
            auc_val += (xs[i] - xs[i - 1]) * (ys[i] + ys[i - 1]) / 2
        auc = float(auc_val)

    print("Video Results:")
    print("Count:", len(y_true))
    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1:", round(f1, 4))
    print("AUC:", round(auc, 4))
    print(f"Confusion: TP={TP}, FP={FP}, TN={TN}, FN={FN}")

    eval_dir = project_root / "ml" / "evaluation"
    eval_dir.mkdir(parents=True, exist_ok=True)

    csv_path = eval_dir / "runtime_video_predictions.csv"
    json_path = eval_dir / "runtime_video_metrics.json"

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "path",
                "true_label",
                "pred_score",
                "pred_label",
                "frames_analyzed",
                "min_frame_prob",
                "max_frame_prob",
                "avg_frame_prob",
                "frame_results",
                "explanation",
            ],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    metrics = {
        "count": len(y_true),
        "Accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "auc": auc,
        "confusion_matrix": {"tp": TP, "fp": FP, "tn": TN, "fn": FN},
    }

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"Wrote predictions to {csv_path}")
    print(f"Wrote metrics to {json_path}")


if __name__ == "__main__":
    main()

