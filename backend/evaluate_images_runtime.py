import csv
import json
import os
import time
from pathlib import Path

from services.image_detector import image_detector


def main():
    """
    Runtime evaluation of the full image detection pipeline on a labeled benchmark set.

    Expects:
      - datasets/image/benchmark/ai   (AI-generated images, label=1)
      - datasets/image/benchmark/real (Human-created images, label=0)

    Outputs:
      - ml/evaluation/runtime_image_predictions.csv
      - ml/evaluation/runtime_image_metrics.json
    """
    from models.model_manager import model_manager
    model_manager.load_models()

    project_root = Path(__file__).resolve().parents[1]
    benchmark_root = project_root / "datasets" / "image" / "benchmark"
    ai_dir = benchmark_root / "ai"
    real_dir = benchmark_root / "real"

    extensions = ["*.jpg", "*.jpeg", "*.png", "*.webp", "*.JPG", "*.JPEG", "*.PNG", "*.WEBP"]
    ai_paths = []
    real_paths = []
    
    for ext in extensions:
        if ai_dir.exists():
            ai_paths.extend(ai_dir.glob(ext))
        if real_dir.exists():
            real_paths.extend(real_dir.glob(ext))
            
    ai_paths = sorted(list(set(ai_paths)))
    real_paths = sorted(list(set(real_paths)))

    # Set environment variable to disable ensemble on CPU for 5x speedup
    os.environ["DISABLE_ENSEMBLE"] = "true"

    # Support a sample limit for fast feedback. Default to 25 to run within ~1-2 minutes.
    # Set SAMPLE_LIMIT=0 to run the complete benchmark.
    sample_limit = int(os.getenv("SAMPLE_LIMIT", "25"))
    if sample_limit > 0:
        # Separate DALL-E 3 images to make sure they are included in the evaluation
        dalle3_paths = [p for p in ai_paths if "dalle3" in p.name.lower()]
        other_ai_paths = [p for p in ai_paths if "dalle3" not in p.name.lower()]
        
        # Take up to sample_limit of each
        ai_subset = other_ai_paths[:sample_limit] + dalle3_paths[:sample_limit]
        real_subset = real_paths[:sample_limit]
        
        print(f"SAMPLE_LIMIT={sample_limit}: Evaluating a balanced subset of {len(ai_subset)} AI (incl. {len(dalle3_paths[:sample_limit])} DALL-E 3) and {len(real_subset)} Real images.")
        ai_paths = ai_subset
        real_paths = real_subset

    if not ai_paths and not real_paths:
        print("No benchmark images found in datasets/image/benchmark/{ai,real}")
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
                res = image_detector.analyze(b)
                score = float(res.get("ai_probability", 0.5))
                label = res.get("label", "Uncertain")
                details = res.get("details", {})
                neural_score = details.get("neural_score")
                forensic_scores = details.get("forensic_scores", {})
                fusion_info = details.get("fusion_weights", {})
                domain = fusion_info.get("domain", details.get("domain"))
            except Exception as e:
                print(f"Error analyzing {p}: {e}")
                score = 0.5
                label = "Error"
                neural_score = None
                forensic_scores = {}
                fusion_info = {}
                domain = None

            y_true.append(true_label)
            y_scores.append(score)

            rows.append(
                {
                    "path": str(p),
                    "true_label": true_label,
                    "pred_score": score,
                    "pred_label": label,
                    "neural_score": neural_score,
                    "domain": domain,
                    "forensic_scores": json.dumps(forensic_scores),
                    "fusion_info": json.dumps(fusion_info),
                }
            )

    _eval_group(ai_paths, 1)
    _eval_group(real_paths, 0)

    end = time.time()
    print(f"Analyzed {len(y_true)} images in {end - start:.1f}s")

    if not y_true:
        print("No labeled samples evaluated.")
        return

    # Metrics
    from math import fabs  # noqa: F401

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

    print("Results:")
    print("Count:", len(y_true))
    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1:", round(f1, 4))
    print("AUC:", round(auc, 4))
    print(f"Confusion: TP={TP}, FP={FP}, TN={TN}, FN={FN}")

    # Write predictions CSV and metrics JSON
    eval_dir = project_root / "ml" / "evaluation"
    eval_dir.mkdir(parents=True, exist_ok=True)

    csv_path = eval_dir / "runtime_image_predictions.csv"
    json_path = eval_dir / "runtime_image_metrics.json"

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "path",
                "true_label",
                "pred_score",
                "pred_label",
                "neural_score",
                "domain",
                "forensic_scores",
                "fusion_info",
            ],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    metrics = {
        "count": len(y_true),
        "accuracy": accuracy,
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

