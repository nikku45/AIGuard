import os
import json
import csv
import argparse
import matplotlib.pyplot as plt
from pathlib import Path

def visualize_timeline(csv_path, output_dir):
    if not os.path.exists(csv_path):
        print(f"Error: Could not find {csv_path}")
        return

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            path = row.get("path", "unknown")
            try:
                frame_results = json.loads(row.get("frame_results", "[]"))
            except:
                frame_results = []
            
            if not frame_results:
                continue
                
            true_label = row.get("true_label", "?")
            pred_score = float(row.get("pred_score", 0.0))
            
            # Plot
            plt.figure(figsize=(10, 4))
            plt.plot(frame_results, marker='o', linestyle='-', color='#e74c3c' if float(true_label)==1 else '#3498db')
            
            # Threshold line
            plt.axhline(y=0.5, color='r', linestyle='--', alpha=0.5, label='AI Threshold (0.5)')
            
            plt.title(f"Video AI Probability Timeline - {path}\nTrue: {'AI' if true_label=='1' else 'Real'}, Final Fused Score: {pred_score:.3f}")
            plt.xlabel("Sampled Frame Index")
            plt.ylabel("AI Probability")
            plt.ylim(0, 1.05)
            plt.grid(True, alpha=0.3)
            plt.legend()
            plt.tight_layout()
            
            base_name = Path(path).stem
            out_file = out_dir / f"{base_name}_timeline.png"
            plt.savefig(out_file, dpi=150)
            plt.close()
            print(f"Saved timeline plot to {out_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate timeline plots from video predictions.")
    parser.add_argument("--csv", type=str, default="../ml/evaluation/runtime_video_predictions.csv", help="Path to predictions CSV")
    parser.add_argument("--out", type=str, default="../ml/evaluation/plots", help="Output directory for plots")
    args = parser.parse_args()
    
    script_dir = Path(__file__).resolve().parent
    csv_abs = script_dir / args.csv
    out_abs = script_dir / args.out
    
    visualize_timeline(csv_abs, out_abs)
