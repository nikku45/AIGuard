import os
import cv2
import numpy as np
from pathlib import Path

def generate_video(dest_path, is_noise=False):
    print(f"Generating synthetic video to {dest_path}...")
    width, height = 640, 480
    fps = 30
    duration = 3  # seconds
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(str(dest_path), fourcc, fps, (width, height))
    
    for i in range(fps * duration):
        if is_noise:
            # Generate pure random noise (AI proxy for testing)
            frame = np.random.randint(0, 256, (height, width, 3), dtype=np.uint8)
        else:
            # Generate moving object (Real proxy for testing)
            frame = np.zeros((height, width, 3), dtype=np.uint8)
            frame[:] = (50, 50, 50)  # Dark gray background
            # Moving red circle
            center_x = int(width * (i / (fps * duration)))
            cv2.circle(frame, (center_x, height//2), 50, (0, 0, 255), -1)
            
        out.write(frame)
        
    out.release()
    print(f"Successfully generated {dest_path}")

def main():
    project_root = Path(__file__).resolve().parents[1]
    ai_dir = project_root / "datasets" / "video" / "benchmark" / "ai"
    real_dir = project_root / "datasets" / "video" / "benchmark" / "real"
    
    ai_dir.mkdir(parents=True, exist_ok=True)
    real_dir.mkdir(parents=True, exist_ok=True)
    
    real_vid_path = real_dir / "real_sample_1.mp4"
    generate_video(real_vid_path, is_noise=False)
        
    ai_vid_path = ai_dir / "ai_sample_1.mp4"
    generate_video(ai_vid_path, is_noise=True)

if __name__ == "__main__":
    main()

