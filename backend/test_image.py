import sys
import io
import os
import logging
from PIL import Image
import requests

# Add current directory to path so we can import local modules
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from models.model_manager import model_manager
from services.image_detector import image_detector

# Setup basic logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def test_image_detection():
    print("\n" + "="*50)
    print("AI IMAGE DETECTION TEST")
    print("="*50)

    # 1. Initialize models
    print("\n[1/3] Loading models...")
    model_manager.load_models()
    
    if not model_manager.image_model:
        print("[!] Error: Image model failed to load.")
        return

    ai_image_path = r"c:\Users\NITIN\OneDrive\Desktop\RIT\FYP\datasets\image\train\ai\ai_img_00000.jpg"
    real_image_path = r"c:\Users\NITIN\OneDrive\Desktop\RIT\FYP\datasets\image\train\real\000000000139.jpg"
    
    samples = [
        {
            "name": "AI Image (Dataset)",
            "path": ai_image_path
        },
        {
            "name": "Real Image (Dataset)",
            "path": real_image_path
        }
    ]

    print("\n[2/3] Running detection on samples...")
    for sample in samples:
        print(f"\n--- Testing: {sample['name']} ---")
        try:
            with open(sample['path'], "rb") as f:
                image_bytes = f.read()
            
            result = image_detector.analyze(image_bytes)
            
            print(f"VERDICT: {result['label']} ({result['ai_probability']*100:.2f}%)")
            print(f"EXPLANATION: {result['explanation']}")
            if result.get("gradcam_b64"):
                print(f"GRAD-CAM: [Generated, length={len(result['gradcam_b64'])}]")
                # Save it to a file
                import base64
                with open("test_heatmap.jpg", "wb") as f:
                    f.write(base64.b64decode(result['gradcam_b64']))
                print("--- Saved Grad-CAM heatmap to 'test_heatmap.jpg' ---")
            else:
                print("GRAD-CAM: [Not Generated]")
                
        except Exception as e:
            print(f"Error testing sample {sample['name']}: {e}")

    print("\n" + "="*50)
    print("TEST COMPLETE")
    print("="*50)

if __name__ == "__main__":
    test_image_detection()
