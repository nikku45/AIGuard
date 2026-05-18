import sys
import io
import os
import logging
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

# Add current directory to path so we can import local modules
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from models.model_manager import model_manager
from services.text_detector import text_detector

# Setup basic logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def test_text_detection():
    print("\n" + "="*50)
    print("AI TEXT DETECTION TEST")
    print("="*50)

    # 1. Initialize models
    print("\n[1/3] Loading models...")
    model_manager.load_models()
    
    if not model_manager.text_model:
        print("[!] Error: Text model failed to load. Check your internet connection or model name.")
        return


    # 2. Define test samples
    samples = [
        {
            "name": "Pure AI (Formal)",
            "text": "Artificial Intelligence is a branch of computer science that aims to create machines capable of performing tasks that typically require human intelligence. These tasks include pattern recognition, natural language processing, and complex decision-making. The rapid advancement of deep learning architectures has significantly enhanced the capabilities of autonomous systems in various industrial sectors."
        },
        {
            "name": "Pure Human (Informal)",
            "text": "man i am so tired today, i stayed up till 4am working on this code and it's still buggy as hell. i just want to grab a pizza and sleep for 12 hours straight. fyp is literally killing me lol."
        }
    ]


    # 3. Run detection
    print("\n[2/3] Running detection on samples...")
    for sample in samples:
        print(f"\n--- Testing: {sample['name']} ---")
        print(f"Text Snippet: {sample['text'][:70]}...")
        
        result = text_detector.analyze(sample['text'])
        
        print(f"VERDICT: {result['label']} ({result['ai_probability']*100:.2f}%)")
        print(f"EXPLANATION: {result['explanation']}")
        
        print("\nSIGNALS (Phase 1 Requirements):")
        print(f"  - Perplexity: {result['signals']['perplexity']} ({result['signals']['perplexity_label']})")
        print(f"  - Burstiness: {result['signals']['burstiness']} ({result['signals']['burstiness_label']})")
        
        print("\nSHAP FEATURES (First 5 tokens):")
        for feature in result['shap_features'][:5]:
            print(f"  - '{feature['token']}': {feature['score']:.4f}")
        print(f"  ... (Total {len(result['shap_features'])} tokens analyzed)")

    print("\n" + "="*50)
    print("TEST COMPLETE")
    print("="*50)

if __name__ == "__main__":
    test_text_detection()
