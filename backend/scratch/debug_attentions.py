import sys
import os
import torch
from PIL import Image

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.model_manager import model_manager

def test_attentions():
    model_manager.load_models()
    image = Image.new('RGB', (224, 224))
    inputs = model_manager.image_processor(images=image, return_tensors="pt").to(model_manager.device)
    with torch.no_grad():
        outputs = model_manager.image_model(**inputs, output_attentions=True)
    
    print(f"Has attentions attribute: {hasattr(outputs, 'attentions')}")
    print(f"Value of attentions: {type(outputs.attentions) if hasattr(outputs, 'attentions') else 'N/A'}")
    if hasattr(outputs, 'attentions') and outputs.attentions is not None:
        print(f"Length of attentions: {len(outputs.attentions)}")
    else:
        print("attentions is None or empty")

if __name__ == "__main__":
    test_attentions()
