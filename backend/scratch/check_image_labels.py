import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import logging
from models.model_manager import model_manager

logging.basicConfig(level=logging.INFO)

# Load the models
model_manager.load_models()

if model_manager.image_model:
    print("==================================================")
    print("IMAGE MODEL METADATA")
    print("==================================================")
    print("Config:", model_manager.image_model.config)
    print("id2label mapping:", getattr(model_manager.image_model.config, "id2label", None))
    print("==================================================")
else:
    print("Image model failed to load.")
