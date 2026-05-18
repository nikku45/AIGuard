"""
Image AI Detection Service

This module implements image-based AI content detection.
Integrates EfficientNet-B0 via ModelManager with a heuristic fallback.
"""

import io
import logging
import numpy as np
import base64
import cv2
from PIL import Image, ImageStat, ImageFilter
from typing import Tuple, Dict, Any, Optional

logger = logging.getLogger(__name__)

class ImageDetector:
    """
    Analyzes images to determine if they were AI-generated.
    """

    def analyze(self, image_bytes: bytes) -> Dict[str, Any]:
        """Analyze an image and return comprehensive detection data."""
        from models.model_manager import model_manager
        
        try:
            image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        except Exception as e:
            logger.error(f"Failed to open image: {e}")
            raise ValueError(f"Invalid image file: {e}")

        gradcam_b64 = None
        if model_manager.image_model and hasattr(model_manager, 'image_processor'):
            prob, label, expl = self._analyze_ml(image, model_manager)
            gradcam_b64 = self._generate_gradcam(image, model_manager)
        else:
            prob, label, expl = self._analyze_heuristic(image)

        return {
            "ai_probability": prob,
            "label": label,
            "explanation": expl,
            "gradcam_b64": gradcam_b64,
            "details": {}
        }


    def _analyze_ml(self, image: Image.Image, model_manager) -> Tuple[float, str, str]:
        import torch
        
        inputs = model_manager.image_processor(images=image, return_tensors="pt").to(model_manager.device)
        
        with torch.no_grad():
            outputs = model_manager.image_model(**inputs)
            probs = torch.softmax(outputs.logits, dim=1)
            ai_probability = probs[0][1].item() # Assuming label 1 is Deepfake/AI

        label = "AI-generated" if ai_probability >= 0.5 else "Human-created"
        if ai_probability >= 0.7:
            explanation = "Deep learning analysis detected micro-artifacts and frequency patterns common in generative AI."
        elif ai_probability >= 0.4:
            explanation = "Inconclusive results; some synthetic patterns observed but natural features persist."
        else:
            explanation = "Stochastic pixel noise and natural edge transitions suggest a real photograph."

        return round(ai_probability, 4), label, explanation

    def _generate_gradcam(self, image: Image.Image, model_manager) -> Optional[str]:
        """
        Generates an Attention-based heatmap for ViT models.
        This serves as a visual explanation of which patches the model focused on.
        """
        import torch
        import torch.nn.functional as F

        try:
            # Prepare image for model
            inputs = model_manager.image_processor(images=image, return_tensors="pt").to(model_manager.device)
            
            # Forward pass with attention output
            with torch.no_grad():
                outputs = model_manager.image_model(**inputs, output_attentions=True)
            
            if not hasattr(outputs, 'attentions') or not outputs.attentions:
                logger.warning("Model did not return attentions even with output_attentions=True")
                return None
            
            # For ViT, we extract the attention from the last layer
            # Shape: [batch, heads, seq_len, seq_len]
            last_layer_attn = outputs.attentions[-1]
            
            # Average across heads: [batch, seq_len, seq_len]
            attn_mean = last_layer_attn.mean(dim=1)
            
            # The first token is the CLS token. We want its attention to all other tokens.
            # Shape: [batch, seq_len - 1] (excluding the CLS token's attention to itself)
            cls_attn = attn_mean[0, 0, 1:]
            
            # Determine the grid size (usually 14x14 for 224x224 input)
            num_patches = cls_attn.shape[0]
            grid_size = int(np.sqrt(num_patches))
            
            if grid_size * grid_size != num_patches:
                logger.warning(f"Patch count {num_patches} is not a perfect square. Cannot reshape to grid.")
                return None

            # Reshape to grid: [grid_size, grid_size]
            heatmap = cls_attn.reshape(grid_size, grid_size).detach().cpu().numpy()
            
            # Normalize to [0, 1]
            heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-8)
            
            # Resize to original image size
            heatmap = cv2.resize(heatmap, (image.width, image.height))
            
            # Convert to 8-bit image for colormap
            heatmap_img = np.uint8(255 * heatmap)
            heatmap_color = cv2.applyColorMap(heatmap_img, cv2.COLORMAP_JET)
            
            # Convert original image to BGR for OpenCV
            img_bgr = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
            
            # Overlay heatmap on original image (60% image, 40% heatmap)
            overlay = cv2.addWeighted(img_bgr, 0.6, heatmap_color, 0.4, 0)
            
            # Encode to JPEG base64
            _, buffer = cv2.imencode('.jpg', overlay)
            b64_str = base64.b64encode(buffer).decode('utf-8')
            
            logger.info("Successfully generated Attention heatmap (Grad-CAM substitute for ViT)")
            return b64_str

        except Exception as e:
            import traceback
            logger.error(f"Visualization generation failed: {e}")
            logger.error(traceback.format_exc())
            return None


    def _analyze_heuristic(self, image: Image.Image) -> Tuple[float, str, str]:
        # Simplified heuristic fallback
        noise_score = self._noise_analysis(image)
        color_score = self._color_distribution(image)
        
        ai_probability = (noise_score * 0.6 + color_score * 0.4)
        label = "AI-generated" if ai_probability >= 0.5 else "Human-created"
        explanation = "Analysis based on heuristic noise and color distribution patterns."

        return round(ai_probability, 4), label, explanation

    def _noise_analysis(self, image: Image.Image) -> float:
        gray = image.convert("L")
        blurred = gray.filter(ImageFilter.GaussianBlur(radius=2))
        noise = np.array(gray, dtype=np.float32) - np.array(blurred, dtype=np.float32)
        noise_std = np.std(noise)
        return 0.8 if noise_std < 4 else (0.4 if noise_std < 10 else 0.2)

    def _color_distribution(self, image: Image.Image) -> float:
        stat = ImageStat.Stat(image)
        stddevs = stat.stddev
        avg_std = sum(stddevs) / 3
        return 0.7 if avg_std < 40 else 0.3

image_detector = ImageDetector()
