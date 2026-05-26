from services.image_detector import ImageDetector

# Simple smoke tests for the adaptive fusion logic

img_det = ImageDetector()

# Case 1: Neural confident (0.9) and mixed forensics
scores = {'dct_frequency': 0.2, 'exif_metadata': 0.15, 'noise_uniformity': 0.2}
fused, info = img_det._adaptive_fusion(0.90, scores)
print('Case1 fused:', fused, 'info:', info)

# Case 2: Neural uncertain (0.52) and forensics agree AI (all high)
scores = {'dct_frequency': 0.85, 'color_statistics': 0.78, 'texture_complexity': 0.82}
fused, info = img_det._adaptive_fusion(0.52, scores)
print('Case2 fused:', fused, 'info:', info)

# Case 3: No neural model available
scores = {'dct_frequency': 0.6, 'compression_artifacts': 0.65}
fused, info = img_det._adaptive_fusion(None, scores)
print('Case3 fused:', fused, 'info:', info)

# Case 4: Domain-aware — AI art signals
scores = {'exif_metadata': 0.6, 'compression_artifacts': 0.7, 'color_statistics': 0.8, 'texture_complexity': 0.75}
fused, info = img_det._adaptive_fusion(0.55, scores, domain='ai_art')
print('Case4 fused (ai_art):', fused, 'info:', info)

# Case 5: Domain prediction via _predict_domain
from PIL import Image
img = Image.new('RGB', (512, 512), color=(255, 255, 255))
domain = img_det._predict_domain(scores, image=img)
print('Predicted domain (should be ai_art):', domain)
