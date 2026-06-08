"""Image AI Detection Service - v5 Pipeline (Multi-Generator)

Detects AI-generated images (Stable Diffusion, DALL-E 3/ChatGPT, Midjourney,
SDXL, Flux, etc.) using a multi-signal approach:

  1. PRIMARY: Swin Transformer classifier (Organika/sdxl-detector)
     Fine-tuned on modern generators including SDXL, DALL-E 3, and Midjourney v5+.
  2. SUPPLEMENTARY forensic signals (lightweight, no extra models):
     - DCT frequency analysis (spectral energy distribution)
     - EXIF metadata inspection (AI images rarely carry camera EXIF)
     - Noise uniformity analysis (AI images have unnaturally uniform noise)
     - Color statistics (HSV saturation, RGB correlation, color temperature)
     - Texture complexity (LBP histogram entropy, Gabor responses, fractal patterns)
     - Compression artifacts (JPEG/PNG/WebP format analysis)
  3. Adaptive weighted fusion: Signal-aware weighting based on confidence
  4. Swin attention heatmap for visual explainability
"""

import io
import logging
import math
import numpy as np
import base64
import cv2
from PIL import Image, ImageStat, ImageFilter
from PIL.ExifTags import TAGS
from typing import Tuple, Dict, Any, Optional

logger = logging.getLogger(__name__)


class ImageDetector:
    """
    Analyzes images to determine if they were AI-generated.
    Uses a primary neural model + lightweight forensic supplements.
    """

    # ------------------------------------------------------------
    #  PUBLIC API
    # ------------------------------------------------------------

    def analyze(self, image_bytes: bytes) -> Dict[str, Any]:
        """Analyze an image and return comprehensive detection data."""
        from models.model_manager import model_manager

        try:
            image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        except Exception as e:
            logger.error(f"Failed to open image: {e}")
            raise ValueError(f"Invalid image file: {e}")

        # ── Primary neural model (multi-crop ensemble) ────────
        gradcam_b64 = None
        if model_manager.image_model and hasattr(model_manager, 'image_processor'):
            neural_prob, neural_label, neural_expl = self._analyze_neural_ensemble(image, model_manager)
            gradcam_b64 = self._generate_attention_heatmap(image, model_manager)
        else:
            # Fallback: pure forensics if model failed to load
            neural_prob = None
            neural_label = None
            neural_expl = "Neural model unavailable; relying on forensic heuristics."

        # ── Supplementary forensic signals ────────────────────
        raw_forensic_scores = self._run_forensics(image, image_bytes)
        # Recalibrate forensic scores to center at 0.5 for neutral fusion
        forensic_scores = self._calibrate_forensic_scores(raw_forensic_scores)
        forensic_avg = sum(forensic_scores.values()) / max(len(forensic_scores), 1)

        # ── Domain classification + adaptive fusion ───────────
        domain = self._predict_domain(raw_forensic_scores, image)
        fused_prob, fusion_info = self._adaptive_fusion(neural_prob, forensic_scores, domain)
        fused_prob = round(max(0.01, min(0.99, fused_prob)), 4)

        # ── Label + explanation ───────────────────────────────
        label, explanation = self._classify(fused_prob, neural_prob, forensic_scores)

        details = {
            "ai_probability": fused_prob,
            "label": label,
            "explanation": explanation,
            "gradcam_b64": gradcam_b64,
            "details": {
                "neural_score": round(neural_prob, 4) if neural_prob is not None else None,
                "forensic_scores": {k: round(v, 4) for k, v in forensic_scores.items()},
                "forensic_average": round(forensic_avg, 4),
                "fusion_weights": fusion_info,
            }
        }

        return details

    # ------------------------------------------------------------
    #  PRIMARY: Neural model inference
    # ------------------------------------------------------------

    def _get_ai_index(self, model_manager) -> int:
        """Resolve the index of the AI/artificial class from the model's id2label mapping."""
        id2label = model_manager.image_model.config.id2label
        for idx, lbl in id2label.items():
            if lbl.lower() in ("artificial", "ai", "fake", "synthetic", "ai-generated", "ai_generated"):
                return int(idx)
        logger.warning(f"Could not identify AI label in id2label: {id2label}. Defaulting to index 1.")
        return 1

    def _infer_single_crop(self, image: Image.Image, model_manager) -> float:
        """Run the ViT on a single image crop and return the AI probability."""
        import torch
        inputs = model_manager.image_processor(images=image, return_tensors="pt").to(model_manager.device)
        with torch.no_grad():
            outputs = model_manager.image_model(**inputs)
            probs = torch.softmax(outputs.logits, dim=1)
        ai_idx = self._get_ai_index(model_manager)
        return probs[0][ai_idx].item()

    def _analyze_neural_ensemble(self, image: Image.Image, model_manager) -> Tuple[float, str, str]:
        """
        Run the primary AI-image detector with multi-crop ensemble.
        Uses 5 crops (center, top-left, top-right, bottom-left, bottom-right)
        to get a more robust prediction than a single center crop.
        """
        w, h = image.size
        crop_size = min(w, h)
        half = crop_size // 2

        # Define crop regions (center + 4 corners)
        cx, cy = w // 2, h // 2
        crops = [
            image,  # full image (will be resized by processor)
        ]

        # Only add corner crops if image is large enough and ensemble is not disabled
        if os.getenv("DISABLE_ENSEMBLE", "false").lower() == "true":
            pass
        elif w >= 224 and h >= 224:
            crop_dim = min(w, h, 448)  # crop size for corners
            cd2 = crop_dim // 2
            corners = [
                (0, 0, crop_dim, crop_dim),                    # top-left
                (max(0, w - crop_dim), 0, w, crop_dim),       # top-right
                (0, max(0, h - crop_dim), crop_dim, h),       # bottom-left
                (max(0, w - crop_dim), max(0, h - crop_dim), w, h),  # bottom-right
            ]
            for box in corners:
                try:
                    crops.append(image.crop(box))
                except Exception:
                    pass

        # Run inference on each crop
        scores = []
        for crop in crops:
            try:
                scores.append(self._infer_single_crop(crop, model_manager))
            except Exception as e:
                logger.warning(f"Crop inference failed: {e}")

        if not scores:
            return 0.5, "Uncertain", "Neural model inference failed on all crops."

        # Ensemble: use the mean of all crop scores
        ai_probability = float(np.mean(scores))

        logger.info(f"Neural ensemble prediction: AI probability = {ai_probability:.4f} | "
                    f"{len(scores)} crops, individual scores: {[f'{s:.3f}' for s in scores]}")

        if ai_probability >= 0.55:
            label = "AI-generated"
            explanation = "Neural classifier detected AI-generation signatures across multiple image regions."
        elif ai_probability >= 0.35:
            label = "Uncertain"
            explanation = "Neural classifier found mixed signals; forensic analysis may clarify."
        else:
            label = "Human-created"
            explanation = "Neural classifier indicates a natural, real photograph."

        return ai_probability, label, explanation

    def _analyze_neural(self, image: Image.Image, model_manager) -> Tuple[float, str, str]:
        """Legacy single-crop inference. Kept for backward compat; ensemble is preferred."""
        ai_probability = self._infer_single_crop(image, model_manager)
        id2label = model_manager.image_model.config.id2label
        logger.info(f"Neural model prediction: AI probability = {ai_probability:.4f} | Labels: {id2label}")

        if ai_probability >= 0.55:
            label = "AI-generated"
            explanation = "Neural classifier detected strong AI-generation signatures."
        elif ai_probability >= 0.35:
            label = "Uncertain"
            explanation = "Neural classifier found mixed signals; forensic analysis may clarify."
        else:
            label = "Human-created"
            explanation = "Neural classifier indicates a natural, real photograph."

        return ai_probability, label, explanation

    # ------------------------------------------------------------
    #  SUPPLEMENTARY: Forensic analysis signals
    # ------------------------------------------------------------

    def _run_forensics(self, image: Image.Image, image_bytes: bytes) -> Dict[str, float]:
        """Run all lightweight forensic checks and return per-signal AI probability."""
        scores = {}

        # Original signals (v2)
        try:
            scores["dct_frequency"] = self._dct_frequency_analysis(image)
        except Exception as e:
            logger.warning(f"DCT frequency analysis failed: {e}")

        try:
            scores["exif_metadata"] = self._exif_analysis(image_bytes)
        except Exception as e:
            logger.warning(f"EXIF analysis failed: {e}")

        try:
            scores["noise_uniformity"] = self._noise_uniformity_analysis(image)
        except Exception as e:
            logger.warning(f"Noise analysis failed: {e}")

        # New signals (v3) — Phase 1 enhancements
        try:
            scores["color_statistics"] = self._color_statistics_analysis(image)
        except Exception as e:
            logger.warning(f"Color statistics analysis failed: {e}")

        try:
            scores["texture_complexity"] = self._texture_complexity_analysis(image)
        except Exception as e:
            logger.warning(f"Texture complexity analysis failed: {e}")

        try:
            scores["compression_artifacts"] = self._compression_artifact_analysis(image_bytes, image)
        except Exception as e:
            logger.warning(f"Compression artifact analysis failed: {e}")

        return scores

    def _dct_frequency_analysis(self, image: Image.Image) -> float:
        """
        Analyze the DCT (Discrete Cosine Transform) frequency spectrum.

        AI-generated images tend to have:
        - Suppressed high-frequency energy (overly smooth textures)
        - Abnormal mid-to-high frequency ratio compared to natural photos

        Returns a probability [0, 1] that the image is AI-generated.
        """
        # Convert to grayscale numpy array
        gray = np.array(image.convert("L"), dtype=np.float32)

        # Resize to standard size for consistent analysis
        gray = cv2.resize(gray, (256, 256))

        # Apply 2D DCT
        dct = cv2.dct(gray)

        # Divide spectrum into low, mid, high frequency bands
        h, w = dct.shape
        total_energy = np.sum(np.abs(dct)) + 1e-10

        # Low frequency: top-left 25%
        low = np.sum(np.abs(dct[:h // 4, :w // 4]))
        # Mid frequency: between 25% and 60%
        mid = np.sum(np.abs(dct[:int(h * 0.6), :int(w * 0.6)])) - low
        # High frequency: remaining
        high = total_energy - low - mid

        # Ratios
        high_ratio = high / total_energy
        mid_ratio = mid / total_energy

        # AI images typically have very low high-frequency ratio (< 0.15)
        # and high low-frequency concentration
        # Natural photos typically have high_ratio > 0.20
        if high_ratio < 0.08:
            score = 0.85  # Very likely AI — almost no high-freq detail
        elif high_ratio < 0.15:
            score = 0.65  # Suspicious
        elif high_ratio < 0.22:
            score = 0.40  # Borderline
        else:
            score = 0.15  # Healthy high-freq content — likely real

        logger.debug(f"DCT analysis: low={low / total_energy:.3f}, mid={mid_ratio:.3f}, high={high_ratio:.3f} -> score={score:.2f}")
        return score

    def _exif_analysis(self, image_bytes: bytes) -> float:
        """
        Check EXIF metadata for camera/device information.

        Real photographs from cameras/phones contain rich EXIF data
        (Make, Model, FocalLength, GPS, DateTimeOriginal, etc.).
        AI-generated images have NO meaningful EXIF data.

        Returns a probability [0, 1] that the image is AI-generated.
        """
        try:
            img = Image.open(io.BytesIO(image_bytes))
            exif_data = img._getexif()
        except Exception:
            exif_data = None

        if exif_data is None:
            # No EXIF at all — moderately suspicious (could be screenshot, web image, or AI)
            return 0.55

        # Look for key camera tags
        camera_tags = {"Make", "Model", "FocalLength", "ExposureTime",
                       "ISOSpeedRatings", "DateTimeOriginal", "FNumber",
                       "GPSInfo", "LensModel", "Software"}

        found_tags = set()
        for tag_id, value in exif_data.items():
            tag_name = TAGS.get(tag_id, "")
            if tag_name in camera_tags and value:
                found_tags.add(tag_name)

        n_found = len(found_tags)

        if n_found >= 4:
            return 0.10  # Rich camera metadata -> very likely a real photo
        elif n_found >= 2:
            return 0.25  # Some metadata -> probably real
        elif n_found >= 1:
            return 0.45  # Minimal metadata — inconclusive
        else:
            return 0.55  # EXIF present but no camera tags — mildly suspicious

    def _noise_uniformity_analysis(self, image: Image.Image) -> float:
        """
        Analyze noise pattern uniformity across image patches.

        Real photographs have spatially varying sensor noise (higher in shadows,
        lower in highlights, varies by ISO). AI-generated images have unnaturally
        uniform noise distributions across the entire image.

        Returns a probability [0, 1] that the image is AI-generated.
        """
        gray = np.array(image.convert("L"), dtype=np.float32)

        # Resize to manageable size
        gray = cv2.resize(gray, (256, 256))

        # Extract noise residual (original - blurred)
        blurred = cv2.GaussianBlur(gray, (5, 5), 1.5)
        noise = gray - blurred

        # Split into 4x4 grid of patches
        patch_size = 64
        patch_stds = []
        for i in range(0, 256, patch_size):
            for j in range(0, 256, patch_size):
                patch = noise[i:i + patch_size, j:j + patch_size]
                patch_stds.append(np.std(patch))

        patch_stds = np.array(patch_stds)

        if len(patch_stds) < 2:
            return 0.50

        # Coefficient of variation of patch noise levels
        mean_std = np.mean(patch_stds)
        if mean_std < 1e-6:
            return 0.80  # Essentially zero noise everywhere -> likely AI

        cv = np.std(patch_stds) / mean_std  # Coefficient of variation

        # Real photos: high CV (noise varies a lot across patches)
        # AI images: low CV (noise is uniform)
        if cv < 0.10:
            score = 0.80  # Very uniform noise -> likely AI
        elif cv < 0.20:
            score = 0.60  # Moderately uniform
        elif cv < 0.35:
            score = 0.40  # Some variation — borderline
        else:
            score = 0.15  # High variation — natural noise pattern

        # Also check absolute noise level — AI images tend to be very clean
        global_noise_std = np.std(noise)
        if global_noise_std < 2.0:
            score = max(score, 0.70)  # Suspiciously clean image

        logger.debug(f"Noise analysis: CV={cv:.3f}, global_std={global_noise_std:.2f} -> score={score:.2f}")
        return score

    def _color_statistics_analysis(self, image: Image.Image) -> float:
        """
        Analyze color distribution and saturation uniformity.
        
        AI images often have: unnaturally uniform saturation, unusual RGB channel 
        correlations, and extreme color temperatures. Real photos have natural color 
        variation and independent RGB channels.
        
        Returns a probability [0, 1] that the image is AI-generated.
        """
        # Convert to HSV to analyze saturation
        hsv = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2HSV).astype(np.float32)
        saturation = hsv[:, :, 1]  # S channel
        
        # Analyze saturation entropy (uniformity)
        hist = cv2.calcHist([saturation.astype(np.uint8)], [0], None, [256], [0, 256])
        hist = hist.flatten() / hist.sum()
        saturation_entropy = -np.sum(hist * np.log(hist + 1e-7))  # Normalize: 0-8
        saturation_entropy = saturation_entropy / 8.0  # Normalize to [0, 1]
        
        # Low entropy (uniform saturation) -> likely AI
        if saturation_entropy < 0.3:
            saturation_score = 0.75  # Very uniform colors
        elif saturation_entropy < 0.5:
            saturation_score = 0.55  # Moderately uniform
        elif saturation_entropy < 0.7:
            saturation_score = 0.35  # Reasonable variation
        else:
            saturation_score = 0.15  # Natural high variation
        
        # Analyze RGB channel correlation (should be ~0.2-0.4 for real photos)
        rgb_array = np.array(image, dtype=np.float32)
        r, g, b = rgb_array[:, :, 0].flatten(), rgb_array[:, :, 1].flatten(), rgb_array[:, :, 2].flatten()
        corr_rg = np.corrcoef(r, g)[0, 1]
        corr_rb = np.corrcoef(r, b)[0, 1]
        corr_gb = np.corrcoef(g, b)[0, 1]
        avg_corr = np.mean([corr_rg, corr_rb, corr_gb])
        
        # High correlation -> likely AI (overcorrected white balance)
        if avg_corr > 0.75:
            correlation_score = 0.70
        elif avg_corr > 0.60:
            correlation_score = 0.50
        elif avg_corr < 0.05:
            correlation_score = 0.55  # Too independent (unusual)
        else:
            correlation_score = 0.20  # Natural correlation
        
        # Combine scores
        color_score = (saturation_score * 0.6 + correlation_score * 0.4)
        
        logger.debug(f"Color analysis: sat_entropy={saturation_entropy:.3f}->{saturation_score:.2f}, "
                     f"rgb_corr={avg_corr:.3f}->{correlation_score:.2f} -> final={color_score:.2f}")
        return color_score

    def _texture_complexity_analysis(self, image: Image.Image) -> float:
        """
        Analyze texture granularity and pattern complexity.
        
        AI images often have oversimplified textures and flat patterns, while real 
        photos have complex, fractal-like textures and balanced frequency responses.
        
        Returns a probability [0, 1] that the image is AI-generated.
        """
        gray = np.array(image.convert("L"), dtype=np.float32)
        gray = cv2.resize(gray, (256, 256))
        
        # Method 1: Local Binary Pattern (LBP) entropy
        # LBP captures texture complexity; low entropy -> simple textures -> likely AI
        lbp_entropy = 0.0
        lbp_score = 0.50
        try:
            from skimage.feature import local_binary_pattern
            lbp = local_binary_pattern(gray.astype(np.uint8), P=8, R=1, method='uniform')
            lbp_hist = np.bincount(lbp.astype(int).flatten(), minlength=59)
            lbp_hist = lbp_hist / (lbp_hist.sum() + 1e-9)
            lbp_entropy = -np.sum(lbp_hist * np.log(lbp_hist + 1e-7))  # Max ~4.0
            lbp_entropy = np.clip(lbp_entropy / 4.0, 0, 1)  # Normalize to [0, 1]

            if lbp_entropy < 0.4:
                lbp_score = 0.75  # Simple, uniform textures
            elif lbp_entropy < 0.6:
                lbp_score = 0.50
            else:
                lbp_score = 0.20  # Complex, natural textures
        except Exception:
            logger.warning("scikit-image not available or LBP failed; skipping LBP analysis")
            lbp_entropy = 0.0
            lbp_score = 0.50
        
        # Method 2: Laplacian variance (edge complexity)
        # High variance -> many edges -> complex texture
        laplacian = cv2.Laplacian(gray.astype(np.uint8), cv2.CV_64F)
        laplacian_var = laplacian.var()
        
        if laplacian_var < 100:
            edge_score = 0.70  # Few edges, flat image
        elif laplacian_var < 300:
            edge_score = 0.45
        elif laplacian_var < 800:
            edge_score = 0.25
        else:
            edge_score = 0.10  # Many edges, complex
        
        # Method 3: Gabor filter responses (frequency complexity)
        # Analyze response to different frequency/orientation filters
        gabor_responses = []
        for theta in [0, np.pi/4, np.pi/2, 3*np.pi/4]:
            for wavelength in [5, 10, 15]:
                kernel = cv2.getGaborKernel((21, 21), 3, theta, wavelength, 0.5, 0)
                response = cv2.filter2D(gray.astype(np.uint8), cv2.CV_32F, kernel)
                gabor_responses.append(response.var())
        
        gabor_variance = np.mean(gabor_responses)
        if gabor_variance < 50:
            gabor_score = 0.65
        elif gabor_variance < 200:
            gabor_score = 0.40
        else:
            gabor_score = 0.15
        
        # Combine all texture signals
        texture_score = (lbp_score * 0.4 + edge_score * 0.35 + gabor_score * 0.25)
        
        logger.debug(f"Texture analysis: lbp={lbp_entropy:.3f}->{lbp_score:.2f}, "
                     f"edge_var={laplacian_var:.1f}->{edge_score:.2f}, "
                     f"gabor={gabor_variance:.1f}->{gabor_score:.2f} -> final={texture_score:.2f}")
        return texture_score

    def _compression_artifact_analysis(self, image_bytes: bytes, image: Image.Image) -> float:
        """
        Detect JPEG compression remnants and file format signatures.
        
        AI images often have PNG format without visible DCT block boundaries, while
        real photos typically have JPEG format with visible block boundaries and rich
        metadata/header information.
        
        Returns a probability [0, 1] that the image is AI-generated.
        """
        # Detect file format from header
        file_signature = image_bytes[:4]
        is_jpeg = file_signature[:2] == b'\xff\xd8'
        is_png = file_signature[:4] == b'\x89PNG'
        is_webp = file_signature[:4] == b'RIFF' and image_bytes[8:12] == b'WEBP' if len(image_bytes) > 12 else False
        
        format_score = 0.50
        if is_jpeg:
            format_score = 0.15  # JPEG -> likely real photo
        elif is_png:
            format_score = 0.60  # PNG -> higher AI probability (common for AI generation)
        elif is_webp:
            format_score = 0.58  # WebP -> moderately suspicious (ChatGPT/DALL-E 3 often use WebP)
        
        # Analyze DCT block artifacts (present in real JPEGs)
        gray = np.array(image.convert("L"), dtype=np.float32)
        gray = cv2.resize(gray, (256, 256))
        
        # Look for 8x8 block boundaries (characteristic of JPEG compression)
        block_size = 8
        block_artifacts = 0
        
        for i in range(0, 256 - block_size, block_size):
            for j in range(0, 256 - block_size, block_size):
                # Compare variance at block boundary vs within block
                block = gray[i:i+block_size, j:j+block_size]
                block_var = np.var(block)
                
                # Look at discontinuity at boundaries
                if i + block_size < 256:
                    boundary_top = np.abs(np.mean(block[-2:, :]) - np.mean(gray[i+block_size:i+block_size+2, j:j+block_size]))
                    if boundary_top > 5:  # Significant discontinuity
                        block_artifacts += 1
        
        # High artifact count -> likely JPEG (real photo)
        artifact_ratio = block_artifacts / 256  # Normalize by number of blocks
        if artifact_ratio > 0.3:
            artifact_score = 0.15  # Many JPEG artifacts -> likely real
        elif artifact_ratio > 0.15:
            artifact_score = 0.35
        else:
            artifact_score = 0.65  # Few artifacts -> likely AI
        
        # Combine format and artifact scores
        compression_score = (format_score * 0.5 + artifact_score * 0.5)
        
        logger.debug(f"Compression analysis: format={'JPEG' if is_jpeg else ('PNG' if is_png else 'OTHER')}->{format_score:.2f}, "
                     f"artifacts={artifact_ratio:.3f}->{artifact_score:.2f} -> final={compression_score:.2f}")
        return compression_score

    # ------------------------------------------------------------
    #  SCORE CLASSIFICATION
    # ------------------------------------------------------------

    def _calibrate_forensic_scores(self, raw_scores: Dict[str, float]) -> Dict[str, float]:
        """Recalibrate raw forensic scores so they center around 0.5.

        The raw forensic signals are systematically biased low (averaging ~0.30-0.37),
        which causes fusion to drag uncertain neural predictions below the decision
        threshold. This calibration preserves the relative ordering but maps the
        effective range [0.10, 0.85] to approximately [0.15, 0.90] centered at 0.5.
        """
        if not raw_scores:
            return raw_scores

        calibrated = {}
        # Empirical mean of raw forensic scores across our benchmark
        raw_mean = 0.33
        # Shift and scale to center at 0.5
        for key, val in raw_scores.items():
            # Linear recalibration: shift the mean from ~0.33 to 0.50
            adjusted = 0.5 + (val - raw_mean) * 1.2
            calibrated[key] = float(np.clip(adjusted, 0.05, 0.95))

        return calibrated

    def _classify(self, fused_prob: float, neural_prob: Optional[float],
                  forensic_scores: Dict[str, float]) -> Tuple[str, str]:
        """Classify the fused score into a label + human-readable explanation."""

        # Build forensic summary
        forensic_parts = []
        for name, score in forensic_scores.items():
            if score >= 0.65:
                forensic_parts.append(f"{name.replace('_', ' ')} flagged as suspicious")
            elif score <= 0.35:
                forensic_parts.append(f"{name.replace('_', ' ')} appears natural")

        forensic_summary = ". ".join(forensic_parts) if forensic_parts else ""

        if fused_prob >= 0.65:
            label = "AI-generated"
            explanation = (
                "High confidence AI detection. "
                "The neural classifier and forensic analysis both indicate "
                "strong AI-generation signatures including synthetic texture patterns "
                "and frequency anomalies."
            )
        elif fused_prob >= 0.50:
            label = "AI-generated"
            explanation = (
                "Moderate confidence AI detection. "
                "Multiple signals suggest this image may be AI-generated, "
                "but some characteristics are consistent with real photographs."
            )
            if forensic_summary:
                explanation += f" Forensic detail: {forensic_summary}."
        elif fused_prob >= 0.35:
            label = "Uncertain"
            explanation = (
                "Inconclusive results. The image shows mixed signals — "
                "some AI-like patterns but also natural characteristics. "
                "Manual review is recommended."
            )
            if forensic_summary:
                explanation += f" Forensic detail: {forensic_summary}."
        else:
            label = "Human-created"
            explanation = (
                "Low AI probability. Natural pixel noise, frequency distribution, "
                "and structural patterns are consistent with a real photograph."
            )

        return label, explanation

    def _adaptive_fusion(self, neural_prob: Optional[float], forensic_scores: Dict[str, float], domain: Optional[str] = None) -> Tuple[float, Dict[str, Any]]:
        """Compute an adaptive fusion between neural and forensic signals.

        Enhanced strategy (v4):
        - Neural model is the primary signal; forensics only supplement when neural is uncertain.
        - Forensic scores are pre-calibrated to center at 0.5 before reaching this method.
        - Guard-rails prevent forensics from overriding confident neural predictions.

        Returns (fused_probability, diagnostics_dict)
        """
        # Prepare forensic list
        scores = np.array(list(forensic_scores.values()), dtype=np.float32) if forensic_scores else np.array([0.5], dtype=np.float32)
        forensic_avg = float(np.mean(scores))
        forensic_std = float(np.std(scores))

        # Neural confidence: map distance from 0.5 to [0,1]
        if neural_prob is None:
            neural_confidence = 0.0
        else:
            neural_confidence = min(1.0, max(0.0, abs(neural_prob - 0.5) * 2.0))

        # Forensic agreement: high when std is low
        agreement_scale = 0.30
        forensic_agreement = 1.0 - min(1.0, forensic_std / (agreement_scale + 1e-8))
        forensic_agreement = float(np.clip(forensic_agreement, 0.0, 1.0))

        # Base forensic weight — reduced from 0.15 to 0.10 to strengthen neural dominance
        base_forensic_weight = 0.10

        # Domain bias: reduced overall to prevent forensics from dominating
        domain_bias_map = {
            'photo': 0.03,
            'ai_art': 0.10,
            'screenshot': 0.15,
            'graphic': 0.18,
        }
        raw_domain_bias = float(domain_bias_map.get(domain, 0.0))
        domain_bias = raw_domain_bias * (1.0 - neural_confidence)

        # Delta weight: when neural is uncertain and forensics agree, add up to +0.30 weight
        # Reduced from 0.6 to 0.30 to prevent forensics from overwhelming the fused score
        delta = (1.0 - neural_confidence) * forensic_agreement * 0.30

        forensic_weight = base_forensic_weight + domain_bias + delta

        # Guard-rails: cap forensic weight based on neural confidence
        if neural_confidence >= 0.6:
            forensic_weight = min(forensic_weight, 0.15)  # Strong neural → minimal forensic
        elif neural_confidence >= 0.3:
            forensic_weight = min(forensic_weight, 0.30)  # Moderate neural → limited forensic
        else:
            forensic_weight = min(forensic_weight, 0.40)  # Weak neural → allow more forensic

        forensic_weight = float(np.clip(forensic_weight, 0.05, 0.40))
        neural_weight = float(np.clip(1.0 - forensic_weight, 0.60, 0.95))

        # If neural model absent, fall back to forensics
        if neural_prob is None:
            fused = forensic_avg
        else:
            fused = neural_prob * neural_weight + forensic_avg * forensic_weight

        diagnostics = {
            "neural_confidence": round(float(neural_confidence), 4),
            "forensic_agreement": round(float(forensic_agreement), 4),
            "forensic_std": round(float(forensic_std), 4),
            "forensic_avg": round(float(forensic_avg), 4),
            "neural_weight": round(float(neural_weight), 4),
            "forensic_weight": round(float(forensic_weight), 4),
        }

        return float(fused), diagnostics

    def _predict_domain(self, forensic_scores: Dict[str, float], image: Image.Image) -> str:
        """Lightweight domain classifier returning one of: photo, ai_art, screenshot, graphic.

        Uses simple heuristics based on EXIF presence, compression format, and
        forensic score patterns. This is intentionally lightweight and tuned
        to steer fusion weights, not for final domain labelling.
        """
        # Heuristic 1: EXIF metadata strongly implies `photo` if many camera tags
        exif_score = forensic_scores.get('exif_metadata', 0.5)
        compression_score = forensic_scores.get('compression_artifacts', 0.5)
        color_score = forensic_scores.get('color_statistics', 0.5)

        # Quick image metrics
        width, height = image.size
        aspect = width / max(1, height)

        # If EXIF indicates camera -> photo
        if exif_score < 0.2:
            return 'photo'

        # If compression favors PNG and color stats strongly uniform -> ai_art
        if compression_score > 0.55 and color_score > 0.6:
            return 'ai_art'

        # If extreme aspect ratios (e.g., screenshots / UI captures)
        if aspect > 2.5 or aspect < 0.4:
            return 'screenshot'

        # Otherwise, if color is extreme and low texture complexity => graphic
        texture = forensic_scores.get('texture_complexity', 0.5)
        if color_score > 0.7 and texture > 0.6:
            return 'graphic'

        return 'photo'

    # ------------------------------------------------------------
    # VISUAL EXPLANATION: ViT Attention Heatmap
    # ----------------------------------------------------------

    def _generate_attention_heatmap(self, image: Image.Image, model_manager) -> Optional[str]:
        """Generate an attention heatmap for ViT models.

        Returns a base64 PNG string of the heatmap or None on error.
        """
        import torch

        try:
            inputs = model_manager.image_processor(images=image, return_tensors="pt").to(model_manager.device)

            with torch.no_grad():
                outputs = model_manager.image_model(**inputs, output_attentions=True)

            if not hasattr(outputs, 'attentions') or not outputs.attentions:
                logger.warning("Model did not return attentions.")
                return None

            # Extract attention from the last transformer layer
            # Shape: [batch, heads, seq_len, seq_len]
            last_layer_attn = outputs.attentions[-1]

            # Average across attention heads: [batch, seq_len, seq_len]
            attn_mean = last_layer_attn.mean(dim=1)

            # Determine attention map based on architecture
            model_type = getattr(model_manager.image_model.config, "model_type", "").lower()
            if model_type == "swin":
                # Swin has no CLS token. Last stage attention is calculated locally.
                # Average attention across all query tokens to represent global attention weight.
                cls_attn = attn_mean[0].mean(dim=0)
            else:
                # Standard ViT with CLS token
                # CLS token attention to all image patches (exclude CLS->CLS)
                cls_attn = attn_mean[0, 0, 1:]

            # Determine grid size (e.g., 14×14 for 224×224 input with patch_size=16)
            num_patches = cls_attn.shape[0]
            grid_size = int(np.sqrt(num_patches))

            if grid_size * grid_size != num_patches:
                logger.warning(f"Patch count {num_patches} is not a perfect square.")
                return None

            # Reshape to spatial grid
            heatmap = cls_attn.reshape(grid_size, grid_size).detach().cpu().numpy()

            # Normalize to [0, 1]
            heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-8)

            # Resize to original image dimensions
            heatmap = cv2.resize(heatmap, (image.width, image.height))

            # Apply colormap
            heatmap_img = np.uint8(255 * heatmap)
            heatmap_color = cv2.applyColorMap(heatmap_img, cv2.COLORMAP_JET)

            # Overlay on original image (60% image, 40% heatmap)
            img_bgr = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
            overlay = cv2.addWeighted(img_bgr, 0.6, heatmap_color, 0.4, 0)

            # Encode to base64 JPEG
            _, buffer = cv2.imencode('.jpg', overlay)
            b64_str = base64.b64encode(buffer).decode('utf-8')

            logger.info("Successfully generated ViT attention heatmap.")
            return b64_str

        except Exception as e:
            import traceback
            logger.error(f"Attention heatmap generation failed: {e}")
            logger.error(traceback.format_exc())
            return None


# Singleton instance
image_detector = ImageDetector()
