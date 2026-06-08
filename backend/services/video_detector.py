"""
Video AI Detection Service

This module implements video-based AI content detection by:
1. Extracting frames from the video (1 frame per second) using OpenCV
2. Running image detection on each extracted frame
3. Aggregating results across all frames

This provides a basic but functional video analysis pipeline
that can be enhanced with temporal consistency checks.
"""

import os
import cv2
import tempfile
import logging
import numpy as np
from typing import Tuple, List
from .image_detector import image_detector

logger = logging.getLogger(__name__)


class VideoDetector:
    """
    Analyzes videos by extracting frames and running image detection.
    
    Pipeline:
    1. Save uploaded video to a temporary file
    2. Open with OpenCV and extract 1 frame per second
    3. Run ImageDetector on each frame
    4. Aggregate probabilities (weighted average, favoring high-confidence frames)
    5. Return final result with per-frame details
    """

    # Maximum number of frames to analyze (to prevent excessive processing)
    MAX_FRAMES = 60

    def analyze(self, video_bytes: bytes, filename: str = "video.mp4") -> Tuple[float, str, str, dict]:
        """
        Analyze a video and return (ai_probability, label, explanation, details).
        
        Args:
            video_bytes: Raw bytes of the uploaded video
            filename: Original filename (used for extension detection)
            
        Returns:
            Tuple of (probability, label, explanation, details_dict)
        """
        logger.info(f"Analyzing video of size {len(video_bytes)} bytes")

        # Extract frames from video
        frames = self._extract_frames(video_bytes, filename)

        if not frames:
            logger.warning("No frames could be extracted from video")
            return 0.5, "Uncertain", "Could not extract frames from video for analysis", {
                "frames_analyzed": 0,
                "error": "Frame extraction failed"
            }

        logger.info(f"Extracted {len(frames)} frames for analysis")

        # Analyze each frame using the image detector
        frame_results = []
        for i, frame in enumerate(frames):
            try:
                # Convert numpy array (BGR from OpenCV) to bytes (JPEG)
                _, buffer = cv2.imencode('.jpg', frame)
                frame_bytes = buffer.tobytes()

                result = image_detector.analyze(frame_bytes)
                probability = result["ai_probability"]
                label = result["label"]
                
                frame_results.append({
                    "frame_number": i + 1,
                    "ai_probability": probability,
                    "label": label,
                })
                logger.debug(f"Frame {i+1}: probability={probability:.2f}")
            except Exception as e:
                logger.error(f"Error analyzing frame {i+1}: {e}")
                continue

        if not frame_results:
            return 0.5, "Uncertain", "Frame analysis failed", {
                "frames_analyzed": 0,
                "error": "All frame analyses failed"
            }

        # Aggregate results across frames
        probabilities = [r["ai_probability"] for r in frame_results]
        ai_probability = self._aggregate_probabilities(probabilities)

        label = "AI-generated" if ai_probability >= 0.5 else "Human-created"
        explanation = self._generate_explanation(probabilities, ai_probability)

        details = {
            "frames_analyzed": len(frame_results),
            "frame_results": frame_results,
            "min_probability": min(probabilities),
            "max_probability": max(probabilities),
            "avg_probability": round(sum(probabilities) / len(probabilities), 4),
        }

        logger.info(
            f"Video analysis complete: probability={ai_probability:.2f}, "
            f"label={label}, frames_analyzed={len(frame_results)}"
        )

        return round(ai_probability, 4), label, explanation, details

    def _extract_frames(self, video_bytes: bytes, filename: str) -> List[np.ndarray]:
        """
        Extract frames from video at 1 frame per second.
        
        Uses OpenCV to read the video and sample frames at regular intervals.
        """
        # Determine file extension
        ext = os.path.splitext(filename)[1] if '.' in filename else '.mp4'
        
        # Write to a temporary file (OpenCV needs a file path)
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
                tmp.write(video_bytes)
                tmp_path = tmp.name

            cap = cv2.VideoCapture(tmp_path)
            if not cap.isOpened():
                logger.error("OpenCV failed to open video file")
                return []

            fps = cap.get(cv2.CAP_PROP_FPS)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            duration = total_frames / fps if fps > 0 else 0

            logger.info(f"Video: {total_frames} frames, {fps:.1f} FPS, {duration:.1f}s duration")

            # Calculate frame interval with adaptive sampling:
            # - Short clips (< 10s): sample more densely (up to ~2 FPS)
            # - Longer clips: default to ~1 FPS but still respect MAX_FRAMES
            if fps <= 0:
                frame_interval = 1
            elif duration <= 10:
                frame_interval = max(1, int(fps / 2.0))
            else:
                frame_interval = max(1, int(fps))
            frames = []
            frame_idx = 0

            while cap.isOpened() and len(frames) < self.MAX_FRAMES:
                ret, frame = cap.read()
                if not ret:
                    break

                # Sample 1 frame per second
                if frame_idx % frame_interval == 0:
                    frames.append(frame)

                frame_idx += 1

            cap.release()
            return frames

        except Exception as e:
            logger.error(f"Error extracting frames: {e}")
            return []

        finally:
            # Clean up temp file
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

    def _aggregate_probabilities(self, probabilities: List[float]) -> float:
        """
        Aggregate per-frame probabilities into a single score.
        
        Uses a weighted approach that gives more weight to
        high-confidence predictions (both high AI and high human).
        """
        if not probabilities:
            return 0.5

        # Weighted average that emphasizes confident predictions
        weights = []
        for p in probabilities:
            # Distance from 0.5 (uncertainty) determines weight
            confidence = abs(p - 0.5) * 2  # 0 to 1
            weight = 0.5 + confidence * 0.5  # 0.5 to 1.0
            weights.append(weight)

        total_weight = sum(weights)
        weighted_avg = sum(p * w for p, w in zip(probabilities, weights)) / total_weight

        # Temporal consistency guard-rail:
        # Blend the weighted average with a simple majority-vote signal so that
        # a handful of spiky frames cannot dominate an otherwise natural video.
        n_frames = len(probabilities)
        ai_votes = sum(1 for p in probabilities if p >= 0.5)
        majority_fraction = ai_votes / n_frames if n_frames > 0 else 0.5

        fused = 0.7 * weighted_avg + 0.3 * majority_fraction
        return fused

    def _generate_explanation(self, probabilities: List[float], final_score: float) -> str:
        """Generate explanation based on frame analysis results."""
        n_frames = len(probabilities)
        ai_frames = sum(1 for p in probabilities if p >= 0.5)
        human_frames = n_frames - ai_frames

        consistency = np.std(probabilities)

        if final_score >= 0.7:
            base = f"Analysis of {n_frames} frames indicates AI-generated video content"
            if consistency < 0.1:
                return f"{base}. Consistent AI signatures detected across all frames."
            else:
                return f"{base}. {ai_frames}/{n_frames} frames show AI characteristics."
        elif final_score <= 0.3:
            base = f"Analysis of {n_frames} frames suggests authentic video content"
            if consistency < 0.1:
                return f"{base}. Consistent natural patterns across all frames."
            else:
                return f"{base}. {human_frames}/{n_frames} frames appear naturally captured."
        else:
            return (
                f"Mixed results across {n_frames} frames — "
                f"{ai_frames} suggest AI generation, {human_frames} appear natural. "
                f"Confidence is low; manual review recommended."
            )


# Singleton instance
video_detector = VideoDetector()
