"""
Text AI Detection Service

This module implements text-based AI content detection.
Integrates RoBERTa-base via ModelManager with a heuristic fallback.
"""

import re
import math
import logging
from collections import Counter
import numpy as np
import shap
from typing import Tuple, Dict, Any, List

logger = logging.getLogger(__name__)

class LinguisticAnalyzer:
    """
    Calculates advanced linguistic signals like Perplexity and Burstiness.
    """
    def __init__(self):
        self.tokenizer = None
        self.model = None

    def calculate_burstiness(self, text: str) -> float:
        """Standard deviation of sentence lengths."""
        sentences = [s.strip() for s in re.split(r'[.!?]+', text) if s.strip()]
        if len(sentences) < 2:
            return 0.0
        lengths = [len(s.split()) for s in sentences]
        return float(np.std(lengths))

    def calculate_perplexity(self, text: str) -> float:
        """
        Estimates perplexity using a character-level entropy fallback 
        until GPT-2 is fully integrated for faster inference.
        """
        if not text: return 0.0
        chars = list(text.lower())
        char_counts = Counter(chars)
        total_chars = len(chars)
        entropy = -sum((count/total_chars) * math.log2(count/total_chars) for count in char_counts.values())
        # Mapping entropy to a standard perplexity scale (heuristic)
        return round(math.pow(2, entropy) * 4.5, 2)

class TextDetector:
    """
    Analyzes text content to determine if it was AI-generated.
    """

    AI_PATTERNS = [
        r"\bin conclusion\b", r"\bfurthermore\b", r"\bmoreover\b",
        r"\bit is worth noting\b", r"\bin summary\b", r"\badditionally\b",
        r"\bconsequently\b", r"\bnevertheless\b", r"\bas an ai\b",
        r"\blanguage model\b", r"\bdelve\b", r"\btapestry\b",
        r"\blandscape of\b", r"\bin the realm of\b", r"\boverall\b",
    ]

    EXPLANATIONS = {
        "high_pattern": "High usage of formal transitional phrases commonly found in AI-generated text",
        "low_entropy": "Low linguistic entropy suggests predictable, template-like writing",
        "uniform_sentences": "Unusually uniform sentence lengths indicate machine-generated structure",
        "low_vocabulary": "Limited vocabulary diversity relative to text length",
        "high_entropy": "High linguistic entropy and natural variability suggest human authorship",
        "varied_sentences": "Natural variation in sentence structure and length",
        "rich_vocabulary": "Rich and diverse vocabulary usage",
        "mixed_signals": "Mixed signals detected — some features suggest AI, others suggest human writing",
    }

    def analyze(self, text: str) -> Dict[str, Any]:
        """Analyze text and return comprehensive detection data."""
        from models.model_manager import model_manager
        analyzer = LinguisticAnalyzer()
        
        # Calculate Signals
        perplexity = analyzer.calculate_perplexity(text)
        burstiness = analyzer.calculate_burstiness(text)
        
        if model_manager.text_model and model_manager.text_tokenizer:
            prob, label, expl = self._analyze_ml(text, model_manager)
        else:
            prob, label, expl = self._analyze_heuristic(text)

        # Build Response according to EDD Phase 1 Requirements
        return {
            "ai_probability": prob,
            "label": label,
            "explanation": expl,
            "signals": {
                "perplexity": perplexity,
                "burstiness": burstiness,
                "perplexity_label": "AI-like" if perplexity < 30.0 else "Human-like",
                "burstiness_label": "AI-like" if burstiness < 1.0 else "Human-like"
            },
            "shap_features": self._get_shap_explanations(text, model_manager)
        }


    def _get_shap_explanations(self, text: str, model_manager) -> List[Dict[str, Any]]:
        """
        Calculates token-level SHAP values for model interpretability.
        Returns a list of dicts: [{'token': str, 'score': float}, ...]
        """
        import torch
        if not model_manager.text_model or not model_manager.text_tokenizer:
            return []

        try:
            # SHAP works best with a pipeline-like wrapper
            def predict_func(texts):
                inputs = model_manager.text_tokenizer(
                    texts.tolist() if isinstance(texts, np.ndarray) else texts, 
                    return_tensors="pt", 
                    padding=True, 
                    truncation=True, 
                    max_length=768
                ).to(model_manager.device)
                with torch.no_grad():
                    outputs = model_manager.text_model(**inputs)
                    # Handle both 1-label (sigmoid) and 2-label (softmax) models
                    if model_manager.text_model.config.num_labels == 1:
                        return torch.sigmoid(outputs.logits).cpu().numpy()
                    else:
                        return torch.softmax(outputs.logits, dim=-1).cpu().numpy()


            # Using a basic explainer
            explainer = shap.Explainer(predict_func, model_manager.text_tokenizer)
            shap_values = explainer([text])
            
            # Extract tokens and scores
            tokens = shap_values.data[0]
            if model_manager.text_model.config.num_labels == 1:
                # Shape is likely (seq_len,) or (seq_len, 1)
                scores = shap_values.values[0]
                if len(scores.shape) > 1:
                    scores = scores.flatten()
            else:
                scores = shap_values.values[0][:, 1] # Index 1 for AI class

            return [
                {"token": str(tokens[i]), "score": float(scores[i])}
                for i in range(len(tokens))
            ]

        except Exception as e:
            logger.error(f"SHAP calculation failed: {e}")
            return []

    def _analyze_ml(self, text: str, model_manager) -> Tuple[float, str, str]:

        import torch
        inputs = model_manager.text_tokenizer(text, return_tensors="pt", truncation=True, max_length=768, padding="max_length").to(model_manager.device)
        with torch.no_grad():
            outputs = model_manager.text_model(**inputs)
            # For num_labels=1, use sigmoid
            if model_manager.text_model.config.num_labels == 1:
                ai_probability = torch.sigmoid(outputs.logits).item()
            else:
                probs = torch.softmax(outputs.logits, dim=-1)
                ai_probability = probs[0][1].item()


        label = "AI-generated" if ai_probability >= 0.7 else "Human-created"
        if ai_probability >= 0.7:
            explanation = "Text exhibits statistical patterns highly consistent with LLM outputs."
        elif ai_probability >= 0.4:
            explanation = "Mixed signals detected; some machine-like patterns observed."
        else:
            explanation = "Linguistic variance and structural patterns suggest human authorship."

        return round(ai_probability, 4), label, explanation

    def _analyze_heuristic(self, text: str) -> Tuple[float, str, str]:
        pattern_score = self._pattern_analysis(text)
        entropy_score = self._entropy_analysis(text)
        uniformity_score = self._sentence_uniformity(text)
        vocabulary_score = self._vocabulary_richness(text)

        weights = {"pattern": 0.30, "entropy": 0.30, "uniformity": 0.20, "vocabulary": 0.20}
        ai_probability = sum(s * weights[k] for k, s in [("pattern", pattern_score), ("entropy", entropy_score), ("uniformity", uniformity_score), ("vocabulary", vocabulary_score)])
        ai_probability = max(0.0, min(1.0, ai_probability))
        label = "AI-generated" if ai_probability >= 0.5 else "Human-created"
        explanation = self._generate_explanation(pattern_score, entropy_score, uniformity_score, vocabulary_score)

        return round(ai_probability, 4), label, explanation

    def _pattern_analysis(self, text: str) -> float:
        text_lower = text.lower()
        matches = sum(1 for pattern in self.AI_PATTERNS if re.search(pattern, text_lower))
        return min(matches / 5.0, 1.0)

    def _entropy_analysis(self, text: str) -> float:
        if not text: return 0.5
        freq = Counter(text.lower())
        total = len(text)
        entropy = -sum((count/total) * math.log2(count/total) for count in freq.values() if count > 0)
        if entropy < 3.5: return 0.8
        if entropy < 4.2: return 0.5
        return 0.2

    def _sentence_uniformity(self, text: str) -> float:
        sentences = [s.strip() for s in re.split(r'[.!?]+', text) if s.strip()]
        if len(sentences) < 3: return 0.5
        lengths = [len(s.split()) for s in sentences]
        mean_length = sum(lengths) / len(lengths)
        if mean_length == 0: return 0.5
        cv = (sum((l - mean_length)**2 for l in lengths) / len(lengths))**0.5 / mean_length
        return 0.8 if cv < 0.25 else (0.5 if cv < 0.5 else 0.2)

    def _vocabulary_richness(self, text: str) -> float:
        words = re.findall(r'\b\w+\b', text.lower())
        if len(words) < 10: return 0.5
        ttr = len(set(words)) / len(words)
        return 0.8 if ttr < 0.4 else (0.5 if ttr < 0.6 else 0.2)

    def _generate_explanation(self, p, e, u, v) -> str:
        scores = {"pattern": p, "entropy": e, "uniformity": u, "vocabulary": v}
        dominant = max(scores, key=scores.get)
        if scores[dominant] >= 0.7:
            return self.EXPLANATIONS.get(f"high_{dominant}", self.EXPLANATIONS.get(f"low_{dominant}", "AI-like patterns detected"))
        return self.EXPLANATIONS["mixed_signals"]

text_detector = TextDetector()
