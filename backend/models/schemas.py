"""
Pydantic schemas for request/response validation.

These models ensure consistent API contracts and provide
automatic documentation in the Swagger UI.
"""

from pydantic import BaseModel, Field
from typing import Optional, List


class TextDetectionRequest(BaseModel):
    """Request schema for text-based AI content detection."""
    text: str = Field(
        ...,
        min_length=10,
        description="The text content to analyze for AI generation detection"
    )


class DetectionResponse(BaseModel):
    """
    Unified response schema for all detection endpoints.
    
    Attributes:
        type: The content type analyzed ('text', 'image', or 'video')
        ai_probability: Probability score between 0.0 and 1.0 indicating
                        likelihood of AI generation
        label: Human-readable classification label
        explanation: Detailed reasoning for the classification
        details: Optional additional metadata (e.g., per-frame results for video)
    """
    type: str = Field(..., description="Content type: 'text', 'image', or 'video'")
    ai_probability: float = Field(
        ..., ge=0.0, le=1.0,
        description="Probability that the content is AI-generated (0.0 to 1.0)"
    )
    label: str = Field(..., description="Classification label: 'AI-generated' or 'Human-created'")
    explanation: str = Field(..., description="Human-readable explanation of the detection result")
    signals: Optional[dict] = Field(
        None, 
        description="Linguistic signals like perplexity and burstiness (for text)"
    )
    shap_features: Optional[List[dict]] = Field(
        None,
        description="Token-level contribution scores for explainability (for text)"
    )
    gradcam_b64: Optional[str] = Field(
        None,
        description="Base64 encoded Grad-CAM heatmap overlay (for image)"
    )
    details: Optional[dict] = Field(
        None,
        description="Additional details (e.g., frame-by-frame analysis for video)"
    )


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    version: str
    models_loaded: dict
