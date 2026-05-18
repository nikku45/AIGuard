"""
Detection API Routes

Handles all content detection endpoints:
- POST /detect-text   → Analyze text for AI generation
- POST /detect-imalyge  → Analyze image for AI generation
- POST /detect-video  → Analyze video for AI generation

Each endpoint validates input, delegates to the appropriate
detection service, and returns a standardized DetectionResponse.
"""

import logging
from fastapi import APIRouter, HTTPException, UploadFile, File, Depends
from sqlalchemy.orm import Session
from models.schemas import TextDetectionRequest, DetectionResponse
from services.text_detector import text_detector
from services.image_detector import image_detector
from services.video_detector import video_detector
from database import get_db
import crud

logger = logging.getLogger(__name__)

# Create a router with a common prefix and tag for API docs grouping
router = APIRouter(tags=["Detection"])

# Maximum file sizes (in bytes)
MAX_IMAGE_SIZE = 10 * 1024 * 1024   # 10 MB
MAX_VIDEO_SIZE = 50 * 1024 * 1024   # 50 MB

# Allowed MIME types
ALLOWED_IMAGE_TYPES = {"image/jpeg", "image/png", "image/webp", "image/gif", "image/bmp"}
ALLOWED_VIDEO_TYPES = {"video/mp4", "video/avi", "video/quicktime", "video/x-msvideo", "video/webm"}


@router.post("/detect-text", response_model=DetectionResponse)
async def detect_text(request: TextDetectionRequest, db: Session = Depends(get_db)):
    """
    Analyze text content for AI generation detection.
    
    Accepts a JSON body with a 'text' field containing the content
    to analyze. Returns probability score, label, and explanation.
    """
    logger.info(f"Received text detection request ({len(request.text)} chars)")

    try:
        result = text_detector.analyze(request.text)

        # Log to database
        try:
            crud.create_detection(
                db=db,
                modality="text",
                filename="text_input.txt",
                result_label=result["label"],
                confidence=result["ai_probability"],
                explanation=result["explanation"],
                perplexity=result["signals"]["perplexity"],
                burstiness=result["signals"]["burstiness"]
            )
        except Exception as db_err:
            logger.error(f"Failed to log text detection to database: {db_err}")

        return DetectionResponse(
            type="text",
            ai_probability=result["ai_probability"],
            label=result["label"],
            explanation=result["explanation"],
            signals=result["signals"],
            shap_features=result["shap_features"]
        )
    except Exception as e:
        logger.error(f"Text detection failed: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Text analysis failed: {str(e)}"
        )


@router.post("/detect-image", response_model=DetectionResponse)
async def detect_image(file: UploadFile = File(...), db: Session = Depends(get_db)):
    """
    Analyze an uploaded image for AI generation detection.
    
    Accepts a multipart form upload with an image file.
    Supports JPEG, PNG, WebP, GIF, and BMP formats.
    Maximum file size: 10 MB.
    """
    logger.info(f"Received image detection request: {file.filename}, type={file.content_type}")

    # Validate file type
    if file.content_type and file.content_type not in ALLOWED_IMAGE_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported image format: {file.content_type}. "
                   f"Allowed: {', '.join(ALLOWED_IMAGE_TYPES)}"
        )

    try:
        # Read file content
        content = await file.read()

        # Validate file size
        if len(content) > MAX_IMAGE_SIZE:
            raise HTTPException(
                status_code=400,
                detail=f"Image too large ({len(content) / 1024 / 1024:.1f} MB). "
                       f"Maximum size: {MAX_IMAGE_SIZE / 1024 / 1024:.0f} MB"
            )

        if len(content) == 0:
            raise HTTPException(status_code=400, detail="Uploaded file is empty")

        result = image_detector.analyze(content)

        # Log to database
        try:
            crud.create_detection(
                db=db,
                modality="image",
                filename=file.filename or "image.png",
                result_label=result["label"],
                confidence=result["ai_probability"],
                explanation=result["explanation"]
            )
        except Exception as db_err:
            logger.error(f"Failed to log image detection to database: {db_err}")

        return DetectionResponse(
            type="image",
            ai_probability=result["ai_probability"],
            label=result["label"],
            explanation=result["explanation"],
            gradcam_b64=result.get("gradcam_b64")
        )
    except HTTPException:
        raise
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Image detection failed: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Image analysis failed: {str(e)}"
        )


@router.post("/detect-video", response_model=DetectionResponse)
async def detect_video(file: UploadFile = File(...), db: Session = Depends(get_db)):
    """
    Analyze an uploaded video for AI generation detection.
    
    Extracts frames at 1 FPS, runs image detection on each frame,
    and aggregates results. Supports MP4, AVI, MOV, and WebM.
    Maximum file size: 50 MB.
    """
    logger.info(f"Received video detection request: {file.filename}, type={file.content_type}")

    # Validate file type
    if file.content_type and file.content_type not in ALLOWED_VIDEO_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported video format: {file.content_type}. "
                   f"Allowed: {', '.join(ALLOWED_VIDEO_TYPES)}"
        )

    try:
        content = await file.read()

        if len(content) > MAX_VIDEO_SIZE:
            raise HTTPException(
                status_code=400,
                detail=f"Video too large ({len(content) / 1024 / 1024:.1f} MB). "
                       f"Maximum size: {MAX_VIDEO_SIZE / 1024 / 1024:.0f} MB"
            )

        if len(content) == 0:
            raise HTTPException(status_code=400, detail="Uploaded file is empty")

        ai_probability, label, explanation, details = video_detector.analyze(
            content, filename=file.filename or "video.mp4"
        )

        # Log to database
        try:
            crud.create_detection(
                db=db,
                modality="video",
                filename=file.filename or "video.mp4",
                result_label=label,
                confidence=ai_probability,
                explanation=explanation
            )
        except Exception as db_err:
            logger.error(f"Failed to log video detection to database: {db_err}")

        return DetectionResponse(
            type="video",
            ai_probability=ai_probability,
            label=label,
            explanation=explanation,
            details=details,
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Video detection failed: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Video analysis failed: {str(e)}"
        )
