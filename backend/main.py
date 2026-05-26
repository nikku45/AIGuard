"""
Multimodal AI-Generated Content Detection System — Backend

FastAPI application that provides REST APIs for detecting whether
text, images, or videos are AI-generated or human-created.

Architecture:
    main.py (this file) → Routes → Services → (Future) ML Models

Run with:
    uvicorn main:app --reload --port 8000
"""

import logging
import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv

from routes.detection import router as detection_router
from routes.metrics import router as metrics_router
from routes.history import router as history_router
from models.schemas import HealthResponse
from models.model_manager import model_manager

# Load environment variables
load_dotenv()

# ─── Logging Configuration ───────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)-25s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# ─── FastAPI Application ─────────────────────────────────────────────────────
app = FastAPI(
    title="Multimodal AI Content Detection System",
    description=(
        "Detect whether text, images, and videos are AI-generated or "
        "human-created. Returns probability scores, labels, and explanations."
    ),
    version="1.0.0",
    docs_url="/docs",       # Swagger UI
    redoc_url="/redoc",     # ReDoc UI
)

# ─── CORS Middleware ──────────────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",    # Vite dev server
        "http://localhost:3000",    # Alternative React port
        "http://127.0.0.1:5173",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── Register Routes ─────────────────────────────────────────────────────────
app.include_router(detection_router, prefix="/api")
app.include_router(metrics_router, prefix="/api")
app.include_router(history_router, prefix="/api")

# ─── Health Check ─────────────────────────────────────────────────────────────
@app.get("/api/health", response_model=HealthResponse, tags=["System"])
async def health_check():
    """
    Health check endpoint.
    Returns system status and information about loaded models.
    """
    return HealthResponse(
        status="healthy",
        version="1.0.0",
        models_loaded={
            "text_detector": "DeBERTa-v3-large" if model_manager.text_model else "rule-based fallback",
            "image_detector": "ViT (umm-maybe/AI-image-detector)" if model_manager.image_model else "forensic fallback",
            "video_detector": "frame-extraction + ViT image detector",
        }
    )

# ─── Startup / Shutdown Events ───────────────────────────────────────────────
@app.on_event("startup")
async def startup_event():
    """Log application startup and load models."""
    logger.info("=" * 60)
    logger.info("Multimodal AI Content Detection System — Starting")
    logger.info("=" * 60)
    
    # Initialize SQL Database
    try:
        from database import engine, Base
        import models_db
        logger.info("Initializing SQLite database tables...")
        Base.metadata.create_all(bind=engine)
        logger.info("Database tables initialized successfully.")
    except Exception as e:
        logger.error(f"Failed to initialize SQLite database tables: {e}")
    
    # Load ML models
    model_manager.load_models()
    
    logger.info(f"Text detector status: {'DeBERTa-v3-large loaded' if model_manager.text_model else 'Rule-based fallback'}")
    logger.info(f"Image detector status: {'ViT (umm-maybe/AI-image-detector) loaded' if model_manager.image_model else 'Forensic fallback'}")
    logger.info("Video detector: Frame extraction + image pipeline")
    logger.info("API docs available at /docs")
    logger.info("=" * 60)

@app.on_event("shutdown")
async def shutdown_event():
    """Log application shutdown."""
    logger.info("Application shutting down")

# ─── Run directly ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
