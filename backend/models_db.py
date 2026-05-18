from sqlalchemy import Column, Integer, String, Float, DateTime
from datetime import datetime
from database import Base

class DetectionRecord(Base):
    """
    Database table storing the historical logs of all analyzed content files.
    """
    __tablename__ = "detections"

    id = Column(Integer, primary_key=True, index=True)
    timestamp = Column(DateTime, default=datetime.utcnow, index=True)
    modality = Column(String, index=True)      # 'text', 'image', 'video'
    filename = Column(String)
    result_label = Column(String)              # 'AI-generated' or 'Human-created'
    confidence = Column(Float)                 # raw probability score (0.0 to 1.0)
    perplexity = Column(Float, nullable=True)  # text-only signal
    burstiness = Column(Float, nullable=True)  # text-only signal
    explanation = Column(String)
