from sqlalchemy.orm import Session
from models_db import DetectionRecord

def create_detection(
    db: Session, 
    modality: str, 
    filename: str, 
    result_label: str, 
    confidence: float, 
    explanation: str, 
    perplexity: float = None, 
    burstiness: float = None
):
    """
    Log a new analysis scan outcome to the SQL database.
    """
    db_record = DetectionRecord(
        modality=modality,
        filename=filename,
        result_label=result_label,
        confidence=confidence,
        perplexity=perplexity,
        burstiness=burstiness,
        explanation=explanation
    )
    db.add(db_record)
    db.commit()
    db.refresh(db_record)
    return db_record

def get_detections(db: Session, skip: int = 0, limit: int = 50):
    """
    Fetch a paginated history list of recent analyses, ordered by latest date.
    """
    return db.query(DetectionRecord).order_by(DetectionRecord.timestamp.desc()).offset(skip).limit(limit).all()

def delete_detection(db: Session, record_id: int):
    """
    Delete a specific historical detection log by its ID.
    """
    db_record = db.query(DetectionRecord).filter(DetectionRecord.id == record_id).first()
    if db_record:
        db.delete(db_record)
        db.commit()
        return True
    return False

def clear_all_detections(db: Session):
    """
    Purge all logged entries in the database.
    """
    db.query(DetectionRecord).delete()
    db.commit()
    return True
