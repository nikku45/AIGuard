from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session
from database import get_db
import crud

router = APIRouter(tags=["History"])

@router.get("/history")
async def get_history(skip: int = 0, limit: int = 50, db: Session = Depends(get_db)):
    """
    Fetch a paginated history list of recent analyses, ordered by latest date.
    Converts timestamps to standard ISO strings for clean React JSON parsing.
    """
    records = crud.get_detections(db, skip=skip, limit=limit)
    
    history_list = []
    for r in records:
        history_list.append({
            "id": r.id,
            "timestamp": r.timestamp.isoformat() + "Z", # Match UTC format
            "modality": r.modality,
            "type": r.modality,
            "filename": r.filename,
            "label": r.result_label,
            "confidence": r.confidence,
            "ai_probability": r.confidence,
            "perplexity": r.perplexity,
            "burstiness": r.burstiness,
            "explanation": r.explanation,
            "signals": {
                "perplexity": r.perplexity,
                "burstiness": r.burstiness
            } if r.perplexity is not None else None
        })
    return history_list

@router.delete("/history/{record_id}")
async def delete_history_record(record_id: int, db: Session = Depends(get_db)):
    """
    Delete a specific historical scan log entry by its ID.
    """
    success = crud.delete_detection(db, record_id)
    if not success:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"History record with ID {record_id} not found."
        )
    return {"status": "success", "message": f"Record {record_id} successfully deleted."}

@router.delete("/history")
async def clear_all_history(db: Session = Depends(get_db)):
    """
    Purge the entire scan database logs.
    """
    crud.clear_all_detections(db)
    return {"status": "success", "message": "All historical records successfully cleared."}
