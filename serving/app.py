"""
FastAPI Fraud Detection Serving
Exposes /score (batch) and /stream (webhook) endpoints
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Optional
import joblib
import logging
from datetime import datetime
import sys
import os

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Credit Card Fraud Detection API",
    description="Real-time fraud detection scoring API",
    version="1.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ==================== DATA MODELS ====================

class Transaction(BaseModel):
    """Transaction input schema."""
    amount: float = Field(..., gt=0, description="Transaction amount")
    merchant_cat: str = Field(..., description="Merchant category")
    merchant_id_hash: str = Field(..., description="Hashed merchant ID")
    card_id_hash: str = Field(..., description="Hashed card ID")
    city: str = Field(..., description="Transaction city")
    country: str = Field(..., description="Transaction country")
    device_type: str = Field(..., description="Device type (mobile/web/atm/chip_reader)")
    channel: str = Field(..., description="Channel (online/offline/atm/mobile_wallet)")
    hour: int = Field(..., ge=0, le=23, description="Hour of day (0-23)")
    dayofweek: int = Field(..., ge=0, le=6, description="Day of week (0-6)")
    prev_24h_tx_count_card: float = Field(..., ge=0, description="24h transaction count")
    prev_24h_amt_card: float = Field(..., ge=0, description="24h transaction amount")
    prev_1h_tx_count_card: float = Field(..., ge=0, description="1h transaction count")
    velocity_amt_1h: float = Field(..., ge=0, description="1h amount velocity")
    is_international: bool = Field(..., description="Is international transaction")
    is_night: bool = Field(..., description="Is night time transaction")
    
    class Config:
        json_schema_extra = {
            "example": {
                "amount": 5000,
                "merchant_cat": "grocery",
                "merchant_id_hash": "abc123",
                "card_id_hash": "def456",
                "city": "Mumbai",
                "country": "India",
                "device_type": "mobile",
                "channel": "online",
                "hour": 14,
                "dayofweek": 3,
                "prev_24h_tx_count_card": 5,
                "prev_24h_amt_card": 25000,
                "prev_1h_tx_count_card": 1,
                "velocity_amt_1h": 5000,
                "is_international": False,
                "is_night": False
            }
        }

class ScoreResponse(BaseModel):
    """Score response schema."""
    fraud_probability: float = Field(..., description="Fraud probability (0-1)")
    decision: str = Field(..., description="Decision (ALLOW/REVIEW)")
    confidence: float = Field(..., description="Confidence level")

class BatchScoreRequest(BaseModel):
    """Batch scoring request."""
    transactions: List[Transaction] = Field(..., min_items=1, max_items=1000)

class BatchScoreResponse(BaseModel):
    """Batch scoring response."""
    results: List[dict]
    timestamp: str
    count: int
    review_count: int

class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    model_loaded: bool
    version: str

# ==================== GLOBAL STATE ====================

MODEL_BUNDLE = None
MODEL_THRESHOLD = None

def load_model():
    """Load model from disk."""
    global MODEL_BUNDLE, MODEL_THRESHOLD
    
    try:
        model_path = "models/fraud_xgb.joblib"
        if not os.path.exists(model_path):
            logger.error(f"Model file not found at {model_path}")
            return False
        
        MODEL_BUNDLE = joblib.load(model_path)
        MODEL_THRESHOLD = MODEL_BUNDLE.get('threshold', 0.5)
        logger.info(f"✅ Model loaded successfully. Threshold: {MODEL_THRESHOLD:.4f}")
        return True
    except Exception as e:
        logger.error(f"❌ Failed to load model: {e}")
        return False

# ==================== ENDPOINTS ====================

@app.on_event("startup")
async def startup_event():
    """Load model on startup."""
    if not load_model():
        logger.warning("Model not available - API will return errors")

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    model_loaded = MODEL_BUNDLE is not None
    return HealthResponse(
        status="healthy" if model_loaded else "degraded",
        model_loaded=model_loaded,
        version="1.0.0"
    )

@app.post("/score", response_model=BatchScoreResponse)
async def score_batch(request: BatchScoreRequest):
    """
    Batch scoring endpoint.
    
    Args:
        request: BatchScoreRequest with list of transactions
    
    Returns:
        BatchScoreResponse with fraud decisions
    """
    if MODEL_BUNDLE is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        import pandas as pd
        
        model = MODEL_BUNDLE['model']
        
        # Convert to DataFrame
        transactions = [t.model_dump() for t in request.transactions]
        df_input = pd.DataFrame(transactions)
        
        # Engineer features
        from src.features import add_features
        df_input = add_features(df_input)
        
        # Make predictions
        probabilities = model.predict_proba(df_input)[:, 1]
        
        # Apply threshold
        results = []
        review_count = 0
        
        for idx, (prob, tx) in enumerate(zip(probabilities, transactions)):
            decision = "REVIEW" if prob >= MODEL_THRESHOLD else "ALLOW"
            if decision == "REVIEW":
                review_count += 1
            
            results.append({
                "transaction_id": f"TX_{idx}",
                "fraud_probability": float(prob),
                "decision": decision,
                "confidence": float(max(prob, 1 - prob)),
                "threshold_used": float(MODEL_THRESHOLD)
            })
        
        return BatchScoreResponse(
            results=results,
            timestamp=datetime.utcnow().isoformat(),
            count=len(results),
            review_count=review_count
        )
    
    except Exception as e:
        logger.error(f"❌ Scoring error: {e}")
        raise HTTPException(status_code=500, detail=f"Scoring failed: {str(e)}")

@app.post("/stream")
async def stream_score(transaction: Transaction):
    """
    Streaming/webhook endpoint for single transactions.
    
    Args:
        transaction: Single transaction
    
    Returns:
        Fraud score and decision
    """
    if MODEL_BUNDLE is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        import pandas as pd
        
        model = MODEL_BUNDLE['model']
        
        # Convert to DataFrame
        df_input = pd.DataFrame([transaction.model_dump()])
        
        # Engineer features
        from src.features import add_features
        df_input = add_features(df_input)
        
        # Predict
        probability = float(model.predict_proba(df_input)[0, 1])
        decision = "REVIEW" if probability >= MODEL_THRESHOLD else "ALLOW"
        
        return {
            "fraud_probability": probability,
            "decision": decision,
            "confidence": float(max(probability, 1 - probability)),
            "threshold_used": float(MODEL_THRESHOLD),
            "timestamp": datetime.utcnow().isoformat()
        }
    
    except Exception as e:
        logger.error(f"❌ Stream scoring error: {e}")
        raise HTTPException(status_code=500, detail=f"Scoring failed: {str(e)}")

@app.get("/")
async def root():
    """API root endpoint."""
    return {
        "message": "Credit Card Fraud Detection API",
        "version": "1.0.0",
        "endpoints": {
            "health": "/health",
            "batch_score": "/score (POST)",
            "stream_score": "/stream (POST)",
            "docs": "/docs",
            "redoc": "/redoc"
        }
    }

@app.post("/predict")
async def predict(transaction: Transaction):
    """
    Alternative endpoint name for compatibility.
    """
    return await stream_score(transaction)

# ==================== ERROR HANDLERS ====================

@app.exception_handler(ValueError)
async def value_error_handler(request, exc):
    """Handle validation errors."""
    return HTTPException(status_code=400, detail=f"Validation error: {str(exc)}")

@app.exception_handler(Exception)
async def general_exception_handler(request, exc):
    """Handle general exceptions."""
    logger.error(f"Unexpected error: {exc}")
    return HTTPException(status_code=500, detail="Internal server error")

# ==================== RUN ====================

if __name__ == "__main__":
    import uvicorn
    
    print("🚀 Starting Fraud Detection API Server...")
    print("📍 http://localhost:8000")
    print("📚 API Docs: http://localhost:8000/docs")
    
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        log_level="info"
    )
