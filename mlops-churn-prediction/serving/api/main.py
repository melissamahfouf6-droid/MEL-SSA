"""
FastAPI Model Serving Application
Stateless serving function for churn prediction
"""

from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Dict, Optional
import pandas as pd
import joblib
import numpy as np
from pathlib import Path
import logging
from datetime import datetime
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST
from fastapi.responses import Response
import time

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Churn Prediction API",
    description="MLOps Level 2: Production-ready churn prediction service",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Prometheus metrics
PREDICTION_COUNTER = Counter(
    'prediction_requests_total',
    'Total number of prediction requests'
)
PREDICTION_LATENCY = Histogram(
    'prediction_latency_seconds',
    'Prediction latency in seconds'
)
ERROR_COUNTER = Counter(
    'prediction_errors_total',
    'Total number of prediction errors'
)

# Global model cache
MODEL_CACHE = {
    'model': None,
    'feature_engineer': None,
    'feature_columns': None,
    'loaded_at': None
}


# ============================================================================
# REQUEST/RESPONSE MODELS
# ============================================================================

class CustomerData(BaseModel):
    """Input data for a single customer"""
    product_id: str = Field(..., description="Product ID (e.g., PROD_00123)")
    user_id: str = Field(..., description="User ID (e.g., USER_012345)")
    location_code: str = Field(..., description="Location code (e.g., LOC_0123)")
    user_segment: str = Field(..., description="User segment: Premium, Standard, Basic, New")
    product_category: str = Field(..., description="Product category: Electronics, Fashion, Home, Books, Sports, Beauty")
    channel: str = Field(..., description="Purchase channel: Web, Mobile, App, Store")
    payment_method: str = Field(..., description="Payment method: Credit Card, Debit Card, PayPal, Wallet, COD")
    age: int = Field(..., ge=18, le=100, description="Customer age")
    account_age_days: int = Field(..., ge=0, description="Account age in days")
    total_purchases: int = Field(..., ge=0, description="Total number of purchases")
    total_spend: float = Field(..., ge=0, description="Total spend amount")
    days_since_last_purchase: int = Field(..., ge=0, description="Days since last purchase")
    avg_order_value: float = Field(..., ge=0, description="Average order value")
    purchase_frequency: float = Field(..., ge=0, description="Purchase frequency (purchases per month)")
    customer_lifetime_value: float = Field(..., ge=0, description="Customer lifetime value")
    engagement_score: float = Field(..., ge=0, le=100, description="Engagement score (0-100)")
    support_tickets: int = Field(..., ge=0, description="Number of support tickets")
    returns: int = Field(..., ge=0, description="Number of returns")
    registration_month: int = Field(..., ge=1, le=12, description="Registration month")
    registration_day_of_week: int = Field(..., ge=0, le=6, description="Registration day of week (0=Monday)")
    
    class Config:
        schema_extra = {
            "example": {
                "product_id": "PROD_00123",
                "user_id": "USER_012345",
                "location_code": "LOC_0123",
                "user_segment": "Standard",
                "product_category": "Electronics",
                "channel": "Mobile",
                "payment_method": "Credit Card",
                "age": 35,
                "account_age_days": 730,
                "total_purchases": 15,
                "total_spend": 2500.0,
                "days_since_last_purchase": 30,
                "avg_order_value": 166.67,
                "purchase_frequency": 0.62,
                "customer_lifetime_value": 4050.0,
                "engagement_score": 75.5,
                "support_tickets": 2,
                "returns": 1,
                "registration_month": 6,
                "registration_day_of_week": 2
            }
        }


class BatchPredictionRequest(BaseModel):
    """Batch prediction request"""
    customers: List[CustomerData] = Field(..., max_items=1000, description="List of customers (max 1000)")


class PredictionResponse(BaseModel):
    """Prediction response for a single customer"""
    churn_probability: float = Field(..., description="Probability of churn (0-1)")
    churn_prediction: bool = Field(..., description="Binary churn prediction")
    risk_level: str = Field(..., description="Risk level: Low, Medium, High")
    confidence: float = Field(..., description="Prediction confidence")


class BatchPredictionResponse(BaseModel):
    """Batch prediction response"""
    predictions: List[PredictionResponse]
    total_customers: int
    high_risk_count: int
    processing_time_ms: float


class HealthResponse(BaseModel):
    """Health check response"""
    status: str
    model_loaded: bool
    model_loaded_at: Optional[str]
    version: str
    timestamp: str


# ============================================================================
# MODEL LOADING
# ============================================================================

def load_model():
    """Load model and feature engineering artifacts"""
    global MODEL_CACHE
    
    if MODEL_CACHE['model'] is not None:
        logger.info("Model already loaded from cache")
        return
    
    logger.info("Loading model and artifacts...")
    
    try:
        # Import here to avoid circular imports
        import sys
        sys.path.append(str(Path(__file__).parent.parent.parent))
        from pipelines.data_pipeline.feature_engineering import FeatureEngineer
        
        model_path = Path('models/training')
        
        # Load model
        MODEL_CACHE['model'] = joblib.load(model_path / 'model.pkl')
        
        # Load feature columns
        MODEL_CACHE['feature_columns'] = joblib.load(model_path / 'feature_columns.pkl')
        
        # Load feature engineer
        fe = FeatureEngineer()
        fe.load_artifacts(model_path)
        MODEL_CACHE['feature_engineer'] = fe
        
        MODEL_CACHE['loaded_at'] = datetime.now().isoformat()
        
        logger.info("✓ Model loaded successfully")
        logger.info(f"Model type: {type(MODEL_CACHE['model']).__name__}")
        logger.info(f"Number of features: {len(MODEL_CACHE['feature_columns'])}")
        
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        raise


def preprocess_input(customer_data: CustomerData) -> pd.DataFrame:
    """Preprocess input data for prediction"""
    # Convert to DataFrame
    data = pd.DataFrame([customer_data.dict()])
    
    # Add dummy temporal features (not used in prediction but needed for feature engineering)
    data['registration_date'] = datetime.now()
    data['last_purchase_date'] = datetime.now()
    
    # Apply feature engineering
    fe = MODEL_CACHE['feature_engineer']
    processed_data = fe.engineer_features(data, fit=False, train_embeddings_flag=False)
    
    # Select only the features used in training
    feature_cols = MODEL_CACHE['feature_columns']
    X = processed_data[feature_cols]
    
    return X


# ============================================================================
# API ENDPOINTS
# ============================================================================

@app.on_event("startup")
async def startup_event():
    """Load model on startup"""
    logger.info("Starting up API server...")
    load_model()


@app.get("/", tags=["Root"])
async def root():
    """Root endpoint"""
    return {
        "message": "Churn Prediction API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health"
    }


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """Health check endpoint"""
    return HealthResponse(
        status="healthy" if MODEL_CACHE['model'] is not None else "unhealthy",
        model_loaded=MODEL_CACHE['model'] is not None,
        model_loaded_at=MODEL_CACHE['loaded_at'],
        version="1.0.0",
        timestamp=datetime.now().isoformat()
    )


@app.get("/metrics", tags=["Monitoring"])
async def metrics():
    """Prometheus metrics endpoint"""
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
async def predict(customer: CustomerData):
    """
    Predict churn for a single customer
    
    Returns:
    - churn_probability: Probability of churn (0-1)
    - churn_prediction: Binary prediction (True/False)
    - risk_level: Risk level (Low/Medium/High)
    - confidence: Prediction confidence
    """
    start_time = time.time()
    
    try:
        # Increment counter
        PREDICTION_COUNTER.inc()
        
        # Check if model is loaded
        if MODEL_CACHE['model'] is None:
            ERROR_COUNTER.inc()
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Model not loaded"
            )
        
        # Preprocess input
        X = preprocess_input(customer)
        
        # Make prediction
        model = MODEL_CACHE['model']
        churn_proba = model.predict_proba(X)[0, 1]
        churn_pred = bool(churn_proba >= 0.5)
        
        # Determine risk level
        if churn_proba >= 0.7:
            risk_level = "High"
        elif churn_proba >= 0.4:
            risk_level = "Medium"
        else:
            risk_level = "Low"
        
        # Calculate confidence (distance from decision boundary)
        confidence = abs(churn_proba - 0.5) * 2
        
        # Record latency
        latency = time.time() - start_time
        PREDICTION_LATENCY.observe(latency)
        
        logger.info(f"Prediction: {churn_pred}, Probability: {churn_proba:.4f}, Latency: {latency:.4f}s")
        
        return PredictionResponse(
            churn_probability=float(churn_proba),
            churn_prediction=churn_pred,
            risk_level=risk_level,
            confidence=float(confidence)
        )
    
    except Exception as e:
        ERROR_COUNTER.inc()
        logger.error(f"Prediction error: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Prediction failed: {str(e)}"
        )


@app.post("/predict/batch", response_model=BatchPredictionResponse, tags=["Prediction"])
async def predict_batch(request: BatchPredictionRequest):
    """
    Predict churn for multiple customers (batch prediction)
    
    Maximum batch size: 1000 customers
    """
    start_time = time.time()
    
    try:
        # Check if model is loaded
        if MODEL_CACHE['model'] is None:
            ERROR_COUNTER.inc()
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Model not loaded"
            )
        
        # Process each customer
        predictions = []
        high_risk_count = 0
        
        for customer in request.customers:
            PREDICTION_COUNTER.inc()
            
            # Preprocess and predict
            X = preprocess_input(customer)
            model = MODEL_CACHE['model']
            churn_proba = model.predict_proba(X)[0, 1]
            churn_pred = bool(churn_proba >= 0.5)
            
            # Determine risk level
            if churn_proba >= 0.7:
                risk_level = "High"
                high_risk_count += 1
            elif churn_proba >= 0.4:
                risk_level = "Medium"
            else:
                risk_level = "Low"
            
            confidence = abs(churn_proba - 0.5) * 2
            
            predictions.append(PredictionResponse(
                churn_probability=float(churn_proba),
                churn_prediction=churn_pred,
                risk_level=risk_level,
                confidence=float(confidence)
            ))
        
        # Calculate processing time
        processing_time_ms = (time.time() - start_time) * 1000
        
        logger.info(f"Batch prediction: {len(predictions)} customers, {high_risk_count} high risk, {processing_time_ms:.2f}ms")
        
        return BatchPredictionResponse(
            predictions=predictions,
            total_customers=len(predictions),
            high_risk_count=high_risk_count,
            processing_time_ms=processing_time_ms
        )
    
    except Exception as e:
        ERROR_COUNTER.inc()
        logger.error(f"Batch prediction error: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Batch prediction failed: {str(e)}"
        )


@app.get("/model/info", tags=["Model"])
async def model_info():
    """Get model information"""
    if MODEL_CACHE['model'] is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model not loaded"
        )
    
    model = MODEL_CACHE['model']
    
    return {
        "model_type": type(model).__name__,
        "num_features": len(MODEL_CACHE['feature_columns']),
        "loaded_at": MODEL_CACHE['loaded_at'],
        "features": MODEL_CACHE['feature_columns'][:10]  # First 10 features
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
