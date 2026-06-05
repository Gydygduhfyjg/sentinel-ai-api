from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import xgboost as xgb
import joblib
import numpy as np
import os

app = FastAPI(title="Sentinel Nexus AI Trading Signal API")

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global model variables
model_long = None
model_short = None
feature_list = None

# Thresholds
LONG_THRESHOLD = 0.32
SHORT_THRESHOLD = 0.35
MIN_PROB_DIFF = 0.04

class FeaturesInput(BaseModel):
    features: dict

def load_models():
    """Load all models and configurations."""
    global model_long, model_short, feature_list
    
    try:
        model_long = xgb.Booster()
        model_long.load_model("models/model_long.json")
        
        model_short = xgb.Booster()
        model_short.load_model("models/model_short.json")
        
        feature_list = joblib.load("models/feature_list.pkl")
        
        print("✓ Models and feature list loaded successfully")
    except FileNotFoundError as e:
        print(f"✗ Error: Model file not found - {e}")
        raise
    except Exception as e:
        print(f"✗ Error loading models: {e}")
        raise

@app.on_event("startup")
async def startup():
    """Load models on application startup."""
    load_models()

@app.get("/")
def root():
    """Health check endpoint."""
    return {"status": "ok", "message": "Sentinel AI Trading API is running"}

@app.post("/predict")
def predict(data: FeaturesInput):
    """
    Make a trading signal prediction.
    
    Args:
        data: JSON object with features dictionary
    
    Returns:
        JSON with signal, probabilities, and confidence
    """
    if model_long is None or model_short is None:
        raise HTTPException(status_code=503, detail="Models not loaded")
    
    try:
        feat_dict = data.features
        
        # Extract features in the correct order
        try:
            feat_values = [feat_dict[col] for col in feature_list]
        except KeyError as e:
            raise HTTPException(status_code=400, detail=f"Missing required feature: {str(e)}")
        
        # Create DMatrix for XGBoost
        dmatrix = xgb.DMatrix([feat_values])

        # Get predictions
        proba_long = float(model_long.predict(dmatrix)[0])
        proba_short = float(model_short.predict(dmatrix)[0])

        # Determine signal with MIN_PROB_DIFF enforcement
        long_strong = proba_long >= LONG_THRESHOLD
        short_strong = proba_short >= SHORT_THRESHOLD

        signal = "NO_TRADE"
        
        if long_strong and (proba_long - proba_short) >= MIN_PROB_DIFF:
            signal = "LONG"
        elif short_strong and (proba_short - proba_long) >= MIN_PROB_DIFF:
            signal = "SHORT"

        return {
            "signal": signal,
            "long_prob": round(proba_long, 4),
            "short_prob": round(proba_short, 4),
            "confidence": round(max(proba_long, proba_short), 4)
        }
    
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Prediction error: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
