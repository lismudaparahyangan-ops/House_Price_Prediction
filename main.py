"""
FastAPI Backend for House Price Prediction
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, validator
import joblib
import numpy as np
from typing import List

# Load model and scaler
try:
    model = joblib.load('house_price_model.pkl')
    scaler = joblib.load('scaler.pkl')
    print("✅ Model and scaler loaded successfully")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    raise

# Define feature names (must match training order)
FEATURE_NAMES = [
    'area_sqft',
    'bedrooms', 
    'bathrooms',
    'year_built',
    'location_score',
    'has_garage',
    'has_garden'
]

app = FastAPI(
    title="House Price Prediction API",
    description="API for predicting house prices based on property features",
    version="1.0.0"
)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify actual origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Input validation model
class HouseFeatures(BaseModel):
    area_sqft: int = Field(ge=500, le=10000, description="Area in square feet")
    bedrooms: int = Field(ge=1, le=8, description="Number of bedrooms")
    bathrooms: int = Field(ge=1, le=6, description="Number of bathrooms")
    year_built: int = Field(ge=1900, le=2024, description="Year built")
    location_score: float = Field(ge=1.0, le=10.0, description="Location score (1-10)")
    has_garage: int = Field(ge=0, le=1, description="Has garage (1) or not (0)")
    has_garden: int = Field(ge=0, le=1, description="Has garden (1) or not (0)")
    
    @validator('year_built')
    def validate_year_built(cls, v):
        if v > 2024:
            raise ValueError('Year built cannot be in the future')
        return v

# Response model
class PredictionResponse(BaseModel):
    predicted_price: float
    price_formatted: str
    features_used: List[dict]
    model_info: dict

@app.get("/")
async def root():
    return {
        "message": "House Price Prediction API",
        "endpoints": {
            "POST /predict": "Predict house price",
            "GET /features": "Get feature information"
        },
        "status": "active"
    }

@app.get("/features")
async def get_features():
    """Return information about the model features"""
    return {
        "features": FEATURE_NAMES,
        "description": {
            "area_sqft": "Area in square feet (500-10000)",
            "bedrooms": "Number of bedrooms (1-8)",
            "bathrooms": "Number of bathrooms (1-6)",
            "year_built": "Year the house was built (1900-2024)",
            "location_score": "Location quality score from 1-10",
            "has_garage": "Binary indicator (1=yes, 0=no)",
            "has_garden": "Binary indicator (1=yes, 0=no)"
        },
        "model_type": "Random Forest Regressor",
        "training_samples": 1000
    }

@app.post("/predict", response_model=PredictionResponse)
async def predict_price(features: HouseFeatures):
    """
    Predict house price based on input features
    
    Example:
    ```json
    {
        "area_sqft": 2000,
        "bedrooms": 3,
        "bathrooms": 2,
        "year_built": 2010,
        "location_score": 7.5,
        "has_garage": 1,
        "has_garden": 1
    }
    ```
    """
    try:
        # Convert input to array in correct order
        input_data = np.array([[
            features.area_sqft,
            features.bedrooms,
            features.bathrooms,
            features.year_built,
            features.location_score,
            features.has_garage,
            features.has_garden
        ]])
        
        # Scale features
        scaled_data = scaler.transform(input_data)
        
        # Make prediction
        prediction = model.predict(scaled_data)[0]
        
        # Prepare features for response
        features_list = []
        for name, value in zip(FEATURE_NAMES, input_data[0]):
            features_list.append({
                "feature": name,
                "value": float(value) if isinstance(value, (int, float)) else int(value)
            })
        
        return PredictionResponse(
            predicted_price=float(prediction),
            price_formatted=f"${prediction:,.2f}",
            features_used=features_list,
            model_info={
                "model_type": "Random Forest Regressor",
                "features_used": 7,
                "prediction_units": "USD"
            }
        )
        
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction error: {str(e)}"
        )

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "scaler_loaded": scaler is not None
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)