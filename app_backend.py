from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd
import numpy as np

# Load model and feature list
model = joblib.load('churn_model.pkl')
model_features = joblib.load('model_features.pkl')

app = FastAPI(title="Churn Prediction API")

class CustomerData(BaseModel):
    age: int
    usage_hrs_pc: float
    subscription_type: str
    engagement_score: float

@app.post("/predict")
def predict_churn(data: CustomerData):
    # Convert input to DataFrame
    input_df = pd.DataFrame([data.dict()])
    
    # Handle One-Hot Encoding for the single row
    # We ensure it matches the training columns
    input_encoded = pd.get_dummies(input_df, columns=['subscription_type'])
    
    # Add missing columns (for other subscription types) with 0
    for col in model_features:
        if col not in input_encoded.columns:
            input_encoded[col] = 0
            
    # Ensure column order matches training
    input_encoded = input_encoded[model_features]
    
    # Predict
    prob = model.predict_proba(input_encoded)[0][1]
    prediction = int(model.predict(input_encoded)[0])
    
    return {
        "churn_probability": float(prob),
        "prediction": prediction,
        "confidence_score": float(prob if prediction == 1 else 1 - prob)
    }

print("Backend script 'app_backend.py' created.")
