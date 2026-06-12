from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, FileResponse
from pydantic import BaseModel
import joblib
import pandas as pd
import numpy as np
import os
import json

# Initialize FastAPI application
app = FastAPI(title="Delhi Power Demand Predictor Backend API")

# Enable Cross-Origin Resource Sharing (CORS) so the index.html can call the API locally
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Define the structure of the input weather data using Pydantic (Type validation)
class PredictionRequest(BaseModel):
    datetime: str      # Date and Time selected by the user (Format: "YYYY-MM-DD HH:MM:SS")
    temp: float        # Temperature in degrees Celsius
    dwpt: float        # Dew point temperature in degrees Celsius
    rhum: float        # Relative humidity in %
    wdir: float        # Wind direction in degrees (0 to 360)
    wspd: float        # Wind speed in km/h
    pres: float        # Atmospheric pressure in hPa

# Define model paths (relative to parent folder)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, "model")

# Variables to store our pre-trained scikit-learn models once loaded
rf_model = None
feature_scaler = None
target_scaler = None
imputer = None
feature_names = None

def load_models():
    """Loads joblib model files from the model directory into RAM."""
    global rf_model, feature_scaler, target_scaler, imputer, feature_names
    try:
        # Load the Random Forest and the fitted Preprocessing scalers/imputers
        rf_model = joblib.load(os.path.join(MODEL_DIR, "rf_model.joblib"))
        feature_scaler = joblib.load(os.path.join(MODEL_DIR, "feature_scaler.joblib"))
        target_scaler = joblib.load(os.path.join(MODEL_DIR, "target_scaler.joblib"))
        imputer = joblib.load(os.path.join(MODEL_DIR, "imputer.joblib"))
        
        # Load the column names in their exact training order
        with open(os.path.join(MODEL_DIR, "feature_names.json"), "r") as f:
            feature_names = json.load(f)
        print("Backend SUCCESS: Loaded all pre-trained models and scalers!")
    except Exception as e:
        print(f"Backend ERROR: Failed to load models: {e}")

# Load the models immediately when the serverless function spins up
load_models()

@app.get("/api/info")
def get_info():
    """A helper endpoint that shows if the model is ready and what features it expects."""
    if rf_model is None:
        return {"status": "error", "message": "Models not loaded."}
    return {
        "status": "ready",
        "expected_features": feature_names,
        "description": "Weather & Time Exogenous Power Demand Predictor"
    }

@app.post("/api/predict")
def predict(data: PredictionRequest):
    """
    Receives weather values and a timestamp, preprocesses them,
    makes a power demand prediction, and returns grid advisory warnings.
    """
    global rf_model
    # If model loading failed at startup, try reloading
    if rf_model is None:
        load_models()
        if rf_model is None:
            raise HTTPException(status_code=500, detail="Model artifacts are not loaded on the server.")

    try:
        # 1. Parse date/time string to datetime object
        dt = pd.to_datetime(data.datetime)
        
        # Extract basic calendar elements
        year = dt.year
        month = dt.month
        day = dt.day
        hour = dt.hour
        minute = dt.minute
        day_of_week = dt.dayofweek
        hour_of_day = dt.hour
        
        # Calculate cyclical time representations (sine & cosine transforms)
        # This keeps the model aware that hour 23 (11 PM) is next to hour 0 (midnight)
        hour_sin = np.sin(2 * np.pi * hour_of_day / 24)
        hour_cos = np.cos(2 * np.pi * hour_of_day / 24)
        day_sin = np.sin(2 * np.pi * day_of_week / 7)
        day_cos = np.cos(2 * np.pi * day_of_week / 7)
        
        # 2. Build the input row (matching the exact keys and data types)
        input_row = {
            "temp": data.temp,
            "dwpt": data.dwpt,
            "rhum": data.rhum,
            "wdir": data.wdir,
            "wspd": data.wspd,
            "pres": data.pres,
            "year": year,
            "month": month,
            "day": day,
            "hour": hour,
            "minute": minute,
            "day_of_week": day_of_week,
            "hour_of_day": hour_of_day,
            "hour_sin": hour_sin,
            "hour_cos": hour_cos,
            "day_sin": day_sin,
            "day_cos": day_cos
        }
        
        # Convert to Pandas DataFrame to align column ordering
        df_input = pd.DataFrame([input_row])
        df_input = df_input[feature_names] # Force the exact column order used during training
        
        # 3. Apply Imputer to fill any potential NaNs with train medians
        imputed_array = imputer.transform(df_input)
        
        # 4. Scale the continuous weather features
        # The list of weather features to scale (excluding cyclical ones already bounded in [-1, 1])
        numerical_features = ['temp', 'dwpt', 'rhum', 'wdir', 'wspd', 'pres']
        numerical_indices = [feature_names.index(col) for col in numerical_features]
        
        imputed_scaled = imputed_array.copy()
        imputed_scaled[:, numerical_indices] = feature_scaler.transform(imputed_array[:, numerical_indices])
        
        # 5. Predict scaled demand using Random Forest
        pred_scaled = rf_model.predict(imputed_scaled)
        
        # 6. Inverse scale the predicted target back to original MW units
        pred_original = target_scaler.inverse_transform(pred_scaled.reshape(-1, 1)).flatten()[0]
        
        # 7. Classify grid load levels (typical MW thresholds for the Delhi Grid)
        predicted_mw = float(pred_original)
        if predicted_mw < 2500:
            status_label = "Low / Off-Peak Load"
            color_class = "success"
            action = "Grid load is low. Power supply is surplus. Maintain baseline operations."
        elif predicted_mw < 4500:
            status_label = "Normal / Baseline Load"
            color_class = "normal"
            action = "Standard grid conditions. Base load thermal and solar plants running normally."
        elif predicted_mw < 6000:
            status_label = "High / Alert Level 1"
            color_class = "warning"
            action = "Substantial load increase. Dispatch peaking gas turbines; recommend public power-saving measures."
        else:
            status_label = "Critical Peak / Alert Level 2"
            color_class = "danger"
            action = "Grid strain warning. Prepare temporary load shedding or activate power purchase agreements immediately."
            
        return {
            "prediction_mw": round(predicted_mw, 2),
            "status": status_label,
            "color_class": color_class,
            "recommendation": action,
            "inputs": {
                "datetime": data.datetime,
                "temp": data.temp,
                "rhum": data.rhum,
                "wspd": data.wspd
            }
        }
        
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Inference error on the backend: {str(e)}")

@app.get("/", response_class=HTMLResponse)
def read_root():
    """Serves the index.html page as the root site."""
    try:
        with open(os.path.join(BASE_DIR, "index.html"), "r", encoding="utf-8") as f:
            html_content = f.read()
        return html_content
    except Exception as e:
        return f"<h3>Delhi Power Grid Predictor</h3><p>Error loading frontend: {e}</p>"

@app.get("/styles.css")
def read_css():
    """Serves the styles.css stylesheet."""
    return FileResponse(os.path.join(BASE_DIR, "styles.css"))

@app.get("/app.js")
def read_js():
    """Serves the app.js script."""
    return FileResponse(os.path.join(BASE_DIR, "app.js"))
