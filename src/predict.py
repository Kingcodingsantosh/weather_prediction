import sys
import os
import pandas as pd
import xgboost as xgb
import joblib

# 1. Define paths to the saved artifacts
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


sys.path.append(os.path.join(BASE_DIR, 'src'))

MODEL_PATH = os.path.join(BASE_DIR, 'models', 'weather_xgb_model.json')
PREPROCESSOR_PATH = os.path.join(BASE_DIR, 'models', 'preprocessor.joblib')

# 2. Load assets at the global level
print("Loading model and preprocessor into memory...")
try:
    preprocessor = joblib.load(PREPROCESSOR_PATH)
    xgb_model = xgb.XGBClassifier()
    xgb_model.load_model(MODEL_PATH)
except FileNotFoundError as e:
    raise RuntimeError(f"Missing model artifacts. Ensure train_xgb.py was run successfully. Error: {e}")



def predict_weather(data_payload: dict) -> dict:
    """
    Accepts raw JSON/dictionary data, preprocesses it, and returns a prediction.
    """
    try:
        # 1. Convert the incoming dictionary into a single-row DataFrame
        df = pd.DataFrame([data_payload])
        
        # 2. Apply the preprocessor transformations
        X_clean = preprocessor.transform(df)
        
        
        expected_columns = xgb_model.get_booster().feature_names
        X_clean = X_clean[expected_columns]
        
        # Generate the prediction and confidence probability
        prediction = int(xgb_model.predict(X_clean)[0])
        probability = float(xgb_model.predict_proba(X_clean)[0][1])
        
        return {
            "status": "success",
            "rain_tomorrow": bool(prediction),
            "confidence_score": round(probability, 4)
        }
        
    except Exception as e:
        return {
            "status": "error",
            "message": str(e)
        }

# --- Local Testing Block ---
if __name__ == "__main__":
    # Mock data simulating an incoming JSON payload from a frontend application
    mock_api_request = {
        'Date': '2026-12-15',
        'Location': 'Sydney',
        'MinTemp': 18.2,
        'MaxTemp': 28.5,
        'Rainfall': 0.0,
        'Sunshine': 10.5,
        'Evaporation': 6.2,
        'WindGustDir': 'NNE',
        'WindGustSpeed': 45.0,
        'WindDir9am': 'NE',
        'WindDir3pm': 'NNE',
        'WindSpeed9am': 20.0,
        'WindSpeed3pm': 24.0,
        'Humidity9am': 60.0,
        'Humidity3pm': 45.0,
        'Pressure9am': 1012.5,
        'Pressure3pm': 1009.2,
        'Cloud9am': 2.0,
        'Cloud3pm': 3.0,
        'Temp9am': 22.1,
        'Temp3pm': 27.0,
        'RainToday': 'No'
    }
    
    print("\nSimulating incoming API request...")
    response = predict_weather(mock_api_request)
    print(f"API Response: {response}")