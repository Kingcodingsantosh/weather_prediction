import os
import requests
import json
from datetime import datetime
from dotenv import load_dotenv


load_dotenv()

FLASK_API_URL = "http://127.0.0.1:5000/predict"

# Safely fetch the key from the environment
OWM_API_KEY = os.getenv("OWM_API_KEY")

if not OWM_API_KEY:
    raise ValueError("API Key not found! Please check your .env file.")



def degrees_to_compass(d):
    """Helper function to convert wind degrees into compass directions."""
    dirs = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
    ix = round(d / (360. / len(dirs)))
    return dirs[ix % len(dirs)]

def fetch_live_weather(location_name: str) -> dict:
    """
    Connects to the live OpenWeatherMap API to get current conditions.
    """
    print(f"📡 Fetching live meteorological data for {location_name}...")
    
    # Calling the OpenWeatherMap API (using metric units for Celsius and km/h)
    url = f"http://api.openweathermap.org/data/2.5/weather?q={location_name}&appid={OWM_API_KEY}&units=metric"
    
    response = requests.get(url)
    if response.status_code != 200:
        raise Exception(f"OpenWeatherMap API Error: {response.text}")
        
    data = response.json()
    
    # Extracting the live variables and map them to our dictionary
    return {
        "city": data["name"],
        "current_temp": data["main"]["temp"],
        "min_temp_today": data["main"]["temp_min"],
        "max_temp_today": data["main"]["temp_max"],
        "humidity": data["main"]["humidity"],
        "wind_speed_kmh": data["wind"]["speed"] * 3.6, # Convert m/s to km/h
        "wind_direction": degrees_to_compass(data["wind"].get("deg", 0)),
        "pressure_hpa": data["main"]["pressure"],
        # If it hasn't rained in the last hour, default to 0.0
        "rainfall_mm": data.get("rain", {}).get("1h", 0.0) 
    }



def format_for_ml_model(raw_weather_data: dict) -> dict:
    """
    Translates the external weather API format into the strict dictionary 
    structure your XGBoost model expects.
    """
    print("⚙️ Formatting data for the Machine Learning API...")
    
    # Map the live data to our specific ML feature names
    ml_payload = {
        'Date': datetime.today().strftime('%Y-%m-%d'),
        'Location': raw_weather_data['city'],
        'MinTemp': raw_weather_data['min_temp_today'],
        'MaxTemp': raw_weather_data['max_temp_today'],
        'Rainfall': raw_weather_data['rainfall_mm'],
        
        
        'Sunshine': None,
        'Evaporation': None,
        'Cloud9am': None,
        'Cloud3pm': None,
        
        # Approximating current live data to the required columns
        'WindGustDir': raw_weather_data['wind_direction'],
        'WindGustSpeed': raw_weather_data['wind_speed_kmh'],
        'WindDir9am': raw_weather_data['wind_direction'],
        'WindDir3pm': raw_weather_data['wind_direction'],
        'WindSpeed9am': raw_weather_data['wind_speed_kmh'] - 5.0, # Slight estimation logic
        'WindSpeed3pm': raw_weather_data['wind_speed_kmh'],
        'Humidity9am': raw_weather_data['humidity'] + 10.0,
        'Humidity3pm': raw_weather_data['humidity'],
        'Pressure9am': raw_weather_data['pressure_hpa'] + 2.0,
        'Pressure3pm': raw_weather_data['pressure_hpa'],
        'Temp9am': raw_weather_data['current_temp'] - 3.0,
        'Temp3pm': raw_weather_data['current_temp'],
        'RainToday': 'Yes' if raw_weather_data['rainfall_mm'] > 1.0 else 'No'
    }
    return ml_payload

def check_will_it_rain(location: str):
    """Orchestrates the frontend workflow."""
    # 1. Get raw data from the outside world
    live_data = fetch_live_weather(location)
    
    # 2. Translate it
    formatted_payload = format_for_ml_model(live_data)
    
    # 3. Send it to your Flask Backend API
    print("🚀 Sending POST request to local Flask server...")
    try:
        response = requests.post(FLASK_API_URL, json=formatted_payload)
        
        if response.status_code == 200:
            result = response.json()
            chance = result['confidence_score'] * 100
            
            print("\n" + "="*40)
            print(f"🌤️ PREDICTION FOR {location.upper()} TOMORROW:")
            if result['rain_tomorrow']:
                print(f"⚠️ RAIN EXPECTED ({chance:.1f}% confidence)")
            else:
                print(f"✅ CLEAR SKIES ({100 - chance:.1f}% confidence of no rain)")
            print("="*40 + "\n")
        else:
            print(f"❌ Server Error: {response.text}")
            
    except requests.exceptions.ConnectionError:
        print("❌ Error: Could not connect to the Flask API. Is app.py running in another terminal?")

if __name__ == "__main__":
    check_will_it_rain("Sydney")