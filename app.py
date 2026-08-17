import os
from flask import Flask, request, jsonify, render_template
from src.predict import predict_weather
from src.client import fetch_live_weather, format_for_ml_model

app = Flask(__name__)

@app.route('/', methods=['GET'])
def index():
    """Renders the main web interface."""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Direct ML prediction endpoint accepting raw feature payloads."""
    try:
        user_data = request.get_json()
        if not user_data:
            return jsonify({"status": "error", "message": "No JSON payload provided."}), 400
            
        prediction_result = predict_weather(user_data)
        return jsonify(prediction_result), 200
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

@app.route('/api/predict-city', methods=['POST'])
def predict_city():
    """
    Web dashboard endpoint:
    Takes a city name, fetches live weather, runs the ML model,
    and returns both live conditions and tomorrow's forecast.
    """
    try:
        data = request.get_json()
        city = data.get("city", "").strip()
        
        if not city:
            return jsonify({"status": "error", "message": "Please enter a city name."}), 400

        # 1. Fetching live conditions
        live_data = fetch_live_weather(city)
        
        # 2. Formating data for XGBoost
        ml_payload = format_for_ml_model(live_data)
        
        # 3. Generating prediction
        prediction_result = predict_weather(ml_payload)
        
        if prediction_result.get("status") == "error":
            return jsonify(prediction_result), 500

        return jsonify({
            "status": "success",
            "city": live_data["city"],
            "live_metrics": {
                "temp": live_data["current_temp"],
                "min_temp": live_data["min_temp_today"],
                "max_temp": live_data["max_temp_today"],
                "humidity": live_data["humidity"],
                "wind_speed": live_data["wind_speed_kmh"],
                "pressure": live_data["pressure_hpa"],
                "wind_dir": live_data["wind_direction"]
            },
            "forecast": {
                "rain_tomorrow": prediction_result["rain_tomorrow"],
                "confidence_score": prediction_result["confidence_score"]
            }
        }), 200

    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)