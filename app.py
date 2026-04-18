import joblib
import pandas as pd
from flask import Flask, request, jsonify

# Initialize Flask app
app = Flask(__name__)

# Load the exported models
try:
    lr_model = joblib.load('logistic_regression_model.pkl')
    rf_model = joblib.load('random_forest_model.pkl')
    print("Models loaded successfully for API deployment.")
except FileNotFoundError:
    print("Error: Model files not found.")
    lr_model = None
    rf_model = None


@app.route('/predict', methods=['POST'])
def predict():
    if lr_model is None or rf_model is None:
        return jsonify({"error": "Models not loaded. Cannot make predictions."}), 500

    try:
        data = request.get_json(force=True)

        # Convert input data to DataFrame
        input_df = pd.DataFrame([data])

        # Make predictions
        lr_prediction = lr_model.predict(input_df)[0]
        rf_prediction = rf_model.predict(input_df)[0]

        # Prediction probabilities
        lr_proba = lr_model.predict_proba(input_df)[0].tolist()
        rf_proba = rf_model.predict_proba(input_df)[0].tolist()

        return jsonify({
            "logistic_regression_prediction": int(lr_prediction),
            "logistic_regression_probabilities": lr_proba,
            "random_forest_prediction": int(rf_prediction),
            "random_forest_probabilities": rf_proba
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 400


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)

