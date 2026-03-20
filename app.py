
from flask import Flask, request, jsonify
import torch
import torch.nn as nn
import pandas as pd
import joblib

# Rebuild the same neural network architecture used during training
class MPGModel(nn.Module):
    def __init__(self, input_dim):
        super(MPGModel, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, 16),
            nn.ReLU(),
            nn.Linear(16, 8),
            nn.ReLU(),
            nn.Linear(8, 1)
        )

    def forward(self, x):
        return self.model(x)

# Load preprocessing objects
scaler = joblib.load("scaler.pkl")
feature_columns = joblib.load("feature_columns.pkl")

# Load trained model
input_dim = len(feature_columns)
model = MPGModel(input_dim)
model.load_state_dict(torch.load("auto_mpg_model.pth", map_location=torch.device("cpu")))
model.eval()

# Create Flask app
app = Flask(__name__)

@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "message": "Auto MPG prediction microservice is running.",
        "endpoint": "/predict",
        "method": "POST"
    })

@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Get JSON input data
        data = request.get_json()

        # Convert input JSON to a DataFrame
        input_df = pd.DataFrame([data])

        # Convert origin into dummy variables if provided
        if "origin" in input_df.columns:
            origin_value = input_df["origin"].iloc[0]
            input_df = input_df.drop(columns=["origin"])

            for col in ["origin_1", "origin_2", "origin_3"]:
                input_df[col] = 0

            origin_col = f"origin_{int(origin_value)}"
            if origin_col in input_df.columns:
                input_df[origin_col] = 1

        # Add any missing columns
        for col in feature_columns:
            if col not in input_df.columns:
                input_df[col] = 0

        # Reorder columns to match training
        input_df = input_df[feature_columns]

        # Scale the input
        input_scaled = scaler.transform(input_df)

        # Convert scaled input into a tensor
        input_tensor = torch.tensor(input_scaled, dtype=torch.float32)

        # Generate prediction
        with torch.no_grad():
            prediction = model(input_tensor).item()

        return jsonify({
            "predicted_mpg": round(prediction, 2)
        })

    except Exception as e:
        return jsonify({
            "error": str(e)
        }), 400

if __name__ == "__main__":
    import os
    port = int(os.environ.get("PORT", 10000))
    app.run(host="0.0.0.0", port=port)