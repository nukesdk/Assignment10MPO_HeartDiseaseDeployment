"""
Heart Disease Prediction — Flask REST API
==========================================

Endpoints
---------
GET  /            – simple HTML form for manual testing (optional UI)
GET  /health      – JSON health check
POST /predict     – JSON in  → JSON out  (heart-disease prediction)
GET  /features    – list the expected input feature names

Run locally:        python app.py
Run on Render:      gunicorn app:app   (see README.md)
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from flask import Flask, jsonify, render_template, request

# ----------------------------------------------------------------------
# Paths & artefact loading
# ----------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "model.pkl"
SCALER_PATH = ROOT / "scaler.pkl"
FEATURES_PATH = ROOT / "feature_names.pkl"

# Feature reference values from the training set (for input validation)
FEATURE_BOUNDS = {
    "age": (1, 120),
    "sex": (0, 1),                # 0 = female, 1 = male
    "cp": (0, 3),                 # chest-pain type
    "trestbps": (50, 250),        # resting blood pressure (mm Hg)
    "chol": (100, 600),           # serum cholesterol (mg/dl)
    "fbs": (0, 1),                # fasting blood sugar > 120 mg/dl
    "restecg": (0, 2),            # resting ECG result
    "thalach": (60, 230),         # max heart rate achieved
    "exang": (0, 1),              # exercise-induced angina
    "oldpeak": (0.0, 6.5),        # ST depression
    "slope": (0, 2),              # slope of peak exercise ST segment
    "ca": (0, 4),                 # # major vessels coloured by fluoroscopy
    "thal": (0, 3),               # thalassemia
}

# ----------------------------------------------------------------------
# Flask app
# ----------------------------------------------------------------------
app = Flask(__name__)

# Lazy-loaded artefacts so the process boots even if the model file is
# missing (Render will fail the health check clearly instead of crashing
# during WSGI import).
MODEL: Any = None
SCALER: Any = None
FEATURE_NAMES: list[str] = []


def load_artefacts() -> None:
    """Load model, scaler, and feature names from disk."""
    global MODEL, SCALER, FEATURE_NAMES
    MODEL = joblib.load(MODEL_PATH)
    SCALER = joblib.load(SCALER_PATH)
    FEATURE_NAMES = joblib.load(FEATURES_PATH)
    print(f"[startup] Loaded model from {MODEL_PATH.name}")
    print(f"[startup] Loaded scaler from {SCALER_PATH.name}")
    print(f"[startup] Feature order: {FEATURE_NAMES}")


def _build_response(prediction: int, probabilities: np.ndarray | None = None) -> dict:
    """Build a JSON-friendly response payload."""
    label = "Heart Disease Detected" if int(prediction) == 1 else "No Heart Disease"
    payload: dict[str, Any] = {
        "prediction": label,
        "prediction_code": int(prediction),
    }
    if probabilities is not None:
        payload["probability_no_disease"] = round(float(probabilities[0]), 4)
        payload["probability_heart_disease"] = round(float(probabilities[1]), 4)
    return payload


# ----------------------------------------------------------------------
# Routes
# ----------------------------------------------------------------------
@app.route("/", methods=["GET"])
def home():
    """Optional HTML form for quick manual testing."""
    try:
        return render_template("index.html", features=FEATURE_NAMES, bounds=FEATURE_BOUNDS)
    except Exception:
        return (
            "<h1>Heart Disease Prediction API</h1>"
            "<p>POST JSON to <code>/predict</code>. "
            "See <code>/features</code> for the expected input schema.</p>"
        )


@app.route("/health", methods=["GET"])
def health():
    if MODEL is None:
        return jsonify({"status": "error", "message": "model not loaded"}), 500
    return jsonify({"status": "ok", "model": "LogisticRegression", "features": FEATURE_NAMES})


@app.route("/features", methods=["GET"])
def features():
    """Return the expected input schema (names, bounds, descriptions)."""
    descriptions = {
        "age": "Age in years",
        "sex": "Sex (0 = female, 1 = male)",
        "cp": "Chest-pain type (0-3)",
        "trestbps": "Resting blood pressure (mm Hg)",
        "chol": "Serum cholesterol (mg/dl)",
        "fbs": "Fasting blood sugar > 120 mg/dl (0/1)",
        "restecg": "Resting ECG result (0-2)",
        "thalach": "Maximum heart rate achieved",
        "exang": "Exercise-induced angina (0/1)",
        "oldpeak": "ST depression induced by exercise",
        "slope": "Slope of peak exercise ST segment (0-2)",
        "ca": "Number of major vessels coloured by fluoroscopy (0-4)",
        "thal": "Thalassemia (0-3)",
    }
    schema = [
        {"name": f, "min": FEATURE_BOUNDS[f][0], "max": FEATURE_BOUNDS[f][1], "description": descriptions.get(f, "")}
        for f in FEATURE_NAMES
    ]
    return jsonify({"features": schema})


@app.route("/predict", methods=["POST"])
def predict():
    """Predict heart-disease risk from a JSON payload of patient features."""
    if MODEL is None:
        return jsonify({"error": "Model not loaded"}), 500

    # --- 1. Parse JSON body ------------------------------------------------
    if not request.is_json:
        return jsonify({"error": "Request body must be JSON. Set Content-Type: application/json."}), 400
    try:
        payload = request.get_json(force=True, silent=False)
    except Exception as exc:
        return jsonify({"error": f"Invalid JSON: {exc}"}), 400

    if not isinstance(payload, dict):
        return jsonify({"error": "JSON body must be an object with feature:value pairs."}), 400

    # Accept either {"features": {...}} or a flat object
    data = payload.get("features", payload) if "features" in payload else payload

    # --- 2. Validate presence & types -------------------------------------
    missing = [f for f in FEATURE_NAMES if f not in data]
    if missing:
        return (
            jsonify(
                {
                    "error": "Missing required feature(s).",
                    "missing": missing,
                    "expected_features": FEATURE_NAMES,
                }
            ),
            400,
        )

    try:
        values = [float(data[f]) for f in FEATURE_NAMES]
    except (TypeError, ValueError) as exc:
        return jsonify({"error": f"All feature values must be numeric. {exc}"}), 400

    # --- 3. Range validation ----------------------------------------------
    out_of_range = []
    for f, v in zip(FEATURE_NAMES, values):
        lo, hi = FEATURE_BOUNDS[f]
        if v < lo or v > hi:
            out_of_range.append({"feature": f, "value": v, "min": lo, "max": hi})
    if out_of_range:
        return jsonify({"error": "One or more features are out of range.", "details": out_of_range}), 400

    # --- 4. Predict --------------------------------------------------------
    x = np.array(values, dtype=float).reshape(1, -1)
    x_scaled = SCALER.transform(x)
    pred = int(MODEL.predict(x_scaled)[0])

    proba: np.ndarray | None = None
    if hasattr(MODEL, "predict_proba"):
        try:
            proba = MODEL.predict_proba(x_scaled)[0]
        except Exception:
            proba = None

    return jsonify(_build_response(pred, proba)), 200


# ----------------------------------------------------------------------
# Entrypoint
# ----------------------------------------------------------------------
load_artefacts()

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
