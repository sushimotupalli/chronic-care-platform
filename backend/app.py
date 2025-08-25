from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
import joblib

app = Flask(__name__)
CORS(app)

# ------------------------------------------------------
# Load models (update paths to your actual filenames)
# ------------------------------------------------------
HEART_MODEL_PATH = "models/xgb_heart_model.joblib"      # fix the space + use forward slashes
DIAB_MODEL_PATH  = "models/rf_diabetes_model.joblib"

heart_model = joblib.load(HEART_MODEL_PATH)
diab_model  = joblib.load(DIAB_MODEL_PATH)

# ------------------------------------------------------
# Helpers
# ------------------------------------------------------
def to_float(x, default=0.0):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float(default)

def to_int(x, default=0):
    try:
        return int(float(x))
    except (TypeError, ValueError):
        return int(default)

def risk_bucket(p, hi=0.60, mid=0.35):
    """Convert probability into 'high'/'moderate'/'low'."""
    if p >= hi: return "high"
    if p >= mid: return "moderate"
    return "low"

# ------------------------------------------------------
# HEART: define your exact feature order
# Make sure this exactly matches the order used to train the model.
# Below is a common 13-feature order for UCI Heart datasets; adjust if needed.
# ------------------------------------------------------
HEART_FEATURE_ORDER = [
    "age", "sex", "cp", "restbp", "chol",
    "fbs", "restecg", "thalach", "exang",
    "oldpeak", "ST slope"
]


def build_heart_features(payload):
    """
    Expect keys in HEART_FEATURE_ORDER.
    sex can be "Male"/"Female" or 1/0.
    """
    # Normalize sex
    sex_val = payload.get("sex")
    if isinstance(sex_val, str):
        sex = 1 if sex_val.strip().lower() in ("male", "m", "1") else 0
    else:
        sex = 1 if int(sex_val or 0) == 1 else 0

    # Build the row in the exact order
    values = []
    for key in HEART_FEATURE_ORDER:
        if key == "sex":
            values.append(float(sex))  # ✅ use normalized sex
        else:
            values.append(float(payload.get(key, 0)))
    return np.array([values])



# ------------------------------------------------------
# DIABETES: define your feature order (typical Pima order shown)
# Adjust to whatever you trained on.
# ------------------------------------------------------
DIAB_FEATURE_ORDER = [
    "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
    "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"
]

def build_diab_features(payload):
    values = []
    for key in DIAB_FEATURE_ORDER:
        if key in ("Pregnancies", "Age"):
            values.append(to_int(payload.get(key)))
        else:
            values.append(to_float(payload.get(key)))
    return np.array([values])

# ------------------------------------------------------
# Care recommendation: return lightweight codes for your frontend.
# Your RN app can map these codes to full, localized tips UI.
# ------------------------------------------------------
def care_recommendation_codes(heart_prob, diab_prob):
    heart_risk = risk_bucket(heart_prob)
    diab_risk  = risk_bucket(diab_prob)

    codes = set()

    # Heart-related rules
    if heart_risk == "high":
        codes.update(["HEART_RED", "CARDIO_CONSULT", "BP_MONITOR", "CHEST_PAIN_EDU"])
    elif heart_risk == "moderate":
        codes.update(["HEART_YELLOW", "CARDIO_LIFESTYLE", "BP_WEEKLY_CHECK"])

    else:
        codes.update(["HEART_GREEN", "CARDIO_MAINTAIN"])

    # Diabetes-related rules
    if diab_risk == "high":
        codes.update(["DIAB_RED", "GLUCOSE_MONITOR", "DIET_LOW_GI", "A1C_TEST"])
    elif diab_risk == "moderate":
        codes.update(["DIAB_YELLOW", "DIET_FIBER", "FASTING_GLUCOSE_MONTHLY"])
    else:
        codes.update(["DIAB_GREEN", "DIET_MAINTAIN"])

    # Combined rule example
    if heart_risk == "high" and diab_risk == "high":
        codes.add("PRIORITY_COMBO_CARE")   # Your UI can show a special card

    # Overall level selection
    if "HEART_RED" in codes or "DIAB_RED" in codes:
        overall = "red"
    elif "HEART_YELLOW" in codes or "DIAB_YELLOW" in codes:
        overall = "yellow"
    else:
        overall = "green"

    return overall, sorted(list(codes))

# ------------------------------------------------------
# Routes
# ------------------------------------------------------
@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})

@app.route("/api/heart-predict", methods=["POST"])
def heart_predict():
    payload = request.get_json(force=True) or {}
    X = build_heart_features(payload)
    pred = int(heart_model.predict(X)[0])
    # If your model doesn't support predict_proba, set prob from a calibrated model or 0/1.
    prob = float(heart_model.predict_proba(X)[0][1]) if hasattr(heart_model, "predict_proba") else float(pred)
    return jsonify({
        "model": "heart",
        "prediction": pred,              # 1 = disease / high risk (as trained); 0 = no disease
        "probability": round(prob, 4),   # P(positive)
        "risk": risk_bucket(prob)
    })

@app.route("/api/diabetes-predict", methods=["POST"])
def diabetes_predict():
    payload = request.get_json(force=True) or {}
    X = build_diab_features(payload)
    pred = int(diab_model.predict(X)[0])
    prob = float(diab_model.predict_proba(X)[0][1]) if hasattr(diab_model, "predict_proba") else float(pred)
    return jsonify({
        "model": "diabetes",
        "prediction": pred,
        "probability": round(prob, 4),
        "risk": risk_bucket(prob)
    })

@app.route("/api/predict-and-recommend", methods=["POST"])
def predict_and_recommend():
    """
    Accepts a JSON with two nested objects:
    {
      "heart": { ...heart features... },
      "diabetes": { ...diabetes features... }
    }
    Returns both predictions + care recommendation codes for your RN UI.
    """
    payload = request.get_json(force=True) or {}
    heart_payload = payload.get("heart", {})
    diab_payload  = payload.get("diabetes", {})

    # Heart
    Xh = build_heart_features(heart_payload)
    h_pred = int(heart_model.predict(Xh)[0])
    h_prob = float(heart_model.predict_proba(Xh)[0][1]) if hasattr(heart_model, "predict_proba") else float(h_pred)

    # Diabetes
    Xd = build_diab_features(diab_payload)
    d_pred = int(diab_model.predict(Xd)[0])
    d_prob = float(diab_model.predict_proba(Xd)[0][1]) if hasattr(diab_model, "predict_proba") else float(d_pred)

    overall, codes = care_recommendation_codes(h_prob, d_prob)

    # Optionally include a few generic messages as fallback; your RN app can ignore suggestions
    suggestions_fallback = {
        "HEART_RED": "Book a cardiology consult within 1–2 weeks.",
        "CARDIO_CONSULT": "Consult a cardiologist to evaluate symptoms and meds.",
        "BP_MONITOR": "Check blood pressure twice daily for 7 days.",
        "CHEST_PAIN_EDU": "If you feel chest pain + shortness of breath, seek urgent care.",
        "HEART_YELLOW": "Increase daily steps and reduce sodium intake.",
        "CARDIO_LIFESTYLE": "Aim for 150 minutes/week of moderate activity.",
        "BP_WEEKLY_CHECK": "Check BP weekly and log readings.",
        "HEART_GREEN": "Maintain current lifestyle; annual check-up advised.",
        "CARDIO_MAINTAIN": "Keep up routine activity and diet.",
        "DIAB_RED": "Schedule an endocrinology consult; review A1C and meds.",
        "GLUCOSE_MONITOR": "Monitor fasting glucose daily and keep a log.",
        "DIET_LOW_GI": "Prioritize low-GI foods and balanced meals.",
        "A1C_TEST": "Get an HbA1c test within 1 month.",
        "DIAB_YELLOW": "Increase fiber; target 25–30g/day.",
        "DIET_FIBER": "Add vegetables, legumes, and whole grains.",
        "FASTING_GLUCOSE_MONTHLY": "Check fasting glucose monthly.",
        "DIAB_GREEN": "Maintain diet and activity; yearly labs.",
        "DIET_MAINTAIN": "Continue balanced diet and hydration.",
        "PRIORITY_COMBO_CARE": "Coordinate heart and diabetes care together."
    }

    return jsonify({
        "heart": {
            "prediction": h_pred,
            "probability": round(h_prob, 4),
            "risk": risk_bucket(h_prob)
        },
        "diabetes": {
            "prediction": d_pred,
            "probability": round(d_prob, 4),
            "risk": risk_bucket(d_prob)
        },
        "care": {
            "overall_level": overall,       # 'red' | 'yellow' | 'green'
            "codes": codes,                 # <-- map these to your predefined RN suggestions
            "suggestions": [suggestions_fallback[c] for c in codes]  # optional/fallback
        }
    })

if __name__ == "__main__":
    # For local dev only; configure prod WSGI (gunicorn/uwsgi) separately.
    app.run(host="0.0.0.0",port=5000,debug=True)
