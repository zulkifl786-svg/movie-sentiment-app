import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import joblib
from flask import Flask, request, jsonify
from preprocessor import clean_text

app = Flask(__name__)
model = joblib.load(Path(__file__).parent / "model.joblib")


@app.route("/api/predict", methods=["POST"])
@app.route("/api/index", methods=["POST"])
@app.route("/predict", methods=["POST"])
def predict():
   text = (request.get_json(silent=True) or {}).get("text", "").strip()[:3000]
    if not text:
        return jsonify({"error": "Please enter a review"}), 400
    cleaned = clean_text(text)
    label = model.predict([cleaned])[0]
    probs = dict(zip(model.classes_, model.predict_proba([cleaned])[0].round(3).tolist()))
    return jsonify({"sentiment": label, "probabilities": probs})


if __name__ == "__main__":
    app.run(port=5000)
