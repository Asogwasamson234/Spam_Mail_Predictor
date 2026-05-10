"""
Spam Detection Web Application - Production Entry Point
"""

import os
import sys
import pickle
import re
from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
import warnings

warnings.filterwarnings("ignore")

# For NLTK in production
import nltk

try:
    nltk.data.find("tokenizers/punkt")
except LookupError:
    nltk.download("punkt")
    nltk.download("stopwords")
    nltk.download("wordnet")

app = Flask(
    __name__, template_folder="web_app/templates", static_folder="web_app/static"
)
CORS(app)

# Global variables
model = None
feature_extraction = None
model_loaded = False


def load_model():
    """Load the trained model from models directory"""
    global model, feature_extraction, model_loaded

    print("Loading spam detection model...")

    model_path = "models/spam_model.pkl"
    vectorizer_path = "models/feature_extraction.pkl"

    if os.path.exists(model_path) and os.path.exists(vectorizer_path):
        try:
            with open(vectorizer_path, "rb") as f:
                feature_extraction = pickle.load(f)
            with open(model_path, "rb") as f:
                model = pickle.load(f)
            model_loaded = True
            print("✅ Model loaded successfully!")
            return True
        except Exception as e:
            print(f"❌ Error loading model: {e}")

    print("⚠️ No model found. Please train first.")
    model_loaded = False
    return False


# Load model at startup
load_model()


def preprocess_text_basic(text):
    """Basic text preprocessing without NLTK"""
    if not text or not isinstance(text, str):
        return ""

    text = text.lower()
    text = re.sub(r"http\S+|www\S+|https\S+", "", text)
    text = re.sub(r"\S+@\S+", "", text)
    text = re.sub(r"\d+", "", text)
    text = re.sub(r"[^\w\s]", "", text)
    text = " ".join(text.split())

    # Simple stopwords removal
    stopwords = {
        "i",
        "me",
        "my",
        "you",
        "your",
        "he",
        "she",
        "it",
        "they",
        "the",
        "a",
        "an",
        "and",
        "or",
        "but",
        "of",
        "to",
        "for",
    }
    words = [w for w in text.split() if w not in stopwords]
    return " ".join(words)


def predict_spam(text):
    """Predict whether a message is spam or ham"""
    if not model_loaded:
        return {"success": False, "error": "Model not loaded"}

    if not text or not text.strip():
        return {"success": False, "error": "Empty text provided"}

    try:
        processed = preprocess_text_basic(text)
        features = feature_extraction.transform([processed])
        prediction = model.predict(features)[0]
        probabilities = model.predict_proba(features)[0]

        if prediction == 1:
            result = "HAM"
            confidence = probabilities[1] * 100
        else:
            result = "SPAM"
            confidence = probabilities[0] * 100

        return {
            "success": True,
            "prediction": result,
            "confidence": round(confidence, 2),
            "probability": {
                "spam": round(probabilities[0] * 100, 2),
                "ham": round(probabilities[1] * 100, 2),
            },
            "text_length": len(text),
            "word_count": len(text.split()),
        }
    except Exception as e:
        return {"success": False, "error": str(e)}


@app.route("/")
def index():
    """Serve the main HTML page"""
    return render_template("index.html", model_loaded=model_loaded)


@app.route("/health")
def health_check():
    """Health check endpoint"""
    return jsonify({"status": "healthy" if model_loaded else "degraded"})


@app.route("/predict", methods=["POST"])
def predict():
    """Prediction endpoint"""
    try:
        data = request.get_json()
        text = data.get("text", "")
        result = predict_spam(text)
        return jsonify(result), 200 if result["success"] else 500
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8080))
    app.run(host="0.0.0.0", port=port)
