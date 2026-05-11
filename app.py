"""
Spam Detection Web Application - Production Entry Point
Fixed for Render deployment with NLTK handling
"""

import os
import sys
import pickle
import re
import warnings

warnings.filterwarnings("ignore")

from flask import Flask, render_template, request, jsonify
from flask_cors import CORS


# ============================================
# NLTK SETUP WITH FALLBACKS
# ============================================
def setup_nltk():
    """Setup NLTK with proper error handling"""
    try:
        import nltk

        print("✅ NLTK imported successfully")

        # Set NLTK data path (use /tmp for Render since it has write permissions)
        nltk_data_path = "/tmp/nltk_data"
        if not os.path.exists(nltk_data_path):
            os.makedirs(nltk_data_path)

        # Add to NLTK's data path
        if nltk_data_path not in nltk.data.path:
            nltk.data.path.insert(0, nltk_data_path)

        # Download required data (only if not already present)
        try:
            nltk.data.find("tokenizers/punkt")
            print("✅ NLTK punkt already available")
        except LookupError:
            print("📥 Downloading NLTK punkt...")
            nltk.download("punkt", download_dir=nltk_data_path, quiet=True)
            print("✅ NLTK punkt downloaded")

        try:
            nltk.data.find("corpora/stopwords")
            print("✅ NLTK stopwords already available")
        except LookupError:
            print("📥 Downloading NLTK stopwords...")
            nltk.download("stopwords", download_dir=nltk_data_path, quiet=True)
            print("✅ NLTK stopwords downloaded")

        try:
            nltk.data.find("corpora/wordnet")
            print("✅ NLTK wordnet already available")
        except LookupError:
            print("📥 Downloading NLTK wordnet...")
            nltk.download("wordnet", download_dir=nltk_data_path, quiet=True)
            print("✅ NLTK wordnet downloaded")

        return True

    except ImportError:
        print("⚠️ NLTK not installed. Using fallback preprocessing.")
        return False
    except Exception as e:
        print(f"⚠️ NLTK setup error: {e}. Using fallback preprocessing.")
        return False


# Run NLTK setup
NLTK_AVAILABLE = setup_nltk()

# ============================================
# APP SETUP
# ============================================
app = Flask(
    __name__, template_folder="web_app/templates", static_folder="web_app/static"
)
CORS(app)

# ============================================
# CONFIGURATION
# ============================================
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
PORT = int(os.environ.get("PORT", 8080))
MODEL_PATH = os.environ.get(
    "MODEL_PATH", os.path.join(ROOT_DIR, "models", "spam_model.pkl")
)
VECTORIZER_PATH = os.environ.get(
    "VECTORIZER_PATH", os.path.join(ROOT_DIR, "models", "feature_extraction.pkl")
)
DEBUG_MODE = os.environ.get("DEBUG", "False").lower() == "true"

print(f"\n{'=' * 60}")
print("SPAM DETECTION APP - RENDER DEPLOYMENT")
print(f"{'=' * 60}")
print(f"✅ Root directory: {ROOT_DIR}")
print(f"✅ NLTK available: {NLTK_AVAILABLE}")
print(f"✅ Model path: {MODEL_PATH}")
print(f"✅ Vectorizer path: {VECTORIZER_PATH}")
print(f"✅ Debug mode: {DEBUG_MODE}")
print(f"{'=' * 60}\n")

# ============================================
# FALLBACK STOPWORDS (if NLTK fails)
# ============================================
FALLBACK_STOPWORDS = {
    "i",
    "me",
    "my",
    "myself",
    "we",
    "our",
    "ours",
    "ourselves",
    "you",
    "your",
    "yours",
    "yourself",
    "yourselves",
    "he",
    "him",
    "his",
    "himself",
    "she",
    "her",
    "hers",
    "herself",
    "it",
    "its",
    "itself",
    "they",
    "them",
    "their",
    "theirs",
    "themselves",
    "what",
    "which",
    "who",
    "whom",
    "this",
    "that",
    "these",
    "those",
    "am",
    "is",
    "are",
    "was",
    "were",
    "be",
    "been",
    "being",
    "have",
    "has",
    "had",
    "having",
    "do",
    "does",
    "did",
    "doing",
    "a",
    "an",
    "the",
    "and",
    "but",
    "if",
    "or",
    "because",
    "as",
    "until",
    "while",
    "of",
    "at",
    "by",
    "for",
    "with",
    "about",
    "against",
    "between",
    "into",
    "through",
    "during",
    "before",
    "after",
    "above",
    "below",
    "to",
    "from",
    "up",
    "down",
    "in",
    "out",
    "on",
    "off",
    "over",
    "under",
    "again",
    "further",
    "then",
    "once",
    "here",
    "there",
    "when",
    "where",
    "why",
    "how",
    "all",
    "any",
    "both",
    "each",
    "few",
    "more",
    "most",
    "other",
    "some",
    "such",
    "no",
    "nor",
    "not",
    "only",
    "own",
    "same",
    "so",
    "than",
    "too",
    "very",
    "s",
    "t",
    "can",
    "will",
    "just",
    "don",
    "should",
    "now",
}

# ============================================
# LOAD MODEL
# ============================================
model = None
feature_extraction = None
model_loaded = False


def load_model():
    """Load the trained model from models directory"""
    global model, feature_extraction, model_loaded

    print("🔍 Loading spam detection model...")

    # Check if model files exist
    if not os.path.exists(MODEL_PATH):
        print(f"❌ Model not found at: {MODEL_PATH}")
        print(
            f"📁 Directory contents: {os.listdir(os.path.dirname(MODEL_PATH)) if os.path.exists(os.path.dirname(MODEL_PATH)) else 'Directory not found'}"
        )
        return False

    if not os.path.exists(VECTORIZER_PATH):
        print(f"❌ Vectorizer not found at: {VECTORIZER_PATH}")
        return False

    try:
        with open(VECTORIZER_PATH, "rb") as f:
            feature_extraction = pickle.load(f)
        print("✅ Vectorizer loaded")

        with open(MODEL_PATH, "rb") as f:
            model = pickle.load(f)
        print(f"✅ Model loaded: {type(model).__name__}")

        model_loaded = True
        return True

    except Exception as e:
        print(f"❌ Error loading model: {e}")
        import traceback

        traceback.print_exc()
        return False


# Load model
load_model()


# ============================================
# TEXT PREPROCESSING
# ============================================
def preprocess_text_basic(text):
    """Basic text preprocessing (works without NLTK)"""
    if not text or not isinstance(text, str):
        return ""

    # Convert to lowercase
    text = text.lower()

    # Remove URLs
    text = re.sub(r"http\S+|www\S+|https\S+", "", text)

    # Remove email addresses
    text = re.sub(r"\S+@\S+", "", text)

    # Remove numbers
    text = re.sub(r"\d+", "", text)

    # Remove punctuation
    text = re.sub(r"[^\w\s]", "", text)

    # Remove extra whitespace
    text = " ".join(text.split())

    # Remove stopwords
    words = text.split()
    words = [w for w in words if w not in FALLBACK_STOPWORDS]

    return " ".join(words)


def preprocess_text_advanced(text):
    """Advanced preprocessing using NLTK (if available)"""
    if not text or not isinstance(text, str):
        return ""

    try:
        import nltk
        from nltk.corpus import stopwords

        # Basic cleaning
        text = text.lower()
        text = re.sub(r"http\S+|www\S+|https\S+", "", text)
        text = re.sub(r"\S+@\S+", "", text)
        text = re.sub(r"\d+", "", text)
        text = re.sub(r"[^\w\s]", "", text)

        # Tokenize
        tokens = nltk.word_tokenize(text)

        # Remove stopwords
        stop_words = set(stopwords.words("english"))
        tokens = [t for t in tokens if t not in stop_words and len(t) > 2]

        return " ".join(tokens)

    except Exception as e:
        print(f"⚠️ Advanced preprocessing failed: {e}")
        return preprocess_text_basic(text)


def preprocess_text(text):
    """Main preprocessing function - chooses method automatically"""
    if NLTK_AVAILABLE:
        return preprocess_text_advanced(text)
    else:
        return preprocess_text_basic(text)


# ============================================
# PREDICTION FUNCTION
# ============================================
def predict_spam(text):
    """Predict whether a message is spam or ham"""
    if not model_loaded:
        return {
            "success": False,
            "error": "Model not loaded. Please train the model first.",
        }

    if not text or not text.strip():
        return {"success": False, "error": "Empty text provided"}

    try:
        # Preprocess the text
        processed = preprocess_text(text)

        # If preprocessing yields empty string, use basic preprocessing
        if not processed.strip():
            processed = preprocess_text_basic(text)

        # Transform to features
        features = feature_extraction.transform([processed])

        # Make prediction
        prediction = model.predict(features)[0]
        probabilities = model.predict_proba(features)[0]

        # Format result (spam=0, ham=1 in our encoding)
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
            "preprocessing": "advanced" if NLTK_AVAILABLE else "basic",
        }

    except Exception as e:
        print(f"❌ Prediction error: {e}")
        import traceback

        traceback.print_exc()
        return {"success": False, "error": str(e)}


# ============================================
# ROUTES
# ============================================
@app.route("/")
def index():
    """Serve the main HTML page"""
    try:
        return render_template("index.html", model_loaded=model_loaded)
    except Exception as e:
        return f"Error loading template: {e}", 500


@app.route("/health")
def health_check():
    """Health check endpoint"""
    return jsonify(
        {
            "status": "healthy" if model_loaded else "degraded",
            "model_loaded": model_loaded,
            "nltk_available": NLTK_AVAILABLE,
            "root_dir": ROOT_DIR,
        }
    )


@app.route("/predict", methods=["POST"])
def predict():
    """Prediction endpoint"""
    try:
        data = request.get_json()
        if not data:
            return jsonify({"success": False, "error": "No JSON data provided"}), 400

        text = data.get("text", "")
        result = predict_spam(text)

        if result["success"]:
            return jsonify(result), 200
        else:
            return jsonify(result), 500

    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/stats", methods=["GET"])
def get_stats():
    """Get model statistics"""
    if not model_loaded:
        return jsonify({"success": False, "error": "Model not loaded"}), 503

    return jsonify(
        {
            "success": True,
            "model_loaded": model_loaded,
            "nltk_available": NLTK_AVAILABLE,
            "model_type": type(model).__name__ if model else "None",
        }
    )


# ============================================
# MAIN ENTRY POINT
# ============================================
if __name__ == "__main__":
    print(f"\n{'=' * 60}")
    print("🚀 STARTING SPAM DETECTION WEB APP")
    print(f"{'=' * 60}")
    print(f"📍 Port: {PORT}")
    print(f"🌐 URL: http://0.0.0.0:{PORT}")
    print(f"{'=' * 60}\n")

    app.run(host="0.0.0.0", port=PORT, debug=DEBUG_MODE)
