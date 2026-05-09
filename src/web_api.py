"""
Spam Detection Web API
=======================
A Flask-based REST API for spam detection that allows remote predictions.
Supports single and batch predictions with JSON responses.

Endpoints:
- GET /              - API information and health check
- GET /health        - Health check endpoint
- POST /predict      - Predict spam for a single message
- POST /predict/batch - Predict spam for multiple messages
- GET /stats         - Get model statistics and information

Author: Spam Detection Team
Version: 1.0
"""

import os
import sys
import pickle
import json
from datetime import datetime
from flask import Flask, request, jsonify, render_template_string
from flask_cors import CORS
import pandas as pd
import numpy as np

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Import preprocessing module
try:
    from src.data_preprocessing import AdvancedTextPreprocessor
except ImportError:
    from data_preprocessing import AdvancedTextPreprocessor

# Initialize Flask app
app = Flask(__name__)
CORS(app)  # Enable CORS for cross-origin requests

# Global variables for model components
model = None
feature_extraction = None
preprocessor = None
model_loaded = False
model_info = {}

# HTML template for the root endpoint
INDEX_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <title>Spam Detection API</title>
    <style>
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            max-width: 900px;
            margin: 50px auto;
            padding: 20px;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: #333;
        }
        .container {
            background: white;
            border-radius: 15px;
            padding: 30px;
            box-shadow: 0 20px 60px rgba(0,0,0,0.3);
        }
        h1 {
            color: #667eea;
            border-bottom: 3px solid #667eea;
            padding-bottom: 10px;
        }
        h2 {
            color: #764ba2;
            margin-top: 25px;
        }
        .endpoint {
            background: #f5f5f5;
            border-left: 4px solid #667eea;
            padding: 10px 15px;
            margin: 15px 0;
            font-family: monospace;
        }
        .method {
            display: inline-block;
            padding: 4px 8px;
            border-radius: 4px;
            font-weight: bold;
            margin-right: 10px;
        }
        .get { background: #61affe; color: white; }
        .post { background: #49cc90; color: white; }
        code {
            background: #e0e0e0;
            padding: 2px 6px;
            border-radius: 4px;
            font-family: monospace;
        }
        pre {
            background: #2d2d2d;
            color: #f8f8f2;
            padding: 15px;
            border-radius: 8px;
            overflow-x: auto;
        }
        .status {
            display: inline-block;
            padding: 4px 12px;
            border-radius: 20px;
            font-weight: bold;
        }
        .online { background: #4CAF50; color: white; }
        .offline { background: #f44336; color: white; }
        .footer {
            margin-top: 30px;
            text-align: center;
            color: #999;
            font-size: 12px;
        }
        .badge {
            display: inline-block;
            background: #667eea;
            color: white;
            padding: 2px 8px;
            border-radius: 12px;
            font-size: 12px;
            margin-left: 10px;
        }
    </style>
</head>
<body>
    <div class="container">
        <h1>🚀 Spam Detection API</h1>
        <p>Machine Learning powered spam detection system</p>

        <div style="margin: 20px 0;">
            <span class="status online">● API Online</span>
            <span class="badge">Version 1.0</span>
        </div>

        <h2>📊 Model Status</h2>
        <div class="endpoint">
            <strong>Status:</strong> {{ "Loaded" if model_loaded else "Not Loaded" }}<br>
            <strong>Model Type:</strong> {{ model_info.get('model_type', 'Unknown') }}<br>
            <strong>Preprocessing:</strong> {{ model_info.get('preprocessing', 'Unknown') }}<br>
            <strong>Features:</strong> {{ model_info.get('n_features', 'N/A') }}<br>
            <strong>Loaded at:</strong> {{ model_info.get('loaded_at', 'N/A') }}
        </div>

        <h2>🔧 API Endpoints</h2>

        <div class="endpoint">
            <span class="method get">GET</span>
            <strong>/</strong>
            <span style="color: #666;"> - API information (this page)</span>
        </div>

        <div class="endpoint">
            <span class="method get">GET</span>
            <strong>/health</strong>
            <span style="color: #666;"> - Health check endpoint</span>
        </div>

        <div class="endpoint">
            <span class="method post">POST</span>
            <strong>/predict</strong>
            <span style="color: #666;"> - Predict spam for a single message</span>
        </div>

        <div class="endpoint">
            <span class="method post">POST</span>
            <strong>/predict/batch</strong>
            <span style="color: #666;"> - Predict spam for multiple messages</span>
        </div>

        <div class="endpoint">
            <span class="method get">GET</span>
            <strong>/stats</strong>
            <span style="color: #666;"> - Get model statistics</span>
        </div>

        <h2>📖 Example Usage</h2>

        <h3>Single Prediction</h3>
        <pre>
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "Congratulations! You won $1000! Click here to claim."}'
        </pre>

        <h3>Response Format</h3>
        <pre>
{
  "success": true,
  "prediction": "SPAM",
  "confidence": 98.5,
  "probability": {
    "spam": 98.5,
    "ham": 1.5
  },
  "text_length": 58,
  "word_count": 9,
  "timestamp": "2024-01-15T10:30:00"
}
        </pre>

        <h3>Batch Prediction</h3>
        <pre>
curl -X POST http://localhost:5000/predict/batch \
  -H "Content-Type: application/json" \
  -d '{"texts": ["Win a free iPhone!", "Meeting at 10 AM tomorrow"]}'
        </pre>

        <h2>🐍 Python Client Example</h2>
        <pre>
import requests

# Single prediction
response = requests.post(
    "http://localhost:5000/predict",
    json={"text": "You have won a lottery prize!"}
)
result = response.json()
print(f"Prediction: {result['prediction']}")
print(f"Confidence: {result['confidence']}%")

# Batch prediction
response = requests.post(
    "http://localhost:5000/predict/batch",
    json={"texts": ["Message 1", "Message 2", "Message 3"]}
)
results = response.json()
for r in results['predictions']:
    print(f"{r['text'][:50]}... -> {r['prediction']}")
        </pre>

        <div class="footer">
            Powered by Machine Learning | Spam Detection System v2.0
        </div>
    </div>
</body>
</html>
"""


def load_model(models_dir='models'):
    """
    Load the trained model, feature extractor, and preprocessor.

    Parameters:
    -----------
    models_dir : str
        Directory containing model files

    Returns:
    --------
    tuple : (model, feature_extraction, preprocessor, success)
    """
    global model_loaded, model_info

    # Check for model files in multiple locations
    possible_paths = [
        models_dir,
        '../models',
        './models',
        '.',
        '..'
    ]

    model_paths = ['feature_extraction.pkl', 'spam_model.pkl', 'preprocessor.pkl']

    loaded = {
        'feature_extraction': None,
        'model': None,
        'preprocessor': None
    }

    for base_path in possible_paths:
        feature_path = os.path.join(base_path, 'feature_extraction.pkl')
        model_path = os.path.join(base_path, 'spam_model.pkl')
        preprocessor_path = os.path.join(base_path, 'preprocessor.pkl')

        if os.path.exists(feature_path) and os.path.exists(model_path):
            try:
                with open(feature_path, 'rb') as f:
                    loaded['feature_extraction'] = pickle.load(f)
                with open(model_path, 'rb') as f:
                    loaded['model'] = pickle.load(f)

                if os.path.exists(preprocessor_path):
                    with open(preprocessor_path, 'rb') as f:
                        loaded['preprocessor'] = pickle.load(f)

                print(f"[OK] Model loaded from {base_path}")
                break

            except Exception as e:
                print(f"[ERROR] Failed to load from {base_path}: {e}")
                continue

    if loaded['model'] is None or loaded['feature_extraction'] is None:
        print("[ERROR] Could not load model. Please train the model first.")
        return None, None, None, False

    # Get feature count if available
    n_features = 0
    if hasattr(loaded['feature_extraction'], 'get_feature_names_out'):
        try:
            n_features = len(loaded['feature_extraction'].get_feature_names_out())
        except:
            pass

    model_info = {
        'model_type': type(loaded['model']).__name__,
        'preprocessing': 'Advanced' if loaded['preprocessor'] else 'Basic',
        'n_features': n_features,
        'loaded_at': datetime.now().isoformat()
    }

    model_loaded = True
    return loaded['model'], loaded['feature_extraction'], loaded['preprocessor'], True


def preprocess_text(text, preprocessor):
    """
    Apply preprocessing to input text.

    Parameters:
    -----------
    text : str
        Input text to preprocess
    preprocessor : object
        Preprocessor instance

    Returns:
    --------
    str : Preprocessed text
    """
    if not text or not isinstance(text, str):
        return ""

    if preprocessor:
        try:
            processed = preprocessor.transform([text])
            return processed[0] if processed else text
        except Exception as e:
            print(f"[WARNING] Preprocessing failed: {e}")
            return text.lower()
    else:
        return text.lower()


def extract_features(text, feature_extraction, preprocessor=None):
    """
    Extract features from preprocessed text.

    Parameters:
    -----------
    text : str
        Input text
    feature_extraction : TfidfVectorizer
        Fitted TF-IDF vectorizer
    preprocessor : object, optional
        Preprocessor instance

    Returns:
    --------
    array : Feature vector
    """
    processed = preprocess_text(text, preprocessor)
    return feature_extraction.transform([processed])


def predict_single(text, model, feature_extraction, preprocessor=None):
    """
    Predict whether a single message is spam or ham.

    Parameters:
    -----------
    text : str
        Input message text
    model : sklearn model
        Trained model
    feature_extraction : TfidfVectorizer
        Fitted TF-IDF vectorizer
    preprocessor : object, optional
        Preprocessor instance

    Returns:
    --------
    dict : Prediction results
    """
    if not text or not text.strip():
        return {
            'success': False,
            'error': 'Empty text provided'
        }

    try:
        # Extract features
        features = extract_features(text, feature_extraction, preprocessor)

        # Make prediction
        prediction = model.predict(features)[0]
        probabilities = model.predict_proba(features)[0]

        # Format result
        if prediction == 1:  # Ham
            result = "HAM"
            confidence = probabilities[1] * 100
        else:  # Spam
            result = "SPAM"
            confidence = probabilities[0] * 100

        return {
            'success': True,
            'prediction': result,
            'confidence': round(confidence, 2),
            'probability': {
                'spam': round(probabilities[0] * 100, 2),
                'ham': round(probabilities[1] * 100, 2)
            },
            'text_length': len(text),
            'word_count': len(text.split()),
            'timestamp': datetime.now().isoformat()
        }

    except Exception as e:
        return {
            'success': False,
            'error': str(e)
        }


def predict_batch(texts, model, feature_extraction, preprocessor=None):
    """
    Predict for multiple messages.

    Parameters:
    -----------
    texts : list
        List of message texts
    model : sklearn model
        Trained model
    feature_extraction : TfidfVectorizer
        Fitted TF-IDF vectorizer
    preprocessor : object, optional
        Preprocessor instance

    Returns:
    --------
    dict : Batch prediction results
    """
    results = []
    success_count = 0
    error_count = 0

    for text in texts:
        result = predict_single(text, model, feature_extraction, preprocessor)
        result['text'] = text[:200]  # Truncate long texts
        results.append(result)

        if result['success']:
            success_count += 1
        else:
            error_count += 1

    # Calculate summary statistics
    if success_count > 0:
        spam_count = sum(1 for r in results if r.get('success') and r.get('prediction') == 'SPAM')
        ham_count = sum(1 for r in results if r.get('success') and r.get('prediction') == 'HAM')
    else:
        spam_count = 0
        ham_count = 0

    return {
        'success': True,
        'total': len(texts),
        'successful': success_count,
        'errors': error_count,
        'spam_count': spam_count,
        'ham_count': ham_count,
        'predictions': results,
        'timestamp': datetime.now().isoformat()
    }


@app.route('/')
def index():
    """Root endpoint - API information"""
    return render_template_string(INDEX_TEMPLATE, model_loaded=model_loaded, model_info=model_info)


@app.route('/health')
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy' if model_loaded else 'degraded',
        'model_loaded': model_loaded,
        'timestamp': datetime.now().isoformat(),
        'version': '1.0'
    })


@app.route('/predict', methods=['POST'])
def predict():
    """
    Predict spam for a single message.

    Expected JSON body:
    {
        "text": "Your message here"
    }
    """
    if not model_loaded:
        return jsonify({
            'success': False,
            'error': 'Model not loaded. Please train the model first.'
        }), 503

    # Get request data
    if not request.is_json:
        return jsonify({
            'success': False,
            'error': 'Content-Type must be application/json'
        }), 400

    data = request.get_json()

    if 'text' not in data:
        return jsonify({
            'success': False,
            'error': 'Missing required field: "text"'
        }), 400

    text = data['text'].strip()

    if not text:
        return jsonify({
            'success': False,
            'error': 'Text cannot be empty'
        }), 400

    # Make prediction
    result = predict_single(text, model, feature_extraction, preprocessor)

    if result['success']:
        return jsonify(result), 200
    else:
        return jsonify(result), 500


@app.route('/predict/batch', methods=['POST'])
def predict_batch_endpoint():
    """
    Predict spam for multiple messages.

    Expected JSON body:
    {
        "texts": ["Message 1", "Message 2", "Message 3"]
    }
    """
    if not model_loaded:
        return jsonify({
            'success': False,
            'error': 'Model not loaded. Please train the model first.'
        }), 503

    if not request.is_json:
        return jsonify({
            'success': False,
            'error': 'Content-Type must be application/json'
        }), 400

    data = request.get_json()

    if 'texts' not in data:
        return jsonify({
            'success': False,
            'error': 'Missing required field: "texts"'
        }), 400

    texts = data['texts']

    if not isinstance(texts, list):
        return jsonify({
            'success': False,
            'error': '"texts" must be an array'
        }), 400

    if len(texts) == 0:
        return jsonify({
            'success': False,
            'error': 'Texts array cannot be empty'
        }), 400

    # Limit batch size to prevent abuse
    if len(texts) > 100:
        return jsonify({
            'success': False,
            'error': 'Batch size cannot exceed 100 messages'
        }), 400

    # Make predictions
    result = predict_batch(texts, model, feature_extraction, preprocessor)
    return jsonify(result), 200


@app.route('/stats', methods=['GET'])
def get_stats():
    """Get model statistics and information"""
    if not model_loaded:
        return jsonify({
            'success': False,
            'error': 'Model not loaded'
        }), 503

    return jsonify({
        'success': True,
        'model_info': model_info,
        'model_loaded': model_loaded,
        'timestamp': datetime.now().isoformat()
    })


def main():
    """Main entry point for the web API"""
    global model, feature_extraction, preprocessor, model_loaded

    print("=" * 60)
    print("SPAM DETECTION WEB API")
    print("=" * 60)
    print("\nStarting web server...")

    # Load model
    print("\n[INFO] Loading model...")
    model, feature_extraction, preprocessor, model_loaded = load_model()

    if not model_loaded:
        print("\n[WARNING] Model not found!")
        print("Please train the model first using: python src/train_model.py")
        print("\nThe API will still run but predictions will not work.")
    else:
        print(f"\n[OK] Model loaded successfully!")
        print(f"  Model Type: {model_info.get('model_type', 'Unknown')}")
        print(f"  Preprocessing: {model_info.get('preprocessing', 'Unknown')}")
        print(f"  Features: {model_info.get('n_features', 'N/A')}")

    print("\n" + "=" * 60)
    print("API ENDPOINTS")
    print("=" * 60)
    print("\n  GET  /            - API information")
    print("  GET  /health      - Health check")
    print("  POST /predict     - Single prediction")
    print("  POST /predict/batch - Batch prediction")
    print("  GET  /stats       - Model statistics")
    print("\n" + "=" * 60)
    print("\nStarting Flask server on http://127.0.0.1:5000")
    print("Press Ctrl+C to stop the server")
    print("=" * 60)

    # Run the Flask app
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)


def run_with_host(host='0.0.0.0', port=5000, debug=False):
    """
    Run the API with custom host and port.

    Parameters:
    -----------
    host : str
        Host to bind to (default: 0.0.0.0 for all interfaces)
    port : int
        Port to listen on (default: 5000)
    debug : bool
        Enable debug mode (default: False)
    """
    global model, feature_extraction, preprocessor, model_loaded

    print("=" * 60)
    print("SPAM DETECTION WEB API")
    print("=" * 60)

    # Load model
    print("\n[INFO] Loading model...")
    model, feature_extraction, preprocessor, model_loaded = load_model()

    if not model_loaded:
        print("\n[WARNING] Model not found!")
    else:
        print(f"\n[OK] Model loaded successfully!")

    print(f"\nStarting server on http://{host}:{port}")
    app.run(host=host, port=port, debug=debug, threaded=True)


if __name__ == "__main__":
    main()