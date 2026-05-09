"""
Spam Detection Web Application - Standalone Version
Complete web app with built-in model loading and prediction
"""

import os
import sys
import pickle
import re
from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
import warnings

warnings.filterwarnings('ignore')

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Try to import preprocessing, fallback if not available
try:
    from src.data_preprocessing import AdvancedTextPreprocessor

    PREPROCESSOR_AVAILABLE = True
except ImportError:
    PREPROCESSOR_AVAILABLE = False
    print("[WARNING] AdvancedTextPreprocessor not available, using basic preprocessing")

app = Flask(__name__,
            template_folder='templates',
            static_folder='static')
CORS(app)

# Global variables
model = None
feature_extraction = None
preprocessor = None
model_loaded = False

# Fallback stopwords for basic preprocessing
FALLBACK_STOPWORDS = {
    'i', 'me', 'my', 'myself', 'we', 'our', 'ours', 'ourselves', 'you', 'your', 'yours',
    'yourself', 'yourselves', 'he', 'him', 'his', 'himself', 'she', 'her', 'hers', 'herself',
    'it', 'its', 'itself', 'they', 'them', 'their', 'theirs', 'themselves', 'what', 'which',
    'who', 'whom', 'this', 'that', 'these', 'those', 'am', 'is', 'are', 'was', 'were', 'be',
    'been', 'being', 'have', 'has', 'had', 'having', 'do', 'does', 'did', 'doing', 'a', 'an',
    'the', 'and', 'but', 'if', 'or', 'because', 'as', 'until', 'while', 'of', 'at', 'by', 'for',
    'with', 'about', 'against', 'between', 'into', 'through', 'during', 'before', 'after',
    'above', 'below', 'to', 'from', 'up', 'down', 'in', 'out', 'on', 'off', 'over', 'under',
    'again', 'further', 'then', 'once', 'here', 'there', 'when', 'where', 'why', 'how', 'all',
    'any', 'both', 'each', 'few', 'more', 'most', 'other', 'some', 'such', 'no', 'nor', 'not',
    'only', 'own', 'same', 'so', 'than', 'too', 'very', 's', 't', 'can', 'will', 'just', 'don',
    'should', 'now'
}


def load_model():
    """Load the trained model from various possible locations"""
    global model, feature_extraction, preprocessor, model_loaded

    print("=" * 60)
    print("LOADING SPAM DETECTION MODEL")
    print("=" * 60)

    # Possible model locations
    possible_paths = [
        'models/',
        '../models/',
        './models/',
        '',
        '../',
        'src/models/'
    ]

    model_file = 'spam_model.pkl'
    vectorizer_file = 'feature_extraction.pkl'
    preprocessor_file = 'preprocessor.pkl'

    for base_path in possible_paths:
        model_path = os.path.join(base_path, model_file)
        vectorizer_path = os.path.join(base_path, vectorizer_file)

        if os.path.exists(model_path) and os.path.exists(vectorizer_path):
            try:
                print(f"[OK] Found model at: {model_path}")

                # Load vectorizer
                with open(vectorizer_path, 'rb') as f:
                    feature_extraction = pickle.load(f)
                print(f"[OK] Vectorizer loaded")

                # Load model
                with open(model_path, 'rb') as f:
                    model = pickle.load(f)
                print(f"[OK] Model loaded: {type(model).__name__}")

                # Load preprocessor if available
                preprocessor_path = os.path.join(base_path, preprocessor_file)
                if os.path.exists(preprocessor_path) and PREPROCESSOR_AVAILABLE:
                    with open(preprocessor_path, 'rb') as f:
                        preprocessor = pickle.load(f)
                    print(f"[OK] Advanced preprocessor loaded")
                else:
                    print(f"[INFO] Using basic preprocessing")
                    preprocessor = None

                model_loaded = True
                return True

            except Exception as e:
                print(f"[ERROR] Failed to load from {base_path}: {e}")
                continue

    print("[WARNING] No trained model found!")
    print("Please train the model first: python src/train_model.py")
    model_loaded = False
    return False


def preprocess_text_basic(text):
    """Basic text preprocessing without NLTK"""
    if not text or not isinstance(text, str):
        return ""

    # Convert to lowercase
    text = text.lower()

    # Remove URLs
    text = re.sub(r'http\S+|www\S+|https\S+', '', text)

    # Remove email addresses
    text = re.sub(r'\S+@\S+', '', text)

    # Remove numbers
    text = re.sub(r'\d+', '', text)

    # Remove punctuation
    text = re.sub(r'[^\w\s]', '', text)

    # Remove extra whitespace
    text = ' '.join(text.split())

    # Remove stopwords
    words = text.split()
    words = [w for w in words if w not in FALLBACK_STOPWORDS]

    return ' '.join(words)


def preprocess_text(text):
    """Apply appropriate preprocessing based on available components"""
    if not text or not isinstance(text, str):
        return ""

    if preprocessor is not None and PREPROCESSOR_AVAILABLE:
        try:
            # Use advanced preprocessor
            result = preprocessor.transform([text])
            return result[0] if result else text
        except Exception as e:
            print(f"[WARNING] Advanced preprocessing failed: {e}")
            return preprocess_text_basic(text)
    else:
        # Use basic preprocessing
        return preprocess_text_basic(text)


def predict_spam(text):
    """Predict whether a message is spam or ham"""
    if not model_loaded or model is None or feature_extraction is None:
        return {
            'success': False,
            'error': 'Model not loaded. Please train the model first.'
        }

    if not text or not text.strip():
        return {
            'success': False,
            'error': 'Empty text provided'
        }

    try:
        # Preprocess the text
        processed_text = preprocess_text(text)

        # If preprocessing results in empty string, use original
        if not processed_text.strip():
            processed_text = preprocess_text_basic(text)

        # Transform to features
        features = feature_extraction.transform([processed_text])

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
            'success': True,
            'prediction': result,
            'confidence': round(confidence, 2),
            'probability': {
                'spam': round(probabilities[0] * 100, 2),
                'ham': round(probabilities[1] * 100, 2)
            },
            'text_length': len(text),
            'word_count': len(text.split())
        }

    except Exception as e:
        print(f"[ERROR] Prediction failed: {e}")
        import traceback
        traceback.print_exc()
        return {
            'success': False,
            'error': str(e)
        }


@app.route('/')
def index():
    """Serve the main HTML page"""
    return render_template('index.html', model_loaded=model_loaded)


@app.route('/health')
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy' if model_loaded else 'degraded',
        'model_loaded': model_loaded,
        'preprocessor_available': preprocessor is not None
    })


@app.route('/predict', methods=['POST'])
def predict():
    """Prediction endpoint"""
    try:
        data = request.get_json()
        if not data:
            return jsonify({'success': False, 'error': 'No JSON data provided'}), 400

        text = data.get('text', '')
        result = predict_spam(text)

        if result['success']:
            return jsonify(result), 200
        else:
            return jsonify(result), 500

    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/predict/batch', methods=['POST'])
def predict_batch():
    """Batch prediction endpoint"""
    try:
        data = request.get_json()
        if not data or 'texts' not in data:
            return jsonify({'success': False, 'error': 'Missing texts array'}), 400

        texts = data['texts']
        if not isinstance(texts, list):
            return jsonify({'success': False, 'error': 'texts must be an array'}), 400

        results = []
        for text in texts:
            result = predict_spam(text)
            result['text'] = text[:200]
            results.append(result)

        return jsonify({
            'success': True,
            'total': len(texts),
            'predictions': results
        }), 200

    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/stats', methods=['GET'])
def get_stats():
    """Get model statistics"""
    if not model_loaded:
        return jsonify({'success': False, 'error': 'Model not loaded'}), 503

    model_info = {
        'model_type': type(model).__name__,
        'preprocessing': 'Advanced' if preprocessor else 'Basic',
        'model_loaded': model_loaded
    }

    # Get feature count if available
    if hasattr(feature_extraction, 'get_feature_names_out'):
        try:
            model_info['n_features'] = len(feature_extraction.get_feature_names_out())
        except:
            pass

    return jsonify({
        'success': True,
        'model_info': model_info
    })


def main():
    """Main entry point"""
    global model_loaded

    print("=" * 60)
    print("SPAM DETECTION WEB APPLICATION")
    print("=" * 60)

    # Load the model
    load_model()

    if not model_loaded:
        print("\n" + "!" * 60)
        print("WARNING: No model loaded! The application will not work properly.")
        print("Please train the model first using: python src/train_model.py")
        print("!" * 60)

    # Get local IP for sharing
    import socket
    hostname = socket.gethostname()
    try:
        local_ip = socket.gethostbyname(hostname)
    except:
        local_ip = "127.0.0.1"

    print("\n" + "=" * 60)
    print("SERVER RUNNING")
    print("=" * 60)
    print(f"\n  Local access:    http://127.0.0.1:8080")
    print(f"  Local access:    http://localhost:8080")
    print(f"  Network access:  http://{local_ip}:8080")
    print(f"\n  API Endpoints:")
    print(f"    POST /predict     - Single prediction")
    print(f"    POST /predict/batch - Batch prediction")
    print(f"    GET  /health      - Health check")
    print(f"    GET  /stats       - Model statistics")
    print("\n" + "=" * 60)
    print("Press Ctrl+C to stop the server")
    print("=" * 60)

    # Open browser automatically
    import webbrowser
    import threading
    def open_browser():
        import time
        time.sleep(1.5)
        webbrowser.open('http://127.0.0.1:8080')

    threading.Thread(target=open_browser, daemon=True).start()

    # Run the app
    app.run(host='0.0.0.0', port=8080, debug=False, threaded=True)


if __name__ == "__main__":
    main()