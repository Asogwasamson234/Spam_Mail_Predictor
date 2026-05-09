import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
import os
import sys
import re
import nltk
import shutil
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
import warnings

warnings.filterwarnings('ignore')

# Set encoding for Windows console
if sys.platform == 'win32':
    import io

    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')


def setup_nltk():
    """
    Setup NLTK data path and download required data if not present.
    Uses a local 'nltk_data' directory in the project to avoid permission issues.
    """
    # Get the project root directory
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    nltk_data_path = os.path.join(project_root, 'nltk_data')

    # Add to NLTK data path if not already there
    if nltk_data_path not in nltk.data.path:
        nltk.data.path.insert(0, nltk_data_path)

    # Create nltk_data directory if it doesn't exist
    if not os.path.exists(nltk_data_path):
        os.makedirs(nltk_data_path)
        print(f"[INFO] Created NLTK data directory: {nltk_data_path}")

    # List of required NLTK resources with their paths
    required_resources = [
        ('tokenizers/punkt', 'punkt'),
        ('corpora/stopwords', 'stopwords'),
        ('corpora/wordnet', 'wordnet'),
        ('corpora/omw-1.4', 'omw-1.4')
    ]

    # Check and download missing resources
    for resource_path, resource_name in required_resources:
        try:
            # Try to find the resource
            nltk.data.find(resource_path)
            print(f"[OK] NLTK resource '{resource_name}' found")
        except LookupError:
            print(f"[INFO] Downloading NLTK resource '{resource_name}'...")
            try:
                # Remove any existing corrupted files
                resource_dir = os.path.join(nltk_data_path, resource_path.split('/')[0])
                if os.path.exists(resource_dir):
                    print(f"  Cleaning up existing {resource_name} files...")
                    try:
                        shutil.rmtree(resource_dir)
                    except Exception as e:
                        print(f"  Could not clean up: {e}")

                # Download with specific download directory
                nltk.download(resource_name, download_dir=nltk_data_path, quiet=False)
                print(f"[OK] Successfully downloaded '{resource_name}'")
            except Exception as e:
                print(f"[WARNING] Could not download '{resource_name}': {e}")
                print(f"   You may need to download it manually:")
                print(
                    f"   python -c \"import nltk; nltk.download('{resource_name}', download_dir='{nltk_data_path}')\"")

    # Verify downloads
    print("\n[INFO] Verifying NLTK downloads...")
    for resource_path, resource_name in required_resources:
        try:
            nltk.data.find(resource_path)
            print(f"  ✓ {resource_name}")
        except LookupError:
            print(f"  ✗ {resource_name} - Not available")


# Run NLTK setup
try:
    setup_nltk()
except Exception as e:
    print(f"[WARNING] NLTK setup had issues: {e}")
    print("The system will use fallback methods for text processing.")

# Define dataset paths - USING RELATIVE PATHS
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENRON_PATH = os.path.join(PROJECT_ROOT, "data_sets", "enron_spam_data.csv")
SPAM_PATH = os.path.join(PROJECT_ROOT, "data_sets", "spam_original.csv")

# Alternative paths
ENRON_PATH_ALT = "data_sets/enron_spam_data.csv"
SPAM_PATH_ALT = "data_sets/spam_original.csv"


class AdvancedTextPreprocessor:
    """
    Advanced text preprocessor with stemming and lemmatization capabilities
    """

    def __init__(self,
                 use_stemming=False,
                 use_lemmatization=True,
                 remove_stopwords=True,
                 remove_numbers=True,
                 remove_punctuation=True,
                 lowercase=True,
                 min_word_length=2):
        """
        Initialize the preprocessor with specified options.
        """
        self.use_stemming = use_stemming
        self.use_lemmatization = use_lemmatization
        self.remove_stopwords = remove_stopwords
        self.remove_numbers = remove_numbers
        self.remove_punctuation = remove_punctuation
        self.lowercase = lowercase
        self.min_word_length = min_word_length

        # Initialize stemmer and lemmatizer
        self.stemmer = None
        self.lemmatizer = None

        try:
            if use_stemming:
                self.stemmer = PorterStemmer()
        except Exception as e:
            print(f"[WARNING] Could not initialize stemmer: {e}")
            self.use_stemming = False

        try:
            if use_lemmatization:
                self.lemmatizer = WordNetLemmatizer()
        except Exception as e:
            print(f"[WARNING] Could not initialize lemmatizer: {e}")
            self.use_lemmatization = False

        # Initialize stopwords
        self.stop_words = set()
        if remove_stopwords:
            try:
                self.stop_words = set(stopwords.words('english'))
                # Add custom spam-related stopwords
                custom_stops = {'subject', 're', 'fw', 'fwd', 'hi', 'hello', 'dear'}
                self.stop_words.update(custom_stops)
            except Exception as e:
                print(f"[WARNING] Could not load stopwords: {e}")
                print("   Using fallback English stopwords list")
                # Fallback to basic stopwords if NLTK fails
                default_stops = {'i', 'me', 'my', 'myself', 'we', 'our', 'ours', 'ourselves', 'you',
                                 'your', 'yours', 'yourself', 'yourselves', 'he', 'him', 'his', 'himself',
                                 'she', 'her', 'hers', 'herself', 'it', 'its', 'itself', 'they', 'them',
                                 'their', 'theirs', 'themselves', 'what', 'which', 'who', 'whom', 'this',
                                 'that', 'these', 'those', 'am', 'is', 'are', 'was', 'were', 'be', 'been',
                                 'being', 'have', 'has', 'had', 'having', 'do', 'does', 'did', 'doing', 'a',
                                 'an', 'the', 'and', 'but', 'if', 'or', 'because', 'as', 'until', 'while',
                                 'of', 'at', 'by', 'for', 'with', 'about', 'against', 'between', 'into',
                                 'through', 'during', 'before', 'after', 'above', 'below', 'to', 'from',
                                 'up', 'down', 'in', 'out', 'on', 'off', 'over', 'under', 'again', 'further',
                                 'then', 'once', 'here', 'there', 'when', 'where', 'why', 'how', 'all', 'any',
                                 'both', 'each', 'few', 'more', 'most', 'other', 'some', 'such', 'no', 'nor',
                                 'not', 'only', 'own', 'same', 'so', 'than', 'too', 'very', 's', 't', 'can',
                                 'will', 'just', 'don', 'should', 'now'}
                self.stop_words = default_stops
                self.stop_words.update(custom_stops)

    def clean_text(self, text):
        """
        Basic text cleaning operations.
        """
        if not isinstance(text, str):
            text = str(text)

        # Convert to lowercase if specified
        if self.lowercase:
            text = text.lower()

        # Remove HTML tags
        text = re.sub(r'<.*?>', ' ', text)

        # Replace URLs with placeholder
        text = re.sub(r'http\S+|www\S+|https\S+', 'URL', text)

        # Replace email addresses with placeholder
        text = re.sub(r'\S+@\S+', 'EMAIL', text)

        # Remove numbers if specified
        if self.remove_numbers:
            text = re.sub(r'\d+', '', text)

        # Remove punctuation if specified
        if self.remove_punctuation:
            text = re.sub(r'[^\w\s]', '', text)

        # Remove extra whitespace
        text = ' '.join(text.split())

        return text

    def tokenize_and_process(self, text):
        """
        Tokenize text and apply stemming/lemmatization.
        """
        try:
            # Tokenize - try NLTK first, fallback to simple split
            try:
                tokens = nltk.word_tokenize(text)
            except (LookupError, Exception):
                # If NLTK tokenizer is not available, use simple split
                tokens = text.split()

            # Remove stopwords
            if self.remove_stopwords and self.stop_words:
                tokens = [token for token in tokens if token not in self.stop_words]

            # Remove short words
            tokens = [token for token in tokens if len(token) >= self.min_word_length]

            # Apply lemmatization (if enabled)
            if self.use_lemmatization and self.lemmatizer:
                try:
                    tokens = [self.lemmatizer.lemmatize(token) for token in tokens]
                except Exception:
                    pass  # Skip lemmatization if it fails

            # Apply stemming (if enabled)
            if self.use_stemming and self.stemmer:
                try:
                    tokens = [self.stemmer.stem(token) for token in tokens]
                except Exception:
                    pass  # Skip stemming if it fails

            return tokens

        except Exception as e:
            print(f"[WARNING] Tokenization error: {e}")
            return text.split()

    def transform(self, X):
        """
        Transform text data using the preprocessing pipeline.
        """
        processed_texts = []

        for text in X:
            try:
                # Clean text
                cleaned = self.clean_text(text)

                # Skip empty text
                if not cleaned.strip():
                    processed_texts.append('')
                    continue

                # Tokenize and process
                tokens = self.tokenize_and_process(cleaned)

                # Join tokens back into string
                processed_texts.append(' '.join(tokens))
            except Exception as e:
                print(f"Error processing text: {e}")
                processed_texts.append('')

        return processed_texts

    def get_info(self):
        """
        Get preprocessing configuration info.
        """
        return {
            'use_stemming': self.use_stemming,
            'use_lemmatization': self.use_lemmatization,
            'remove_stopwords': self.remove_stopwords,
            'remove_numbers': self.remove_numbers,
            'remove_punctuation': self.remove_punctuation,
            'lowercase': self.lowercase,
            'min_word_length': self.min_word_length
        }


def get_dataset_path():
    """
    Get the correct dataset path by checking multiple possible locations.
    """
    # Try different possible paths
    possible_paths = [
        (ENRON_PATH, SPAM_PATH),
        (ENRON_PATH_ALT, SPAM_PATH_ALT),
        ("../data_sets/enron_spam_data.csv", "../data_sets/spam_original.csv"),
        ("../../data_sets/enron_spam_data.csv", "../../data_sets/spam_original.csv"),
    ]

    for enron_path, sms_path in possible_paths:
        enron_exists = os.path.exists(enron_path) if enron_path else False
        sms_exists = os.path.exists(sms_path) if sms_path else False

        if enron_exists or sms_exists:
            return (enron_path if enron_exists else None,
                    sms_path if sms_exists else None)

    return (None, None)


def load_and_combine_data(use_advanced_preprocessing=False, preprocessor=None):
    """
    Load and combine both datasets
    """
    print("=" * 60)
    print("LOADING DATASETS")
    print("=" * 60)

    # Get dataset paths
    enron_path, sms_path = get_dataset_path()

    # Load Enron dataset
    enron_data = pd.DataFrame()
    if enron_path and os.path.exists(enron_path):
        try:
            print(f"\n[OK] Loading Enron dataset from: {enron_path}")
            enron_data = pd.read_csv(enron_path)
            print(f"  Shape: {enron_data.shape}")

            # Rename columns to standard format
            if 'Spam/Ham' in enron_data.columns and 'Message' in enron_data.columns:
                enron_data = enron_data.rename(columns={
                    'Spam/Ham': 'label',
                    'Message': 'text'
                })
                # Convert labels to binary (spam=0, ham=1)
                enron_data['label'] = enron_data['label'].map({'spam': 0, 'ham': 1})
            elif 'label' not in enron_data.columns:
                print(f"[WARNING] Unknown column structure in Enron dataset")
                print(f"  Columns found: {list(enron_data.columns)}")
                enron_data = pd.DataFrame()

            # Handle missing values
            if not enron_data.empty:
                enron_data = enron_data.where((pd.notnull(enron_data)), ' ')

                # Display distribution
                spam_count = len(enron_data[enron_data['label'] == 0])
                ham_count = len(enron_data[enron_data['label'] == 1])
                print(f"  Spam: {spam_count}, Ham: {ham_count}")

        except Exception as e:
            print(f"\n[ERROR] Failed to load Enron dataset: {e}")
            enron_data = pd.DataFrame()
    else:
        print(f"\n[WARNING] Enron dataset not found")

    # Load SMS spam dataset
    sms_data = pd.DataFrame()
    if sms_path and os.path.exists(sms_path):
        try:
            print(f"\n[OK] Loading SMS dataset from: {sms_path}")
            sms_data = pd.read_csv(sms_path, encoding='latin-1')
            print(f"  Shape: {sms_data.shape}")

            # Extract relevant columns (v1 is label, v2 is message)
            if 'v1' in sms_data.columns and 'v2' in sms_data.columns:
                sms_data = sms_data[['v1', 'v2']].rename(columns={'v1': 'label', 'v2': 'text'})
                # Convert labels to binary (spam=0, ham=1)
                sms_data['label'] = sms_data['label'].map({'spam': 0, 'ham': 1})
            else:
                print(f"[WARNING] Unknown column structure in SMS dataset")
                print(f"  Columns found: {list(sms_data.columns)}")
                sms_data = pd.DataFrame()

            # Handle missing values
            if not sms_data.empty:
                sms_data = sms_data.where((pd.notnull(sms_data)), ' ')

                # Display distribution
                spam_count = len(sms_data[sms_data['label'] == 0])
                ham_count = len(sms_data[sms_data['label'] == 1])
                print(f"  Spam: {spam_count}, Ham: {ham_count}")

        except Exception as e:
            print(f"\n[ERROR] Failed to load SMS dataset: {e}")
            sms_data = pd.DataFrame()
    else:
        print(f"\n[WARNING] SMS dataset not found")

    # Combine datasets
    if not enron_data.empty and not sms_data.empty:
        combined_data = pd.concat([enron_data, sms_data], ignore_index=True)
        print(f"\n[OK] Combined dataset created!")
        print(f"  Total samples: {len(combined_data)}")
        print(f"  Spam samples: {len(combined_data[combined_data['label'] == 0])}")
        print(f"  Ham samples: {len(combined_data[combined_data['label'] == 1])}")
    elif not enron_data.empty:
        combined_data = enron_data
        print(f"\n[OK] Using only Enron dataset")
    elif not sms_data.empty:
        combined_data = sms_data
        print(f"\n[OK] Using only SMS dataset")
    else:
        # Create sample data for testing if no datasets found
        print(f"\n[WARNING] No datasets found! Creating sample data for testing...")
        sample_data = pd.DataFrame({
            'text': [
                "Win a free iPhone now! Click here to claim your prize!",
                "Meeting scheduled for tomorrow at 10 AM. Please bring your laptop.",
                "URGENT: Your account has been compromised! Verify your identity immediately!",
                "Hey, want to grab lunch later?",
                "FREE iPhone giveaway! Limited time offer! Click now!",
                "Can you please send me the report by 5 PM?",
                "Congratulations! You've won $1,000,000!",
                "Don't forget to bring snacks for the movie night."
            ],
            'label': [0, 1, 0, 1, 0, 1, 0, 1]
        })
        combined_data = sample_data
        print(f"\n[INFO] Created sample dataset with {len(combined_data)} messages")
        print(f"  Spam: {len(combined_data[combined_data['label'] == 0])}")
        print(f"  Ham: {len(combined_data[combined_data['label'] == 1])}")
        print(f"\n[NOTE] For better results, please add your own datasets to the 'data_sets/' folder")

    # Apply advanced preprocessing if requested
    if use_advanced_preprocessing and preprocessor is None:
        print(f"\n[INFO] Applying advanced preprocessing...")
        preprocessor = AdvancedTextPreprocessor(
            use_stemming=False,
            use_lemmatization=True,
            remove_stopwords=True,
            remove_numbers=True,
            remove_punctuation=True,
            lowercase=True
        )
        print(f"  Configuration: {preprocessor.get_info()}")

    return combined_data, preprocessor


def preprocess_data(data, use_advanced_preprocessing=False, preprocessor=None):
    """
    Preprocess the data for training
    """
    print("\n" + "=" * 60)
    print("PREPROCESSING DATA")
    print("=" * 60)

    # Check if data is valid
    if data is None or len(data) == 0:
        print("\n[ERROR] No data to preprocess!")
        return None, None, None, None, None, None

    # Separate features and labels
    x = data['text']
    y = data['label']

    print(f"\nSplitting data into train (80%) and test (20%)...")
    # Split the data
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42, stratify=y)
    print(f"Training samples: {len(x_train)}")
    print(f"Test samples: {len(x_test)}")

    # Apply advanced preprocessing if requested
    if use_advanced_preprocessing:
        print(f"\n[INFO] Applying advanced text preprocessing...")
        if preprocessor is None:
            preprocessor = AdvancedTextPreprocessor(
                use_stemming=False,
                use_lemmatization=True,
                remove_stopwords=True,
                remove_numbers=True,
                remove_punctuation=True,
                lowercase=True
            )

        print(f"  Preprocessing configuration:")
        for key, value in preprocessor.get_info().items():
            print(f"    {key}: {value}")

        # Transform text data
        print("  Processing training data...")
        x_train_processed = preprocessor.transform(x_train)
        print("  Processing test data...")
        x_test_processed = preprocessor.transform(x_test)

        # Use processed text for TF-IDF
        train_text = x_train_processed
        test_text = x_test_processed
    else:
        print(f"\n[INFO] Using basic preprocessing (no stemming/lemmatization)")
        train_text = x_train
        test_text = x_test

    # Feature extraction using TF-IDF
    print(f"\nExtracting features using TF-IDF...")
    feature_extraction = TfidfVectorizer(
        min_df=1,
        stop_words='english' if not use_advanced_preprocessing else None,
        lowercase=True if not use_advanced_preprocessing else False,
        max_features=5000
    )

    # Transform text to feature vectors
    try:
        print("Transforming training data...")
        x_train_features = feature_extraction.fit_transform(train_text)
        print("Transforming test data...")
        x_test_features = feature_extraction.transform(test_text)

        print(f"\nFeature matrix shape:")
        print(f"Training features: {x_train_features.shape}")
        print(f"Test features: {x_test_features.shape}")

        # Convert to integers
        y_train = y_train.astype('int')
        y_test = y_test.astype('int')

        return x_train_features, x_test_features, y_train, y_test, feature_extraction, preprocessor

    except Exception as e:
        print(f"\n[ERROR] Feature extraction failed: {e}")
        return None, None, None, None, None, None


def save_model_data(feature_extraction, model, preprocessor=None, models_dir='models'):
    """
    Save the model, feature extractor, and preprocessor for later use
    """
    import pickle

    print("\n" + "=" * 60)
    print("SAVING MODEL")
    print("=" * 60)

    # Create models directory if it doesn't exist
    if not os.path.exists(models_dir):
        os.makedirs(models_dir)
        print(f"[OK] Created models directory: {models_dir}")

    try:
        # Save feature extraction
        feature_path = os.path.join(models_dir, 'feature_extraction.pkl')
        with open(feature_path, 'wb') as f:
            pickle.dump(feature_extraction, f)
        print(f"[OK] Feature extraction saved to: {feature_path}")

        # Save model
        model_path = os.path.join(models_dir, 'spam_model.pkl')
        with open(model_path, 'wb') as f:
            pickle.dump(model, f)
        print(f"[OK] Model saved to: {model_path}")

        # Save preprocessor if provided
        if preprocessor:
            preprocessor_path = os.path.join(models_dir, 'preprocessor.pkl')
            with open(preprocessor_path, 'wb') as f:
                pickle.dump(preprocessor, f)
            print(f"[OK] Preprocessor saved to: {preprocessor_path}")

            # Save preprocessing configuration
            config_path = os.path.join(models_dir, 'preprocessing_config.txt')
            with open(config_path, 'w') as f:
                f.write("Preprocessing Configuration:\n")
                f.write("=" * 40 + "\n")
                for key, value in preprocessor.get_info().items():
                    f.write(f"{key}: {value}\n")
            print(f"[OK] Preprocessing config saved to: {config_path}")

        print("\n[SUCCESS] Model, feature extraction, and preprocessor saved successfully!")
        return True

    except Exception as e:
        print(f"\n[ERROR] Failed to save model: {e}")
        return False


if __name__ == "__main__":
    # Test the preprocessing
    try:
        print("Testing Advanced Text Preprocessing...\n")

        # Load data with advanced preprocessing
        data, preprocessor = load_and_combine_data(use_advanced_preprocessing=True)

        print(f"\nSample data (first 3 rows):")
        print(data[['text', 'label']].head(3))

        # Show data distribution
        print(f"\nDataset Statistics:")
        print(f"Total samples: {len(data)}")
        print(f"Spam (0): {len(data[data['label'] == 0])}")
        print(f"Ham (1): {len(data[data['label'] == 1])}")

        # Show preprocessing example
        if preprocessor:
            print(f"\nPreprocessing Example:")
            sample_text = data['text'].iloc[0]
            print(f"Original: {sample_text[:100]}...")
            processed = preprocessor.transform([sample_text])
            print(f"Processed: {processed[0][:100]}...")

        # Preprocess data
        x_train, x_test, y_train, y_test, feat_ext, prep = preprocess_data(
            data, use_advanced_preprocessing=True, preprocessor=preprocessor
        )

        print(f"\n[SUCCESS] Data preprocessing completed!")

    except Exception as e:
        print(f"\n[ERROR] {e}")
        import traceback

        traceback.print_exc()
