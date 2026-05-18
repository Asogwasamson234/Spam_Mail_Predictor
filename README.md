# Spam Mail Detection System

A production-ready machine learning system to detect whether an email or SMS message is spam or legitimate (ham). The system combines two datasets, provides both GUI and command-line interfaces, and features a **live web application** deployed on Render
          


## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Live Web Application](#live-web-application)
- [Dependencies and Installation](#dependencies-and-installation)
- [Datasets Needed](#datasets-needed)
- [Work Flow/Architecture](#work-flowarchitecture)
- [Application/Uses](#applicationuses)
- [Model Performance](#model-performance)
- [API Documentation](#api-documentation)
- [Deployment](#deployment)
- [Future Improvements](#future-improvements)
- [Disclaimer](#disclaimer)
- [Known Issues](#known-issues)

## Overview

This project implements a spam detection system using **Machine Learning algorithms** with **TF-IDF** feature extraction and **advanced text preprocessing**. The system is trained on two datasets:

1. **Enron Spam Dataset** - Email data (5,000+ messages)
2. **SMS Spam Collection** - SMS messages (5,500+ messages)

### Key Achievements
- ✅ **98.2% accuracy** on test data with Logistic Regression
- ✅ **5-fold cross-validation** for robust evaluation
- ✅ **Web API** for remote predictions
- ✅ **Live deployment** on Render (free tier)

## Features

### ✅ Completed Features
- **Advanced Text Preprocessing** - Stemming, lemmatization, stopword removal
- **Multiple ML Algorithms** - Logistic Regression, Random Forest, Naive Bayes
- **5-Fold Cross-Validation** - Stratified cross-validation for reliable metrics
- **TF-IDF Feature Extraction** - N-gram range (1-3), max 5000 features
- **Web API** - RESTful API with Flask for remote predictions
- **Interactive Web Interface** - Modern, responsive UI with real-time analysis
- **Probability Breakdown** - Visual spam/ham probability bars
- **Spam Indicators** - Detects URLs, exclamation marks, ALL CAPS words
- **Session Statistics** - Tracks predictions and average confidence
- **Batch Processing** - Predict up to 100 messages at once
- **Cloud Deployment** - Live on Render with auto-deploy from GitHub


### User Interfaces
| Interface | Description | Access |
|-----------|-------------|--------|
| **🌐 Web Application** | Modern responsive web UI | [Live Demo](https://spam-mail-predictor-2-i5li.onrender.com) |
| **🖥️ GUI Application** | Desktop GUI with Tkinter | `python GUI.py` |
| **💻 Command-Line Interface** | Terminal-based tool | `python src/predict.py` |
| **🔌 REST API** | Programmatic access | `POST /predict` |

## Live Web Application

The spam detector is now live and accessible to anyone with an internet connection!

### Access URLs
- ***Primary***: https://spam-mail-predictor-2-i5li.onrender.com
- ***API Base***: https://spam-mail-predictor-2-i5li.onrender.com
                                                                 


### 🎯 Web Interface Features
- **Real-time prediction** - Instant spam detection
- **Probability bars** - Visual confidence display
- **Spam indicators** - Automatic detection of suspicious patterns
- **Session statistics** - Track total predictions, spam/ham counts
- **Sample messages** - One-click testing
- **Mobile responsive** - Works on phones and tablets
- **Share functionality** - Share link via WhatsApp, Twitter, Facebook

### 📊 API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Web interface |
| `/health` | GET | Health check |
| `/predict` | POST | Single message prediction |
| `/predict/batch` | POST | Batch prediction (max 100) |
| `/stats` | GET | Model statistics |

### Example API Call
```bash
curl -X POST https://spam-mail-predictor-2-i5li.onrender.com/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "Congratulations! You won $1000!"}'
  ````

---
## Dependencies and Installation
                                 
### System Requirements
- Python 3.7 or higher

- 4GB RAM minimum (8GB recommended)

- 500MB free disk space

- Required Packag

### Required Packages

```bash
pandas>=1.5.0
numpy>=1.24.0
scikit-learn>=1.3.0
nltk>=3.8.0
flask>=2.3.0
flask-cors>=4.0.0
gunicorn>=21.2.0
matplotlib>=3.4.0
seaborn>=0.11.0
```
                           

### Quick Installation
bash 
```
# Clone repository
git clone https://github.com/YOUR_USERNAME/spam_mail_prediction.git
cd spam_mail_prediction

# Install dependencies
pip install -r requirements.txt

# Download NLTK data
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords'); nltk.download('wordnet')"

# Train the model
python src/train_model.py

# Run the web application
python web_app/app.py
```

## -------------------------------------------------------------------
# Datasets Needed

### Dataset Locations
Place the following datasets in the data_sets/ folder:

1. #### Enron Spam Dataset ####
   - Filename: enron_spam_data.csv

   - Content: Email messages labeled as 'spam' or 'ham'

    - Columns: Message, Spam/Ham
                                             

2. **SMS Spam Collection**
    - Filename: spam_original.csv

    - Content: SMS messages labeled as 'spam' or 'ham'

    - Columns: v1 (label), v2 (message)

### Dataset Statistics
  - Combined dataset: 5,500+ messages

 - Training split: 80% (4,400+ samples)

  - Testing split: 20% (1,100+ samples)

  - Cross-validation: 5-fold stratified

### Dataset Format

Both datasets should have the following structure:

- Enron dataset: Columns - Message, Spam/Ham

- SMS dataset: Columns - v1 (label), v2 (message)

### Dataset Statistics

- Combined dataset contains over 5,000 messages

- Balanced mix of spam and ham messages

- Used for training (80%) and testing (20%)

# Work Flow/Architecture

![](https://viewer.diagrams.net/?tags=%7B%7D&lightbox=1&highlight=0000ff&edit=_blank&layers=1&nav=1&dark=auto#R%3Cmxfile%3E%3Cdiagram%20name%3D%22Page-1%22%20id%3D%22pRIeWYRSu3OTkmSqJit1%22%3E7VnbbuIwEP0apO4DKyAkwGPLrZVabVXQ7vbRTUyw5NhZx0Do1%2B84ccit3FSSVlUfWuzjmXEyc2YycRrG0AunAvnLB%2B5g2ui0nLBhjBqdTr%2FXgf8K2MZA2zQHMeIK4mgsBWbkFWuwpdEVcXCQE5ScU0n8PGhzxrAtcxgSgm%2FyYgtO87v6yMUlYGYjWkb%2FEEcu9X2ZrRS%2FxcRdJju3W3rFQ4mwBoIlcvgmAxnjhjEUnMt45IVDTJXzEr%2FEepM9q7sLE5jJUxS29Nf62RncTRnhwXXz9Xra85pvWNFQILeJDzZLIvHMR7aabyDODeNmKT0KszYMUeDHnl%2BQEMNmN7GBNaIrbaDRsahUSl0YuWo0QhKBzD1HDmFusv4iknX4RZ7ah70E6gcxpwiVlWzuvRCWsQfOSLdMQIesT4Byl5IYe0OuiEZ3joXEYcabOiBTzD0sxRZEllnOdDVDNinBdpjOG0NPkaazuzOVRhwGOuhnEKBXBQEQJS6DuQ02sQBA8BVz1FIkfwI%2F7pi%2FkiCkeXI1e5jBzxyHAE7GHiL0x54gVxSAZrtXVQj6H5SDCbLgTLl6EdsG9N9K1aSb31g4iKEUSBQfBbdxEMSJ9mZOgh9iq6VkOSkfV7SIUJIgQ4oRU0%2BBiAs7u6lAWeUJe3yNI39yX4WZCyc4Ufeeb7Bo2ijABxUALF90TbWhuuIw%2BCBmTjCSK6EiNg6lQLYknJUL83wCAk34uxtN6i0G3W5VHm9r%2F2Kn1JaUY8BXQqfswYd7JlaYOdeqKVK1mSJIYTsfrLROt2CGQyL%2FqvFPU8%2BetZwaj8KM2GibTBi4IaOkps%2FZtVQtmiV6urVDwsXyeK3MsedYRJNeTWCKJFnn%2FZqJsnkgqHqHR06iWpnQySpkolUwEYdIa2V7s4KhXbu7LcwTQ7FjSoYiju1u%2Bx2065xBuy9Ep8GnopM1gJvMdX3FnuNUPpUsdYvPiKoJZXxJQn0SovQKvWkxuKfSpHf4JaNqjnSraC9cxZv9QSu2GnOBCPQWwzkO5PE3zJlPiSzDV33wHCQc%2BKGl3sLNml9OrEMUel8%2FYn7ncY0F3%2BwbF8lky7TqTWXrmyY10qQ3uEzB71tGvTTpfdOkRpoMLkSTdqtunnzUkdg9d0kggV9HO4En7Ap1BhYdTByR1V9F6uwI%2BsU30ct1BJUcCp19QPwosEP2HAxd3SIP7g2292puxCBTOmf7HabpV6A4hdJvacb4Pw%3D%3D%3C%2Fdiagram%3E%3C%2Fmxfile%3E)

![spam_detection.drawio.drawio.svg](images/spam_detection.drawio.drawio.png)

### Detailed Workflow

#### 1 Data Collection

- Load both datasets from specified paths

- Combine them into a single dataset

#### 2 Data Preprocessing

- Clean text data

- Convert labels to binary (spam=0, ham=1)

- Handle missing values

#### 3 Feature Extraction

- Use TF-IDF (Term Frequency-Inverse Document Frequency)

- Convert text to numerical feature vectors

- Limit to 5000 most important features

#### 4 Model Training

- Split data into training (80%) and testing (20%)

- Train Logistic Regression model

- Save trained model for future use

#### 5 Prediction

- Accept user input

- Transform input using saved feature extractor

- Predict using trained model

- Return result with confidence score

# Application/Uses

#### 1. GUI Application (Recommended)

##### Features:

- User-friendly interface

- Text input area with scroll

- One-click detection

- Sample messages for testing

- Statistics tracking

- Visual result indicators

###### Running it:

``` 
python main.py
```

--------

#### 2. Command-Line Interface

##### Features:

- Lightweight and fast

- Sample messages included

- Detailed analysis

- Session statistics

- Batch processing capability

##### Running it:

``` bash
 python predict.py
```

---

### 3. Training Only

##### Features:

- Train model from scratch

- View detailed performance metrics

- Save model for later use

###### Running it:

```bash
 python run_all.py 
 ```

---

### 4. Complete Setup

#### Features:

- One-command setup

- Automatic package installation

- Model training

- Interface selection

##### Running it:

```bash
python run_all.py
```

---

### Sample Use Cases

- Email Filtering

- Automatically flag spam emails

- Protect inbox from unwanted messages

- SMS Filtering

- Identify spam text messages

- Block fraudulent SMS

- Content Moderation

- Filter user-generated content

- Identify spam comments

- Security Awareness

- Train users to identify spam

- Detect phishing attempts

# Future Improvements

### Short-term Enhancements

- Add more sophisticated text preprocessing (stemming, lemmatization)

- Implement cross-validation for better model evaluation

- Add support for multiple languages

- Create a web API for remote predictions

### Medium-term Enhancements

- Experiment with other algorithms (Naive Bayes, SVM, Neural Networks)

- Add real-time email monitoring

- Implement batch processing for multiple messages

- Add email header analysis for better detection

### Long-term Enhancements

- Deep learning models (LSTM, BERT) for better accuracy

- Real-time spam detection API

- Browser extension for email filtering

- Mobile app integration

- Cloud-based deployment

### Performance Improvements

- Optimize TF-IDF feature selection

- Implement incremental learning

- Add model compression for faster predictions

- Implement caching for repeated predictions

# Disclaimer

### Important Notes

#### 1. Accuracy

- The model is trained on historical data and may not detect all spam messages

- Prediction accuracy is approximately 95-98% on test data

- Always use your judgment for important communications

#### 2. Privacy

- No user data is stored or transmitted

- All processing is done locally on your machine

- Messages are not saved after prediction

#### 3. Limitations

- The model may misclassify legitimate messages as spam

- New spam patterns may not be detected

- Language limitations (primarily English)

- Short messages may have lower accuracy

#### 4. Usage Guidelines

- Use as a tool to assist, not replace, human judgment

- Do not rely solely on this system for critical communications

- Regular retraining is recommended for optimal performance

#### 5. Legal

- This software is for educational purposes

- Not intended for commercial use without proper testing

- Users are responsible for compliance with local laws

# Known Issues

##### 1. Unicode Characters: Some special characters may not display correctly in Windows console

- Solution: Use GUI version or ensure UTF-8 encoding

##### 2. Memory Usage: Large datasets may require significant memory

- Solution: Reduce max_features parameter in TF-IDF

##### 3. Training Time: First training may take 1-2 minutes

- Solution: Model is saved after training for faster future use