# Phishing Email Detection System

**Project by RSK World**  
**Founder:** Molla Samser  
**Designer & Tester:** Rima Khatun  
**Contact:** help@rskworld.in | support@rskworld.in  
**Phone:** +91 93305 39277  
**Location:** Nutanhat, Mongolkote, Purba Burdwan, West Bengal, India, 713147  
**Website:** https://rskworld.in

## Project Overview

This project builds a comprehensive phishing email detection system that analyzes email content, headers, and URLs to identify phishing attempts. It uses natural language processing techniques and machine learning classifiers to distinguish between legitimate and malicious emails.

## Features

- ✅ Email content analysis and preprocessing
- ✅ URL feature extraction
- ✅ Text classification using NLP
- ✅ Multiple ML algorithms comparison
- ✅ Real-time phishing detection

## Technologies Used

- Python 3.8+
- Scikit-learn
- NLTK (Natural Language Toolkit)
- Pandas
- BeautifulSoup
- Jupyter Notebook

## Project Structure

```
phishing-detection/
├── data/                    # Dataset directory
│   ├── raw/                 # Raw datasets
│   └── processed/           # Processed datasets
├── src/                     # Source code
│   ├── preprocessing.py     # Data preprocessing
│   ├── feature_extraction.py # Feature extraction
│   ├── models.py            # ML models
│   ├── train.py             # Training script
│   └── predict.py           # Prediction script
├── notebooks/               # Jupyter notebooks
│   ├── data_analysis.ipynb  # Data exploration
│   ├── model_training.ipynb # Model training
│   └── evaluation.ipynb     # Model evaluation
├── models/                  # Trained models
├── requirements.txt         # Python dependencies
└── README.md               # This file
```

## Installation

1. Clone or download this repository
2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Download NLTK data:
```python
import nltk
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')
```

## Usage

### Training the Model

```bash
python src/train.py
```

### Making Predictions

```bash
python src/predict.py --email "Your email content here"
```

### Using Jupyter Notebooks

Open the notebooks in the `notebooks/` directory for interactive analysis and experimentation.

## Dataset

You can use publicly available phishing email datasets or create your own. The system supports CSV format with columns:
- `email_content`: The email body text
- `subject`: Email subject line
- `urls`: URLs found in the email
- `label`: 0 for legitimate, 1 for phishing

## Model Performance

The system compares multiple ML algorithms:
- Naive Bayes
- Random Forest
- Support Vector Machine (SVM)
- Logistic Regression
- Gradient Boosting

## License

This project is for educational purposes only.

## Contact

For questions or support, contact:
- **Email:** help@rskworld.in | support@rskworld.in
- **Phone:** +91 93305 39277
- **Website:** https://rskworld.in

---

© 2025 RSK World. All rights reserved.

