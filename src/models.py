"""
Machine Learning Models for Phishing Detection

Phishing Email Detection System
Project by RSK World
Founder: Molla Samser
Designer & Tester: Rima Khatun
Contact: help@rskworld.in | support@rskworld.in
Phone: +91 93305 39277
Location: Nutanhat, Mongolkote, Purba Burdwan, West Bengal, India, 713147
Website: https://rskworld.in

This module contains multiple ML algorithms for phishing email classification.
"""

import pickle
import numpy as np
import pandas as pd
from sklearn.naive_bayes import MultinomialNB, GaussianNB
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, GridSearchCV
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')


class PhishingClassifier:
    """
    Base class for phishing email classification models.
    
    RSK World - Phishing Detection System
    """
    
    def __init__(self, model_name='random_forest'):
        """
        Initialize the classifier.
        
        Args:
            model_name (str): Name of the model to use
                Options: 'naive_bayes', 'random_forest', 'svm', 'logistic_regression', 'gradient_boosting'
        """
        self.model_name = model_name
        self.model = None
        self.scaler = StandardScaler()
        self.is_trained = False
        
    def _create_model(self):
        """Create the appropriate model based on model_name."""
        if self.model_name == 'naive_bayes':
            self.model = MultinomialNB()
        elif self.model_name == 'random_forest':
            self.model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
        elif self.model_name == 'svm':
            self.model = SVC(kernel='rbf', probability=True, random_state=42)
        elif self.model_name == 'logistic_regression':
            self.model = LogisticRegression(max_iter=1000, random_state=42)
        elif self.model_name == 'gradient_boosting':
            self.model = GradientBoostingClassifier(n_estimators=100, random_state=42)
        else:
            raise ValueError(f"Unknown model: {self.model_name}")
    
    def train(self, X_train, y_train, use_scaling=True):
        """
        Train the model.
        
        Args:
            X_train (pd.DataFrame or np.array): Training features
            y_train (pd.Series or np.array): Training labels
            use_scaling (bool): Whether to scale features (needed for SVM, Logistic Regression)
        """
        if self.model is None:
            self._create_model()
        
        # Scale features for certain models
        if use_scaling and self.model_name in ['svm', 'logistic_regression']:
            X_train_scaled = self.scaler.fit_transform(X_train)
        else:
            X_train_scaled = X_train
        
        self.model.fit(X_train_scaled, y_train)
        self.is_trained = True
    
    def predict(self, X_test):
        """
        Make predictions.
        
        Args:
            X_test (pd.DataFrame or np.array): Test features
            
        Returns:
            np.array: Predictions
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        # Scale if needed
        if self.model_name in ['svm', 'logistic_regression']:
            X_test_scaled = self.scaler.transform(X_test)
        else:
            X_test_scaled = X_test
        
        return self.model.predict(X_test_scaled)
    
    def predict_proba(self, X_test):
        """
        Get prediction probabilities.
        
        Args:
            X_test (pd.DataFrame or np.array): Test features
            
        Returns:
            np.array: Prediction probabilities
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        # Scale if needed
        if self.model_name in ['svm', 'logistic_regression']:
            X_test_scaled = self.scaler.transform(X_test)
        else:
            X_test_scaled = X_test
        
        return self.model.predict_proba(X_test_scaled)
    
    def evaluate(self, X_test, y_test):
        """
        Evaluate the model.
        
        Args:
            X_test (pd.DataFrame or np.array): Test features
            y_test (pd.Series or np.array): Test labels
            
        Returns:
            dict: Evaluation metrics
        """
        y_pred = self.predict(X_test)
        
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, average='weighted', zero_division=0),
            'recall': recall_score(y_test, y_pred, average='weighted', zero_division=0),
            'f1_score': f1_score(y_test, y_pred, average='weighted', zero_division=0),
            'confusion_matrix': confusion_matrix(y_test, y_pred).tolist()
        }
        
        return metrics
    
    def save_model(self, filepath):
        """
        Save the trained model to disk.
        
        Args:
            filepath (str): Path to save the model
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before saving")
        
        model_data = {
            'model': self.model,
            'model_name': self.model_name,
            'scaler': self.scaler,
            'is_trained': self.is_trained
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
    
    def load_model(self, filepath):
        """
        Load a trained model from disk.
        
        Args:
            filepath (str): Path to the saved model
        """
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
        
        self.model = model_data['model']
        self.model_name = model_data['model_name']
        self.scaler = model_data['scaler']
        self.is_trained = model_data['is_trained']


class ModelComparator:
    """
    Compare multiple ML algorithms for phishing detection.
    
    RSK World - Phishing Detection System
    """
    
    def __init__(self):
        """Initialize the model comparator."""
        self.models = {
            'Naive Bayes': PhishingClassifier('naive_bayes'),
            'Random Forest': PhishingClassifier('random_forest'),
            'SVM': PhishingClassifier('svm'),
            'Logistic Regression': PhishingClassifier('logistic_regression'),
            'Gradient Boosting': PhishingClassifier('gradient_boosting')
        }
        self.results = {}
    
    def train_all(self, X_train, y_train):
        """
        Train all models.
        
        Args:
            X_train (pd.DataFrame): Training features
            y_train (pd.Series): Training labels
        """
        print("Training all models...")
        print("RSK World - Phishing Detection System\n")
        
        for name, model in self.models.items():
            print(f"Training {name}...")
            try:
                model.train(X_train, y_train)
                print(f"✓ {name} trained successfully\n")
            except Exception as e:
                print(f"✗ {name} training failed: {str(e)}\n")
    
    def evaluate_all(self, X_test, y_test):
        """
        Evaluate all models.
        
        Args:
            X_test (pd.DataFrame): Test features
            y_test (pd.Series): Test labels
            
        Returns:
            pd.DataFrame: Comparison results
        """
        print("Evaluating all models...")
        print("RSK World - Phishing Detection System\n")
        
        results_list = []
        
        for name, model in self.models.items():
            if model.is_trained:
                print(f"Evaluating {name}...")
                metrics = model.evaluate(X_test, y_test)
                metrics['model'] = name
                results_list.append(metrics)
                print(f"✓ {name} - Accuracy: {metrics['accuracy']:.4f}, F1: {metrics['f1_score']:.4f}\n")
        
        self.results = pd.DataFrame(results_list)
        return self.results
    
    def get_best_model(self):
        """
        Get the best performing model based on F1 score.
        
        Returns:
            tuple: (model_name, PhishingClassifier instance)
        """
        if self.results.empty:
            raise ValueError("Models must be evaluated first")
        
        best_idx = self.results['f1_score'].idxmax()
        best_model_name = self.results.loc[best_idx, 'model']
        
        # Find the corresponding classifier
        for name, model in self.models.items():
            if name == best_model_name:
                return name, model
        
        return None, None
    
    def save_all_models(self, base_path='models/'):
        """
        Save all trained models.
        
        Args:
            base_path (str): Base directory for saving models
        """
        import os
        os.makedirs(base_path, exist_ok=True)
        
        for name, model in self.models.items():
            if model.is_trained:
                filepath = f"{base_path}{name.lower().replace(' ', '_')}_model.pkl"
                model.save_model(filepath)
                print(f"Saved {name} to {filepath}")


if __name__ == "__main__":
    """
    Test the models module.
    RSK World - Phishing Detection System
    """
    print("Phishing Detection Models Module")
    print("RSK World - https://rskworld.in\n")
    
    # Create sample data for testing
    np.random.seed(42)
    X_sample = pd.DataFrame(np.random.rand(100, 10))
    y_sample = pd.Series(np.random.randint(0, 2, 100))
    
    # Test single model
    print("Testing Random Forest model...")
    rf_model = PhishingClassifier('random_forest')
    rf_model.train(X_sample, y_sample)
    predictions = rf_model.predict(X_sample[:5])
    print(f"Sample predictions: {predictions}\n")
    
    # Test model comparator
    print("Testing Model Comparator...")
    comparator = ModelComparator()
    comparator.train_all(X_sample, y_sample)
    results = comparator.evaluate_all(X_sample, y_sample)
    print("\nModel Comparison Results:")
    print(results[['model', 'accuracy', 'f1_score']])

