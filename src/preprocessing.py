"""
Email Content Analysis and Preprocessing Module

Phishing Email Detection System
Project by RSK World
Founder: Molla Samser
Designer & Tester: Rima Khatun
Contact: help@rskworld.in | support@rskworld.in
Phone: +91 93305 39277
Location: Nutanhat, Mongolkote, Purba Burdwan, West Bengal, India, 713147
Website: https://rskworld.in

This module handles email content analysis and preprocessing for the phishing detection system.
"""

import re
import string
import pandas as pd
from bs4 import BeautifulSoup
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
import nltk

# Download required NLTK data (run once)
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)

try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet', quiet=True)


class EmailPreprocessor:
    """
    Email Preprocessor class for cleaning and preparing email content for ML models.
    
    RSK World - Phishing Detection System
    """
    
    def __init__(self):
        """Initialize the preprocessor with NLTK components."""
        self.stop_words = set(stopwords.words('english'))
        self.lemmatizer = WordNetLemmatizer()
        
    def clean_html(self, text):
        """
        Remove HTML tags from email content.
        
        Args:
            text (str): Raw email text with HTML
            
        Returns:
            str: Cleaned text without HTML tags
        """
        if pd.isna(text) or text == '':
            return ''
        
        soup = BeautifulSoup(str(text), 'html.parser')
        return soup.get_text()
    
    def remove_urls(self, text):
        """
        Remove URLs from text (URLs are extracted separately for feature extraction).
        
        Args:
            text (str): Text containing URLs
            
        Returns:
            str: Text with URLs removed
        """
        if pd.isna(text) or text == '':
            return ''
        
        url_pattern = r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+'
        return re.sub(url_pattern, '', str(text))
    
    def remove_email_addresses(self, text):
        """
        Remove email addresses from text.
        
        Args:
            text (str): Text containing email addresses
            
        Returns:
            str: Text with email addresses removed
        """
        if pd.isna(text) or text == '':
            return ''
        
        email_pattern = r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'
        return re.sub(email_pattern, '', str(text))
    
    def remove_special_chars(self, text):
        """
        Remove special characters but keep spaces and basic punctuation.
        
        Args:
            text (str): Text with special characters
            
        Returns:
            str: Cleaned text
        """
        if pd.isna(text) or text == '':
            return ''
        
        # Keep alphanumeric, spaces, and basic punctuation
        text = re.sub(r'[^a-zA-Z0-9\s.,!?]', ' ', str(text))
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text)
        return text.strip()
    
    def tokenize(self, text):
        """
        Tokenize text into words.
        
        Args:
            text (str): Text to tokenize
            
        Returns:
            list: List of tokens
        """
        if pd.isna(text) or text == '':
            return []
        
        try:
            tokens = word_tokenize(str(text).lower())
            return tokens
        except:
            return str(text).lower().split()
    
    def remove_stopwords(self, tokens):
        """
        Remove stopwords from token list.
        
        Args:
            tokens (list): List of word tokens
            
        Returns:
            list: Tokens without stopwords
        """
        return [token for token in tokens if token not in self.stop_words]
    
    def lemmatize(self, tokens):
        """
        Lemmatize tokens to their root form.
        
        Args:
            tokens (list): List of word tokens
            
        Returns:
            list: Lemmatized tokens
        """
        return [self.lemmatizer.lemmatize(token) for token in tokens]
    
    def preprocess_email(self, email_content, subject=''):
        """
        Complete preprocessing pipeline for email content.
        
        Args:
            email_content (str): Raw email body content
            subject (str): Email subject line
            
        Returns:
            str: Preprocessed and cleaned email text
        """
        # Combine subject and content
        full_text = f"{subject} {email_content}" if subject else str(email_content)
        
        # Clean HTML
        full_text = self.clean_html(full_text)
        
        # Remove URLs (extracted separately)
        full_text = self.remove_urls(full_text)
        
        # Remove email addresses
        full_text = self.remove_email_addresses(full_text)
        
        # Remove special characters
        full_text = self.remove_special_chars(full_text)
        
        # Tokenize
        tokens = self.tokenize(full_text)
        
        # Remove stopwords
        tokens = self.remove_stopwords(tokens)
        
        # Lemmatize
        tokens = self.lemmatize(tokens)
        
        # Join back to string
        return ' '.join(tokens)
    
    def preprocess_batch(self, emails_df):
        """
        Preprocess a batch of emails from a DataFrame.
        
        Args:
            emails_df (pd.DataFrame): DataFrame with 'email_content' and optionally 'subject' columns
            
        Returns:
            pd.DataFrame: DataFrame with 'preprocessed_text' column added
        """
        processed_texts = []
        
        for idx, row in emails_df.iterrows():
            email_content = row.get('email_content', '')
            subject = row.get('subject', '')
            processed = self.preprocess_email(email_content, subject)
            processed_texts.append(processed)
        
        emails_df['preprocessed_text'] = processed_texts
        return emails_df


if __name__ == "__main__":
    """
    Test the preprocessing module.
    RSK World - Phishing Detection System
    """
    preprocessor = EmailPreprocessor()
    
    # Sample email
    sample_email = """
    <html>
    <body>
    <p>Dear Customer,</p>
    <p>Your account has been suspended. Please click here: http://fake-bank.com/verify</p>
    <p>Contact us at support@bank.com</p>
    </body>
    </html>
    """
    
    processed = preprocessor.preprocess_email(sample_email, "Urgent: Account Suspension")
    print("Original:", sample_email)
    print("\nProcessed:", processed)

