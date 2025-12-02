"""
URL Feature Extraction Module

Phishing Email Detection System
Project by RSK World
Founder: Molla Samser
Designer & Tester: Rima Khatun
Contact: help@rskworld.in | support@rskworld.in
Phone: +91 93305 39277
Location: Nutanhat, Mongolkote, Purba Burdwan, West Bengal, India, 713147
Website: https://rskworld.in

This module extracts features from URLs and email content for phishing detection.
"""

import re
import urllib.parse
import tldextract
import pandas as pd
from urllib.parse import urlparse
import numpy as np


class URLFeatureExtractor:
    """
    Extract features from URLs found in emails.
    
    RSK World - Phishing Detection System
    """
    
    def __init__(self):
        """Initialize the URL feature extractor."""
        self.suspicious_keywords = [
            'secure', 'verify', 'update', 'confirm', 'account', 'suspended',
            'urgent', 'click', 'login', 'password', 'bank', 'paypal', 'amazon'
        ]
    
    def extract_urls(self, text):
        """
        Extract all URLs from text.
        
        Args:
            text (str): Text containing URLs
            
        Returns:
            list: List of URLs found
        """
        if pd.isna(text) or text == '':
            return []
        
        url_pattern = r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+'
        urls = re.findall(url_pattern, str(text))
        return urls
    
    def get_url_length(self, url):
        """Get the length of the URL."""
        return len(url) if url else 0
    
    def get_domain_length(self, url):
        """Get the length of the domain name."""
        try:
            parsed = urlparse(url)
            domain = parsed.netloc
            return len(domain) if domain else 0
        except:
            return 0
    
    def get_path_length(self, url):
        """Get the length of the URL path."""
        try:
            parsed = urlparse(url)
            return len(parsed.path) if parsed.path else 0
        except:
            return 0
    
    def has_ip_address(self, url):
        """Check if URL contains an IP address."""
        try:
            parsed = urlparse(url)
            host = parsed.netloc
            ip_pattern = r'\b(?:\d{1,3}\.){3}\d{1,3}\b'
            return 1 if re.search(ip_pattern, host) else 0
        except:
            return 0
    
    def count_subdomains(self, url):
        """Count the number of subdomains."""
        try:
            extracted = tldextract.extract(url)
            subdomain = extracted.subdomain
            return len(subdomain.split('.')) if subdomain else 0
        except:
            return 0
    
    def has_https(self, url):
        """Check if URL uses HTTPS."""
        return 1 if url.startswith('https://') else 0
    
    def count_dots(self, url):
        """Count the number of dots in the URL."""
        return url.count('.') if url else 0
    
    def count_digits(self, url):
        """Count the number of digits in the URL."""
        return sum(c.isdigit() for c in url) if url else 0
    
    def count_special_chars(self, url):
        """Count special characters in URL."""
        special_chars = ['-', '_', '~', ':', '/', '?', '#', '[', ']', '@', '!', '$', '&', "'", '(', ')', '*', '+', ',', ';', '=']
        return sum(url.count(char) for char in special_chars) if url else 0
    
    def has_suspicious_keywords(self, url):
        """Check if URL contains suspicious keywords."""
        url_lower = url.lower()
        return 1 if any(keyword in url_lower for keyword in self.suspicious_keywords) else 0
    
    def get_tld(self, url):
        """Get the top-level domain."""
        try:
            extracted = tldextract.extract(url)
            return extracted.suffix if extracted.suffix else ''
        except:
            return ''
    
    def is_shortened_url(self, url):
        """Check if URL is a shortened URL service."""
        shortened_domains = ['bit.ly', 'tinyurl.com', 'goo.gl', 't.co', 'ow.ly', 'is.gd', 'buff.ly']
        try:
            parsed = urlparse(url)
            domain = parsed.netloc.lower()
            return 1 if any(short in domain for short in shortened_domains) else 0
        except:
            return 0
    
    def extract_url_features(self, url):
        """
        Extract all features from a single URL.
        
        Args:
            url (str): URL to extract features from
            
        Returns:
            dict: Dictionary of features
        """
        if not url or pd.isna(url):
            return {
                'url_length': 0,
                'domain_length': 0,
                'path_length': 0,
                'has_ip': 0,
                'subdomain_count': 0,
                'has_https': 0,
                'dot_count': 0,
                'digit_count': 0,
                'special_char_count': 0,
                'has_suspicious_keywords': 0,
                'is_shortened': 0
            }
        
        return {
            'url_length': self.get_url_length(url),
            'domain_length': self.get_domain_length(url),
            'path_length': self.get_path_length(url),
            'has_ip': self.has_ip_address(url),
            'subdomain_count': self.count_subdomains(url),
            'has_https': self.has_https(url),
            'dot_count': self.count_dots(url),
            'digit_count': self.count_digits(url),
            'special_char_count': self.count_special_chars(url),
            'has_suspicious_keywords': self.has_suspicious_keywords(url),
            'is_shortened': self.is_shortened_url(url)
        }
    
    def extract_email_url_features(self, email_content, subject=''):
        """
        Extract URL features from email content.
        
        Args:
            email_content (str): Email body content
            subject (str): Email subject line
            
        Returns:
            dict: Aggregated URL features
        """
        full_text = f"{subject} {email_content}" if subject else str(email_content)
        urls = self.extract_urls(full_text)
        
        if not urls:
            # Return zero features if no URLs found
            return {
                'url_count': 0,
                'avg_url_length': 0,
                'avg_domain_length': 0,
                'avg_path_length': 0,
                'has_ip': 0,
                'avg_subdomain_count': 0,
                'has_https_ratio': 0,
                'avg_dot_count': 0,
                'avg_digit_count': 0,
                'avg_special_char_count': 0,
                'has_suspicious_keywords_ratio': 0,
                'shortened_url_ratio': 0
            }
        
        # Extract features for each URL
        url_features_list = [self.extract_url_features(url) for url in urls]
        
        # Aggregate features
        return {
            'url_count': len(urls),
            'avg_url_length': np.mean([f['url_length'] for f in url_features_list]),
            'avg_domain_length': np.mean([f['domain_length'] for f in url_features_list]),
            'avg_path_length': np.mean([f['path_length'] for f in url_features_list]),
            'has_ip': max([f['has_ip'] for f in url_features_list]),  # 1 if any URL has IP
            'avg_subdomain_count': np.mean([f['subdomain_count'] for f in url_features_list]),
            'has_https_ratio': np.mean([f['has_https'] for f in url_features_list]),
            'avg_dot_count': np.mean([f['dot_count'] for f in url_features_list]),
            'avg_digit_count': np.mean([f['digit_count'] for f in url_features_list]),
            'avg_special_char_count': np.mean([f['special_char_count'] for f in url_features_list]),
            'has_suspicious_keywords_ratio': np.mean([f['has_suspicious_keywords'] for f in url_features_list]),
            'shortened_url_ratio': np.mean([f['is_shortened'] for f in url_features_list])
        }


class EmailFeatureExtractor:
    """
    Extract features from email content and headers.
    
    RSK World - Phishing Detection System
    """
    
    def __init__(self):
        """Initialize the email feature extractor."""
        self.suspicious_words = [
            'urgent', 'suspended', 'verify', 'confirm', 'click', 'immediately',
            'account', 'password', 'security', 'update', 'limited time', 'act now'
        ]
    
    def extract_text_features(self, email_content, subject=''):
        """
        Extract text-based features from email.
        
        Args:
            email_content (str): Email body content
            subject (str): Email subject line
            
        Returns:
            dict: Dictionary of text features
        """
        full_text = f"{subject} {email_content}" if subject else str(email_content)
        
        if pd.isna(full_text) or full_text == '':
            full_text = ''
        
        full_text = str(full_text).lower()
        
        # Basic text features
        word_count = len(full_text.split())
        char_count = len(full_text)
        sentence_count = len(re.split(r'[.!?]+', full_text))
        
        # Suspicious word count
        suspicious_count = sum(1 for word in self.suspicious_words if word in full_text)
        
        # Count exclamation marks and question marks
        exclamation_count = full_text.count('!')
        question_count = full_text.count('?')
        
        # Count uppercase letters (phishing emails often use excessive caps)
        uppercase_ratio = sum(1 for c in str(email_content) if c.isupper()) / max(len(str(email_content)), 1)
        
        # Check for common phishing patterns
        has_greeting = any(greeting in full_text[:100] for greeting in ['dear', 'hello', 'hi', 'greetings'])
        has_threat = any(threat in full_text for threat in ['suspended', 'closed', 'terminated', 'locked'])
        has_urgency = any(urgency in full_text for urgency in ['urgent', 'immediately', 'asap', 'now', 'limited time'])
        
        return {
            'word_count': word_count,
            'char_count': char_count,
            'sentence_count': sentence_count,
            'suspicious_word_count': suspicious_count,
            'exclamation_count': exclamation_count,
            'question_count': question_count,
            'uppercase_ratio': uppercase_ratio,
            'has_greeting': 1 if has_greeting else 0,
            'has_threat': 1 if has_threat else 0,
            'has_urgency': 1 if has_urgency else 0
        }
    
    def extract_all_features(self, email_content, subject=''):
        """
        Extract all features (text + URL) from email.
        
        Args:
            email_content (str): Email body content
            subject (str): Email subject line
            
        Returns:
            dict: Combined feature dictionary
        """
        url_extractor = URLFeatureExtractor()
        url_features = url_extractor.extract_email_url_features(email_content, subject)
        text_features = self.extract_text_features(email_content, subject)
        
        # Combine all features
        all_features = {**text_features, **url_features}
        return all_features


if __name__ == "__main__":
    """
    Test the feature extraction module.
    RSK World - Phishing Detection System
    """
    extractor = EmailFeatureExtractor()
    url_extractor = URLFeatureExtractor()
    
    # Sample phishing email
    sample_email = """
    URGENT: Your account has been suspended!
    Please click here immediately: http://fake-bank.com/verify?account=12345
    This is a limited time offer. Act now!
    """
    
    features = extractor.extract_all_features(sample_email, "URGENT: Account Suspension")
    print("Extracted Features:")
    for key, value in features.items():
        print(f"{key}: {value}")

