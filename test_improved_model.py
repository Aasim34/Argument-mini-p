#!/usr/bin/env python3
# test_improved_model.py - Test the improved model predictions

import joblib
import numpy as np
from pathlib import Path
import re

# Load models
MODEL_DIR = Path('models')
vectorizer = joblib.load(MODEL_DIR / "tfidf_vectorizer.joblib")
model = joblib.load(MODEL_DIR / "quality_regression_model.joblib")

def clean_text(text):
    """Basic text cleaning"""
    text = str(text).strip()
    text = re.sub(r'\s+', ' ', text)
    return text

def predict_quality(argument_text):
    """Predict argument quality on improved 1-10 scale"""
    cleaned_text = clean_text(argument_text)
    text_tfidf = vectorizer.transform([cleaned_text])
    prediction = model.predict(text_tfidf)[0]
    quality_score = np.clip(prediction, 1, 10)
    return float(quality_score)

# Test cases
test_cases = [
    ("This is stupid and makes no sense.", "Should be Very Poor (1-3)"),
    ("I think this is wrong.", "Should be Poor (2-4)"),
    ("Social media has positive and negative effects on society.", "Should be Fair (4-6)"),
    ("Climate change requires immediate action because scientific studies show rising temperatures, melting ice caps, and increasing extreme weather events that threaten human civilization and biodiversity.", "Should be Good (6-8)"),
    ("Universal healthcare should be implemented because extensive research demonstrates it reduces overall costs through preventive care, eliminates medical bankruptcies as shown in peer-reviewed studies, provides significantly better health outcomes as evidenced in countries like Canada and Germany with lower infant mortality and higher life expectancy, and ensures that healthcare is treated as a fundamental human right rather than a privilege based solely on economic status, while also creating economic benefits through reduced administrative overhead and increased worker mobility.", "Should be Excellent (8-10)")
]

print("🧪 TESTING IMPROVED MODEL PREDICTIONS:")
print("=" * 80)

for i, (argument, expected) in enumerate(test_cases, 1):
    score = predict_quality(argument)
    
    if score >= 8.0:
        category = "Excellent"
    elif score >= 6.0:
        category = "Good" 
    elif score >= 4.0:
        category = "Fair"
    elif score >= 2.0:
        category = "Poor"
    else:
        category = "Very Poor"
    
    print(f"\n{i}. {expected}")
    print(f"   Argument: {argument[:100]}{'...' if len(argument) > 100 else ''}")
    print(f"   Predicted Score: {score:.2f}")
    print(f"   Category: {category}")

print(f"\n🎯 Test completed!")
