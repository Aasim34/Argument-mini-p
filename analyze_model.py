#!/usr/bin/env python3
# analyze_model.py - Check model behavior and data normalization

import pandas as pd
import numpy as np
import joblib
from pathlib import Path

# Load data and models
print("🔍 Analyzing Model Behavior and Data...")
print("=" * 50)

# Load dataset
df = pd.read_csv('data/webis-argquality20-full.csv')
df_clean = df[['Premise', 'Combined Quality']].dropna().drop_duplicates()

# Show original data distribution
print("📊 ORIGINAL DATA ANALYSIS:")
print(f"Total samples: {len(df_clean)}")
print(f"Quality range: {df_clean['Combined Quality'].min():.4f} to {df_clean['Combined Quality'].max():.4f}")
print(f"Quality mean: {df_clean['Combined Quality'].mean():.4f}")
print(f"Quality median: {df_clean['Combined Quality'].median():.4f}")
print(f"Quality std: {df_clean['Combined Quality'].std():.4f}")

# Show normalization
quality_min = df_clean['Combined Quality'].min()
quality_max = df_clean['Combined Quality'].max()
df_clean['normalized_quality'] = 1 + 9 * (df_clean['Combined Quality'] - quality_min) / (quality_max - quality_min)

print(f"\n🔄 NORMALIZATION MAPPING:")
print(f"Original {quality_min:.4f} -> Normalized 1.0")
print(f"Original {quality_max:.4f} -> Normalized 10.0")
print(f"Original mean {df_clean['Combined Quality'].mean():.4f} -> Normalized mean {df_clean['normalized_quality'].mean():.4f}")

# Load trained model
MODEL_DIR = Path('models')
try:
    vectorizer = joblib.load(MODEL_DIR / "tfidf_vectorizer.joblib")
    model = joblib.load(MODEL_DIR / "quality_regression_model.joblib")
    print(f"\n✅ Models loaded successfully")
except Exception as e:
    print(f"\n❌ Error loading models: {e}")
    exit(1)

# Test with sample arguments
print(f"\n🧪 TESTING MODEL PREDICTIONS:")
print("-" * 80)

test_cases = [
    # Very poor quality argument
    "This is stupid and makes no sense.",
    
    # Poor quality argument  
    "I think this because it's obvious and everyone knows it.",
    
    # Medium quality argument
    "Social media has both positive and negative effects on society. It connects people but can also spread misinformation.",
    
    # Good quality argument
    "Climate change requires immediate action because scientific studies show rising temperatures, melting ice caps, and increasing extreme weather events that threaten human civilization and biodiversity.",
    
    # Very good quality argument
    "Universal healthcare should be implemented because it reduces overall costs through preventive care, eliminates medical bankruptcies, provides better health outcomes as demonstrated in countries like Canada and Germany, and ensures that healthcare is treated as a human right rather than a privilege based on economic status."
]

for i, argument in enumerate(test_cases, 1):
    # Clean and vectorize
    text_tfidf = vectorizer.transform([argument])
    
    # Predict
    prediction = model.predict(text_tfidf)[0]
    clipped_prediction = np.clip(prediction, 1, 10)
    
    print(f"\nTest Case {i}:")
    print(f"Argument: {argument[:100]}{'...' if len(argument) > 100 else ''}")
    print(f"Raw Prediction: {prediction:.4f}")
    print(f"Clipped (1-10): {clipped_prediction:.2f}")
    
    # Quality category
    if clipped_prediction >= 8.0:
        category = "Excellent"
    elif clipped_prediction >= 6.5:
        category = "Good"
    elif clipped_prediction >= 5.0:
        category = "Fair"
    elif clipped_prediction >= 3.5:
        category = "Poor"
    else:
        category = "Very Poor"
    
    print(f"Category: {category}")

# Check training data examples
print(f"\n📝 TRAINING DATA EXAMPLES BY QUALITY:")
print("-" * 80)

# Sort by normalized quality and show examples
df_sorted = df_clean.sort_values('normalized_quality')

print(f"\nLOWEST QUALITY (1.0):")
lowest = df_sorted.iloc[0]
print(f"Original: {lowest['Combined Quality']:.4f}, Normalized: {lowest['normalized_quality']:.2f}")
print(f"Text: {lowest['Premise']}")

print(f"\nLOW QUALITY (~3.0):")
low_quality = df_sorted[df_sorted['normalized_quality'].between(2.5, 3.5)].iloc[0] if len(df_sorted[df_sorted['normalized_quality'].between(2.5, 3.5)]) > 0 else None
if low_quality is not None:
    print(f"Original: {low_quality['Combined Quality']:.4f}, Normalized: {low_quality['normalized_quality']:.2f}")
    print(f"Text: {low_quality['Premise']}")

print(f"\nMEDIUM QUALITY (~5.0):")
medium_quality = df_sorted[df_sorted['normalized_quality'].between(4.5, 5.5)].iloc[0] if len(df_sorted[df_sorted['normalized_quality'].between(4.5, 5.5)]) > 0 else None
if medium_quality is not None:
    print(f"Original: {medium_quality['Combined Quality']:.4f}, Normalized: {medium_quality['normalized_quality']:.2f}")
    print(f"Text: {medium_quality['Premise']}")

print(f"\nHIGH QUALITY (~7.0):")
high_quality = df_sorted[df_sorted['normalized_quality'].between(6.5, 7.5)].iloc[0] if len(df_sorted[df_sorted['normalized_quality'].between(6.5, 7.5)]) > 0 else None
if high_quality is not None:
    print(f"Original: {high_quality['Combined Quality']:.4f}, Normalized: {high_quality['normalized_quality']:.2f}")
    print(f"Text: {high_quality['Premise']}")

print(f"\nHIGHEST QUALITY (10.0):")
highest = df_sorted.iloc[-1]
print(f"Original: {highest['Combined Quality']:.4f}, Normalized: {highest['normalized_quality']:.2f}")
print(f"Text: {highest['Premise']}")

print(f"\n🎯 ANALYSIS COMPLETE!")
