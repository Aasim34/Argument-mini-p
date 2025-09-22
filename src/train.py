# src/train.py

import pandas as pd
import joblib
import os
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error, accuracy_score
import numpy as np

# --- Configuration ---
# Define file paths using pathlib for OS compatibility
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
DATA_FILE = DATA_DIR / "webis-argquality20-full.csv"

# Ensure the models directory exists
MODEL_DIR.mkdir(exist_ok=True)

# --- Main Training Function ---
def run_training():
    """
    Loads data, trains the model, and saves artifacts.
    """
    print("🚀 Starting model training process...")

    # Step 3: Inspect & Understand the Dataset
    try:
        df = pd.read_csv(DATA_FILE)
        print(f"✅ Data loaded successfully. Shape: {df.shape}")
    except FileNotFoundError:
        print(f"❌ ERROR: Data file not found at {DATA_FILE}")
        print("Please ensure 'webis-argquality20-full.csv' is in the 'data/' directory.")
        return

    # Step 4: Clean the Data
    text_col = "Premise"
    target_col = "Combined Quality" # We'll train on the combined quality score
    
    # Keep only necessary columns, drop rows with missing values, and remove duplicates
    df_clean = df[[text_col, target_col]].dropna().drop_duplicates()
    
    # Filter out placeholder values (-4.0) which appear to be missing data markers
    print(f"❌ Removing {(df_clean[target_col] == -4.0).sum()} samples with -4.0 quality (placeholder values)")
    df_clean = df_clean[df_clean[target_col] != -4.0].copy()
    
    # Improved normalization approach
    quality_min = df_clean[target_col].min()
    quality_max = df_clean[target_col].max()
    quality_mean = df_clean[target_col].mean()
    quality_std = df_clean[target_col].std()
    
    print(f"📊 Quality statistics after filtering:")
    print(f"   Range: {quality_min:.4f} to {quality_max:.4f}")
    print(f"   Mean: {quality_mean:.4f}, Std: {quality_std:.4f}")
    
    # Use percentile-based normalization for better distribution
    q25 = df_clean[target_col].quantile(0.25)
    q75 = df_clean[target_col].quantile(0.75)
    
    # Map quality scores more intuitively:
    # Bottom 25% -> 1-3 (Poor)
    # Middle 50% -> 4-7 (Fair to Good) 
    # Top 25% -> 8-10 (Excellent)
    def normalize_quality(score):
        if score <= q25:
            # Bottom 25%: map to 1-3
            return 1 + 2 * (score - quality_min) / (q25 - quality_min) if q25 != quality_min else 1
        elif score <= q75:
            # Middle 50%: map to 4-7  
            return 4 + 3 * (score - q25) / (q75 - q25) if q75 != q25 else 4
        else:
            # Top 25%: map to 8-10
            return 8 + 2 * (score - q75) / (quality_max - q75) if quality_max != q75 else 8
    
    df_clean['normalized_quality'] = df_clean[target_col].apply(normalize_quality)
    
    print(f"🔄 Improved normalization results:")
    print(f"   Normalized range: {df_clean['normalized_quality'].min():.2f} to {df_clean['normalized_quality'].max():.2f}")
    print(f"   Normalized mean: {df_clean['normalized_quality'].mean():.2f}")
    print(f"   Distribution: 1-3 (Poor): {(df_clean['normalized_quality'] <= 3).sum()}, 4-7 (Fair-Good): {((df_clean['normalized_quality'] > 3) & (df_clean['normalized_quality'] <= 7)).sum()}, 8-10 (Excellent): {(df_clean['normalized_quality'] > 7).sum()}")
    
    # Basic text normalization
    df_clean[text_col] = df_clean[text_col].astype(str).str.strip()
    print(f"✅ Data cleaned. New shape: {df_clean.shape}")

    # Step 6: Train / Validation / Test split
    X = df_clean[text_col]
    y = df_clean['normalized_quality']  # Use normalized 1-10 quality scores
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"✅ Data split into {len(X_train)} training and {len(X_test)} test samples.")

    # Step 7: Feature Engineering (TF-IDF for regression)
    print("🛠️  Fitting TF-IDF Vectorizer for quality prediction...")
    vectorizer = TfidfVectorizer(
        max_features=1500,      # Reduced features to avoid memory issues
        ngram_range=(1, 1),     # Only unigrams to reduce complexity
        min_df=5,               # Filter more rare terms
        max_df=0.7,             # Filter more common terms
        stop_words='english',   # Remove stop words
        sublinear_tf=True       # Apply sublinear tf scaling
    )
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)
    print("✅ TF-IDF transformation complete.")

    # Step 8: Train Ridge Regression for 1-10 Quality Prediction
    print("🧠 Training Ridge regression for quality prediction (1-10 scale)...")
    
    # Use Ridge regression for quality score prediction
    model = Ridge(
        alpha=1.0,              # Moderate regularization
        random_state=42
    )
    model.fit(X_train_tfidf, y_train)
    print("✅ Ridge regression training complete.")

    # Step 9: Evaluate Regression Performance
    print("📊 Evaluating quality prediction performance...")
    predictions = model.predict(X_test_tfidf)
    
    # Ensure predictions are within 1-10 range
    predictions = np.clip(predictions, 1, 10)
    
    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)
    
    # Calculate accuracy within tolerance ranges
    tolerance_1 = np.abs(predictions - y_test) <= 1.0  # Within 1 point
    tolerance_1_5 = np.abs(predictions - y_test) <= 1.5  # Within 1.5 points
    tolerance_2 = np.abs(predictions - y_test) <= 2.0  # Within 2 points
    
    accuracy_1 = np.mean(tolerance_1) * 100
    accuracy_1_5 = np.mean(tolerance_1_5) * 100
    accuracy_2 = np.mean(tolerance_2) * 100
    
    # Category-based accuracy (convert to quality categories)
    def get_category(score):
        if score >= 8.0: return "Excellent"
        elif score >= 6.0: return "Good"
        elif score >= 4.0: return "Fair"
        elif score >= 2.0: return "Poor"
        else: return "Very Poor"
    
    predicted_categories = [get_category(p) for p in predictions]
    actual_categories = [get_category(a) for a in y_test]
    category_accuracy = np.mean([p == a for p, a in zip(predicted_categories, actual_categories)]) * 100
    
    print("\n--- Quality Prediction Results (1-10 Scale) ---")
    print(f"Mean Absolute Error (MAE): {mae:.4f}")
    print(f"Root Mean Square Error (RMSE): {rmse:.4f}")
    print(f"R-squared (R²): {r2:.4f}")
    print(f"\n📊 Accuracy Metrics:")
    print(f"   Within ±1.0 points: {accuracy_1:.1f}%")
    print(f"   Within ±1.5 points: {accuracy_1_5:.1f}%")
    print(f"   Within ±2.0 points: {accuracy_2:.1f}%")
    print(f"   Category accuracy: {category_accuracy:.1f}%")
    print(f"\nPrediction range: {predictions.min():.2f} to {predictions.max():.2f}")
    print(f"Actual range: {y_test.min():.2f} to {y_test.max():.2f}")
    print("-" * 60)
    
    # Quality assessment
    if mae < 1.5:
        print("✅ EXCELLENT: Very accurate quality predictions!")
    elif mae < 2.0:
        print("✅ GOOD: Reasonably accurate quality predictions.")
    elif mae < 2.5:
        print("⚠️  FAIR: Moderate accuracy in quality predictions.")
    else:
        print("⚠️  NEEDS IMPROVEMENT: Consider model tuning.")
    print()

    # Step 10: Save Models and Normalization Parameters
    vectorizer_path = MODEL_DIR / "tfidf_vectorizer.joblib"
    model_path = MODEL_DIR / "quality_regression_model.joblib"
    normalization_params_path = MODEL_DIR / "normalization_params.joblib"
    
    # Save normalization parameters for future use
    normalization_params = {
        'quality_min': quality_min,
        'quality_max': quality_max,
        'q25': q25,
        'q75': q75,
        'normalization_type': 'percentile_based'
    }
    
    joblib.dump(vectorizer, vectorizer_path)
    joblib.dump(model, model_path)
    joblib.dump(normalization_params, normalization_params_path)
    
    print(f"✅ Vectorizer saved to {vectorizer_path}")
    print(f"✅ Quality regression model saved to {model_path}")
    print(f"✅ Normalization parameters saved to {normalization_params_path}")
    print(f"\n🎉 Training completed! MAE: {mae:.4f}, R²: {r2:.4f} on 1-10 scale")


if __name__ == "__main__":
    run_training()