# src/train_enhanced.py - Enhanced training for multiple quality metrics

import pandas as pd
import joblib
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error
from sklearn.multioutput import MultiOutputRegressor

# Configuration
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
DATA_FILE = DATA_DIR / "webis-argquality20-full.csv"

MODEL_DIR.mkdir(exist_ok=True)

def normalize_score(scores, target_min=1, target_max=10):
    """Normalize scores to target range (1-10)"""
    # Filter out -4.0 placeholder values
    valid_scores = scores[scores != -4.0]
    if len(valid_scores) == 0:
        return scores
    
    score_min = valid_scores.min()
    score_max = valid_scores.max()
    
    # Avoid division by zero
    if score_max == score_min:
        return pd.Series([5.5] * len(scores))
    
    # Normalize to 1-10 range
    normalized = target_min + (target_max - target_min) * (scores - score_min) / (score_max - score_min)
    
    # Handle -4.0 values (set them to 1.0 - lowest quality)
    normalized[scores == -4.0] = 1.0
    
    return normalized

def run_enhanced_training():
    """Train models for all quality metrics"""
    print("🚀 Starting Enhanced Multi-Metric Training...")
    print("=" * 60)
    
    # Load dataset
    try:
        df = pd.read_csv(DATA_FILE)
        print(f"✅ Data loaded successfully. Shape: {df.shape}")
    except FileNotFoundError:
        print(f"❌ ERROR: Data file not found at {DATA_FILE}")
        return
    
    # Define quality metrics to predict
    quality_metrics = [
        'Combined Quality',    # Main metric (primary)
        'Relevance',
        'Logical Quality', 
        'Rhetorical Quality',
        'Dialectical Quality',
        'Text Length'
    ]
    
    text_col = 'Premise'
    
    # Clean data
    df_clean = df[[text_col] + quality_metrics].dropna().drop_duplicates()
    print(f"📊 Cleaned data shape: {df_clean.shape}")
    
    # Remove rows where all quality scores are -4.0 (invalid data)
    mask = ~(df_clean[quality_metrics] == -4.0).all(axis=1)
    df_clean = df_clean[mask].copy()
    print(f"📊 After removing invalid rows: {df_clean.shape}")
    
    # Normalize all quality metrics to 1-10 scale
    print("\n🔄 Normalizing quality metrics to 1-10 scale...")
    normalized_columns = []
    
    for metric in quality_metrics:
        normalized_col = f'{metric}_normalized'
        df_clean[normalized_col] = normalize_score(df_clean[metric])
        normalized_columns.append(normalized_col)
        
        print(f"   {metric:20} -> Range: {df_clean[normalized_col].min():.2f} to {df_clean[normalized_col].max():.2f}, Mean: {df_clean[normalized_col].mean():.2f}")
    
    # Text preprocessing
    df_clean[text_col] = df_clean[text_col].astype(str).str.strip()
    
    # Train/test split
    X = df_clean[text_col]
    y = df_clean[normalized_columns]  # Multiple target variables
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"\n✅ Data split: {len(X_train)} training, {len(X_test)} test samples")
    
    # Feature Engineering (TF-IDF)
    print("\n🛠️  Training TF-IDF Vectorizer...")
    vectorizer = TfidfVectorizer(
        max_features=2000,
        ngram_range=(1, 2),
        min_df=3,
        max_df=0.8,
        stop_words='english',
        sublinear_tf=True
    )
    
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)
    print("✅ TF-IDF transformation complete")
    
    # Train Multi-Output Model
    print("\n🧠 Training Multi-Output Ridge Regression...")
    base_model = Ridge(alpha=1.0, random_state=42)
    multi_output_model = MultiOutputRegressor(base_model)
    
    multi_output_model.fit(X_train_tfidf, y_train)
    print("✅ Multi-output model training complete")
    
    # Evaluate
    print("\n📊 Model Evaluation...")
    predictions = multi_output_model.predict(X_test_tfidf)
    predictions = np.clip(predictions, 1, 10)  # Ensure 1-10 range
    
    print("\nMetric Performance:")
    print("-" * 80)
    
    overall_metrics = {}
    
    for i, (metric, norm_col) in enumerate(zip(quality_metrics, normalized_columns)):
        y_true = y_test.iloc[:, i]
        y_pred = predictions[:, i]
        
        mae = mean_absolute_error(y_true, y_pred)
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        r2 = r2_score(y_true, y_pred)
        
        # Accuracy within tolerance
        tolerance_1 = np.mean(np.abs(y_pred - y_true) <= 1.0) * 100
        tolerance_1_5 = np.mean(np.abs(y_pred - y_true) <= 1.5) * 100
        
        overall_metrics[metric] = {
            'mae': mae,
            'rmse': rmse,
            'r2': r2,
            'accuracy_1': tolerance_1,
            'accuracy_1_5': tolerance_1_5
        }
        
        print(f"{metric:20} | MAE: {mae:.3f} | RMSE: {rmse:.3f} | R²: {r2:.3f} | Acc±1: {tolerance_1:.1f}% | Acc±1.5: {tolerance_1_5:.1f}%")
    
    # Calculate overall performance (weighted by Combined Quality)
    combined_quality_weight = 0.5  # Give more weight to main quality metric
    other_weight = 0.1  # Equal weight for other metrics
    
    weights = [combined_quality_weight] + [other_weight] * (len(quality_metrics) - 1)
    overall_mae = np.average([overall_metrics[m]['mae'] for m in quality_metrics], weights=weights)
    overall_r2 = np.average([overall_metrics[m]['r2'] for m in quality_metrics], weights=weights)
    overall_acc = np.average([overall_metrics[m]['accuracy_1_5'] for m in quality_metrics], weights=weights)
    
    print(f"\n🎯 Overall Weighted Performance:")
    print(f"   MAE: {overall_mae:.3f} | R²: {overall_r2:.3f} | Accuracy ±1.5: {overall_acc:.1f}%")
    
    # Save models and metadata
    print("\n💾 Saving models and metadata...")
    
    # Save the multi-output model
    model_path = MODEL_DIR / "enhanced_quality_model.joblib"
    vectorizer_path = MODEL_DIR / "tfidf_vectorizer_enhanced.joblib"
    metadata_path = MODEL_DIR / "quality_metrics_metadata.joblib"
    
    # Prepare metadata
    metadata = {
        'quality_metrics': quality_metrics,
        'normalized_columns': normalized_columns,
        'overall_performance': {
            'mae': overall_mae,
            'r2': overall_r2,
            'accuracy_1_5': overall_acc
        },
        'individual_performance': overall_metrics,
        'normalization_params': {}
    }
    
    # Store normalization parameters for each metric
    for metric in quality_metrics:
        valid_scores = df[metric][df[metric] != -4.0]
        metadata['normalization_params'][metric] = {
            'min': float(valid_scores.min()),
            'max': float(valid_scores.max()),
            'mean': float(valid_scores.mean())
        }
    
    # Save everything
    joblib.dump(multi_output_model, model_path)
    joblib.dump(vectorizer, vectorizer_path)
    joblib.dump(metadata, metadata_path)
    
    print(f"✅ Enhanced model saved to {model_path}")
    print(f"✅ Vectorizer saved to {vectorizer_path}")
    print(f"✅ Metadata saved to {metadata_path}")
    
    print(f"\n🎉 Enhanced training completed!")
    print(f"📊 Overall Performance: MAE {overall_mae:.3f}, R² {overall_r2:.3f}, Accuracy {overall_acc:.1f}%")

if __name__ == "__main__":
    run_enhanced_training()
